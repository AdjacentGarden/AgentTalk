"""V2 Multi-Person Visual Perception, 3D Head Pose, On-Demand Re-ID, ASD & Set-of-Mark Annotation.

Solves three coupled real-world pain points cleanly with <15ms per-frame latency:
  1. Far-distance visual degradation:
     - 640x640 SCRFD-500M detection (min_face_px=18, min_face_area_ratio=0.0005), optional CUDA EP.
     - 3D head pose estimation (cv2.solvePnP when available + roll-invariant pure-NumPy 3D geometry).
     - Distance-aware reliability tiering (HIGH / MEDIUM / LOW): far/blurry faces explicitly degrade
       to pose="未知", lip="未知" instead of poisoning the 5-State Gate with jittered labels.
  2. Multi-person false wakeups & missed wakeups:
     - Dominant Active Speaker Detection (ASD): locks onto the clear speaker when act_1 >= 1.8 * act_2
       instead of collapsing the entire scene to 未知 whenever a bystander smiles.
     - Mutual-Gaze detection (mutual_chat): detects two people turned toward each other (or active
       speaker looking toward a peer) and suppresses false robot interruptions.
     - Gaze-Shift trigger (gaze_shift_to_robot): detects speaker turning from >22° into <16° frontal
       with lip-sync so first-turn switching from chat to robot responds immediately without repeating.
  3. On-demand natural person memory & Set-of-Mark (SoM) injection:
     - Loads local `w600k_mbf.onnx` (ArcFace MobileFaceNet, 512-d) for session anonymous Re-ID
       (`访客1`/`访客2`) and matches against SQLite `WorldGraphStore.person_memory`.
     - Zero mandatory pre-registration: supports natural mid-dialogue binding (`remember_person`)
       and 30-second lazy follow-up binding.
     - Selects peak-MAR + sharpest keyframes, draws lightweight Set-of-Mark green/gray boxes on a
       copy sent to Qwen3.8-Omni, and generates a compact 2-line Chinese identity scene card.
"""
from __future__ import annotations

import base64
import bisect
from collections import Counter
import io
import math
from pathlib import Path
import statistics
import threading
import time
from typing import Any, Callable, Optional, Sequence

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore

try:
    from PIL import Image, ImageDraw
except Exception:  # pragma: no cover
    Image = None  # type: ignore
    ImageDraw = None  # type: ignore

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover
    ort = None  # type: ignore

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore

from .world_memory import SessionWriteFence, WorldGraphStore, _cosine_vec, _l2_normalize_vec


_VISUAL_TIER_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
_ENROLLMENT_CONTINUITY_MIN_SIM = 0.78
_ENROLLMENT_REFERENCE_MAX_GAP_S = 0.5


# Standard InsightFace ArcFace 112x112 5-point reference landmarks (left_eye, right_eye, nose, left_mouth, right_mouth)
ARCFACE_DST_112 = (
    np.array(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ],
        dtype=np.float32,
    )
    if np is not None
    else None
)

# Generic 3D face landmarks (mm) in OpenCV right-handed camera coordinates (+X right, +Y down, +Z forward)
_FACE_MODEL_3D_5 = (
    np.array(
        [
            [-32.0, -30.0, -26.0],  # left eye
            [32.0, -30.0, -26.0],   # right eye
            [0.0, 0.0, 0.0],        # nose tip
            [-24.0, 28.0, -20.0],   # left mouth corner
            [24.0, 28.0, -20.0],    # right mouth corner
        ],
        dtype=np.float64,
    )
    if np is not None
    else None
)
_FACE_MODEL_3D_6 = (
    np.vstack([_FACE_MODEL_3D_5, np.array([[0.0, 60.0, -15.0]], dtype=np.float64)])
    if np is not None
    else None
)


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    xx1 = max(float(a[0]), float(b[0]))
    yy1 = max(float(a[1]), float(b[1]))
    xx2 = min(float(a[2]), float(b[2]))
    yy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / max(area_a + area_b - inter, 1e-6)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _umeyama_similarity_2d(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute 2x3 similarity transform mapping src (Nx2) -> dst (Nx2) in pure NumPy."""
    src_f = np.asarray(src, dtype=np.float64)
    dst_f = np.asarray(dst, dtype=np.float64)
    n = src_f.shape[0]
    src_mean = src_f.mean(axis=0)
    dst_mean = dst_f.mean(axis=0)
    src_d = src_f - src_mean
    dst_d = dst_f - dst_mean
    cov = (dst_d.T @ src_d) / max(n, 1)
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(cov) < 0.0:
        d[1] = -1.0
    r = u @ np.diag(d) @ vt
    var_src = float(np.sum(src_d ** 2) / max(n, 1))
    scale = float(np.sum(s * d) / max(var_src, 1e-8))
    t = dst_mean - scale * (r @ src_mean)
    m = np.zeros((2, 3), dtype=np.float64)
    m[:, :2] = scale * r
    m[:, 2] = t
    return m


def solve_head_pose_3d(
    kps5: Any,
    img_w: int,
    img_h: int,
    *,
    pts106: Optional[Any] = None,
    face_px: Optional[float] = None,
) -> dict[str, float]:
    """Estimate physical 3D head Euler angles (yaw_deg, pitch_deg, roll_deg).

    Sign convention (image coordinates, +X left->right):
      - yaw_deg > 0 : person's nose points RIGHT in the image (looking toward right side of frame)
      - yaw_deg < 0 : person's nose points LEFT in the image (looking toward left side of frame)
      - pitch_deg > 0 : looking down
      - roll_deg > 0 : head tilted clockwise in image
    """
    k5_list = [[float(p[0]), float(p[1])] for p in kps5][:5]
    chin_pt: Optional[list[float]] = None
    if pts106 is not None and len(pts106) >= 90:
        idxs = (38, 88, 86, 52, 61)
        for i, idx in enumerate(idxs):
            k5_list[i] = [
                0.5 * k5_list[i][0] + 0.5 * float(pts106[idx][0]),
                0.5 * k5_list[i][1] + 0.5 * float(pts106[idx][1]),
            ]
        if float(pts106[0][1]) > 0.5 * (k5_list[3][1] + k5_list[4][1]):
            chin_pt = [float(pts106[0][0]), float(pts106[0][1])]

    le, re, nose, lm, rm = k5_list
    eye_dx = re[0] - le[0]
    eye_dy = re[1] - le[1]
    roll_rad = math.atan2(eye_dy, max(eye_dx, 1e-6))
    roll_deg = math.degrees(roll_rad)

    # De-rotate all 5 points by -roll_rad around eye midpoint so head tilt never corrupts yaw/pitch
    emx, emy = 0.5 * (le[0] + re[0]), 0.5 * (le[1] + re[1])
    c, s = math.cos(-roll_rad), math.sin(-roll_rad)
    rel = [[c * (p[0] - emx) - s * (p[1] - emy), s * (p[0] - emx) + c * (p[1] - emy)] for p in k5_list]
    le_r, re_r, nose_r, lm_r, rm_r = rel

    eye_span = max(re_r[0] - le_r[0], 1.0)
    mouth_mid_x = 0.5 * (lm_r[0] + rm_r[0])
    mouth_mid_y = 0.5 * (lm_r[1] + rm_r[1])
    face_h = max(mouth_mid_y, 1.0)

    # Use roll-invariant vertical face height anchor so yaw stays monotonic even at large turns
    width_ref = max(eye_span, 0.92 * face_h, 1.0)
    nose_offset_x = nose_r[0] - 0.35 * mouth_mid_x
    yaw_sin = _clamp(nose_offset_x / max(0.48 * width_ref, 1.0), -0.985, 0.985)
    geom_yaw = _clamp(math.degrees(math.asin(yaw_sin)), -80.0, 80.0)

    pitch_norm = (nose_r[1] / face_h) - 0.50
    geom_pitch = _clamp(pitch_norm * 95.0, -60.0, 65.0)

    yaw_deg = geom_yaw
    pitch_deg = geom_pitch

    if cv2 is not None and np is not None and img_w > 0 and img_h > 0:
        try:
            focal = float(max(img_w, img_h))
            cam_mtx = np.array(
                [[focal, 0.0, img_w * 0.5], [0.0, focal, img_h * 0.5], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            dist = np.zeros((4, 1), dtype=np.float64)
            k5_arr = np.asarray(k5_list, dtype=np.float64)
            if chin_pt is not None and _FACE_MODEL_3D_6 is not None:
                pts_2d = np.vstack([k5_arr, np.asarray([chin_pt], dtype=np.float64)])
                pts_3d = _FACE_MODEL_3D_6
                flag = cv2.SOLVEPNP_ITERATIVE
            else:
                pts_2d = k5_arr
                pts_3d = _FACE_MODEL_3D_5
                flag = cv2.SOLVEPNP_EPNP
            ok, rvec, _tvec = cv2.solvePnP(pts_3d, pts_2d, cam_mtx, dist, flags=flag)
            if ok:
                rmat, _ = cv2.Rodrigues(rvec)
                sy = math.sqrt(float(rmat[0, 0] ** 2 + rmat[1, 0] ** 2))
                if sy > 1e-6:
                    pnp_pitch = math.degrees(math.atan2(float(rmat[2, 1]), float(rmat[2, 2])))
                    pnp_yaw = math.degrees(math.atan2(float(-rmat[2, 0]), sy))
                    pnp_roll = math.degrees(math.atan2(float(rmat[1, 0]), float(rmat[0, 0])))
                    if abs(pnp_yaw) <= 82.0:
                        if (geom_yaw > 5.0 and pnp_yaw < -5.0) or (geom_yaw < -5.0 and pnp_yaw > 5.0):
                            pnp_yaw = -pnp_yaw
                        # Far/medium small faces (<48px): reduce noisy PnP weight & reject wild outlier spikes
                        if face_px is not None and float(face_px) < 48.0:
                            if abs(pnp_yaw - geom_yaw) > 28.0:
                                yaw_deg = _clamp(geom_yaw, -80.0, 80.0)
                            else:
                                yaw_deg = _clamp(0.25 * pnp_yaw + 0.75 * geom_yaw, -80.0, 80.0)
                        elif abs(pnp_yaw - geom_yaw) > 36.0:
                            yaw_deg = _clamp(0.25 * pnp_yaw + 0.75 * geom_yaw, -80.0, 80.0)
                        else:
                            yaw_deg = _clamp(0.60 * pnp_yaw + 0.40 * geom_yaw, -80.0, 80.0)
                    if abs(pnp_pitch) <= 65.0:
                        pitch_deg = _clamp(0.45 * pnp_pitch + 0.55 * geom_pitch, -60.0, 65.0)
                    if abs(pnp_roll) <= 60.0:
                        roll_deg = 0.5 * pnp_roll + 0.5 * roll_deg
        except Exception:
            pass

    yaw_ratio = round(math.sin(math.radians(yaw_deg)), 3)
    return {
        "yaw_deg": round(float(yaw_deg), 2),
        "pitch_deg": round(float(pitch_deg), 2),
        "roll_deg": round(float(roll_deg), 2),
        "yaw_ratio": yaw_ratio,
        "pitch_ratio": round(0.50 + pitch_deg / 95.0, 3),
    }


def classify_visual_tier(
    face_px: float,
    det_score: float = 0.90,
    face_sharpness: Optional[float] = None,
) -> str:
    """Distance-aware visual reliability tiering: HIGH | MEDIUM | LOW."""
    if float(face_px) < 32.0 or float(det_score) < 0.55:
        return "LOW"
    if face_sharpness is not None and float(face_sharpness) < 12.0:
        return "LOW"
    if float(face_px) < 56.0:
        return "MEDIUM"
    return "HIGH"


def pose_from_euler_and_tier(
    yaw_deg: float,
    pitch_deg: float,
    vis_tier: str,
) -> str:
    """Map physical Euler angles + visual reliability tier into 5-State Gate pose token."""
    if vis_tier == "LOW":
        return "未知"
    ay = abs(float(yaw_deg))
    if vis_tier == "MEDIUM":
        if ay >= 40.0:
            return "侧向旁人"
        if ay >= 22.0 or float(pitch_deg) >= 24.0:
            return "低头微偏"
        return "正视"
    # HIGH tier
    if ay >= 32.0:
        return "侧向旁人"
    if ay >= 18.0 or float(pitch_deg) >= 22.0:
        return "低头微偏"
    return "正视"


def _classify_lip_series_v2(
    mars: list[float],
    outer_mars: list[float],
    vis_tier: str = "HIGH",
) -> tuple[str, bool, float]:
    """Return (lip_state, near_active, activity_score) respecting distance reliability tier."""
    if vis_tier == "LOW" or len(mars) < 2:
        return "未知", False, 0.0
    in_range = max(mars) - min(mars)
    out_range = (max(outer_mars) - min(outer_mars)) if len(outer_mars) >= 2 else 0.0
    mean_m = sum(mars) / len(mars)
    in_std = math.sqrt(sum((x - mean_m) ** 2 for x in mars) / len(mars))
    activity = max(in_range / 0.032, out_range / 0.038, in_std / 0.013)

    if in_range >= 0.032 or out_range >= 0.038 or in_std >= 0.013:
        return "同步", True, round(activity, 3)

    # MEDIUM distance tier NEVER outputs 静止 (small mouth pixels must not falsely kill real users!)
    if vis_tier == "HIGH" and len(mars) >= 5 and in_range < 0.024 and out_range < 0.030:
        return "静止", False, round(activity, 3)

    near_active = (in_range >= 0.025 or out_range >= 0.031 or in_std >= 0.010)
    return "未知", near_active, round(activity, 3)


def _describe_frame_side(bbox: Sequence[float], img_w: int) -> str:
    if not bbox or img_w <= 0:
        return "画面中"
    cx_ratio = 0.5 * (float(bbox[0]) + float(bbox[2])) / float(img_w)
    if cx_ratio < 0.38:
        return "画面左侧"
    if cx_ratio > 0.62:
        return "画面右侧"
    return "画面中间"


def _median_pose_from_series(
    yaws: list[float],
    pitches: list[float],
    vis_tier: str,
) -> tuple[str, Optional[float], Optional[float]]:
    if not yaws or vis_tier == "LOW":
        return "未知", None, None
    window_y = yaws[-5:]
    window_p = pitches[-5:] if pitches else [0.0]
    med_yaw = float(statistics.median(window_y))
    med_pitch = float(statistics.median(window_p))
    max_abs_yaw = max(abs(y) for y in yaws)

    if vis_tier == "MEDIUM":
        # Require >= 3 consecutive frames with |yaw_deg| >= 40° before calling 侧向旁人
        consec = 0
        max_consec = 0
        for y in yaws:
            if abs(y) >= 40.0:
                consec += 1
                max_consec = max(max_consec, consec)
            else:
                consec = 0
        if max_consec >= 3:
            pose = "侧向旁人"
        elif abs(med_yaw) >= 22.0 or med_pitch >= 24.0:
            pose = "低头微偏"
        else:
            pose = "正视"
    else:
        pose = pose_from_euler_and_tier(med_yaw, med_pitch, "HIGH")

    return pose, round(med_yaw, 2), round(max_abs_yaw, 2)


def compress_keyframe_b64(
    b64_jpeg: str,
    *,
    max_width: int = 512,
    jpeg_quality: int = 62,
) -> str:
    """Downscale and re-encode a keyframe JPEG for fast low-bandwidth multimodal upload (~18-28 KB)."""
    if Image is None or not b64_jpeg:
        return b64_jpeg
    try:
        raw = base64.b64decode(b64_jpeg)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        W, H = img.size
        if max_width > 0 and W > max_width:
            nh = max(1, int(round(H * (max_width / float(W)))))
            img = img.resize((max_width, nh), Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(jpeg_quality), optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return b64_jpeg


def annotate_som_keyframe(
    b64_jpeg: str,
    people_overlay: list[dict[str, Any]],
    *,
    jpeg_quality: int = 62,
    max_width: int = 512,
) -> str:
    """Render lightweight Set-of-Mark (SoM) boxes onto a compact resized JPEG copy for Qwen3.8-Omni.

    Resizes FIRST and scales bounding boxes so PIL rendering is ~6x faster and text pills remain crisp!
    Active speaker gets a bright green box + `SPEAKER: <label>`; silent peers get a thin gray box.
    """
    if Image is None or ImageDraw is None or not b64_jpeg:
        return b64_jpeg
    if not people_overlay:
        return compress_keyframe_b64(b64_jpeg, max_width=max_width, jpeg_quality=jpeg_quality)
    try:
        raw = base64.b64decode(b64_jpeg)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        orig_w, orig_h = img.size
        scale = 1.0
        if max_width > 0 and orig_w > max_width:
            scale = max_width / float(orig_w)
            nh = max(1, int(round(orig_h * scale)))
            img = img.resize((max_width, nh), Image.BILINEAR)
        draw = ImageDraw.Draw(img)
        W, H = img.size
        for person in people_overlay:
            bbox = person.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x1 = max(0, min(W - 1, int(round(float(bbox[0]) * scale))))
            y1 = max(0, min(H - 1, int(round(float(bbox[1]) * scale))))
            x2 = max(x1 + 1, min(W - 1, int(round(float(bbox[2]) * scale))))
            y2 = max(y1 + 1, min(H - 1, int(round(float(bbox[3]) * scale))))
            is_spk = bool(person.get("is_active_speaker"))
            color = (34, 197, 94) if is_spk else (148, 163, 184)
            width = 3 if is_spk else 2
            draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
            tag = str(person.get("som_label") or person.get("label") or ("SPEAKER" if is_spk else "PEER"))
            ascii_tag = tag.encode("ascii", "ignore").decode("ascii").strip()
            if not ascii_tag:
                idx = person.get("slot_idx", 1)
                ascii_tag = f"SPEAKER #{idx}" if is_spk else f"PEER #{idx}"
            pill_w = min(W - x1, max(44, len(ascii_tag) * 7 + 10))
            pill_h = 16
            ty1 = max(0, y1 - pill_h - 2)
            draw.rectangle([x1, ty1, min(W - 1, x1 + pill_w), ty1 + pill_h], fill=color)
            draw.text((x1 + 4, ty1 + 2), ascii_tag, fill=(10, 14, 18) if is_spk else (255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(jpeg_quality), optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return b64_jpeg


def format_scene_identity_card(summary: dict[str, Any]) -> str:
    """Build compact 2-line Chinese identity & active-speaker context card for Qwen3.8-Omni."""
    people = summary.get("people") or []
    if not summary.get("cam_on") or not people:
        return ""
    parts: list[str] = []
    has_unregistered_spk = False
    for idx, p in enumerate(people, start=1):
        side = p.get("side") or "画面中"
        name = p.get("display_name") or p.get("anon_id") or p.get("fallback_label") or f"访客{idx}"
        reg_tag = "已注册" if p.get("registered") else "未注册"
        pose = p.get("pose") or "未知"
        lip = p.get("lip") or "未知"
        yaw_v = p.get("yaw_deg")
        yaw_s = f"{float(yaw_v):+.0f}°" if yaw_v is not None else "未知"
        if p.get("is_active_speaker"):
            if not p.get("registered"):
                has_unregistered_spk = True
            som = p.get("som_label") or f"SPEAKER #{idx}"
            parts.append(f"{idx}) {side}「{name}」(★正在说话, 绿框[{som}], 朝向={pose}/{yaw_s}, 唇动={lip}, {reg_tag})")
        else:
            som = p.get("som_label") or f"PEER #{idx}"
            parts.append(f"{idx}) {side}「{name}」(未说话, 灰框[{som}], 朝向={pose}/{yaw_s}, 唇动={lip}, {reg_tag})")
    line1 = f"[当前实时视觉与说话人状态] 画面共{len(people)}人：" + "；".join(parts) + "。"
    if has_unregistered_spk:
        line2 = (
            "回答指引：请针对★标出的说话人回应；若对方询问“现在是谁在跟你说话/我是谁”，请优先依据绿框位置与画面外貌作答，"
            "并顺势自然礼貌地问一句对方怎么称呼，以便记住对方名字。"
        )
    else:
        line2 = (
            "回答指引：当前说话人已通过多模态视觉+声纹锁定，回复时可结合记忆卡与★标出的已注册姓名给出更有针对性的自然称呼与回应。"
        )
    return f"{line1}\n{line2}"


def has_complete_face_detections(observation: dict[str, Any]) -> bool:
    face_count = len(observation.get("faces") or ())
    return not observation.get("truncated") and observation.get("n_faces", face_count) == face_count


class VisionPerceptionEngineV2:
    """Upgraded ONNX perception engine: 640x640 SCRFD + 106-pt 3D PnP Pose + w600k_mbf ArcFace Re-ID."""

    def __init__(
        self,
        onnx_dir: str | Path,
        *,
        det_input_size: int = 640,
        num_threads: int = 2,
        max_tracked_faces: int = 4,
        min_face_area_ratio: float = 0.0005,
        min_face_px: float = 18.0,
        enable_reid: bool = True,
        reid_every_n_frames: int = 3,
        prefer_cuda: bool = False,
    ) -> None:
        if np is None or ort is None or Image is None:
            raise RuntimeError("numpy, onnxruntime, and Pillow are required for VisionPerceptionEngineV2")
        self.onnx_dir = Path(onnx_dir)
        self.det_input_size = int(det_input_size)
        self.max_tracked_faces = int(max_tracked_faces)
        self.min_face_area_ratio = float(min_face_area_ratio)
        self.min_face_px = float(min_face_px)
        self.reid_every_n_frames = max(1, int(reid_every_n_frames))
        self._frame_seq = 0

        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        avail_eps = set(ort.get_available_providers())
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if (prefer_cuda and "CUDAExecutionProvider" in avail_eps)
            else ["CPUExecutionProvider"]
        )
        self.active_providers = providers

        self.det_sess = ort.InferenceSession(str(self.onnx_dir / "det_500m.onnx"), sess_options=so, providers=providers)
        self.kps106_sess = ort.InferenceSession(str(self.onnx_dir / "2d106det.onnx"), sess_options=so, providers=providers)
        self.det_in_name = self.det_sess.get_inputs()[0].name
        self.kps_in_name = self.kps106_sess.get_inputs()[0].name

        self.reid_sess = None
        self.reid_in_name = ""
        reid_path = self.onnx_dir / "w600k_mbf.onnx"
        if enable_reid and reid_path.exists():
            self.reid_sess = ort.InferenceSession(str(reid_path), sess_options=so, providers=providers)
            self.reid_in_name = self.reid_sess.get_inputs()[0].name

        self._lock = threading.Lock()
        self._centers_cache: dict[int, list[np.ndarray]] = {}
        self._warmup()

    def _get_centers(self, sz: int) -> list[np.ndarray]:
        if sz not in self._centers_cache:
            centers_all = []
            for s in (8, 16, 32):
                h, w = sz // s, sz // s
                ys, xs = np.mgrid[:h, :w]
                c = np.stack([xs, ys], axis=-1).reshape(-1, 2).astype(np.float32) * s
                c = np.stack([c, c], axis=1).reshape(-1, 2)
                centers_all.append(c)
            self._centers_cache[sz] = centers_all
        return self._centers_cache[sz]

    def _warmup(self) -> None:
        sz = self.det_input_size
        _ = self.det_sess.run(None, {self.det_in_name: np.zeros((1, 3, sz, sz), dtype=np.float32)})
        _ = self.kps106_sess.run(None, {self.kps_in_name: np.zeros((1, 3, 192, 192), dtype=np.float32)})
        if self.reid_sess is not None:
            _ = self.reid_sess.run(None, {self.reid_in_name: np.zeros((1, 3, 112, 112), dtype=np.float32)})

    @staticmethod
    def _compute_sharpness(img: Any, bbox: Optional[Sequence[float]] = None) -> float:
        if bbox is not None:
            W, H = img.size
            x1 = max(0, int(bbox[0]))
            y1 = max(0, int(bbox[1]))
            x2 = min(W, int(bbox[2]))
            y2 = min(H, int(bbox[3]))
            if (x2 - x1) >= 12 and (y2 - y1) >= 12:
                crop = img.crop((x1, y1, x2, y2)).convert("L").resize((64, 64), Image.BILINEAR)
                gray = np.asarray(crop, dtype=np.float32)
            else:
                return 0.0
        else:
            gray = np.asarray(img.convert("L").resize((160, 120), Image.BILINEAR), dtype=np.float32)
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        return round(float(np.var(lap)), 2)

    def detect_faces(self, img: Any, score_thr: float = 0.45, nms_thr: float = 0.40) -> list[dict[str, Any]]:
        W, H = img.size
        sz = self.det_input_size
        det_scale = min(sz / max(W, 1), sz / max(H, 1))
        nw, nh = max(1, int(round(W * det_scale))), max(1, int(round(H * det_scale)))
        resized = img.resize((nw, nh), Image.BILINEAR)
        canvas = np.zeros((sz, sz, 3), dtype=np.uint8)
        canvas[:nh, :nw, :] = np.asarray(resized, dtype=np.uint8)
        blob = ((canvas.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None, :, :, :]

        with self._lock:
            outs = self.det_sess.run(None, {self.det_in_name: np.ascontiguousarray(blob)})

        centers_all = self._get_centers(sz)
        bboxes_list: list[np.ndarray] = []
        scores_list: list[np.ndarray] = []
        kpss_list: list[np.ndarray] = []
        for idx, s in enumerate((8, 16, 32)):
            scores = outs[idx].reshape(-1)
            pos = np.where(scores >= score_thr)[0]
            if len(pos) == 0:
                continue
            centers = centers_all[idx][pos]
            b_pred = outs[idx + 3].reshape(-1, 4)[pos] * s
            k_pred = outs[idx + 6].reshape(-1, 10)[pos] * s
            x1 = (centers[:, 0] - b_pred[:, 0]) / det_scale
            y1 = (centers[:, 1] - b_pred[:, 1]) / det_scale
            x2 = (centers[:, 0] + b_pred[:, 2]) / det_scale
            y2 = (centers[:, 1] + b_pred[:, 3]) / det_scale
            boxes_s = np.stack([x1, y1, x2, y2], axis=-1)
            kps_s = np.empty((len(pos), 5, 2), dtype=np.float32)
            for k in range(5):
                kps_s[:, k, 0] = (centers[:, 0] + k_pred[:, 2 * k]) / det_scale
                kps_s[:, k, 1] = (centers[:, 1] + k_pred[:, 2 * k + 1]) / det_scale
            bboxes_list.append(boxes_s)
            scores_list.append(scores[pos])
            kpss_list.append(kps_s)

        if not bboxes_list:
            return []
        boxes = np.concatenate(bboxes_list, axis=0)
        sc = np.concatenate(scores_list, axis=0)
        kpss = np.concatenate(kpss_list, axis=0)

        order = sc.argsort()[::-1]
        keep: list[int] = []
        while len(order) > 0:
            i = int(order[0])
            keep.append(i)
            if len(order) == 1:
                break
            rest = order[1:]
            ious = np.array([_bbox_iou(boxes[i], boxes[int(j)]) for j in rest], dtype=np.float32)
            order = rest[ious <= nms_thr]

        img_area = float(max(W * H, 1))
        faces: list[dict[str, Any]] = []
        for idx in keep:
            b = boxes[idx]
            fw = max(0.0, float(b[2] - b[0]))
            fh = max(0.0, float(b[3] - b[1]))
            area = fw * fh
            face_px = min(fw, fh)
            if face_px < self.min_face_px or (area / img_area) < self.min_face_area_ratio:
                continue
            faces.append(
                {
                    "bbox": b,
                    "score": float(sc[idx]),
                    "kps5": kpss[idx],
                    "area": area,
                    "face_px": round(face_px, 1),
                }
            )
        faces.sort(key=lambda f: f["area"] * f["score"], reverse=True)
        return faces

    def extract_embedding(self, img: Any, kps5: np.ndarray) -> Optional[list[float]]:
        """Extract 512-dim L2-normalized ArcFace embedding via w600k_mbf.onnx."""
        if self.reid_sess is None:
            return None
        try:
            m = _umeyama_similarity_2d(kps5, ARCFACE_DST_112)
            m3 = np.vstack([m, np.array([[0.0, 0.0, 1.0]], dtype=np.float64)])
            inv_coef = tuple(np.linalg.inv(m3)[:2].ravel())
            aligned = img.transform((112, 112), Image.Transform.AFFINE, inv_coef, resample=Image.BILINEAR)
            rgb = np.asarray(aligned, dtype=np.float32)
            inp = ((rgb - 127.5) / 127.5).transpose(2, 0, 1)[None, :, :, :]
            with self._lock:
                raw = self.reid_sess.run(None, {self.reid_in_name: np.ascontiguousarray(inp)})[0][0]
            return _l2_normalize_vec(raw.tolist())
        except Exception:
            return None

    def compute_pose_mar_and_embed(
        self,
        img: Any,
        bbox: np.ndarray,
        kps5: np.ndarray,
        *,
        det_score: float = 0.9,
        extract_reid: bool = True,
    ) -> dict[str, Any]:
        W, H = img.size
        w = max(1.0, float(bbox[2] - bbox[0]))
        h = max(1.0, float(bbox[3] - bbox[1]))
        face_px = min(w, h)
        face_sharp = self._compute_sharpness(img, bbox=bbox)
        vis_tier = classify_visual_tier(face_px, det_score=det_score, face_sharpness=face_sharp)

        cx, cy = 0.5 * float(bbox[0] + bbox[2]), 0.5 * float(bbox[1] + bbox[3])
        s106 = 192.0 / (max(w, h, 10.0) * 1.5)
        m106 = np.array([[s106, 0.0, 96.0 - s106 * cx], [0.0, s106, 96.0 - s106 * cy], [0.0, 0.0, 1.0]])
        coef = tuple(np.linalg.inv(m106)[:2].ravel())
        crop106 = img.transform((192, 192), Image.Transform.AFFINE, coef, resample=Image.BILINEAR)
        bgr = np.asarray(crop106, dtype=np.float32)[:, :, ::-1]
        x106 = np.ascontiguousarray(bgr.transpose(2, 0, 1)[None, :, :, :])

        with self._lock:
            raw106 = self.kps106_sess.run(None, {self.kps_in_name: x106})[0][0].reshape(-1, 2)

        pts = (
            np.stack([(raw106[:, 0] + 1.0) * 96.0, (raw106[:, 1] + 1.0) * 96.0], axis=-1)
            - np.array([m106[0, 2], m106[1, 2]])
        ) / s106
        mouth_w = float(np.linalg.norm(pts[61] - pts[52]))
        inner_h = (
            float(
                np.linalg.norm(pts[71] - pts[60])
                + np.linalg.norm(pts[62] - pts[60])
                + np.linalg.norm(pts[70] - pts[57])
            )
            / 3.0
        )
        outer_h = float(np.linalg.norm(pts[63] - pts[53]) + np.linalg.norm(pts[68] - pts[59])) / 2.0
        inner_mar = inner_h / max(mouth_w, 1.0)
        outer_mar = outer_h / max(mouth_w, 1.0)

        pose3d = solve_head_pose_3d(kps5, W, H, pts106=pts, face_px=face_px)
        pose = pose_from_euler_and_tier(pose3d["yaw_deg"], pose3d["pitch_deg"], vis_tier)

        reid_eligible = self.reid_sess is not None and face_px >= 34.0 and abs(pose3d["yaw_deg"]) <= 48.0
        emb: Optional[list[float]] = None
        if extract_reid and reid_eligible:
            emb = self.extract_embedding(img, kps5)

        return {
            "pose": pose,
            "vis_tier": vis_tier,
            "face_px": round(face_px, 1),
            "face_sharpness": face_sharp,
            "yaw_deg": pose3d["yaw_deg"],
            "pitch_deg": pose3d["pitch_deg"],
            "roll_deg": pose3d["roll_deg"],
            "yaw_ratio": pose3d["yaw_ratio"],
            "pitch_ratio": pose3d["pitch_ratio"],
            "inner_mar": round(inner_mar, 4),
            "outer_mar": round(outer_mar, 4),
            "embedding": emb,
            "_reid_keypoints": kps5.tolist() if reid_eligible and not extract_reid else None,
        }

    def analyze_jpeg(self, jpeg_bytes: bytes, *, force_reid: bool = False, session_frame_seq: Optional[int] = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        im_raw = Image.open(io.BytesIO(jpeg_bytes))
        W, H = im_raw.size
        if W <= 0 or H <= 0 or W > 2048 or H > 2048 or (W * H) > (1920 * 1080):
            raise ValueError(f"image_dimensions_too_large:{W}x{H}")
        img = im_raw.convert("RGB")
        sharpness = self._compute_sharpness(img)
        faces = self.detect_faces(img)
        n_faces = len(faces)
        if n_faces == 0:
            return {
                "img_w": W,
                "img_h": H,
                "n_faces": 0,
                "scene": "无人遮挡",
                "truncated": False,
                "faces": [],
                "pose": "未知",
                "vis_tier": "LOW",
                "inner_mar": None,
                "outer_mar": None,
                "sharpness": sharpness,
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        truncated = n_faces > self.max_tracked_faces
        proc_faces = faces[: self.max_tracked_faces]
        eff_seq = int(session_frame_seq) if session_frame_seq is not None else self._frame_seq
        do_reid = bool(force_reid) or ((eff_seq % self.reid_every_n_frames) == 0)
        if session_frame_seq is None:
            self._frame_seq += 1
        per_face: list[dict[str, Any]] = []
        for f in proc_faces:
            pm = self.compute_pose_mar_and_embed(
                img, f["bbox"], f["kps5"], det_score=f["score"], extract_reid=do_reid
            )
            per_face.append(
                {
                    "bbox": [round(float(x), 1) for x in f["bbox"].tolist()],
                    "score": round(f["score"], 3),
                    "area": round(f["area"], 1),
                    "face_px": pm["face_px"],
                    "face_sharpness": pm["face_sharpness"],
                    "vis_tier": pm["vis_tier"],
                    "pose": pm["pose"],
                    "yaw_deg": pm["yaw_deg"],
                    "pitch_deg": pm["pitch_deg"],
                    "roll_deg": pm["roll_deg"],
                    "yaw_ratio": pm["yaw_ratio"],
                    "pitch_ratio": pm["pitch_ratio"],
                    "inner_mar": pm["inner_mar"],
                    "outer_mar": pm["outer_mar"],
                    "embedding": pm["embedding"],
                    "_reid_keypoints": pm.get("_reid_keypoints"),
                }
            )

        primary = per_face[0]
        return {
            "img_w": W,
            "img_h": H,
            "n_faces": n_faces,
            "scene": "单人" if n_faces == 1 else "多人",
            "truncated": truncated,
            "faces": per_face,
            "pose": primary["pose"] if n_faces == 1 else "未知",
            "vis_tier": primary["vis_tier"] if n_faces == 1 else "HIGH",
            "inner_mar": primary["inner_mar"] if n_faces == 1 else None,
            "outer_mar": primary["outer_mar"] if n_faces == 1 else None,
            "sharpness": sharpness,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def complete_enrollment_observation(self, b64_jpeg: str, observation: dict[str, Any]) -> dict[str, Any]:
        """Embed the same detections whose Re-ID was skipped by the tracking cadence."""
        with Image.open(io.BytesIO(base64.b64decode(b64_jpeg))) as source:
            image = source.convert("RGB")
        faces = []
        for face in observation["faces"]:
            keypoints = face.get("_reid_keypoints")
            if keypoints:
                embedding = self.extract_embedding(image, np.asarray(keypoints, dtype=np.float32))
                face = {**face, "embedding": embedding}
            faces.append(face)
        return {**observation, "faces": faces}


class SessionVisualTrackerV2:
    """Timestamp-ordered visual tracker with session anonymous Re-ID, SQLite person lookup,
    Dominant ASD, Mutual-Gaze suppression, Gaze-Shift trigger, and SoM keyframe rendering.
    """

    def __init__(
        self,
        *,
        wg: Optional[WorldGraphStore] = None,
        max_frames: int = 24,
        max_history_s: float = 6.0,
        anon_match_thr: float = 0.42,
        person_match_thr: float = 0.45,
        enrollment_reid: Optional[Callable[[str, dict[str, Any]], dict[str, Any]]] = None,
    ) -> None:
        self.wg = wg
        self.max_frames = int(max_frames)
        self.max_history_s = float(max_history_s)
        self.anon_match_thr = float(anon_match_thr)
        self.person_match_thr = float(person_match_thr)
        self._enrollment_reid = enrollment_reid
        self.frames: list[dict[str, Any]] = []
        self._timestamps: list[float] = []
        self._lock = threading.Lock()
        # Frame admission runs on the event loop. Identity lookups may wait on SQLite.
        self._frame_lock = threading.Lock()
        # Session anonymous Re-ID pool: anon_id -> {"embedding": list[float], "last_ts": float, "person_id": str, "display_name": str}
        self._anon_pool: dict[str, dict[str, Any]] = {}
        self._anon_seq: int = 0
        self._session_gen: int = 0
        self._last_summary: dict[str, Any] = {}
        self._auth_role: str = "admin"
        self._auth_principal_id: str = ""
        self._on_anon_evicted: Optional[Any] = None

    def set_auth_scope(self, caller_role: str = "admin", caller_principal_id: str = "") -> None:
        with self._lock:
            self._auth_role = str(caller_role or "admin")
            self._auth_principal_id = str(caller_principal_id or "")

    def set_anon_evicted_callback(self, cb: Optional[Any]) -> None:
        with self._lock:
            self._on_anon_evicted = cb

    def reset_session(self) -> None:
        """Reset per-session frame buffers and anonymous Re-ID pool on session reset."""
        # Take the identity lock first so a database wait never holds up frame admission.
        with self._lock, self._frame_lock:
            self._session_gen += 1
            self.frames.clear()
            self._timestamps.clear()
            self._anon_pool.clear()
            self._anon_seq = 0
            self._last_summary = {}

    def get_generation(self) -> int:
        return self._session_gen

    def retire_live_frames(self) -> None:
        """Invalidate camera observations without waiting for identity lookups."""
        with self._frame_lock:
            self._session_gen += 1
            self.frames.clear()
            self._timestamps.clear()
            self._last_summary = {}

    def push_frame(
        self, ts_mono: float, b64_jpeg: str, obs: dict[str, Any], *, expected_generation: Optional[int] = None,
    ) -> None:
        """Insert frame strictly sorted by capture timestamp `ts_mono`."""
        ts = float(ts_mono)
        with self._frame_lock:
            if expected_generation is not None and self._session_gen != expected_generation:
                return
            if self._timestamps and ts < self._timestamps[-1] - self.max_history_s:
                return
            idx = bisect.bisect_right(self._timestamps, ts)
            self._timestamps.insert(idx, ts)
            self.frames.insert(idx, {"ts": ts, "recv_mono": time.monotonic(), "b64": b64_jpeg, "obs": obs})
            cutoff = self._timestamps[-1] - self.max_history_s
            while len(self.frames) > self.max_frames or (self._timestamps and self._timestamps[0] < cutoff):
                self._timestamps.pop(0)
                self.frames.pop(0)

    def _resolve_identity_locked(
        self,
        avg_emb: Optional[list[float]],
        ts: float,
        *,
        used_person_ids: Optional[set[str]] = None,
        used_anon_ids: Optional[set[str]] = None,
        allow_pool_update: bool = True,
        caller_role: Optional[str] = None,
        caller_principal_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Resolve an embedding against SQLite person_memory first, then session anonymous pool."""
        if not avg_emb:
            return {"anon_id": "", "person_id": "", "display_name": "", "registered": False, "sim": 0.0}

        eff_role = self._auth_role if caller_role is None else str(caller_role or "user")
        eff_pid = self._auth_principal_id if caller_principal_id is None else str(caller_principal_id or "")
        # 1. Persistent SQLite person_memory lookup (enforce 1-to-1 uniqueness within same frame!)
        matched_person = None
        matched_sim = 0.0
        if self.wg is not None:
            mp, ms = self.wg.match_person(
                avg_emb,
                threshold=self.person_match_thr,
                caller_role=eff_role,
                caller_principal_id=eff_pid,
            )
            if mp is not None and (used_person_ids is None or mp["person_id"] not in used_person_ids):
                matched_person, matched_sim = mp, ms
                if used_person_ids is not None:
                    used_person_ids.add(mp["person_id"])

        # 2. Session anonymous Re-ID matching (strict 1-to-1 per frame so two distinct people NEVER share 访客X!)
        best_anon = ""
        best_anon_sim = -1.0
        for aid, info in self._anon_pool.items():
            if used_anon_ids is not None and aid in used_anon_ids:
                continue
            sim = _cosine_vec(avg_emb, info.get("embedding") or [])
            if sim > best_anon_sim:
                best_anon_sim = sim
                best_anon = aid

        if best_anon and best_anon_sim >= self.anon_match_thr:
            info = self._anon_pool[best_anon]
            if used_anon_ids is not None:
                used_anon_ids.add(best_anon)
            if allow_pool_update:
                old_e = info.get("embedding") or avg_emb
                merged = _l2_normalize_vec([0.75 * float(old_e[i]) + 0.25 * float(avg_emb[i]) for i in range(len(avg_emb))])
                info["embedding"] = merged or avg_emb
            info["last_ts"] = ts
            if matched_person is not None:
                info["person_id"] = matched_person["person_id"]
                info["last_person_id"] = matched_person["person_id"]
                info["display_name"] = matched_person["display_name"]
            elif info.get("person_id") and used_person_ids is not None:
                if info["person_id"] in used_person_ids:
                    # Another better-matching face in the same frame already owns this person_id
                    return {
                        "person_id": "",
                        "display_name": "",
                        "anon_id": best_anon,
                        "registered": False,
                        "sim": 0.0,
                        "match_sim": 0.0,
                    }
                used_person_ids.add(info["person_id"])
        else:
            self._anon_seq += 1
            best_anon = f"访客{self._anon_seq}"
            self._anon_pool[best_anon] = {
                "embedding": list(avg_emb),
                "last_ts": ts,
                "person_id": matched_person["person_id"] if matched_person else "",
                "last_person_id": matched_person["person_id"] if matched_person else "",
                "display_name": matched_person["display_name"] if matched_person else "",
            }
            if used_anon_ids is not None:
                used_anon_ids.add(best_anon)
            if len(self._anon_pool) > 24:
                oldest = sorted(self._anon_pool.items(), key=lambda kv: kv[1].get("last_ts", 0.0))[0][0]
                self._anon_pool.pop(oldest, None)
                cb_ev = self._on_anon_evicted
                if cb_ev is not None:
                    try:
                        cb_ev(oldest)
                    except Exception:
                        pass

        if matched_person is not None:
            return {
                "anon_id": best_anon,
                "person_id": matched_person["person_id"],
                "display_name": matched_person["display_name"],
                "registered": True,
                "sim": matched_sim,
            }
        return {
            "anon_id": best_anon,
            "person_id": "",
            "display_name": "",
            "registered": False,
            "sim": round(max(0.0, best_anon_sim), 4),
        }

    def _select_window_with_gen(
        self,
        *,
        start_mono: Optional[float],
        end_mono: Optional[float],
        now_mono: Optional[float],
        window_s: float,
        max_stale_s: float,
    ) -> tuple[list[dict[str, Any]], bool, int]:
        ref_end = float(end_mono if end_mono is not None else (now_mono if now_mono is not None else time.monotonic()))
        with self._frame_lock:
            all_frames = list(self.frames)
            snap_gen = self._session_gen
        if not all_frames:
            return [], True, snap_gen

        if start_mono is not None:
            # Include 1.5s pre-speech lookback for gaze-shift detection, while flagging speech-only slices later
            w_start = max(float(start_mono) - 1.50, ref_end - max(window_s, 3.6))
            w_end = ref_end + 0.12
            recent = [f for f in all_frames if w_start <= f["ts"] <= w_end]
        else:
            recent = [f for f in all_frames if (ref_end - window_s) <= f["ts"] <= (ref_end + 0.12)]

        if not recent:
            prior = [f for f in all_frames if f["ts"] <= ref_end + 0.12]
            if prior and (ref_end - prior[-1]["ts"]) <= max_stale_s:
                return [prior[-1]], False, snap_gen
            return [], True, snap_gen

        if (ref_end - recent[-1]["ts"]) > max_stale_s:
            return [], True, snap_gen
        return recent, False, snap_gen

    def _select_window(
        self,
        *,
        start_mono: Optional[float],
        end_mono: Optional[float],
        now_mono: Optional[float],
        window_s: float,
        max_stale_s: float,
    ) -> tuple[list[dict[str, Any]], bool]:
        fr, st, _ = self._select_window_with_gen(
            start_mono=start_mono,
            end_mono=end_mono,
            now_mono=now_mono,
            window_s=window_s,
            max_stale_s=max_stale_s,
        )
        return fr, st

    def _build_tracks(self, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Associate multi-face detections across frames using IoU + Re-ID embedding similarity."""
        tracks: list[dict[str, Any]] = []
        for f in frames:
            flist = f["obs"].get("faces") or []
            if not flist:
                continue
            ts = float(f["ts"])
            if not tracks:
                for face in flist:
                    tracks.append(self._new_track(face, ts))
                continue

            pairs: list[tuple[float, int, int]] = []
            for ti, tr in enumerate(tracks):
                if (ts - tr["last_ts"]) > 1.4:
                    continue
                tr_emb = tr.get("avg_emb")
                for fi, face in enumerate(flist):
                    iou = _bbox_iou(tr["last_bbox"], face["bbox"])
                    f_emb = face.get("embedding")
                    if tr_emb and f_emb:
                        sim = _cosine_vec(tr_emb, f_emb)
                        if sim >= self.anon_match_thr:
                            pairs.append((0.65 * max(0.0, sim) + 0.35 * iou, ti, fi))
                    elif iou >= 0.25:
                        pairs.append((iou, ti, fi))
            pairs.sort(reverse=True)
            used_t: set[int] = set()
            used_f: set[int] = set()
            for _sc, ti, fi in pairs:
                if ti in used_t or fi in used_f:
                    continue
                self._append_to_track(tracks[ti], flist[fi], ts)
                used_t.add(ti)
                used_f.add(fi)
            for fi, face in enumerate(flist):
                if fi not in used_f:
                    tracks.append(self._new_track(face, ts))
        return tracks

    @staticmethod
    def _track_entry(face: dict[str, Any], ts: float, embedding: Optional[list[float]]) -> dict[str, Any]:
        bbox = face["bbox"]
        face_px = float(face.get("face_px") or min(bbox[2] - bbox[0], bbox[3] - bbox[1]))
        score = float(face.get("score", 0.9))
        tier = str(face.get("vis_tier") or "")
        if tier not in _VISUAL_TIER_RANK:
            tier = classify_visual_tier(face_px, det_score=score, face_sharpness=face.get("face_sharpness"))
        return {
            "ts": ts,
            "bbox": list(bbox),
            "face_px": face_px,
            "score": score,
            "vis_tier": tier,
            "pose": str(face.get("pose") or "未知"),
            "yaw_deg": float(face["yaw_deg"]) if face.get("yaw_deg") is not None else float(face.get("yaw_ratio", 0.0)) * 60.0,
            "pitch_deg": float(face["pitch_deg"]) if face.get("pitch_deg") is not None else 0.0,
            "inner_mar": float(face["inner_mar"]) if face.get("inner_mar") is not None else 0.0,
            "outer_mar": float(face["outer_mar"]) if face.get("outer_mar") is not None else 0.0,
            "embedding": embedding,
        }

    def _new_track(self, face: dict[str, Any], ts: float) -> dict[str, Any]:
        emb_norm = _l2_normalize_vec(face["embedding"]) if face.get("embedding") else None
        return {
            "last_bbox": list(face["bbox"]),
            "last_ts": ts,
            "last_face": face,
            "entries": [self._track_entry(face, ts, emb_norm)],
            "embeddings": [emb_norm] if emb_norm else [],
            "avg_emb": emb_norm,
        }

    def _append_to_track(self, tr: dict[str, Any], face: dict[str, Any], ts: float) -> None:
        emb_norm = _l2_normalize_vec(face["embedding"]) if face.get("embedding") else None
        tr["last_bbox"] = list(face["bbox"])
        tr["last_ts"] = ts
        tr["last_face"] = face
        tr["entries"].append(self._track_entry(face, ts, emb_norm))
        if emb_norm:
            tr["embeddings"].append(emb_norm)
            if len(tr["embeddings"]) > 6:
                tr["embeddings"] = tr["embeddings"][-6:]
            dim = len(emb_norm)
            avg = [sum(e[i] for e in tr["embeddings"]) / len(tr["embeddings"]) for i in range(dim)]
            tr["avg_emb"] = _l2_normalize_vec(avg) or emb_norm

    @staticmethod
    def _detect_gaze_shift(
        all_entries: list[dict[str, Any]],
        speech_start: Optional[float],
        lip_state: str,
        vis_tier: str,
    ) -> bool:
        """True if speaker turned head from >22° (side/down) into <=16° frontal during speech."""
        if vis_tier == "LOW" or (vis_tier == "HIGH" and lip_state != "同步") or lip_state == "静止" or len(all_entries) < 3:
            return False
        if speech_start is not None:
            early = [e for e in all_entries if e["ts"] <= float(speech_start) + 0.15]
            late = [e for e in all_entries if e["ts"] >= float(speech_start) - 0.05]
        else:
            mid = max(1, len(all_entries) // 2)
            early = all_entries[:mid]
            late = all_entries[mid:]
        if not early or len(late) < 2:
            return False
        early_max_abs = max(abs(float(e["yaw_deg"])) for e in early)
        late_med_abs = float(statistics.median([abs(float(e["yaw_deg"])) for e in late[-3:]]))
        return early_max_abs >= 22.0 and late_med_abs <= 16.0

    @staticmethod
    def _detect_mutual_gaze(eval_tracks: list[dict[str, Any]], active_idx: Optional[int]) -> bool:
        """Detect two people turned toward each other (or active speaker looking directly toward peer)."""
        reliable = [t for t in eval_tracks if t["vis_tier"] in ("HIGH", "MEDIUM") and t["yaw_deg"] is not None]
        if len(reliable) < 2:
            return False
        ordered = sorted(reliable, key=lambda t: t["cx"])
        # Pairwise mutual facing: left person looks right (+yaw >= 20°), right person looks left (-yaw <= -20°)
        for i in range(len(ordered) - 1):
            left_t, right_t = ordered[i], ordered[i + 1]
            if float(left_t["yaw_deg"]) >= 20.0 and float(right_t["yaw_deg"]) <= -20.0:
                return True
        # Active speaker specifically facing toward a peer on their left or right (>= 22°)
        if active_idx is not None and 0 <= active_idx < len(eval_tracks):
            spk = eval_tracks[active_idx]
            if spk["vis_tier"] in ("HIGH", "MEDIUM") and spk["yaw_deg"] is not None:
                sy = float(spk["yaw_deg"])
                for j, peer in enumerate(eval_tracks):
                    if j == active_idx:
                        continue
                    if peer["cx"] > spk["cx"] and sy >= 22.0:
                        return True
                    if peer["cx"] < spk["cx"] and sy <= -22.0:
                        return True
        return False

    @staticmethod
    def _enrollment_embedding(face: dict[str, Any]) -> Optional[list[float]]:
        embedding = face.get("embedding")
        if not embedding or not all(math.isfinite(value) for value in embedding):
            return None
        return _l2_normalize_vec(embedding) or None

    def get_summary(
        self,
        *,
        start_mono: Optional[float] = None,
        end_mono: Optional[float] = None,
        now_mono: Optional[float] = None,
        window_s: float = 2.0,
        max_stale_s: float = 2.5,
        caller_role: Optional[str] = None,
        caller_principal_id: Optional[str] = None,
        enrollment_frame: Optional[dict[str, Any]] = None,
        enrollment_observation: Optional[dict[str, Any]] = None,
        include_lip_timeline: bool = False,
    ) -> dict[str, Any]:
        """Summarize current visibility or the tracks in a speech or enrollment window."""
        frames, stale, snap_gen = self._select_window_with_gen(
            start_mono=start_mono,
            end_mono=end_mono,
            now_mono=now_mono,
            window_s=window_s,
            max_stale_s=max_stale_s,
        )
        if enrollment_frame is not None:
            for index, frame in enumerate(frames):
                if frame is enrollment_frame:
                    frames = frames[:index + 1]
                    if enrollment_observation is not None:
                        enrollment_frame = {**frame, "obs": enrollment_observation}
                        frames[-1] = enrollment_frame
                    break
            else:
                frames = []
        live_view = start_mono is None and end_mono is None and enrollment_frame is None and not include_lip_timeline
        live_frame = frames[-1] if live_view and frames and not stale else None

        def _save_summary(summary: dict[str, Any]) -> dict[str, Any]:
            if live_frame is not None:
                summary["_live_observation"] = (live_frame["ts"], snap_gen, max_stale_s)
            if include_lip_timeline:
                summary.setdefault("_lip_timeline", [])
            with self._frame_lock:
                if self._session_gen == snap_gen:
                    self._last_summary = summary
            return summary

        if stale or not frames:
            out = {
                "cam_on": False,
                "scene": "未知",
                "pose": "未知",
                "lip": "未知",
                "vis_tier": "LOW",
                "vis_degraded": "no_frames",
                "face_px": 0.0,
                "yaw": None,
                "yaw_deg": None,
                "max_abs_yaw": None,
                "lip_act": 0.0,
                "n_recent": 0,
                "reason": "no_recent_frames",
                "all_static": False,
                "mutual_chat": False,
                "gaze_shift_to_robot": False,
                "active_speaker": None,
                "people": [],
                "scene_card": "",
            }
            return _save_summary(out)

        speech_cut = (float(start_mono) - 0.18) if start_mono is not None else None
        speech_frames = [f for f in frames if speech_cut is None or f["ts"] >= speech_cut]
        if not speech_frames:
            speech_frames = frames[-3:]

        img_w = int(speech_frames[-1]["obs"].get("img_w") or 1280)
        n_faces_list = [int(f["obs"].get("n_faces", 0)) for f in speech_frames]
        max_faces = max(n_faces_list) if n_faces_list else 0
        if max_faces == 0 or ((live_frame is not None or enrollment_frame is not None) and not n_faces_list[-1]):
            out = {
                "cam_on": True,
                "scene": "无人遮挡",
                "pose": "未知",
                "lip": "未知",
                "vis_tier": "LOW",
                "vis_degraded": "no_face",
                "face_px": 0.0,
                "yaw": None,
                "yaw_deg": None,
                "max_abs_yaw": None,
                "lip_act": 0.0,
                "n_recent": len(speech_frames),
                "reason": "no_face_detected",
                "all_static": False,
                "mutual_chat": False,
                "gaze_shift_to_robot": False,
                "active_speaker": None,
                "people": [],
                "scene_card": "",
            }
            return _save_summary(out)

        latest_frame = enrollment_frame if enrollment_frame is not None else live_frame
        visible_count = n_faces_list[-1] if latest_frame is not None else max_faces
        scene = "单人" if visible_count == 1 else "多人"
        tracks = self._build_tracks(frames)
        if latest_frame is not None:
            latest_faces = {id(face) for face in latest_frame["obs"].get("faces") or ()}
            tracks = [track for track in tracks if id(track["last_face"]) in latest_faces]
        now_ts = float(speech_frames[-1]["ts"])

        eval_tracks: list[dict[str, Any]] = []
        track_order = sorted(
            range(len(tracks)),
            key=lambda ti: (
                0 if tracks[ti].get("avg_emb") else 1,
                abs(float(tracks[ti]["entries"][-1].get("yaw_deg", 0.0))),
                -float(tracks[ti]["entries"][-1].get("face_px", 0.0)),
            ),
        )
        used_person_ids: set[str] = set()
        used_anon_ids: set[str] = set()
        with self._lock:
            pool_live = (self._session_gen == snap_gen)
            used_fallback_labels: set[str] = set(self._anon_pool.keys())
            for ti in track_order:
                tr = tracks[ti]
                all_entries = tr["entries"]
                sp_entries = [e for e in all_entries if speech_cut is None or e["ts"] >= speech_cut]
                if not sp_entries:
                    continue
                med_face_px = float(statistics.median([e["face_px"] for e in sp_entries]))
                tiers = sorted((e["vis_tier"] for e in sp_entries), key=_VISUAL_TIER_RANK.__getitem__)
                vis_tier = tiers[(len(tiers) - 1) // 2]
                reliable = [e for e in sp_entries if e["vis_tier"] != "LOW"]

                yaws = [e["yaw_deg"] for e in reliable]
                pitches = [e["pitch_deg"] for e in reliable]
                mars = [e["inner_mar"] for e in reliable]
                outer_mars = [e["outer_mar"] for e in reliable]

                pose, yaw_deg, max_abs_yaw = _median_pose_from_series(yaws, pitches, vis_tier)
                lip, near_active, lip_act = _classify_lip_series_v2(mars, outer_mars, vis_tier=vis_tier)
                gaze_entries = [e for e in all_entries if e["vis_tier"] != "LOW"]
                gaze_shift = self._detect_gaze_shift(gaze_entries, start_mono, lip, vis_tier)
                allow_upd = (yaw_deg is None) or (abs(float(yaw_deg)) <= 35.0)
                embedding = (
                    self._enrollment_embedding(tr["last_face"])
                    if enrollment_frame is not None else tr.get("avg_emb")
                )
                if pool_live:
                    ident = self._resolve_identity_locked(
                        embedding,
                        now_ts,
                        used_person_ids=used_person_ids,
                        used_anon_ids=used_anon_ids,
                        allow_pool_update=allow_upd,
                        caller_role=caller_role,
                        caller_principal_id=caller_principal_id,
                    )
                else:
                    ident = {"anon_id": "", "person_id": "", "display_name": "", "registered": False, "sim": 0.0}
                is_fb = not bool(ident["anon_id"])
                fb_lbl = ""
                if is_fb:
                    fb_idx = 1
                    while f"访客{fb_idx}" in used_anon_ids or f"访客{fb_idx}" in used_fallback_labels:
                        fb_idx += 1
                    fb_lbl = f"访客{fb_idx}"
                    used_fallback_labels.add(fb_lbl)
                bbox = tr["last_bbox"]
                cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
                side = _describe_frame_side(bbox, img_w)

                eval_tracks.append(
                    {
                        "track_idx": ti,
                        "track_id": ident["anon_id"] or f"unemb_{ti + 1}",
                        "anon_id": ident["anon_id"],
                        "fallback_label": fb_lbl,
                        "is_fallback_anon": is_fb,
                        "person_id": ident["person_id"],
                        "display_name": ident["display_name"],
                        "registered": ident["registered"],
                        "id_sim": ident["sim"],
                        "side": side,
                        "cx": round(cx, 1),
                        "bbox": [round(float(x), 1) for x in bbox],
                        "face_px": round(med_face_px, 1),
                        "vis_tier": vis_tier,
                        "pose": pose,
                        "yaw_deg": yaw_deg,
                        "yaw": round(math.sin(math.radians(yaw_deg)), 3) if yaw_deg is not None else None,
                        "max_abs_yaw": round(math.sin(math.radians(max_abs_yaw)), 3) if max_abs_yaw is not None else None,
                        "max_abs_yaw_deg": max_abs_yaw,
                        "lip": lip,
                        "near_active": near_active,
                        "lip_act": lip_act,
                        "gaze_shift": gaze_shift,
                        "n_frames": len(sp_entries),
                        "avg_emb": embedding,
                    }
                )

        # Sort left-to-right for deterministic slot labeling (#1 left, #2 right)
        eval_tracks.sort(key=lambda t: t["cx"])
        if not eval_tracks:
            out = {
                "cam_on": True,
                "scene": scene,
                "pose": "未知",
                "lip": "未知",
                "vis_tier": "LOW",
                "vis_degraded": "insufficient_tracks",
                "face_px": 0.0,
                "yaw": None,
                "yaw_deg": None,
                "max_abs_yaw": None,
                "lip_act": 0.0,
                "n_recent": len(speech_frames),
                "reason": "insufficient_tracks",
                "all_static": False,
                "mutual_chat": False,
                "gaze_shift_to_robot": False,
                "active_speaker": None,
                "people": [],
                "scene_card": "",
            }
            return _save_summary(out)

        # Select active speaker using Dominant ASD
        active_idx: Optional[int] = None
        reason = "single_face"
        if len(eval_tracks) == 1:
            face = eval_tracks[0]
            if face["lip"] == "同步" and face["vis_tier"] != "LOW":
                active_idx = 0
            else:
                reason = "single_face_far_degraded" if face["vis_tier"] == "LOW" else "single_face_without_lip_sync"
        else:
            ranked = sorted(range(len(eval_tracks)), key=lambda i: eval_tracks[i]["lip_act"], reverse=True)
            top1_i = ranked[0]
            top2_i = ranked[1]
            top1 = eval_tracks[top1_i]
            top2 = eval_tracks[top2_i]
            active_list = [i for i in ranked if eval_tracks[i]["lip"] == "同步"]
            if len(active_list) == 1 and not any(
                eval_tracks[j]["near_active"] for j in ranked if j != active_list[0]
            ):
                active_idx = active_list[0]
                reason = "unique_active_speaker"
            elif top1["lip"] == "同步" and top1["lip_act"] >= 0.90 and top1["lip_act"] >= 1.8 * max(top2["lip_act"], 0.05):
                active_idx = top1_i
                reason = "dominant_active_speaker"
            elif top1["near_active"] and top1["lip_act"] >= 0.72 and top1["lip_act"] >= 2.0 * max(top2["lip_act"], 0.08):
                active_idx = top1_i
                reason = "medium_dominant_speaker"
            else:
                active_idx = None
                reason = "multi_mouth_ambiguous" if len(active_list) >= 2 else "no_unique_lip_speaker"

        mutual_chat = self._detect_mutual_gaze(eval_tracks, active_idx)
        all_static = all(t["lip"] == "静止" for t in eval_tracks) and all(t["vis_tier"] == "HIGH" for t in eval_tracks)

        pose_idx = 0 if len(eval_tracks) == 1 else active_idx
        if pose_idx is not None:
            spk = eval_tracks[pose_idx]
            eff_pose = "侧向旁人" if mutual_chat else spk["pose"]
            eff_lip = spk["lip"]
            eff_tier = spk["vis_tier"]
            eff_face_px = spk["face_px"]
            eff_yaw = spk["yaw"]
            eff_yaw_deg = spk["yaw_deg"]
            eff_max_yaw = spk["max_abs_yaw"]
            eff_lip_act = spk["lip_act"]
            gaze_shift = bool(spk["gaze_shift"]) and (not mutual_chat)
            if mutual_chat:
                reason = "mutual_gaze_chat"
        else:
            # Ambiguous multi-face speaking: if mutual_chat is clearly detected, still protect against false wakeup!
            eff_pose = "侧向旁人" if mutual_chat else "未知"
            eff_lip = "静止" if all_static else "未知"
            eff_tier = max(
                (t["vis_tier"] for t in eval_tracks),
                key=_VISUAL_TIER_RANK.__getitem__,
            )
            eff_face_px = max(t["face_px"] for t in eval_tracks)
            eff_yaw = None
            eff_yaw_deg = None
            eff_max_yaw = None
            eff_lip_act = max(t["lip_act"] for t in eval_tracks)
            gaze_shift = False
            if mutual_chat:
                reason = "mutual_gaze_chat"

        vis_degraded = "far_field" if eff_tier == "LOW" else ("medium_dist" if eff_tier == "MEDIUM" else "")

        people_clean: list[dict[str, Any]] = []
        active_speaker_clean: Optional[dict[str, Any]] = None
        for idx, t in enumerate(eval_tracks):
            is_spk = active_idx is not None and idx == active_idx
            slot_idx = idx + 1
            som_label = f"SPEAKER #{slot_idx}" if is_spk else f"PEER #{slot_idx}"
            item = {
                "slot_idx": slot_idx,
                "track_id": t["track_id"],
                "anon_id": t["anon_id"],
                "person_id": t["person_id"],
                "display_name": t["display_name"],
                "registered": t["registered"],
                "id_sim": t["id_sim"],
                "side": t["side"],
                "bbox": t["bbox"],
                "face_px": t["face_px"],
                "vis_tier": t["vis_tier"],
                "pose": ("侧向旁人" if (is_spk and mutual_chat) else t["pose"]),
                "yaw_deg": t["yaw_deg"],
                "lip": t["lip"],
                "lip_act": t["lip_act"],
                "is_active_speaker": is_spk,
                "som_label": som_label,
                # Keep embedding internal to tracker summary for on-demand binding (stripped in JSON APIs)
                "_embedding": t["avg_emb"],
            }
            people_clean.append(item)
            if is_spk:
                active_speaker_clean = dict(item)

        out = {
            "cam_on": True,
            "scene": scene,
            "pose": eff_pose,
            "lip": eff_lip,
            "vis_tier": eff_tier,
            "vis_degraded": vis_degraded,
            "face_px": eff_face_px,
            "yaw": eff_yaw,
            "yaw_deg": eff_yaw_deg,
            "max_abs_yaw": eff_max_yaw,
            "lip_act": eff_lip_act,
            "n_recent": len(speech_frames),
            "reason": reason,
            "all_static": all_static,
            "mutual_chat": mutual_chat,
            "gaze_shift_to_robot": gaze_shift,
            "active_speaker": active_speaker_clean,
            "people": people_clean,
            "scene_card": "",
        }
        out["summary_ts"] = now_ts
        out["scene_card"] = format_scene_identity_card(out)
        if include_lip_timeline and pool_live:
            out["_lip_timeline"] = self._build_lip_timeline(tracks, eval_tracks, start_mono)
        out["_face_detection_complete"] = all(has_complete_face_detections(f["obs"]) for f in frames)
        return _save_summary(out)

    def get_lip_timeline(
        self,
        *,
        start_mono: Optional[float] = None,
        end_mono: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """Return mouth activity using the same visual associations as the summary."""
        summary = self.get_summary(
            start_mono=start_mono,
            end_mono=end_mono,
            include_lip_timeline=True,
        )
        return summary["_lip_timeline"]

    @staticmethod
    def _build_lip_timeline(
        tracks: list[dict[str, Any]],
        resolved_tracks: list[dict[str, Any]],
        start_mono: Optional[float],
    ) -> list[dict[str, Any]]:
        speech_cut = (float(start_mono) - 0.15) if start_mono is not None else None
        ts_to_active: dict[float, list[str]] = {}
        for resolved in resolved_tracks:
            entries = [
                e for e in tracks[resolved["track_idx"]]["entries"]
                if e["vis_tier"] != "LOW" and (speech_cut is None or e["ts"] >= speech_cut)
            ]
            for idx, entry in enumerate(entries):
                timestamp = float(entry["ts"])
                nearby = [
                    e for e in entries[max(0, idx - 1):idx + 2]
                    if abs(float(e["ts"]) - timestamp) <= 0.35
                ]
                _, moving, _ = _classify_lip_series_v2(
                    [e["inner_mar"] for e in nearby],
                    [e["outer_mar"] for e in nearby],
                )
                if moving:
                    ts_to_active.setdefault(timestamp, []).append(resolved["track_id"])
        return [{"ts": ts, "active_ids": tids} for ts, tids in sorted(ts_to_active.items())]

    def live_observation_is_current(
        self, observation: tuple[float, int, float], *, latest_only: bool = False,
    ) -> bool:
        """Require bounded age and continuous visibility since the captured live frame."""
        observed_ts, tracker_gen, max_age_s = observation
        if time.monotonic() - observed_ts > max_age_s:
            return False
        with self._frame_lock:
            if self._session_gen != tracker_gen or not self.frames:
                return False
            if self._timestamps[-1] == observed_ts:
                return True
            if latest_only:
                return False
            start = bisect.bisect_left(self._timestamps, observed_ts)
            if start == len(self.frames) or self._timestamps[start] != observed_ts:
                return False
            frames = self.frames[start:]
        face_count = len(frames[0]["obs"].get("faces") or ())
        if any(len(f["obs"].get("faces") or ()) != face_count for f in frames[1:]):
            return False
        if face_count == 0:
            return True
        tracks = self._build_tracks(frames)
        if sum(len(track["entries"]) == len(frames) for track in tracks) != face_count:
            return False
        with self._frame_lock:
            return self._session_gen == tracker_gen and bool(self.frames) and self.frames[-1] is frames[-1]

    def evict_forgotten_persons(self, person_ids: Sequence[str]) -> set[str]:
        with self._lock, self._frame_lock:
            forgotten_ids = set(person_ids)
            anon_ids = {
                aid for aid, record in self._anon_pool.items()
                if record.get("person_id") in forgotten_ids or record.get("last_person_id") in forgotten_ids
            }
            for aid in anon_ids:
                del self._anon_pool[aid]
            self._session_gen += 1
            self._last_summary = {}
            if anon_ids:
                self.frames.clear()
                self._timestamps.clear()
            return anon_ids

    def refresh_person_cache(self, caller_role: Optional[str] = None, caller_principal_id: Optional[str] = None) -> None:
        """Re-sync all anonymous pool entries against SQLite person_memory after register/delete."""
        if self.wg is None:
            return
        with self._lock:
            eff_role = self._auth_role if caller_role is None else str(caller_role or "user")
            eff_pid = self._auth_principal_id if caller_principal_id is None else str(caller_principal_id or "")
            for info in self._anon_pool.values():
                emb = info.get("embedding")
                if not emb:
                    continue
                mp, _ = self.wg.match_person(emb, threshold=self.person_match_thr, caller_role=eff_role, caller_principal_id=eff_pid)
                if mp is not None:
                    info["person_id"] = mp["person_id"]
                    info["last_person_id"] = mp["person_id"]
                    info["display_name"] = mp["display_name"]
                else:
                    info["person_id"] = ""
                    info["display_name"] = ""

    def get_last_summary(self) -> dict[str, Any]:
        with self._frame_lock:
            return dict(self._last_summary)

    def bind_person_from_live_view(
        self,
        display_name: str,
        *,
        side_hint: str = "",
        reference_mono: Optional[float] = None,
        preferred_track_id: str = "",
        preferred_anon_id: str = "",
        fallback_embedding: Optional[Sequence[float]] = None,
        required_embedding: Optional[Sequence[float]] = None,
        expected_target_embedding: Optional[Sequence[float]] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_mem_reset_gen: Optional[int] = None,
        max_stale_s: float = 3.0,
        expected_session_gen: Optional[int] = None,
        session_gen_getter: Optional[Any] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
        now_mono: Optional[float] = None,
    ) -> dict[str, Any]:
        """Bind a name to a visible face and verify any supplied utterance-time evidence."""
        if self.wg is None:
            return {"ok": False, "error": "person_memory_store_unavailable"}
        name = str(display_name or "").strip()
        if not name:
            return {"ok": False, "error": "empty_name"}

        def _sess_fence_ok() -> bool:
            if expected_session_gen is None or not callable(session_gen_getter):
                return True
            try:
                cur_sg = session_gen_getter()
            except Exception:
                return False
            return cur_sg is not None and int(cur_sg) == int(expected_session_gen)

        if not _sess_fence_ok():
            return {"ok": False, "error": "session_reset_during_bind", "stale_session": True}

        reference_frame = None
        with self._frame_lock:
            last_fr = self.frames[-1] if self.frames else None
            tracker_gen = self._session_gen
            if side_hint and reference_mono is not None:
                index = bisect.bisect_right(self._timestamps, reference_mono) - 1
                if index >= 0 and reference_mono - self._timestamps[index] <= _ENROLLMENT_REFERENCE_MAX_GAP_S:
                    reference_frame = self.frames[index]
        if last_fr is None:
            return {"ok": False, "error": "no_fresh_person_in_view", "reason": "no_frames"}
        initial_obs = last_fr["obs"]
        if not has_complete_face_detections(initial_obs):
            return {"ok": False, "error": "no_fresh_person_in_view", "reason": "partial_faces_truncated"}
        if not initial_obs.get("faces"):
            return {"ok": False, "error": "no_fresh_person_in_view", "reason": "no_face_in_latest_frame"}
        started_mono = time.monotonic()
        eff_now = started_mono if now_mono is None else float(now_mono)
        if eff_now - float(last_fr["ts"]) > max_stale_s:
            return {"ok": False, "error": "no_fresh_person_in_view", "reason": "stale_frames"}
        enrollment_reid = self._enrollment_reid

        def _needs_reid(frame: dict[str, Any]) -> bool:
            return bool(
                enrollment_reid and frame.get("b64")
                and any(face.get("_reid_keypoints") for face in frame["obs"].get("faces") or ())
            )

        def _prepare_observation(frame: dict[str, Any]) -> dict[str, Any]:
            observation = frame["obs"]
            if enrollment_reid is not None and _needs_reid(frame):
                try:
                    return enrollment_reid(frame["b64"], observation)
                except (OSError, ValueError):
                    pass
            return observation

        initial_obs = _prepare_observation(last_fr)
        if not has_complete_face_detections(initial_obs):
            return {"ok": False, "error": "no_fresh_person_in_view", "reason": "partial_faces_truncated"}
        reference_embedding = None
        if side_hint and reference_mono is not None:
            if reference_frame is None or not has_complete_face_detections(reference_frame["obs"]):
                return {"ok": False, "error": "no_fresh_person_in_view", "reason": "no_reference_face"}
            observation = initial_obs if reference_frame is last_fr else _prepare_observation(reference_frame)
            image_width = int(observation.get("img_w") or 1280)
            reference_faces = [
                face for face in observation.get("faces") or ()
                if side_hint in _describe_frame_side(face["bbox"], image_width)
            ]
            if len(reference_faces) == 1:
                reference_embedding = self._enrollment_embedding(reference_faces[0])
            if not reference_embedding:
                return {"ok": False, "error": "no_fresh_person_in_view", "reason": "no_reference_face"}
        summary = self.get_summary(
            now_mono=eff_now, max_stale_s=max_stale_s, enrollment_frame=last_fr,
            enrollment_observation=initial_obs,
        )
        people = (summary.get("people") or []) if summary.get("cam_on") else []
        if not people:
            return {"ok": False, "error": "no_fresh_person_in_view", "reason": str(summary.get("reason") or "stale_or_empty")}

        target = None
        if side_hint:
            side_matches = [p for p in people if side_hint in str(p.get("side") or "")]
            if not side_matches:
                return {"ok": False, "error": f"side_target_not_found:{side_hint}", "people_count": len(people)}
            if len(side_matches) > 1:
                return {"ok": False, "error": f"side_target_ambiguous:{side_hint}", "people_count": len(people)}
            target = side_matches[0]
        if (not side_hint) and target is None and preferred_anon_id:
            for p in people:
                if p.get("anon_id") == preferred_anon_id:
                    target = p
                    break
        if (not side_hint) and target is None and preferred_track_id:
            for p in people:
                if p.get("track_id") == preferred_track_id or p.get("anon_id") == preferred_track_id:
                    target = p
                    break
        if (not side_hint) and target is None and (not preferred_anon_id) and (not preferred_track_id):
            target = summary.get("active_speaker")
        if (not side_hint) and target is None and (not preferred_anon_id) and (not preferred_track_id) and len(people) == 1:
            target = people[0]

        if target is None:
            return {"ok": False, "error": "no_fresh_person_in_view", "reason": "target_not_visible"}
        emb = target.get("_embedding")
        if not emb:
            return {"ok": False, "error": "no_face_embedding_available", "people_count": len(people)}

        continuity_evidence = (expected_target_embedding, required_embedding, reference_embedding)

        def _matches_evidence(candidate: list[float]) -> bool:
            return all(
                evidence is None or _cosine_vec(candidate, evidence) >= _ENROLLMENT_CONTINUITY_MIN_SIM
                for evidence in continuity_evidence
            )

        if not _matches_evidence(emb):
            return {"ok": False, "error": "pending_identity_target_mismatch"}
        if (
            required_embedding is None and fallback_embedding is not None
            and _cosine_vec(emb, fallback_embedding) < self.anon_match_thr
        ):
            return {"ok": False, "error": "pending_identity_target_mismatch"}

        probed_frame: Optional[dict[str, Any]] = None
        probed_obs: dict[str, Any] = {}
        retry = False

        def _frame_is_fresh(frame: dict[str, Any]) -> bool:
            capture_now = eff_now + (time.monotonic() - started_mono)
            return capture_now - float(frame["ts"]) <= max_stale_s

        def _frame_is_current() -> bool:
            nonlocal retry
            with self._frame_lock:
                if self._session_gen != tracker_gen or not self.frames:
                    return False
                latest = self.frames[-1]
            observation = probed_obs if latest is probed_frame else latest["obs"]
            if not _frame_is_fresh(latest) or not has_complete_face_detections(observation):
                return False
            if latest is not last_fr:
                if latest is not probed_frame and _needs_reid(latest):
                    retry = True
                    return False
                faces = observation.get("faces") or ()
                matches = []
                for face in faces:
                    latest_embedding = self._enrollment_embedding(face)
                    if (
                        latest_embedding and _cosine_vec(emb, latest_embedding) >= _ENROLLMENT_CONTINUITY_MIN_SIM
                        and _matches_evidence(latest_embedding)
                    ):
                        matches.append(face)
                if len(matches) != 1:
                    return False
                if side_hint:
                    img_w = int(observation.get("img_w") or 1280)
                    visible_on_side = [face for face in faces if side_hint in _describe_frame_side(face["bbox"], img_w)]
                    if len(visible_on_side) != 1 or visible_on_side[0] is not matches[0]:
                        return False
            with self._frame_lock:
                if self._session_gen != tracker_gen or not self.frames:
                    return False
                retry = self.frames[-1] is not latest
                return not retry

        frame_stale = False

        def _admit_current_face() -> bool:
            # The store calls this after opening the write transaction. Re-ID runs outside it.
            nonlocal frame_stale
            if not _sess_fence_ok():
                return False
            frame_stale = not _frame_is_current()
            return not frame_stale

        for _ in range(3):
            if not _sess_fence_ok():
                return {"ok": False, "error": "session_reset_during_bind", "stale_session": True}
            with self._frame_lock:
                latest = self.frames[-1] if self._session_gen == tracker_gen and self.frames else None
            if latest is None or not _frame_is_fresh(latest) or not has_complete_face_detections(latest["obs"]):
                return {"ok": False, "error": "no_fresh_person_in_view", "reason": "view_changed"}
            if latest is not last_fr and latest is not probed_frame and _needs_reid(latest):
                probed_frame = latest
                probed_obs = _prepare_observation(latest)
            retry = False
            if _frame_is_current():
                frame_stale = False
                saved = self.wg.upsert_person(
                    display_name=name,
                    embedding=emb,
                    caller_role=caller_role,
                    caller_principal_id=caller_principal_id,
                    expected_mem_reset_gen=expected_mem_reset_gen,
                    session_fence_check=_admit_current_face,
                    session_write_fence=session_write_fence,
                )
                if not frame_stale:
                    break
            if not retry:
                return {"ok": False, "error": "no_fresh_person_in_view", "reason": "view_changed"}
        else:
            return {"ok": False, "error": "no_fresh_person_in_view", "reason": "view_changed"}
        if saved and saved.get("name_collision") and str(caller_role or "").strip().lower() == "admin":
            return {"ok": False, "error": saved["error"], "name_collision": True}
        if not saved or saved.get("aborted") or not saved.get("person_id"):
            return {"ok": False, "error": str((saved or {}).get("aborted") or "person_owned_by_other")}

        bound_aid = str(target.get("anon_id") or "")
        with self._lock:
            if self._session_gen == tracker_gen and bound_aid in self._anon_pool:
                self._anon_pool[bound_aid]["person_id"] = saved["person_id"]
                self._anon_pool[bound_aid]["last_person_id"] = saved["person_id"]
                self._anon_pool[bound_aid]["display_name"] = saved["display_name"]
        return {
            "ok": True,
            "person": saved,
            "bound_side": str((target or {}).get("side") or ""),
            "bound_track_id": str((target or {}).get("track_id") or ""),
            "bound_anon_id": bound_aid,
        }

    def select_keyframes(
        self,
        start_mono: Optional[float] = None,
        *,
        end_mono: Optional[float] = None,
        max_kf: int = 2,
        annotate_som: bool = False,
        summary: Optional[dict[str, Any]] = None,
        max_width: int = 512,
        jpeg_quality: int = 62,
        live_only: bool = False,
    ) -> list[str]:
        """Select compact speech keyframes or the frame bound to a live summary.

        When live_only is set, a missing observation yields no frame.
        """
        live_observation = (summary or {}).get("_live_observation") if start_mono is None and end_mono is None else None
        if live_only and live_observation is None:
            return []
        if live_observation is not None:
            observed_ts, tracker_gen, max_age_s = live_observation
            if time.monotonic() - observed_ts > max_age_s:
                return []
            with self._frame_lock:
                idx = bisect.bisect_left(self._timestamps, observed_ts)
                if self._session_gen != tracker_gen or idx == len(self.frames) or self._timestamps[idx] != observed_ts:
                    return []
                frames = [self.frames[idx]]
            stale = False
        else:
            frames, stale = self._select_window(
                start_mono=start_mono,
                end_mono=end_mono,
                now_mono=None,
                window_s=2.4,
                max_stale_s=3.5,
            )
        if stale or not frames:
            return []
        speech_cut = (float(start_mono) - 0.15) if start_mono is not None else None
        cands = [f for f in frames if speech_cut is None or f["ts"] >= speech_cut] or frames[-3:]

        def _frame_peak_mar(f: dict[str, Any]) -> float:
            flist = f["obs"].get("faces") or []
            if not flist:
                return 0.0
            return max(float(face.get("inner_mar") or 0.0) for face in flist)

        def _frame_sharp_frontal(f: dict[str, Any]) -> float:
            sharp = float(f["obs"].get("sharpness") or 0.0)
            flist = f["obs"].get("faces") or []
            if not flist:
                return sharp * 0.2
            min_yaw = min(abs(float(face.get("yaw_deg") or 0.0)) for face in flist)
            return sharp + max(0.0, 40.0 - min_yaw) * 4.0

        chosen: list[dict[str, Any]] = []
        if len(cands) <= max_kf:
            chosen = list(cands)
        else:
            peak_f = max(cands, key=_frame_peak_mar)
            chosen.append(peak_f)
            if max_kf >= 2:
                others = [f for f in cands if f is not peak_f]
                sharp_f = max(others, key=_frame_sharp_frontal)
                chosen.append(sharp_f)
                chosen.sort(key=lambda f: f["ts"])

        chosen_with_b64 = [f for f in chosen if f.get("b64")]
        b64s: list[str] = []
        if chosen_with_b64:
            summ = summary if summary is not None else self.get_last_summary()
            people = (summ.get("people") or []) if annotate_som else []
            summ_ts = summ.get("summary_ts")
            for f in chosen_with_b64:
                b = str(f["b64"])
                if annotate_som and people:
                    overlay_for_f: list[dict[str, Any]] = []
                    f_faces = (f.get("obs") or {}).get("faces") or []
                    used_pi: set[int] = set()
                    used_fi: set[int] = set()
                    if f_faces:
                        for pi, p in enumerate(people):
                            p_emb = p.get("_embedding")
                            if not p_emb:
                                continue
                            best_fi = -1
                            best_s = -1.0
                            for fi, fc in enumerate(f_faces):
                                if fi in used_fi or not fc.get("embedding"):
                                    continue
                                s = _cosine_vec(p_emb, fc["embedding"])
                                if s > best_s:
                                    best_s = s
                                    best_fi = fi
                            if best_fi >= 0 and best_s >= 0.40:
                                used_pi.add(pi)
                                used_fi.add(best_fi)
                                overlay_for_f.append({**p, "bbox": list(f_faces[best_fi]["bbox"])})
                    rem_pi = [pi for pi in range(len(people)) if pi not in used_pi]
                    rem_fi = [fi for fi in range(len(f_faces)) if fi not in used_fi]
                    if rem_pi and rem_fi:
                        if (summ_ts is None and len(f_faces) <= 1) or (summ_ts is not None and abs(float(f["ts"]) - float(summ_ts)) <= 0.65):
                            pairs_b = sorted(
                                (
                                    (_bbox_iou(people[pi]["bbox"], f_faces[fi]["bbox"]), pi, fi)
                                    for pi in rem_pi
                                    for fi in rem_fi
                                    if people[pi].get("bbox") and f_faces[fi].get("bbox")
                                    and not (people[pi].get("_embedding") and f_faces[fi].get("embedding"))
                                ),
                                reverse=True,
                            )
                            for sc_b, pi, fi in pairs_b:
                                if pi not in used_pi and fi not in used_fi and sc_b >= 0.25:
                                    used_pi.add(pi)
                                    used_fi.add(fi)
                                    overlay_for_f.append({**people[pi], "bbox": list(f_faces[fi]["bbox"])})
                    if overlay_for_f:
                        b64s.append(annotate_som_keyframe(b, overlay_for_f, max_width=max_width, jpeg_quality=jpeg_quality))
                    else:
                        b64s.append(compress_keyframe_b64(b, max_width=max_width, jpeg_quality=jpeg_quality))
                elif max_width > 0:
                    b64s.append(compress_keyframe_b64(b, max_width=max_width, jpeg_quality=jpeg_quality))
                else:
                    b64s.append(b)
        return b64s[:max_kf]


def strip_private_summary_fields(summary: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-safe summary copy without raw embeddings or private internal fields."""
    out = {k: v for k, v in summary.items() if not str(k).startswith("_")}
    if isinstance(out.get("active_speaker"), dict):
        out["active_speaker"] = {k: v for k, v in out["active_speaker"].items() if not k.startswith("_")}
    if isinstance(out.get("people"), list):
        out["people"] = [
            {k: v for k, v in p.items() if not k.startswith("_")} if isinstance(p, dict) else p
            for p in out["people"]
        ]
    return out
