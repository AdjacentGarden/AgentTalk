#!/usr/bin/env python3
"""Zero-biometric CPU ONNX multi-face visual perception & speech-aligned short-term tracker.

Models (under /data0/rundong/voice-lab/smart_duplex_vision/vision_onnx/):
  - det_500m.onnx  (SCRFD-500M face detector + 5 keypoints, 320x320 -> ~5-7 ms)
  - 2d106det.onnx  (106-pt 2D landmarks, 192x192 BGR crop -> ~4.5 ms per face)

Hard privacy & robustness invariants:
  - ZERO face identity recognition (`w600k_mbf.onnx` is NEVER loaded) and ZERO voiceprint.
  - Frames are inserted strictly in capture-timestamp order (`ts_mono`), preventing async out-of-order overwrites.
  - Visual summaries align strictly to the voiced speech interval `[start_mono, end_mono]` (excluding trailing silence).
  - Conservative multi-face policy: when >K faces exist (partial tracking), faces cross/overlap, frames expire,
    or >=2 mouths are active simultaneously, `pose` and `lip` fall back to `未知` rather than guessing the front face.
  - All-static lip detection is exposed ONLY as a diagnostic `silent_lip_shadow` field (not an L1 hard block).
"""
from __future__ import annotations

import bisect
from collections import Counter
import io
import math
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image


def _bbox_iou(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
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


class VisionPerceptionEngine:
    """Thread-safe CPU ONNX visual feature extractor (zero-biometric multi-face pose & MAR)."""

    def __init__(
        self,
        onnx_dir: str | Path,
        det_input_size: int = 320,
        num_threads: int = 2,
        max_tracked_faces: int = 3,
        min_face_area_ratio: float = 0.0025,
        min_face_px: float = 24.0,
    ) -> None:
        self.onnx_dir = Path(onnx_dir)
        self.det_input_size = int(det_input_size)
        self.max_tracked_faces = int(max_tracked_faces)
        self.min_face_area_ratio = float(min_face_area_ratio)
        self.min_face_px = float(min_face_px)

        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.det_sess = ort.InferenceSession(
            str(self.onnx_dir / "det_500m.onnx"), sess_options=so, providers=["CPUExecutionProvider"]
        )
        self.kps106_sess = ort.InferenceSession(
            str(self.onnx_dir / "2d106det.onnx"), sess_options=so, providers=["CPUExecutionProvider"]
        )
        self.det_in_name = self.det_sess.get_inputs()[0].name
        self.kps_in_name = self.kps106_sess.get_inputs()[0].name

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

    def detect_faces(self, img: Image.Image, score_thr: float = 0.48, nms_thr: float = 0.40) -> list[dict[str, Any]]:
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
            bp = outs[idx + 3][pos] * s
            kp = outs[idx + 6][pos] * s
            c = centers_all[idx][pos]
            x1 = c[:, 0] - bp[:, 0]
            y1 = c[:, 1] - bp[:, 1]
            x2 = c[:, 0] + bp[:, 2]
            y2 = c[:, 1] + bp[:, 3]
            bboxes_list.append(np.stack([x1, y1, x2, y2], axis=-1) / det_scale)
            scores_list.append(scores[pos])
            kpss = kp.reshape(-1, 5, 2)
            kpss[:, :, 0] += c[:, 0:1]
            kpss[:, :, 1] += c[:, 1:2]
            kpss_list.append(kpss / det_scale)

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
            xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
            yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
            xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
            yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            area_i = max(0.0, boxes[i, 2] - boxes[i, 0]) * max(0.0, boxes[i, 3] - boxes[i, 1])
            area_o = np.maximum(0.0, boxes[order[1:], 2] - boxes[order[1:], 0]) * np.maximum(
                0.0, boxes[order[1:], 3] - boxes[order[1:], 1]
            )
            ovr = inter / np.maximum(area_i + area_o - inter, 1e-6)
            order = order[1:][ovr <= nms_thr]

        img_area = float(max(W * H, 1))
        faces: list[dict[str, Any]] = []
        for idx in keep:
            b = boxes[idx]
            fw = max(0.0, float(b[2] - b[0]))
            fh = max(0.0, float(b[3] - b[1]))
            area = fw * fh
            if min(fw, fh) < self.min_face_px or (area / img_area) < self.min_face_area_ratio:
                continue
            faces.append({"bbox": b, "score": float(sc[idx]), "kps5": kpss[idx], "area": area})
        faces.sort(key=lambda f: f["area"] * f["score"], reverse=True)
        return faces

    def compute_pose_and_mar(self, img: Image.Image, bbox: np.ndarray, kps5: np.ndarray) -> dict[str, Any]:
        le, re, nose, lm, rm = kps5
        eye_dx = float(re[0] - le[0])
        eye_dy = float(re[1] - le[1])
        eye_dist = math.hypot(eye_dx, eye_dy)
        eye_mid_x = 0.5 * float(le[0] + re[0])
        eye_mid_y = 0.5 * float(le[1] + re[1])
        mouth_mid_y = 0.5 * float(lm[1] + rm[1])

        yaw_ratio = (float(nose[0]) - eye_mid_x) / max(eye_dist, 1.0)
        pitch_ratio = (float(nose[1]) - eye_mid_y) / max(mouth_mid_y - eye_mid_y, 1.0)

        w, h = float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1])
        cx, cy = 0.5 * float(bbox[0] + bbox[2]), 0.5 * float(bbox[1] + bbox[3])
        s106 = 192.0 / (max(w, h, 10.0) * 1.5)
        M106 = np.array([[s106, 0.0, 96.0 - s106 * cx], [0.0, s106, 96.0 - s106 * cy], [0.0, 0.0, 1.0]])
        coef = tuple(np.linalg.inv(M106)[:2].ravel())
        crop106 = img.transform((192, 192), Image.Transform.AFFINE, coef, resample=Image.BILINEAR)
        bgr = np.asarray(crop106, dtype=np.float32)[:, :, ::-1]
        x106 = np.ascontiguousarray(bgr.transpose(2, 0, 1))[None, :, :, :]

        with self._lock:
            raw106 = self.kps106_sess.run(None, {self.kps_in_name: x106})[0][0].reshape(-1, 2)

        pts = (
            np.stack([(raw106[:, 0] + 1.0) * 96.0, (raw106[:, 1] + 1.0) * 96.0], axis=-1)
            - np.array([M106[0, 2], M106[1, 2]])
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

        le106, re106, nose106 = pts[38], pts[88], pts[86]
        mouth_mid_y106 = 0.5 * float(pts[52][1] + pts[61][1])
        eye_mid_y106 = 0.5 * float(le106[1] + re106[1])
        ed106 = float(np.linalg.norm(re106 - le106))
        yaw106 = (float(nose106[0]) - 0.5 * float(le106[0] + re106[0])) / max(ed106, 1.0)
        pitch106 = (float(nose106[1]) - eye_mid_y106) / max(mouth_mid_y106 - eye_mid_y106, 1.0)
        eff_yaw = 0.5 * yaw_ratio + 0.5 * yaw106
        eff_pitch = 0.4 * pitch_ratio + 0.6 * pitch106

        if abs(eff_yaw) >= 0.65:  # widened from 0.50 -> 0.65 for larger side-head tolerance
            pose = "侧向旁人"
        elif eff_pitch >= 0.73 or abs(eff_yaw) >= 0.28:
            pose = "低头微偏"
        else:
            pose = "正视"

        return {
            "pose": pose,
            "yaw_ratio": round(eff_yaw, 3),
            "pitch_ratio": round(eff_pitch, 3),
            "inner_mar": round(inner_mar, 4),
            "outer_mar": round(outer_mar, 4),
        }

    @staticmethod
    def _compute_sharpness(img: Image.Image) -> float:
        """Fast pure-numpy Laplacian variance on a 160x120 grayscale thumbnail (<0.3ms)."""
        gray = np.asarray(img.convert("L").resize((160, 120), Image.BILINEAR), dtype=np.float32)
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        return round(float(np.var(lap)), 2)

    def analyze_jpeg(self, jpeg_bytes: bytes) -> dict[str, Any]:
        t0 = time.perf_counter()
        im_raw = Image.open(io.BytesIO(jpeg_bytes))
        w_i, h_i = im_raw.size
        if w_i <= 0 or h_i <= 0 or w_i > 2048 or h_i > 2048 or (w_i * h_i) > (1920 * 1080):
            raise ValueError(f"image_dimensions_too_large:{w_i}x{h_i}")
        img = im_raw.convert("RGB")
        sharpness = self._compute_sharpness(img)
        faces = self.detect_faces(img)
        n_faces = len(faces)
        if n_faces == 0:
            return {
                "n_faces": 0,
                "scene": "无人遮挡",
                "truncated": False,
                "faces": [],
                "pose": "未知",
                "inner_mar": None,
                "outer_mar": None,
                "sharpness": sharpness,
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if n_faces > self.max_tracked_faces:
            # Only partial faces would be processed -> refuse to guess who spoke.
            return {
                "n_faces": n_faces,
                "scene": "多人",
                "truncated": True,
                "faces": [],
                "pose": "未知",
                "inner_mar": None,
                "outer_mar": None,
                "sharpness": sharpness,
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        per_face: list[dict[str, Any]] = []
        for f in faces:
            pm = self.compute_pose_and_mar(img, f["bbox"], f["kps5"])
            per_face.append(
                {
                    "bbox": [round(float(x), 1) for x in f["bbox"].tolist()],
                    "score": round(f["score"], 3),
                    "area": round(f["area"], 1),
                    "pose": pm["pose"],
                    "yaw_ratio": pm["yaw_ratio"],
                    "pitch_ratio": pm["pitch_ratio"],
                    "inner_mar": pm["inner_mar"],
                    "outer_mar": pm["outer_mar"],
                }
            )

        primary = per_face[0]
        return {
            "n_faces": n_faces,
            "scene": "单人" if n_faces == 1 else "多人",
            "truncated": False,
            "faces": per_face,
            "pose": primary["pose"] if n_faces == 1 else "未知",
            "inner_mar": primary["inner_mar"] if n_faces == 1 else None,
            "outer_mar": primary["outer_mar"] if n_faces == 1 else None,
            "sharpness": sharpness,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def _classify_lip_series(mars: list[float], outer_mars: list[float]) -> tuple[str, bool, float]:
    """Return (lip_state, near_active, activity_score) for one tracked face's MAR series."""
    if len(mars) < 2:
        return "未知", False, 0.0
    in_range = max(mars) - min(mars)
    out_range = (max(outer_mars) - min(outer_mars)) if len(outer_mars) >= 2 else 0.0
    in_std = float(np.std(mars))
    max_in = max(mars)
    activity = max(in_range / 0.032, out_range / 0.038, in_std / 0.013, max_in / 0.16)

    if in_range >= 0.032 or out_range >= 0.038 or in_std >= 0.013 or max_in >= 0.16:
        return "同步", True, round(activity, 3)
    # Require >=5 valid frames (~0.8-1.2s) before declaring 静止 so short follow-ups never get falsely killed
    if len(mars) >= 5 and in_range < 0.024 and out_range < 0.030 and max_in < 0.135:
        return "静止", False, round(activity, 3)
    near_active = (in_range >= 0.025 or out_range >= 0.031 or in_std >= 0.010 or max_in >= 0.14)
    return "未知", near_active, round(activity, 3)


def _majority_pose(poses: list[str]) -> str:
    valid = [p for p in poses if p in ("正视", "低头微偏", "侧向旁人")]
    if not valid:
        return "未知"
    counts = Counter(valid)
    top_pose, top_cnt = counts.most_common(1)[0]
    if len(counts) > 1:
        second_cnt = counts.most_common(2)[1][1]
        if top_cnt == second_cnt:
            return valid[-1]
    return top_pose


class SessionVisualTracker:
    """Timestamp-ordered JPEG ring buffer + speech-aligned multi-face IoU lip/pose aggregator."""

    def __init__(self, max_frames: int = 16, max_history_s: float = 5.0) -> None:
        self.max_frames = int(max_frames)
        self.max_history_s = float(max_history_s)
        self.frames: list[dict[str, Any]] = []
        self._timestamps: list[float] = []
        self._lock = threading.Lock()

    def reset_session(self) -> None:
        with self._lock:
            self.frames.clear()

    def push_frame(self, ts_mono: float, b64_jpeg: str, obs: dict[str, Any]) -> None:
        """Insert frame strictly sorted by capture timestamp `ts_mono`."""
        ts = float(ts_mono)
        with self._lock:
            if self._timestamps and ts < self._timestamps[-1] - self.max_history_s:
                return
            idx = bisect.bisect_right(self._timestamps, ts)
            self._timestamps.insert(idx, ts)
            self.frames.insert(idx, {"ts": ts, "b64": b64_jpeg, "obs": obs})
            cutoff = self._timestamps[-1] - self.max_history_s
            while len(self.frames) > self.max_frames or (self._timestamps and self._timestamps[0] < cutoff):
                self._timestamps.pop(0)
                self.frames.pop(0)

    def _select_window(
        self,
        *,
        start_mono: float | None,
        end_mono: float | None,
        now_mono: float | None,
        window_s: float,
        max_stale_s: float,
    ) -> tuple[list[dict[str, Any]], bool]:
        ref_end = float(end_mono if end_mono is not None else (now_mono if now_mono is not None else time.monotonic()))
        with self._lock:
            all_frames = list(self.frames)

        if not all_frames:
            return [], True

        if start_mono is not None:
            w_start = max(float(start_mono) - 0.18, ref_end - max(window_s, 2.4))
            w_end = ref_end + 0.10
            recent = [f for f in all_frames if w_start <= f["ts"] <= w_end]
        else:
            recent = [f for f in all_frames if (ref_end - window_s) <= f["ts"] <= (ref_end + 0.10)]

        if not recent:
            prior = [f for f in all_frames if f["ts"] <= ref_end + 0.10]
            if prior and (ref_end - prior[-1]["ts"]) <= max_stale_s:
                return [prior[-1]], False
            return [], True

        if (ref_end - recent[-1]["ts"]) > max_stale_s:
            return [], True
        return recent, False

    def _summarize_tracks(self, multi_frames: list[dict[str, Any]]) -> dict[str, Any]:
        """Short-term IoU tracking over multi-face frames (zero identity, conservative fallback)."""
        if any(f["obs"].get("truncated") for f in multi_frames):
            return {"pose": "未知", "lip": "未知", "reason": "partial_faces_truncated", "all_static": False}

        # Detect face bbox crossover / heavy occlusion within any frame
        for f in multi_frames:
            flist = f["obs"].get("faces") or []
            for i in range(len(flist)):
                for j in range(i + 1, len(flist)):
                    if _bbox_iou(flist[i]["bbox"], flist[j]["bbox"]) > 0.25:
                        return {"pose": "未知", "lip": "未知", "reason": "face_crossover", "all_static": False}

        # Greedy IoU association across consecutive frames
        tracks: list[dict[str, Any]] = []
        for f in multi_frames:
            flist = f["obs"].get("faces") or []
            if not flist:
                continue
            if not tracks:
                for face in flist:
                    tracks.append(
                        {
                            "last_bbox": face["bbox"],
                            "last_ts": f["ts"],
                            "poses": [face["pose"]],
                            "inner_mars": [face["inner_mar"]],
                            "outer_mars": [face["outer_mar"]],
                            "yaws": [float(face["yaw_ratio"])] if face.get("yaw_ratio") is not None else [],
                        }
                    )
                continue

            # Compute pairwise IoU matrix between active tracks and current detections
            pairs: list[tuple[float, int, int]] = []
            for ti, tr in enumerate(tracks):
                if (f["ts"] - tr["last_ts"]) > 0.9:
                    continue
                for fi, face in enumerate(flist):
                    iou = _bbox_iou(tr["last_bbox"], face["bbox"])
                    if iou >= 0.30:
                        pairs.append((iou, ti, fi))
            pairs.sort(reverse=True)

            # Check for ambiguous close-tie matching
            used_t: set[int] = set()
            used_f: set[int] = set()
            for iou, ti, fi in pairs:
                if ti in used_t or fi in used_f:
                    continue
                # If another track/face has almost identical high IoU -> crossing ambiguity
                competitors = [
                    p[0] for p in pairs
                    if ((p[1] == ti and p[2] != fi) or (p[2] == fi and p[1] != ti)) and p[0] >= iou - 0.12
                ]
                if competitors:
                    return {"pose": "未知", "lip": "未知", "reason": "track_ambiguous", "all_static": False}
                tr = tracks[ti]
                face = flist[fi]
                tr["last_bbox"] = face["bbox"]
                tr["last_ts"] = f["ts"]
                tr["poses"].append(face["pose"])
                tr["inner_mars"].append(face["inner_mar"])
                tr["outer_mars"].append(face["outer_mar"])
                if face.get("yaw_ratio") is not None:
                    tr.setdefault("yaws", []).append(float(face["yaw_ratio"]))
                used_t.add(ti)
                used_f.add(fi)

            for fi, face in enumerate(flist):
                if fi not in used_f:
                    tracks.append(
                        {
                            "last_bbox": face["bbox"],
                            "last_ts": f["ts"],
                            "poses": [face["pose"]],
                            "inner_mars": [face["inner_mar"]],
                            "outer_mars": [face["outer_mar"]],
                            "yaws": [float(face["yaw_ratio"])] if face.get("yaw_ratio") is not None else [],
                        }
                    )

        eval_tracks = []
        for tr in tracks:
            if len(tr["inner_mars"]) < 2:
                continue
            lip, near_active, act = _classify_lip_series(tr["inner_mars"], tr["outer_mars"])
            yaws_t = tr.get("yaws") or []
            eval_tracks.append(
                {
                    "n": len(tr["inner_mars"]),
                    "pose": _majority_pose(tr["poses"]),
                    "lip": lip,
                    "near_active": near_active,
                    "activity": act,
                    "yaw": round(sum(yaws_t) / len(yaws_t), 3) if yaws_t else None,
                    "max_abs_yaw": round(max(abs(y) for y in yaws_t), 3) if yaws_t else None,
                }
            )

        if not eval_tracks:
            return {"pose": "未知", "lip": "未知", "reason": "insufficient_track_len", "all_static": False}

        active = [t for t in eval_tracks if t["lip"] == "同步"]
        near = [t for t in eval_tracks if t["lip"] == "未知" and t["near_active"]]

        if len(active) >= 2:
            return {"pose": "未知", "lip": "未知", "reason": "multi_mouth_active", "all_static": False}
        if len(active) == 1:
            if near:
                return {"pose": "未知", "lip": "未知", "reason": "ambiguous_second_mouth", "all_static": False}
            return {
                "pose": active[0]["pose"],
                "lip": "同步",
                "reason": "single_active_speaker",
                "all_static": False,
                "yaw": active[0]["yaw"],
                "max_abs_yaw": active[0]["max_abs_yaw"],
                "lip_act": active[0]["activity"],
                "n_lip": active[0]["n"],
            }

        max_faces_seen = max(f["obs"]["n_faces"] for f in multi_frames)
        if len(eval_tracks) >= max_faces_seen and all(t["lip"] == "静止" and t["n"] >= 5 for t in eval_tracks):
            uniq_poses = {t["pose"] for t in eval_tracks}
            pose_out = next(iter(uniq_poses)) if len(uniq_poses) == 1 else "未知"
            top_t = max(eval_tracks, key=lambda t: t["n"])
            return {
                "pose": pose_out,
                "lip": "静止",
                "reason": "all_faces_static",
                "all_static": True,
                "yaw": top_t["yaw"],
                "max_abs_yaw": top_t["max_abs_yaw"],
                "lip_act": max(t["activity"] for t in eval_tracks),
                "n_lip": top_t["n"],
            }

        return {"pose": "未知", "lip": "未知", "reason": "lip_uncertain", "all_static": False}

    def get_summary(
        self,
        *,
        start_mono: float | None = None,
        end_mono: float | None = None,
        now_mono: float | None = None,
        window_s: float = 1.8,
        max_stale_s: float = 1.5,
    ) -> dict[str, Any]:
        recent, stale = self._select_window(
            start_mono=start_mono,
            end_mono=end_mono,
            now_mono=now_mono,
            window_s=window_s,
            max_stale_s=max_stale_s,
        )
        if stale or not recent:
            return {
                "scene": "无人遮挡",
                "pose": "未知",
                "lip": "未知",
                "n_recent": 0,
                "stale": True,
                "reason": "expired_or_empty",
                "all_faces_static": False,
            }

        n_faces_list = [f["obs"]["n_faces"] for f in recent]
        if max(n_faces_list) == 0:
            return {
                "scene": "无人遮挡",
                "pose": "未知",
                "lip": "未知",
                "n_recent": len(recent),
                "stale": False,
                "reason": "no_face",
                "all_faces_static": False,
            }

        # If speech window ended with 0 faces in >=2 trailing frames (person walked away)
        if n_faces_list[-1] == 0 and (len(n_faces_list) == 1 or n_faces_list[-2] == 0):
            return {
                "scene": "无人遮挡",
                "pose": "未知",
                "lip": "未知",
                "n_recent": len(recent),
                "stale": False,
                "reason": "person_left",
                "all_faces_static": False,
            }

        if any(n > 1 for n in n_faces_list):
            multi_frames = [f for f in recent if f["obs"]["n_faces"] >= 1]
            res = self._summarize_tracks(multi_frames)
            return {
                "scene": "多人",
                "pose": res["pose"],
                "lip": res["lip"],
                "n_recent": len(recent),
                "stale": False,
                "reason": res["reason"],
                "all_faces_static": bool(res["all_static"]),
                "last_obs_ms": recent[-1]["obs"].get("ms"),
                "yaw": res.get("yaw"),
                "max_abs_yaw": res.get("max_abs_yaw"),
                "lip_act": res.get("lip_act"),
                "n_lip": res.get("n_lip", 0),
            }

        # Clean single-face window
        single_obs = [f["obs"] for f in recent if f["obs"]["n_faces"] == 1 and f["obs"].get("faces")]
        if not single_obs:
            return {
                "scene": "无人遮挡",
                "pose": "未知",
                "lip": "未知",
                "n_recent": len(recent),
                "stale": False,
                "reason": "no_valid_single",
                "all_faces_static": False,
            }

        poses = [o["faces"][0]["pose"] for o in single_obs]
        mars = [o["faces"][0]["inner_mar"] for o in single_obs if o["faces"][0].get("inner_mar") is not None]
        outer_mars = [o["faces"][0]["outer_mar"] for o in single_obs if o["faces"][0].get("outer_mar") is not None]
        yaws = [float(o["faces"][0]["yaw_ratio"]) for o in single_obs if o["faces"][0].get("yaw_ratio") is not None]
        pose = _majority_pose(poses)
        lip, _, lip_act = _classify_lip_series(mars, outer_mars)
        all_static = (lip == "静止" and len(mars) >= 5)
        return {
            "scene": "单人",
            "pose": pose,
            "lip": lip,
            "n_recent": len(recent),
            "stale": False,
            "reason": "single_face",
            "all_faces_static": all_static,
            "last_obs_ms": single_obs[-1].get("ms"),
            "yaw": round(sum(yaws) / len(yaws), 3) if yaws else None,
            "max_abs_yaw": round(max(abs(y) for y in yaws), 3) if yaws else None,
            "lip_act": lip_act,
            "n_lip": len(mars),
        }

    def select_keyframes(
        self,
        start_mono: float,
        end_mono: float | None = None,
        max_kf: int = 2,
        max_stale_s: float = 2.0,
    ) -> list[str]:
        """Select 1..max_kf sharpest JPEG base64 frames across the speech window."""
        with self._lock:
            all_frames = list(self.frames)
        if not all_frames:
            return []
        ref_end = float(end_mono) if end_mono is not None else max(float(start_mono), float(all_frames[-1]["ts"]))
        max_age = max(0.5, float(max_stale_s))
        fresh_frames = [
            f
            for f in all_frames
            if (ref_end - float(f.get("ts", 0.0))) <= max_age and float(f.get("ts", 0.0)) <= (ref_end + 0.50)
        ]
        if not fresh_frames:
            return []
        in_burst = [f for f in fresh_frames if (start_mono - 0.50) <= f["ts"] <= (ref_end + 0.15)]
        pool = in_burst if in_burst else fresh_frames[-2:]
        if len(pool) <= max_kf:
            return [f["b64"] for f in pool]
        # Split speech window into early/late halves and pick the sharpest frame from each half
        # to avoid motion blur when users raise/lower hands or objects while talking.
        mid = len(pool) // 2
        early = max(pool[:mid], key=lambda f: float(f.get("obs", {}).get("sharpness", 0.0)))
        late = max(pool[mid:], key=lambda f: float(f.get("obs", {}).get("sharpness", 0.0)))
        if max_kf == 1:
            best = early if float(early.get("obs", {}).get("sharpness", 0.0)) >= float(late.get("obs", {}).get("sharpness", 0.0)) else late
            return [best["b64"]]
        return [early["b64"], late["b64"]]
