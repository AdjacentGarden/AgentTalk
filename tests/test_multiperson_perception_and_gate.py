"""Acceptance & Adversarial Tests for Multi-Person Perception, Natural Person Memory,
3D Head Pose, Distance Confidence Tiering, Adaptive SNR L1, and Engagement Hysteresis (S1-S6).
"""
from __future__ import annotations

import base64
import io
import math
import pathlib
import random
import tempfile
import unittest

from embodied_skill_runtime.visual_perception_v2 import (
    SessionVisualTrackerV2,
    annotate_som_keyframe,
    classify_visual_tier,
    format_scene_identity_card,
    solve_head_pose_3d,
    strip_private_summary_fields,
)
from embodied_skill_runtime.voice_policy import (
    AdaptiveNoiseFloor,
    EngagementHysteresis,
    evaluate_l1_acoustic_gate,
    parse_natural_identity_intent,
)
from embodied_skill_runtime.world_memory import (
    HardwareStateBlackboard,
    WorldBlackboard,
    WorldGraphStore,
)


def _make_unit_vec(seed: int, dim: int = 512) -> list[float]:
    rng = random.Random(seed)
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in v)) + 1e-12
    return [x / norm for x in v]


def _perturb_vec(base: list[float], noise_scale: float, seed: int) -> list[float]:
    rng = random.Random(seed)
    v = [x + noise_scale * rng.gauss(0.0, 1.0) for x in base]
    norm = math.sqrt(sum(x * x for x in v)) + 1e-12
    return [x / norm for x in v]


def _make_dummy_jpeg_b64(w: int = 640, h: int = 360) -> str:
    try:
        from PIL import Image
    except Exception:
        return ""
    img = Image.new("RGB", (w, h), color=(30, 40, 55))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _synthetic_kps5(*, yaw_deg: float = 0.0, roll_deg: float = 0.0, scale: float = 1.0) -> list[list[float]]:
    """Generate clean 5-pt face landmarks (le, re, nose, lm, rm) for synthetic 3D yaw/roll."""
    base = [
        [-32.0 * scale, -30.0 * scale],  # le
        [32.0 * scale, -30.0 * scale],   # re
        [0.0, 0.0],                      # nose
        [-24.0 * scale, 28.0 * scale],   # lm
        [24.0 * scale, 28.0 * scale],    # rm
    ]
    rad_y = math.radians(yaw_deg)
    pts = [[p[0] * math.cos(rad_y), p[1]] for p in base]
    pts[2][0] += 30.0 * scale * math.sin(rad_y)

    rad_r = math.radians(roll_deg)
    cr, sr = math.cos(rad_r), math.sin(rad_r)
    return [[cr * p[0] - sr * p[1] + 640.0, sr * p[0] + cr * p[1] + 360.0] for p in pts]


class TestMultiPersonPerceptionAndGate(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = pathlib.Path(self._tmp.name) / "world_v2.sqlite"
        self.wg = WorldGraphStore(self.db_path)
        self.hw_bb = HardwareStateBlackboard()
        self.bb = WorldBlackboard(self.wg, self.hw_bb)

    def tearDown(self) -> None:
        self.wg.close()
        self._tmp.cleanup()

    def test_01_sqlite_person_memory_multi_centroid_persistence_and_forget(self) -> None:
        """Multi-centroid SQLite person_memory supports natural upsert, angle drift matching, reboot persistence & forget."""
        v_ming = _make_unit_vec(101)
        v_hong = _make_unit_vec(202)
        p1 = self.wg.upsert_person("小明", v_ming)
        p2 = self.wg.upsert_person("小红", v_hong)
        self.assertTrue(p1["person_id"].startswith("per_"))
        self.assertEqual(p1["centroid_count"], 1)
        self.assertEqual(len(self.wg.list_persons()), 2)

        # Add a second distinct angle centroid for 小明 (cos < 0.82)
        v_ming_side = _perturb_vec(v_ming, 0.04, seed=103)
        p1_upd = self.wg.upsert_person("小明", v_ming_side, merge_cos=0.95)
        self.assertEqual(p1_upd["person_id"], p1["person_id"])
        self.assertEqual(p1_upd["centroid_count"], 2)

        # Slight perturbation matches 小明 cleanly
        m, sim = self.wg.match_person(_perturb_vec(v_ming, 0.02, seed=104), threshold=0.45)
        self.assertIsNotNone(m)
        self.assertEqual(m["display_name"], "小明")
        self.assertGreater(sim, 0.80)

        # Unrelated unknown face must NOT match
        m_unk, _ = self.wg.match_person(_make_unit_vec(999), threshold=0.45)
        self.assertIsNone(m_unk)

        # Persist across full SQLite reopen
        self.wg.close()
        self.wg = WorldGraphStore(self.db_path)
        m2, _ = self.wg.match_person(_perturb_vec(v_hong, 0.02, seed=205), threshold=0.45)
        self.assertIsNotNone(m2)
        self.assertEqual(m2["display_name"], "小红")

        # Forget 小红 cleanly
        self.assertTrue(self.wg.forget_person("小红"))
        m3, _ = self.wg.match_person(v_hong, threshold=0.45)
        self.assertIsNone(m3)

        # Closed DB safety
        self.wg.close()
        self.assertEqual(self.wg.list_persons(), [])
        self.assertEqual(self.wg.match_person(v_ming), (None, -1.0))
        self.assertFalse(self.wg.forget_person("小明"))

    def test_02_zero_preregistration_active_speaker_som_and_lazy_natural_bind(self) -> None:
        """S1 + S2: Unregistered 2-person scene identifies left active speaker + SoM + lazy natural bind -> named recognition."""
        tracker = SessionVisualTrackerV2(wg=self.wg)
        v_left = _make_unit_vec(11)
        v_right = _make_unit_vec(22)
        dummy_jpg = _make_dummy_jpeg_b64(1280, 720)

        # Push 6 frames (~1.0s): Left person actively talking (MAR 0.04 -> 0.22 -> 0.06), Right person silent (MAR ~0.04)
        mars_left = [0.04, 0.14, 0.23, 0.11, 0.21, 0.06]
        for i, m_l in enumerate(mars_left):
            ts = 100.0 + i * 0.165
            obs = {
                "img_w": 1280,
                "img_h": 720,
                "n_faces": 2,
                "sharpness": 120.0 + i,
                "faces": [
                    {
                        "bbox": [180.0, 180.0, 320.0, 340.0],
                        "score": 0.94,
                        "face_px": 140.0,
                        "vis_tier": "HIGH",
                        "pose": "正视",
                        "yaw_deg": 4.0,
                        "pitch_deg": 2.0,
                        "inner_mar": m_l,
                        "outer_mar": m_l + 0.05,
                        "embedding": _perturb_vec(v_left, 0.01, seed=300 + i),
                    },
                    {
                        "bbox": [820.0, 180.0, 960.0, 340.0],
                        "score": 0.93,
                        "face_px": 140.0,
                        "vis_tier": "HIGH",
                        "pose": "正视",
                        "yaw_deg": -3.0,
                        "pitch_deg": 1.0,
                        "inner_mar": 0.045,
                        "outer_mar": 0.09,
                        "embedding": _perturb_vec(v_right, 0.01, seed=400 + i),
                    },
                ],
            }
            tracker.push_frame(ts, dummy_jpg, obs)

        summ = tracker.get_summary(start_mono=100.0, end_mono=100.9)
        self.assertEqual(summ["scene"], "多人")
        self.assertEqual(summ["pose"], "正视")
        self.assertEqual(summ["lip"], "同步")
        self.assertFalse(summ["mutual_chat"])
        spk = summ["active_speaker"]
        self.assertIsNotNone(spk)
        self.assertEqual(spk["side"], "画面左侧")
        self.assertFalse(spk["registered"])
        self.assertIn("画面左侧", summ["scene_card"])
        self.assertIn("★正在说话", summ["scene_card"])
        self.assertIn("怎么称呼", summ["scene_card"])

        # Public stripped summary must NOT leak raw 512-d _embedding
        pub = strip_private_summary_fields(summ)
        self.assertNotIn("_embedding", pub["active_speaker"])

        # SoM keyframe rendering must return valid modified JPEG bytes when PIL is present
        kfs = tracker.select_keyframes(100.0, end_mono=100.9, max_kf=2, annotate_som=True, summary=summ)
        if dummy_jpg:
            self.assertGreaterEqual(len(kfs), 1)
            self.assertNotEqual(kfs[0], dummy_jpg, "SoM keyframe must draw green/gray bounding overlay!")
            raw_out = base64.b64decode(kfs[0])
            self.assertTrue(raw_out.startswith(b"\xff\xd8"))

        # Simulate lazy natural registration after "你知道现在是谁在跟你说话吗" (bare name reply without "我叫")
        self.bb.set_pending_identity_bind(track_id=spk["track_id"], side=spk["side"], embedding=spk["_embedding"], ttl_s=30.0)
        pending = self.bb.get_pending_identity_bind()
        self.assertIsNotNone(pending)
        parsed_lazy = parse_natural_identity_intent("老王就行", has_pending_bind=True)
        self.assertEqual(parsed_lazy["action"], "lazy_bind")
        self.assertEqual(parsed_lazy["name"], "老王")

        res_l = tracker.bind_person_from_live_view(
            parsed_lazy["name"],
            preferred_track_id=pending["track_id"],
            fallback_embedding=pending["embedding"],
            now_mono=summ["summary_ts"],
        )
        self.assertTrue(res_l["ok"])
        self.assertEqual(res_l["person"]["display_name"], "老王")

        # Also bind right-side person naturally via side hint
        parsed_peer = parse_natural_identity_intent("右边穿白衣服的是小红", has_pending_bind=False)
        self.assertEqual(parsed_peer, {"action": "remember", "name": "小红", "side_hint": "右"})
        res_r = tracker.bind_person_from_live_view(
            parsed_peer["name"], side_hint=parsed_peer["side_hint"], now_mono=summ["summary_ts"],
        )
        self.assertTrue(res_r["ok"])
        self.assertEqual(res_r["bound_side"], "画面右侧")

        # Next turn: right person speaks -> immediately recognized as 小红!
        for i, m_r in enumerate([0.04, 0.16, 0.24, 0.10, 0.22]):
            ts = 102.0 + i * 0.165
            obs = {
                "img_w": 1280, "img_h": 720, "n_faces": 2, "sharpness": 125.0,
                "faces": [
                    {
                        "bbox": [180.0, 180.0, 320.0, 340.0], "score": 0.94, "face_px": 140.0,
                        "vis_tier": "HIGH", "pose": "正视", "yaw_deg": 2.0, "pitch_deg": 0.0,
                        "inner_mar": 0.04, "outer_mar": 0.08, "embedding": _perturb_vec(v_left, 0.01, seed=500 + i),
                    },
                    {
                        "bbox": [820.0, 180.0, 960.0, 340.0], "score": 0.93, "face_px": 140.0,
                        "vis_tier": "HIGH", "pose": "正视", "yaw_deg": -2.0, "pitch_deg": 0.0,
                        "inner_mar": m_r, "outer_mar": m_r + 0.05, "embedding": _perturb_vec(v_right, 0.01, seed=600 + i),
                    },
                ],
            }
            tracker.push_frame(ts, dummy_jpg, obs)

        summ2 = tracker.get_summary(start_mono=102.0, end_mono=102.8)
        self.assertEqual(summ2["active_speaker"]["display_name"], "小红")
        self.assertTrue(summ2["active_speaker"]["registered"])
        self.assertIn("「小红」(★正在说话", summ2["scene_card"])
        self.assertIn("「老王」(未说话", summ2["scene_card"])

    def test_03_dominant_asd_vs_bystander_smile_and_mutual_gaze_suppression(self) -> None:
        """S3: Dominant ASD resists slight bystander smile; mutual-gaze chat suppresses false robot interruptions."""
        tracker = SessionVisualTrackerV2(wg=self.wg)
        # Case A: Dominant speaker (MAR 0.04..0.28 -> high act) + slightly smiling bystander (MAR 0.04..0.072 -> weak act)
        for i, (ml, mr) in enumerate([(0.04, 0.04), (0.18, 0.068), (0.28, 0.055), (0.09, 0.071), (0.25, 0.050)]):
            tracker.push_frame(
                200.0 + i * 0.16,
                "",
                {
                    "img_w": 1280, "img_h": 720, "n_faces": 2, "sharpness": 110.0,
                    "faces": [
                        {"bbox": [180, 180, 310, 330], "score": 0.92, "face_px": 130.0, "vis_tier": "HIGH",
                         "pose": "正视", "yaw_deg": 3.0, "pitch_deg": 0.0, "inner_mar": ml, "outer_mar": ml + 0.04},
                        {"bbox": [820, 180, 950, 330], "score": 0.92, "face_px": 130.0, "vis_tier": "HIGH",
                         "pose": "正视", "yaw_deg": -2.0, "pitch_deg": 0.0, "inner_mar": mr, "outer_mar": mr + 0.02},
                    ],
                },
            )
        summ_dom = tracker.get_summary(start_mono=200.0, end_mono=200.8)
        self.assertIn(summ_dom["reason"], ("unique_active_speaker", "dominant_active_speaker"))
        self.assertIsNotNone(summ_dom["active_speaker"])
        self.assertEqual(summ_dom["active_speaker"]["side"], "画面左侧")
        self.assertEqual(summ_dom["pose"], "正视")

        # Case B: Mutual-Gaze Chat (Left person turned +26° toward Right, Right person turned -25° toward Left)
        tracker2 = SessionVisualTrackerV2(wg=self.wg)
        for i, ml in enumerate([0.04, 0.16, 0.24, 0.10, 0.20]):
            tracker2.push_frame(
                300.0 + i * 0.16,
                "",
                {
                    "img_w": 1280, "img_h": 720, "n_faces": 2, "sharpness": 110.0,
                    "faces": [
                        {"bbox": [180, 180, 310, 330], "score": 0.92, "face_px": 130.0, "vis_tier": "HIGH",
                         "pose": "低头微偏", "yaw_deg": 26.0, "pitch_deg": 0.0, "inner_mar": ml, "outer_mar": ml + 0.04},
                        {"bbox": [820, 180, 950, 330], "score": 0.92, "face_px": 130.0, "vis_tier": "HIGH",
                         "pose": "低头微偏", "yaw_deg": -25.0, "pitch_deg": 0.0, "inner_mar": 0.04, "outer_mar": 0.08},
                    ],
                },
            )
        summ_mut = tracker2.get_summary(start_mono=300.0, end_mono=300.8)
        self.assertTrue(summ_mut["mutual_chat"])
        self.assertEqual(summ_mut["pose"], "侧向旁人")

        hyst = EngagementHysteresis(vision_veto_enabled=True)
        lbl, rsn, _ = hyst.apply_policy(
            "C",
            {"C": 0.78, "K": 0.02, "R": 0.20},
            text="今天晚上吃什么呀？",
            vis_summary=summ_mut,
            now_mono=301.0,
        )
        self.assertEqual(lbl, "R")
        self.assertEqual(rsn, "R_MUTUAL_GAZE_SUPPRESS")

        # Explicit wakeword still cuts through mutual-gaze
        lbl_w, rsn_w, _ = hyst.apply_policy(
            "C",
            {"C": 0.82, "K": 0.05, "R": 0.13},
            text="理想同学，今天晚上吃什么呀？",
            vis_summary=summ_mut,
            now_mono=302.0,
        )
        self.assertEqual(lbl_w, "C")
        self.assertEqual(rsn_w, "")

    def test_04_gaze_shift_first_turn_wakeup_and_engagement_hysteresis(self) -> None:
        """S4: Passive background chat stays silent, but turning head toward robot wakes on FIRST utterance!"""
        hyst = EngagementHysteresis(active_ttl_s=15.0, vision_veto_enabled=True)
        # 1. PASSIVE_BACKGROUND suppresses ambiguous open question when vision is unknown/not frontal
        lbl_bg, rsn_bg, _ = hyst.apply_policy(
            "C",
            {"C": 0.68, "K": 0.04, "R": 0.28},
            text="今天晚上吃什么呀？",
            vis_summary={"pose": "未知", "lip": "未知", "vis_tier": "LOW", "mutual_chat": False, "gaze_shift_to_robot": False},
            now_mono=500.0,
        )
        self.assertEqual(lbl_bg, "R")
        self.assertEqual(rsn_bg, "R_PASSIVE_BG_SUPPRESS")
        hyst.record_outcome(accepted=False, now_mono=500.0)

        # 2. User was looking at friend (+32°), then turns head straight to robot (+5°) while speaking -> gaze_shift_to_robot=True!
        tracker = SessionVisualTrackerV2(wg=self.wg)
        # Pre-speech looking sideways at peer (t=509.0..509.6), then turning frontal while speaking (t=510.0..510.7)
        seq = [
            (509.0, 34.0, 0.04),
            (509.3, 30.0, 0.04),
            (509.6, 24.0, 0.05),
            (510.0, 10.0, 0.16),
            (510.2, 5.0, 0.24),
            (510.4, 4.0, 0.11),
            (510.6, 5.0, 0.21),
        ]
        for ts, ydeg, mar in seq:
            tracker.push_frame(
                ts,
                "",
                {
                    "img_w": 1280, "img_h": 720, "n_faces": 1, "sharpness": 120.0,
                    "faces": [
                        {"bbox": [480, 180, 620, 340], "score": 0.95, "face_px": 140.0, "vis_tier": "HIGH",
                         "pose": "侧向旁人" if abs(ydeg) >= 32 else "正视",
                         "yaw_deg": ydeg, "pitch_deg": 0.0, "inner_mar": mar, "outer_mar": mar + 0.05},
                    ],
                },
            )
        summ_shift = tracker.get_summary(start_mono=510.0, end_mono=510.7)
        self.assertTrue(summ_shift["gaze_shift_to_robot"], f"Expected gaze_shift_to_robot=True, got {summ_shift}")

        # Even if raw 1.5B Gate hesitates slightly (R=0.51, C=0.49), Gaze-Shift wakes immediately on turn 1!
        lbl_wake, rsn_wake, _ = hyst.apply_policy(
            "R",
            {"C": 0.49, "K": 0.00, "R": 0.51},
            text="帮我查一下明天天气",
            vis_summary=summ_shift,
            now_mono=510.7,
        )
        self.assertEqual(lbl_wake, "C")
        self.assertEqual(rsn_wake, "C_GAZE_SHIFT_WAKE")
        self.assertEqual(hyst.record_outcome(accepted=True, now_mono=510.7), "ACTIVE_ENGAGED")

        # 3. Follow-up within 15s stays ACTIVE_ENGAGED; after >15s idle returns to PASSIVE_BACKGROUND
        self.assertEqual(hyst.current_state(520.0), "ACTIVE_ENGAGED")
        self.assertEqual(hyst.current_state(526.5), "PASSIVE_BACKGROUND")

        # Two consecutive rejects also transition ACTIVE_ENGAGED -> PASSIVE_BACKGROUND immediately
        hyst.touch_engaged(530.0)
        self.assertEqual(hyst.record_outcome(accepted=False, now_mono=531.0), "ACTIVE_ENGAGED")
        self.assertEqual(hyst.record_outcome(accepted=False, now_mono=532.0), "PASSIVE_BACKGROUND")

    def test_05_3d_head_pose_roll_invariance_and_distance_confidence_degradation(self) -> None:
        """S5 (Visual): 3D head pose stays roll-invariant; far-field LOW faces degrade to 未知 instead of poisoning gate."""
        p_front = solve_head_pose_3d(_synthetic_kps5(yaw_deg=0.0, roll_deg=0.0), 1280, 720)
        p_right = solve_head_pose_3d(_synthetic_kps5(yaw_deg=35.0, roll_deg=0.0), 1280, 720)
        p_left = solve_head_pose_3d(_synthetic_kps5(yaw_deg=-35.0, roll_deg=0.0), 1280, 720)
        p_rolled = solve_head_pose_3d(_synthetic_kps5(yaw_deg=0.0, roll_deg=22.0), 1280, 720)

        self.assertLess(abs(p_front["yaw_deg"]), 5.0)
        self.assertGreater(p_right["yaw_deg"], 20.0)
        self.assertLess(p_left["yaw_deg"], -20.0)
        self.assertLess(abs(p_rolled["yaw_deg"]), 8.0, f"22° head roll must not masquerade as yaw: {p_rolled}")

        # Distance tier boundaries
        self.assertEqual(classify_visual_tier(80.0, 0.90), "HIGH")
        self.assertEqual(classify_visual_tier(42.0, 0.85), "MEDIUM")
        self.assertEqual(classify_visual_tier(24.0, 0.85), "LOW")
        self.assertEqual(classify_visual_tier(70.0, 0.45), "LOW")

        # Far-field LOW face with jittered yaw=55° & static tiny MAR -> MUST degrade to 未知 / 未知!
        tracker_far = SessionVisualTrackerV2(wg=self.wg)
        for i in range(6):
            tracker_far.push_frame(
                600.0 + i * 0.16,
                "",
                {
                    "img_w": 1280, "img_h": 720, "n_faces": 1, "sharpness": 50.0,
                    "faces": [
                        {"bbox": [610, 310, 634, 334], "score": 0.75, "face_px": 24.0, "vis_tier": "LOW",
                         "pose": "未知", "yaw_deg": 55.0, "pitch_deg": 0.0, "inner_mar": 0.03, "outer_mar": 0.05},
                    ],
                },
            )
        summ_far = tracker_far.get_summary(start_mono=600.0, end_mono=601.0)
        self.assertEqual(summ_far["vis_tier"], "LOW")
        self.assertEqual(summ_far["vis_degraded"], "far_field")
        self.assertEqual(summ_far["pose"], "未知")
        self.assertEqual(summ_far["lip"], "未知")

        # MEDIUM distance (42px): single jitter spike to 45° must NOT mark 侧向旁人, and static MAR must NOT mark 静止!
        tracker_med = SessionVisualTrackerV2(wg=self.wg)
        for i, ydeg in enumerate([6.0, 8.0, 45.0, 7.0, 5.0, 6.0]):
            tracker_med.push_frame(
                700.0 + i * 0.16,
                "",
                {
                    "img_w": 1280, "img_h": 720, "n_faces": 1, "sharpness": 80.0,
                    "faces": [
                        {"bbox": [600, 300, 642, 342], "score": 0.85, "face_px": 42.0, "vis_tier": "MEDIUM",
                         "pose": "正视", "yaw_deg": ydeg, "pitch_deg": 0.0, "inner_mar": 0.035, "outer_mar": 0.06},
                    ],
                },
            )
        summ_med = tracker_med.get_summary(start_mono=700.0, end_mono=701.0)
        self.assertEqual(summ_med["vis_tier"], "MEDIUM")
        self.assertEqual(summ_med["pose"], "正视")
        self.assertNotEqual(summ_med["lip"], "静止", "MEDIUM distance must NEVER output 静止 to avoid false kills!")

    def test_06_adaptive_noise_floor_snr_replaces_static_31_5_hard_kill(self) -> None:
        """S5 (Acoustic): Quiet far-field speech (-35.5 dBFS) in quiet room passes via SNR/wakeword/frontal exemption."""
        nf = AdaptiveNoiseFloor(window_s=10.0)
        for i in range(10):
            nf.update_ambient(-54.0 + (i % 3) * 0.5, ts_mono=800.0 + i * 0.2)
        floor = nf.get_floor_dbfs(ts_mono=802.0)
        self.assertLessEqual(floor, -53.0)

        # 1. Far-field quiet user (-35.5 dBFS, killed by old -31.5 dBFS!) with wakeword -> PASS!
        ok1, rsn1, snr1 = evaluate_l1_acoustic_gate(
            active_rms_dbfs=-35.5,
            eff_active_rms_dbfs=-35.5,
            noise_floor_dbfs=floor,
            text="理想同学，现在几点了",
            tags=["Speech"],
            vis_summary={"pose": "未知", "vis_tier": "LOW"},
            engage_state="PASSIVE_BACKGROUND",
        )
        self.assertTrue(ok1, f"Quiet wakeword must NOT be killed at -35.5 dBFS: {rsn1}, snr={snr1}")
        self.assertEqual(rsn1, "PASS_L1_EXEMPT")

        # 2. Quiet speech (-35.0 dBFS) in noisy room (-41 dBFS, snr=6dB) WITHOUT wakeword, frontal pose -> PASS!
        ok2, rsn2, _ = evaluate_l1_acoustic_gate(
            active_rms_dbfs=-35.0,
            eff_active_rms_dbfs=-35.0,
            noise_floor_dbfs=-41.0,
            text="帮我开一下灯",
            tags=["Speech"],
            vis_summary={"pose": "正视", "vis_tier": "HIGH", "mutual_chat": False},
            engage_state="PASSIVE_BACKGROUND",
        )
        self.assertTrue(ok2)

        # 3. Legacy visual-veto mode: quiet speech in noisy room (-41 dBFS, snr=6dB) with NO wakeword & NOT frontal & PASSIVE -> REJECT!
        ok3, rsn3, _ = evaluate_l1_acoustic_gate(
            active_rms_dbfs=-35.0,
            eff_active_rms_dbfs=-35.0,
            noise_floor_dbfs=-41.0,
            text="今天晚上吃什么呀",
            tags=["Speech"],
            vis_summary={"pose": "侧向旁人", "vis_tier": "HIGH", "mutual_chat": True},
            engage_state="PASSIVE_BACKGROUND",
            vision_veto_enabled=True,
        )
        self.assertFalse(ok3)
        self.assertEqual(rsn3, "R_FAR_FIELD_ADAPTIVE")

        # 4. Ultra-low noise (-49 dBFS -> R_SILENT) & low SNR (snr=3 dB without wakeword -> R_LOW_SNR)
        ok4, rsn4, _ = evaluate_l1_acoustic_gate(
            active_rms_dbfs=-49.0, eff_active_rms_dbfs=-49.0, noise_floor_dbfs=-54.0, text="嗯", tags=["Speech"]
        )
        self.assertFalse(ok4)
        self.assertEqual(rsn4, "R_SILENT")

        ok5, rsn5, _ = evaluate_l1_acoustic_gate(
            active_rms_dbfs=-35.0, eff_active_rms_dbfs=-35.0, noise_floor_dbfs=-38.0, text="随便聊聊", tags=["Speech"]
        )
        self.assertFalse(ok5)
        self.assertEqual(rsn5, "R_LOW_SNR")

    def test_07_natural_identity_intent_parser_precision_and_non_hijack(self) -> None:
        """Verify natural person-memory intent parsing without hijacking normal statements or room memory."""
        self.assertEqual(parse_natural_identity_intent("记住我叫小明"), {"action": "remember", "name": "小明", "side_hint": ""})
        self.assertEqual(parse_natural_identity_intent("我是张三"), {"action": "remember", "name": "张三", "side_hint": ""})
        self.assertEqual(
            parse_natural_identity_intent("右边穿白衣服的是小红"),
            {"action": "remember", "name": "小红", "side_hint": "右"},
        )
        self.assertEqual(parse_natural_identity_intent("你知道现在是谁在跟你说话吗？"), {"action": "ask_who"})
        self.assertEqual(parse_natural_identity_intent("忘掉我的人脸记忆"), {"action": "forget", "name": ""})
        self.assertEqual(parse_natural_identity_intent("忘掉小明"), {"action": "forget", "name": "小明"})
        self.assertEqual(
            parse_natural_identity_intent("叫我老王就行", has_pending_bind=True),
            {"action": "remember", "name": "老王", "side_hint": ""},
        )
        self.assertEqual(
            parse_natural_identity_intent("老王", has_pending_bind=True),
            {"action": "lazy_bind", "name": "老王", "side_hint": ""},
        )

        # Negative guards: MUST NOT hijack casual speech or room memory
        for non_id in ("我是学生", "我是来测试天气的", "忘掉卧室记忆", "删除提醒", "今天晚上吃什么呀", "老王"):
            self.assertIsNone(parse_natural_identity_intent(non_id, has_pending_bind=False), f"False match on {non_id!r}")

    def test_08_web_app_js_hd_and_agc_defaults_verified(self) -> None:
        """Verify frontend web/app.js upgraded to 1280x720 @ q=0.78 and autoGainControl disabled by default."""
        app_js = pathlib.Path(__file__).resolve().parent.parent / "web" / "app.js"
        txt = app_js.read_text(encoding="utf-8")
        self.assertIn("ideal: 1280", txt)
        self.assertIn("ideal: 720", txt)
        self.assertIn("toDataURL('image/jpeg', 0.78)", txt)
        self.assertIn("autoGainControl: enableAgc", txt)
        self.assertIn("qp.get('agc') === '1'", txt)


if __name__ == "__main__":
    unittest.main()
