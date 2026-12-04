"""P0 Voiceprint + Audio-Visual Fusion Tests:
  1. VAD voiced-core silence stripping & 0.35s short-utterance F0 pitch discrimination (male vs female)
  2. Backward-compatible SQLite migration + multi-centroid voiceprints + F0 & frontal hf_ratio baselines
  3. Closed-set Bayesian AV fusion resolving short utterances & 2-person ambiguous lip motion
  4. 0.55s sliding-window lip-aligned de-overlapping (enrolling clean solo slices, skipping overlap)
  5. Short-utterance stitching (3x 0.6s -> >=1.5s) + anonymous->named SQLite migration + off-camera recognition
  6. Personal Δhf_ratio acoustic orientation (far-field off-axis suppress / frontal rescue) & speaker-switch hysteresis
"""
from __future__ import annotations

import math
import pathlib
import random
import sqlite3
import tempfile
import unittest

from embodied_skill_runtime.visual_perception_v2 import SessionVisualTrackerV2
from embodied_skill_runtime.voice_policy import EngagementHysteresis, evaluate_l1_acoustic_gate
from embodied_skill_runtime.voiceprint_fusion import (
    AudioVisualIdentityFusion,
    ShortUtteranceStitcher,
    VoiceprintEngine,
    estimate_pitch_f0_hz,
    extract_deoverlapped_slices,
    extract_voiced_core,
)
from embodied_skill_runtime.world_memory import WorldGraphStore


def _make_unit_vec(seed: int, dim: int = 192) -> list[float]:
    rng = random.Random(seed)
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    n = math.sqrt(sum(x * x for x in v)) + 1e-12
    return [x / n for x in v]


def _perturb(base: list[float], scale: float, seed: int) -> list[float]:
    rng = random.Random(seed)
    v = [x + scale * rng.gauss(0.0, 1.0) for x in base]
    n = math.sqrt(sum(x * x for x in v)) + 1e-12
    return [x / n for x in v]


def _synth_harmonic_voice(f0_hz: float, dur_s: float, *, sr: int = 16000, amp: float = 0.25) -> list[float]:
    n = int(dur_s * sr)
    out = [0.0] * n
    w0 = 2.0 * math.pi * f0_hz / sr
    for i in range(n):
        out[i] = amp * (0.65 * math.sin(w0 * i) + 0.25 * math.sin(2.0 * w0 * i) + 0.10 * math.sin(3.0 * w0 * i))
    return out


class TestVoiceprintAudioVisualFusion(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = pathlib.Path(self._tmp.name) / "vp_world.sqlite"
        self.wg = WorldGraphStore(self.db_path)

    def tearDown(self) -> None:
        self.wg.close()
        self._tmp.cleanup()

    def test_01_vad_voiced_core_trim_and_short_utterance_f0_pitch(self) -> None:
        """VAD trimming removes 500ms silence padding; 0.35s short audio cleanly separates male (~120Hz) vs female (~220Hz) F0."""
        sr = 16000
        sil = [0.0] * int(0.45 * sr)
        male_core = _synth_harmonic_voice(120.0, 0.38, sr=sr, amp=0.28)
        female_core = _synth_harmonic_voice(220.0, 0.38, sr=sr, amp=0.28)

        trimmed_m, dur_m, iv_m = extract_voiced_core(sil + male_core + sil, sr=sr)
        self.assertGreaterEqual(dur_m, 0.30)
        self.assertLessEqual(dur_m, 0.46)
        self.assertGreaterEqual(len(iv_m), 1)
        f0_m = estimate_pitch_f0_hz(trimmed_m, sr=sr)
        self.assertIsNotNone(f0_m)
        self.assertAlmostEqual(f0_m, 120.0, delta=12.0)

        trimmed_f, dur_f, _ = extract_voiced_core(sil + female_core + sil, sr=sr)
        f0_f = estimate_pitch_f0_hz(trimmed_f, sr=sr)
        self.assertIsNotNone(f0_f)
        self.assertAlmostEqual(f0_f, 220.0, delta=15.0)
        self.assertGreater(f0_f - f0_m, 70.0)

    def test_02_sqlite_voiceprint_migration_f0_and_personal_hf_baseline(self) -> None:
        """Legacy person_memory tables auto-migrate; voiceprint multi-centroids, F0, and frontal hf_ratio persist cleanly."""
        legacy_db = pathlib.Path(self._tmp.name) / "legacy.sqlite"
        conn = sqlite3.connect(str(legacy_db))
        conn.execute(
            """
            CREATE TABLE person_memory (
                person_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                embeddings_json TEXT NOT NULL,
                aliases_json TEXT DEFAULT '[]',
                created_at REAL NOT NULL,
                last_seen_at REAL NOT NULL,
                seen_count INTEGER DEFAULT 1
            )
            """
        )
        conn.execute(
            "INSERT INTO person_memory VALUES ('per_old1', '老张', '[[1,0,0,0,0,0,0,0]]', '[]', 1.0, 1.0, 1)"
        )
        conn.commit()
        conn.close()

        wg_mig = WorldGraphStore(legacy_db)
        try:
            v_zhang = _make_unit_vec(11)
            v_li = _make_unit_vec(22)
            ok = wg_mig.update_person_voiceprint(
                "per_old1", v_zhang, f0_hz=122.0, frontal_hf_ratio=0.075, frontal_rms_dbfs=-22.0
            )
            self.assertTrue(ok)
            wg_mig.update_person_voiceprint(
                "per_old1", _perturb(v_zhang, 0.03, 12), f0_hz=126.0, frontal_hf_ratio=0.081, frontal_rms_dbfs=-21.0
            )
            p_li = wg_mig.upsert_person(
                "小李", voice_embedding=v_li, f0_hz=225.0, frontal_hf_ratio=0.11, frontal_rms_dbfs=-20.0
            )
            self.assertEqual(p_li["voice_centroid_count"], 1)

            prof = wg_mig.get_person_acoustic_profile("per_old1")
            self.assertEqual(prof["acoustic_samples"], 2)
            self.assertAlmostEqual(prof["f0_mean_hz"], 123.0, delta=4.0)
            self.assertAlmostEqual(prof["hf_ratio_frontal"], 0.076, delta=0.01)

            # Match by voice + F0 (closed-set & open-set)
            m, sim, _ = wg_mig.match_person_by_voice(_perturb(v_zhang, 0.02, 13), f0_hz=124.0, dur_s=0.7)
            self.assertIsNotNone(m)
            self.assertEqual(m["display_name"], "老张")
            self.assertGreater(sim, 0.70)
        finally:
            wg_mig.close()

    def test_03_closed_set_bayesian_av_fusion_resolves_short_and_ambiguous_lip(self) -> None:
        """When two people in view both smile/move lips (visual ambiguous), closed-set CAM++ + F0 locks the true speaker & pose."""
        face_a, face_b = _make_unit_vec(101, 512), _make_unit_vec(202, 512)
        vp_a, vp_b = _make_unit_vec(301, 192), _make_unit_vec(402, 192)
        pa = self.wg.upsert_person("小明", face_a, voice_embedding=vp_a, f0_hz=120.0, frontal_hf_ratio=0.07)
        pb = self.wg.upsert_person("小红", face_b, voice_embedding=vp_b, f0_hz=225.0, frontal_hf_ratio=0.10)

        # Mock VoiceprintEngine returning vp_b when female F0 (>170Hz) else vp_a
        def _fake_embed(pcm, sr):
            f0 = estimate_pitch_f0_hz(pcm, sr=sr) or 120.0
            return _perturb(vp_b, 0.03, 55) if f0 > 170.0 else _perturb(vp_a, 0.03, 56)

        vp_eng = VoiceprintEngine(embed_fn=_fake_embed)
        fusion = AudioVisualIdentityFusion(wg=self.wg, vp_engine=vp_eng)

        # Ambiguous visual summary: both people smiling/moving mouth (chosen_idx=None, pose="未知")
        ambig_vis = {
            "cam_on": True,
            "scene": "多人",
            "pose": "未知",
            "lip": "未知",
            "vis_tier": "HIGH",
            "mutual_chat": False,
            "gaze_shift_to_robot": False,
            "reason": "multi_mouth_ambiguous",
            "active_speaker": None,
            "people": [
                {
                    "slot_idx": 1, "track_id": "访客1", "anon_id": "访客1",
                    "person_id": pa["person_id"], "display_name": "小明", "registered": True,
                    "side": "画面左侧", "bbox": [160, 160, 300, 320], "face_px": 140.0, "vis_tier": "HIGH",
                    "pose": "侧向旁人", "yaw_deg": 40.0, "lip": "同步", "lip_act": 1.1,
                    "is_active_speaker": False, "som_label": "PEER #1",
                },
                {
                    "slot_idx": 2, "track_id": "访客2", "anon_id": "访客2",
                    "person_id": pb["person_id"], "display_name": "小红", "registered": True,
                    "side": "画面右侧", "bbox": [820, 160, 960, 320], "face_px": 140.0, "vis_tier": "HIGH",
                    "pose": "正视", "yaw_deg": -4.0, "lip": "同步", "lip_act": 1.0,
                    "is_active_speaker": False, "som_label": "PEER #2",
                },
            ],
        }

        # Short 0.65s female utterance from 小红
        short_hong = _synth_harmonic_voice(222.0, 0.65)
        fused = fusion.fuse_utterance(pcm_f32=short_hong, vis_summary=ambig_vis, hf_ratio=0.098, snr_db=18.0)
        self.assertEqual(fused["voice_match"]["source"], "voice_arbitrated_in_view")
        self.assertIsNotNone(fused["active_speaker"])
        self.assertEqual(fused["active_speaker"]["display_name"], "小红")
        self.assertEqual(fused["pose"], "正视", "Must promote voice-locked speaker's 3D pose!")
        self.assertIn("「小红」(★正在说话", fused["scene_card"])

    def test_04_sliding_window_deoverlap_enrolls_clean_solo_slices_skips_overlap(self) -> None:
        """0.55s lip-aligned sliding window separates A(0.0-1.5s) and B(0.9-2.2s) partial overlap without cross-contamination."""
        sr = 16000
        # 0.0-0.9s: solo A (120Hz); 0.9-1.5s: overlap A+B; 1.5-2.2s: solo B (230Hz)
        a_only = _synth_harmonic_voice(120.0, 0.90, sr=sr)
        ov_a = _synth_harmonic_voice(120.0, 0.60, sr=sr)
        ov_b = _synth_harmonic_voice(230.0, 0.60, sr=sr)
        ov = [x + y for x, y in zip(ov_a, ov_b)]
        b_only = _synth_harmonic_voice(230.0, 0.70, sr=sr)
        full_pcm = a_only + ov + b_only

        # Lip timeline every 0.15s starting at t=10.0
        lip_tl = []
        for k in range(15):
            t = 10.0 + k * 0.15
            rel = t - 10.0
            active = []
            if rel <= 1.48:
                active.append("访客1")
            if rel >= 0.92:
                active.append("访客2")
            lip_tl.append({"ts": t, "active_ids": active})

        res = extract_deoverlapped_slices(full_pcm, sr=sr, speech_start_mono=10.0, lip_timeline=lip_tl)
        self.assertGreater(res["overlap_ratio"], 0.15)
        self.assertIn("访客1", res["solo_dur_by_track"])
        self.assertIn("访客2", res["solo_dur_by_track"])
        self.assertGreaterEqual(res["solo_dur_by_track"]["访客1"], 0.50)
        self.assertGreaterEqual(res["solo_dur_by_track"]["访客2"], 0.45)

        # Verify extracted solo slices are acoustically pure (A ~120Hz, B ~230Hz)
        f0_a = estimate_pitch_f0_hz(res["solo_audio_by_track"]["访客1"], sr=sr)
        f0_b = estimate_pitch_f0_hz(res["solo_audio_by_track"]["访客2"], sr=sr)
        self.assertAlmostEqual(f0_a, 120.0, delta=15.0)
        self.assertAlmostEqual(f0_b, 230.0, delta=15.0)

    def test_05_short_utterance_stitching_anon_migration_and_off_camera_recognition(self) -> None:
        """3 short 0.6s utterances stitch to >=1.5s, enroll anonymously, migrate to SQLite on '小明', and recognize off-camera!"""
        vp_ming = _make_unit_vec(777, 192)
        face_ming = _make_unit_vec(888, 512)
        vp_eng = VoiceprintEngine(embed_fn=lambda pcm, sr: _perturb(vp_ming, 0.02, len(pcm) % 97))
        tracker = SessionVisualTrackerV2(wg=self.wg)
        fusion = AudioVisualIdentityFusion(wg=self.wg, vp_engine=vp_eng)

        # Push visual frames for unregistered 访客1 speaking frontally
        for i, m in enumerate([0.04, 0.18, 0.24, 0.10, 0.21]):
            tracker.push_frame(
                100.0 + i * 0.16,
                "",
                {
                    "img_w": 1280, "img_h": 720, "n_faces": 1, "sharpness": 120.0,
                    "faces": [{
                        "bbox": [480, 180, 620, 340], "score": 0.95, "face_px": 140.0,
                        "vis_tier": "HIGH", "pose": "正视", "yaw_deg": 2.0, "pitch_deg": 0.0,
                        "inner_mar": m, "outer_mar": m + 0.05, "embedding": face_ming,
                    }],
                },
            )
        vis_s = tracker.get_summary(start_mono=100.0, end_mono=100.7)
        self.assertEqual(vis_s["active_speaker"]["anon_id"], "访客1")

        # Speak 3 short 0.6s turns -> 3rd turn triggers ShortUtteranceStitcher (>=1.5s) & anonymous voiceprint enrollment!
        stitched_triggered = False
        for k in range(3):
            pcm_short = _synth_harmonic_voice(125.0, 0.60)
            f = fusion.fuse_utterance(
                pcm_f32=pcm_short, vis_summary=vis_s, hf_ratio=0.080, eff_rms_dbfs=-22.0, snr_db=18.0, now_mono=101.0 + k * 2.0
            )
            if f["voice_match"]["stitched_enrolled"]:
                stitched_triggered = True
        self.assertTrue(stitched_triggered, "3x 0.6s short utterances must stitch and enroll voiceprint!")

        # User now naturally registers: "记住我叫小明" -> migrate anonymous voiceprint + F0 + hf_ratio to SQLite!
        bind = tracker.bind_person_from_live_view("小明", now_mono=100.64)
        self.assertTrue(bind["ok"])
        migrated = fusion.migrate_anon_voice_to_person(bind["bound_anon_id"], bind["person"]["person_id"])
        self.assertTrue(migrated)

        # Later: camera is OFF / user stepped off-camera and speaks 1.1s -> recognized purely by voiceprint!
        off_cam_vis = {
            "cam_on": False, "scene": "未知", "pose": "未知", "lip": "未知", "vis_tier": "LOW",
            "mutual_chat": False, "gaze_shift_to_robot": False, "active_speaker": None, "people": [],
        }
        fused_off = fusion.fuse_utterance(
            pcm_f32=_synth_harmonic_voice(124.0, 1.10), vis_summary=off_cam_vis, hf_ratio=0.078, snr_db=16.0
        )
        self.assertEqual(fused_off["voice_match"]["source"], "voice_off_camera_match")
        self.assertEqual(fused_off["active_speaker"]["display_name"], "小明")
        self.assertIn("小明", fused_off["scene_card"])

    def test_06_personal_delta_hf_ratio_orientation_and_speaker_switch_hysteresis(self) -> None:
        """Personal Δhf_ratio suppresses far-field off-axis speech & rescues frontal speech; speaker switch guards ACTIVE_ENGAGED."""
        vp_ming = _make_unit_vec(901, 192)
        p_ming = self.wg.upsert_person(
            "小明", voice_embedding=vp_ming, f0_hz=125.0, frontal_hf_ratio=0.080, frontal_rms_dbfs=-22.0
        )
        # Add 2nd frontal sample so acoustic_samples >= 2
        self.wg.update_person_voiceprint(p_ming["person_id"], frontal_hf_ratio=0.080, frontal_rms_dbfs=-22.0)
        vp_eng = VoiceprintEngine(embed_fn=lambda pcm, sr: vp_ming)
        fusion = AudioVisualIdentityFusion(wg=self.wg, vp_engine=vp_eng)
        hyst = EngagementHysteresis(active_ttl_s=15.0, vision_veto_enabled=True)

        far_vis = {
            "cam_on": True, "scene": "单人", "pose": "未知", "lip": "未知", "vis_tier": "LOW",
            "mutual_chat": False, "gaze_shift_to_robot": False, "active_speaker": None, "people": [],
        }
        # 1. Far-field off-axis (hf_ratio dropped from 0.080 -> 0.042, rel=0.525 <= 0.62) -> off_axis suppress!
        f_off = fusion.fuse_utterance(pcm_f32=_synth_harmonic_voice(125.0, 1.0), vis_summary=far_vis, hf_ratio=0.042)
        self.assertEqual(f_off["acoustic_facing_hint"], "off_axis")
        lbl1, rsn1, _ = hyst.apply_policy(
            "C", {"C": 0.72, "K": 0.02, "R": 0.26}, text="明天吃什么", vis_summary=f_off, now_mono=200.0
        )
        self.assertEqual(lbl1, "R")
        self.assertEqual(rsn1, "R_ACOUSTIC_OFF_AXIS_SUPPRESS")

        # 2. Far-field frontal direct sound (hf_ratio=0.078, rel=0.975 >= 0.88) -> L1 exempt & PASSIVE relaxed to 0.62!
        f_front = fusion.fuse_utterance(pcm_f32=_synth_harmonic_voice(125.0, 1.0), vis_summary=far_vis, hf_ratio=0.078)
        self.assertEqual(f_front["acoustic_facing_hint"], "frontal")
        l1_ok, l1_rsn, _ = evaluate_l1_acoustic_gate(
            active_rms_dbfs=-34.0, eff_active_rms_dbfs=-34.0, noise_floor_dbfs=-42.0,
            text="帮我开一下客厅灯", tags=["Speech"], vis_summary=f_front, engage_state="PASSIVE_BACKGROUND",
        )
        self.assertTrue(l1_ok, f"Personal frontal Δhf_ratio should exempt soft far-field: {l1_rsn}")
        lbl2, rsn2, _ = hyst.apply_policy(
            "K", {"C": 0.05, "K": 0.66, "R": 0.29}, text="帮我开一下客厅灯", vis_summary=f_front, now_mono=205.0
        )
        self.assertEqual(lbl2, "K")
        self.assertEqual(rsn2, "")

        # 3. Speaker-switch protection during ACTIVE_ENGAGED:
        # Robot is engaged with 小明; 小红 speaks obliquely without wakeword -> R_SPEAKER_SWITCH_SUPPRESS!
        hyst.record_outcome(accepted=True, now_mono=205.0)
        fusion.record_engaged_speaker(f_front)
        lbl3, rsn3, _ = hyst.apply_policy(
            "C",
            {"C": 0.70, "K": 0.04, "R": 0.26},
            text="等会去哪吃饭呀",
            vis_summary={"pose": "低头微偏", "lip": "同步", "vis_tier": "HIGH", "mutual_chat": False, "speaker_switched": True},
            now_mono=208.0,
        )
        self.assertEqual(lbl3, "R")
        self.assertEqual(rsn3, "R_SPEAKER_SWITCH_SUPPRESS")


if __name__ == "__main__":
    unittest.main()
