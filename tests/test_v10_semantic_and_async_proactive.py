from __future__ import annotations

import base64
import io
import math
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np
from PIL import Image

from embodied_skill_runtime import (
    AsyncPreemptibleOrchestrator,
    AsyncProactiveAgent,
    CloudPlannerClient,
    EngagementHysteresis,
    HardwareStateBlackboard,
    MockRobotHAL,
    ProactiveController,
    WakeupPulse,
    WorldBlackboard,
    WorldGraphStore,
    annotate_som_keyframe,
    compress_keyframe_b64,
    evaluate_l1_acoustic_gate,
    should_retract_barge_confirmed,
)
from embodied_skill_runtime import gate_5state_schema as g5
from embodied_skill_runtime.voiceprint_fusion import AudioVisualIdentityFusion, VoiceprintEngine


def _make_unit_vec(seed: int, dim: int = 192) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    v /= max(1e-8, float(np.linalg.norm(v)))
    return [float(x) for x in v.tolist()]


def _synth_voice(f0_hz: float = 140.0, dur_s: float = 1.0, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(dur_s * sr), dtype=np.float32) / float(sr)
    sig = (
        0.45 * np.sin(2.0 * math.pi * f0_hz * t)
        + 0.25 * np.sin(2.0 * math.pi * 2.0 * f0_hz * t)
        + 0.12 * np.sin(2.0 * math.pi * 3.0 * f0_hz * t)
    )
    return (0.25 * sig).astype(np.float32)


def _make_hd_jpeg_b64(w: int = 1280, h: int = 720, quality: int = 92) -> str:
    rng = np.random.default_rng(42)
    arr = rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestV10PureSemanticAndAsyncProactive(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "world_v10.sqlite"
        self.wg = WorldGraphStore(self.db_path)
        self.hal = MockRobotHAL(speed_scale=12.0)
        self.hw_bb = HardwareStateBlackboard()
        self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot(), force=True)
        self.bb = WorldBlackboard(self.wg, self.hw_bb)
        self.llm = CloudPlannerClient(api_key="", config_path="/nonexistent_offline_test.json")

    def tearDown(self) -> None:
        self.wg.close()
        self._tmp.cleanup()

    def test_01_pure_semantic_v4_schema_strips_all_visual_features(self) -> None:
        self.assertEqual(g5.SCHEMA_VERSION, "embodied-semantic-5state-lixiang-v4")
        self.assertEqual(len(g5.VALID_TASK_STATES), 7)
        self.assertIn("待确认中", g5.VALID_TASK_STATES)

        p = g5.format_gate_5state_user_prompt(
            text="把客厅灯打开",
            ai_speaking=False,
            is_prefix=False,
            task_state="无",
            delta_t_s=2.0,
            eou_prob=0.95,
            loudness_dbfs=None,
            hf_ratio=0.03,
            dur_s=1.2,
            tags=["NEUTRAL", "Speech"],
            recent_history=[],
            cam_on=True,
            scene="多人",
            pose="侧向旁人",
            lip="静止",
        )
        g5.assert_valid_prompt(p)
        for forbidden in ("视觉特征:", "朝向=", "唇动=", "声纹=", "音量差="):
            self.assertNotIn(forbidden, p)
        parsed = g5.parse_gate_5state_prompt(p)
        self.assertEqual(parsed["text"], "把客厅灯打开")
        self.assertEqual(parsed["task_state"], "无")
        self.assertFalse(parsed["cam_on"])

        # Hard residue guard rejects any visual line injected into prompt
        bad_prompt = p.replace("副语言标签:", "视觉特征: 摄像头=开 | 画面=单人 | 朝向=侧向旁人 | 唇动=静止\n副语言标签:")
        with self.assertRaises(ValueError):
            g5.assert_valid_prompt(bad_prompt)

    def test_02_zero_visual_veto_off_camera_side_facing_and_barge(self) -> None:
        # 1) L1 acoustic gate default (pure-semantic): allows clear off-screen / side-facing speech without wakeword!
        ok_side, rsn_side, _ = evaluate_l1_acoustic_gate(
            active_rms_dbfs=-35.0,
            eff_active_rms_dbfs=-35.0,
            noise_floor_dbfs=-41.0,
            text="把客厅灯打开",
            tags=["Speech"],
            vis_summary={"pose": "侧向旁人", "vis_tier": "HIGH", "mutual_chat": True},
            engage_state="PASSIVE_BACKGROUND",
        )
        self.assertTrue(ok_side, f"Side-facing clear speech must NOT be blocked: {rsn_side}")
        self.assertEqual(rsn_side, "PASS_L1_SEMANTIC")

        # Still rejects true silence and genuine low-SNR noise
        ok_sil, rsn_sil, _ = evaluate_l1_acoustic_gate(
            active_rms_dbfs=-49.5, eff_active_rms_dbfs=-49.5, noise_floor_dbfs=-55.0, text="嗯", tags=["Speech"]
        )
        self.assertFalse(ok_sil)
        self.assertEqual(rsn_sil, "R_SILENT")
        ok_low, rsn_low, _ = evaluate_l1_acoustic_gate(
            active_rms_dbfs=-35.0, eff_active_rms_dbfs=-35.0, noise_floor_dbfs=-38.0, text="杂音", tags=["Speech"]
        )
        self.assertFalse(ok_low)
        self.assertEqual(rsn_low, "R_LOW_SNR")

        # 2) EngagementHysteresis default (vision_veto_enabled=False): NEVER suppresses C/K by pose/lip/mutual_chat/off-axis!
        eh = EngagementHysteresis()
        self.assertFalse(eh.vision_veto_enabled)
        for vis_case in (
            {"pose": "侧向旁人", "lip": "静止", "vis_tier": "HIGH", "scene": "多人", "mutual_chat": True},
            {"pose": "未知", "lip": "未知", "vis_tier": "LOW", "scene": "无人遮挡", "mutual_chat": False},
            {"pose": "侧向旁人", "lip": "未知", "vis_tier": "LOW", "acoustic_facing_hint": "off_axis"},
            {"pose": "低头微偏", "lip": "静止", "vis_tier": "MEDIUM", "speaker_switched": True},
        ):
            lbl, rsn, info = eh.apply_policy(
                "K",
                {"C": 0.08, "K": 0.62, "B": 0.0, "W": 0.0, "R": 0.30},
                text="把客厅灯打开",
                vis_summary=vis_case,
                task_state="无",
            )
            self.assertEqual(lbl, "K", f"Visual cue must NOT veto command: {vis_case} -> {rsn}")
            self.assertEqual(rsn, "")
            self.assertFalse(info["vision_veto_enabled"])

        # 3) Barge-in retraction default: NEVER retracts on pose/lip, ONLY on strong semantic R!
        self.assertFalse(should_retract_barge_confirmed("R", {"C": 0.18, "K": 0.18, "R": 0.64}, pose="侧向旁人", lip="静止"))
        self.assertTrue(should_retract_barge_confirmed("R", {"C": 0.05, "K": 0.05, "R": 0.90}, pose="正视", lip="同步"))

    def test_03_auxiliary_multimodal_off_camera_voiceprint_identity_and_memory(self) -> None:
        vp_ming = _make_unit_vec(777, 192)
        p_ming = self.wg.upsert_person(
            "小明", voice_embedding=vp_ming, f0_hz=135.0, frontal_hf_ratio=0.075, frontal_rms_dbfs=-22.0
        )
        self.wg.upsert_person_attribute(
            p_ming["person_id"],
            "书房偏好",
            "看书时喜欢把灯光调柔和并保持安静",
            category="preference",
            source="user_explicit",
            confidence=0.95,
        )
        vp_eng = VoiceprintEngine(embed_fn=lambda pcm, sr: vp_ming)
        fusion = AudioVisualIdentityFusion(wg=self.wg, vp_engine=vp_eng)

        # Camera is OFF (off-screen user!) -> voiceprint + F0 still identifies 小明 & populates scene_card!
        cam_off_vis = {
            "cam_on": False, "scene": "未知", "pose": "未知", "lip": "未知", "vis_tier": "LOW",
            "mutual_chat": False, "gaze_shift_to_robot": False, "active_speaker": None, "people": [], "scene_card": "",
        }
        fused = fusion.fuse_utterance(
            pcm_f32=_synth_voice(135.0, 1.0),
            vis_summary=cam_off_vis,
            hf_ratio=0.05,
            eff_rms_dbfs=-26.0,
            snr_db=16.0,
        )
        self.assertEqual((fused.get("voice_match") or {}).get("source"), "voice_off_camera_match")
        self.assertEqual((fused.get("active_speaker") or {}).get("display_name"), "小明")
        self.assertIn("小明", fused.get("scene_card", ""))

        # Personalized working card retrieves 小明's preferences for both C (Qwen) and K (ReactivePlanner)
        wc = self.wg.build_working_card(speaker_person_id=p_ming["person_id"], present_person_ids=[p_ming["person_id"]])
        self.assertIn("小明", wc["text"])
        self.assertIn("书房", wc["text"])

        # Server code injects TTL-bounded scene_card even when has_visual=False and passes speaker_person_id to orchestrator
        srv_txt = (Path(__file__).resolve().parent.parent / "server/smart_duplex_embodied_server.py").read_text(encoding="utf-8")
        self.assertIn('scene_block = f"\\n\\n{scene_card}" if scene_card else ""', srv_txt)
        self.assertIn("_get_valid_speaker_snapshot", srv_txt)
        self.assertIn("speaker_person_id=spk_ref", srv_txt)

    def test_04_keyframe_compression_reduces_upload_payload_for_low_latency(self) -> None:
        hd_b64 = _make_hd_jpeg_b64(1280, 720, quality=92)
        hd_bytes = len(base64.b64decode(hd_b64))
        self.assertGreater(hd_bytes, 120_000)

        comp_b64 = compress_keyframe_b64(hd_b64, max_width=512, jpeg_quality=62)
        comp_raw = base64.b64decode(comp_b64)
        im_c = Image.open(io.BytesIO(comp_raw))
        self.assertEqual(im_c.size, (512, 288))
        self.assertLess(len(comp_raw), 60_000)
        self.assertLess(len(comp_raw), hd_bytes * 0.35)

        som_b64 = annotate_som_keyframe(
            hd_b64,
            [{"bbox": [400, 120, 620, 380], "is_active_speaker": True, "som_label": "SPEAKER #1"}],
            max_width=512,
            jpeg_quality=62,
        )
        som_raw = base64.b64decode(som_b64)
        im_s = Image.open(io.BytesIO(som_raw))
        self.assertEqual(im_s.size, (512, 288))
        self.assertLess(len(som_raw), 60_000)

    def test_05_async_proactive_agent_full_closed_loop_and_anti_recursion(self) -> None:
        calls: list[dict] = []

        def fake_reasoner(bundle: dict, _img: str) -> dict:
            pulse = bundle.get("pulse") or {}
            src = pulse.get("source", "")
            calls.append({"source": src, "speaker": bundle.get("speaker_person_id", ""), "summary": pulse.get("summary", "")})
            if src == "task_completed":
                return {
                    "decision": "SPEAK",
                    "thought": "刚帮小明开了客厅灯，顺便问一句要不要一起开书房灯",
                    "next_check_hint_s": 90,
                    "topic_key": "post_action:study_light",
                    "ttl_s": 40,
                    "urgency": "P3_CASUAL",
                    "utterance": "小明，客厅灯已经开好啦，要不要顺便把书房灯也打开？",
                    "pending_proposal": {"summary": "打开书房吸顶灯", "goal_text": "打开书房灯"},
                }
            if src == "hardware_delta":
                return {
                    "decision": "SPEAK",
                    "thought": "电量低于25%提醒充电",
                    "next_check_hint_s": 120,
                    "topic_key": "hw:soft_low_bat",
                    "ttl_s": 60,
                    "urgency": "P2_TIMELY",
                    "utterance": "我电量只剩 22% 了，等会儿方便安排我回去充电吗？",
                }
            if src == "reminder_due":
                return {
                    "decision": "SPEAK",
                    "thought": "提醒到期",
                    "next_check_hint_s": 90,
                    "topic_key": "reminder:water",
                    "ttl_s": 45,
                    "urgency": "P1_URGENT",
                    "utterance": "到点喝水啦！",
                }
            return {"decision": "SILENT", "thought": "无需打扰", "next_check_hint_s": 120}

        session_ctx = {
            "has_sessions": True,
            "in_speech": False,
            "is_ai_speaking": False,
            "mutual_chat": False,
            "present": ["小明"],
            "visible_people_count": 1,
            "cam_on": False,
            "speaker_ref": "小明",
            "latest_keyframe": "",
        }
        proactive_box: dict[str, AsyncProactiveAgent] = {}
        post_action_ready = threading.Event()

        def on_done(info: dict) -> None:
            ag = proactive_box.get("agent")
            if ag is not None:
                enqueued = ag.notify_action_completed(
                    utterance=info["utterance"],
                    tools_used=info["tools_used"],
                    summary_text=info["summary_text"],
                    speaker_person_id=info["speaker_person_id"],
                    room_name=info["room_name"],
                    origin=info["origin"],
                )
                if enqueued:
                    post_action_ready.set()

        orch = AsyncPreemptibleOrchestrator(
            hal=self.hal, wg=self.wg, bb=self.bb, hw_bb=self.hw_bb, llm=self.llm, on_task_completed=on_done
        )
        try:
            ctrl = ProactiveController(wg=self.wg, bb=self.bb, orch=orch, llm=None, reasoner_fn=fake_reasoner)
            agent = AsyncProactiveAgent(
                controller=ctrl,
                hw_bb=self.hw_bb,
                bb=self.bb,
                context_provider=lambda: dict(session_ctx),
                poll_interval_s=0.2,
                post_action_settle_s=0.05,
                post_action_cooldown_s=20.0,
                idle_checkin_min_s=15.0,
                soft_battery_warn_pct=25.0,
            )
            proactive_box["agent"] = agent

            # 1) Lifecycle start/stop background polling
            agent.start()
            self.assertTrue(agent.is_running)
            time.sleep(0.35)
            st_live = agent.get_status()
            self.assertTrue(st_live["running"])
            self.assertTrue(st_live["has_reasoner"])
            self.assertGreaterEqual(st_live["tick_count"], 1)
            agent.stop(timeout_s=2.0)
            self.assertFalse(agent.is_running)

            # 2) Post-action hook: user runs "打开客厅灯" -> AsyncProactiveAgent enqueues task_completed with speaker_person_id="小明"
            res_u = orch.handle_utterance("打开客厅灯", async_mode=False, origin="user", speaker_person_id="小明")
            self.assertTrue(res_u.get("ok"))
            self.assertTrue(post_action_ready.wait(2.0))
            self.assertEqual(agent.get_status()["post_action_enqueued"], 1)
            self.assertEqual(agent.get_status()["queue_depth"], 1)

            # Floor-lock check: while user is speaking (in_speech=True), draining defers the proposal safely!
            session_ctx["in_speech"] = True
            t_mono = time.monotonic() + 1.0
            t_wall = time.time() + 1.0
            agent.run_single_tick(now_mono=t_mono, now_wall=t_wall)
            self.assertIsNone(self.bb.get_pending_proposal(now=t_wall), "Must defer while user is speaking!")

            # Once floor clears, next tick flushes the deferred SPEAK + PendingProposal!
            session_ctx["in_speech"] = False
            agent.run_single_tick(now_mono=t_mono + 0.5, now_wall=t_wall + 0.5)
            prop = self.bb.get_pending_proposal(now=t_wall + 0.5)
            self.assertIsNotNone(prop, "Deferred post-action proposal must flush once floor clears")
            self.assertEqual(prop["goal_text"], "打开书房灯")
            self.assertEqual(prop.get("speaker_person_id"), "小明")
            self.assertTrue(any(c["source"] == "task_completed" and c["speaker"] == "小明" for c in calls))

            # 3) User confirms proposal ("好") -> executes with origin="proposal_resolve" -> STRICT ANTI-RECURSION!
            enq_before = agent.get_status()["post_action_enqueued"]
            skip_before = agent.get_status()["post_action_skipped"]
            res_prop = ctrl.resolve_pending_proposal(True, speaker_person_id="小明", now=t_wall + 1.0)
            self.assertTrue(res_prop.get("accepted"))
            orch.wait_until_idle(timeout=8.0)
            self.assertEqual(
                agent.get_status()["post_action_enqueued"],
                enq_before,
                "proposal_resolve execution MUST NOT trigger recursive post-action pulse!",
            )
            self.assertGreater(agent.get_status()["post_action_skipped"], skip_before)

            # 4) Proactive ACT execution (`origin="proactive_act"`) -> STRICT DOUBLE-LAYER ANTI-RECURSION!
            skip_before2 = agent.get_status()["post_action_skipped"]
            orch.execute_proactive_tasks(
                "打开卧室灯",
                [{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_bedroom_main", "power": "on"}, "depends_on": []}],
                async_mode=False,
                origin="proactive_act",
            )
            self.assertEqual(agent.get_status()["post_action_enqueued"], enq_before)
            # Layer-2 direct guard inside AsyncProactiveAgent itself also rejects non-user origins!
            self.assertFalse(
                agent.notify_action_completed(
                    utterance="打开卧室灯",
                    tools_used=["iot_set_device"],
                    summary_text="已打开卧室灯",
                    origin="proactive_act",
                )
            )
            self.assertGreater(agent.get_status()["post_action_skipped"], skip_before2)

            # 5) Soft hardware battery edge-trigger latch (fires ONCE at 22%, stays latched at 20%, re-arms after charging)
            self.hal.patch_hardware({"battery_pct": 22.0, "charging": False})
            self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot(), force=True)
            agent.run_single_tick(now_mono=t_mono + 2.0, now_wall=t_wall + 2.0)
            hw_calls = [c for c in calls if c["source"] == "hardware_delta"]
            self.assertEqual(len(hw_calls), 1)
            self.hal.patch_hardware({"battery_pct": 20.0, "charging": False})
            self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot(), force=True)
            agent.run_single_tick(now_mono=t_mono + 3.0, now_wall=t_wall + 3.0)
            self.assertEqual(len([c for c in calls if c["source"] == "hardware_delta"]), 1, "Must stay edge-latched")
            self.hal.patch_hardware({"battery_pct": 60.0, "charging": True})
            self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot(), force=True)
            agent.run_single_tick(now_mono=t_mono + 4.0, now_wall=t_wall + 4.0)
            self.assertEqual(agent.get_status()["hw_transitions"], 1)

            # 6) Due SQLite reminder triggers via AsyncProactiveAgent tick
            self.wg.add_reminder(title="喝水", time_text="现在", due_at=t_wall + 4.0)
            agent.run_single_tick(now_mono=t_mono + 5.0, now_wall=t_wall + 5.0)
            self.assertFalse(any(c["source"] == "reminder_due" for c in calls))
            self.assertTrue(any(
                event.get("meta", {}).get("source") == "reminder_due" and "喝水" in event.get("text", "")
                for event in self.bb.snapshot()["proactive_events"]
            ))

            # 7) Audio-only / off-camera calm idle check-in timer fires cleanly after idle_checkin_min_s
            session_ctx["present"] = []
            session_ctx["visible_people_count"] = 0
            session_ctx["cam_on"] = False
            agent.touch_user_activity(now_mono=t_mono + 10.0)
            agent.run_single_tick(now_mono=t_mono + 12.0, now_wall=t_wall + 12.0)
            self.assertFalse(any(c["source"] == "ambient_heartbeat" for c in calls))
            agent.run_single_tick(now_mono=t_mono + 30.0, now_wall=t_wall + 30.0)
            self.assertTrue(any(c["source"] == "ambient_heartbeat" for c in calls))
        finally:
            orch.shutdown()

    def test_06_p0_modify_in_place_continuation_micro_epoch_no_crash(self) -> None:
        """P0-1 / P2-2 regression: MODIFY_IN_PLACE after an epoch finished (real PPT next_page) increments page,
        advances micro-epoch, and preserves projector_on lease without crashing or restarting projector."""
        orch = AsyncPreemptibleOrchestrator(
            hal=self.hal, wg=self.wg, bb=self.bb, hw_bb=self.hw_bb, llm=self.llm
        )
        try:
            # First run a finished epoch that opens projector/PPT so projector_on lease stays alive while nodes are done
            r1 = orch.handle_utterance("打开投影播放PPT", async_mode=False, origin="user")
            self.assertTrue(r1.get("ok"))
            orch.wait_until_idle(timeout=8.0)
            ep_before = orch.epoch_id
            act_before = self.hal.get_hardware_snapshot().actuators
            page_before = int(act_before.get("presentation_page", 1))
            self.assertEqual(act_before.get("projector_power"), "on")
            self.assertIn("projector_on", orch.cleanup.snapshot()["active_leases"])

            # Now call _execute_modify_in_place with real PPT next_page action when has_live=False & _epoch_summarized == epoch_id
            r2 = orch._execute_modify_in_place(
                "翻到下一页",
                patch_tasks=[{"id": "p1", "tool": "presentation_control", "args": {"action": "next_page", "page": 1}, "depends_on": []}],
            )
            self.assertTrue(r2.get("ok"), f"MODIFY_IN_PLACE continuation micro-epoch failed: {r2}")
            orch.wait_until_idle(timeout=8.0)
            act_after = self.hal.get_hardware_snapshot().actuators
            self.assertGreater(orch.epoch_id, ep_before, "Continuation micro-epoch must advance epoch_id")
            self.assertEqual(int(act_after.get("presentation_page", 0)), page_before + 1, f"PPT page did not increment: {act_after}")
            self.assertEqual(act_after.get("projector_power"), "on")
            self.assertIn("projector_on", orch.cleanup.snapshot()["active_leases"])
        finally:
            orch.shutdown()

    def test_07_p1_floor_toctou_atomic_cooldown_audio_only_and_debounce(self) -> None:
        """P1-4, P1-5, P2-2, P1-2, P1-6 regressions."""
        import concurrent.futures
        from embodied_skill_runtime.proactive_agent import ProactiveDecision

        ctx_state = {
            "has_sessions": True,
            "in_speech": False,
            "is_ai_speaking": False,
            "mutual_chat": False,
            "present": ["小明"],
            "visual_present": [],
            "visible_people_count": 0,
            "cam_on": False,
            "speaker_ref": "小明",
            "latest_keyframe": "",
        }
        seen_events: list[tuple[str, dict]] = []
        reasoner_sources: list[str] = []

        def toctou_reasoner(bundle: dict, _img: str) -> dict:
            src = (bundle.get("pulse") or {}).get("source", "")
            reasoner_sources.append(src)
            if src == "task_completed":
                # Simulate user starting to speak DURING the slow LLM deliberation!
                ctx_state["in_speech"] = True
                return {
                    "decision": "SPEAK",
                    "thought": "想顺便提议",
                    "topic_key": "toctou:test",
                    "ttl_s": 40,
                    "urgency": "P3_CASUAL",
                    "utterance": "要不要顺便开一下书房灯？",
                    "pending_proposal": {"summary": "开书房灯", "goal_text": "打开书房灯"},
                }
            return {"decision": "SILENT", "thought": "ok"}

        ctrl = ProactiveController(wg=self.wg, bb=self.bb, orch=None, llm=None, reasoner_fn=toctou_reasoner)
        agent = AsyncProactiveAgent(
            controller=ctrl,
            hw_bb=self.hw_bb,
            bb=self.bb,
            context_provider=lambda: dict(ctx_state),
            on_memory_event=lambda et, pl: seen_events.append((et, pl)),
            post_action_settle_s=0.0,
            idle_checkin_min_s=60.0,
        )

        # 1) P1-5: Audio-only (cam_on=False) with off-camera voiceprint speaker present=["小明"]
        #    MUST NOT emit vision_person_seen OR hallucinated person_change vision pulse!
        t0_m, t0_w = 1000.0, 1700000000.0
        agent.touch_user_activity(now_mono=t0_m)
        agent.run_single_tick(now_mono=t0_m + 5.0, now_wall=t0_w + 5.0)
        self.assertEqual(seen_events, [], "Off-camera audio-only speaker must NOT emit vision_person_seen!")
        self.assertNotIn("person_change", reasoner_sources, "cam_on=False must NOT fire hallucinated person_change pulse!")

        # 2) P1-4: Stale floor-lock TOCTOU during LLM deliberation -> MUST DEFER!
        agent.notify_action_completed(
            utterance="打开客厅灯",
            tools_used=["iot_set_device"],
            summary_text="客厅灯已开",
            speaker_person_id="小明",
            origin="user",
            now_mono=t0_m + 6.0,
        )
        res_t = agent.run_single_tick(now_mono=t0_m + 7.0, now_wall=t0_w + 7.0)
        self.assertFalse(res_t["delivered"], "Must DEFER when user started speaking mid-deliberation!")
        self.assertIsNone(self.bb.get_pending_proposal(now=t0_w + 7.0))

        # 3) P2-2: vision_person_seen 20s debounce when cam_on=True
        ctx_state["in_speech"] = False
        ctx_state["cam_on"] = True
        ctx_state["visual_present"] = ["小明"]
        ctx_state["visible_people_count"] = 1
        agent.run_single_tick(now_mono=t0_m + 10.0, now_wall=t0_w + 10.0)
        agent.run_single_tick(now_mono=t0_m + 12.0, now_wall=t0_w + 12.0)
        agent.run_single_tick(now_mono=t0_m + 15.0, now_wall=t0_w + 15.0)
        self.assertEqual(len(seen_events), 1, "vision_person_seen must debounce within 20s window")
        agent.run_single_tick(now_mono=t0_m + 31.0, now_wall=t0_w + 31.0)
        self.assertEqual(len(seen_events), 2, "vision_person_seen should emit again after 20s")

        # 4) P1-4: Concurrent atomic cooldown claim prevents double-speak
        def _race(_idx: int) -> str:
            d = ProactiveDecision(
                decision="SPEAK",
                topic_key="race:same_topic",
                utterance="并发测试播报",
                urgency="P3_CASUAL",
                source="context_event",
            )
            return str(ctrl.shell.handle_decision(d, now=t0_w + 50.0).get("action"))

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            acts = list(ex.map(_race, range(4)))
        self.assertEqual(acts.count("SPOKEN"), 1, f"Atomic cooldown must allow exactly 1 SPOKEN, got {acts}")
        self.assertEqual(acts.count("SUPPRESSED"), 3, f"Remaining 3 concurrent calls must be SUPPRESSED, got {acts}")

        # 5) Zero 50ms busy-spin when has_sessions=False and queue has an overdue item + stale >60s purge
        ctx_state["has_sessions"] = False
        agent.trigger_pulse_async(WakeupPulse(source="task_completed", summary="test"), delay_s=0.0, now_mono=t0_m + 60.0)
        agent.run_single_tick(now_mono=t0_m + 61.0, now_wall=t0_w + 61.0)
        self.assertEqual(agent._next_wait_seconds(), agent.poll_interval_s)
        agent.run_single_tick(now_mono=t0_m + 130.0, now_wall=t0_w + 130.0)
        self.assertEqual(agent.get_status()["queue_depth"], 0, "Stale >60s pulse must be purged when no sessions active")

        # 6) P1-2 & P1-6 structural invariants in server.py
        srv_txt = (Path(__file__).resolve().parent.parent / "server/smart_duplex_embodied_server.py").read_text(encoding="utf-8")
        self.assertIn("has_vis_now = bool(self.video_enabled and kfs_now)", srv_txt)
        self.assertIn("self._qwen_has_visual = has_vis_now", srv_txt)
        self.assertIn("self.hub.wg.get_memory_generation()", srv_txt)
        self.assertIn("self.engine.vision_exec", srv_txt)
        self.assertNotIn("_epoch_final_payloads", (Path(__file__).resolve().parent.parent / "embodied_skill_runtime/async_orchestrator.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
