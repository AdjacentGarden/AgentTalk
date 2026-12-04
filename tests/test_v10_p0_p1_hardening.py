"""Comprehensive behavioral regression suite for ALL P0, P1, P2 & Live Bugs A/B (2026-11-30)."""
from __future__ import annotations

import asyncio
import datetime
import json
import pathlib
import tempfile
import threading
import time
import unittest
from typing import Any

from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.async_proactive_agent import AsyncProactiveAgent
from embodied_skill_runtime.intent_router import IntentRouter
from embodied_skill_runtime.llm_client import CloudPlannerClient
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.plan_compiler import PlanCompiler
from embodied_skill_runtime.proactive_agent import ProactiveController, ProactiveDecision, WakeupPulse
from embodied_skill_runtime.reactive_planner import ReactivePlanner
from embodied_skill_runtime.voiceprint_fusion import AudioVisualIdentityFusion
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, TaskFrame, WorldBlackboard, WorldGraphStore


class _StubVoiceprintEngine:
    """Deterministic CAM++ + F0 stub for testing silent-lip bystander vs off-camera speaker arbitration."""

    def __init__(self, emb: list[float], f0_hz: float = 195.0, voiced_dur_s: float = 1.6) -> None:
        self.emb = list(emb)
        self.f0_hz = float(f0_hz)
        self.voiced_dur_s = float(voiced_dur_s)

    def extract_embedding(self, pcm_f32: Any, sr: int = 16000, apply_vad_trim: bool = True) -> dict[str, Any]:
        return {
            "embedding": list(self.emb),
            "f0_hz": self.f0_hz,
            "voiced_dur_s": self.voiced_dur_s,
            "voiced_pcm": pcm_f32,
            "ms": 1.2,
        }


class TestV10P0P1Hardening(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = pathlib.Path(self._tmp.name) / "wg_hardening.sqlite"
        self.wg = WorldGraphStore(self.db_path)
        self.hal = MockRobotHAL(speed_scale=0.05)
        self.hw_bb = HardwareStateBlackboard()
        self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot(), force=True)
        self.bb = WorldBlackboard(self.wg, self.hw_bb)
        self.llm = CloudPlannerClient(api_key="", config_path="")
        self.orch = AsyncPreemptibleOrchestrator(
            hal=self.hal, wg=self.wg, bb=self.bb, hw_bb=self.hw_bb, llm=self.llm
        )

    def tearDown(self) -> None:
        self.orch.shutdown()
        self.wg.close()
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # Live Bug A: Barge-in topic switch ("算了，要不你介绍一下英伟达吧。") MUST stay C and NEVER cancel movie!
    # ------------------------------------------------------------------
    def test_01_live_bug_a_topic_switch_barge_in_preserves_movie_and_stays_chat(self) -> None:
        r_mov = self.orch.handle_utterance("打开投影放电影", async_mode=False)
        self.assertTrue(r_mov["ok"])
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "on")
        self.assertTrue(self.orch.cleanup.has_active_leases())

        for utt in (
            "算了，要不你介绍一下英伟达吧。",
            "算了，你介绍一下英伟达公司",
            "算了，换个话题聊聊特斯拉吧",
            "不用介绍了，给我讲讲量子计算",
        ):
            promo, rsn = IntentRouter.should_promote_c_to_k(
                utt,
                has_active_tasks=False,
                has_active_leases=True,
            )
            self.assertFalse(promo, f"Topic switch {utt!r} was hijacked C->K: {rsn}")
            dec = IntentRouter.route(utt, self.hw_bb.snapshot(), has_active_tasks=True, gate_label="C")
            self.assertEqual(dec.route, "CHAT_OR_LIVE_VISION", f"Topic switch {utt!r} misrouted to {dec}")
            sc = ReactivePlanner.fast_interrupt_shortcut(
                utt,
                reflex_action=None,
                active_nodes=[],
                is_following=False,
                has_active_leases=True,
            )
            self.assertIsNone(sc, f"fast_interrupt_shortcut misclassified {utt!r} as {sc}")
            mode, _ = ReactivePlanner.classify_offline_barge_in(utt, [], ["projector_on", "media_playing"])
            self.assertNotEqual(mode, "CANCEL_ALL", f"classify_offline_barge_in cancelled movie on {utt!r}")

        # True cancel ("算了不看了" / "关掉投影") MUST still promote and cancel cleanly
        promo_cancel, _ = IntentRouter.should_promote_c_to_k("算了不看了", has_active_tasks=False, has_active_leases=True)
        self.assertTrue(promo_cancel)
        sc_cancel = ReactivePlanner.fast_interrupt_shortcut("算了不看了", None, [], False, has_active_leases=True)
        self.assertEqual((sc_cancel or {}).get("mode"), "CANCEL_ALL")
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "on")

    # ------------------------------------------------------------------
    # Live Bug B: Proactive proposal + "是的。" / "好的" / "关了吧" MUST actually turn OFF light_living_01!
    # ------------------------------------------------------------------
    def test_02_live_bug_b_proactive_proposal_affirm_and_decline_execute_real_hal_state_change(self) -> None:
        # Living room light ON + projector movie ON -> proactive proposal asks to turn off ceiling light
        self.hal.set_iot_device("light_living_01", "on")
        self.assertEqual({d["did"]: d["power"] for d in self.hal.list_iot_devices()}["light_living_01"], "on")

        ctrl = ProactiveController(wg=self.wg, bb=self.bb, orch=self.orch, llm=None)
        for phrase in ("是的。", "好的", "对的", "关了吧", "好吧", "麻烦关一下"):
            self.hal.set_iot_device("light_living_01", "on")
            self.bb.clear_pending_proposal()
            prop = self.bb.set_pending_proposal(
                proposal_id=f"prop_liveb_{phrase}",
                summary="关闭客厅吸顶灯",
                goal_text="把吸顶灯关掉",
                topic_key="movie_lights_dim",
                session_id="ws_sess_1",
                ttl_s=35.0,
            )
            self.assertIsNotNone(prop)
            # Even if 5-State Gate outputs "C", IntentRouter MUST intercept as PROPOSAL_RESOLVE!
            rd = IntentRouter.route(
                phrase,
                self.hw_bb.snapshot(),
                has_active_tasks=False,
                gate_label="C",
                has_pending_proposal=True,
                has_awaiting_resume_confirm=False,
            )
            self.assertEqual(rd.route, "PROPOSAL_RESOLVE", f"{phrase!r} missed PROPOSAL_RESOLVE -> {rd}")
            self.assertEqual(rd.reflex_action, "ACCEPT_PROPOSAL")

            res = ctrl.resolve_pending_proposal(True, session_id="ws_sess_1")
            self.assertTrue(res["ok"], res)
            self.orch.wait_until_idle(timeout=8.0)
            light_state = {d["did"]: d["power"] for d in self.hal.list_iot_devices()}["light_living_01"]
            self.assertEqual(light_state, "off", f"After confirming {phrase!r}, light_living_01 stayed {light_state}!")

        # Single-char decline ("不", "不要", "先别关") must also route to DECLINE_PROPOSAL without changing light
        self.hal.set_iot_device("light_living_01", "on")
        for decl in ("不", "否", "不要", "先别关", "不用了谢谢"):
            rd_d = IntentRouter.route(decl, self.hw_bb.snapshot(), False, gate_label="C", has_pending_proposal=True)
            self.assertEqual(rd_d.route, "PROPOSAL_RESOLVE", f"Decline {decl!r} missed PROPOSAL_RESOLVE")
            self.assertEqual(rd_d.reflex_action, "DECLINE_PROPOSAL")

    # ------------------------------------------------------------------
    # P0-3: Session reset preserves long-term SQLite memory; explicit full wipe clears it
    # ------------------------------------------------------------------
    def test_03_p0_session_reset_preserves_persistent_memory(self) -> None:
        self.wg.upsert_person(display_name="小明", embedding=[1.0, 0.0, 0.0, 0.0])
        self.wg.upsert_person_attribute("小明", "饮食偏好", "不吃辣", source="user_explicit")
        self.wg.add_episode("小明在客厅说不吃辣", kind="dialogue", room_name="客厅", actors=["小明"])
        self.wg.add_reminder(title="喝水", time_text="10分钟后")
        self.wg.upsert_autonomy_grant("auto_living_light", "每天22:00关闭客厅灯", allowed_tools=["iot_set_device"], room_scope="客厅")

        # Default session reset MUST preserve ALL persistent memory tables!
        r_sess = self.orch.reset_runtime()
        self.assertTrue(r_sess["ok"])
        self.assertEqual(r_sess["scope"], "session")
        self.assertFalse(r_sess["persistent_memory_cleared"])
        self.assertEqual(len(self.wg.list_persons()), 1)
        self.assertEqual(len(self.wg.list_person_attributes("小明")), 1)
        self.assertGreaterEqual(len(self.wg.list_recent_episodes(limit=10)), 1)
        self.assertEqual(len(self.wg.list_reminders(status="ACTIVE")), 1)
        self.assertEqual(len(self.wg.list_autonomy_grants(enabled_only=True)), 1)

        # Explicit clear_persistent_memory=True clears learned memory
        r_full = self.orch.reset_runtime(clear_persistent_memory=True, clear_persons=True)
        self.assertTrue(r_full["persistent_memory_cleared"])
        self.assertEqual(self.wg.list_persons(), [])
        self.assertEqual(self.wg.list_recent_episodes(limit=10), [])
        self.assertEqual(self.wg.list_reminders(status="ACTIVE"), [])
        self.assertEqual(self.wg.list_autonomy_grants(enabled_only=True), [])

    # ------------------------------------------------------------------
    # P0-4: Forgetting User A's preference MUST NOT delete User B's attributes or episodes
    # ------------------------------------------------------------------
    def test_04_p0_scoped_forget_does_not_delete_other_users_data(self) -> None:
        pa = self.wg.upsert_person(display_name="小王", embedding=[1.0, 0.0, 0.0, 0.0])
        pb = self.wg.upsert_person(display_name="小李", embedding=[0.0, 1.0, 0.0, 0.0])
        pid_a, pid_b = pa["person_id"], pb["person_id"]
        self.wg.upsert_person_attribute(pid_a, "饮食偏好", "不吃辣", source="user_explicit")
        self.wg.upsert_person_attribute(pid_b, "饮食偏好", "不吃辣", source="user_explicit")
        self.wg.add_episode("小王说自己不吃辣", kind="dialogue", room_name="客厅", actors=[pid_a])
        self.wg.add_episode("小李说自己不吃辣", kind="dialogue", room_name="客厅", actors=[pid_b])

        # 1) Orchestrator path: only A says "忘掉我不吃辣"
        res_a = self.orch.handle_utterance("忘掉我不吃辣", async_mode=False, speaker_person_id=pid_a)
        self.assertTrue(res_a["ok"])
        self.assertEqual(self.wg.list_person_attributes(pid_a, include_candidates=True), [])
        attrs_b = self.wg.list_person_attributes(pid_b, include_candidates=True)
        self.assertEqual(len(attrs_b), 1, f"User B's attribute was wrongly deleted: {attrs_b}")
        eps = self.wg.list_recent_episodes(limit=10)
        self.assertFalse(any("小王" in e["summary"] for e in eps), eps)
        self.assertTrue(any("小李" in e["summary"] for e in eps), f"User B's episode was wrongly deleted: {eps}")

        # 2) AsyncMemoryProcessor path: re-add A's data and process dialogue_turn for A only
        self.wg.upsert_person_attribute(pid_a, "饮食偏好", "不吃辣", source="user_explicit")
        self.wg.add_episode("小王说自己不吃辣", kind="dialogue", room_name="客厅", actors=[pid_a])
        proc = AsyncMemoryProcessor(wg=self.wg, llm=None, use_llm=False)
        self.wg.enqueue_memory_event("dialogue_turn", {"role": "user", "speaker": pid_a, "text": "忘掉我不吃辣", "room_name": "客厅", "gate": "K", "caller_role": "user", "caller_principal_id": pid_a})
        proc.process_pending_batch()
        self.assertEqual(self.wg.list_person_attributes(pid_a, include_candidates=True), [])
        self.assertEqual(len(self.wg.list_person_attributes(pid_b, include_candidates=True)), 1)
        self.assertTrue(any("小李" in e["summary"] for e in self.wg.list_recent_episodes(limit=10)))

        # 3) Unresolved speaker with 2 registered users MUST NOT silently wipe User B!
        self.wg.upsert_person_attribute(pid_a, "饮食偏好", "不吃辣", source="user_explicit")
        res_unk = self.orch.handle_utterance("忘掉我不吃辣", async_mode=False, speaker_person_id="")
        self.assertTrue(res_unk["ok"])
        self.assertEqual(len(self.wg.list_person_attributes(pid_a, include_candidates=True)), 1)
        self.assertEqual(len(self.wg.list_person_attributes(pid_b, include_candidates=True)), 1)

    # ------------------------------------------------------------------
    # P0-5: Structured autonomy grant strict verification (device, action, person, time window)
    # ------------------------------------------------------------------
    def test_05_p0_autonomy_grant_strict_scope_verification(self) -> None:
        self.wg.upsert_autonomy_grant(
            "auto_living_light_22",
            "每天晚上22:00关闭客厅灯",
            allowed_tools=["iot_set_device"],
            room_scope="客厅",
            person_id="p_alice",
            autonomy_tier=2,
        )
        iot_devs = list(self.hal.list_iot_devices()) + [
            {"did": "plug_living_02", "display_name": "客厅加湿器插座", "room_name": "客厅", "device_type": "plug", "power": "off", "reversible": True, "risk_level": "low"},
            {"did": "light_living_02", "display_name": "客厅氛围灯", "room_name": "客厅", "device_type": "light", "power": "off", "reversible": True, "risk_level": "low"},
        ]
        ts_2200 = datetime.datetime(2026, 11, 30, 22, 0, 0).timestamp()
        ts_1400 = datetime.datetime(2026, 11, 30, 14, 0, 0).timestamp()

        # Exact match (light_living_01, off, p_alice, 22:00) -> ALLOW
        ok_exact, _ = PlanCompiler.check_proactive_act_authorization(
            [{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "off"}}],
            self.wg, iot_devs, room_name="客厅", speaker_person_id="p_alice", now_ts=ts_2200,
        )
        self.assertTrue(ok_exact)

        # Same room OTHER device + ON action -> MUST DENY!
        ok_other_dev, _ = PlanCompiler.check_proactive_act_authorization(
            [{"id": "t1", "tool": "iot_set_device", "args": {"did": "plug_living_02", "power": "on"}}],
            self.wg, iot_devs, room_name="客厅", speaker_person_id="p_alice", now_ts=ts_2200,
        )
        self.assertFalse(ok_other_dev)

        # Same device but wrong action ("on" instead of "off") -> MUST DENY!
        ok_wrong_act, _ = PlanCompiler.check_proactive_act_authorization(
            [{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "on"}}],
            self.wg, iot_devs, room_name="客厅", speaker_person_id="p_alice", now_ts=ts_2200,
        )
        self.assertFalse(ok_wrong_act)

        # Same room 2nd light NOT bound to grant -> MUST DENY!
        ok_second_light, _ = PlanCompiler.check_proactive_act_authorization(
            [{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_living_02", "power": "off"}}],
            self.wg, iot_devs, room_name="客厅", speaker_person_id="p_alice", now_ts=ts_2200,
        )
        self.assertFalse(ok_second_light)

        # Wrong time window (14:00 instead of 22:00) -> MUST DENY!
        ok_wrong_time, _ = PlanCompiler.check_proactive_act_authorization(
            [{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "off"}}],
            self.wg, iot_devs, room_name="客厅", speaker_person_id="p_alice", now_ts=ts_1400,
        )
        self.assertFalse(ok_wrong_time)

        # Wrong / missing person -> MUST DENY!
        ok_wrong_person, _ = PlanCompiler.check_proactive_act_authorization(
            [{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "off"}}],
            self.wg, iot_devs, room_name="客厅", speaker_person_id="p_bob", now_ts=ts_2200,
        )
        self.assertFalse(ok_wrong_person)
        ok_missing_person, _ = PlanCompiler.check_proactive_act_authorization(
            [{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "off"}}],
            self.wg, iot_devs, room_name="客厅", speaker_person_id="", now_ts=ts_2200,
        )
        self.assertFalse(ok_missing_person)

    # ------------------------------------------------------------------
    # P1-3: Silent-lip registered bystander MUST NOT hijack high-confidence off-camera voiceprint
    # ------------------------------------------------------------------
    def test_06_p1_silent_lip_bystander_does_not_hijack_off_camera_voiceprint(self) -> None:
        import numpy as np

        emb_alice = [1.0] + [0.0] * 15
        emb_bob = [0.0, 1.0] + [0.0] * 14
        pa = self.wg.upsert_person(display_name="爱丽丝", embedding=emb_alice)
        pb = self.wg.upsert_person(display_name="鲍勃", embedding=emb_bob)
        self.wg.update_person_voiceprint(pa["person_id"], voice_embedding=emb_alice, f0_hz=210.0)
        self.wg.update_person_voiceprint(pb["person_id"], voice_embedding=emb_bob, f0_hz=110.0)

        fusion = AudioVisualIdentityFusion(wg=self.wg, vp_engine=_StubVoiceprintEngine(emb_alice, f0_hz=210.0))
        pcm = np.zeros(16000, dtype=np.float32)
        vis_with_silent_bob = {
            "cam_on": True,
            "scene": "单人",
            "pose": "正视",
            "lip": "静止",
            "vis_tier": "HIGH",
            "mutual_chat": False,
            "reason": "single_face",
            "people": [
                {
                    "slot_idx": 1,
                    "track_id": "t_bob",
                    "person_id": pb["person_id"],
                    "display_name": "鲍勃",
                    "registered": True,
                    "side": "中",
                    "pose": "正视",
                    "lip": "静止",
                    "lip_act": 0.05,
                    "vis_tier": "HIGH",
                    "is_active_speaker": True,
                }
            ],
            "active_speaker": {
                "slot_idx": 1,
                "track_id": "t_bob",
                "person_id": pb["person_id"],
                "display_name": "鲍勃",
                "registered": True,
                "lip": "静止",
                "is_active_speaker": True,
            },
        }
        res = fusion.fuse_utterance(pcm_f32=pcm, vis_summary=vis_with_silent_bob, hf_ratio=0.05, eff_rms_dbfs=-20.0, snr_db=22.0)
        self.assertEqual((res.get("active_speaker") or {}).get("person_id"), pa["person_id"], res)
        self.assertEqual((res.get("active_speaker") or {}).get("display_name"), "爱丽丝")
        self.assertEqual(res["voice_match"]["source"], "voice_off_camera_override_static_bystander")
        self.assertFalse(res["people"][0]["is_active_speaker"])

    # ------------------------------------------------------------------
    # P1-4 & P1-5: No same-tick proposal clobbering, session/ID check, no TypeError retry, slow-LLM floor & reset fence
    # ------------------------------------------------------------------
    def test_07_p1_proposal_ownership_no_overwrite_no_typeerror_retry_and_reset_fence(self) -> None:
        # 1) Atomic no-overwrite & session/proposal_id verification
        p1 = self.bb.set_pending_proposal(
            proposal_id="prop_1", summary="关灯", goal_text="关闭客厅灯", session_id="sess_A", speaker_person_id="p_alice", ttl_s=35.0
        )
        self.assertIsNotNone(p1)
        p2 = self.bb.set_pending_proposal(
            proposal_id="prop_2", summary="关投影", goal_text="关闭投影", session_id="sess_A", ttl_s=35.0, allow_overwrite=False
        )
        self.assertIsNone(p2, "Second proposal must NOT overwrite active unexpired PendingProposal!")
        self.assertEqual(self.bb.get_pending_proposal()["proposal_id"], "prop_1")

        ctrl = ProactiveController(wg=self.wg, bb=self.bb, orch=self.orch, llm=None)
        # Wrong session_id MUST fail and leave proposal intact
        bad_sess = ctrl.resolve_pending_proposal(True, session_id="sess_B")
        self.assertFalse(bad_sess["ok"])
        self.assertEqual(bad_sess["error"], "proposal_session_mismatch")
        self.assertIsNotNone(self.bb.get_pending_proposal())

        # Wrong proposal_id MUST fail and leave proposal intact
        bad_id = ctrl.resolve_pending_proposal(True, proposal_id="prop_wrong", session_id="sess_A")
        self.assertFalse(bad_id["ok"])
        self.assertEqual(bad_id["error"], "proposal_id_mismatch")

        # 2) Internal TypeError inside handle_utterance MUST NOT trigger a second retry with origin='user'!
        origins_seen: list[str] = []

        class _BuggyOrch:
            def handle_utterance(self, utterance: str, async_mode: bool = True, origin: str = "user", speaker_person_id: str = "", present_person_ids: Any = ()):
                origins_seen.append(origin)
                raise TypeError("internal bug inside handle_utterance")

        ctrl_bug = ProactiveController(wg=self.wg, bb=self.bb, orch=_BuggyOrch(), llm=None)
        with self.assertRaises(TypeError):
            ctrl_bug.resolve_pending_proposal(True, proposal_id="prop_1", session_id="sess_A", speaker_person_id="p_alice")
        self.assertEqual(origins_seen, ["proposal_resolve"], f"Must NOT retry as user on internal TypeError: {origins_seen}")

        # 3) Slow LLM deliberation: speech starts mid-call (even with explicit in_speech=False!) -> DEFERRED!
        live_ctx = {"has_sessions": True, "in_speech": False, "is_ai_speaking": False, "mutual_chat": False, "present": [], "visual_present": [], "visible_people_count": 0, "cam_on": False, "speaker_ref": "", "latest_keyframe": "", "primary_session_id": "sess_A"}

        def slow_reasoner_speech(_ctx: dict[str, Any], _src: str) -> dict[str, Any]:
            live_ctx["in_speech"] = True  # User starts speaking mid-LLM call!
            return {"decision": "SPEAK", "utterance": "要关灯吗？", "topic_key": "slow_t1", "urgency": "P3_AMBIENT", "pending_proposal": {"summary": "关灯", "goal_text": "关闭客厅灯"}}

        ctrl_slow = ProactiveController(wg=self.wg, bb=self.bb, orch=self.orch, reasoner_fn=slow_reasoner_speech)
        ap = AsyncProactiveAgent(
            controller=ctrl_slow, hw_bb=self.hw_bb, bb=self.bb,
            context_provider=lambda: dict(live_ctx),
            session_gen_fn=lambda sid: 0 if sid == live_ctx["primary_session_id"] else None,
        )
        res_spk = ap.trigger_pulse_sync(WakeupPulse(source="context_event", summary="test"), in_speech=False, is_ai_speaking=False, mutual_chat=False)
        self.assertEqual(res_spk["result"]["action"], "DEFERRED", f"Explicit initial False bypassed live floor check: {res_spk}")

        # 4) Slow LLM deliberation interrupted by reset -> DROPPED_RESET, zero recreated proposal!
        live_ctx["in_speech"] = False
        self.bb.clear_pending_proposal()

        def slow_reasoner_reset(_ctx: dict[str, Any], _src: str) -> dict[str, Any]:
            self.orch.reset_runtime()  # Reset happens during slow deliberation!
            return {"decision": "SPEAK", "utterance": "旧提议", "topic_key": "slow_t2", "urgency": "P3_AMBIENT", "pending_proposal": {"summary": "旧提议", "goal_text": "关闭客厅灯"}}

        ctrl_rst = ProactiveController(wg=self.wg, bb=self.bb, orch=self.orch, reasoner_fn=slow_reasoner_reset)
        ap_rst = AsyncProactiveAgent(
            controller=ctrl_rst, hw_bb=self.hw_bb, bb=self.bb,
            context_provider=lambda: dict(live_ctx),
            session_gen_fn=lambda sid: 0 if sid == live_ctx["primary_session_id"] else None,
        )
        res_rst = ap_rst.trigger_pulse_sync(WakeupPulse(source="context_event", summary="test"))
        self.assertEqual(res_rst["result"]["action"], "DROPPED_RESET", res_rst)
        self.assertIsNone(self.bb.get_pending_proposal(), "Stale pre-reset deliberation must NEVER recreate a PendingProposal!")

    # ------------------------------------------------------------------
    # P1-7: Autonomy rule saving emits ONLY 1 metadata task (no immediate device-off, no duplicate grant) & strict revoke
    # ------------------------------------------------------------------
    def test_08_p1_autonomy_rule_no_immediate_action_and_strict_revoke(self) -> None:
        # Movie playing -> saying "以后每天晚上十点自动关闭投影" must NOT stop movie or close projector NOW!
        self.orch.handle_utterance("打开投影放电影", async_mode=False)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "on")
        _, tasks_p, rej_p, _, _ = self.orch.planner.offline_fallback_plan(
            "以后每天晚上十点自动关闭投影", self.hal.list_iot_devices(), self.hw_bb.snapshot()
        )
        self.assertEqual([t["tool"] for t in tasks_p], ["autonomy_grant_manage"], f"Dragged immediate actions: {tasks_p}")
        self.assertEqual(rej_p, [])

        # Timed light grant emits exactly 1 autonomy_grant_manage (NOT 2 grants and NOT immediate iot_set_device!)
        _, tasks_l, _, _, _ = self.orch.planner.offline_fallback_plan(
            "以后每天晚上十点自动关闭客厅灯", self.hal.list_iot_devices(), self.hw_bb.snapshot()
        )
        self.assertEqual([t["tool"] for t in tasks_l], ["autonomy_grant_manage"], f"Wrong tasks: {tasks_l}")

        # Strict revoke: sole grant in 客厅 is for PROJECTION; saying "撤销客厅自动关灯授权" MUST NOT revoke projection grant or delete preferences!
        self.wg.upsert_autonomy_grant("auto_living_projection", "每天22:00关闭客厅投影", allowed_tools=["projector_control", "media_player"], room_scope="客厅")
        self.wg.upsert_scene_preference("lighting", "habit", "晚上调暗灯光", room_name="客厅", source="user_explicit", verified=True)
        r_rev = self.orch.handle_utterance("撤销客厅自动关灯授权", async_mode=False)
        self.assertTrue(r_rev["ok"])
        grants_left = self.wg.list_autonomy_grants(enabled_only=True)
        self.assertEqual(len(grants_left), 1, f"Unrelated projection grant in same room was wrongly revoked: {grants_left}")
        self.assertEqual(grants_left[0]["scope_key"], "auto_living_projection")
        self.assertIn("habit", self.wg.get_scene_preferences("lighting"), "Lighting preference deleted even though no grant matched!")

    # ------------------------------------------------------------------
    # P1-8: Stale MODIFY_IN_PLACE epoch race + DROP_RESUMABLE preserves unrelated projector & other paused frames
    # ------------------------------------------------------------------
    def test_09_p1_stale_modify_in_place_and_scoped_drop_resumable(self) -> None:
        # 1) Epoch 1 stale MODIFY_IN_PLACE must NEVER cancel epoch 2 nodes!
        r1 = self.orch.handle_utterance("打开投影播放PPT", async_mode=False)
        self.assertTrue(r1["ok"])
        ep1 = self.orch.epoch_id
        # Advance to epoch 2 with a PENDING presentation node
        with self.orch._state_lock:
            self.orch.epoch_id += 1
            ep2 = self.orch.epoch_id
            from embodied_skill_runtime.async_orchestrator import DAGNode
            self.orch.nodes["ppt_ep2"] = DAGNode(
                id="ppt_ep2", tool="presentation_control", title="PPT", args={"action": "next_page"}, depends_on=[], resources=["projector"], epoch_id=ep2, utterance="下一页"
            )
            self.orch.node_order = ["ppt_ep2"]

        stale_res = self.orch._execute_modify_in_place(
            "取消PPT", cancel_node_ids=["ppt_ep2"], target_domain="ppt", orig_ep=ep1
        )
        self.assertFalse(stale_res.get("ok"), stale_res)
        self.assertTrue(stale_res.get("stale"), stale_res)
        self.assertEqual(self.orch.nodes["ppt_ep2"].status, "PENDING", "Stale epoch 1 modify cancelled epoch 2 node!")

        # 2) DROP_RESUMABLE of paused fitness frame MUST keep unrelated projector ON AND keep PAUSED state when another frame exists!
        self.orch.reset_runtime()
        self.orch.handle_utterance("打开投影放电影", async_mode=False)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "on")
        fit_frame = TaskFrame(
            frame_id="tf_fit_1",
            original_utterance="做俯卧撑5个",
            pause_reason="USER_PAUSE",
            status="AWAITING_CONFIRM",
            nodes=[{"id": "f1", "tool": "fitness_counter", "args": {"exercise": "push_up", "target_count": 5}, "status": "PAUSED"}],
            required_leases=["fitness_running", "head_up"],
        )
        search_frame = TaskFrame(
            frame_id="tf_search_2",
            original_utterance="去卧室找钥匙",
            pause_reason="USER_PAUSE",
            status="SUSPENDED",
            nodes=[{"id": "s1", "tool": "navigate_to_room", "args": {"room_name": "卧室"}, "status": "PENDING"}],
            required_leases=[],
        )
        self.bb.push_task_frame(search_frame)
        self.bb.push_task_frame(fit_frame)
        self.bb.set_task_state("PAUSED", "任务暂停")

        r_drop = self.orch._execute_drop_resumable("不用继续俯卧撑了")
        self.assertTrue(r_drop["ok"])
        self.assertEqual(r_drop["dropped_frame_id"], "tf_fit_1")
        # Unrelated projector MUST remain ON!
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "on", "DROP_RESUMABLE killed unrelated projector!")
        self.assertIn("projector_on", self.orch.cleanup.snapshot()["active_leases"])
        # Because search_frame is still SUSPENDED, task_state MUST remain PAUSED (not IDLE)!
        self.assertEqual(self.bb.get_task_state(), "PAUSED", "task_state wrongly reset to IDLE while search_frame is still SUSPENDED!")

    # ------------------------------------------------------------------
    # Round 3 P0-A: Chinese verb+room+device autonomy phrasing & fail-closed empty allowed_actions
    # ------------------------------------------------------------------
    def test_10_r3_p0_autonomy_direction_parsing_and_fail_closed_directional_tools(self) -> None:
        iot_devs = list(self.hal.list_iot_devices())
        ts_2200 = datetime.datetime(2026, 11, 30, 22, 0, 0).timestamp()

        # 1) "以后每天晚上十点自动关客厅灯" -> allowed_actions MUST be ["off"] (NOT []!), denying power="on"!
        r1 = self.orch.handle_utterance("以后每天晚上十点自动关客厅灯", async_mode=False)
        self.assertTrue(r1["ok"])
        gs = self.wg.list_autonomy_grants(enabled_only=True)
        self.assertEqual(len(gs), 1, gs)
        self.assertEqual(gs[0]["constraints"].get("allowed_actions"), ["off"], gs[0])
        ok_off, _ = PlanCompiler.check_proactive_act_authorization(
            [{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "off"}}],
            self.wg, iot_devs, room_name="客厅", now_ts=ts_2200,
        )
        ok_on, _ = PlanCompiler.check_proactive_act_authorization(
            [{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "on"}}],
            self.wg, iot_devs, room_name="客厅", now_ts=ts_2200,
        )
        self.assertTrue(ok_off)
        self.assertFalse(ok_on, "P0-A REGRESSION: '自动关客厅灯' wrongly allowed power='on'!")

        # 2) "以后天黑自动开客厅灯" -> distinct scope_key, allowed_actions == ["on"], denies power="off"!
        self.wg.delete_autonomy_grant(gs[0]["scope_key"])
        r2 = self.orch.handle_utterance("以后天黑自动开客厅灯", async_mode=False)
        self.assertTrue(r2["ok"])
        gs2 = self.wg.list_autonomy_grants(enabled_only=True)
        self.assertEqual(len(gs2), 1, gs2)
        self.assertEqual(gs2[0]["constraints"].get("allowed_actions"), ["on"], gs2[0])
        ok_on2_no_ctx, rsn_no_ctx = PlanCompiler.check_proactive_act_authorization(
            [{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "on"}}],
            self.wg, iot_devs, room_name="客厅", now_ts=ts_2200,
        )
        self.assertFalse(ok_on2_no_ctx, f"Expected ambient_dark grant to fail closed without context: {rsn_no_ctx}")
        ok_on2, _ = PlanCompiler.check_proactive_act_authorization(
            [{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "on"}}],
            self.wg, iot_devs, room_name="客厅", now_ts=ts_2200, context={"ambient_dark": True},
        )
        ok_off2, _ = PlanCompiler.check_proactive_act_authorization(
            [{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "off"}}],
            self.wg, iot_devs, room_name="客厅", now_ts=ts_2200, context={"ambient_dark": True},
        )
        self.assertTrue(ok_on2)
        self.assertFalse(ok_off2, "P0-A REGRESSION: '自动开客厅灯' wrongly allowed power='off'!")

        # 3) Manual ambiguous grant with empty allowed_actions MUST fail closed for directional iot_set_device!
        self.wg.delete_autonomy_grant(gs2[0]["scope_key"])
        self.wg.upsert_autonomy_grant(
            "ambig_living_light",
            "客厅灯自动处理",
            allowed_tools=["iot_set_device"],
            room_scope="客厅",
            autonomy_tier=2,
            allowed_actions=[],
        )
        ok_ambig_on, _ = PlanCompiler.check_proactive_act_authorization(
            [{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "on"}}],
            self.wg, iot_devs, room_name="客厅", now_ts=ts_2200,
        )
        self.assertFalse(ok_ambig_on, "P0-A REGRESSION: empty allowed_actions failed open on directional tool!")

    # ------------------------------------------------------------------
    # Round 3 P1-A: Memory daemon revoke non-destruction & same-batch cross-speaker forget isolation
    # ------------------------------------------------------------------
    def test_11_r3_p1_memory_daemon_revoke_nondestructive_and_cross_speaker_batch_isolation(self) -> None:
        # 1) Single-user household: autonomy revoke turn in inbox MUST NOT delete/tombstone unrelated person_attrs or projection prefs!
        pm = self.wg.upsert_person(display_name="小明", embedding=[1.0, 0.0, 0.0, 0.0])
        pid_m = pm["person_id"]
        self.wg.upsert_person_attribute(pid_m, "作息", "每天晚上十点睡觉", source="user_explicit")
        self.wg.upsert_scene_preference("projection", "schedule", "每天晚上十点看电影", room_name="客厅", source="user_explicit", verified=True)

        proc = AsyncMemoryProcessor(wg=self.wg, llm=None, use_llm=False)
        self.wg.enqueue_memory_event(
            "dialogue_turn",
            {"role": "user", "speaker": pid_m, "room_name": "客厅", "text": "撤销每天晚上十点自动关客厅灯的授权", "gate": "K", "caller_role": "user", "caller_principal_id": pid_m},
        )
        proc.process_pending_batch()

        attrs_after = self.wg.list_person_attributes(pid_m, include_candidates=True)
        self.assertEqual(len(attrs_after), 1, f"P1-A REGRESSION: revoke wiped unrelated person_attr: {attrs_after}")
        self.assertEqual(attrs_after[0]["attr_key"], "作息")
        proj_prefs = self.wg.get_scene_preferences("projection")
        self.assertIn("schedule", proj_prefs, f"P1-A REGRESSION: revoke wiped unrelated projection pref: {proj_prefs}")
        self.assertFalse(self.wg.is_tombstoned("person_attribute", pid_m, "作息"))
        self.assertFalse(self.wg.is_tombstoned("scene_preference", "projection", "schedule"))

        # 2) Two-person household same batch: Bob remembers "喜欢喝美式", Alice forgets "喜欢喝美式" -> Bob's memory MUST survive!
        pa = self.wg.upsert_person(display_name="爱丽丝", embedding=[0.0, 1.0, 0.0, 0.0])
        pb = self.wg.upsert_person(display_name="鲍勃", embedding=[0.0, 0.0, 1.0, 0.0])
        pid_a, pid_b = pa["person_id"], pb["person_id"]
        self.wg.upsert_person_attribute(pid_a, "饮品偏好", "喜欢喝美式", source="user_explicit")
        self.wg.enqueue_memory_event(
            "dialogue_turn",
            {"role": "user", "speaker": pid_b, "room_name": "客厅", "text": "记住我喜欢喝美式", "gate": "K", "caller_role": "user", "caller_principal_id": pid_b},
        )
        self.wg.enqueue_memory_event(
            "dialogue_turn",
            {"role": "user", "speaker": pid_a, "room_name": "客厅", "text": "忘掉我喜欢喝美式", "gate": "K", "caller_role": "user", "caller_principal_id": pid_a},
        )
        proc.process_pending_batch()

        self.assertEqual(self.wg.list_person_attributes(pid_a, include_candidates=True), [])
        bob_attrs = self.wg.list_person_attributes(pid_b, include_candidates=True)
        bob_eps = [e for e in self.wg.list_recent_episodes(limit=20) if pid_b in (e.get("actors") or [])]
        bob_has_coffee = any("美式" in f"{a.get('attr_value', '')}" for a in bob_attrs) or any("美式" in str(e.get("summary") or "") for e in bob_eps)
        self.assertTrue(bob_has_coffee, f"P1-A REGRESSION: Alice's forget blocked Bob's same-batch memory! attrs={bob_attrs} eps={bob_eps}")

    # ------------------------------------------------------------------
    # Round 3 P1-B: Action-scoped grant coexistence, strict revoke, & cloud-streaming no-bundle/no-dup guard
    # ------------------------------------------------------------------
    def test_12_r3_p1_autonomy_coexistence_strict_revoke_and_streaming_dedup_guard(self) -> None:
        # 1) Grant BOTH "天黑自动开客厅灯" and "每天晚上十点自动关客厅灯" -> BOTH coexist with distinct scope_keys!
        self.orch.handle_utterance("以后天黑自动开客厅灯", async_mode=False)
        self.orch.handle_utterance("以后每天晚上十点自动关客厅灯", async_mode=False)
        gs = self.wg.list_autonomy_grants(enabled_only=True)
        self.assertEqual(len(gs), 2, f"P1-B REGRESSION: on/off grants collided: {gs}")

        # Revoking "撤销客厅自动关灯授权" MUST keep "天黑自动开客厅灯" intact!
        self.orch.handle_utterance("撤销客厅自动关灯授权", async_mode=False)
        gs_after = self.wg.list_autonomy_grants(enabled_only=True)
        self.assertEqual(len(gs_after), 1, f"P1-B REGRESSION: revoking off deleted on: {gs_after}")
        self.assertEqual(gs_after[0]["constraints"].get("allowed_actions"), ["on"], gs_after[0])

        # Even if a legacy grant used generic scope_key="auto_living_light" with allowed_actions=["on"],
        # revoking "关灯" MUST NOT blindly delete it by exact key match!
        self.wg.delete_autonomy_grant(gs_after[0]["scope_key"])
        self.wg.upsert_autonomy_grant(
            "auto_living_light",
            "天黑自动开客厅灯",
            allowed_tools=["iot_set_device"],
            room_scope="客厅",
            autonomy_tier=2,
            allowed_actions=["on"],
        )
        self.orch._execute_node_work(
            self.orch._make_dag_node(
                {
                    "id": "rev1",
                    "tool": "autonomy_grant_manage",
                    "args": {"action": "revoke", "scope_key": "auto_living_light", "room_scope": "客厅", "description": "撤销客厅自动关灯授权"},
                    "depends_on": [],
                },
                0,
                self.orch.epoch_id,
                utterance="撤销客厅自动关灯授权",
            )
        )
        self.assertEqual(len(self.wg.list_autonomy_grants(enabled_only=True)), 1, "P1-B REGRESSION: blind skey revoke deleted 'on' grant!")

        # 2) Cloud streaming mock returning [autonomy_grant_manage, iot_set_device(off)] -> 1 grant, 0 light toggles!
        self.hal.set_iot_device("light_living_01", "on")

        class _FakeStreamLLM:
            configured = True

            def __init__(self, lines: list[str]) -> None:
                self._lines = list(lines)

            def chat_stream_lines(self, messages: Any, *, on_line: Any, **kwargs: Any):
                for ln in self._lines:
                    on_line(ln)
                return "\n".join(self._lines), {"ok": True, "model": "fake-stream", "latency_s": 0.01}

            def chat(self, *args: Any, **kwargs: Any):
                return "", {"ok": True, "model": "fake-stream", "latency_s": 0.01}

        self.orch.llm = _FakeStreamLLM([
            json.dumps({"type": "task", "id": "t1", "tool": "autonomy_grant_manage", "args": {"action": "grant", "scope_key": "auto_living_light", "description": "每天22:00自动关闭客厅灯", "allowed_tools": ["iot_set_device"], "room_scope": "客厅", "autonomy_tier": 2}}, ensure_ascii=False),
            json.dumps({"type": "task", "id": "t2", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "off"}}, ensure_ascii=False),
        ])
        r_s1 = self.orch.handle_utterance("以后每天晚上十点自动关闭客厅灯", async_mode=False)
        self.assertTrue(r_s1["ok"])
        nodes_s1 = (r_s1.get("dag") or {}).get("nodes") or []
        self.assertEqual([n["tool"] for n in nodes_s1], ["autonomy_grant_manage"], f"P1-B REGRESSION: duplicate/bundled nodes: {nodes_s1}")
        self.assertEqual({d["did"]: d["power"] for d in self.hal.list_iot_devices()}["light_living_01"], "on", "P1-B REGRESSION: light turned off immediately!")

        # 3) Movie playing + cloud streaming mock returning [OVERRIDE_REPLACE, autonomy_grant_manage, projector_control(off), head_control(0)]
        #    -> MUST execute ONLY autonomy_grant_manage AND keep movie playing ON!
        self.orch.llm = self.llm  # offline planner to start movie
        self.orch.handle_utterance("打开投影放电影", async_mode=False)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "on")
        self.orch.llm = _FakeStreamLLM([
            json.dumps({"type": "decision", "mode": "OVERRIDE_REPLACE", "ack": "好的，已记住规则。"}, ensure_ascii=False),
            json.dumps({"type": "task", "id": "t1", "tool": "autonomy_grant_manage", "args": {"action": "grant", "scope_key": "auto_living_projection_off", "description": "每天晚上10点自动关闭投影", "allowed_tools": ["projector_control", "media_player"], "room_scope": "客厅", "autonomy_tier": 2}}, ensure_ascii=False),
            json.dumps({"type": "task", "id": "t2", "tool": "projector_control", "args": {"power": "off"}}, ensure_ascii=False),
            json.dumps({"type": "task", "id": "t3", "tool": "head_control", "args": {"pitch_deg": 0.0}}, ensure_ascii=False),
        ])
        r_s2 = self.orch.handle_utterance("以后每天晚上10点自动关闭投影", async_mode=False)
        self.assertTrue(r_s2["ok"])
        nodes_s2 = (r_s2.get("dag") or {}).get("nodes") or []
        self.assertEqual([n["tool"] for n in nodes_s2], ["autonomy_grant_manage"], f"P1-B REGRESSION: bundled projector off: {nodes_s2}")
        snap_act = self.hal.get_hardware_snapshot().actuators
        self.assertEqual(snap_act["projector_power"], "on", "P1-B REGRESSION: saving future projection rule turned off playing movie!")
        self.assertEqual(snap_act["media_state"], "playing")

    # ------------------------------------------------------------------
    # Round 3 P2-C: Deferred proactive proposals preserve session_id, speaker_person_id, and reset_generation
    # ------------------------------------------------------------------
    def test_13_r3_p2_deferred_proposal_preserves_ownership_and_reset_fence(self) -> None:
        ctrl = ProactiveController(wg=self.wg, bb=self.bb, orch=self.orch, llm=None)
        dec = ProactiveDecision(
            decision="SPEAK",
            thought="test",
            topic_key="defer_own_1",
            urgency="P2_TIMELY",
            utterance="客厅灯还开着，要关掉吗？",
            pending_proposal={"summary": "关客厅灯", "goal_text": "关闭客厅灯"},
        )
        r_def = ctrl.shell.handle_decision(
            dec,
            in_speech=True,
            session_id="ws_alice",
            speaker_person_id="p_alice",
            expected_reset_gen=self.bb.get_reset_generation(),
        )
        self.assertEqual(r_def["action"], "DEFERRED")
        flushed = ctrl.shell.flush_deferred(in_speech=False, orch=self.orch)
        self.assertEqual(len(flushed), 1)
        self.assertEqual(flushed[0]["action"], "SPOKEN")
        prop = self.bb.get_pending_proposal()
        self.assertIsNotNone(prop)
        self.assertEqual(prop["session_id"], "ws_alice")
        self.assertEqual(prop["speaker_person_id"], "p_alice")

        # Stale reset_generation in deferred queue is dropped cleanly after reset!
        self.bb.clear_pending_proposal()
        dec2 = ProactiveDecision(
            decision="SPEAK",
            thought="test2",
            topic_key="defer_own_2",
            urgency="P2_TIMELY",
            utterance="旧提议",
            pending_proposal={"summary": "旧提议", "goal_text": "关闭客厅灯"},
        )
        ctrl.shell.handle_decision(
            dec2,
            in_speech=True,
            session_id="ws_alice",
            speaker_person_id="p_alice",
            expected_reset_gen=self.bb.get_reset_generation(),
        )
        self.bb.reset_runtime()
        flushed2 = ctrl.shell.flush_deferred(in_speech=False, orch=self.orch)
        self.assertEqual(flushed2[0]["action"], "DROPPED_RESET")
        self.assertIsNone(self.bb.get_pending_proposal())


if __name__ == "__main__":
    unittest.main()
