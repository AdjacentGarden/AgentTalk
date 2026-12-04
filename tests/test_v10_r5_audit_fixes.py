#!/usr/bin/env python3
"""Comprehensive Round-5 P0/P1 audit regression tests across Batches 1, 2, and 3."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from typing import Any

from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "server") not in sys.path:
    sys.path.insert(0, str(ROOT / "server"))
if str(ROOT / "vision_base") not in sys.path:
    sys.path.insert(0, str(ROOT / "vision_base"))

import smart_duplex_embodied_server as emb_srv  # noqa: E402
import smart_duplex_vision_server as vis_srv  # noqa: E402
from embodied_skill_runtime import (  # noqa: E402
    AsyncMemoryDaemon,
    AsyncPreemptibleOrchestrator,
    CloudPlannerClient,
    HardwareStateBlackboard,
    IntentRouter,
    MockRobotHAL,
    PlanCompiler,
    ProactiveController,
    ProactiveDecision,
    ReactivePlanner,
    WakeupPulse,
    WorldBlackboard,
    WorldGraphStore,
)
from embodied_skill_runtime.safety_kernel import SafetyKernel  # noqa: E402
from embodied_skill_runtime.plan_compiler import _is_read_only_safe_task  # noqa: E402
from embodied_skill_runtime.voice_policy import (  # noqa: E402
    can_silent_pure_stop,
    is_narrow_emergency_chassis_stop,
    should_retract_barge_confirmed,
)


def _dummy_classify_5state(**kwargs: Any):
    txt = str(kwargs.get("text") or "")
    if "客厅灯" in txt or "别动" in txt or "停下" in txt:
        return "K", {"C": 0.02, "K": 0.96, "B": 0.0, "W": 0.0, "R": 0.02}, 1.0
    if "门禁权限" in txt:
        return "K", {"C": 0.02, "K": 0.96, "B": 0.0, "W": 0.0, "R": 0.02}, 1.0
    if "钥匙放哪了" in txt:
        return "C", {"C": 0.85, "K": 0.03, "B": 0.0, "W": 0.02, "R": 0.10}, 1.0
    if "灰色重试话术" in txt:
        return "R", {"C": 0.36, "K": 0.02, "B": 0.02, "W": 0.04, "R": 0.56}, 1.0
    return "C", {"C": 0.92, "K": 0.02, "B": 0.01, "W": 0.01, "R": 0.04}, 1.0


class _DummyEngine:
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        from concurrent.futures import ThreadPoolExecutor
        self.cpu_exec = ThreadPoolExecutor(max_workers=2)
        self.control_exec = ThreadPoolExecutor(max_workers=1)
        self.orch_exec = ThreadPoolExecutor(max_workers=2)
        self.vision_exec = ThreadPoolExecutor(max_workers=1)
        self.proactive_exec = ThreadPoolExecutor(max_workers=1)
        self.fast_gpu_exec = ThreadPoolExecutor(max_workers=1)
        self.active_sessions: set[Any] = set()
        self.voiceprint = None
        self.qwen_model = "dummy-qwen"
        self.qwen_voice = "Tina"
        self.qwen_api_key = "dummy-key"
        self.qwen_url = "ws://127.0.0.1:1/dummy"
        self.qwen_system_prompt = "dummy prompt"

    def shutdown(self) -> None:
        for ex in (self.cpu_exec, self.control_exec, self.orch_exec, self.vision_exec, self.proactive_exec, self.fast_gpu_exec):
            ex.shutdown(wait=False)

    def new_pvad_session(self) -> Any:
        return None

    def transcribe_sv(self, wav_f32: Any) -> tuple[str, list[str]]:
        return "测试语音", ["NEUTRAL", "Speech"]

    def predict_eou(self, text: str) -> float:
        return 0.95

    def classify_gate_5state(self, **kwargs: Any):
        return _dummy_classify_5state(**kwargs)

    def classify_user_prompt(self, user_prompt: str, valid_idx: Any):
        return "C", {"C": 0.9, "K": 0.02, "B": 0.01, "W": 0.01, "R": 0.06}, 1.0


class _FakeWS:
    def __init__(self) -> None:
        self.closed = False
        self.sent: list[dict[str, Any]] = []

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(dict(payload))

    async def close(self) -> None:
        self.closed = True


class TestBatch1AuthSQLiteDaemon(unittest.IsolatedAsyncioTestCase):
    async def test_01_cookie_expiry_logout_revocation_and_principal_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            old_md = os.environ.get("EMBODIED_ASYNC_MEMORY_DAEMON")
            os.environ["EMBODIED_ASYNC_MEMORY_DAEMON"] = "0"
            hub = emb_srv.EmbodiedRuntimeHub(
                hal=MockRobotHAL(speed_scale=0.02),
                db_path=Path(td) / "b1.db",
                auth_store_path=Path(td) / ".auth_b1.json",
            )
            eng = _DummyEngine(asyncio.get_running_loop())
            try:
                # Register two distinct people (alice & bob) and add alice's private reminder
                hub.wg.upsert_person("alice", embedding=[1.0, 0.0, 0.0, 0.0], person_id="p_alice")
                hub.wg.upsert_person("bob", embedding=[0.0, 1.0, 0.0, 0.0], person_id="p_bob")
                hub.wg.add_reminder(title="Alice Secret Meds", time_text="21:00", target_person_id="p_alice")
                hub.wg.add_reminder(title="Shared Reminder", time_text="09:00", target_person_id="")

                # Non-admin state/memory snapshot must NOT leak alice's personal row or trace logs to p_bob!
                snap_bob = hub.full_state_snapshot(role="user", principal_id="p_bob")
                self.assertEqual(snap_bob["traces"], [])
                rem_titles = [r["title"] for r in snap_bob["v9_memory"]["reminders"]]
                self.assertNotIn("Alice Secret Meds", rem_titles)
                person_ids = [p["person_id"] for p in snap_bob["world_graph"]["persons"]]
                self.assertEqual(person_ids, ["p_bob"])

                # Logout / revocation invalidates issued user cookie immediately (C-P1-01)
                app = emb_srv.create_embodied_app(eng, hub)
                async with TestClient(TestServer(app)) as cli:
                    r_login = await cli.post("/api/auth/login", json={"token": hub.auth.api_token})
                    self.assertEqual(r_login.status, 200)
                    r_ok = await cli.get("/api/state")
                    self.assertEqual(r_ok.status, 200)
                    # Logout revokes session server-side even if cookie header were replayed
                    cookie_val = cli.session.cookie_jar.filter_cookies(cli.make_url("/"))[emb_srv.EmbodiedAuthManager.COOKIE_NAME].value
                    orig_hdr = {"Origin": str(cli.make_url("/")).rstrip("/")}
                    r_out = await cli.post("/api/auth/logout", headers=orig_hdr)
                    self.assertEqual(r_out.status, 200)
                    r_replay = await cli.get("/api/state", headers={"Cookie": f"{emb_srv.EmbodiedAuthManager.COOKIE_NAME}={cookie_val}"})
                    self.assertEqual(r_replay.status, 401)
                    # Principal-scoped HTTP /api/state isolation via issued user cookie
                    _, bob_cookie = hub.auth.issue_session_cookie("p_bob", role="user")
                    r_bob = await cli.get("/api/state", headers={"Cookie": f"{emb_srv.EmbodiedAuthManager.COOKIE_NAME}={bob_cookie}"})
                    self.assertEqual(r_bob.status, 200)
                    bob_json = await r_bob.json()
                    self.assertEqual(bob_json["traces"], [])
                    bob_rem_titles = [r["title"] for r in bob_json["v9_memory"]["reminders"]]
                    self.assertNotIn("Alice Secret Meds", bob_rem_titles)
                    bob_person_ids = [p["person_id"] for p in bob_json["world_graph"]["persons"]]
                    self.assertEqual(bob_person_ids, ["p_bob"])
                    # Expired cookie also rejected
                    exp_payload = f"p_bob|user|{int(time.time()) - 10}|{hub.auth._cred_version('user')}|jti_exp"
                    old_exp_cookie = f"{exp_payload}.{hub.auth._sign(exp_payload)}"
                    r_exp = await cli.get("/api/state", headers={"Cookie": f"{emb_srv.EmbodiedAuthManager.COOKIE_NAME}={old_exp_cookie}"})
                    self.assertEqual(r_exp.status, 401)
            finally:
                eng.shutdown()
                hub.shutdown()
                if old_md is None:
                    os.environ.pop("EMBODIED_ASYNC_MEMORY_DAEMON", None)
                else:
                    os.environ["EMBODIED_ASYNC_MEMORY_DAEMON"] = old_md

    def test_02_sqlite_tombstone_atomic_tx_and_reset_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dbp = Path(td) / "race.db"
            wg1 = WorldGraphStore(dbp)
            wg2 = WorldGraphStore(dbp)
            try:
                wg1.upsert_person("小明", embedding=[1.0, 0.0, 0.0, 0.0], person_id="p_xm")
                wg1.upsert_person_attribute("p_xm", "饮食禁忌", "不吃香菜", source="user_explicit", confidence=0.95)
                # Forget creates tombstone and bumps generation atomically
                self.assertTrue(wg1.forget_person_attribute("p_xm", "饮食禁忌"))
                # Daemon low-authority connection cannot resurrect tombstoned attr (C-P1-04)
                res_low = wg2.upsert_person_attribute("p_xm", "饮食禁忌", "喜欢香菜", source="llm_inferred", confidence=0.9)
                self.assertEqual(res_low.get("rejected"), "tombstoned")
                self.assertEqual([a for a in wg1.list_person_attributes("p_xm") if a["attr_key"] == "饮食禁忌"], [])
            finally:
                wg1.close()
                wg2.close()

    def test_03_memory_daemon_quarantines_bad_event_without_stalling_batch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dbp = Path(td) / "md.db"
            wg = WorldGraphStore(dbp)
            try:
                from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
                wg.enqueue_memory_event("dialogue_turn", {"role": "user", "speaker": "p1", "room_name": "客厅", "text": "豆豆是我的橘猫", "gate": "A"})
                wg.enqueue_memory_event("bad_corrupt_event", "not_even_a_dict_payload")  # type: ignore[arg-type]
                wg.enqueue_memory_event("external_query_result", {"topic": "weather", "summary": "明天晴天"})
                proc = AsyncMemoryProcessor(wg, use_llm=False)
                out = proc.process_pending_batch(limit=20)
                self.assertGreaterEqual(out.get("processed", 0), 2)
                self.assertEqual(wg.count_pending_inbox(), 0)
                self.assertIsNotNone(wg.get_pet("豆豆"))
            finally:
                wg.close()


class TestBatch2OrchestratorSafetyHAL(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.wg = WorldGraphStore(Path(self._td.name) / "b2.db")
        self.hw_bb = HardwareStateBlackboard()
        self.bb = WorldBlackboard(self.wg, self.hw_bb)
        self.hal = MockRobotHAL(speed_scale=0.02)
        self.llm = CloudPlannerClient()
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw_bb, self.llm)

    def tearDown(self) -> None:
        self.orch.shutdown()
        self.wg.close()
        self._td.cleanup()

    def test_04_hal_stop_token_epoch_fence_and_unicode_minus_safety(self) -> None:
        # Unicode minus '-0.5' must NOT slip past micro-move / clamp guards (B-P1-04)
        from embodied_skill_runtime.safety_kernel import safe_float
        self.assertAlmostEqual(safe_float("−0.5", 0.0), -0.5)
        ok_zero, _ = SafetyKernel.check_micro_move("move_delta", {"forward_m": 0.0}, "往前走")
        self.assertFalse(ok_zero)
        # Screen brightness phrase must NOT match room light bypass (B-P1-06)
        self.assertTrue(SafetyKernel.utterance_is_screen_brightness_only("把屏幕调亮一点"))
        self.assertFalse(SafetyKernel.utterance_is_screen_brightness_only("把客厅灯调亮一点"))
        # Stale chassis stop_token prevents late move after emergency stop (B-P0-01)
        tok = self.hal.get_chassis_stop_token()
        self.hal.stop_motion(reason="test_stop")
        res = self.hal.move_delta(0.5, stop_token=tok)
        self.assertFalse(res.get("ok", False))
        self.assertEqual(res.get("error"), "chassis_stop_latch_active")

    def test_05_plan_compiler_readonly_action_and_cycle_priority(self) -> None:
        # reminder_manage(add) is stateful side effect and must NOT pass Tier-2 read-only proactive check
        self.assertFalse(_is_read_only_safe_task({"tool": "reminder_manage", "args": {"action": "add"}}))
        self.assertTrue(_is_read_only_safe_task({"tool": "reminder_manage", "args": {"action": "list"}}))
        # Ordered cycle breaking preserves first node 'a' root priority
        c = PlanCompiler.compile(
            "抬头看",
            [
                {"id": "a", "tool": "head_control", "args": {"pitch_deg": 20.0}, "depends_on": ["b"]},
                {"id": "b", "tool": "camera_capture", "args": {"camera": "front"}, "depends_on": ["a"]},
            ],
            [],
            self.hal.list_iot_devices(),
            self.hw_bb.snapshot(),
        )
        self.assertTrue(c.has_cycle)
        self.assertEqual(c.tasks[0]["id"], "a")
        self.assertEqual(c.tasks[0]["depends_on"], [])

    def test_06_proactive_trigger_condition_fail_closed_and_principal_scoping(self) -> None:
        self.wg.upsert_autonomy_grant(
            "dark_light",
            "晚上客厅天黑自动开灯",
            allowed_tools=["iot_set_device"],
            room_scope="客厅",
            allowed_actions=["on"],
            trigger_condition="ambient_dark",
        )
        devs = self.hal.list_iot_devices()
        plan = [{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "on"}}]
        ok_none, rsn = PlanCompiler.check_proactive_act_authorization(plan, self.wg, devs, room_name="客厅", context=None)
        self.assertFalse(ok_none, rsn)
        ok_dark, _ = PlanCompiler.check_proactive_act_authorization(plan, self.wg, devs, room_name="客厅", context={"ambient_dark": True})
        self.assertTrue(ok_dark)
        # Orchestrator principal scoping: non-admin cannot delete another person's preference/profile
        self.wg.upsert_person("alice", embedding=[1.0, 0.0, 0.0, 0.0], person_id="p_alice")
        self.wg.upsert_person("bob", embedding=[0.0, 1.0, 0.0, 0.0], person_id="p_bob")
        res = self.orch.handle_utterance("忘掉alice的咖啡偏好", async_mode=False, caller_role="user", caller_principal_id="p_bob")
        self.assertTrue(res["ok"])
        self.assertIsNotNone(self.wg.get_person_profile("p_alice"))


import numpy as np  # noqa: E402


class TestBatch3VoiceDuplexQwenAV(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self._old_md = os.environ.get("EMBODIED_ASYNC_MEMORY_DAEMON")
        os.environ["EMBODIED_ASYNC_MEMORY_DAEMON"] = "0"
        self.loop = asyncio.get_running_loop()
        self.engine = _DummyEngine(self.loop)
        self.hub = emb_srv.EmbodiedRuntimeHub(
            hal=MockRobotHAL(speed_scale=0.02),
            db_path=Path(self._td.name) / "b3.db",
            auth_store_path=Path(self._td.name) / ".auth_b3.json",
        )
        self.ws = _FakeWS()
        self.sess = emb_srv.EmbodiedDuplexSession(
            self.ws, self.engine, self.hub, self.loop, video_enabled=True, principal_id="p_bob", principal_role="user"
        )
        self.engine.active_sessions.add(self.sess)
        self.hub.register_session(self.sess)
        self.sess._set_voice_muted(False)
        self.sess.noise_floor._floor_dbfs = -55.0
        self.dispatched: list[tuple[str, str]] = []
        self.text_turns: list[tuple[str, str]] = []
        self._orig_start_response_turn = vis_srv.DuplexSession._start_response_turn

        async def _stub_start_text_turn(prompt_text: str, **kwargs: Any) -> None:
            self.text_turns.append((kwargs.get("priority_tag", "P1"), prompt_text))

        async def _stub_start_response_turn(*args: Any, **kwargs: Any) -> None:
            self.text_turns.append(("VOICE", str(args[1] if len(args) > 1 else "")))

        self.sess._start_text_turn = _stub_start_text_turn  # type: ignore[method-assign]
        vis_srv.DuplexSession._start_response_turn = _stub_start_response_turn  # type: ignore[method-assign]

    async def asyncTearDown(self) -> None:
        vis_srv.DuplexSession._start_response_turn = self._orig_start_response_turn  # type: ignore[method-assign]
        self.sess.closed = True
        self.engine.active_sessions.discard(self.sess)
        self.hub.unregister_session(self.sess)
        self.hub.shutdown()
        self.engine.shutdown()
        self._td.cleanup()
        if self._old_md is None:
            os.environ.pop("EMBODIED_ASYNC_MEMORY_DAEMON", None)
        else:
            os.environ["EMBODIED_ASYNC_MEMORY_DAEMON"] = self._old_md

    def _loud_pcm(self, dur_s: float = 0.8) -> np.ndarray:
        t = np.linspace(0, dur_s, int(vis_srv.IN_RATE * dur_s), endpoint=False, dtype=np.float32)
        return (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    async def test_07_a_p0_01_reset_barrier_drops_stale_eval_and_stamps_birth_gen(self) -> None:
        gate_ev = threading.Event()
        self.engine.transcribe_sv = lambda w: (gate_ev.wait(2.0), ("打开客厅灯", ["NEUTRAL", "Speech"]))[1]  # type: ignore[method-assign]
        orig_dispatch = self.sess._dispatch_from_5state
        async def _spy_dispatch(lbl: str, wav: Any, txt: str, kfs: list[str], **kw: Any) -> None:
            self.dispatched.append((lbl, txt))
        self.sess._dispatch_from_5state = _spy_dispatch  # type: ignore[method-assign]

        task = asyncio.create_task(
            self.sess._evaluate_and_route(
                self._loud_pcm(), is_prefix_probe=False, ai_speaking=False, epoch=1, delta_t_s=2.0
            )
        )
        await asyncio.sleep(0.05)
        self.sess.begin_session_reset()
        self.hub.orch.reset_runtime(clear_persistent_memory=False)
        r_gen = self.hub.bb.get_reset_generation()
        gate_ev.set()
        await asyncio.sleep(0.05)
        if not task.done():
            await task
        await self.sess.finish_session_reset(r_gen, self.hub.next_state_version())
        self.assertEqual(self.dispatched, [])
        self.assertEqual(self.sess.history, [])
        self.sess._dispatch_from_5state = orig_dispatch  # type: ignore[method-assign]

    async def test_08_a_p0_02_muted_session_emergency_chassis_stop_without_unmuting(self) -> None:
        self.hub.hal.start_follow("owner", 0.75)
        self.hub.hw_bb.update_snapshot(self.hub.hal.get_hardware_snapshot())
        self.assertEqual(self.hub.hw_bb.snapshot()["mobility"]["motion_mode"], "FOLLOW")
        self.sess._set_voice_muted(True, mode="persistent")
        self.engine.transcribe_sv = lambda w: ("别动", ["NEUTRAL", "Speech"])  # type: ignore[method-assign]
        await self.sess._evaluate_and_route(
            self._loud_pcm(0.5), is_prefix_probe=False, ai_speaking=False, epoch=2, delta_t_s=2.0
        )
        self.hub.hw_bb.update_snapshot(self.hub.hal.get_hardware_snapshot())
        self.assertEqual(self.hub.hal.get_hardware_snapshot().to_dict()["mobility"]["motion_mode"], "IDLE")
        self.assertEqual(self.hub.hw_bb.snapshot()["mobility"]["motion_mode"], "IDLE")
        self.assertTrue(self.sess._is_voice_muted_now())
        self.assertTrue(any(m.get("decision") == "K_EMERGENCY_CHASSIS_STOP" for m in self.ws.sent), self.ws.sent)

    async def test_09_a_p0_03_natural_person_memory_forget_principal_enforcement(self) -> None:
        self.hub.wg.upsert_person("alice", embedding=[1.0, 0.0, 0.0, 0.0], person_id="p_alice")
        self.hub.wg.upsert_person("bob", embedding=[0.0, 1.0, 0.0, 0.0], person_id="p_bob")
        await self.sess._dispatch_from_5state("K", None, "忘掉alice的记忆", [])
        self.assertIsNotNone(self.hub.wg.get_person_profile("p_alice"))
        # Self forget deletes ONLY bob (principal_id='p_bob')
        await self.sess._dispatch_from_5state("K", None, "忘掉我", [])
        self.assertIsNone(self.hub.wg.get_person_profile("p_bob"))
        self.assertIsNotNone(self.hub.wg.get_person_profile("p_alice"))

    async def test_10_a_p1_01_barge_retract_and_selftalk_suspended_goal_guard(self) -> None:
        async def _spy_dispatch(lbl: str, wav: Any, txt: str, kfs: list[str], **kw: Any) -> None:
            self.dispatched.append((lbl, txt))
        self.sess._dispatch_from_5state = _spy_dispatch  # type: ignore[method-assign]
        self.engine.transcribe_sv = lambda w: ("客厅门禁权限要重新录", ["NEUTRAL", "Speech"])  # type: ignore[method-assign]
        await self.sess._evaluate_and_route(
            self._loud_pcm(), is_prefix_probe=False, ai_speaking=True, epoch=3, delta_t_s=0.0, barge_confirmed=True
        )
        self.assertEqual(self.dispatched, [])
        self.assertEqual(self.ws.sent[-1].get("decision"), "R_BARGE_RETRACT")
        # C-P1-08: self-talk lost object never promoted even with suspended goal
        promo, rsn = IntentRouter.should_promote_c_to_k("哎我钥匙放哪了", has_suspended_goal=True)
        self.assertFalse(promo)
        self.assertEqual(rsn, "selftalk_lost_obj")

    async def test_11_a_p1_02_03_candidate_eot_continuation_and_prefix_ownership(self) -> None:
        self.assertFalse(vis_srv.is_explicit_barge_prefix("我们等一下还要开会"))
        self.assertTrue(vis_srv.is_explicit_barge_prefix("等一下，先别说"))
        # Candidate EOT burst continuation: snap_voiced_seq=5 vs current burst_voiced_seq=6 -> DO NOT mute or clear burst!
        self.sess.in_speech = True
        self.sess.burst_epoch = 4
        self.sess.burst_voiced_seq = 6
        self.engine.transcribe_sv = lambda w: ("不要说话了", ["NEUTRAL", "Speech"])  # type: ignore[method-assign]
        await self.sess._evaluate_and_route(
            self._loud_pcm(), is_prefix_probe=False, ai_speaking=False, epoch=4, delta_t_s=2.0,
            snap_voiced_seq=5, reset_burst_on_commit=True
        )
        self.assertFalse(self.sess._is_voice_muted_now())
        self.assertTrue(self.sess.in_speech)
        # Target turn_id guard prevents cancelling newer Turn 2
        t2 = vis_srv.TurnPlayback(turn_id=2, user_text="q", reset_generation=self.hub.bb.get_reset_generation(), session_reset_gen=self.sess.session_reset_gen)
        self.sess.current_turn = t2
        self.assertFalse(await self.sess.cancel_active_turn("barge_in", expected_turn_id=1))
        self.assertFalse(t2.cancel_event.is_set())

    async def test_12_a_p1_04_05_06_mute_state_machine_and_proposal_stop(self) -> None:
        self.assertEqual(vis_srv.classify_mute_session_command("打开静音模式"), "persistent")
        self.assertEqual(vis_srv.classify_mute_session_command("先安静一会儿"), "temporary")
        self.assertFalse(vis_srv.is_mute_session_command("以后不要打开客厅灯"))
        t0 = 1000.0
        self.sess._set_voice_muted(True, mode="temporary", now_mono=t0)
        self.assertTrue(self.sess._is_voice_muted_now(now_mono=t0 + 100.0))
        self.assertFalse(self.sess._is_voice_muted_now(now_mono=t0 + 301.0))

        # PendingProposal prevents PURE_STOP_RE from swallowing "不用了"
        self.hub.bb.set_pending_proposal(proposal_id="prop_1", summary="是否打开客厅灯", goal_text="打开客厅灯")
        self.assertFalse(self.sess._can_silent_stop())

        # Arbiter suppresses P1/P2 while muted, lets P0 through
        self.sess._set_voice_muted(True, mode="persistent")
        from embodied_skill_runtime.world_memory import ProactiveEvent
        now_t = time.time()
        self.sess._arbiter_seq = emb_srv.enqueue_arbiter_event(self.sess._arbiter_heap, self.sess._arbiter_seq, ProactiveEvent(seq=1, ts=now_t, kind="FINAL_SUMMARY", text="完成回执", priority="P2"))
        self.sess._arbiter_seq = emb_srv.enqueue_arbiter_event(self.sess._arbiter_heap, self.sess._arbiter_seq, ProactiveEvent(seq=2, ts=now_t, kind="HW_ALERT", text="碰撞急停", priority="P0"))
        self.sess._arbiter_wake.set()
        arb_t = asyncio.create_task(self.sess._arbiter_loop())
        await asyncio.sleep(0.25)
        self.sess.closed = True
        self.sess._arbiter_wake.set()
        await arb_t
        self.assertEqual([p for p, _ in self.text_turns], ["P0"])

    async def test_13_a_p1_07_08_unified_history_pair_replay_and_turn_rollback(self) -> None:
        now = time.monotonic()
        self.sess._append_qwen_committed("user", "u1", turn_id=1, ts_mono=now - 10)
        self.sess._append_qwen_committed("assistant", "a1", turn_id=1, ts_mono=now - 9)
        self.sess._append_qwen_committed("assistant", "主动播报", turn_id=99, ts_mono=now - 1, proactive=True)
        # Drop an orphaned non-proactive assistant line at start when selecting
        self.sess.qwen_committed_history.insert(0, {"role": "assistant", "content": "orphan", "ts_mono": now - 20})
        sel = self.sess._select_qwen_replay_items(now_mono=now, max_items=4)
        self.assertEqual([x["content"] for x in sel], ["u1", "a1", "主动播报"])

        # T1 committed in both; T2 started in history only -> rollback T2 MUST keep T1 intact + mark dirty!
        self.sess.history.clear()
        self.sess.qwen_committed_history.clear()
        self.sess._append_history_entry("user", "t1q", turn_id=1, ts_mono=now - 15)
        self.sess._append_history_entry("assistant", "t1a", turn_id=1, ts_mono=now - 14)
        self.sess._append_qwen_committed("user", "t1q", turn_id=1, ts_mono=now - 15)
        self.sess._append_qwen_committed("assistant", "t1a", turn_id=1, ts_mono=now - 14)
        self.sess._append_history_entry("user", "t2q", turn_id=2, ts_mono=now - 2)
        self.sess.playout_end_mono = now + 5.0
        self.sess.last_turn_end_mono = now - 14
        popped = self.sess._rollback_last_turn_on_stop(target_turn_id=2, now_mono=now)
        self.assertEqual(popped, 1)
        self.assertEqual([x["content"] for x in self.sess.qwen_committed_history], ["t1q", "t1a"])
        self.assertEqual(self.sess.playout_end_mono, 0.0)
        self.assertIsNone(self.sess._compute_delta_t(False))
        self.assertTrue(self.sess._qwen_context_dirty)

    async def test_14_a_p1_09_10_qwen_conn_gen_and_response_id_isolation(self) -> None:
        # Stale conn_gen events ignored
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.sess.active_turn_queue = q
        self.sess._qwen_active_conn_gen = 2
        self.sess._active_turn_conn_gen = 2
        self.sess._active_turn_response_id = "resp_new"
        class _FakeRxWs:
            def __init__(self, msgs: list[str]) -> None:
                self._msgs = msgs
            def __aiter__(self):
                return self
            async def __anext__(self):
                if not self._msgs:
                    raise StopAsyncIteration
                from types import SimpleNamespace
                return SimpleNamespace(type=vis_srv.WSMsgType.TEXT, data=self._msgs.pop(0))
        old_ws = _FakeRxWs([json.dumps({"type": "response.audio_transcript.delta", "delta": "旧连接串音"})])
        await self.sess._qwen_rx_loop(old_ws, conn_gen=1)
        self.assertTrue(q.empty())
        # Same conn_gen=2 but wrong response_id="resp_old" ALSO dropped
        bad_rid_ws = _FakeRxWs([json.dumps({"type": "response.audio_transcript.delta", "response_id": "resp_old", "delta": "超时旧响应"})])
        await self.sess._qwen_rx_loop(bad_rid_ws, conn_gen=2)
        drained = []
        while not q.empty():
            ev_i = q.get_nowait()
            if ev_i.get("type") != "_ws_closed":
                drained.append(ev_i)
        self.assertEqual(drained, [])
        self.sess._active_turn_response_id = "resp_new"
        good_ws = _FakeRxWs([json.dumps({"type": "response.audio_transcript.delta", "response_id": "resp_new", "delta": "新响应正常"})])
        await self.sess._qwen_rx_loop(good_ws, conn_gen=2)
        self.assertEqual((await q.get())["delta"], "新响应正常")

    async def test_15_a_p1_11_12_gray_retry_guard_voiceprint_exempt_and_60s_vis_ttl(self) -> None:
        self.hub.wg.upsert_person("alice", embedding=[1.0, 0.0, 0.0, 0.0], person_id="p_alice")
        self.engine.transcribe_sv = lambda w: ("灰色重试话术", ["NEUTRAL", "Speech"])  # type: ignore[method-assign]
        # No-face, unregistered -> repeat retry blocked by R_NO_FACE_CHAT_GUARD!
        self.sess.visual_tracker.get_summary = lambda **kw: {"cam_on": True, "scene": "无人遮挡", "pose": "未知", "lip": "未知", "people": [], "active_speaker": None}  # type: ignore[method-assign]
        await self.sess._evaluate_and_route(self._loud_pcm(), is_prefix_probe=False, ai_speaking=False, epoch=10, delta_t_s=3.0)
        await self.sess._evaluate_and_route(self._loud_pcm(), is_prefix_probe=False, ai_speaking=False, epoch=11, delta_t_s=3.0)
        self.assertEqual(self.ws.sent[-1].get("decision"), "R_NO_FACE_CHAT_GUARD")
        self.assertEqual(self.ws.sent[-1].get("label"), "R")

        # Registered off-camera voiceprint active -> vision chat guard exempt!
        self.sess.av_fusion.fuse_utterance = lambda **kw: {  # type: ignore[method-assign]
            "cam_on": True, "scene": "无人遮挡", "pose": "未知", "lip": "未知", "vis_tier": "HIGH",
            "people": [], "active_speaker": {"registered": True, "person_id": "p_alice", "display_name": "alice"},
            "scene_card": "当前声纹说话人：alice", "mutual_chat": False, "reason": "vp",
        }
        lbl_ex, rsn_ex = self.sess._apply_vision_chat_guard(
            "C", {"C": 0.70}, text="讲个笑话", ai_speaking=False,
            vis={"cam_on": True, "scene": "无人遮挡", "pose": "未知", "active_speaker": {"registered": True, "person_id": "p_alice"}},
            meta={},
        )
        self.assertEqual(lbl_ex, "C")
        self.assertEqual(rsn_ex, "")

        # 60s visual cache TTL with video_enabled=True
        t0 = 200.0
        self.sess._commit_visual_fusion_result(
            {"cam_on": True, "scene": "单人", "pose": "正视", "lip": "同步", "people": [{"registered": True, "person_id": "p_alice", "display_name": "alice"}], "active_speaker": {"registered": True, "person_id": "p_alice", "display_name": "alice"}},
            now_mono=t0,
        )
        snap_ok = self.sess._get_valid_speaker_snapshot(now_mono=t0 + 20.0, allow_tracker_read=False)
        self.assertEqual(snap_ok["speaker_ref"], "p_alice")
        snap_exp = self.sess._get_valid_speaker_snapshot(now_mono=t0 + 61.0, allow_tracker_read=False)
        self.assertEqual(snap_exp["speaker_ref"], "")
        self.assertEqual(snap_exp["visual_present"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
