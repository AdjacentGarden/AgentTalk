"""Comprehensive regression tests for Round-3 P0 & P1 audit fixes (no model retraining needed)."""
from __future__ import annotations

import asyncio
import ast
import json
import pathlib
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.intent_router import IntentRouter
from embodied_skill_runtime.llm_client import CloudPlannerClient
from embodied_skill_runtime.memory_daemon import AsyncMemoryDaemon, AsyncMemoryProcessor
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.plan_compiler import PlanCompiler, _clamp_tool_args
from embodied_skill_runtime.reactive_planner import ReactivePlanner
from embodied_skill_runtime.safety_kernel import SafetyKernel
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, TaskFrame, WorldBlackboard, WorldGraphStore


class _GateSlowLLM:
    configured = True

    def __init__(self, release_ev: threading.Event, lines: list[str]) -> None:
        self.release_ev = release_ev
        self.lines = list(lines)

    def chat_stream_lines(self, messages, on_line=None, role="streaming_planner", max_tokens=520, temperature=0.0, timeout=20.0, should_abort=None):
        self.release_ev.wait(timeout=3.0)
        if should_abort is not None and should_abort():
            return "", {"ok": False, "aborted": True, "model": "stub"}
        for ln in self.lines:
            if should_abort is not None and should_abort():
                return "", {"ok": False, "aborted": True, "model": "stub"}
            if on_line is not None:
                on_line(ln)
        return "\n".join(self.lines), {"ok": True, "model": "stub"}

    def chat(self, messages, role="", max_tokens=200, temperature=0.0, timeout=12.0):
        return "", {"ok": False, "model": "stub"}


class TestRound3RuntimeFixes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = pathlib.Path(self._tmp.name) / "wg_r3.sqlite"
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

    def test_01_p0_2_reset_runtime_invalidates_inflight_turn(self) -> None:
        rel = threading.Event()
        slow_llm = _GateSlowLLM(
            rel,
            [json.dumps({"id": "n1", "tool": "iot_set_device", "args": {"did": "light_bedroom_01", "power": "on"}})],
        )
        orch = AsyncPreemptibleOrchestrator(
            hal=self.hal, wg=self.wg, bb=self.bb, hw_bb=self.hw_bb, llm=slow_llm
        )
        try:
            gen0 = orch._reset_gen
            res_box: dict[str, Any] = {}

            def _run():
                res_box["res"] = orch.handle_utterance("帮我先巡逻卧室再把卧室灯打开", async_mode=True, origin="user")

            th = threading.Thread(target=_run, daemon=True)
            th.start()
            time.sleep(0.08)
            orch.reset_runtime(clear_persistent_memory=False)
            self.assertGreater(orch._reset_gen, gen0)
            rel.set()
            th.join(timeout=3.0)
            orch.wait_until_idle(timeout=2.0)
            self.assertEqual({d["did"]: d["power"] for d in self.hal.list_iot_devices()}["light_bedroom_01"], "off")
            self.assertEqual(len(orch.nodes), 0)
        finally:
            orch.shutdown()

    def test_02_p0_3_stop_chassis_stops_motion_and_discards_following(self) -> None:
        ep = max(1, self.orch.epoch_id)
        self.assertTrue(self.orch.cleanup.acquire(ep, "following"))
        self.hal.move_delta(0.5)
        self.orch.handle_utterance("别动了", reflex_action="STOP_CHASSIS", async_mode=True, origin="user")
        snap = self.hal.get_hardware_snapshot().to_dict()
        self.assertEqual(snap["mobility"]["motion_mode"], "IDLE")
        self.assertNotIn("following", self.orch.cleanup.leases)

    def test_03_p0_4_move_delta_and_rotate_deg_canonical_args(self) -> None:
        c1, d1 = _clamp_tool_args("move_delta", {"forward_m": -0.6})
        self.assertAlmostEqual(c1["forward_m"], -0.6)
        self.assertEqual(d1, [])
        c2, _ = _clamp_tool_args("move_delta", {})
        self.assertEqual(c2["forward_m"], 0.0)
        r1, _ = _clamp_tool_args("rotate_deg", {"angle_deg": -90})
        self.assertAlmostEqual(r1["delta_deg"], -90.0)
        r2, _ = _clamp_tool_args("rotate_deg", {})
        self.assertEqual(r2["delta_deg"], 0.0)
        _, plan_back, _, _, _ = self.orch.planner.offline_fallback_plan("后退半米", self.hal.list_iot_devices(), self.hw_bb.snapshot())
        self.assertEqual(plan_back[0]["tool"], "move_delta")
        self.assertLess(plan_back[0]["args"]["forward_m"], 0.0)
        compiled = PlanCompiler.compile("后退半米", plan_back, [], self.hal.list_iot_devices(), self.hw_bb.snapshot())
        self.assertLess(compiled.tasks[0]["args"]["forward_m"], 0.0)

    def test_04_p0_5_empty_fallback_never_fakes_positive_ack(self) -> None:
        reply_hint, nodes, _, _, _ = self.orch.planner.offline_fallback_plan(
            "去外滩散散心看看风景", self.hal.list_iot_devices(), self.hw_bb.snapshot()
        )
        self.assertNotEqual(reply_hint.strip(), "好的。")
        for n in nodes:
            if n.get("tool") == "speak":
                self.assertNotEqual(str(n.get("args", {}).get("text") or "").strip(), "好的。")

    def test_05_p0_6_negated_autonomy_is_revoke_and_reject_without_grant(self) -> None:
        for txt in ("以后不要自动关闭客厅灯", "别自动开灯了", "禁止自动开空调"):
            spec = ReactivePlanner.detect_autonomy_intent(txt)
            self.assertIsNotNone(spec, txt)
            self.assertEqual(spec["action"], "revoke", txt)
        _, nodes, _, _, _ = self.orch.planner.offline_fallback_plan(
            "以后不要自动关闭客厅灯", self.hal.list_iot_devices(), self.hw_bb.snapshot()
        )
        self.assertFalse(any(n["tool"] == "autonomy_grant_manage" and n.get("args", {}).get("action") == "grant" for n in nodes))
        self.assertEqual(self.wg.list_autonomy_grants(), [])

    def test_06_p1_2_wait_until_idle_expected_epoch(self) -> None:
        self.orch.handle_utterance("打开客厅灯", async_mode=True, origin="user")
        ep1 = self.orch.epoch_id
        self.orch.handle_utterance("打开卧室灯", async_mode=True, origin="user")
        res_ep1 = self.orch.wait_until_idle(timeout=3.0, expected_epoch=ep1)
        self.assertIsNotNone(res_ep1)
        if not res_ep1.get("superseded_by"):
            self.assertEqual(res_ep1.get("epoch_id"), ep1)
        else:
            self.assertGreater(res_ep1["superseded_by"], ep1)

    def test_07_p1_3_room_door_boundary_and_access_card_rescue(self) -> None:
        unsupported = SafetyKernel.detect_unsupported_subtasks("把客厅门打开", self.hal.list_iot_devices())
        self.assertGreater(len(unsupported), 0)
        lbl, rsn = IntentRouter.apply_gate_5state_post_guard(
            "K", {"R": 0.1, "K": 0.85, "C": 0.03, "S": 0.01, "B": 0.01},
            text="帮我找一下门禁卡", task_state="空闲", ai_speaking=False, is_prefix=False,
        )
        self.assertEqual(lbl, "K", f"Expected K preserved for access card search, got {lbl} ({rsn})")
        lbl_adm, _ = IntentRouter.apply_gate_5state_post_guard(
            "K", {"R": 0.1, "K": 0.85, "C": 0.03, "S": 0.01, "B": 0.01},
            text="门禁卡需要去前台重新录入", task_state="空闲", ai_speaking=False, is_prefix=False,
        )
        self.assertEqual(lbl_adm, "R")
        sub = IntentRouter.route("先别说了，聊聊今天天气吧", self.hw_bb.snapshot(), has_active_tasks=True, gate_label="K")
        self.assertEqual(sub.route, "CHAT_OR_LIVE_VISION")

    def test_08_p0_5_and_p1_5_fast_iot_light_verified_and_movie_screen_safe(self) -> None:
        self.hal.set_iot_device("light_living_01", "off")
        self.hal.set_iot_device("tv_living_01", "on")
        self.hal._mobility["pose"]["known_room"] = "客厅"
        self.wg.upsert_device_binding("light_living_01", "客厅吸顶灯", "客厅", "light", verified_by_vision=True)
        self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot(), force=True)
        hw_snap = self.hw_bb.snapshot()
        iot_devs = self.hal.list_iot_devices()

        p_room = self.orch._try_fast_iot_light_plan("我觉得房间有一点暗", hw_snap, iot_devs, is_movie_playing=True)
        self.assertIsNotNone(p_room)
        self.assertEqual(p_room["did"], "light_living_01")
        self.assertEqual(p_room["power"], "on")
        self.assertIsNone(self.orch._try_fast_iot_light_plan("我觉得电影画面有点暗", hw_snap, iot_devs, is_movie_playing=True))

        p_bare = self.orch._try_fast_iot_light_plan("开灯", hw_snap, iot_devs, is_movie_playing=False)
        self.assertIsNotNone(p_bare)
        self.assertEqual(p_bare["did"], "light_living_01")
        self.assertEqual(p_bare["power"], "on")

        hw_unknown = {"mobility": {"pose": {"known_room": "未知区域"}}}
        self.assertIsNone(self.orch._try_fast_iot_light_plan("开灯", hw_unknown, iot_devs, is_movie_playing=False))

    def test_09_p1_6_prior_ids_preserved_and_cycle_broken(self) -> None:
        raw_nodes = [
            {"id": "n2", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "on"}, "depends_on": ["n1", "n2"]},
        ]
        compiled = PlanCompiler.compile("提醒我", raw_nodes, [], self.hal.list_iot_devices(), self.hw_bb.snapshot(), prior_ids=["n1"])
        self.assertEqual(compiled.tasks[0]["depends_on"], ["n1"])

    def test_10_p1_7_and_p1_8_resume_domain_no_wrong_lifo_and_memory_generation(self) -> None:
        self.bb.push_task_frame(TaskFrame(
            frame_id="tf_patrol",
            original_utterance="去巡逻一下客厅",
            pause_reason="USER_PAUSE",
            status="PAUSED",
            nodes=[{"id": "p1", "tool": "nav_to_zone", "args": {"zone_name": "客厅"}, "status": "PAUSED"}],
            required_leases=["nav_goal"],
        ))
        self.assertIsNone(self.bb.find_matching_resumable_frame("继续刚才的灯光任务", include_dormant=True))

        g1 = self.wg.get_reset_epoch_generation()
        self.wg.add_episode("客厅旧记忆", kind="dialogue", room_name="客厅")
        proc = AsyncMemoryProcessor(self.wg, self.llm)
        old_g = proc.wg.get_reset_epoch_generation()
        self.wg.reset_learned_memory()
        new_g = self.wg.get_reset_epoch_generation()
        self.assertEqual(new_g, g1 + 1)
        self.assertGreater(new_g, old_g)
        self.assertEqual(self.wg.get_reset_epoch_generation(), new_g)

        daemon = AsyncMemoryDaemon(self.db_path)
        daemon.stop(timeout_s=1.0)


class _MidBatchResetLLM:
    configured = True

    def __init__(self, wg: WorldGraphStore) -> None:
        self.wg = wg
        self.called = 0

    def chat_json(self, system_prompt, user_prompt, **kwargs):
        self.called += 1
        self.wg.reset_learned_memory()
        parsed = {
            "facts": [{"subject": "小明", "predicate": "likes", "object": "乌龙茶", "confidence": 0.95}],
            "reminders": [{"title": "旧批次幽灵提醒", "time_text": "18:00"}],
        }
        return parsed, json.dumps(parsed, ensure_ascii=False), {"ok": True, "model": "stub"}


class TestRound3VisionDaemonAndServerFixes(unittest.IsolatedAsyncioTestCase):
    async def test_11_p1_8_stale_generation_aborts_daemon_writeback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(pathlib.Path(td) / "wg_stale.sqlite")
            try:
                wg.enqueue_memory_event("context_event", {"summary": "小明喜欢喝乌龙茶", "text": "我喜欢喝乌龙茶"})
                llm = _MidBatchResetLLM(wg)
                proc = AsyncMemoryProcessor(wg, llm)
                res = proc.process_pending_batch(limit=10)
                self.assertGreater(llm.called, 0)
                self.assertGreaterEqual(proc.stats["stale_generation_aborts"], 1)
                self.assertEqual(res.get("aborted"), "memory_generation_changed")
                self.assertEqual(wg.list_reminders(), [])
            finally:
                wg.close()

    async def test_12_p1_4_pure_stop_re_and_burst_voiced_seq_abort(self) -> None:
        import numpy as np
        from vision_base.smart_duplex_vision_server import DuplexSession, is_pure_stop_command

        self.assertTrue(is_pure_stop_command("停一下，别再说了"))
        self.assertTrue(is_pure_stop_command("别再说了"))

        class _SlowAsrEngine:
            def __init__(self, sess_ref: list[Any]) -> None:
                self.sess_ref = sess_ref
                self.fast_gpu_exec = ThreadPoolExecutor(max_workers=1)
                self.cpu_exec = ThreadPoolExecutor(max_workers=1)

            def new_pvad_session(self):
                return None

            def transcribe_sv(self, wav_f32):
                self.sess_ref[0].burst_voiced_seq += 1
                return "关灯", ["Speech"]

            def predict_eou(self, txt: str) -> float:
                return 0.95

        holder: list[Any] = []
        eng = _SlowAsrEngine(holder)

        class _FakeWs:
            closed = False

            async def send_json(self, _p):
                raise AssertionError("Should abort before emitting anything when user resumed speaking!")

        sess = DuplexSession(_FakeWs(), eng, asyncio.get_running_loop(), video_enabled=False)
        holder.append(sess)
        sess.in_speech = True
        sess.burst_epoch = 7
        sess.burst_voiced_seq = 10
        sess.speech_frames = [np.zeros(320, dtype=np.float32)]

        try:
            sess._launch_eot_or_finalize(np.zeros(320, dtype=np.float32), 7, 1.0, 0.0, 0.5)
            await sess.pending_task
            self.assertTrue(sess.in_speech)
            self.assertEqual(len(sess.speech_frames), 1)

            sess.burst_voiced_seq = 20
            sess._launch_short_barge_check(np.zeros(320, dtype=np.float32), 7, 1.0, 0.0, 0.5)
            await sess.pending_task
            self.assertTrue(sess.in_speech)
        finally:
            eng.fast_gpu_exec.shutdown(wait=False)
            eng.cpu_exec.shutdown(wait=False)

    async def test_13_p0_1_p1_1_p1_10_server_auth_control_pool_and_proxy(self) -> None:
        from aiohttp.test_utils import TestClient, TestServer
        from server.smart_duplex_embodied_server import EmbodiedRuntimeHub, create_embodied_app
        from tests.test_v10_server_auth_ttl_and_loop import _StubEngine

        with tempfile.TemporaryDirectory() as td:
            eng = _StubEngine()
            hub = EmbodiedRuntimeHub(
                db_path=pathlib.Path(td) / "wg_srv.sqlite",
                auth_store_path=pathlib.Path(td) / ".auth_tokens.json",
            )
            hub.async_proactive._enabled = False
            app = create_embodied_app(eng, hub)  # type: ignore[arg-type]
            client = TestClient(TestServer(app))
            await client.start_server()
            try:
                r_idx = await client.get("/")
                self.assertEqual(r_idx.status, 200)
                self.assertNotIn("Set-Cookie", r_idx.headers)
                self.assertEqual((await client.get("/api/state")).status, 401)
                self.assertEqual((await client.post("/api/reset", json={"scope": "session"})).status, 401)

                self.assertEqual((await client.post("/api/auth/login", json={"token": "wrong"})).status, 401)
                r_usr = await client.post("/api/auth/login", json={"token": hub.auth.api_token})
                self.assertEqual(r_usr.status, 200)
                self.assertEqual((await client.get("/api/state")).status, 200)
                self.assertEqual((await client.post("/api/proactive/pulse", json={"source": "context_event", "summary": "x"})).status, 403)
                self.assertEqual((await client.post("/api/memory/event", json={"event_type": "note", "content": "x"})).status, 403)

                hub.bb.set_pending_proposal(
                    proposal_id="prop_p01",
                    summary="开灯",
                    goal_text="开灯",
                    topic_key="t",
                    session_id="ws_other",
                    speaker_person_id="p_alice",
                    ttl_s=30.0,
                )
                r_spk = await client.post(
                    "/api/utterance",
                    headers={"Authorization": f"Bearer {hub.auth.api_token}"},
                    json={"text": "是的", "async_mode": False, "speaker_person_id": "p_alice"},
                )
                self.assertEqual(r_spk.status, 200)
                reply = await r_spk.json()
                self.assertNotEqual(reply["route"], "PROPOSAL_RESOLVE")
                self.assertNotIn("proposal", reply)
                self.assertEqual(hub.bb.get_pending_proposal()["proposal_id"], "prop_p01")

                r_adm = await client.post("/api/auth/login", json={"token": hub.auth.admin_token})
                self.assertEqual(r_adm.status, 200)
                orig_hdr = {"Origin": str(client.make_url("/")).rstrip("/")}
                self.assertEqual((await client.post("/api/memory/event", headers=orig_hdr, json={"event_type": "note", "content": "ok"})).status, 200)

                gate = threading.Event()
                futs = [eng.orch_exec.submit(gate.wait, 2.0) for _ in range(2)]
                try:
                    t0 = time.monotonic()
                    r_rst = await client.post("/api/reset", headers=orig_hdr, json={"scope": "shared"})
                    dt = time.monotonic() - t0
                    self.assertEqual(r_rst.status, 200)
                    self.assertLess(dt, 0.5)
                    drst = await r_rst.json()
                    self.assertEqual(drst.get("instance_id"), hub.instance_id)
                finally:
                    gate.set()
                    for f in futs:
                        f.result(timeout=2.0)
            finally:
                await client.close()
                hub.shutdown()
                eng.shutdown()

        # Check that ready and background loop startup retain their teardown guard.
        srv_src = pathlib.Path("server/smart_duplex_embodied_server.py").read_text(encoding="utf-8")
        handler = next(
            node for node in ast.walk(ast.parse(srv_src))
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "_serve_embodied_ws"
        )
        guard = next(statement for statement in handler.body if isinstance(statement, ast.Try) and statement.finalbody)
        admission = next(
            node for statement in guard.body for node in ast.walk(statement)
            if isinstance(node, ast.AsyncWith) and isinstance(node.items[0].context_expr, ast.Name)
            and node.items[0].context_expr.id == "ws_admission_lock"
        )
        ready = next(node for node in ast.walk(admission) if isinstance(node, ast.Constant) and node.value == "ready")
        startup = next(
            node for statement in guard.body for node in ast.walk(statement)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "start_background_loops"
        )
        close = next(
            node for statement in guard.finalbody for node in ast.walk(statement)
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and node.value.value is True
            and any(isinstance(target, ast.Attribute) and target.attr == "closed" for target in node.targets)
        )
        self.assertLess(ready.lineno, startup.lineno)
        self.assertLess(startup.lineno, close.lineno)

        proxy_src = pathlib.Path("scripts/https_proxy_18428.py").read_text(encoding="utf-8")
        self.assertIn("http_session", proxy_src)
        self.assertIn("ws_session", proxy_src)
        self.assertIn("ClientTimeout", proxy_src)
