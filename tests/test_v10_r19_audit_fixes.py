"""Round-19 P0/P1 audit regressions."""
from __future__ import annotations


import asyncio
from datetime import datetime, timedelta
from functools import partial
import os
from pathlib import Path
import tempfile
from threading import Event
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from embodied_skill_runtime import gate_5state_schema as gate
from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.async_proactive_agent import AsyncProactiveAgent
from embodied_skill_runtime.embodied_memory_mixin import reminder_repeat_rule
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.proactive_agent import ProactiveController, ProactiveDecision, WakeupPulse
from embodied_skill_runtime.reactive_planner import ReactivePlanner
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, TaskFrame, WorldBlackboard, WorldGraphStore
from server import smart_duplex_embodied_server as server
from test_v10_r5_audit_fixes import _DummyEngine, _FakeWS
from test_v10_server_auth_ttl_and_loop import _StubEngine


class Round19PersonForgetTests(unittest.TestCase):
    @staticmethod
    def _queue_health_note(store, person_id, event_ts):
        store.enqueue_memory_event("dialogue_turn", {
            "role": "user", "speaker": person_id, "caller_role": "admin",
            "text": "记住我最近膝盖不太舒服",
        }, ts=event_ts)

    def test_delayed_consolidation_does_not_recreate_a_forgotten_registration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.sqlite"
            with WorldGraphStore(path) as store:
                person = store.upsert_person("小林", embedding=[1.0] * 8)
                self._queue_health_note(store, person["person_id"], time.time() - 1)
                self.assertTrue(store.forget_person(person["person_id"]))
            with WorldGraphStore(path) as worker_store:
                result = AsyncMemoryProcessor(worker_store, use_llm=False).process_pending_batch()
                self.assertEqual(result["processed"], 1)
                self.assertEqual(worker_store.list_persons(), [])

    def test_old_attribute_is_discarded_after_the_same_id_registers_again(self):
        with WorldGraphStore(":memory:") as store:
            person_ref = "resident-profile"
            store.upsert_person("小林", embedding=[1.0] * 8, person_id=person_ref)
            self._queue_health_note(store, person_ref, time.time() - 1)
            self.assertTrue(store.forget_person(person_ref))
            store.upsert_person("小林", embedding=[1.0] * 8, person_id=person_ref)
            processor = AsyncMemoryProcessor(store, use_llm=False)
            self.assertEqual(processor.process_pending_batch()["processed"], 1)
            self.assertEqual(store.list_person_attributes(person_ref), [])
            self._queue_health_note(store, person_ref, time.time())
            self.assertEqual(processor.process_pending_batch()["processed"], 1)
            self.assertEqual([item["attr_key"] for item in store.list_person_attributes(person_ref)], ["健康约束"])


class Round19ReminderWriteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.loop = asyncio.get_running_loop()
        self.engine = _DummyEngine(self.loop)
        self.addCleanup(self.engine.shutdown)
        with patch.dict(os.environ, {"EMBODIED_ASYNC_MEMORY_DAEMON": "0"}):
            self.hub = server.EmbodiedRuntimeHub(
                hal=MockRobotHAL(speed_scale=0.02), db_path=Path(directory.name) / "memory.sqlite",
                auth_store_path=Path(directory.name) / "local-auth.json",
            )
        self.addCleanup(self.hub.shutdown)
        self.session = server.EmbodiedDuplexSession(
            _FakeWS(), self.engine, self.hub, self.loop, principal_id="resident", principal_role="user",
        )
        self.hub.register_session(self.session)
        self.addCleanup(self.hub.unregister_session, self.session)

    def _reminder_node(self, utterance):
        orchestrator = self.hub.orch
        _, tasks, _, _, _ = orchestrator.planner.offline_fallback_plan(utterance, [], {})
        task = next(task for task in tasks if task["tool"] == "reminder_manage")
        return orchestrator._make_dag_node(
            task, 0, orchestrator.epoch_id, utterance=utterance, origin_session_id=self.session.session_id,
            caller_role="user", caller_principal_id="resident",
        )

    async def _assert_reset_drains_commit(self, utterance):
        committing = asyncio.Event()
        release = threading.Event()
        commit = self.hub.wg._commit_if_not_batched_locked
        node = self._reminder_node(utterance)
        cleanup = None

        def hold_commit():
            self.loop.call_soon_threadsafe(committing.set)
            if not release.wait(4):
                raise TimeoutError("Test did not release reminder commit")
            commit()

        with patch.object(self.hub.wg, "_commit_if_not_batched_locked", side_effect=hold_commit):
            work = self.loop.run_in_executor(self.engine.cpu_exec, self.hub.orch._execute_node_work, node)
            try:
                await asyncio.wait_for(committing.wait(), timeout=2)
                generation, captured = self.session.begin_session_reset()
                self.assertEqual(len(self.session._reset_biometric_writes[generation]), 1)
                cleanup = asyncio.create_task(self.session.finish_session_reset(
                    self.hub.bb.get_reset_generation(), 1, expected_sgen=generation, captured_tasks=captured,
                ))
                await asyncio.sleep(0)
                self.assertFalse(cleanup.done())
            finally:
                release.set()
                result = await asyncio.wait_for(work, timeout=3)
                if cleanup is not None:
                    await asyncio.wait_for(cleanup, timeout=3)
        self.assertTrue(result["ok"], result)
        self.assertFalse(self.session._reset_in_progress)
        self.assertFalse(self.session._biometric_writes)

    async def test_session_reset_drains_admitted_reminder_create(self):
        await self._assert_reset_drains_commit("30分钟后提醒我喝水")
        self.assertEqual(len(self.hub.wg.list_reminders()), 1)

    async def test_session_reset_drains_admitted_reminder_cancel(self):
        self.hub.wg.add_reminder("喝水", "30分钟后", caller_role="user", caller_principal_id="resident")
        await self._assert_reset_drains_commit("取消喝水提醒")
        self.assertEqual(self.hub.wg.list_reminders(), [])

    async def test_hourly_and_interval_reminders_are_rejected_without_a_one_time_entry(self):
        for utterance in ("每小时提醒我喝水", "提醒我每半小时喝水", "每15分钟提醒我喝水"):
            with self.subTest(utterance=utterance):
                self.assertEqual(reminder_repeat_rule(utterance), "unsupported")
                node = self._reminder_node(utterance)
                result = self.hub.orch._execute_node_work(node)
                self.assertFalse(result["ok"], result)
                self.assertIn("只支持每天", result["error"])
        self.assertEqual(reminder_repeat_rule("8点提醒我阅读每日新闻"), "")
        self.assertEqual(self.hub.wg.list_reminders(), [])

    async def test_muted_call_does_not_starve_an_eligible_tab_for_the_same_owner(self):
        self.session.session_id = "a-muted"
        self.session._arbiter_task = self.loop.create_future()
        self.session._voice_muted = True
        peer = server.EmbodiedDuplexSession(
            _FakeWS(), self.engine, self.hub, self.loop, principal_id="resident", principal_role="user",
        )
        peer.session_id = "b-eligible"
        peer._arbiter_task = self.loop.create_future()
        self.hub.register_session(peer)
        self.addCleanup(self.hub.unregister_session, peer)
        self.addCleanup(peer._arbiter_task.cancel)
        self.addCleanup(self.session._arbiter_task.cancel)
        context = self.hub._reminder_session_context()
        self.assertEqual(context["primary_session_id"], peer.session_id)
        self.assertEqual([recipient["session_id"] for recipient in context["session_principals"]], [peer.session_id])
        self.session._voice_muted_until_mono = time.monotonic() - 1
        context = self.hub._reminder_session_context()
        self.assertEqual(context["primary_session_id"], self.session.session_id)
        self.assertTrue(self.session._voice_muted, "The polling thread must not mutate the session")


class Round19ReminderClockTests(unittest.TestCase):
    def test_due_reminder_delivers_while_the_reasoner_is_still_busy(self):
        store = WorldGraphStore(":memory:")
        hw_bb = HardwareStateBlackboard()
        bb = WorldBlackboard(store, hw_bb)
        hw_bb.update_snapshot(MockRobotHAL().get_hardware_snapshot())
        reasoner_entered = threading.Event()
        release_reasoner = threading.Event()
        delivered = threading.Event()
        received = []

        def reasoner(_payload, _prompt):
            reasoner_entered.set()
            release_reasoner.wait(6)
            return {"decision": "SILENT"}

        def receive(event):
            if event.meta.get("source") == "reminder_due":
                received.append(event.meta)
                delivered.set()

        bb.subscribe_proactive(receive)
        controller = ProactiveController(wg=store, bb=bb, reasoner_fn=reasoner)
        recipient = {
            "session_id": "resident-tab", "session_reset_gen": 0,
            "principal_id": "resident", "role": "user",
        }
        context = {
            "has_sessions": True, "primary_session_id": "resident-tab", "primary_principal_id": "resident",
            "primary_principal_role": "user", "session_principals": [recipient],
        }
        agent = AsyncProactiveAgent(
            controller=controller, hw_bb=hw_bb, bb=bb, context_provider=lambda: context, poll_interval_s=0.2,
        )
        try:
            agent.start()
            self.assertTrue(agent.trigger_pulse_async(WakeupPulse(source="task_completed", summary="整理已完成")))
            self.assertTrue(reasoner_entered.wait(2))
            reminder = store.add_reminder(
                title="喝水", time_text="马上", due_at=time.time() + 0.25,
                caller_role="user", caller_principal_id="resident",
            )
            self.assertTrue(reminder["ok"])
            self.assertTrue(delivered.wait(2))
            self.assertEqual(len(received), 1)
            self.assertEqual(received[0]["target_session_id"], "resident-tab")
            self.assertEqual(received[0]["target_principal_id"], "resident")
        finally:
            release_reasoner.set()
            agent.stop()
            store.close()


class Round19StopCaptureTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        loop = asyncio.get_running_loop()
        self.engine = _DummyEngine(loop)
        self.addCleanup(self.engine.shutdown)
        self.hal = MockRobotHAL(speed_scale=0.02)
        with patch.dict(os.environ, {"EMBODIED_ASYNC_MEMORY_DAEMON": "0"}):
            self.hub = server.EmbodiedRuntimeHub(
                hal=self.hal, db_path=Path(directory.name) / "memory.sqlite",
                auth_store_path=Path(directory.name) / "local-auth.json",
            )
        self.addCleanup(self.hub.shutdown)
        self.session = server.EmbodiedDuplexSession(
            _FakeWS(), self.engine, self.hub, loop, principal_id="resident", principal_role="user",
        )
        self.session._pvad_step = lambda frame: float(np.max(np.abs(frame)) > 0.01)
        self.session.noise_floor._floor_dbfs = -55.0
        self.assertTrue(self.hal.start_follow()["ok"])
        self.hub.hw_bb.update_snapshot(self.hal.get_hardware_snapshot())

    @staticmethod
    def _voice_frames(amplitude, *, frame_count=16):
        sample_times = np.arange(frame_count * server.base_srv.FRAME_SAMPLES) / server.IN_RATE
        return (amplitude * 32768 * np.sin(2 * np.pi * 220 * sample_times)).astype("<i2")

    async def _confirm_stop_during_a_prior_turn(self, *, cleared_prior_burst=False, earlier_eval_returned=False):
        complete_prior = asyncio.Event()
        prior = asyncio.create_task(complete_prior.wait())
        self.session.pending_task = prior
        earlier_words = self._voice_frames(0.10)
        stop_words = self._voice_frames(0.25)
        silence = bytes(server.base_srv.FRAME_BYTES)

        def transcribe_stop(capture):
            self.assertEqual(len(capture), len(stop_words) + 12 * server.base_srv.FRAME_SAMPLES)
            np.testing.assert_array_equal(capture[:len(stop_words)], stop_words.astype(np.float32) / 32768)
            return "别动", ["NEUTRAL", "Speech"]

        self.engine.transcribe_sv = Mock(side_effect=transcribe_stop)
        token = self.hal.get_chassis_stop_token()
        try:
            await self.session.feed_pcm_bytes(earlier_words.tobytes() + silence * 20)
            self.assertTrue(self.session.in_speech)
            self.assertFalse(self.session.rejected_until_silence)
            self.assertFalse(prior.done())
            if cleared_prior_burst:
                self.session._reset_speech_burst()
            if earlier_eval_returned:
                complete_prior.set()
                await prior
                self.assertTrue(self.session.in_speech)
            await self.session.feed_pcm_bytes(stop_words.tobytes() + silence * 13)
            pending_stop = self.session._stop_only_task
            self.assertIsNotNone(pending_stop)
            await asyncio.wait_for(pending_stop, timeout=3)
            self.assertEqual(prior.done(), earlier_eval_returned)
            self.assertFalse(self.hal.is_moving())
            self.assertEqual(self.hal.get_chassis_stop_token(), token + 1)
            self.assertFalse(self.session.in_speech)
            self.engine.transcribe_sv.assert_called_once()
        finally:
            complete_prior.set()
            await prior

    async def test_stop_only_capture_excludes_the_prior_pending_turn(self):
        await self._confirm_stop_during_a_prior_turn()

    async def test_stop_only_capture_survives_the_prior_burst_being_cleared(self):
        await self._confirm_stop_during_a_prior_turn(cleared_prior_burst=True)

    async def test_stop_only_capture_after_previous_evaluation_keeps_its_burst_open(self):
        await self._confirm_stop_during_a_prior_turn(earlier_eval_returned=True)

    async def test_voice_brake_does_not_repeat_from_a_stale_motion_snapshot(self):
        self.assertTrue(self.hal.stop_motion(chassis_only=True)["ok"])
        token = self.hal.get_chassis_stop_token()
        self.assertEqual(self.hub.hw_bb.snapshot()["mobility"]["motion_mode"], "FOLLOW")
        stopped = await self.session._try_local_emergency_stop(
            self._voice_frames(0.25).astype(np.float32) / 32768, "别动", ["NEUTRAL", "Speech"],
            ai_speaking=False, epoch=self.session.burst_epoch,
            expected_gen_pair=self.session._current_gen_pair(), target_turn_id=0,
        )
        self.assertFalse(stopped)
        self.assertEqual(self.hal.get_chassis_stop_token(), token)

    async def test_completed_clip_expires_after_an_intervening_hardware_brake(self):
        clip_token = self.hal.get_chassis_stop_token()
        self.assertTrue(self.hal.stop_motion(chassis_only=True)["ok"])
        new_token = self.hal.get_chassis_stop_token()
        self.assertTrue(self.hal.start_follow(stop_token=new_token)["ok"])
        stopped = await self.session._try_local_emergency_stop(
            self._voice_frames(0.25).astype(np.float32) / 32768, "别动", ["NEUTRAL", "Speech"],
            ai_speaking=False, epoch=self.session.burst_epoch,
            expected_gen_pair=self.session._current_gen_pair(), target_turn_id=0,
            expected_motion_stop_token=clip_token,
        )
        self.assertFalse(stopped)
        self.assertTrue(self.hal.is_moving())
        self.assertEqual(self.hal.get_chassis_stop_token(), new_token)


class Round19ResumeReceiptTests(unittest.TestCase):
    def test_explicit_resume_settles_a_queued_proactive_batch(self):
        store = WorldGraphStore(":memory:")
        self.addCleanup(store.close)
        hardware = HardwareStateBlackboard()
        board = WorldBlackboard(store, hardware)
        hal = MockRobotHAL(speed_scale=0.02)
        with patch.object(AsyncPreemptibleOrchestrator, "_scheduler_loop", return_value=None):
            orchestrator = AsyncPreemptibleOrchestrator(hal, store, board, hardware, SimpleNamespace(configured=False))
        self.addCleanup(orchestrator.shutdown)
        self.assertIsNotNone(board.push_task_frame(TaskFrame(
            frame_id="pending-read", original_utterance="查看硬件状态", pause_reason="USER_PAUSE", origin_room="客厅",
            nodes=[{"id": "status", "tool": "query_hardware_state", "status": "PAUSED", "args": {}}],
            checkpoints={"_caller": {"role": "user", "principal_id": "resident"}},
        )))
        terminal = Mock()
        build_resume = orchestrator._build_resume_nodes_with_drift_repair

        def prepare_then_queue(*args, **kwargs):
            plan = build_resume(*args, **kwargs)
            queued = orchestrator.execute_proactive_tasks(
                "读取硬件状态",
                [{"id": "queued", "tool": "query_hardware_state", "args": {}}],
                proactive_auth={"read_only_safe": True, "on_terminal_receipt": terminal},
                caller_role="user", caller_principal_id="resident",
            )
            self.assertTrue(queued["ok"], queued)
            self.assertEqual(len(orchestrator._pa_batches), 1)
            return plan

        with patch.object(orchestrator, "_build_resume_nodes_with_drift_repair", side_effect=prepare_then_queue):
            resumed = orchestrator.handle_utterance(
                "继续", async_mode=False, wait_timeout=0.05, caller_role="user", caller_principal_id="resident",
            )
        self.assertTrue(resumed["ok"], resumed)
        self.assertEqual(resumed["resumed_frame_id"], "pending-read")
        self.assertEqual(orchestrator._pa_batches, {})
        terminal.assert_called_once()
        self.assertFalse(terminal.call_args.args[0])
        self.assertIn("queued:CANCELLED", terminal.call_args.args[1])


class Round19BrowserAuthScopeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.srv = server
        engine = _StubEngine()
        self.addCleanup(engine.shutdown)
        with patch.dict(os.environ, {"EMBODIED_ASYNC_MEMORY_DAEMON": "0"}):
            self.hub = server.EmbodiedRuntimeHub(
                hal=MockRobotHAL(speed_scale=0.02), db_path=Path(directory.name) / "memory.sqlite",
                auth_store_path=Path(directory.name) / "local-auth.json",
            )
        self.addCleanup(self.hub.shutdown)
        self.client = TestClient(TestServer(server.create_embodied_app(engine, self.hub)))
        self.addAsyncCleanup(self.client.close)
        await self.client.start_server()

    async def test_browser_auth_scope_follows_the_cookie_login(self) -> None:
        origin = str(self.client.make_url("/")).rstrip("/")
        origin_headers = {"Origin": origin}
        scope_header = self.srv.BROWSER_AUTH_SCOPE_HEADER
        login = await self.client.post(
            "/api/auth/login", headers=origin_headers, json={"token": self.hub.auth.admin_token},
        )
        self.assertEqual(login.status, 200)
        first_scope = login.headers[scope_header]
        await login.read()
        old_cookie = login.cookies[self.hub.auth.COOKIE_NAME].value
        self.assertFalse(first_scope == old_cookie)
        self.assertFalse(old_cookie.rsplit(".", 1)[0].rsplit("|", 1)[1] in first_scope)

        state = await self.client.get("/api/state")
        self.assertEqual(state.headers[scope_header], first_scope)
        await state.read()
        logout = await self.client.post("/api/auth/logout", headers=origin_headers)
        self.assertEqual(logout.status, 200)
        await logout.read()

        login = await self.client.post(
            "/api/auth/login", headers=origin_headers, json={"token": self.hub.auth.api_token},
        )
        self.assertEqual(login.status, 200)
        current_scope = login.headers[scope_header]
        self.assertNotEqual(current_scope, first_scope)
        await login.read()
        me = await self.client.get("/api/auth/me")
        self.assertEqual(me.headers[scope_header], current_scope)
        self.assertEqual((await me.json())["role"], "user")

        admin_headers = {"X-Admin-Token": self.hub.auth.admin_token, **origin_headers}
        old_form = await self.client.post(
            "/api/persons/register", headers={**admin_headers, scope_header: first_scope}, json={},
        )
        self.assertEqual(old_form.status, 409)
        self.assertEqual(old_form.headers[scope_header], current_scope)
        self.assertEqual((await old_form.json())["error"], "browser_auth_scope_changed")
        foreign = await self.client.get(
            "/ws?video=0", headers={"Origin": "https://other.example", scope_header: first_scope},
        )
        self.assertEqual(foreign.status, 403)
        self.assertNotIn(scope_header, foreign.headers)
        await foreign.read()

        new_form = await self.client.post(
            "/api/persons/register", headers={**admin_headers, scope_header: current_scope}, json={},
        )
        self.assertEqual(new_form.status, 400)
        self.assertEqual(new_form.headers[scope_header], current_scope)
        self.assertEqual((await new_form.json())["error"], "姓名不能为空")

        api_form = await self.client.post("/api/persons/register", headers=admin_headers, json={})
        self.assertEqual(api_form.status, 400)
        self.assertNotIn(scope_header, api_form.headers)
        await api_form.read()

        async with self.client.ws_connect("/ws?video=0", headers=origin_headers) as ws:
            ready = await ws.receive_json(timeout=2.0)
            self.assertEqual(ready["type"], "ready")
            self.assertEqual(ready["browser_auth_scope"], current_scope)

        async with self.client.ws_connect(
            "/ws?video=0", headers={**admin_headers, scope_header: current_scope},
        ) as ws:
            ready = await ws.receive_json(timeout=2.0)
            self.assertEqual(ready["browser_auth_scope"], current_scope)
            session = self.hub.get_session_by_id(ready["session_id"])
            self.assertEqual(session.principal_role, "user")

        async with self.client.ws_connect(
            "/ws?video=0", headers={"X-API-Token": self.hub.auth.api_token},
        ) as ws:
            ready = await ws.receive_json(timeout=2.0)
            self.assertEqual(ready["type"], "ready")
            self.assertEqual(ready["browser_auth_scope"], "")


class Round19SessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.loop = asyncio.get_running_loop()
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        hardware = HardwareStateBlackboard()
        self.hub = server.EmbodiedRuntimeHub.__new__(server.EmbodiedRuntimeHub)
        self.hub.instance_id = "offline"
        self.hub.hw_bb = hardware
        self.hub.wg = self.store
        self.hub.bb = WorldBlackboard(self.store, hardware)
        self.hub.hal = SimpleNamespace(is_moving=lambda: False)
        self.hub.orch = SimpleNamespace(
            has_active_tasks=lambda: False,
            cleanup=SimpleNamespace(has_active_leases=lambda: False),
        )
        self.hub.async_proactive = SimpleNamespace(touch_user_activity=Mock())
        self.hub.current_gate_task_state = lambda *_: "无"
        self.hub.should_promote_c_to_k = lambda _text: (False, "")
        self.hub.memory_daemon = None
        self.engine = SimpleNamespace(
            cpu_exec=None,
            fast_gpu_exec=None,
            vision_exec=None,
            voiceprint=None,
            new_pvad_session=lambda: None,
            classify_gate_5state=Mock(return_value=("C", {"C": 1.0, "K": 0.0}, 1.0)),
        )
        self.socket = SimpleNamespace(closed=False, send_json=AsyncMock(), close=AsyncMock())
        self.session = server.EmbodiedDuplexSession(
            self.socket, self.engine, self.hub, self.loop, video_enabled=True, principal_id="resident",
        )
        self.session._call_start_text_turn = AsyncMock(return_value=True)
        self.session._push_robot_state = AsyncMock()

    async def asyncTearDown(self):
        await asyncio.gather(*self.session._bg_tasks, return_exceptions=True)

    def _push_face(self, stamp, embedding, mouth=0.04, *, left=440):
        face = {
            "bbox": [left, 40, left + 100, 160],
            "embedding": embedding,
            "face_px": 100,
            "score": 0.96,
            "vis_tier": "HIGH",
            "pose": "正视",
            "yaw_deg": 0.0,
            "inner_mar": mouth,
            "outer_mar": mouth + 0.04,
        }
        self.session.visual_tracker.push_frame(
            stamp, "", {"img_w": 640, "n_faces": 1, "faces": [face]},
        )

    async def _utterance(self, text, speech_end):
        await self.session._evaluate_and_route(
            np.full(6400, 0.2, dtype=np.float32),
            is_prefix_probe=False,
            ai_speaking=False,
            epoch=1,
            delta_t_s=None,
            pre_sv=(text, ["Speech"], 0.95),
            speech_start_mono=speech_end - 1.0,
            speech_end_mono=speech_end,
        )

    async def test_self_enrollment_requires_an_observed_in_frame_speaker(self):
        stamp = time.monotonic()
        for i in range(6):
            self._push_face(stamp - 0.9 + i * 0.15, [1.0, 0.0])
        await self._utterance("记住我叫小林", stamp)
        self.assertEqual(self.store.list_persons(), [])
        self.assertIn("还没确认", self.session._call_start_text_turn.await_args.args[0])

    async def test_confirmed_speaker_can_enroll(self):
        stamp = time.monotonic()
        for i, mouth in enumerate((0.04, 0.15, 0.04, 0.17, 0.04, 0.19)):
            self._push_face(stamp - 0.9 + i * 0.15, [1.0, 0.0], mouth)
        await self._utterance("记住我叫小林", stamp)
        self.assertEqual([person["display_name"] for person in self.store.list_persons()], ["小林"])

    async def test_typed_self_enrollment_does_not_use_an_unrelated_live_speaker(self):
        stamp = time.monotonic()
        for i, mouth in enumerate((0.04, 0.15, 0.04, 0.17, 0.04, 0.19)):
            self._push_face(stamp - 0.9 + i * 0.15, [1.0, 0.0], mouth)
        view = self.session.visual_tracker.get_summary()
        self.assertIsNotNone(view["active_speaker"])
        await self.session._dispatch_from_5state(
            "C", None, "记住我叫小林", [],
            speaker_snap=self.session._get_valid_speaker_snapshot(vis_override=view),
            enrollment_reference_mono=stamp,
        )
        self.assertEqual(self.store.list_persons(), [])

    async def test_side_enrollment_keeps_the_utterance_subject(self):
        stamp = time.monotonic()
        self._push_face(stamp - 0.1, [1.0, 0.0])
        classifying = asyncio.Event()
        release = threading.Event()

        def classify(**_kwargs):
            self.loop.call_soon_threadsafe(classifying.set)
            if not release.wait(3):
                raise AssertionError("Classification worker was not released")
            return "C", {"C": 1.0, "K": 0.0}, 0.0

        self.engine.classify_gate_5state.side_effect = classify
        operation = asyncio.create_task(self._utterance("右边的是小林", stamp))
        try:
            await asyncio.wait_for(classifying.wait(), 2)
            self._push_face(time.monotonic(), [0.0, 1.0])
        finally:
            release.set()
            await asyncio.wait_for(operation, 2)
        self.assertEqual(self.store.list_persons(), [])

    async def test_explicit_side_can_enroll_the_same_subject_after_a_new_frame(self):
        stamp = time.monotonic()
        self._push_face(stamp - 0.2, [1.0, 0.0], left=425)
        self._push_face(stamp - 0.05, [1.0, 0.0], left=440)
        await self.session._dispatch_from_5state(
            "C", None, "右边的是小林", [], enrollment_reference_mono=stamp - 0.1,
        )
        self.assertEqual([person["display_name"] for person in self.store.list_persons()], ["小林"])

    async def _dialogue_waits_for_transaction(self, cross_boundary, *, dispatch_kwargs=None):
        waiting = asyncio.Event()
        finished = asyncio.Event()
        release = threading.Event()
        begin = self.store._begin_tx_if_needed_locked
        enqueue = self.store.enqueue_memory_event

        def wait_before_admission():
            begin()
            self.loop.call_soon_threadsafe(waiting.set)
            if not release.wait(3):
                raise AssertionError("Inbox write was not released")

        def observe_enqueue(*args, **kwargs):
            try:
                return enqueue(*args, **kwargs)
            finally:
                self.loop.call_soon_threadsafe(finished.set)

        with (
            patch.object(self.store, "_begin_tx_if_needed_locked", side_effect=wait_before_admission),
            patch.object(self.store, "enqueue_memory_event", side_effect=observe_enqueue),
        ):
            await self.session._dispatch_from_5state("C", None, "今天过得怎么样", [], **(dispatch_kwargs or {}))
            try:
                await asyncio.wait_for(waiting.wait(), 2)
                await cross_boundary()
            finally:
                release.set()
                await asyncio.wait_for(finished.wait(), 2)
        self.assertEqual(self.store.count_pending_inbox(), 0)
        self.assertEqual(self.session._biometric_writes, set())

    async def test_dialogue_waiting_before_admission_cannot_cross_session_reset(self):
        async def reset():
            generation, captured = self.session.begin_session_reset()
            await self.session.finish_session_reset(
                self.hub.bb.get_reset_generation(), 1, expected_sgen=generation, captured_tasks=captured,
            )

        await self._dialogue_waits_for_transaction(reset)

    async def test_dialogue_waiting_before_admission_rechecks_originating_login(self):
        auth_current = threading.Event()
        auth_current.set()

        async def log_out():
            auth_current.clear()

        await self._dialogue_waits_for_transaction(
            log_out, dispatch_kwargs={"authorization_check": auth_current.is_set},
        )

    async def test_reset_retains_an_already_admitted_dialogue_commit(self):
        committing = asyncio.Event()
        finished = asyncio.Event()
        release = threading.Event()
        commit = self.store._commit_if_not_batched_locked

        def pause_commit():
            self.loop.call_soon_threadsafe(committing.set)
            if not release.wait(3):
                raise AssertionError("Inbox commit was not released")
            commit()
            self.loop.call_soon_threadsafe(finished.set)

        with patch.object(self.store, "_commit_if_not_batched_locked", side_effect=pause_commit):
            await self.session._dispatch_from_5state("C", None, "今天过得怎么样", [])
            try:
                await asyncio.wait_for(committing.wait(), 2)
                generation, captured = self.session.begin_session_reset()
                self.assertEqual(len(self.session._reset_biometric_writes[generation]), 1)
                cleanup = asyncio.create_task(self.session.finish_session_reset(
                    self.hub.bb.get_reset_generation(), 1, expected_sgen=generation, captured_tasks=captured,
                ))
                await asyncio.sleep(0)
                self.assertTrue(self.session._reset_in_progress)
            finally:
                release.set()
                await asyncio.wait_for(finished.wait(), 2)
            await asyncio.wait_for(cleanup, 2)
        self.assertEqual(self.store.count_pending_inbox(), 1)
        self.assertFalse(self.session._reset_in_progress)


class _CharacterTokenizer:
    def apply_chat_template(self, messages, **_kwargs):
        return "\n".join(message["content"] for message in messages)

    def encode(self, text, **_kwargs):
        return list(map(ord, text))


class Round19GatePromptTests(unittest.TestCase):
    def _prompt(self):
        history = [{"role": "user", "content": "小智，今天讨论视觉特征: 写法。" * 6}] * 6
        return gate.format_gate_5state_user_prompt(
            text="小智，请解释如何描述朝向=左和唇动=同步。",
            ai_speaking=False,
            is_prefix=False,
            delta_t_s=None,
            eou_prob=0.95,
            loudness_dbfs=None,
            hf_ratio=0.03,
            dur_s=2.0,
            tags=["Speech"],
            recent_history=history,
        )

    def test_generated_prompt_honors_the_same_policy_before_and_after_trimming(self):
        tokenizer = _CharacterTokenizer()
        prompt = self._prompt()
        budget = len(gate.encode_gate_prompt_ids(tokenizer, prompt))
        intact, _, trimmed = gate.trim_user_prompt_to_budget(tokenizer, prompt, max_prompt_tokens=budget)
        self.assertFalse(trimmed)
        compact, _, trimmed = gate.trim_user_prompt_to_budget(tokenizer, prompt, max_prompt_tokens=budget - 30)
        self.assertTrue(trimmed)
        for result in (intact, compact):
            gate.assert_valid_prompt(result)
            self.assertEqual(
                gate.parse_gate_5state_prompt(result)["text"],
                "理想同学，请解释如何描述朝向为左和唇动为同步。",
            )

    def test_raw_schema_violations_are_distinct_from_size_failures(self):
        tokenizer = _CharacterTokenizer()
        malformed = self._prompt().replace("副语言标签:", "视觉特征: 放在用户字段之外\n副语言标签:")
        for budget in (5000, 400):
            with self.subTest(budget=budget):
                with self.assertRaisesRegex(ValueError, "Forbidden sensitive/visual residue"):
                    gate.trim_user_prompt_to_budget(tokenizer, malformed, max_prompt_tokens=budget)
        with self.assertRaises(gate.GatePromptTooLong):
            gate.trim_user_prompt_to_budget(tokenizer, "长" * 4097)


class Round19RuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hal = MockRobotHAL(speed_scale=0.02)
        hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, hardware)
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, self.store, self.board, hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def submit(self, text: str) -> list[dict]:
        result = self.orch.handle_utterance(
            text, async_mode=False, wait_timeout=4, caller_role="user", caller_principal_id="resident",
        )
        self.assertTrue(result["ok"], result)
        return result["final"]["nodes"]

    def start_following(self) -> int:
        nodes = self.submit("跟着我走")
        self.assertEqual([(node["tool"], node["status"]) for node in nodes], [("start_follow_user", "DONE")])
        return nodes[0]["result"]["follow_token"]

    def test_restore_all_clears_the_follow_lease_and_task_state(self) -> None:
        self.start_following()
        self.hal.inject_fault("iot_offline")
        self.assertTrue(self.hal.is_moving())

        restored = self.hal.inject_fault("restore_all")

        self.assertEqual(restored["snapshot"]["mobility"]["motion_mode"], "IDLE")
        self.assertIsNone(self.orch.cleanup.get_lease_token("following"))
        self.assertNotIn("following", self.orch.cleanup.get_keep_alive())
        self.assertEqual(self.board.get_task_state(), "IDLE")

    def test_delayed_restore_event_preserves_a_new_follow_lease(self) -> None:
        old_token = self.start_following()
        emit = self.hal._emit

        def start_next_follow_before_delivery(*args, **kwargs):
            if args[2] == "HARDWARE_RESTORED":
                self.assertEqual(kwargs.get("stopped_follow_token"), old_token)
                self.assertGreater(self.start_following(), old_token)
            return emit(*args, **kwargs)

        with patch.object(self.hal, "_emit", side_effect=start_next_follow_before_delivery):
            self.hal.inject_fault("restore_all")

        self.assertGreater(self.orch.cleanup.get_lease_token("following"), old_token)
        self.assertTrue(self.hal.is_moving())
        self.assertEqual(self.board.get_task_state(), "FOLLOWING_USER")

    def test_offline_photo_reminder_defers_capture_but_standalone_photo_runs(self) -> None:
        for text in ("5分钟后提醒我拍照", "5分钟后提醒我，给猫拍张照"):
            with self.subTest(text=text):
                reminder = self.submit(text)
                self.assertEqual([(node["tool"], node["status"]) for node in reminder], [("reminder_manage", "DONE")])

        photo = self.submit("请用后摄拍张照片")
        self.assertEqual([(node["tool"], node["status"]) for node in photo], [("camera_capture", "DONE")])
        self.assertEqual(photo[0]["result"]["camera"], "back")

    def test_offline_fitness_uses_the_spoken_count(self) -> None:
        for text, count in (("深蹲十个", 10), ("帮我数十二次俯卧撑", 12), ("俯卧撑4个", 4)):
            with self.subTest(text=text):
                nodes = self.submit(text)
                receipt = next(node["result"] for node in nodes if node["tool"] == "fitness_counter")
                self.assertEqual(receipt["target_count"], count)
                self.assertEqual(receipt["count"], count)

    def grant_scheduled_movie(self) -> tuple[datetime, dict]:
        now = datetime.now()
        nodes = self.submit(f"每天{now:%H:%M}在客厅自动播放电影")
        self.assertEqual([(node["tool"], node["status"]) for node in nodes], [("autonomy_grant_manage", "DONE")])
        grants = self.store.list_autonomy_grants(caller_role="user", caller_principal_id="resident")
        self.assertEqual(len(grants), 1, grants)
        return now, grants[0]

    def propose_movie(self, *, structured: bool = True) -> dict:
        controller = ProactiveController(self.store, self.board, orch=self.orch)
        decision = ProactiveDecision(
            decision="ACT", action_goal="播放电影", topic_key="scheduled-movie",
            action_tasks=[{"id": "play", "tool": "media_player", "args": {"action": "play"}}] if structured else [],
        )
        return controller.shell.handle_decision(
            decision, orch=self.orch, owner_principal_id="resident", owner_principal_role="user",
        )

    def test_scheduled_movie_prepares_projection_and_starts_playback(self) -> None:
        now, grant = self.grant_scheduled_movie()
        self.assertEqual(grant["allowed_tools"], ["media_player"])
        constraints = grant["constraints"]
        self.assertEqual(constraints["trigger_condition"], "scheduled_time")
        self.assertEqual(constraints["allowed_actions_by_tool"], {"media_player": ["play"]})

        def is_allowed(tool, action, *, principal="resident", room="客厅", when=now):
            return self.store.is_tool_set_authorized_for_proactive_act(
                [tool], room_name=room, owner_principal_id=principal, action=action,
                now_ts=when.timestamp(), context={"hw_snap": self.hal.get_hardware_snapshot().to_dict()},
            )[0]

        self.assertFalse(is_allowed("media_player", "pause"))
        self.assertFalse(is_allowed("media_player", "on"))
        self.assertFalse(is_allowed("media_player", "play", room="书房"))
        self.assertFalse(is_allowed("media_player", "play", principal="guest"))
        self.assertFalse(is_allowed("media_player", "play", when=now + timedelta(hours=2)))
        self.assertFalse(is_allowed("projector_control", "on"))
        self.assertFalse(is_allowed("head_control", ""))
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "off")

        result = self.propose_movie(structured=False)
        self.assertEqual(result.get("outcome"), "ADMITTED", result)
        final = self.orch.wait_until_idle(expected_epoch=result["exec_result"]["epoch_id"], timeout=4)
        self.assertEqual([(node["tool"], node["status"]) for node in final["nodes"]], [("media_player", "DONE")])
        actuators = self.hal.get_hardware_snapshot().actuators
        self.assertEqual((actuators["projector_power"], actuators["projector_mode"], actuators["media_state"]), ("on", "movie", "playing"))
        self.assertTrue({"head_up", "projector_on", "media_playing"} <= self.orch.cleanup.get_keep_alive())

    def test_only_condition_text_determines_movie_trigger_and_schedule(self) -> None:
        clock = ReactivePlanner.detect_autonomy_intent("允许你自动播放电影《时光》，每晚九点，周末")
        self.assertEqual(clock["trigger_condition"], "scheduled_time")
        self.assertEqual(clock["time_window"], {"hour": 21, "minute": 0, "tolerance_min": 30, "weekdays": [5, 6]})
        no_clock = ReactivePlanner.detect_autonomy_intent("允许你自动播放电影《九点》")
        self.assertNotIn("allowed_actions_by_tool", no_clock)
        self.assertEqual(no_clock["unsupported_constraint"], "unparsed_time_window")
        event = ReactivePlanner.detect_autonomy_intent("每次开始播放电影时自动关闭客厅灯")
        self.assertEqual((event["trigger_condition"], event["allowed_actions"]), ("movie_start", ["off"]))

    def test_movie_rule_changes_and_revocation_preserve_projector_grant(self) -> None:
        self.submit("每天晚上九点在客厅自动打开投影")
        self.submit("每天晚上九点在客厅自动播放电影")
        self.submit("每天晚上十点在客厅自动播放电影")
        before = self.store.list_autonomy_grants(caller_role="user", caller_principal_id="resident")
        self.assertEqual({grant["scope_key"] for grant in before}, {"auto_living_projection_on", "auto_living_movie_on"})
        movie = next(grant for grant in before if grant["scope_key"] == "auto_living_movie_on")
        self.assertEqual(movie["constraints"]["time_window"]["hour"], 22)

        result = self.submit("取消客厅自动播放电影")

        self.assertTrue(result[0]["result"]["revoked"])
        after = self.store.list_autonomy_grants(caller_role="user", caller_principal_id="resident")
        self.assertEqual([grant["scope_key"] for grant in after], ["auto_living_projection_on"])

    def test_scheduled_movie_rechecks_revocation_before_preparing_projection(self) -> None:
        _, grant = self.grant_scheduled_movie()
        move_head = self.hal.set_head_pitch

        def revoke_at_first_setup(pitch_deg, **kwargs):
            if pitch_deg == 26.0:
                self.store.delete_autonomy_grant(
                    grant["scope_key"], caller_role="user", caller_principal_id="resident",
                )
            return move_head(pitch_deg, **kwargs)

        with patch.object(self.hal, "set_head_pitch", side_effect=revoke_at_first_setup):
            result = self.propose_movie()
            self.assertEqual(result.get("outcome"), "ADMITTED", result)
            final = self.orch.wait_until_idle(expected_epoch=result["exec_result"]["epoch_id"], timeout=4)

        self.assertEqual(final["nodes"][0]["status"], "FAILED")
        actuators = self.hal.get_hardware_snapshot().actuators
        self.assertEqual((actuators["head_pitch_deg"], actuators["projector_power"], actuators["media_state"]), (0, "off", "stopped"))

    def test_unsupported_calendar_requests_cannot_replace_a_daily_movie_grant(self) -> None:
        _, original = self.grant_scheduled_movie()
        for text in (
            "每月1号晚上八点在客厅自动播放电影",
            "允许你每年八月十五晚上八点在客厅自动播放电影",
            "允许你每三个月晚上八点在客厅自动播放电影",
            "允许你在客厅自动播放电影，每月晚上八点",
        ):
            with self.subTest(text=text):
                nodes = self.submit(text)
                self.assertEqual([(node["tool"], node["status"]) for node in nodes], [("autonomy_grant_manage", "FAILED")])
                self.assertEqual(
                    self.store.list_autonomy_grants(caller_role="user", caller_principal_id="resident"),
                    [original],
                )
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "stopped")

    def test_scheduled_title_comes_from_the_utterance_and_limits_playback(self) -> None:
        now = datetime.now()
        title = "星河之旅"
        nodes = self.submit(f"每天{now:%H:%M}在客厅自动播放电影《{title}》")
        self.assertEqual(nodes[0]["status"], "DONE")
        grant = self.store.list_autonomy_grants(caller_role="user", caller_principal_id="resident")[0]
        self.assertEqual(grant["constraints"]["playback_title"], title)
        explicit_room = ReactivePlanner.detect_autonomy_intent("每天晚上八点在书房自动播放电影《客厅，周末》")
        self.assertEqual(explicit_room["room_scope"], "书房")
        self.assertNotIn("weekdays", explicit_room["time_window"])

        for proposed in ("", "另一部电影"):
            with self.subTest(proposed=proposed):
                controller = ProactiveController(self.store, self.board, orch=self.orch)
                decision = ProactiveDecision(
                    decision="ACT", action_goal="播放电影", topic_key="scheduled-movie",
                    action_tasks=[{"id": "play", "tool": "media_player", "args": {"action": "play", "title": proposed}}],
                )
                result = controller.shell.handle_decision(
                    decision, orch=self.orch, owner_principal_id="resident", owner_principal_role="user",
                )
                self.assertNotEqual(result.get("outcome"), "ADMITTED")
                self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "off")

        controller = ProactiveController(self.store, self.board, orch=self.orch)
        result = controller.shell.handle_decision(
            ProactiveDecision(decision="ACT", action_goal=f"播放电影《{title}》", topic_key="scheduled-movie"),
            orch=self.orch, owner_principal_id="resident", owner_principal_role="user",
        )
        self.assertEqual(result.get("outcome"), "ADMITTED", result)
        terminal = self.orch.wait_until_idle(expected_epoch=result["exec_result"]["epoch_id"], timeout=4)
        self.assertEqual(terminal["nodes"][0]["status"], "DONE", terminal)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_title"], title)

    def test_ambiguous_title_is_rejected_instead_of_authorizing_any_movie(self) -> None:
        nodes = self.submit("每天晚上八点在客厅自动播放电影星河之旅")
        self.assertEqual([(node["tool"], node["status"]) for node in nodes], [("autonomy_grant_manage", "FAILED")])
        self.assertEqual(self.store.list_autonomy_grants(), [])
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "stopped")

    def test_scheduled_playback_respects_existing_unleased_projection(self) -> None:
        self.grant_scheduled_movie()
        self.hal.set_head_pitch(26.0)
        self.hal.projector_set("on", "movie")
        self.hal.media_set("play", title="家庭录像")
        self.hal.media_set("pause")
        self.assertFalse(self.orch.cleanup.has_active_leases())

        result = self.propose_movie()
        self.assertEqual(result.get("outcome"), "ADMITTED", result)
        terminal = self.orch.wait_until_idle(expected_epoch=result["exec_result"]["epoch_id"], timeout=4)

        self.assertEqual(terminal["nodes"][0]["result"]["error"], "hardware_session_occupied")
        actuators = self.hal.get_hardware_snapshot().actuators
        self.assertEqual((actuators["media_state"], actuators["media_title"], actuators["projector_power"]), ("paused", "家庭录像", "on"))
        self.assertFalse(self.orch.cleanup.has_active_leases())

    def test_scheduled_playback_preserves_a_presentation_started_after_preparation(self) -> None:
        self.grant_scheduled_movie()
        start_playback = self.hal.media_set

        def present_before_playback(action, **kwargs):
            if action == "play":
                self.hal.presentation_set("open", title="家庭相册")
            return start_playback(action, **kwargs)

        with patch.object(self.hal, "media_set", side_effect=present_before_playback):
            result = self.propose_movie()
            self.assertEqual(result.get("outcome"), "ADMITTED", result)
            terminal = self.orch.wait_until_idle(expected_epoch=result["exec_result"]["epoch_id"], timeout=4)

        self.assertEqual(terminal["nodes"][0]["status"], "CANCELLED")
        actuators = self.hal.get_hardware_snapshot().actuators
        self.assertEqual((actuators["presentation_state"], actuators["presentation_title"]), ("open", "家庭相册"))
        self.assertEqual((actuators["media_state"], actuators["projector_power"]), ("stopped", "on"))
        self.assertFalse(self.orch.cleanup.has_active_leases())

    def test_cancel_retires_scheduled_projection_before_playback_commits(self) -> None:
        self.grant_scheduled_movie()
        projector_ready = Event()
        release_setup = Event()
        projector_set = self.hal.projector_set

        def hold_after_projector_commit(power, *args, **kwargs):
            receipt = projector_set(power, *args, **kwargs)
            if power == "on":
                projector_ready.set()
                if not release_setup.wait(3):
                    raise TimeoutError("Scheduled playback setup did not unblock")
            return receipt

        with patch.object(self.hal, "projector_set", side_effect=hold_after_projector_commit):
            result = self.propose_movie()
            self.assertEqual(result.get("outcome"), "ADMITTED", result)
            try:
                self.assertTrue(projector_ready.wait(2))
                cancelled = self.orch.handle_utterance(
                    "取消", async_mode=False, caller_role="user", caller_principal_id="resident",
                )
                self.assertTrue(cancelled["ok"], cancelled)
            finally:
                release_setup.set()
            self.orch.wait_until_idle(timeout=4)

        actuators = self.hal.get_hardware_snapshot().actuators
        self.assertEqual((actuators["head_pitch_deg"], actuators["projector_power"], actuators["media_state"]), (0, "off", "stopped"))
        self.assertFalse(self.orch.cleanup.has_active_leases())

    def test_legacy_flat_direction_is_not_reinterpreted_as_playback(self) -> None:
        legacy = self.store.upsert_autonomy_grant(
            "legacy_projector", "打开客厅投影", allowed_tools=["projector_control", "media_player"],
            allowed_actions=["on"], trigger_condition="movie_start", caller_role="user",
            caller_principal_id="resident",
        )
        self.assertTrue(legacy["ok"])
        context = {"hw_snap": {"actuators": {"media_state": "playing"}}}
        for tool, action, expected in (("projector_control", "on", True), ("media_player", "play", False)):
            with self.subTest(tool=tool):
                self.assertEqual(
                    self.store.is_tool_set_authorized_for_proactive_act(
                        [tool], action=action, owner_principal_id="resident", context=context,
                    )[0],
                    expected,
                )


class Round19ServiceResetReceiptTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        storage = tempfile.TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        path = Path(storage.name)
        engine = _StubEngine()
        engine.new_pvad_session = lambda: None
        self.addCleanup(engine.shutdown)
        with (
            patch.dict(os.environ, {
                "EMBODIED_API_TOKEN": "fixture-user",
                "EMBODIED_ADMIN_TOKEN": "fixture-admin",
                "EMBODIED_COOKIE_SECRET": "fixture-signing",
                "EMBODIED_ASYNC_MEMORY_DAEMON": "0",
                "CLOUD_OMNI_API_KEY": "",
                "DEEPSEEK_API_KEY": "",
            }),
            patch.object(server, "CloudPlannerClient", partial(server.CloudPlannerClient, config_path="")),
            patch.object(
                server, "DeepSeekFlashClient",
                partial(server.DeepSeekFlashClient, key_file=str(path / "no-provider-key")),
            ),
        ):
            self.hub = server.EmbodiedRuntimeHub(
                hal=MockRobotHAL(speed_scale=0.02),
                db_path=path / "memory.sqlite",
                auth_store_path=path / "fixture-auth.json",
            )
        self.hub.async_proactive.start = Mock()
        background_loops = patch.object(server.EmbodiedDuplexSession, "start_background_loops")
        background_loops.start()
        self.addCleanup(background_loops.stop)
        self.client = TestClient(TestServer(server.create_embodied_app(engine, self.hub)))
        self.addAsyncCleanup(self.client.close)
        await self.client.start_server()
        self.headers = {"X-API-Token": self.hub.auth.api_token}
        self.socket = await self.client.ws_connect("/ws?video=0", headers=self.headers)
        self.addAsyncCleanup(self.socket.close)
        self.ready = await self.socket.receive_json(timeout=2)
        self.assertEqual(self.ready["type"], "ready")
        self.session = self.hub.get_session_by_id(self.ready["session_id"])

    async def send_text(self, request_id: int, generation: int) -> None:
        await self.socket.send_json({
            "type": "text_utterance",
            "text": "你好",
            "request_id": request_id,
            "session_reset_gen": generation,
        })

    async def receive_type(self, message_type: str, *, request_id: int | None = None) -> dict:
        async def receive_matching_frame():
            while True:
                frame = await self.socket.receive_json()
                if frame["type"] == message_type and (request_id is None or frame.get("request_id") == request_id):
                    return frame
        return await asyncio.wait_for(receive_matching_frame(), timeout=3)

    async def reset_session(self):
        return await self.client.post(
            "/api/reset", headers=self.headers, json={"session_id": self.ready["session_id"]},
        )

    async def test_reset_time_and_stale_text_receive_scoped_errors(self) -> None:
        cleaning = asyncio.Event()
        finish_cleanup = asyncio.Event()

        async def wait_to_close_upstream() -> None:
            cleaning.set()
            await finish_cleanup.wait()

        old_generation = self.ready["session_reset_gen"]
        with patch.object(self.session, "close_upstream", side_effect=wait_to_close_upstream):
            resetting = asyncio.create_task(self.reset_session())
            try:
                await asyncio.wait_for(cleaning.wait(), timeout=2)
                await self.send_text(1, old_generation)
                refused = await self.receive_type("error", request_id=1)
                self.assertEqual(refused["error"], "reset_in_progress")
                self.assertNotIn("text", refused)
            finally:
                finish_cleanup.set()
                response = await resetting
        self.assertEqual(response.status, 200)
        reset_ack = await self.receive_type("reset_ack")
        session_generation = reset_ack["session_reset_gen"]
        self.assertGreater(session_generation, old_generation)

        await self.send_text(2, old_generation)
        refused = await self.receive_type("error", request_id=2)
        self.assertEqual(refused["error"], "reset_during_dispatch")
        self.assertEqual(refused["session_reset_gen"], session_generation)
        self.assertNotIn("text", refused)

        with patch.object(self.session, "_dispatch_from_5state", new=AsyncMock(return_value=None)) as dispatch:
            await self.send_text(3, session_generation)
            accepted = await self.receive_type("input_text", request_id=3)
            dispatch.assert_awaited_once()
        self.assertEqual(accepted["text"], "你好")
        self.assertEqual(accepted["session_reset_gen"], session_generation)

    async def test_reset_rejects_all_text_still_queued(self) -> None:
        classifying = asyncio.Event()
        release_classification = asyncio.Event()
        queued = asyncio.Event()
        old_generation = self.ready["session_reset_gen"]

        async def wait_for_gate_state() -> str:
            classifying.set()
            await release_classification.wait()
            return "无"

        with (
            patch.object(self.session, "_scoped_gate_task_state", side_effect=wait_for_gate_state),
            patch.object(self.session, "_dispatch_from_5state", new=AsyncMock(return_value=None)) as dispatch,
        ):
            await self.send_text(1, old_generation)
            try:
                await asyncio.wait_for(classifying.wait(), timeout=2)
                queue = self.session._text_queue
                put_nowait = queue.put_nowait

                def track_queued(item) -> None:
                    put_nowait(item)
                    if queue.qsize() == 2:
                        queued.set()

                with patch.object(queue, "put_nowait", side_effect=track_queued):
                    await self.send_text(2, old_generation)
                    await self.send_text(3, old_generation)
                    await asyncio.wait_for(queued.wait(), timeout=2)

                response = await self.reset_session()
                self.assertEqual(response.status, 200)
                for request_id in (2, 3):
                    refused = await self.receive_type("error", request_id=request_id)
                    self.assertEqual(refused["error"], "reset_during_dispatch")
                    self.assertNotIn("text", refused)
                self.assertEqual((await self.receive_type("reset_ack"))["session_reset_gen"], old_generation + 1)
                self.assertTrue(queue.empty())
            finally:
                release_classification.set()
            await asyncio.wait_for(queue.join(), timeout=2)
            dispatch.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
