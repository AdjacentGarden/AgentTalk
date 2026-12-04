"""Round-23 P0/P1 audit regressions."""
from __future__ import annotations

import asyncio
from itertools import count
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import WSCloseCode, WSMsgType
from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.async_proactive_agent import AsyncProactiveAgent
from embodied_skill_runtime.hal import HardwareSnapshot
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.proactive_agent import ProactiveController
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, ProactiveEvent, TaskFrame, WorldBlackboard, WorldGraphStore
from server import smart_duplex_embodied_server as server
from test_v10_r5_audit_fixes import _DummyEngine, _FakeWS
from test_v10_r16_audit_fixes import LEFT_FACE, RIGHT_FACE, face, push_frame


class Round23TypedAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.loop = asyncio.get_running_loop()
        self.engine = _DummyEngine(self.loop)
        self.addCleanup(self.engine.shutdown)
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hal = MockRobotHAL()
        hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, hardware)
        self.planner = Mock(return_value={"ok": True, "queued": True})
        self.sessions = {}
        self.hub = SimpleNamespace(
            instance_id="offline-instance", hal=self.hal, wg=self.store, bb=self.board, hw_bb=hardware,
            orch=SimpleNamespace(
                handle_utterance=self.planner, has_active_tasks=lambda: False,
                cleanup=SimpleNamespace(has_active_leases=lambda: False),
            ),
            auth=SimpleNamespace(
                COOKIE_NAME="offline_sid", _rev_db_enabled=False,
                authenticate_request_with_meta=lambda _request: ("resident", "admin", {}),
            ),
            current_gate_task_state=lambda *_args: "无",
            scope_pending_proposal=lambda *_args, **_kwargs: None,
            should_promote_c_to_k=lambda _text: (False, ""),
            _scope_response_for_caller=lambda value, *_args: value,
            state_after_utterance=lambda **_kwargs: {"snapshot_pending": True},
            async_proactive=SimpleNamespace(start=Mock()),
            get_session_by_id=self.sessions.get,
            register_session=lambda session: self.sessions.__setitem__(session.session_id, session),
            unregister_session=lambda session: self.sessions.pop(session.session_id, None),
            shutdown=Mock(),
        )
        background = patch.object(server.EmbodiedDuplexSession, "start_background_loops")
        background.start()
        self.addCleanup(background.stop)
        self.client = TestClient(TestServer(server.create_embodied_app(self.engine, self.hub)))
        self.addAsyncCleanup(self.client.close)
        await self.client.start_server()

    def _classify_after_generation_change(self, **_kwargs):
        self.hal.stop_motion()
        return "K", {"K": 1.0}, 0.0

    async def test_headless_http_preserves_the_admitted_stop_token(self):
        admitted = self.hal.get_chassis_stop_token()
        with patch.object(self.engine, "classify_gate_5state", side_effect=self._classify_after_generation_change):
            async with self.client.post("/api/utterance", json={"text": "打开客厅灯", "async_mode": False}) as response:
                self.assertEqual(response.status, 200)

        self.assertNotEqual(self.hal.get_chassis_stop_token(), admitted)
        self.assertEqual(self.planner.call_args.kwargs["expected_motion_stop_token"], admitted)

    async def test_bound_http_preserves_the_admitted_stop_token(self):
        admitted = self.hal.get_chassis_stop_token()
        dispatched = AsyncMock(return_value=None)

        async def dispatch(*args, **kwargs):
            return await dispatched(*args, **kwargs)

        async with self.client.ws_connect("/ws?video=0") as socket:
            ready = await socket.receive_json(timeout=1)
            session = self.sessions[ready["session_id"]]
            with (
                patch.object(self.engine, "classify_gate_5state", side_effect=self._classify_after_generation_change),
                patch.object(session, "_dispatch_from_5state", dispatch),
            ):
                async with self.client.post("/api/utterance", json={
                    "text": "打开客厅灯", "session_id": ready["session_id"],
                }) as response:
                    self.assertEqual(response.status, 200)

        self.assertNotEqual(self.hal.get_chassis_stop_token(), admitted)
        self.assertEqual(dispatched.await_args.kwargs["expected_motion_stop_token"], admitted)

    async def test_ws_command_keeps_its_ingress_token_while_waiting_for_the_worker(self):
        admitted = self.hal.get_chassis_stop_token()
        entered = asyncio.Event()
        release = threading.Event()

        def classify(**_kwargs):
            self.loop.call_soon_threadsafe(entered.set)
            if not release.wait(3):
                raise TimeoutError("Fixture did not release the classifier")
            return "K", {"K": 1.0}, 0.0

        async with self.client.ws_connect("/ws?video=0") as socket:
            ready = await socket.receive_json(timeout=1)
            session = self.sessions[ready["session_id"]]

            async def send(request_id):
                await socket.send_json({
                    "type": "text_utterance", "text": "打开客厅灯", "request_id": request_id,
                    "session_reset_gen": ready["session_reset_gen"],
                })

            async def wait_for_queued_item():
                while session._text_queue.qsize() == 0:
                    await asyncio.sleep(0.005)

            dispatched = AsyncMock(return_value=None)
            with (
                patch.object(self.engine, "classify_gate_5state", side_effect=classify),
                patch.object(session, "_dispatch_from_5state", dispatched),
            ):
                try:
                    await send(1)
                    await asyncio.wait_for(entered.wait(), 1)
                    await send(2)
                    await asyncio.wait_for(wait_for_queued_item(), 1)
                    self.hal.stop_motion()
                finally:
                    release.set()
                while (frame := await socket.receive_json(timeout=2)).get("request_id") != 2:
                    pass

        self.assertEqual(frame["type"], "input_text")
        self.assertEqual([call.kwargs["expected_motion_stop_token"] for call in dispatched.await_args_list], [admitted, admitted])

    async def test_http_rechecks_deterministic_rules_after_model_r_fallback(self):
        cases = (
            ("暂停一下", {"R": 0.90, "K": 0.08, "C": 0.02}, "R_IDLE_BARE_PAUSE_GUARD"),
            ("哎我钥匙放哪了", {"R": 0.90, "K": 0.02, "C": 0.08}, "R_SELFTALK_LOST_OBJ_GUARD"),
        )
        for text, scores, reason in cases:
            with self.subTest(text=text), patch.object(self.engine, "classify_gate_5state", return_value=("R", scores, 0.0)):
                async with self.client.post("/api/utterance", json={"text": text}) as response:
                    self.assertEqual(response.status, 200)
                    receipt = await response.json()
                    self.assertEqual(receipt["route"], "REJECTED_R")
                    self.assertEqual(receipt["reason"], reason)
        self.planner.assert_not_called()

    async def test_confirmed_proposal_preserves_the_listener_motion_token(self):
        controller = ProactiveController(self.store, self.board, self.hub.orch)
        self.assertIsNotNone(self.board.set_pending_proposal(
            proposal_id="fixture_proposal", summary="打开客厅灯", goal_text="打开客厅灯",
            owner_principal_id="resident",
        ))
        admitted = self.hal.get_chassis_stop_token()
        self.hal.stop_motion()
        receipt = controller.resolve_pending_proposal(
            True, proposal_id="fixture_proposal", caller_role="admin", caller_principal_id="resident",
            reply_text="好", expected_motion_stop_token=admitted,
        )
        self.assertTrue(receipt["ok"])
        self.assertEqual(self.planner.call_args.kwargs["expected_motion_stop_token"], admitted)

    async def test_camera_source_can_resume_after_pause_but_not_after_retirement(self):
        async with self.client.ws_connect("/ws?video=1") as socket:
            ready = await socket.receive_json(timeout=1)
            session = self.sessions[ready["session_id"]]
            original_gen = session._capture_camera_generation()

            async def transition(mode):
                await socket.send_json({
                    "type": f"camera_source_{mode}", "session_reset_gen": ready["session_reset_gen"],
                })

            async def wait_for_video(enabled):
                while session.video_enabled != enabled:
                    await asyncio.sleep(0.005)

            await transition("paused")
            await asyncio.wait_for(wait_for_video(False), 1)
            self.assertFalse(session._camera_generation_is_current(original_gen))
            await transition("resumed")
            await asyncio.wait_for(wait_for_video(True), 1)
            self.assertNotEqual(session._capture_camera_generation(), original_gen)
            self.assertFalse(session._camera_generation_is_current(original_gen))

            await transition("lost")
            await asyncio.wait_for(wait_for_video(False), 1)
            resume_checked = asyncio.Event()
            original_resume = session._resume_video_source

            def note_resume():
                original_resume()
                resume_checked.set()

            with patch.object(session, "_resume_video_source", side_effect=note_resume):
                await transition("resumed")
                await asyncio.wait_for(resume_checked.wait(), 1)
            self.assertFalse(session.video_enabled)


class Round23CommitBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hal = MockRobotHAL()
        hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, hardware)
        self.orchestrator = AsyncPreemptibleOrchestrator(
            self.hal, self.store, self.board, hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orchestrator.shutdown)
        self.retired = threading.Event()
        self.publish_goal = self.board.push_goal

    def _goals(self):
        return self.board.snapshot()["goal_stack"]

    def _retire_before_goal_write(self, *args, **kwargs):
        self.retired.set()
        return self.publish_goal(*args, **kwargs)

    def test_worker_clarification_checks_authority_at_publication(self):
        node = self.orchestrator._make_dag_node(
            {
                "id": "clarification", "tool": "suspend_goal_and_ask",
                "args": {"goal_description": "说明要查哪项资料", "spoken_reply": "请问要查哪项资料？"},
            },
            0, self.orchestrator.epoch_id, origin_session_id="fixture_session",
            abort_check=self.retired.is_set, caller_role="user", caller_principal_id="resident",
        )
        with patch.object(self.board, "push_goal", side_effect=self._retire_before_goal_write):
            result = self.orchestrator._execute_node_work(node)
        self.assertTrue(result["cancelled"])
        self.assertEqual(self._goals(), [])

    def test_react_clarification_refusal_does_not_publish_a_question(self):
        orchestrator = self.orchestrator
        with orchestrator._state_lock:
            epoch = orchestrator.epoch_id = 1
            orchestrator._epoch_abort_check = self.retired.is_set
            orchestrator._epoch_needs_observe = True
            orchestrator._epoch_reset_gen = self.board.get_reset_generation()
            orchestrator._finalizing_epoch = epoch
        with (
            patch.object(orchestrator.planner, "plan_react_next_step", return_value={"action": "ASK", "question": "请确认资料名称"}),
            patch.object(self.board, "push_goal", side_effect=self._retire_before_goal_write),
            patch.object(self.board, "emit_proactive") as emit,
        ):
            orchestrator._finalize_epoch_async_inner(epoch, [], [], [])
        emit.assert_not_called()
        self.assertEqual(self._goals(), [])
        self.assertEqual(orchestrator._retiring_session_epoch, epoch)

    def test_discovered_binding_preserves_switch_receipt_if_write_is_retired(self):
        self.assertTrue(self.store.delete_device_binding("light_study_01"))
        node = self.orchestrator._make_dag_node(
            {"id": "fixture_light", "tool": "ensure_room_light", "args": {"room_name": "书房", "desired_power": "on"}},
            0, self.orchestrator.epoch_id, origin_session_id="fixture_session", abort_check=self.retired.is_set,
        )
        session_ticket = Mock(return_value=lambda: None)
        self.orchestrator._admit_session_memory_write = session_ticket
        begin = self.store._begin_tx_if_needed_locked

        def retire_after_begin():
            begin()
            self.retired.set()

        with (
            patch.object(self.store, "_begin_tx_if_needed_locked", side_effect=retire_after_begin),
            patch.object(self.hal, "set_iot_device", return_value={"ok": True, "power": "on"}) as switch,
        ):
            receipt = self.orchestrator._execute_node_work(node)
        switch.assert_called_once()
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["power"], "on")
        self.assertIsNone(self.store.get_device_binding("light_study_01"))
        self.assertFalse(self.store._conn.in_transaction)
        session_ticket.assert_not_called()

    def test_device_binding_releases_the_session_ticket_after_commit(self):
        states = []

        def admit_session():
            states.append(self.store._conn.in_transaction)
            return lambda: states.append(self.store._conn.in_transaction)

        binding = self.store.upsert_device_binding(
            "fixture_light", "测试灯", "书房", "light", session_write_fence=admit_session,
        )
        self.assertEqual(binding["room_name"], "书房")
        self.assertEqual(states, [True, False])


class Round23SliceAConversationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.engine = _DummyEngine(self.loop)
        self.addCleanup(self.engine.shutdown)
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, hardware)
        self.hub = SimpleNamespace(
            instance_id="offline-r23",
            hal=MockRobotHAL(),
            wg=self.store,
            bb=self.board,
            hw_bb=hardware,
            orch=SimpleNamespace(
                epoch_id=0, has_active_tasks=Mock(return_value=True),
                cleanup=SimpleNamespace(has_active_leases=Mock(return_value=True)),
            ),
            auth=SimpleNamespace(
                COOKIE_NAME="fixture_session", _rev_db_enabled=False,
                authenticate_request_with_meta=lambda _request: ("resident", "user", {}),
            ),
            async_proactive=SimpleNamespace(start=Mock(), wake=Mock(), touch_user_activity=Mock()),
            current_gate_task_state=lambda *args: "无",
            register_session=Mock(),
            unregister_session=Mock(),
            scope_pending_proposal=Mock(return_value=None),
            enqueue_memory_event=Mock(),
            capability_summary_text=lambda: "",
            full_state_snapshot=lambda **_scope: {"hardware": {}, "dag": {}, "iot_devices": []},
            shutdown=Mock(),
        )
        self.session = server.EmbodiedDuplexSession(
            _FakeWS(), self.engine, self.hub, self.loop, principal_id="resident", video_enabled=True,
        )
        self.session._push_robot_state = AsyncMock()
        self.pcm = np.full(server.IN_RATE, 0.1, dtype=np.float32)

    async def asyncTearDown(self) -> None:
        self.session.closed = True
        tasks = (
            self.session._bg_tasks | self.session._turn_tasks
            | self.session._pending_tasks | self.session._cancel_tasks
        )
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.session.close_upstream()

    async def _check_camera_retirement_during_upload(self, *, typed: bool) -> None:
        entered = asyncio.Event()
        release = asyncio.Event()
        sent: list[str] = []
        upload_kind = "conversation.item.create" if typed else "input_audio_buffer.append"

        async def send(message):
            sent.append(message["type"])
            if message["type"] == upload_kind:
                entered.set()
                await release.wait()

        upstream = SimpleNamespace(closed=False, send_json=send, close=AsyncMock())
        session = self.session
        session.qwen_ws = upstream
        session._qwen_active_conn_gen = 1
        session.ensure_upstream = AsyncMock(return_value=1)
        image = "fixture-keyframe"
        camera_generation = session._capture_camera_generation()
        if typed:
            self.assertTrue(await session._start_text_turn(
                "Describe this scene", keyframes=[image], expected_camera_gen=camera_generation,
            ))
        else:
            await session._start_response_turn(
                self.pcm, "Describe this scene", [image], camera_generation=camera_generation,
            )
        task = session.current_turn.task
        try:
            await asyncio.wait_for(entered.wait(), 2)
            session._retire_video_source()
        finally:
            release.set()
            await asyncio.wait_for(task, 2)

        self.assertNotIn("input_image_buffer.append", sent)
        self.assertNotIn("response.create", sent)
        self.assertEqual(session._qwen_active_conn_gen, 0)
        upstream.close.assert_awaited_once()

    async def test_retired_camera_image_leaves_audio_turn_before_upstream_send(self) -> None:
        await self._check_camera_retirement_during_upload(typed=False)

    async def test_retired_camera_image_leaves_text_turn_before_upstream_send(self) -> None:
        await self._check_camera_retirement_during_upload(typed=True)

    async def test_retired_camera_sample_cannot_commit_voiceprint(self) -> None:
        person = self.store.upsert_person("Resident", [1.0], person_id="resident")
        entering = asyncio.Event()
        resume = threading.Event()
        update_voiceprint = self.store.update_person_voiceprint

        def wait_to_update(*args, **kwargs):
            self.loop.call_soon_threadsafe(entering.set)
            if not resume.wait(2):
                raise TimeoutError("Did not resume the pending voiceprint write")
            return update_voiceprint(*args, **kwargs)

        sample = (
            "enroll", {"person_id": person["person_id"]}, [1.0], 120.0, 0.04, -20.0,
            self.session.av_fusion._session_gen,
        )
        with patch.object(self.store, "update_person_voiceprint", side_effect=wait_to_update):
            write = asyncio.create_task(self.session._commit_deferred_fusion_writes(
                [sample], snap_bb_gen=0, snap_sess_gen=0, snap_forget_gen=0,
                expected_camera_gen=self.session._capture_camera_generation(),
            ))
            try:
                await asyncio.wait_for(entering.wait(), 2)
                self.session._retire_video_source()
            finally:
                resume.set()
                self.assertEqual(await asyncio.wait_for(write, 2), 0)
        self.assertEqual(self.store.get_person_acoustic_profile(person["person_id"])["voice_centroid_count"], 0)

    async def test_spoken_self_deletion_requires_current_speaker_identity(self) -> None:
        self.store.upsert_person("Resident", [1.0], person_id="resident")
        self.session._call_start_text_turn = AsyncMock(return_value=True)
        anonymous_speech = {
            "observed_speech": True, "speaker_ref": "", "registered_present": [],
            "vis": {"active_speaker": {"anon_id": "访客1", "registered": False}},
        }
        await self.session._dispatch_from_5state(
            "C", self.pcm, "忘掉我", [], speaker_snap=anonymous_speech,
        )
        self.assertEqual([p["person_id"] for p in self.store.list_persons()], ["resident"])
        self.assertIn("哪位成员", self.session._call_start_text_turn.await_args.args[0])

    def _publish_offer(self, proposal_id="fixture-offer") -> ProactiveEvent:
        pending = self.board.set_pending_proposal(
            proposal_id=proposal_id, summary="Check the light", goal_text="Check the light",
            session_id=self.session.session_id, owner_principal_id=self.session.principal_id,
            session_reset_gen=self.session.session_reset_gen,
        )
        self.assertIsNotNone(pending)
        return ProactiveEvent(
            seq=1, ts=time.time(), kind="PROACTIVE_SPEAK", text="Would you like a light check?",
            priority="P2", meta={"proposal_id": pending["proposal_id"]},
        )

    async def test_only_complete_current_announcement_playback_arms_offer(self) -> None:
        session = self.session
        event = self._publish_offer()
        self.assertTrue(session.on_proactive_event(event))
        await asyncio.wait_for(session._proactive_publication_task, 2)
        self.assertTrue(any(msg["type"] == "robot_event" for msg in session.ws.sent))
        self.assertEqual(session._capture_speech_fences().proposal_id, "")

        proposal_id = event.meta["proposal_id"]
        turn = session.current_turn = server.TurnPlayback(turn_id=1, proposal_id=proposal_id, last_sent_ack=2)
        session.ack_counter = 2
        session._record_playback_ack(1)
        self.assertEqual(session._capture_speech_fences().proposal_id, "")
        session._record_playback_ack(2)
        self.assertEqual(session._capture_speech_fences().proposal_id, "")

        turn.generating = False
        session._last_completed_turn_id = turn.turn_id
        session._record_proposal_playback(turn)
        self.assertEqual(session._capture_speech_fences().proposal_id, proposal_id)

    async def test_replaced_offer_cannot_be_armed_by_previous_playback(self) -> None:
        session = self.session
        proposal_id = self._publish_offer().meta["proposal_id"]
        turn = session.current_turn = server.TurnPlayback(
            turn_id=1, proposal_id=proposal_id, last_sent_ack=1, generating=False,
        )
        session._last_completed_turn_id = turn.turn_id
        session.ack_counter = 1
        self.board.clear_pending_proposal()
        self._publish_offer("replacement-offer")
        session._record_playback_ack(1)
        self.assertEqual(session._capture_speech_fences().proposal_id, "")

    async def test_explicit_voice_mute_preserves_active_task_and_emergency_turn(self) -> None:
        session = self.session
        alert = session.current_turn = server.TurnPlayback(turn_id=1, priority_tag="P0", allow_while_muted=True)
        with patch.object(self.engine, "classify_gate_5state", wraps=self.engine.classify_gate_5state) as classify:
            await session._evaluate_and_route(
                self.pcm, is_prefix_probe=False, ai_speaking=True, epoch=1, delta_t_s=0.0,
                pre_sv=("进入免打扰模式", ["Speech"], 0.95), target_turn_id=alert.turn_id,
            )
            classify.assert_not_called()
        self.assertTrue(session._is_voice_muted_now())
        self.assertIs(session.current_turn, alert)
        self.assertFalse(alert.cancel_event.is_set())

    async def test_explicit_websocket_mute_applies_while_shared_work_is_active(self) -> None:
        async with TestClient(TestServer(server.create_embodied_app(self.engine, self.hub))) as client:
            async with client.ws_connect("/ws?video=0") as socket:
                ready = await socket.receive_json(timeout=2)
                self.assertEqual(ready["type"], "ready")
                await socket.send_json({
                    "type": "text_utterance", "text": "进入免打扰模式", "request_id": 1,
                    "session_reset_gen": ready["session_reset_gen"],
                })
                while True:
                    frame = await socket.receive_json(timeout=2)
                    if frame.get("request_id") == 1:
                        self.assertEqual(frame["type"], "input_text")
                        break
                active, = self.engine.active_sessions
                self.assertTrue(active._is_voice_muted_now())


class Round23OrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hal = MockRobotHAL(speed_scale=0.04)
        hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, hardware)
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, self.store, self.board, hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def submit(self, utterance, *, async_mode=False, **kwargs):
        return self.orch.handle_utterance(
            utterance, async_mode=async_mode, wait_timeout=5,
            caller_role="user", caller_principal_id="resident", **kwargs,
        )

    def test_retired_fitness_session_commits_no_more_repetitions(self):
        retired = Event()
        run_fitness = self.hal.fitness_start

        def retire_after_first_rep(**kwargs):
            on_rep = kwargs["on_rep"]

            def on_first_rep(count, target, exercise):
                on_rep(count, target, exercise)
                if count == 1:
                    retired.set()

            return run_fitness(**{**kwargs, "on_rep": on_first_rep})

        with patch.object(self.hal, "fitness_start", side_effect=retire_after_first_rep):
            work = self.submit(
                "做俯卧撑5个", async_mode=True, session_id="fitness-session",
                origin_session_reset_gen=1, abort_check=retired.is_set,
            )
            final = self.orch.wait_until_idle(timeout=5, expected_epoch=work["epoch_id"])

        self.assertTrue(retired.is_set())
        self.assertEqual(final.get("dropped"), "session_reset", final)
        self.assertEqual(self.orch.epoch_id, work["epoch_id"])
        actuators = self.hal.get_hardware_snapshot().actuators
        self.assertEqual(actuators["fitness_count"], 1)
        self.assertEqual(actuators["fitness_state"], "idle")
        self.assertEqual(self.board.get_task_state(), "IDLE")
        self.assertFalse(self.orch.cleanup.has_active_leases())

    def _freeze_pending_relative_move(self):
        with self.orch._state_lock:
            self.orch._epoch_caller_role = "user"
            self.orch._epoch_caller_principal_id = "resident"
            node = self.orch._make_dag_node(
                {"id": "move", "tool": "move_delta", "args": {"forward_m": 0.3}},
                0, self.orch.epoch_id, register_runtime=False,
            )
            self.orch.nodes[node.id] = node
            self.orch.node_order = [node.id]
            self.orch.epoch_utterance = "前进30厘米"
            frame = self.orch._freeze_current_epoch_to_frame_locked("USER_PAUSE")
            self.orch.nodes.clear()
            self.orch.node_order.clear()
        self.assertIsNotNone(frame)
        # Exercise the persisted checkpoint shape as well as the in-memory capture.
        frame = TaskFrame.from_dict(frame.to_dict())
        self.assertIsNotNone(self.board.push_task_frame(frame))
        return frame

    def test_pending_relative_move_blocks_same_room_pose_drift(self):
        frame = self._freeze_pending_relative_move()
        initial_pose = self.hal.get_hardware_snapshot().mobility["pose"]
        self.assertEqual(
            frame.checkpoints["relative_motion_pose"],
            {axis: initial_pose[axis] for axis in ("x", "y", "yaw")},
        )
        for axis, value in (("x", 0.2), ("yaw", math.pi / 2)):
            with self.subTest(axis=axis):
                with self.hal._lock:
                    self.hal._mobility["pose"].update({"x": 0.0, "yaw": 0.0, axis: value})
                hw = self.hal.get_hardware_snapshot()
                self.assertEqual(hw.mobility["pose"]["known_room"], frame.origin_room)
                forced, _, _ = self.orch.synthesizer.evaluate_resume_hard_guard(frame, hw.to_dict(), [], [])
                self.assertEqual(forced, "DROP")
                with patch.object(self.hal, "move_delta") as move:
                    resumed = self.submit("继续")
                    move.assert_not_called()
                self.assertEqual(resumed.get("mode"), "RESUME_BLOCKED", resumed)
                self.assertEqual(frame.status, "SUSPENDED")

    def test_pending_relative_move_can_resume_at_verified_pose(self):
        self._freeze_pending_relative_move()
        resumed = self.submit("继续")
        self.assertEqual(resumed.get("mode"), "RESUME_TASK", resumed)
        [move] = resumed["final"]["nodes"]
        self.assertEqual(move["status"], "DONE", move)
        self.assertAlmostEqual(self.hal.get_hardware_snapshot().mobility["pose"]["x"], 0.3)

    def test_resume_frame_survives_a_stop_generation_change_at_commit(self):
        frame = self._freeze_pending_relative_move()
        admitted = self.hal.get_chassis_stop_token()
        begin = self.store._begin_tx_if_needed_locked

        def stop_after_begin():
            begin()
            self.hal.stop_motion()

        with (
            patch.object(self.store, "_begin_tx_if_needed_locked", side_effect=stop_after_begin),
            patch.object(self.hal, "move_delta") as move,
        ):
            response = self.orch._execute_resume_frame(
                frame, stop_token=admitted, caller_role="user", caller_principal_id="resident",
            )
        move.assert_not_called()
        self.assertEqual(response["error"], "stale_motion_stop_token")
        self.assertEqual(frame.status, "SUSPENDED")
        self.assertEqual(
            [saved.frame_id for saved in self.store.load_resumable_task_frames()],
            [frame.frame_id],
        )

    def test_older_relative_frame_without_pose_requires_fresh_instruction(self):
        frame = self._freeze_pending_relative_move()
        frame.checkpoints.pop("relative_motion_pose")
        with patch.object(self.hal, "move_delta") as move:
            resumed = self.submit("继续")
            move.assert_not_called()
        self.assertEqual(resumed.get("mode"), "RESUME_BLOCKED", resumed)
        self.assertEqual(frame.status, "SUSPENDED")

    def test_resume_prepares_projection_for_unfinished_presentation_open(self):
        frame = TaskFrame(
            frame_id="pending-presentation", original_utterance="打开会议PPT",
            pause_reason="USER_PAUSE", origin_room="客厅",
            checkpoints={"_caller": {"role": "user", "principal_id": "resident"}},
            nodes=[
                {"id": "head", "tool": "head_control", "status": "DONE", "args": {"pitch_deg": 26.0}},
                {"id": "projector", "tool": "projector_control", "status": "DONE",
                 "args": {"power": "on", "mode": "meeting"}, "depends_on": ["head"]},
                {"id": "deck", "tool": "presentation_control", "status": "PAUSED",
                 "args": {"action": "open", "title": "季度评审", "page": 3}, "depends_on": ["projector"]},
            ],
        )
        self.assertIsNotNone(self.board.push_task_frame(frame))

        resumed = self.submit("继续")
        self.assertEqual(resumed.get("mode"), "RESUME_TASK", resumed)
        nodes = resumed["final"]["nodes"]
        self.assertEqual([node["tool"] for node in nodes], ["head_control", "projector_control", "presentation_control"])
        self.assertEqual([node["status"] for node in nodes], ["DONE"] * 3)
        self.assertEqual(nodes[2]["depends_on"], [nodes[1]["id"]])
        state = self.hal.get_hardware_snapshot().actuators
        self.assertEqual(state["projector_mode"], "meeting")
        self.assertEqual(state["presentation_title"], "季度评审")
        self.assertEqual(state["presentation_page"], 3)

    def test_clarification_requires_a_successful_receipt_for_the_requested_action(self):
        light_goal = self.board.push_goal(
            "开卧室灯", target_room="卧室", target_action="iot_set_device",
            missing_slot="device", caller_role="user", caller_principal_id="resident",
        )
        planned = {"tool": "iot_set_device", "status": "PENDING", "args": {"room_name": "卧室"}}
        self.assertEqual(self.board.complete_goals_matching(
            "打开卧室灯", ["iot_set_device"], [planned], caller_role="user", caller_principal_id="resident",
        ), 0)
        self.assertEqual(light_goal.status, "SUSPENDED")
        with patch.object(self.hal, "set_iot_device", return_value={"ok": False, "error": "light unavailable"}):
            attempted = self.submit("去卧室，然后把卧室灯打开")
        receipts = {node["tool"]: node["status"] for node in attempted["final"]["nodes"]}
        self.assertEqual(receipts["navigate_to_room"], "DONE", attempted)
        self.assertEqual(receipts["iot_set_device"], "FAILED", attempted)
        self.assertEqual(light_goal.status, "SUSPENDED")

        confirmed = self.submit("打开卧室灯")
        self.assertEqual(confirmed["final"]["nodes"][0]["status"], "DONE", confirmed)
        self.assertEqual(light_goal.status, "COMPLETED")


class Round23MemoryPersistenceTests(unittest.TestCase):
    def test_pet_patch_accepts_empty_optional_fields_and_requires_evidence_for_new_values(self) -> None:
        for favorite_spots in ([], ["沙发"]):
            with self.subTest(favorite_spots=favorite_spots), WorldGraphStore(":memory:") as store:
                store.record_pet_sighting("豆豆", "客厅")
                event_id = store.enqueue_memory_event("dialogue_turn", {
                    "role": "user", "text": "豆豆是我的橘猫，爱吃鸡肉",
                    "caller_role": "user", "caller_principal_id": "resident",
                })
                model = Mock(configured=True)
                model.chat_json.return_value = (
                    {"patches": [{
                        "op": "UPSERT_PET", "source_event_id": event_id, "name": "豆豆",
                        "species": "猫", "breed": "橘猫", "appearance": "",
                        "favorite_spots": favorite_spots, "forbidden_zones": [],
                        "care_rules": {"food": "鸡肉"}, "is_explicit": True,
                    }]},
                    "", {"ok": True},
                )

                processor = AsyncMemoryProcessor(store, llm=model)
                result = processor.process_pending_batch()

                self.assertEqual(result["processed"], 1)
                pet = store.get_pet("豆豆")
                self.assertEqual(pet["favorite_spots"], [])
                if favorite_spots:
                    self.assertEqual(processor.stats["conflicts_detected"], 1)
                    self.assertEqual(pet["species"], "pet")
                    self.assertEqual(pet["care_rules"], {})
                else:
                    self.assertEqual(processor.stats["patches_applied"], 1)
                    self.assertEqual(pet["species"], "猫")
                    self.assertEqual(pet["care_rules"], {"food": "鸡肉"})

    def test_room_return_is_enqueued_and_persisted_within_the_debounce_window(self) -> None:
        with WorldGraphStore(":memory:") as store:
            person_id = store.upsert_person("样例住户", [1.0] + [0.0] * 7)["person_id"]
            hardware = HardwareStateBlackboard()
            blackboard = WorldBlackboard(store, hardware)
            agent = AsyncProactiveAgent(
                controller=ProactiveController(store, blackboard),
                hw_bb=hardware, bb=blackboard,
                context_provider=lambda: {
                    "has_sessions": True, "cam_on": True,
                    "visual_present": [person_id], "in_speech": True,
                },
                on_memory_event=store.enqueue_memory_event,
                memory_reset_generation_fn=store.get_reset_epoch_generation_fast,
            )
            processor = AsyncMemoryProcessor(store, use_llm=False)
            now = time.time()
            for offset, room in enumerate(("客厅", "书房", "客厅", "客厅")):
                observed_at = now + offset
                hardware.update_snapshot(HardwareSnapshot(
                    ts=observed_at, power={"battery_pct": 80}, mobility={"pose": {"known_room": room}},
                ))
                agent.run_single_tick(now_mono=100.0 + offset, now_wall=observed_at, poll_reminders=False)
                batch = processor.process_pending_batch()
                self.assertEqual(batch["processed"], 1 if offset < 3 else 0)
                profile = store.get_person_profile(person_id)
                self.assertEqual(profile["last_room"], room)
                self.assertEqual(profile["last_room_observed_at"], now + min(offset, 2))

    def test_keyword_forget_fences_pending_scene_preferences_across_store_connections(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite"
            now = time.time()
            with WorldGraphStore(database) as store:
                dialogue = {
                    "role": "user", "text": "默认在客厅白墙投影",
                    "caller_role": "user", "caller_principal_id": "resident",
                }
                store.enqueue_memory_event("dialogue_turn", dialogue, ts=now - 2)
                purge = store.forget_matching_memory_by_text(
                    "忘掉客厅白墙偏好", caller_role="user", caller_principal_id="resident",
                    forget_before_ts=now - 1,
                )
                self.assertEqual(purge["scene_prefs_deleted"], 0)

            with WorldGraphStore(database) as store:
                processor = AsyncMemoryProcessor(store, use_llm=False)
                batch = processor.process_pending_batch()
                self.assertEqual(batch["processed"], 1)
                self.assertEqual(store.get_scene_preferences("projection", owner_scope="resident"), {})

                store.enqueue_memory_event("dialogue_turn", dialogue, ts=now)
                batch = processor.process_pending_batch()
                self.assertEqual(batch["processed"], 1)
                preferences = store.get_scene_preferences("projection", owner_scope="resident")
                self.assertEqual(preferences["default_location"]["value"], "客厅白墙")

    def test_scene_keyword_cutoff_respects_owner_scene_and_last_session(self) -> None:
        with WorldGraphStore(":memory:") as store:
            now = time.time()
            store.forget_scene_preferences_matching(
                ["warm"], scenes=["lighting"], owner_scopes=["Resident:A"], forget_before_ts=now,
            )
            cases = [
                ("lighting", "Resident:A", "habit", "warm", "tombstoned"),
                ("lighting", "resident:a", "habit", "warm", None),
                ("projection", "Resident:A", "habit", "warm", None),
                ("lighting", "Resident:A", "habit", "bright", None),
                ("lighting", "Resident:A", "last_session", "warm", None),
            ]
            for scene, owner_scope, key, value, rejection in cases:
                with self.subTest(scene=scene, owner_scope=owner_scope, key=key, value=value):
                    result = store.upsert_scene_preference(
                        scene, key, value, owner_scope=owner_scope, event_ts=now - 1,
                    )
                    self.assertEqual(result.get("rejected"), rejection)
                    self.assertEqual(result["ok"], rejection is None)


class Round23ServiceRevocationTests(unittest.IsolatedAsyncioTestCase):
    async def test_unrelated_logout_refreshes_ready_and_keeps_fresh_receipts_cached(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {
            "EMBODIED_API_TOKEN": "fixture-user",
            "EMBODIED_ADMIN_TOKEN": "fixture-admin",
            "EMBODIED_COOKIE_SECRET": "fixture-signing",
        }):
            auth_path = Path(directory) / "credentials.json"
            revocations_path = Path(directory) / "revocations.sqlite"
            writer = server.EmbodiedAuthManager(auth_path, revocations_path)
            reader = server.EmbodiedAuthManager(auth_path, revocations_path)
            try:
                _, first_cookie = writer.issue_session_cookie(principal_id="first")
                _, second_cookie = writer.issue_session_cookie(principal_id="second")

                def session_for(cookie):
                    _, role, jti, expiry, version = reader.verify_session_cookie_with_meta(cookie)
                    session = object.__new__(server.EmbodiedDuplexSession)
                    session.closed = False
                    session.ws = SimpleNamespace(closed=False, send_json=AsyncMock())
                    session.ws_send_lock = asyncio.Lock()
                    session.hub = SimpleNamespace(
                        auth=reader, bb=SimpleNamespace(get_reset_generation=lambda: 2), instance_id="offline",
                    )
                    session.session_reset_gen = 1
                    session._reset_in_progress = False
                    session.auth_jti, session.auth_expires_at, session.auth_cred_version = jti, expiry, version
                    session.principal_role = role
                    session._schedule_auth_close = Mock()
                    return session

                first = session_for(first_cookie)
                second = session_for(second_cookie)
                self.assertTrue(writer.revoke_cookie(first_cookie))
                self.assertFalse(second.is_auth_valid())

                with patch.object(reader, "is_jti_active", wraps=reader.is_jti_active) as refresh:
                    self.assertTrue(await second.send_json({"type": "ready"}))
                    self.assertTrue(await second.send_json(
                        {"type": "input_text", "request_id": 1, "session_reset_gen": 1},
                        expected_session_epoch=(2, 1),
                    ))
                    refresh.assert_called_once()
                self.assertEqual([call.args[0]["type"] for call in second.ws.send_json.await_args_list],
                                 ["ready", "input_text"])
                second._schedule_auth_close.assert_not_called()
                self.assertFalse(await first.send_json({"type": "ready"}))
                first.ws.send_json.assert_not_awaited()
                first._schedule_auth_close.assert_called_once()
            finally:
                reader.close()
                writer.close()


class Round23ServiceTransportTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        with patch.dict(os.environ, {
            "EMBODIED_API_TOKEN": "fixture-user",
            "EMBODIED_ADMIN_TOKEN": "fixture-admin",
            "EMBODIED_COOKIE_SECRET": "fixture-signing",
        }):
            self.auth = server.EmbodiedAuthManager()
        self.addCleanup(self.auth.close)
        _, cookie = self.auth.issue_session_cookie(principal_id="resident", role="user")

        self.engine = SimpleNamespace(
            active_sessions=set(), cpu_exec=None, proactive_exec=None, fast_gpu_exec=None, vision_exec=None,
            new_pvad_session=lambda: None, voiceprint=None, qwen_model="offline", qwen_voice="offline",
            classify_gate_5state=Mock(return_value=("C", {"C": 1.0, "K": 0.0}, 1.0)),
        )
        hardware = HardwareStateBlackboard()
        board = WorldBlackboard(self.store, hardware)

        def reset_runtime(**_options):
            generation = board.begin_reset_barrier()
            board.finish_reset_runtime(generation)
            return {"ok": True}

        self.hub = SimpleNamespace(
            auth=self.auth, wg=self.store, bb=board, hw_bb=hardware, hal=MockRobotHAL(),
            orch=SimpleNamespace(
                reset_runtime=reset_runtime, has_active_tasks=lambda: False,
                cleanup=SimpleNamespace(has_active_leases=lambda: False),
            ),
            async_proactive=SimpleNamespace(start=Mock(), reset=Mock()),
            current_gate_task_state=lambda *_args: "无",
            instance_id="offline", next_state_version=count(1).__next__, refresh_health_cache=Mock(),
            register_session=Mock(), unregister_session=Mock(), shutdown=Mock(),
            _shared_reset_in_progress=False,
        )
        background = patch.object(server.EmbodiedDuplexSession, "start_background_loops")
        self.start_background = background.start()
        self.addCleanup(background.stop)
        self.client = TestClient(TestServer(server.create_embodied_app(self.engine, self.hub)))
        self.addAsyncCleanup(self.client.close)
        await self.client.start_server()
        self.headers = {"X-Admin-Token": self.auth.admin_token}
        self.socket_headers = {
            "Origin": str(self.client.make_url("/")).rstrip("/"),
            "Cookie": f"{self.auth.COOKIE_NAME}={cookie}",
        }

    async def _open_session(self, *, video=False):
        socket = await self.client.ws_connect(f"/ws?video={int(video)}", headers=self.socket_headers)
        self.addAsyncCleanup(socket.close)
        ready = await socket.receive_json(timeout=1)
        self.assertEqual(ready["type"], "ready")
        session = next(session for session in self.engine.active_sessions if session.session_id == ready["session_id"])
        return socket, ready, session

    @staticmethod
    async def _receive_type(socket, message_type):
        async def receive():
            while True:
                frame = await socket.receive_json()
                if frame["type"] == message_type:
                    return frame
        return await asyncio.wait_for(receive(), 2.0)

    @staticmethod
    async def _send_text(socket, generation):
        await socket.send_json({
            "type": "text_utterance", "request_id": 1, "text": "Fixture command",
            "session_reset_gen": generation,
        })

    async def test_typed_command_receipt_survives_an_authorization_refresh(self):
        socket, ready, session = await self._open_session()
        current_snapshot = threading.Event()
        current_snapshot.set()
        is_active = self.auth.is_jti_active
        is_active_cached = self.auth.is_jti_active_cached

        def refresh(*claims):
            current_snapshot.set()
            return is_active(*claims)

        async def dispatch(*_args, **_kwargs):
            current_snapshot.clear()
            return None

        with (
            patch.object(self.auth, "is_jti_active", side_effect=refresh) as lookup,
            patch.object(self.auth, "is_jti_active_cached", side_effect=lambda *claims: (
                current_snapshot.is_set() and is_active_cached(*claims)
            )),
            patch.object(session, "_dispatch_from_5state", side_effect=dispatch),
        ):
            await self._send_text(socket, ready["session_reset_gen"])
            receipt = await self._receive_type(socket, "input_text")
        self.assertEqual((receipt["request_id"], receipt["session_reset_gen"]), (1, ready["session_reset_gen"]))
        lookup.assert_called_once()

    async def test_failed_ready_closes_before_starting_the_call(self):
        with patch.object(server.EmbodiedDuplexSession, "send_json", return_value=False):
            async with self.client.ws_connect("/ws?video=0", headers=self.socket_headers) as socket:
                frame = await socket.receive(timeout=2)
                self.assertEqual((frame.type, frame.data), (WSMsgType.CLOSE, WSCloseCode.TRY_AGAIN_LATER))
        self.start_background.assert_not_called()

    async def test_shared_reset_ack_waits_for_all_calls_and_ordinary_admission(self):
        first_socket, first_ready, first = await self._open_session()
        second_socket, second_ready, second = await self._open_session()
        first_finished = asyncio.Event()
        second_cleaning = asyncio.Event()
        release_second = asyncio.Event()
        finish_first = first.finish_session_reset
        close_second = second.close_upstream
        first_acks = []
        send_first = first.send_json

        async def finish_first_cleanup(*args, **kwargs):
            outcome = await finish_first(*args, **kwargs)
            first_finished.set()
            return outcome

        async def drain_second():
            second_cleaning.set()
            await release_second.wait()
            await close_second()

        async def record_first(frame, **kwargs):
            if frame["type"] == "reset_ack":
                first_acks.append(self.hub._shared_reset_in_progress)
            return await send_first(frame, **kwargs)

        with (
            patch.object(first, "finish_session_reset", side_effect=finish_first_cleanup),
            patch.object(first, "send_json", side_effect=record_first),
            patch.object(second, "close_upstream", side_effect=drain_second),
            patch.object(first, "_dispatch_from_5state", return_value=None) as dispatch,
        ):
            reset = asyncio.create_task(self.client.post(
                "/api/reset", headers=self.headers, json={"scope": "shared", "reset_op_id": "shared-fixture"},
            ))
            try:
                await asyncio.wait_for(asyncio.gather(first_finished.wait(), second_cleaning.wait()), 2.0)
                self.assertTrue(self.hub._shared_reset_in_progress)
                self.assertEqual(first_acks, [])
                self.assertFalse(first._admit_media_generation(first.session_reset_gen))
            finally:
                release_second.set()
                response = await asyncio.wait_for(reset, 2.0)
            first_ack = await self._receive_type(first_socket, "reset_ack")
            await self._send_text(first_socket, first_ack["session_reset_gen"])
            receipt = await self._receive_type(first_socket, "input_text")
            second_ack = await self._receive_type(second_socket, "reset_ack")

        self.assertEqual(response.status, 200)
        result = await response.json()
        self.assertEqual(first_acks, [False])
        for ready, ack in ((first_ready, first_ack), (second_ready, second_ack)):
            self.assertTrue(ack["ok"])
            self.assertEqual(ack["reset_op_id"], "shared-fixture")
            self.assertEqual(ack["session_id"], ready["session_id"])
            self.assertEqual(ack["session_reset_gen"], ready["session_reset_gen"] + 1)
            self.assertEqual(ack["reset_generation"], result["reset_generation"])
        self.assertEqual(receipt["session_reset_gen"], first_ack["session_reset_gen"])
        dispatch.assert_awaited_once()

    async def test_reset_receipt_survives_acknowledgment_transport_failure(self):
        _, ready, session = await self._open_session()
        with patch.object(session, "send_json", side_effect=ConnectionError("fixture transport closed")):
            response = await self.client.post(
                "/api/reset", headers=self.headers, json={"scope": "shared", "reset_op_id": "detached-receipt"},
            )
            payload = await response.json()
        self.assertEqual(response.status, 200)
        self.assertTrue(payload["shared_runtime_reset"])
        self.assertEqual(payload["reset_op_id"], "detached-receipt")
        self.assertEqual(session.session_reset_gen, ready["session_reset_gen"] + 1)
        self.assertFalse(self.hub._shared_reset_in_progress)

    async def test_live_enrollment_keeps_the_public_administrator_name_conflict(self):
        _, ready, session = await self._open_session(video=True)
        existing = self.store.upsert_person("Fixture resident", LEFT_FACE)
        push_frame(session.visual_tracker, time.monotonic(), face(455, RIGHT_FACE))

        response = await self.client.post(
            "/api/persons/register", headers=self.headers,
            json={"name": "Fixture resident", "side_hint": "右", "use_live_view": True,
                  "session_id": ready["session_id"]},
        )
        payload = await response.json()
        self.assertEqual(response.status, 409)
        self.assertEqual(payload["code"], "person_name_conflict")
        self.assertTrue(payload["name_collision"])
        self.assertIn("请区分姓名", payload["error"])
        self.assertNotIn("conflict_person_id", payload)
        self.assertEqual([person["person_id"] for person in self.store.list_persons()], [existing["person_id"]])
        user_result = session.visual_tracker.bind_person_from_live_view(
            "Fixture resident", side_hint="右", caller_role="user", caller_principal_id="resident",
        )
        self.assertEqual(user_result, {"ok": False, "error": "person_owned_by_other"})


if __name__ == "__main__":
    unittest.main()
