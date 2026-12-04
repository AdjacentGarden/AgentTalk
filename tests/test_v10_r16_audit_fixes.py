"""Round 16 safety and reliability audit regressions."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from itertools import count
import json
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import WSCloseCode, WSMsgType, WSServerHandshakeError, web
from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.async_proactive_agent import AsyncProactiveAgent
from embodied_skill_runtime.intent_router import IntentRouter
from embodied_skill_runtime.llm_client import CloudPlannerClient
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.proactive_agent import ProactiveController
from embodied_skill_runtime.reactive_planner import ReactivePlanner
from embodied_skill_runtime.safety_kernel import SafetyKernel
from embodied_skill_runtime.skill_registry import SkillRouter
from embodied_skill_runtime.visual_perception_v2 import SessionVisualTrackerV2
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, TaskFrame, WorldBlackboard, WorldGraphStore
from scripts import https_proxy_18428 as proxy
from server import smart_duplex_embodied_server as server


class Round16ChassisIntentTests(unittest.TestCase):
    def test_device_location_and_remembered_stops_leave_motion_to_the_task_owner(self):
        snapshot = {"mobility": {"motion_mode": "NAV"}}
        for text in ("顺便把就这儿的灯打开", "把停下来的位置记住", "询问之前为什么停下"):
            with self.subTest(text=text):
                decision = IntentRouter.route(text, snapshot, True, gate_label="K")
                self.assertNotEqual(decision.reflex_action, "STOP_CHASSIS")

    def test_explicit_stop_compound_and_scoped_pause_keep_separate_routes(self):
        snapshot = {"mobility": {"motion_mode": "NAV"}}
        for text, route, action in (
            ("理想同学，停下！", "S_MOTION_REFLEX", "STOP_CHASSIS"),
            ("你先停下", "S_MOTION_REFLEX", "STOP_CHASSIS"),
            ("请停下，然后改去书房", "EMBODIED_SKILL_DAG", "STOP_CHASSIS"),
            ("停一下帮我开灯", "EMBODIED_SKILL_DAG", "STOP_CHASSIS"),
            ("先停一下，我接个电话", "S_MOTION_REFLEX", "PAUSE_CHASSIS"),
        ):
            with self.subTest(text=text):
                decision = IntentRouter.route(text, snapshot, True, gate_label="K")
                self.assertEqual((decision.route, decision.reflex_action), (route, action))

    def test_urgency_modifier_does_not_turn_a_stop_into_acceleration(self):
        snapshot = {"mobility": {"motion_mode": "FOLLOW"}}
        for text in ("快点停下", "你快一点刹车"):
            with self.subTest(text=text):
                decision = IntentRouter.route(text, snapshot, True, gate_label="K")
                self.assertEqual(decision.reflex_action, "STOP_CHASSIS")
        self.assertIsNone(IntentRouter.route("快点把电影停了", snapshot, True, gate_label="K").reflex_action)
        self.assertEqual(IntentRouter.route("快点", snapshot, True).reflex_action, "SPEED_UP")
        self.assertEqual(IntentRouter.route("慢点", snapshot, True).reflex_action, "SLOW_DOWN")


class Round16BrakeAdmissionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, self.hardware)
        self.hal = MockRobotHAL()
        self.orchestrator = AsyncPreemptibleOrchestrator(self.hal, self.store, self.board, self.hardware, None)
        self.addCleanup(self.orchestrator.shutdown)
        self.generation = self.board.get_reset_generation()

    async def test_rejected_brake_leaves_another_current_request_free_to_brake(self):
        self.assertTrue(self.hal.start_follow()["ok"])
        stop_token = self.hal.get_chassis_stop_token()
        release_worker = threading.Event()
        admission_closed = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            occupied = executor.submit(release_worker.wait, 3)
            engine = SimpleNamespace(emergency_exec=executor)
            first = asyncio.create_task(server._run_emergency_brake(
                engine, self.orchestrator, self.generation, caller_role="user", caller_principal_id="first",
                abort_check=admission_closed.is_set,
            ))
            await asyncio.sleep(0)
            second = asyncio.create_task(server._run_emergency_brake(
                engine, self.orchestrator, self.generation, caller_role="user", caller_principal_id="second",
            ))
            await asyncio.sleep(0)
            self.assertFalse(occupied.done())
            admission_closed.set()
            release_worker.set()
            rejected, accepted = await asyncio.wait_for(asyncio.gather(first, second), timeout=2)

        self.assertEqual(rejected["dropped"], "reflex_admission_aborted")
        self.assertTrue(accepted["ok"])
        self.assertEqual(self.hal.get_chassis_stop_token(), stop_token + 1)
        self.assertFalse(self.hal.is_moving())

    async def test_http_stop_refusal_does_not_mutate_or_return_runtime_state(self):
        self.assertTrue(self.hal.start_follow()["ok"])
        stop_token = self.hal.get_chassis_stop_token()
        engine = SimpleNamespace(cpu_exec=None, emergency_exec=None)
        hub = SimpleNamespace(
            hal=self.hal, hw_bb=self.hardware, bb=self.board, orch=self.orchestrator,
            auth=SimpleNamespace(
                is_jti_active_cached=Mock(return_value=False),
                is_jti_active=Mock(return_value=False),
            ),
            state_after_utterance=Mock(),
        )
        app = server.create_embodied_app(engine, hub)
        handler = next(
            route.handler for route in app.router.routes()
            if route.method == "POST" and route.resource.canonical == "/api/utterance"
        )

        class Request(dict):
            method = "POST"

            async def json(self):
                return {"text": "停下"}

        request = Request(
            auth_jti="fixture", auth_expires_at=1.0, auth_cred_version="fixture",
            auth_role="user", principal_id="resident",
        )
        response = await app.middlewares[1](request, handler)
        self.assertEqual(response.status, 401)
        self.assertEqual(json.loads(response.text)["error"], "authentication_expired")
        self.assertEqual(self.hal.get_chassis_stop_token(), stop_token)
        self.assertTrue(self.hal.is_moving())
        hub.state_after_utterance.assert_not_called()

    async def test_chassis_brake_preserves_the_active_epoch_and_independent_recording(self):
        epoch = self.orchestrator.epoch_id
        motion = self.hal.start_follow(epoch_id=epoch, stop_token=self.hal.get_chassis_stop_token())
        self.assertTrue(motion["ok"])
        self.orchestrator.cleanup.acquire(
            epoch, "following", caller_role="user", caller_principal_id="member",
            lease_token=motion["follow_token"],
        )
        fitness_token = self.hal.get_fitness_cancel_token()
        recording_started = threading.Event()

        def record():
            recording_started.set()
            return self.hal.camera_record("front", duration_s=3.0, epoch_id=epoch)

        recording = asyncio.create_task(asyncio.to_thread(record))
        self.assertTrue(await asyncio.to_thread(recording_started.wait, 1.0))
        with self.orchestrator._state_lock:
            brake = asyncio.create_task(asyncio.to_thread(
                self.orchestrator.handle_reflex_signal, "STOP_CHASSIS",
                expected_reset_gen=self.generation, caller_role="user", caller_principal_id="other",
            ))
            for _ in range(100):
                if not self.hal.is_moving():
                    break
                await asyncio.sleep(0.005)
            self.assertFalse(self.hal.is_moving(), "the HAL brake must not wait for DAG bookkeeping")
        self.assertTrue((await asyncio.wait_for(brake, 2.0))["ok"])
        self.assertTrue((await asyncio.wait_for(recording, 3.0))["ok"])
        self.assertEqual(self.orchestrator.epoch_id, epoch)
        self.assertEqual(self.hal.current_epoch(), epoch)
        self.assertEqual(self.hal.get_fitness_cancel_token(), fitness_token)
        self.assertIsNone(self.orchestrator.cleanup.get_lease_instance("following"))
        self.assertFalse(self.hal.start_follow(epoch_id=epoch, stop_token=motion["stop_token"])["ok"])

    async def test_a_new_motion_receives_a_second_brake_while_old_bookkeeping_waits(self):
        release_control = threading.Event()
        epoch = self.orchestrator.epoch_id
        token = self.hal.get_chassis_stop_token()
        self.assertTrue(self.hal.start_follow(epoch_id=epoch, stop_token=token)["ok"])

        async def wait_for_token(expected):
            for _ in range(120):
                if self.hal.get_chassis_stop_token() == expected:
                    return
                await asyncio.sleep(0.005)
            self.fail(f"HAL did not apply brake generation {expected}")

        with ThreadPoolExecutor(max_workers=1) as control, ThreadPoolExecutor(max_workers=1) as emergency:
            control.submit(release_control.wait, 3)
            engine = SimpleNamespace(control_exec=control, emergency_exec=emergency)
            first = asyncio.create_task(server._run_emergency_brake(
                engine, self.orchestrator, self.generation, caller_role="user", caller_principal_id="first",
            ))
            try:
                await wait_for_token(token + 1)
                self.assertFalse(first.done())
                self.assertTrue(self.hal.start_follow(epoch_id=epoch, stop_token=token + 1)["ok"])
                second = asyncio.create_task(server._run_emergency_brake(
                    engine, self.orchestrator, self.generation, caller_role="user", caller_principal_id="second",
                ))
                await wait_for_token(token + 2)
                self.assertFalse(first.done())
                self.assertFalse(self.hal.is_moving())
            finally:
                release_control.set()
            replies = await asyncio.wait_for(asyncio.gather(first, second), 2)
            self.assertEqual([reply["hal"]["stop_token"] for reply in replies], [token + 1, token + 2])

    async def test_brake_retires_the_older_follow_lease_during_replacement(self):
        epoch = self.orchestrator.epoch_id
        token = self.hal.get_chassis_stop_token()
        old = self.hal.start_follow(epoch_id=epoch, stop_token=token)
        self.orchestrator.cleanup.acquire(epoch, "following", lease_token=old["follow_token"])
        new = self.hal.start_follow(epoch_id=epoch, stop_token=token)
        self.assertGreater(new["follow_token"], old["follow_token"])
        self.assertTrue(self.orchestrator.handle_reflex_signal("STOP_CHASSIS")["ok"])
        self.assertIsNone(self.orchestrator.cleanup.get_lease_instance("following"))


class Round16RuntimeReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hal = MockRobotHAL()
        self.hardware = HardwareStateBlackboard()
        self.hardware.update_snapshot(self.hal.get_hardware_snapshot())
        self.board = WorldBlackboard(self.store, self.hardware)

    def test_presence_debounce_is_bounded_and_expires_with_no_sessions(self):
        context = {
            "has_sessions": True, "cam_on": True, "in_speech": True,
            "visual_present": ["resident-one", "resident-two", "resident-three"],
        }
        on_memory_event = Mock()
        controller = ProactiveController(self.store, self.board)
        agent = AsyncProactiveAgent(
            controller=controller, hw_bb=self.hardware, bb=self.board,
            context_provider=lambda: context, on_memory_event=on_memory_event,
            memory_reset_generation_fn=lambda: 7,
        )
        with patch("embodied_skill_runtime.async_proactive_agent.MAX_SIGHTING_DEBOUNCE_KEYS", 2):
            agent.run_single_tick(now_mono=100.0, now_wall=10_000.0)
            self.assertEqual(on_memory_event.call_count, 3)
            self.assertEqual(list(agent._last_seen_event_by_key), [(7, "resident-two", "客厅"), (7, "resident-three", "客厅")])
            context["visual_present"] = ["resident-three"]
            agent.run_single_tick(now_mono=105.0, now_wall=10_005.0)
            self.assertEqual(on_memory_event.call_count, 3)
            context["has_sessions"] = False
            agent.run_single_tick(now_mono=121.0, now_wall=10_021.0)
            self.assertEqual(agent._last_seen_event_by_key, {})

    def test_offline_planner_and_plan_gate_respect_declined_photo(self):
        planner = ReactivePlanner(None, self.board, self.store, SkillRouter())
        hardware = self.hal.get_hardware_snapshot().to_dict()
        iot = self.hal.list_iot_devices()
        request = "做一次硬件自检，顺便别给我拍照"
        _, tasks, _, _, _ = planner.offline_fallback_plan(request, iot, hardware)
        self.assertEqual([task["tool"] for task in tasks], ["run_hardware_self_check"])

        candidates = [
            {"id": "self-check", "tool": "run_hardware_self_check", "args": {}},
            {"id": "photo", "tool": "camera_capture", "args": {"camera": "front"}},
        ]
        accepted, rejected, _, blocked_ids = SafetyKernel.filter_plan_nodes(request, candidates, [], iot, hw_snap=hardware)
        self.assertEqual([task["id"] for task in accepted], ["self-check"])
        self.assertEqual(blocked_ids, {"photo"})
        self.assertEqual(len(rejected), 1)

        _, tasks, _, _, _ = planner.offline_fallback_plan("请用后摄拍张照片", iot, hardware)
        self.assertEqual([(task["tool"], task["args"]) for task in tasks], [("camera_capture", {"camera": "back"})])


LEFT_FACE = [1.0] + [0.0] * 7
RIGHT_FACE = [0.0, 1.0] + [0.0] * 6


def face(x, embedding, mouth=0.10):
    return {
        "bbox": [x, 40, x + 80, 140],
        "score": 0.95,
        "vis_tier": "HIGH",
        "pose": "正视",
        "inner_mar": mouth,
        "outer_mar": mouth + 0.05,
        "embedding": embedding,
    }


def push_frame(tracker, stamp, *faces):
    tracker.push_frame(stamp, "", {"img_w": 640, "n_faces": len(faces), "faces": list(faces)})


class Round16CurrentFaceTests(unittest.TestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.tracker = SessionVisualTrackerV2(wg=self.store)
        self.resident = self.store.upsert_person("原姓名", LEFT_FACE)
        self.now = time.monotonic()

    def test_enrollment_requires_target_in_latest_vision_frame(self):
        push_frame(self.tracker, self.now - 0.5, face(60, LEFT_FACE))
        push_frame(self.tracker, self.now - 0.3)
        self.assertEqual(
            self.tracker.bind_person_from_live_view("新姓名")["reason"],
            "no_face_in_latest_frame",
        )

        push_frame(self.tracker, self.now - 0.1, face(455, RIGHT_FACE))
        self.assertEqual(
            self.tracker.bind_person_from_live_view("新姓名", side_hint="左")["error"],
            "side_target_not_found:左",
        )
        right_result = self.tracker.bind_person_from_live_view("右侧成员", side_hint="右")
        self.assertTrue(right_result["ok"])
        self.assertNotEqual(right_result["person"]["person_id"], self.resident["person_id"])
        self.assertEqual({p["display_name"] for p in self.store.list_persons()}, {"原姓名", "右侧成员"})

    def test_enrollment_requires_embedding_from_latest_detection(self):
        push_frame(self.tracker, self.now - 0.2, face(60, LEFT_FACE))
        push_frame(self.tracker, self.now - 0.1, face(60, None))
        result = self.tracker.bind_person_from_live_view("新姓名")
        self.assertEqual(result["error"], "no_face_embedding_available")
        self.assertEqual([p["display_name"] for p in self.store.list_persons()], ["原姓名"])

    def bind_as_frame_advances(self, *next_faces):
        push_frame(self.tracker, self.now - 0.2, face(60, LEFT_FACE))
        save = self.store.upsert_person

        def advance_view(*args, **kwargs):
            push_frame(self.tracker, self.now, *next_faces)
            return save(*args, **kwargs)

        with patch.object(self.store, "upsert_person", side_effect=advance_view):
            return self.tracker.bind_person_from_live_view("新姓名", side_hint="左")

    def test_enrollment_accepts_the_same_target_in_a_newer_frame(self):
        result = self.bind_as_frame_advances(face(85, LEFT_FACE), face(455, RIGHT_FACE))
        self.assertTrue(result["ok"])
        self.assertEqual(result["person"]["person_id"], self.resident["person_id"])
        self.assertEqual([p["display_name"] for p in self.store.list_persons()], ["新姓名"])

    def test_enrollment_rejects_an_unverified_newer_frame_at_sqlite_admission(self):
        scenarios = {
            "empty": [],
            "different person": [face(60, RIGHT_FACE)],
            "no current embedding": [face(60, None)],
            "duplicate match": [face(60, LEFT_FACE), face(455, LEFT_FACE)],
            "changed side": [face(455, LEFT_FACE)],
        }
        for scenario, latest_faces in scenarios.items():
            with self.subTest(scenario=scenario):
                self.tracker.reset_session()
                result = self.bind_as_frame_advances(*latest_faces)
                self.assertFalse(result["ok"])
                self.assertEqual(result["reason"], "view_changed")
                self.assertEqual([p["display_name"] for p in self.store.list_persons()], ["原姓名"])

    def test_speaker_evidence_must_match_the_current_target(self):
        push_frame(self.tracker, self.now - 0.1, face(455, RIGHT_FACE))
        result = self.tracker.bind_person_from_live_view("新姓名", required_embedding=LEFT_FACE)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "pending_identity_target_mismatch")
        self.assertEqual([p["display_name"] for p in self.store.list_persons()], ["原姓名"])


class OfflineSocket:
    def __init__(self):
        self.closed = False
        self.incoming = asyncio.Queue()
        self.ready = asyncio.Event()
        self.sent = []

    async def prepare(self, _request):
        pass

    async def send_json(self, frame):
        self.sent.append(frame)
        if frame["type"] == "ready":
            self.ready.set()

    async def close(self, **_kwargs):
        self.closed = True

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.incoming.get()

    def type_utterance(self, text, request_id=None):
        self.incoming.put_nowait(SimpleNamespace(
            type=WSMsgType.TEXT,
            data=json.dumps({"type": "text_utterance", "text": text, "request_id": request_id}),
        ))


class Round16DuplexSessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.socket = OfflineSocket()
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        hardware = HardwareStateBlackboard()
        self.hub = SimpleNamespace(
            instance_id="offline",
            hal=SimpleNamespace(backend_name="offline"),
            wg=self.store,
            hw_bb=hardware,
            bb=WorldBlackboard(self.store, hardware),
            orch=SimpleNamespace(
                has_active_tasks=lambda: False,
                cleanup=SimpleNamespace(has_active_leases=lambda: False),
            ),
            async_proactive=SimpleNamespace(touch_user_activity=Mock()),
            enqueue_memory_event=Mock(),
            register_session=Mock(),
            unregister_session=Mock(),
            current_gate_task_state=lambda *_: "无",
            should_promote_c_to_k=lambda _text: (False, ""),
        )
        self.engine = SimpleNamespace(
            active_sessions=set(),
            cpu_exec=None,
            fast_gpu_exec=None,
            vision_exec=None,
            voiceprint=None,
            qwen_model="offline",
            qwen_voice="offline",
            new_pvad_session=lambda: None,
            classify_gate_5state=lambda **_kwargs: ("C", {"C": 1.0, "K": 0.0}, 0.0),
        )
        self.session = server.EmbodiedDuplexSession(
            self.socket, self.engine, self.hub, asyncio.get_running_loop(), principal_id="resident",
        )
        self.session.start_background_loops = Mock()
        self.session._push_robot_state = AsyncMock()

    @asynccontextmanager
    async def connected(self):
        app = server.create_embodied_app(self.engine, self.hub)
        handler = next(
            route.handler for route in app.router.routes()
            if route.method == "GET" and route.resource.canonical == "/ws"
        )
        request = SimpleNamespace(query={}, get=lambda _key: None)
        with (
            patch.object(server.web, "WebSocketResponse", return_value=self.socket),
            patch.object(server, "EmbodiedDuplexSession", return_value=self.session),
        ):
            served = asyncio.create_task(handler(request))
            try:
                await asyncio.wait_for(self.socket.ready.wait(), 2.0)
                yield
            finally:
                self.socket.incoming.put_nowait(SimpleNamespace(type=WSMsgType.CLOSE))
                await asyncio.wait_for(served, 2.0)

    def prepare_recognized_speaker(self):
        self.session.video_enabled = True
        profile = self.store.upsert_person(
            "已注册成员", LEFT_FACE, caller_role="user", caller_principal_id="resident",
        )
        self.store.set_person_forget_listener(self.session.invalidate_person_cache)
        now = time.monotonic()
        for i, mouth in enumerate((0.04, 0.17, 0.05, 0.18)):
            push_frame(self.session.visual_tracker, now - 0.6 + i * 0.15, face(60, LEFT_FACE, mouth))
        return profile

    async def test_queued_typed_diagnostic_uses_the_captured_forget_generation(self):
        profile = self.prepare_recognized_speaker()
        diagnostic_started = asyncio.Event()
        emit_diagnostic = self.session._emit_gate_debug

        async def observe(decision, label, message, meta):
            self.assertEqual(meta["vision"]["active_speaker"]["person_id"], profile["person_id"])
            diagnostic_started.set()
            await emit_diagnostic(decision, label, message, meta)

        async with self.connected():
            with patch.object(self.session, "_emit_gate_debug", side_effect=observe):
                async with self.session.ws_send_lock:
                    self.socket.type_utterance("你好")
                    await asyncio.wait_for(diagnostic_started.wait(), 2.0)
                    self.assertTrue(await asyncio.to_thread(self.store.forget_person, profile["person_id"]))
                await asyncio.wait_for(self.session._text_queue.join(), 2.0)
            self.assertFalse(any(frame["type"] == "gate_debug" for frame in self.socket.sent))

    async def test_queued_voice_diagnostic_uses_the_captured_forget_generation(self):
        profile = self.prepare_recognized_speaker()
        diagnostic_started = asyncio.Event()
        emit_diagnostic = self.session._emit_gate_debug

        async def observe(decision, label, message, meta):
            self.assertEqual(meta["vision"]["active_speaker"]["person_id"], profile["person_id"])
            diagnostic_started.set()
            await emit_diagnostic(decision, label, message, meta)

        with (
            patch.object(self.session, "_emit_gate_debug", side_effect=observe),
            patch.object(self.session, "_call_dispatch_from_5state", new_callable=AsyncMock),
        ):
            async with self.session.ws_send_lock:
                voice = asyncio.create_task(self.session._evaluate_and_route(
                    np.full(8000, 0.125, dtype=np.float32),
                    is_prefix_probe=False, ai_speaking=False, epoch=1, delta_t_s=None,
                    pre_sv=("你好", ["Speech"], 0.95),
                ))
                await asyncio.wait_for(diagnostic_started.wait(), 2.0)
                self.assertTrue(await asyncio.to_thread(self.store.forget_person, profile["person_id"]))
            await asyncio.wait_for(voice, 2.0)
        self.assertFalse(any(frame["type"] == "gate_debug" for frame in self.socket.sent))

    async def test_typed_command_survives_a_normal_playback_change(self):
        await self.check_typed_command_during_playback("P1")

    async def test_typed_command_gets_explicit_retry_during_emergency_playback(self):
        await self.check_typed_command_during_playback("P0")

    async def test_typed_command_exposes_a_scoped_worker_refusal_with_request_id(self):
        dispatch_started = asyncio.Event()

        async def dispatch(*_args, **kwargs):
            self.assertTrue(kwargs["require_receipt"])
            dispatch_started.set()
            return {"ok": False, "forbidden": True, "reply": "这个任务由另一位成员发起。"}

        async with self.connected():
            with patch.object(self.session, "_dispatch_from_5state", side_effect=dispatch):
                self.socket.type_utterance("暂停当前任务", request_id=21)
                await asyncio.wait_for(dispatch_started.wait(), 2.0)
                await asyncio.wait_for(self.session._text_queue.join(), 2.0)
        replies = [frame for frame in self.socket.sent if frame.get("request_id") == 21]
        self.assertEqual([(frame["type"], frame["error"]) for frame in replies], [("error", "dispatch_refused")])
        self.assertFalse(any(frame["type"] == "input_text" for frame in self.socket.sent))

    async def check_typed_command_during_playback(self, priority):
        gate_started = asyncio.Event()
        gate_release = asyncio.Event()

        async def gate_state():
            gate_started.set()
            await gate_release.wait()
            return "无"

        async with self.connected():
            with (
                patch.object(self.session, "_scoped_gate_task_state", side_effect=gate_state),
                patch.object(self.session, "_run_text_turn_pipeline", new_callable=AsyncMock),
            ):
                self.socket.type_utterance("你好", request_id=19)
                await asyncio.wait_for(gate_started.wait(), 2.0)
                self.assertTrue(await self.session._start_text_turn("播报", priority_tag=priority))
                announcement = self.session.current_turn
                gate_release.set()
                await asyncio.wait_for(self.session._text_queue.join(), 2.0)
                errors = [frame["error"] for frame in self.socket.sent if frame["type"] == "error"]
                if priority == "P0":
                    self.assertEqual(errors, ["emergency_playback_active"])
                    self.assertEqual([frame["request_id"] for frame in self.socket.sent if frame["type"] == "error"], [19])
                    self.assertIs(self.session.current_turn, announcement)
                    self.assertFalse(announcement.cancel_event.is_set())
                else:
                    self.assertEqual(errors, [])
                    self.assertEqual([frame["request_id"] for frame in self.socket.sent if frame["type"] == "input_text"], [19])
                    self.assertEqual(self.session.current_turn.user_text, "你好")
                    self.assertTrue(announcement.cancel_event.is_set())

    async def test_interrupting_locally_pending_output_reopens_from_local_history(self):
        for modality in ("text", "audio"):
            with self.subTest(modality=modality):
                session = self.session
                session.history.clear()
                session.qwen_committed_history.clear()
                session._qwen_context_dirty = False
                session._qwen_active_conn_gen = 2
                session.qwen_ws = SimpleNamespace(closed=False)
                session.qwen_rx_task = SimpleNamespace(done=lambda: False)
                session.current_turn = turn = server.TurnPlayback(turn_id=1, user_text="用户")
                session._append_user_history(turn.user_text, turn_id=turn.turn_id)
                local_output = asyncio.Event()
                release_output = asyncio.Event()

                async def consume(_turn, _queue):
                    # The provider finished while the local consumer still has output to drain.
                    session.qwen_in_flight = False
                    turn.spoken_text = "已发送片段"
                    local_output.set()
                    await release_output.wait()
                    return False

                with (
                    patch.object(session, "_qwen_send_json", new_callable=AsyncMock),
                    patch.object(session, "_build_turn_qwen_instructions", return_value="离线"),
                    patch.object(session, "_ensure_idle_qwen_upstream", return_value=2),
                    patch.object(session, "_wait_for_qwen_response", side_effect=consume),
                ):
                    if modality == "text":
                        work = session._run_text_turn_pipeline(turn, turn.user_text)
                    else:
                        work = session._run_turn_pipeline(turn, np.zeros(640, dtype=np.float32), turn.user_text, [])
                    task = asyncio.create_task(work)
                    try:
                        await asyncio.wait_for(local_output.wait(), 2.0)
                        self.assertEqual(turn.upstream_input_conn_gen, 2)
                        self.assertTrue(await session.cancel_active_turn("barge_in", expected_turn_id=1))
                    finally:
                        release_output.set()
                        await asyncio.wait_for(task, 2.0)

                with patch.object(session, "_open_upstream_locked", return_value=3) as reopen:
                    self.assertEqual(await session.ensure_upstream(), 3)
                    reopen.assert_awaited_once()
                self.assertEqual(
                    [(item["role"], item["content"]) for item in session._select_qwen_replay_items()],
                    [("user", "用户"), ("assistant", "已发送片段（被打断）")],
                )


class ScriptedPlanner:
    configured = True

    def __init__(self, *tasks):
        self.tasks = tasks

    def chat_stream_lines(self, _messages, *, on_line, **_kwargs):
        for task in self.tasks:
            on_line(json.dumps({"type": "task", **task}))
        on_line('{"type":"meta","rejected":[]}')
        return "", {"ok": True}


class Round16OrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.graph = WorldGraphStore(":memory:")
        self.addCleanup(self.graph.close)
        self.hardware = HardwareStateBlackboard()
        self.bb = WorldBlackboard(self.graph, self.hardware)
        self.hal = MockRobotHAL(speed_scale=0.14)
        self.offline = CloudPlannerClient(api_key="", config_path="/nonexistent/planner.json")
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.graph, self.bb, self.hardware, self.offline)
        self.addCleanup(self.orch.shutdown)

    def wait_for(self, predicate, description):
        stop_at = time.monotonic() + 4
        while not predicate():
            self.assertLess(time.monotonic(), stop_at, description)
            time.sleep(0.005)

    def submit(self, text, *, principal="resident", role="user", asynchronous=False, **kwargs):
        return self.orch.handle_utterance(
            text, caller_principal_id=principal, caller_role=role,
            async_mode=asynchronous, wait_timeout=4, **kwargs,
        )

    def test_admin_append_preserves_node_ownership_and_owner_context(self):
        with self.orch._state_lock:
            self.orch.epoch_id = 1
            self.hal.advance_epoch(1)
            self.orch.cleanup.advance_epoch(1)
            self.orch._epoch_caller_role = "user"
            self.orch._epoch_caller_principal_id = "resident"
            self.orch.epoch_utterance = "去书房"
            own = self.orch._make_dag_node({
                "id": "nav", "tool": "navigate_to_room", "args": {"room_name": "书房"},
            }, 0, 1)
            own.status = "RUNNING"
            self.orch.nodes[own.id] = own
            self.orch.node_order.append(own.id)

        command = "顺便5分钟后提醒我给花换盆"
        reply = self.submit(command, principal="operator", role="admin", asynchronous=True)
        self.assertEqual(reply["mode"], "APPEND_QUEUE")
        self.wait_for(
            lambda: bool(self.graph.list_reminders(caller_role="user", caller_principal_id="operator")),
            "the independently owned appended reminder should execute",
        )
        visible = self.orch.get_dag_snapshot(caller_role="user", caller_principal_id="resident")
        self.assertEqual(visible["utterance"], "去书房")
        self.assertEqual([node["id"] for node in visible["nodes"]], ["nav"])
        with self.orch._state_lock:
            frame = self.orch._freeze_current_epoch_to_frame_locked("USER_PAUSE")
        self.assertEqual(frame.original_utterance, "去书房")
        self.assertEqual([node["id"] for node in frame.nodes], ["nav"])

        with patch.object(self.orch.synthesizer, "synthesize", wraps=self.orch.synthesizer.synthesize) as synthesize:
            with self.orch._state_lock:
                own.status = "DONE"
            admin_receipt = self.orch.wait_until_idle(timeout=4, expected_epoch=1)
        self.assertEqual([node.tool for node in synthesize.call_args.args[0]], ["navigate_to_room"])
        self.assertEqual([node["tool"] for node in admin_receipt["nodes"]], ["navigate_to_room", "reminder_manage"])
        owner_receipt = self.orch.wait_until_idle(timeout=4, caller_role="user", caller_principal_id="resident")
        self.assertEqual([node["id"] for node in owner_receipt["nodes"]], ["nav"])

    def test_recovery_drops_persisted_frames_with_mixed_owners(self):
        frame = TaskFrame(
            "mixed", "旧任务", "USER_PAUSE",
            nodes=[
                {"id": "first", "tool": "camera_record", "status": "PAUSED", "caller_principal_id": "resident"},
                {"id": "second", "tool": "reminder_manage", "status": "PAUSED", "caller_principal_id": "operator"},
            ],
            checkpoints={"_caller": {"role": "user", "principal_id": "resident"}},
        )
        self.assertTrue(self.graph.upsert_task_frame(frame))
        recovered = WorldBlackboard(self.graph, self.hardware)
        self.assertEqual(recovered.list_active_task_frames(), [])

    def test_paging_requires_an_open_deck_after_projector_shutdown(self):
        self.orch.llm = ScriptedPlanner({
            "id": "deck", "tool": "presentation_control", "args": {"action": "open", "title": "Fixture deck"},
        })
        opened = self.submit("打开会议PPT")
        self.assertEqual(opened["final"]["nodes"][-1]["status"], "DONE")
        self.orch.llm = self.offline
        self.submit("下一页")
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["presentation_page"], 2)

        self.submit("关闭投影")
        closed = self.hal.get_hardware_snapshot().actuators
        self.assertEqual(closed["presentation_title"], "")
        self.assertEqual(closed["_presentation_title_owner"], "")
        result = self.submit("下一页", principal="guest")
        self.assertEqual([node["tool"] for node in result["final"]["nodes"]], ["presentation_control"])
        self.assertEqual(result["final"]["nodes"][0]["status"], "FAILED")
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "off")

        self.assertTrue(self.hal.set_head_pitch(26)["ok"])
        self.assertTrue(self.hal.projector_set("on", "meeting")["ok"])
        for action in ("next_page", "prev_page", "goto_page"):
            self.assertFalse(self.hal.presentation_set(action)["ok"])
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["presentation_state"], "closed")

    def test_resume_skips_failed_prerequisite_branch_and_runs_completed_prerequisite_branch(self):
        frame = TaskFrame(
            "resume-branches", "前进半米再拍照并调整音量", "USER_PAUSE",
            nodes=[
                {"id": "move", "tool": "move_delta", "status": "SKIPPED"},
                {"id": "ready", "tool": "query_hardware_state", "status": "DONE"},
                {
                    "id": "photo", "tool": "camera_capture", "status": "PAUSED",
                    "args": {"camera": "front"}, "depends_on": ["move"],
                },
                {"id": "descendant", "tool": "query_online_info", "status": "PAUSED", "depends_on": ["photo"]},
                {
                    "id": "volume", "tool": "audio_volume_control", "status": "PAUSED",
                    "args": {"action": "up", "delta_pct": 10}, "depends_on": ["ready"],
                },
            ],
            checkpoints={"_caller": {"role": "user", "principal_id": "resident"}},
        )
        self.assertIsNotNone(self.bb.push_task_frame(frame))
        result = self.submit("继续")
        done = {node["id"]: node for node in result["final"]["nodes"]}
        self.assertEqual(done["photo"]["status"], "SKIPPED")
        self.assertEqual(done["photo"]["result"], {})
        self.assertEqual(done["descendant"]["status"], "SKIPPED")
        self.assertEqual(done["volume"]["status"], "DONE")
        self.assertEqual(done["volume"]["result"]["volume_pct"], 70)

    def test_pause_and_resume_preserve_progress_for_each_exercise(self):
        self.orch.llm = ScriptedPlanner(
            {"id": "push", "tool": "fitness_counter", "args": {"exercise": "push_up", "target_count": 12}},
            {
                "id": "squat", "tool": "fitness_counter", "args": {"exercise": "squat", "target_count": 4},
                "depends_on": ["push"],
            },
        )
        self.submit("帮我做12个俯卧撑再做4个深蹲", asynchronous=True, wait_ack_timeout=0)
        self.wait_for(lambda: self.hal.get_hardware_snapshot().actuators["fitness_count"] >= 2, "first set starts")
        paused = self.submit("先暂停一下")
        frame = paused["paused_frame"]
        staged = {node["id"]: node for node in frame["nodes"]}
        progress = frame["checkpoints"]["fitness"]
        self.assertEqual(progress["node_id"], "push")
        saved_count = progress["done_count"]
        self.assertGreaterEqual(saved_count, 2)
        self.assertEqual(staged["push"]["args"]["start_count"], saved_count)
        self.assertEqual(staged["squat"]["args"]["start_count"], 0)

        self.orch.llm = self.offline
        resumed = self.submit("继续")
        receipts = {node["id"]: node["result"] for node in resumed["final"]["nodes"]}
        self.assertEqual(receipts["push"]["start_count"], saved_count)
        self.assertEqual(receipts["squat"]["start_count"], 0)

    def test_rear_camera_loss_stops_fitness_and_preserves_last_repetition(self):
        self.submit("帮我数12个俯卧撑", asynchronous=True)
        self.wait_for(lambda: self.hal.get_hardware_snapshot().actuators["fitness_count"] >= 2, "fitness starts")
        fault = self.hal.patch_hardware({"back_cam_ok": False})
        fault_count = fault["snapshot"]["actuators"]["fitness_count"]
        self.assertEqual([event["code"] for event in fault["events"]], ["BACK_CAM_OFFLINE"])
        summary = self.orch.wait_until_idle(timeout=4, expected_epoch=self.orch.epoch_id)
        fitness = next(node for node in summary["nodes"] if node["tool"] == "fitness_counter")
        self.assertEqual(fitness["status"], "FAILED")
        self.assertEqual(fitness["result"]["fault_code"], "BACK_CAM_OFFLINE")
        self.assertEqual(fitness["result"]["count"], fault_count)
        frame = self.bb.peek_resumable_frame()
        self.assertIsNotNone(frame)
        self.assertEqual(frame.checkpoints["fitness"]["done_count"], fault_count)

    def test_pausing_second_set_before_hal_start_uses_its_own_count(self):
        self.orch.llm = ScriptedPlanner(
            {"id": "first", "tool": "fitness_counter", "args": {"exercise": "push_up", "target_count": 3}},
            {
                "id": "second", "tool": "fitness_counter", "args": {"exercise": "push_up", "target_count": 5},
                "depends_on": ["first"],
            },
        )
        before_start = threading.Event()
        release_worker = threading.Event()
        start = self.hal.fitness_start

        def hold_second_set(**kwargs):
            if kwargs["target_count"] == 5:
                before_start.set()
                release_worker.wait(4)
            return start(**kwargs)

        with patch.object(self.hal, "fitness_start", side_effect=hold_second_set):
            try:
                self.submit("俯卧撑先做3个再做5个", asynchronous=True, wait_ack_timeout=0)
                self.assertTrue(before_start.wait(4))
                self.assertEqual(self.hal.get_hardware_snapshot().actuators["fitness_count"], 3)
                frame = self.submit("先暂停一下")["paused_frame"]
                self.assertEqual(frame["checkpoints"]["fitness"]["node_id"], "second")
                self.assertEqual(frame["checkpoints"]["fitness"]["done_count"], 0)
            finally:
                release_worker.set()

    def test_wheel_patch_retires_stopped_follow_lease(self):
        self.submit("跟着我")
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["motion_mode"], "FOLLOW")
        self.assertIsNotNone(self.orch.cleanup.get_lease_token("following"))
        lock = self.hal.patch_hardware({"wheels_inhibited": True})
        self.assertEqual([event["code"] for event in lock["events"]], ["WHEELS_INHIBITED"])
        self.assertIsNone(self.orch.cleanup.get_lease_owner("following"))
        self.assertFalse(self.hal.patch_hardware({"wheels_inhibited": True})["events"])
        self.hal.patch_hardware({"wheels_inhibited": False})
        result = self.submit("去书房", principal="guest")
        nav = next(node for node in result["final"]["nodes"] if node["tool"] == "navigate_to_room")
        self.assertEqual(nav["status"], "DONE")

    def test_recording_checks_session_abort_at_unchanged_hardware_epoch(self):
        self.orch.llm = ScriptedPlanner({
            "id": "record", "tool": "camera_record", "args": {"camera": "back", "duration_s": 25},
        })
        recording_admitted = threading.Event()
        reset = threading.Event()
        record = self.hal.camera_record

        def observe_admission(*args, can_commit, **kwargs):
            def current(actuators):
                result = can_commit(actuators)
                if result:
                    recording_admitted.set()
                return result

            return record(*args, can_commit=current, **kwargs)

        with patch.object(self.hal, "camera_record", side_effect=observe_admission):
            self.submit("用后摄录像25秒", asynchronous=True, abort_check=reset.is_set)
            self.assertTrue(recording_admitted.wait(2))
            epoch = self.hal.current_epoch()
            reset.set()
            self.wait_for(
                lambda: self.orch.get_dag_snapshot()["nodes"][0]["status"] == "CANCELLED",
                "the recording worker settles after session invalidation",
            )
        node = self.orch.get_dag_snapshot()["nodes"][0]
        self.assertEqual(self.hal.current_epoch(), epoch)
        self.assertTrue(node["result"]["cancelled"])
        self.assertNotIn("saved_path", node["result"])


class Round16MemoryAndReminderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.caller = {"caller_role": "user", "caller_principal_id": "fixture_resident"}

    def test_scoped_forget_only_deletes_owned_and_legacy_actor_episodes(self) -> None:
        principal = self.caller["caller_principal_id"]
        profile = self.store.upsert_person(
            "样例住户", [1.0] + [0.0] * 7, person_id="fixture_profile", **self.caller,
        )
        self.assertEqual(profile["person_id"], "fixture_profile")

        self.store.add_episode("样例雨伞个人记录", owner_principal_id=principal)
        self.store.add_episode("样例雨伞旧记录", actors=["fixture_profile"])
        self.store.add_episode("样例雨伞旧称呼记录", actors=["样例住户"])
        system_episode = self.store.add_episode("样例雨伞观察记录")
        other_episode = self.store.add_episode(
            "样例雨伞另一份记录", owner_principal_id="fixture_other", actors=["fixture_profile"],
        )

        result = self.store.forget_matching_memory_by_text("忘掉样例雨伞记忆", **self.caller)
        self.assertEqual(result["episodes_deleted"], 3)
        self.assertEqual(
            {row["episode_id"] for row in self.store.search_episodes("样例雨伞")},
            {system_episode, other_episode},
        )

    def test_episode_tombstone_uses_explicit_owner_when_available(self) -> None:
        principal = self.caller["caller_principal_id"]
        earlier = time.time() - 10
        self.store.forget_matching_memory_by_text("忘掉样例书签记忆", **self.caller)

        self.assertFalse(self.store.add_episode(
            "样例书签", owner_principal_id=principal, source_event_ts=earlier,
        ))
        self.assertFalse(self.store.add_episode(
            "样例书签", actors=[principal], source_event_ts=earlier,
        ))
        self.assertTrue(self.store.add_episode(
            "样例书签", owner_principal_id="fixture_other", actors=[principal], source_event_ts=earlier,
        ))

    def test_personal_forget_keeps_unrelated_explicit_note(self) -> None:
        for text in ("记住我的紫色书签", "记住我的方形积木"):
            self.store.enqueue_memory_event("dialogue_turn", {**self.caller, "text": text})
        processor = AsyncMemoryProcessor(self.store, use_llm=False)
        self.assertEqual(processor.process_pending_batch()["processed"], 2)
        self.assertEqual(len(self.store.list_recent_episodes()), 2)

        hardware = HardwareStateBlackboard()
        board = WorldBlackboard(self.store, hardware)
        orchestrator = AsyncPreemptibleOrchestrator(
            MockRobotHAL(speed_scale=0.03), self.store, board, hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(orchestrator.shutdown)
        result = orchestrator.handle_utterance(
            "忘掉我的紫色书签记忆", async_mode=False, wait_timeout=4.0, **self.caller,
        )

        self.assertTrue(result["ok"], result)
        remaining, = self.store.list_recent_episodes()
        self.assertIn("方形积木", remaining["summary"])
        principal = self.caller["caller_principal_id"]
        self.assertTrue(self.store.is_tombstoned("episode_kw", principal, "紫色书签"))
        self.assertFalse(self.store.is_tombstoned("episode_kw", principal, principal))

    def test_tomorrow_morning_reminder_is_next_day_before_and_after_that_hour(self) -> None:
        board = WorldBlackboard(self.store, HardwareStateBlackboard())
        planner = ReactivePlanner(None, board, self.store, SkillRouter())
        _, tasks, _, _, _ = planner.offline_fallback_plan("明早8点提醒我喝水", [], {})
        reminder = next(task for task in tasks if task["tool"] == "reminder_manage")
        time_text = reminder["args"]["time_text"]
        self.assertEqual(time_text, "明早8点")
        for hour in (7, 9):
            with self.subTest(hour=hour):
                now = datetime(2026, 1, 5, hour).timestamp()
                stored = self.store.add_reminder("喝水", time_text, now=now, **self.caller)
                self.assertEqual(datetime.fromtimestamp(stored["due_at"]), datetime(2026, 1, 6, 8))


class Round16ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        store = WorldGraphStore(":memory:")
        self.addCleanup(store.close)
        hardware = HardwareStateBlackboard()
        self.engine = SimpleNamespace(
            active_sessions=set(), cpu_exec=None, control_exec=None, proactive_exec=None,
            voiceprint=None, new_pvad_session=lambda: None, qwen_model="offline", qwen_voice="offline",
        )
        versions = count(1)
        self.hub = SimpleNamespace(
            auth=SimpleNamespace(
                COOKIE_NAME="offline_session", _rev_db_enabled=False,
                authenticate_request_with_meta=Mock(return_value=("offline-admin", "admin", {})),
                is_jti_active_cached=Mock(return_value=True),
                is_jti_active=Mock(return_value=True),
            ),
            hal=MockRobotHAL(), wg=store, bb=WorldBlackboard(store, hardware),
            orch=SimpleNamespace(
                reset_runtime=Mock(return_value={"ok": True, "scope": "session", "persistent_memory_cleared": False}),
            ),
            async_proactive=SimpleNamespace(start=Mock(), reset=Mock()),
            instance_id="offline",
            memory_daemon=None, _health_cache_lock=threading.Lock(),
            refresh_health_cache=Mock(), shutdown=Mock(),
            next_state_version=lambda: next(versions),
            register_session=Mock(), unregister_session=Mock(),
            full_state_snapshot=Mock(return_value={"state_version": 1}),
        )
        background = patch.object(server.EmbodiedDuplexSession, "start_background_loops")
        background.start()
        self.addCleanup(background.stop)
        app = server.create_embodied_app(self.engine, self.hub)
        self.client = TestClient(TestServer(app))
        self.addAsyncCleanup(self.client.close)
        await self.client.start_server()

    async def _open_session(self):
        socket = await self.client.ws_connect("/ws?video=0")
        ready = await socket.receive_json(timeout=1)
        self.assertEqual(ready["type"], "ready")
        return socket, ready["session_id"]

    async def _reset_ack(self, socket):
        mute = await socket.receive_json(timeout=1)
        self.assertEqual(mute["type"], "voice_mute_status")
        ack = await socket.receive_json(timeout=1)
        self.assertEqual(ack["type"], "reset_ack")
        return ack

    async def test_fault_parameters_are_validated_before_mutating_mock_hardware(self):
        events = []
        self.hub.hal.subscribe_events(events.append)
        before = self.hub.hal.get_hardware_snapshot().to_dict()
        before.pop("ts")
        for preset, params in (
            ("low_battery", {"battery_pct": "unknown"}),
            ("low_battery", {"battery_pct": "Infinity"}),
            ("low_battery", {"battery_pct": 120}),
            ("npu_overheat", {"temp_c": None}),
            ("low_disk", {"disk_free_gb": True}),
            ("safe_stop", {"tof_front_m": []}),
            ("clear_obstacle", {"tof_front_m": "NaN"}),
        ):
            with self.subTest(preset=preset, params=params):
                response = await self.client.post("/api/hw/inject", json={"preset": preset, "params": params})
                self.assertEqual(response.status, 400)
                self.assertFalse((await response.json())["ok"])
                actual = self.hub.hal.get_hardware_snapshot().to_dict()
                actual.pop("ts")
                self.assertEqual(actual, before)
                self.assertEqual(events, [])
        response = await self.client.post("/api/hw/inject", json={"preset": "low_battery", "params": {"battery_pct": "18"}})
        self.assertEqual(response.status, 200)
        self.assertEqual((await response.json())["snapshot"]["power"]["battery_pct"], 18.0)

    async def test_protected_read_rechecks_session_freshness_before_publication(self):
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()

        def snapshot(**_scope):
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(timeout=3):
                raise TimeoutError("The snapshot worker was never released")
            return {"state_version": 2, "hardware": {"available": True}}

        self.hub.full_state_snapshot.side_effect = snapshot
        self.hub.auth.authenticate_request_with_meta.return_value = (
            "offline-user", "user", {"via_cookie": True, "jti": "fixture", "exp_ts": 1.0, "cver": "fixture"},
        )
        request = asyncio.create_task(self.client.get("/api/state"))
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
            self.hub.auth.is_jti_active_cached.return_value = False
            self.hub.auth.is_jti_active.return_value = False
            release.set()
            response = await asyncio.wait_for(request, timeout=1)
            self.assertEqual(response.status, 401)
            self.assertEqual(await response.json(), {"ok": False, "error": "authentication_expired"})
            health = await self.client.get("/health")
            self.assertEqual(health.status, 200)
        finally:
            release.set()
            await asyncio.gather(request, return_exceptions=True)

    async def test_shared_reset_stays_closed_to_new_calls_until_session_cleanup_finishes(self):
        socket, session_id = await self._open_session()
        session = next(iter(self.engine.active_sessions))
        cleanup_started = asyncio.Event()
        cleanup_released = asyncio.Event()
        original_close = session.close_upstream

        async def close_upstream():
            cleanup_started.set()
            await cleanup_released.wait()
            await original_close()

        session.close_upstream = close_upstream
        request = asyncio.create_task(self.client.post("/api/reset", json={"scope": "shared"}))
        try:
            await asyncio.wait_for(cleanup_started.wait(), timeout=1)
            with self.assertRaises(WSServerHandshakeError) as handshake:
                await self.client.ws_connect("/ws?video=0")
            self.assertEqual(handshake.exception.status, 503)
            self.assertEqual(handshake.exception.headers["Retry-After"], "1")
            cleanup_released.set()
            shared = await asyncio.wait_for(request, timeout=1)
            self.assertEqual(shared.status, 200)
            receipt = await shared.json()
            self.assertEqual(receipt["scope"], "shared")
            self.assertTrue(receipt["shared_runtime_reset"])
            self.assertFalse(receipt["persistent_memory_cleared"])
            self.assertNotIn("session_reset_gen", receipt)
            self.assertTrue((await self._reset_ack(socket))["ok"])

            session_reset = await self.client.post("/api/reset", json={"scope": "session", "session_id": session_id})
            self.assertEqual(session_reset.status, 200)
            receipt = await session_reset.json()
            self.assertEqual(receipt["scope"], "session")
            self.assertFalse(receipt["shared_runtime_reset"])
            self.assertEqual(receipt["session_reset_gen"], 2)
            self.assertTrue((await self._reset_ack(socket))["ok"])
            new_socket, new_session_id = await self._open_session()
            self.assertNotEqual(new_session_id, session_id)
            await new_socket.close()
        finally:
            cleanup_released.set()
            await asyncio.gather(request, return_exceptions=True)
            await socket.close()

    async def test_failed_reset_returns_matching_http_and_websocket_outcomes(self):
        socket, session_id = await self._open_session()
        self.hub.orch.reset_runtime.side_effect = OSError("Mock persistent store is unavailable")
        try:
            response = await self.client.post("/api/reset/full", json={"confirm_wipe": True, "reset_op_id": "test-reset"})
            self.assertEqual(response.status, 500)
            receipt = await response.json()
            self.assertEqual((receipt["ok"], receipt["error"], receipt["scope"]), (False, "reset_failed", "full"))
            self.assertFalse(receipt["persistent_memory_cleared"])
            ack = await self._reset_ack(socket)
            self.assertEqual((ack["ok"], ack["error"]), (False, "reset_failed"))
            self.assertEqual((ack["session_id"], ack["session_reset_gen"], ack["reset_op_id"]), (session_id, 1, "test-reset"))
            self.assertFalse(next(iter(self.engine.active_sessions))._reset_in_progress)
        finally:
            await socket.close()

    async def test_inflight_handshake_gets_retry_close_if_shared_reset_begins(self):
        loop = asyncio.get_running_loop()
        handshake_entered = asyncio.Event()
        handshake_released = asyncio.Event()
        reset_entered = asyncio.Event()
        reset_released = threading.Event()
        prepare = web.WebSocketResponse.prepare

        async def delayed_prepare(ws, req):
            handshake_entered.set()
            await handshake_released.wait()
            return await prepare(ws, req)

        def runtime_reset(**_options):
            loop.call_soon_threadsafe(reset_entered.set)
            if not reset_released.wait(timeout=3):
                raise TimeoutError("The mocked reset was never released")
            return {"ok": True}

        self.hub.orch.reset_runtime.side_effect = runtime_reset
        with patch.object(web.WebSocketResponse, "prepare", delayed_prepare):
            handshake = asyncio.create_task(self.client.ws_connect("/ws?video=0"))
            try:
                await asyncio.wait_for(handshake_entered.wait(), timeout=1)
                request = asyncio.create_task(self.client.post("/api/reset", json={"scope": "shared"}))
                try:
                    await asyncio.wait_for(reset_entered.wait(), timeout=1)
                    handshake_released.set()
                    socket = await asyncio.wait_for(handshake, timeout=1)
                    message = await socket.receive(timeout=1)
                    self.assertEqual((message.type, message.data), (WSMsgType.CLOSE, WSCloseCode.TRY_AGAIN_LATER))
                    self.hub.register_session.assert_not_called()
                    reset_released.set()
                    self.assertEqual((await asyncio.wait_for(request, timeout=1)).status, 200)
                finally:
                    reset_released.set()
                    await asyncio.gather(request, return_exceptions=True)
            finally:
                handshake_released.set()
                await asyncio.gather(handshake, return_exceptions=True)

    async def test_backend_shutdown_closes_websocket_and_drains_detached_reset(self):
        loop = asyncio.get_running_loop()
        reset_entered = asyncio.Event()
        reset_released = threading.Event()

        def runtime_reset(**_options):
            loop.call_soon_threadsafe(reset_entered.set)
            if not reset_released.wait(timeout=3):
                raise TimeoutError("The mocked reset was never released")
            return {"ok": True}

        self.hub.orch.reset_runtime.side_effect = runtime_reset
        socket, _ = await self._open_session()
        request = asyncio.create_task(self.client.post("/api/reset", json={"scope": "shared"}))
        try:
            await asyncio.wait_for(reset_entered.wait(), timeout=1)
            request.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await request
            shutdown = asyncio.create_task(self.client.server.close())
            try:
                message = await socket.receive(timeout=1)
                self.assertEqual((message.type, message.data), (WSMsgType.CLOSE, WSCloseCode.GOING_AWAY))
                with self.assertRaises(asyncio.TimeoutError):
                    await asyncio.wait_for(asyncio.shield(shutdown), timeout=0.05)
                self.hub.shutdown.assert_not_called()
            finally:
                reset_released.set()
                await asyncio.wait_for(shutdown, timeout=2)
            self.hub.shutdown.assert_called_once_with(engine=self.engine)
            self.assertEqual(self.engine.active_sessions, set())
        finally:
            reset_released.set()
            await asyncio.gather(request, return_exceptions=True)


class Round16ProxyShutdownTests(unittest.IsolatedAsyncioTestCase):
    async def test_proxy_shutdown_delivers_going_away_to_both_peers(self):
        upstream_close = asyncio.get_running_loop().create_future()

        async def upstream_ws(req):
            ws = web.WebSocketResponse()
            await ws.prepare(req)
            await ws.send_str("ready")
            upstream_close.set_result(await ws.receive())
            return ws

        upstream_app = web.Application()
        upstream_app.router.add_get("/ws", upstream_ws)
        async with TestServer(upstream_app) as upstream:
            proxy_app = proxy.create_proxy_app()
            with patch.object(proxy, "UPSTREAM_WS", str(upstream.make_url("")).replace("http://", "ws://", 1)):
                async with TestClient(TestServer(proxy_app)) as client:
                    socket = await client.ws_connect("/ws")
                    self.assertEqual(await socket.receive_str(timeout=1), "ready")
                    shutdown = asyncio.create_task(client.server.close())
                    client_frame = await socket.receive(timeout=1)
                    upstream_frame = await asyncio.wait_for(upstream_close, timeout=1)
                    await asyncio.wait_for(shutdown, timeout=2)
                    for frame in (client_frame, upstream_frame):
                        self.assertEqual((frame.type, frame.data), (WSMsgType.CLOSE, WSCloseCode.GOING_AWAY))
                    self.assertEqual(proxy_app[proxy.PROXY_WEBSOCKETS].active, set())
                    self.assertTrue(proxy_app["ws_session"].closed)

    async def test_standalone_proxy_uses_runner_signal_handling(self):
        with patch.object(proxy.ssl, "SSLContext"), patch.object(proxy.web, "run_app") as run_app:
            proxy.main()
        self.assertTrue(run_app.call_args.kwargs["handle_signals"])


if __name__ == "__main__":
    unittest.main()
