"""Round 13 P0/P1 audit regressions."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import datetime
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import WSMsgType
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embodied_skill_runtime import memory_daemon, proactive_agent as proactive, world_memory as world
from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
import embodied_skill_runtime.mock_hal as mock_hal_runtime
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.proactive_agent import ProactiveController, WakeupPulse
from embodied_skill_runtime.reactive_planner import ReactivePlanner
from embodied_skill_runtime.visual_perception_v2 import SessionVisualTrackerV2
from embodied_skill_runtime.voiceprint_fusion import AudioVisualIdentityFusion, extract_deoverlapped_slices
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, TaskFrame, WorldBlackboard, WorldGraphStore
from server import smart_duplex_embodied_server as server


class SpeakerEvidenceTests(unittest.TestCase):
    def test_adjacent_solo_windows_do_not_share_samples(self):
        timeline = [
            {"ts": timestamp, "active_ids": [track]}
            for track, times in (("first", (0.1, 0.2, 0.4)), ("second", (0.66, 0.72, 0.78, 0.86)))
            for timestamp in times
        ]
        result = extract_deoverlapped_slices(
            list(range(1200)), sr=1000, speech_start_mono=0.0, lip_timeline=timeline,
        )
        first = set(result["solo_audio_by_track"]["first"])
        second = set(result["solo_audio_by_track"]["second"])
        self.assertTrue(first)
        self.assertTrue(second)
        self.assertFalse(first & second)
        self.assertNotIn(525, first | second)

    def test_static_visual_candidate_without_voice_match_is_presence_only(self):
        engine = SimpleNamespace(extract_embedding=lambda *_args, **_kwargs: {
            "embedding": [1.0, 0.0], "voiced_pcm": [], "voiced_dur_s": 1.0,
            "f0_hz": None, "intervals": [], "ms": 0.0,
        })
        fusion = AudioVisualIdentityFusion(vp_engine=engine)
        person = {
            "person_id": "test-person", "track_id": "test-track", "display_name": "Bystander",
            "registered": True, "is_active_speaker": True, "lip": "静止", "vis_tier": "HIGH",
        }
        result = fusion.fuse_utterance(
            pcm_f32=[0.0] * 16000,
            vis_summary={"cam_on": True, "active_speaker": person, "people": [person]},
            hf_ratio=None, eff_rms_dbfs=-20, snr_db=18,
        )
        self.assertIsNone(result["active_speaker"])
        self.assertFalse(result["people"][0]["is_active_speaker"])
        self.assertTrue(result["people"][0]["registered"])


class LiveFenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_identity_forget_blocks_running_turn_and_sends_cancellation(self):
        with WorldGraphStore(":memory:") as store:
            person = store.upsert_person("Test person", [1.0, 0.0])
            session = server.EmbodiedDuplexSession.__new__(server.EmbodiedDuplexSession)
            session.closed = False
            session._voice_muted = False
            session.hub = SimpleNamespace(wg=store, bb=SimpleNamespace(get_reset_generation=lambda: 0))
            session.current_turn = turn = server.TurnPlayback(turn_id=1, person_forget_gen=0)
            session.cancel_active_turn = mock.AsyncMock()
            session._bg_tasks = set()

            self.assertFalse(session._is_turn_output_blocked(turn))
            self.assertTrue(store.forget_person(person["person_id"]))
            self.assertTrue(session._is_turn_output_blocked(turn))
            session._cancel_stale_identity_turn()
            await asyncio.gather(*session._bg_tasks)
            session.cancel_active_turn.assert_awaited_once_with("person_forgotten", expected_turn_id=1)
            alert = server.TurnPlayback(turn_id=2, priority_tag="P0")
            self.assertFalse(session._is_turn_output_blocked(alert))

    async def test_queued_pause_rechecks_session_authorization_in_worker(self):
        session = server.EmbodiedDuplexSession.__new__(server.EmbodiedDuplexSession)
        session.loop = asyncio.get_running_loop()
        session._voice_muted = False
        session._bg_tasks = set()
        session.principal_role = "user"
        session.principal_id = "member"
        session.session_id = "mock-session"
        session.engine = SimpleNamespace(cpu_exec=None)
        session.send_json = mock.AsyncMock()
        session._push_robot_state = mock.AsyncMock()
        session._append_user_history = mock.Mock()
        session.is_ai_speaking = mock.Mock(return_value=False)
        revoked = threading.Event()
        worker_entered = threading.Event()
        release = threading.Event()
        accepted = []
        session.is_auth_valid = lambda: not revoked.is_set()

        def pause(_text, *, abort_check, **_kwargs):
            worker_entered.set()
            release.wait()
            accepted.append(not abort_check())

        session.hub = SimpleNamespace(
            wg=None, hw_bb=SimpleNamespace(snapshot=lambda: {}),
            bb=SimpleNamespace(get_reset_generation=lambda: 0, has_awaiting_resume_confirm=lambda: False),
            orch=SimpleNamespace(has_active_tasks=lambda: False, _execute_pause_current=pause),
            async_proactive=SimpleNamespace(touch_user_activity=mock.Mock()),
            proactive=SimpleNamespace(shell=SimpleNamespace(record_user_reaction=mock.Mock())),
            enqueue_memory_event=mock.Mock(),
        )
        decision = SimpleNamespace(route="S_MOTION_REFLEX", reflex_action="PAUSE_CHASSIS", reason="mock")
        with mock.patch.object(server.IntentRouter, "route", return_value=decision):
            operation = asyncio.create_task(session._dispatch_from_5state(
                "Mock pause", None, "Requested pause", [], proposal_id="__NO_PROPOSAL__", speaker_snap={},
            ))
            try:
                self.assertTrue(await asyncio.to_thread(worker_entered.wait, 1.0))
                revoked.set()
            finally:
                release.set()
                await asyncio.wait_for(operation, timeout=2.0)
            self.assertEqual(accepted, [False])

    async def test_emergency_brake_has_independent_capacity_and_coalesces(self):
        hold_control = threading.Event()
        hold_brake = threading.Event()
        brake_started = threading.Event()
        calls = []
        with ThreadPoolExecutor(max_workers=1) as control, ThreadPoolExecutor(max_workers=1) as emergency:
            occupied = control.submit(hold_control.wait)
            engine = SimpleNamespace(control_exec=control, emergency_exec=emergency)

            def brake(signal, **_):
                calls.append(signal)
                brake_started.set()
                hold_brake.wait()
                return {"ok": True}

            mock_orchestrator = SimpleNamespace(handle_reflex_signal=brake)

            async def request():
                return await server._run_emergency_brake(
                    engine, mock_orchestrator, 5, caller_role="user", caller_principal_id="member",
                )

            first = asyncio.create_task(request())
            second = asyncio.create_task(request())
            try:
                self.assertTrue(await asyncio.to_thread(brake_started.wait, 1.0))
                self.assertFalse(occupied.done())
            finally:
                hold_brake.set()
                hold_control.set()
                replies = await asyncio.wait_for(asyncio.gather(first, second), timeout=2.0)
            self.assertEqual(replies, [{"ok": True}, {"ok": True}])
            self.assertEqual(calls, ["STOP_CHASSIS"])


class MockHardwareReceiptTests(unittest.TestCase):
    def test_recording_checks_camera_and_storage_before_returning_a_receipt(self):
        for patch in ({"back_cam_ok": False}, {"disk_free_gb": 0.5}):
            with self.subTest(patch=patch):
                hal = mock_hal_runtime.MockRobotHAL(speed_scale=0.01)
                clock = mock.Mock(wraps=time)
                clock.sleep.side_effect = lambda _delay: hal.patch_hardware(patch)
                with mock.patch.object(mock_hal_runtime, "time", clock):
                    result = hal.camera_record(camera="back", duration_s=1)
                self.assertFalse(result["ok"])
                self.assertTrue(result["cancelled"])
                self.assertNotIn("saved_path", result)

    def test_learned_room_survives_telemetry_until_leaving_its_anchor(self):
        hal = mock_hal_runtime.MockRobotHAL(speed_scale=0.01)
        self.assertTrue(hal.nav_goto(0.4, 0, room_name="学习房间", wait=True)["ok"])
        self.assertEqual(hal.get_hardware_snapshot().mobility["pose"]["known_room"], "学习房间")
        self.assertTrue(hal.move_delta(1.4)["ok"])
        self.assertNotEqual(hal.get_hardware_snapshot().mobility["pose"]["known_room"], "学习房间")
        self.assertTrue(hal.move_delta(-1.4)["ok"])
        self.assertNotEqual(hal.get_hardware_snapshot().mobility["pose"]["known_room"], "学习房间")


class OfflinePauseTests(unittest.TestCase):
    def test_offline_classifier_distinguishes_pause_from_negation(self):
        active_nodes = [{"id": "fitness", "tool": "fitness_counter", "status": "RUNNING"}]
        pause, _ = ReactivePlanner.classify_offline_barge_in("先暂停一下", active_nodes, [])
        keep_going, _ = ReactivePlanner.classify_offline_barge_in("继续数，不要暂停", active_nodes, [])
        self.assertEqual(pause, "PAUSE_CURRENT")
        self.assertNotEqual(keep_going, "PAUSE_CURRENT")


class TrackerLockTests(unittest.IsolatedAsyncioTestCase):
    async def test_frame_admission_while_identity_lookup_and_reset_wait(self):
        lookup_started = threading.Event()
        reset_started = threading.Event()
        release_lookup = threading.Event()

        def match_person(*_args, **_kwargs):
            lookup_started.set()
            if not release_lookup.wait(5):
                raise TimeoutError("test identity lookup was not released")
            return None, -1.0

        tracker = SessionVisualTrackerV2(wg=SimpleNamespace(match_person=match_person))
        ts = time.monotonic()
        generation = tracker.get_generation()
        obs = {"img_w": 320, "n_faces": 1, "faces": [
            {"bbox": [10, 10, 130, 130], "embedding": [1.0, 0.0]},
        ]}
        tracker.push_frame(ts, "first", obs)

        def reset():
            reset_started.set()
            tracker.reset_session()

        summary = asyncio.create_task(asyncio.to_thread(tracker.get_summary, now_mono=ts))
        workers = [summary]
        try:
            self.assertTrue(await asyncio.to_thread(lookup_started.wait, 1))
            reset_task = asyncio.create_task(asyncio.to_thread(reset))
            workers.append(reset_task)
            self.assertTrue(await asyncio.to_thread(reset_started.wait, 1))
            insertion = asyncio.create_task(asyncio.to_thread(
                tracker.push_frame, ts + 0.1, "second", obs, expected_generation=generation,
            ))
            workers.append(insertion)
            await asyncio.wait_for(asyncio.shield(insertion), 1)
            self.assertFalse(reset_task.done())
        finally:
            release_lookup.set()
            await asyncio.gather(*workers)
        self.assertGreater(tracker.get_generation(), generation)
        tracker.push_frame(ts + 0.2, "stale", obs, expected_generation=generation)
        self.assertEqual(tracker.frames, [])
        self.assertEqual(tracker.get_last_summary(), {})


class OfflineWebSocket:
    def __init__(self):
        self.closed = False
        self.incoming = asyncio.Queue()
        self.sent = []
        self.ready = asyncio.Event()
        self.stopped = asyncio.Event()
        self.muted = asyncio.Event()

    async def prepare(self, _request):
        pass

    async def close(self, **_kwargs):
        self.closed = True

    async def send_json(self, msg):
        self.sent.append(msg)
        if msg["type"] == "ready":
            self.ready.set()
        if msg.get("decision") == "K_EMERGENCY_CHASSIS_STOP":
            self.stopped.set()
        if msg["type"] == "voice_mute_status" and msg["muted"]:
            self.muted.set()

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.incoming.get()


class EmbodiedLocalVoiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.socket = OfflineWebSocket()
        self.hal = MockRobotHAL()
        self.orch = SimpleNamespace(
            has_active_tasks=lambda: False,
            cleanup=SimpleNamespace(has_active_leases=lambda: False),
            handle_reflex_signal=mock.Mock(side_effect=lambda signal, **_kw: self.hal.stop_motion(reason=signal)),
            _execute_cancel_all=mock.Mock(),
        )
        self.hub = SimpleNamespace(
            instance_id="offline",
            hal=self.hal,
            bb=SimpleNamespace(
                get_reset_generation=lambda: 0,
                clear_pending_identity_bind=mock.Mock(),
                has_awaiting_resume_confirm=lambda: False,
                get_pending_proposal=lambda: None,
            ),
            wg=None,
            hw_bb=HardwareStateBlackboard(),
            orch=self.orch,
            register_session=mock.Mock(),
            unregister_session=mock.Mock(),
            current_gate_task_state=lambda *_: "无",
        )
        self.engine = SimpleNamespace(
            active_sessions=set(),
            new_pvad_session=lambda: None,
            voiceprint=None,
            cpu_exec=None,
            fast_gpu_exec=None,
            qwen_model="offline",
            qwen_voice="offline",
            classify_gate_5state=lambda **_kw: ("C", {"C": 1.0, "K": 0.0}, 0.0),
        )
        self.session = server.EmbodiedDuplexSession(
            self.socket, self.engine, self.hub, asyncio.get_running_loop(),
        )
        self.session.start_background_loops = mock.Mock()
        self.session.stop_background_loops = mock.AsyncMock()
        self.session._push_robot_state = mock.AsyncMock()
        self.session.open_upstream = mock.AsyncMock(side_effect=ConnectionError("offline"))

    @asynccontextmanager
    async def connected(self):
        app = server.create_embodied_app(self.engine, self.hub)
        handler = next(
            route.handler for route in app.router.routes()
            if route.method == "GET" and route.resource.canonical == "/ws"
        )
        request = SimpleNamespace(query={"video": "0"}, transport=None, get=lambda _key: None)
        with (
            mock.patch.object(server.web, "WebSocketResponse", return_value=self.socket),
            mock.patch.object(server, "EmbodiedDuplexSession", return_value=self.session),
        ):
            served = asyncio.create_task(handler(request))
            try:
                await asyncio.wait_for(self.socket.ready.wait(), 1)
                yield
            finally:
                self.socket.incoming.put_nowait(SimpleNamespace(type=WSMsgType.CLOSE))
                await asyncio.wait_for(served, 2)

    async def test_urgent_local_pcm_is_served_while_provider_is_connecting(self):
        provider_started = asyncio.Event()
        fail_provider = asyncio.Event()

        async def unavailable(**_kwargs):
            provider_started.set()
            await fail_provider.wait()
            raise ConnectionError("offline")

        async def feed_local_pcm(pcm):
            self.assertEqual(pcm, b"offline PCM")
            await self.session._evaluate_and_route(
                np.full(320, 0.1, dtype=np.float32),
                is_prefix_probe=False, ai_speaking=True, epoch=1, delta_t_s=None,
                pre_sv=("停下", ["Speech"], 0.98),
                target_turn_id=self.session.current_turn.turn_id,
            )

        self.session.ensure_upstream = mock.AsyncMock(side_effect=unavailable)
        self.session.feed_pcm_bytes = feed_local_pcm
        async with self.connected():
            self.session.open_upstream.assert_not_awaited()
            self.session.ensure_upstream.assert_not_awaited()
            self.assertTrue(self.hal.start_follow()["ok"])
            await self.session._start_text_turn("Offline conversation")
            connecting_turn = self.session.current_turn
            try:
                await asyncio.wait_for(provider_started.wait(), 1)
                self.socket.incoming.put_nowait(SimpleNamespace(type=WSMsgType.BINARY, data=b"offline PCM"))
                await asyncio.wait_for(self.socket.stopped.wait(), 1)
                self.assertFalse(self.hal.is_moving())
                self.orch.handle_reflex_signal.assert_called_once()
                self.assertFalse(connecting_turn.task.done())
            finally:
                fail_provider.set()
            await asyncio.wait_for(connecting_turn.task, 1)

            await self.session._start_text_turn("Another offline conversation")
            await asyncio.wait_for(self.session.current_turn.task, 1)
            self.assertTrue(any(frame["type"] == "error" and frame.get("terminal") for frame in self.socket.sent))
            self.assertFalse(self.socket.closed)

            async def reply(payload):
                if payload["type"] == "response.create":
                    queue = self.session.active_turn_queue
                    queue.put_nowait({"type": "response.audio_transcript.delta", "delta": "Recovered"})
                    queue.put_nowait({"type": "response.done"})

            self.session._qwen_active_conn_gen = 1
            self.session.ensure_upstream = mock.AsyncMock(return_value=1)
            self.session.qwen_ws = SimpleNamespace(closed=False, send_json=reply, close=mock.AsyncMock())
            self.session._build_turn_qwen_instructions = mock.Mock(return_value="Offline instructions")
            await self.session._start_text_turn("Recovered conversation")
            recovered_turn = self.session.current_turn
            await asyncio.wait_for(recovered_turn.task, 1)
            self.assertEqual(recovered_turn.spoken_text, "Recovered")
            self.assertTrue(any(
                frame["type"] == "turn_end" and frame.get("turn") == recovered_turn.turn_id
                for frame in self.socket.sent
            ))

    async def test_voice_prefix_and_mute_preserve_alert_output(self):
        alert = server.TurnPlayback(turn_id=1, priority_tag="P0", allow_while_muted=True)
        self.session.current_turn = alert
        self.session.in_speech = True
        self.session.burst_epoch = 1
        self.session._acoustic_vision_check = mock.Mock(return_value=(
            True, "PASS", {"dur_s": 0.6, "vision": {"cam_on": False, "scene": "未知", "pose": "未知", "lip": "未知"}, "hf_ratio": 0.1},
        ))
        for prefix in (True, False):
            await self.session._evaluate_and_route(
                np.full(320, 0.1, dtype=np.float32),
                is_prefix_probe=prefix, ai_speaking=True, epoch=1, delta_t_s=None,
                pre_sv=("免打扰模式", ["Speech"], 0.98), target_turn_id=1,
            )
            self.assertFalse(alert.cancel_event.is_set())

        self.assertTrue(self.session._is_voice_muted_now())
        self.assertEqual(next(m["emergency_turn"] for m in self.socket.sent if m["type"] == "voice_mute_status"), 1)
        seq, emitted = await self.session._emit_qwen_pcm(alert, 0, b"\0\0" * 320)
        self.assertTrue(emitted)
        self.assertEqual(seq, 1)
        self.assertEqual(self.socket.sent[-1]["priority"], "P0")

    async def test_text_mute_preserves_the_already_active_alert(self):
        alert = server.TurnPlayback(turn_id=1, priority_tag="P0", allow_while_muted=True)
        self.session.current_turn = alert
        async with self.connected():
            self.socket.incoming.put_nowait(SimpleNamespace(type=WSMsgType.TEXT, data=json.dumps({
                "type": "text_utterance", "text": "免打扰模式", "session_reset_gen": 0,
            })))
            await asyncio.wait_for(self.socket.muted.wait(), 1)
            self.assertFalse(alert.cancel_event.is_set())
            self.assertTrue(self.session._is_voice_muted_now())


class _OfflinePlanner:
    configured = False


class _ScriptedPlanner:
    configured = True

    def __init__(self, tasks, *, observe=False):
        self.tasks = tasks
        self.observe = observe

    def chat_stream_lines(self, _messages, *, on_line, **_kwargs):
        for task in self.tasks:
            on_line(json.dumps({"type": "task", **task}))
        on_line(json.dumps({"type": "meta", "needs_observe_loop": self.observe}))
        return "", {"ok": True}

    def chat(self, *_args, **_kwargs):
        return "", {"ok": False}


class SliceBTaskAndAuthorizationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = WorldGraphStore(Path(temp.name) / "world.sqlite")
        self.addCleanup(self.store.close)
        self.hal = MockRobotHAL(speed_scale=0.03)
        hardware = HardwareStateBlackboard()
        self.bb = WorldBlackboard(self.store, hardware)
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.store, self.bb, hardware, _OfflinePlanner())
        self.addCleanup(self.orch.shutdown)

    def _run_as(self, text, principal, **kwargs):
        return self.orch.handle_utterance(
            text, caller_role="user", caller_principal_id=principal,
            async_mode=False, wait_timeout=4.0, **kwargs,
        )

    def _set_movie_hardware(self, playing):
        if playing:
            self.hal.set_head_pitch(26.0)
            self.hal.projector_set("on")
            self.hal.media_set("play", "Movie", owner_principal_id="movie-owner")
        else:
            self.hal.projector_set("off")

    def _lamp_power(self):
        return next(device["power"] for device in self.hal.list_iot_devices() if device["did"] == "light_living_01")

    def _movie_light_rule(self):
        result = self.store.upsert_autonomy_grant(
            "movie_lights", "dim the living room for a movie",
            allowed_tools=["iot_set_device"], room_scope="客厅",
            target_dids=["light_living_01"], allowed_actions=["off"],
            person_id="movie-owner", caller_role="user", caller_principal_id="movie-owner",
            autonomy_tier=2, trigger_condition="movie_start",
        )
        self.assertTrue(result["ok"], result)

    def _act_controller(self):
        def reason(_bundle, _image):
            return {
                "decision": "ACT",
                "topic_key": "movie-light",
                "action_goal": "关闭客厅灯",
                "action_tasks": [{
                    "tool": "iot_set_device",
                    "args": {"did": "light_living_01", "power": "off"},
                }],
            }

        return ProactiveController(self.store, self.bb, orch=self.orch, reasoner_fn=reason)

    def _gate_mock_wait(self, method_name, entered, release):
        original = getattr(self.hal, method_name)

        def delayed(*args, **kwargs):
            cancel = kwargs.get("cancel_event")
            if cancel is None:
                return original(*args, **kwargs)

            def wait(_timeout=None):
                entered.set()
                if not release.wait(3):
                    raise AssertionError("Test did not release the mock HAL write")
                return cancel.is_set()

            with patch.object(cancel, "wait", side_effect=wait):
                return original(*args, **kwargs)

        return patch.object(self.hal, method_name, side_effect=delayed)

    def test_pause_and_cancel_epoch_and_ack_follow_the_caller(self):
        self._set_movie_hardware(True)
        leases = {"head_up", "projector_on", "media_playing"}
        self.orch.cleanup.acquire(0, *leases, caller_role="user", caller_principal_id="movie-owner")
        self.orch.cleanup.set_keep_alive(leases, epoch_id=0)
        for action in (self.orch._execute_pause_current, self.orch._execute_cancel_all):
            with self.subTest(action=action.__name__):
                previous = self._run_as("开灯", "other-principal")
                self.assertTrue(previous["ok"], previous)
                result = action(
                    "Private control request", caller_role="user", caller_principal_id="movie-owner",
                    session_id="movie-session", origin_session_reset_gen=3,
                )
                self.assertTrue(result["ok"], result)
                self.assertEqual(self.orch.get_epoch_owner(result["epoch_id"]), "movie-owner")
                self.assertEqual(self.orch.get_dag_snapshot("user", "other-principal")["utterance"], "")
                event = self.bb.snapshot()["proactive_events"][-1]
                self.assertEqual(event["meta"]["target_session_id"], "movie-session")
                self.assertEqual(event["meta"]["target_session_reset_gen"], 3)
                self.assertEqual(event["meta"]["target_principal_id"], "movie-owner")

        admin = self.orch._execute_cancel_all("Administrator controls")
        self.assertTrue(admin["ok"], admin)
        self.assertEqual(admin["dag"]["utterance"], "Administrator controls")
        self.assertEqual(self.orch.get_dag_snapshot("user", "other-principal")["utterance"], "")
        stale_cancel = self.orch._execute_cancel_all(
            "Obsolete request", caller_role="user", caller_principal_id="other-principal", abort_check=lambda: True,
        )
        self.assertFalse(stale_cancel["ok"], stale_cancel)
        self.assertEqual(stale_cancel["dag"]["utterance"], "")

    def test_room_teaching_only_completes_the_callers_teaching_goal(self):
        self.orch.llm = _ScriptedPlanner([{"id": "teach", "tool": "teach_room_here", "args": {"room_name": "工作间"}}])
        foreign = self.bb.push_goal(
            "Locate pet", "工作间", "inspect_pet_here", caller_role="user", caller_principal_id="other",
        )
        teaching = self.bb.push_goal(
            "Learn room", "工作间", "teach_room_here", caller_role="user", caller_principal_id="teacher",
        )
        follow_up = self.bb.push_goal(
            "Check room", "工作间", "inspect_pet_here", caller_role="user", caller_principal_id="teacher",
        )
        result = self._run_as("记住这里是工作间", "teacher")
        self.assertEqual(result["final"]["nodes"][0]["status"], "DONE", result)
        self.assertIsNotNone(self.store.get_room("工作间"))
        states = {goal["goal_id"]: goal["status"] for goal in self.bb.snapshot()["goal_stack"]}
        self.assertEqual(states[foreign.goal_id], "SUSPENDED")
        self.assertEqual(states[teaching.goal_id], "COMPLETED")
        self.assertEqual(states[follow_up.goal_id], "SUSPENDED")

    def test_frame_drops_preserve_the_other_principals_leases(self):
        self._set_movie_hardware(True)
        leases = {"head_up", "projector_on", "media_playing"}
        self.orch.cleanup.acquire(0, *leases, caller_role="user", caller_principal_id="movie-owner")
        self.orch.cleanup.set_keep_alive(leases, epoch_id=0)

        with self.orch._state_lock:
            self.orch.epoch_id = self.hal.advance_epoch(1)
            self.orch.cleanup.advance_epoch(1)
            self.orch._epoch_caller_role = "user"
            self.orch._epoch_caller_principal_id = "camera-owner"
            camera = self.orch._make_dag_node({"id": "record", "tool": "camera_record"}, 0, 1)
            self.orch.nodes[camera.id] = camera
            self.orch.node_order.append(camera.id)
            current = self.orch._freeze_current_epoch_to_frame_locked("HW_FAULT")
            self.orch.nodes.clear()
            self.orch.node_order.clear()
        self.assertEqual(current.keep_alive, [])
        self.assertEqual(current.checkpoints["_lease_instances"], {})

        # A stored older frame may contain a shared keep-alive set without lease instance metadata.
        legacy = TaskFrame(
            "legacy-recording", "Record", "HW_FAULT", keep_alive=sorted(leases),
            checkpoints={"_caller": {"role": "user", "principal_id": "camera-owner"}},
            nodes=[{"id": "record", "epoch_id": 1, "status": "PAUSED", "tool": "camera_record"}],
        )
        self.bb.push_task_frame(legacy)
        result = self.orch._execute_drop_resumable(
            "不用继续了", caller_role="user", caller_principal_id="camera-owner",
        )
        self.assertEqual(result.get("dropped_frame_id"), legacy.frame_id, result)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "playing")
        self.assertEqual(set(self.orch.cleanup.snapshot()["active_leases"]), leases)

    def test_full_reset_fences_a_proactive_note_in_the_inbox_transaction(self):
        controller = ProactiveController(
            self.store, self.bb, orch=self.orch,
            reasoner_fn=lambda *_: {"decision": "NOTE_ONLY", "note_summary": "Old observation"},
        )
        enqueue = self.store.enqueue_memory_event

        def enqueue_after_reset(*args, **kwargs):
            self.orch.reset_runtime(clear_persistent_memory=True)
            return enqueue(*args, **kwargs)

        with patch.object(self.store, "enqueue_memory_event", side_effect=enqueue_after_reset):
            result = controller.evaluate_pulse(WakeupPulse(source="vision_change", summary="Observation"))
        self.assertEqual(result["result"]["action"], "DROPPED_RESET")
        self.assertEqual(self.store.fetch_pending_inbox_events(), [])
        self.assertEqual(self.store.list_recent_proactive_logs(), [])

    def test_stale_movie_snapshot_cannot_authorize_proactive_act(self):
        self._movie_light_rule()
        self._set_movie_hardware(True)
        old_snapshot = self.hal.get_hardware_snapshot().to_dict()
        self._set_movie_hardware(False)
        allowed, _ = self.store.is_tool_set_authorized_for_proactive_act(
            ["iot_set_device"], room_name="客厅", owner_principal_id="movie-owner",
            target_dids=["light_living_01"], device_type="light", action="off",
            context={"movie_start": True, "hw_snap": self.hal.get_hardware_snapshot().to_dict()},
        )
        self.assertFalse(allowed)
        result = self._act_controller().evaluate_pulse(
            WakeupPulse(source="task_completed", summary="Movie"),
            owner_principal_id="movie-owner", hw_snap=old_snapshot,
        )
        self.assertNotEqual(result["result"]["action"], "EXECUTED")
        self.assertEqual(self._lamp_power(), "on")

    def test_movie_trigger_is_checked_again_at_the_hal_commit(self):
        self._movie_light_rule()
        self._set_movie_hardware(True)
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        with self._gate_mock_wait("set_iot_device", entered, release):
            result = self._act_controller().evaluate_pulse(
                WakeupPulse(source="task_completed", summary="Movie"), owner_principal_id="movie-owner",
            )
            self.assertEqual(result["result"]["action"], "EXECUTED", result)
            self.assertTrue(entered.wait(2))
            self._set_movie_hardware(False)
            release.set()
            final = self.orch.wait_until_idle(timeout=4, expected_epoch=result["result"]["exec_result"]["epoch_id"])
        self.assertEqual(final["nodes"][0]["status"], "CANCELLED", final)
        self.assertEqual(self._lamp_power(), "on")

    def test_failed_preflight_releases_the_registered_turn_owner(self):
        with patch.object(self.orch.planner, "build_streaming_prompt", side_effect=sqlite3.OperationalError("offline fixture read failed")):
            result = self.orch.handle_utterance(
                "开灯", caller_role="user", caller_principal_id="first", wait_ack_timeout=2.0,
            )
        self.assertFalse(result["ok"], result)
        self.assertEqual(self.orch._active_turn_owners, {})
        follow_up = self._run_as("关灯", "second")
        self.assertTrue(follow_up["ok"], follow_up)
        self.assertEqual(self._lamp_power(), "off")

    def test_proactive_admission_rechecks_the_original_session(self):
        self._movie_light_rule()
        self._set_movie_hardware(True)
        gen = 2
        admit = self.orch.execute_proactive_tasks

        def admit_after_reset(*args, **kwargs):
            nonlocal gen
            gen += 1
            return admit(*args, **kwargs)

        with patch.object(self.orch, "execute_proactive_tasks", side_effect=admit_after_reset):
            result = self._act_controller().evaluate_pulse(
                WakeupPulse(source="task_completed", summary="Movie"),
                session_id="movie-session", owner_principal_id="movie-owner",
                expected_session_reset_gen=2, session_gen_fn=lambda: gen,
            )
        self.assertEqual(result["result"]["reason"], "session_reset_before_act")
        self.assertEqual(self._lamp_power(), "on")

    def test_session_reset_blocks_an_in_flight_light_commit(self):
        entered, release = threading.Event(), threading.Event()
        gen = 1
        self.addCleanup(release.set)
        with self._gate_mock_wait("set_iot_device", entered, release):
            result = self.orch.handle_utterance(
                "关灯", caller_role="user", caller_principal_id="owner",
                session_id="session", origin_session_reset_gen=1, abort_check=lambda: gen != 1,
            )
            self.assertTrue(entered.wait(2))
            gen += 1
            release.set()
            final = self.orch.wait_until_idle(timeout=4, expected_epoch=result["epoch_id"])
        self.assertTrue(final.get("cancelled"), final)
        self.assertEqual(self._lamp_power(), "on")

    def test_selective_cancellation_waits_for_head_worker_and_leases(self):
        self.orch.llm = _ScriptedPlanner([{"id": "head", "tool": "head_control", "args": {"pitch_deg": 26}}])
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        with self._gate_mock_wait("set_head_pitch", entered, release):
            result = self.orch.handle_utterance("抬头", caller_role="user", caller_principal_id="owner")
            self.assertTrue(entered.wait(2))
            ep = result["epoch_id"]
            cancelled = self.orch._execute_partial_cancel(
                "Cancel the head adjustment", cancel_node_ids=["head"],
                caller_role="user", caller_principal_id="owner",
            )
            self.assertEqual(cancelled["cancelled_ids"], ["head"])
            self.assertFalse(self.orch._epoch_done_events[ep].is_set())
            release.set()
            final = self.orch.wait_until_idle(timeout=4, expected_epoch=ep)
        self.assertTrue(final.get("partial_cancelled_all"), final)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["head_pitch_deg"], 0.0)
        self.assertFalse(self.orch.cleanup.has_active_leases())

    def test_planned_stop_and_teaching_keep_valid_successors(self):
        self.orch.llm = _ScriptedPlanner([
            {"id": "stop", "tool": "stop_motion"},
            {"id": "teach", "tool": "teach_room_here", "args": {"room_name": "工作间"}, "depends_on": ["stop"]},
            {"id": "check", "tool": "active_visual_inspect", "args": {"question": "观察环境"}, "depends_on": ["teach"]},
        ])
        previous = self.hal.get_chassis_stop_token()
        result = self._run_as("记住这里是工作间并看看", "owner")
        self.assertEqual({node["id"]: node["status"] for node in result["final"]["nodes"]},
                         {"stop": "DONE", "teach": "DONE", "check": "DONE"})
        self.assertEqual(self.hal.get_chassis_stop_token(), previous)
        emergency = self.hal.stop_motion(reason="protective", epoch_id=self.orch.epoch_id)
        self.assertGreater(emergency["stop_token"], previous)

    def test_react_does_not_run_an_action_with_a_missing_prerequisite(self):
        self.orch.llm = _ScriptedPlanner([
            {"id": "inspect", "tool": "active_visual_inspect", "args": {"question": "观察环境"}},
        ], observe=True)
        with patch.object(self.orch.planner, "plan_react_next_step", side_effect=[
            {
                "action": "CONTINUE", "tasks": [{
                    "id": "light", "tool": "iot_set_device",
                    "args": {"did": "light_living_01", "power": "off"},
                    "depends_on": ["missing-observation"],
                }],
            },
            {"action": "DONE"},
        ]):
            result = self._run_as("请看看周围环境", "owner")
        attempted = next(node for node in result["final"]["nodes"] if node["tool"] == "iot_set_device")
        self.assertEqual(attempted["status"], "SKIPPED")
        self.assertIn("upstream_missing_or_rejected", attempted["error"])
        self.assertEqual(self._lamp_power(), "on")


class _Session:
    pass


for _method in (
    "_accept_due_reminder", "_acknowledge_due_reminder", "_announce_due_reminder",
    "_arbiter_loop", "_augment_ws_payload", "_current_gen_pair", "_is_gen_stale",
    "_release_due_reminders", "_reset_pvad_state", "_send_due_reminder", "_settle_due_reminders",
    "_spawn_bg_task", "begin_session_reset", "finish_session_reset", "stop_background_loops",
):
    setattr(_Session, _method, getattr(server.EmbodiedDuplexSession, _method))


class _Hub:
    _enqueue_due_reminder = server.EmbodiedRuntimeHub._enqueue_due_reminder


class Round13MemoryStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db_path = Path(temp.name) / "memory.sqlite"
        self.store = world.WorldGraphStore(self.db_path)
        self.addCleanup(self.store.close)

    def test_keyword_forget_fences_unmaterialized_attribute_for_the_owner(self) -> None:
        owner = {"caller_role": "user", "caller_principal_id": "resident"}
        neighbor = {"caller_role": "user", "caller_principal_id": "neighbor"}
        for principal in (owner, neighbor):
            person_id = principal["caller_principal_id"]
            self.store.upsert_person(person_id, [1.0] * 8, person_id=person_id, **principal)
            self.store.enqueue_memory_event(
                "dialogue_turn", {**principal, "speaker": person_id, "text": "我对芒果过敏"},
                ts=time.time() - 60,
            )

        self.assertFalse(self.store.forget_person_attribute("resident", "芒果过敏", **owner))
        forgotten = self.store.forget_matching_memory_by_text(
            "忘掉我的芒果过敏偏好", key="芒果过敏",
            speaker_person_id="resident", **owner,
        )
        self.assertEqual(forgotten["person_attrs_deleted"], 0)

        with world.WorldGraphStore(self.db_path) as daemon_store:
            processor = memory_daemon.AsyncMemoryProcessor(daemon_store, use_llm=False)
            self.assertEqual(processor.process_pending_batch()["processed"], 2)
            self.assertEqual(self.store.list_person_attributes("resident"), [])
            self.assertEqual(self.store.list_person_attributes("neighbor")[0]["attr_value"], "对芒果过敏")
            self.store.enqueue_memory_event(
                "dialogue_turn", {**owner, "speaker": "resident", "text": "我对芒果过敏"},
                ts=time.time() + 1,
            )
            self.assertEqual(processor.process_pending_batch()["processed"], 1)
            self.assertEqual(self.store.list_person_attributes("resident")[0]["attr_value"], "对芒果过敏")

    def test_keyword_forget_follows_the_owner_when_a_profile_is_added_later(self) -> None:
        owner = {"caller_role": "user", "caller_principal_id": "resident"}
        old_time = time.time() - 60
        self.store.forget_matching_memory_by_text("忘掉芒果过敏偏好", key="芒果过敏", **owner)
        self.store.upsert_person("Resident", [1.0] * 8, person_id="new-profile", **owner)
        late = self.store.upsert_person_attribute(
            "new-profile", "健康约束", "对芒果过敏", event_ts=old_time, **owner,
        )
        self.assertEqual(late.get("rejected"), "tombstoned")

    def test_legacy_controller_preserves_synchronous_delivery(self) -> None:
        bb = world.WorldBlackboard(self.store, world.HardwareStateBlackboard())
        self.store.add_reminder("回电话", due_at=100.0)
        controller = proactive.ProactiveController(self.store, bb)
        result = controller.poll_due_reminders(now=101.0)
        self.assertEqual(result[0]["result"]["action"], "SPOKEN")
        self.assertEqual(len(self.store.list_reminders(status="FIRED")), 1)
        self.assertEqual(len(bb.proactive_events), 1)

    def test_evening_reminder_retains_the_next_day_before_and_after_seven(self) -> None:
        tomorrow_evening = datetime.datetime(2026, 1, 14, 19).timestamp()
        for hour in (13, 21):
            today = datetime.datetime(2026, 1, 13, hour).timestamp()
            with self.subTest(hour=hour):
                row = self.store.add_reminder("回电话", "明晚7点", now=today)
                self.assertEqual(row["due_at"], tomorrow_evening)

    def test_delayed_feeding_uses_the_observation_time_and_never_moves_backwards(self) -> None:
        self.store.upsert_pet("豆豆", species="猫")
        observed = time.time() - 1200
        payload = {"role": "user", "text": "豆豆我刚喂过了"}
        with world.WorldGraphStore(self.db_path) as daemon_store:
            processor = memory_daemon.AsyncMemoryProcessor(daemon_store, use_llm=False)
            self.store.enqueue_memory_event("dialogue_turn", payload, ts=observed)
            self.assertEqual(processor.process_pending_batch()["processed"], 1)
            self.assertEqual(self.store.get_pet("豆豆")["last_fed_at"], observed)
            self.store.enqueue_memory_event("dialogue_turn", payload, ts=observed - 300)
            self.assertEqual(processor.process_pending_batch()["processed"], 1)
            self.assertEqual(self.store.get_pet("豆豆")["last_fed_at"], observed)


class Round13ReminderReceiptTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = world.WorldGraphStore(Path(temp.name) / "reminders.sqlite")
        self.addCleanup(self.store.close)
        self.bb = world.WorldBlackboard(self.store, world.HardwareStateBlackboard())
        self.hub = _Hub()
        self.hub.bb = self.bb
        self.hub.instance_id = "test-instance"
        self.hub.orch = SimpleNamespace(epoch_id=0, hal=SimpleNamespace(retire_reminder=Mock()))
        self.hub.proactive = proactive.ProactiveController(
            self.store, self.bb, orch=self.hub.orch, reminder_enqueue=self.hub._enqueue_due_reminder,
            confirm_reminder_delivery=True,
        )
        self.hub.get_session_by_id = lambda session_id: self.sessions.get(session_id)
        self.sessions = {}

    def _session(self, session_id: str, *, modern: bool = True, speaking: bool = False) -> _Session:
        session = _Session()
        session.loop = asyncio.get_running_loop()
        session.engine = SimpleNamespace(cpu_exec=None)
        session.hub = self.hub
        session.session_id = session_id
        session.principal_id = "resident"
        session.session_reset_gen = 0
        session.turn_counter = 0
        session.closed = False
        session.reminder_receipts = modern
        session.in_speech = speaking
        session.current_turn = None
        session.qwen_in_flight = False
        session._reset_in_progress = False
        session._reset_captured_tasks = []
        session._state_push_task = None
        session._arbiter_heap = []
        session._arbiter_seq = 0
        session._arbiter_wake = asyncio.Event()
        session._bg_tasks = set()
        session.ws_send_lock = asyncio.Lock()
        session.engagement = Mock()
        session.send_json = AsyncMock()
        session._set_voice_muted = Mock()
        session._clear_perception_for_reset = Mock()
        session.close_upstream = AsyncMock()
        session._wait_for_biometric_writes = AsyncMock()
        session._publish_proactive_event = Mock()
        session._call_start_text_turn = AsyncMock()
        session.is_ai_speaking = Mock(return_value=False)
        session.is_auth_valid = Mock(return_value=True)
        session._is_voice_muted_now = Mock(return_value=False)
        session.frames = asyncio.Queue()

        async def record_frame(payload):
            session.frames.put_nowait(payload)

        session.ws = SimpleNamespace(closed=False, send_json=record_frame)
        session._arbiter_task = asyncio.create_task(session._arbiter_loop())
        self.sessions[session_id] = session
        self.addAsyncCleanup(self._disconnect, session)
        return session

    async def _disconnect(self, session: _Session) -> None:
        session.closed = session.ws.closed = True
        await session.stop_background_loops()
        if session._bg_tasks:
            await asyncio.gather(*tuple(session._bg_tasks), return_exceptions=True)

    async def _poll(self, session: _Session, *, now: float | None = None) -> list[dict]:
        return await asyncio.to_thread(
            self.hub.proactive.poll_due_reminders,
            session_id=session.session_id,
            session_principals=[{
                "session_id": session.session_id, "principal_id": session.principal_id,
                "role": "user", "session_reset_gen": session.session_reset_gen,
            }],
            now=now,
        )

    def _schedule(self) -> str:
        return self.store.add_reminder(
            "回电话", due_at=time.time() - 1, caller_role="user", caller_principal_id="resident",
        )["id"]

    async def _frame(self, session: _Session) -> dict:
        return await asyncio.wait_for(session.frames.get(), 2.0)

    @staticmethod
    def _ack(session: _Session, frame: dict) -> None:
        session._acknowledge_due_reminder(
            frame["reminder_occurrence"], frame["reminder_delivery_id"], frame["session_reset_gen"],
        )

    async def _settle(self) -> None:
        await asyncio.to_thread(self.hub.proactive.settle_reminder_deliveries)

    async def test_reset_during_floor_deferral_requeues_the_active_reminder(self) -> None:
        session = self._session("initial", speaking=True)
        reminder_id = self._schedule()
        self.assertEqual((await self._poll(session))[0]["result"]["action"], "QUEUED")
        self.assertEqual(self.store.list_reminders()[0]["id"], reminder_id)
        self.assertTrue(session.frames.empty())
        reset_gen, captured = session.begin_session_reset()
        await session.finish_session_reset(0, 1, expected_sgen=reset_gen, captured_tasks=captured)
        self.assertEqual(self.store.list_reminders()[0]["id"], reminder_id)
        self.assertTrue(session.frames.empty())
        session.in_speech = False
        self.assertEqual(len(await self._poll(session)), 1)
        frame = await self._frame(session)
        self.assertEqual(frame["session_reset_gen"], reset_gen)
        self._ack(session, frame)
        await self._settle()
        self.assertEqual(self.store.list_reminders(status="FIRED")[0]["id"], reminder_id)

    async def test_disconnect_before_receipt_retries_once_with_a_new_claim(self) -> None:
        first = self._session("first")
        reminder_id = self._schedule()
        await self._poll(first)
        lost_receipt = await self._frame(first)
        self.assertEqual(self.store.list_reminders()[0]["id"], reminder_id)
        await self._disconnect(first)

        replacement = self._session("replacement")
        concurrent_polls = await asyncio.gather(self._poll(replacement), self._poll(replacement))
        self.assertEqual(sum(len(items) for items in concurrent_polls), 1)
        retry = await self._frame(replacement)
        self.assertEqual(retry["reminder_occurrence"], lost_receipt["reminder_occurrence"])
        self.assertNotEqual(retry["reminder_delivery_id"], lost_receipt["reminder_delivery_id"])

        self._ack(replacement, lost_receipt)
        await self._settle()
        self.assertEqual(self.store.list_reminders()[0]["id"], reminder_id)
        self._ack(replacement, retry)
        self._ack(replacement, retry)
        await self._settle()
        self.assertEqual(await self._poll(replacement), [])
        self.assertEqual(self.store.list_reminders(status="FIRED")[0]["id"], reminder_id)
        self.hub.orch.hal.retire_reminder.assert_called_once_with(reminder_id=reminder_id)
        self.assertEqual(len(self.bb.proactive_events), 1)
        self.assertTrue(replacement.frames.empty())

    async def test_confirmation_survives_settlement_failure_and_disconnect(self) -> None:
        session = self._session("initial")
        reminder_id = self._schedule()
        await self._poll(session)
        frame = await self._frame(session)
        with patch.object(self.store, "finish_reminder_delivery", side_effect=RuntimeError("temporary write failure")):
            self._ack(session, frame)
            with self.assertRaisesRegex(RuntimeError, "temporary write failure"):
                await self._settle()
            await self._disconnect(session)
            self.assertEqual(self.store.list_reminders()[0]["id"], reminder_id)

        replacement = self._session("replacement")
        self.assertEqual(await self._poll(replacement), [])
        self.assertTrue(replacement.frames.empty())
        self.assertEqual(self.store.list_reminders(status="FIRED")[0]["id"], reminder_id)
        self.hub.orch.hal.retire_reminder.assert_called_once_with(reminder_id=reminder_id)

    async def test_legacy_client_settles_after_successful_text_transport(self) -> None:
        session = self._session("legacy", modern=False)
        reminder_id = self._schedule()
        await self._poll(session)
        frame = await self._frame(session)
        self.assertEqual(frame["type"], "text")
        self.assertIsInstance(frame["turn"], int)
        while session._bg_tasks:
            await asyncio.gather(*tuple(session._bg_tasks), return_exceptions=True)
        await self._settle()
        self.assertEqual(self.store.list_reminders(status="FIRED")[0]["id"], reminder_id)

    async def test_expired_attempt_cannot_publish_after_replacement(self) -> None:
        session = self._session("initial", speaking=True)
        self._schedule()
        base = time.time()
        self.assertEqual(len(await self._poll(session, now=base)), 1)
        old_dispatch = session._arbiter_heap[0][2].reminder_dispatch
        self.assertEqual(len(await self._poll(session, now=base + 31.0)), 1)
        self.assertFalse(old_dispatch.claim_publication())
        self.assertEqual(len(session._arbiter_heap), 1)
        session.in_speech = False
        session._arbiter_wake.set()
        retry = await self._frame(session)
        self._ack(session, retry)
        await self._settle()
        self.assertEqual(len(self.store.list_reminders(status="FIRED")), 1)


class _Request(dict):
    def __init__(self, body=None, **claims):
        super().__init__(claims)
        self.body = body
        self.can_read_body = body is not None

    async def json(self):
        return self.body

    async def read(self):
        return json.dumps(self.body).encode()


def _route(app, path, method):
    return next(route.handler for route in app.router.routes() if route.method == method and route.resource.canonical == path)


class Round13CredentialRoleTests(unittest.TestCase):
    def test_conflicting_effective_roles_are_rejected_before_storage_changes(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            store = root / 'test-credentials.json'
            revocations = root / 'test-revocations.sqlite'
            saved = json.dumps({'api_token': 'fixture-user', 'admin_token': 'fixture-admin'})
            store.write_text(saved, encoding='utf-8')
            with patch.dict(os.environ, {'EMBODIED_API_TOKEN': '', 'EMBODIED_ADMIN_TOKEN': ' fixture-user '}):
                with self.assertRaisesRegex(ValueError, 'must be distinct'):
                    server.EmbodiedAuthManager(store, revocations)
            self.assertEqual(store.read_text(encoding='utf-8'), saved)
            self.assertFalse(revocations.exists())

    def test_distinct_roles_still_issue_and_verify_cookies(self):
        with patch.dict(os.environ, {'EMBODIED_API_TOKEN': 'fixture-user', 'EMBODIED_ADMIN_TOKEN': 'fixture-admin',
                                     'EMBODIED_COOKIE_SECRET': 'fixture-signing'}):
            auth = server.EmbodiedAuthManager()
            for principal_id, role in (('api_user', 'user'), ('admin', 'admin')):
                with self.subTest(role=role):
                    _, cookie = auth.issue_session_cookie(principal_id=principal_id, role=role)
                    self.assertEqual(auth.verify_session_cookie_with_role(cookie), (principal_id, role))


class Round13SharedResetAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.control = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.control.shutdown)
        self.worker_released = threading.Event()
        self.control.submit(self.worker_released.wait, 3.0)
        self.addCleanup(self.worker_released.set)
        self.authority = threading.Event()
        self.authority.set()
        self.session_started = asyncio.Event()
        self.drain_started = asyncio.Event()
        self.drain_released = asyncio.Event()
        self.session_finished = asyncio.Event()

        def start_session_reset():
            self.session_started.set()
            return 1, []

        async def drain_writes(_generation):
            self.drain_started.set()
            await self.drain_released.wait()

        async def finish_session_reset(*_args, **_kwargs):
            self.session_finished.set()

        self.session = server.EmbodiedDuplexSession.__new__(server.EmbodiedDuplexSession)
        self.session.begin_session_reset = Mock(side_effect=start_session_reset)
        self.session._wait_for_biometric_writes = AsyncMock(side_effect=drain_writes)
        self.session.finish_session_reset = AsyncMock(side_effect=finish_session_reset)
        engine = SimpleNamespace(active_sessions={self.session}, control_exec=self.control, proactive_exec=None)
        self.hub = SimpleNamespace(
            auth=SimpleNamespace(
                is_jti_active_cached=lambda *_claims: self.authority.is_set(),
                is_jti_active=lambda *_claims: self.authority.is_set(),
            ),
            bb=SimpleNamespace(get_reset_generation=lambda: 0),
            orch=SimpleNamespace(reset_runtime=Mock(return_value={'ok': True, 'scope': 'shared'})),
            async_proactive=SimpleNamespace(reset=Mock()),
            next_state_version=lambda: 1,
            refresh_health_cache=Mock(),
            instance_id='test-instance',
        )
        self.app = server.create_embodied_app(engine, self.hub)
        self.handler = _route(self.app, '/api/reset', 'POST')

    async def asyncTearDown(self):
        self.worker_released.set()
        self.drain_released.set()

    @staticmethod
    def _reset_request():
        return _Request(
            {'scope': 'shared'},
            auth_role='admin', principal_id='admin', auth_jti='fixture-session',
            auth_expires_at=1.0, auth_cred_version='fixture-version',
        )

    async def test_rejected_reset_leaves_sessions_and_runtime_untouched(self):
        self.authority.clear()
        with self.assertRaises(server.RequestAuthorizationExpired):
            await self.handler(self._reset_request())
        self.session.begin_session_reset.assert_not_called()
        self.session.finish_session_reset.assert_not_awaited()
        self.hub.orch.reset_runtime.assert_not_called()

    async def test_admitted_reset_finishes_once_after_authority_expires(self):
        operation = asyncio.create_task(self.handler(self._reset_request()))
        try:
            await asyncio.wait_for(self.session_started.wait(), timeout=1)
            self.authority.clear()
            self.worker_released.set()
            await asyncio.wait_for(self.drain_started.wait(), timeout=1)
            self.assertFalse(operation.done())
            self.session.finish_session_reset.assert_not_awaited()
            self.drain_released.set()
            response = await asyncio.wait_for(operation, timeout=1)
            self.assertEqual(response.status, 200)
            self.session.begin_session_reset.assert_called_once()
            self.session.finish_session_reset.assert_awaited_once()
            self.hub.orch.reset_runtime.assert_called_once_with(clear_persistent_memory=False, clear_persons=False)
            self.hub.async_proactive.reset.assert_called_once()
        finally:
            self.worker_released.set()
            self.drain_released.set()
            await asyncio.gather(operation, return_exceptions=True)

    async def test_disconnected_request_keeps_admitted_reset_cleanup_running(self):
        request_task = asyncio.create_task(self.handler(self._reset_request()))
        try:
            await asyncio.wait_for(self.session_started.wait(), timeout=1)
            request_task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await request_task
            self.worker_released.set()
            await asyncio.wait_for(self.drain_started.wait(), timeout=1)
            self.session.finish_session_reset.assert_not_awaited()
            self.drain_released.set()
            await asyncio.wait_for(self.session_finished.wait(), timeout=1)
            self.session.finish_session_reset.assert_awaited_once()
            self.hub.orch.reset_runtime.assert_called_once()
        finally:
            self.worker_released.set()
            self.drain_released.set()
            await asyncio.gather(request_task, return_exceptions=True)


class Round13ServiceRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_persons_are_scoped_from_an_off_loop_read(self):
        loop_thread = threading.get_ident()

        def worker_only(function):
            def call(*args, **kwargs):
                self.assertNotEqual(loop_thread, threading.get_ident())
                return function(*args, **kwargs)
            return call

        with TemporaryDirectory() as temp, WorldGraphStore(Path(temp) / 'persons.sqlite') as store:
            store.upsert_person('Owned profile', [1.0, 0.0, 0.0], caller_role='user', caller_principal_id='member')
            store.upsert_person('Legacy profile', [0.0, 1.0, 0.0], person_id='member')
            store.upsert_person('Another profile', [0.0, 0.0, 1.0], caller_role='user', caller_principal_id='other')
            hub = SimpleNamespace(
                wg=store,
                instance_id='person-list-fixture',
                capture_coherent_generations_and_read=worker_only(lambda read: (read(), 4, 0, 1)),
            )
            app = server.create_embodied_app(SimpleNamespace(cpu_exec=None), hub)
            handler = _route(app, '/api/persons', 'GET')
            with (
                patch.object(store, 'list_persons', side_effect=worker_only(store.list_persons)),
                patch.object(store, 'resolve_owned_person_ids', side_effect=worker_only(store.resolve_owned_person_ids)),
            ):
                member = await handler(_Request(auth_role='user', principal_id='member'))
                admin = await handler(_Request(auth_role='admin', principal_id='admin'))
            member_snapshot = json.loads(member.text)
            self.assertEqual(member_snapshot['instance_id'], hub.instance_id)
            self.assertEqual(member_snapshot['reset_generation'], 4)
            member_names = {row['display_name'] for row in member_snapshot['persons']}
            admin_names = {row['display_name'] for row in json.loads(admin.text)['persons']}
            self.assertEqual(member_names, {'Owned profile', 'Legacy profile'})
            self.assertEqual(admin_names, {'Owned profile', 'Legacy profile', 'Another profile'})

    async def test_rejected_hardware_patch_keeps_state_and_events_intact(self):
        hal = MockRobotHAL()
        events = []
        hal.subscribe_events(events.append)
        app = server.create_embodied_app(SimpleNamespace(cpu_exec=None), SimpleNamespace(hal=hal))
        handler = _route(app, '/api/hw/patch', 'POST')
        before = hal.get_hardware_snapshot()
        invalid = _Request({'battery_pct': 18, 'npu_main_temp_c': 'unavailable'}, auth_role='admin')
        rejected = await handler(invalid)
        self.assertEqual(rejected.status, 400)
        self.assertFalse(json.loads(rejected.text)['ok'])
        after = hal.get_hardware_snapshot()
        self.assertEqual(after.power, before.power)
        self.assertEqual(after.sensors_and_compute, before.sensors_and_compute)
        self.assertEqual(events, [])

        valid = _Request({'battery_pct': '18', 'npu_main_temp_c': 55.5, 'charging': False}, auth_role='admin')
        accepted = await handler(valid)
        self.assertEqual(accepted.status, 200)
        snapshot = json.loads(accepted.text)['snapshot']
        self.assertEqual(snapshot['power']['battery_pct'], 18)
        self.assertEqual(snapshot['sensors_and_compute']['npu_main_temp_c'], 55.5)
        self.assertEqual([event.code for event in events], ['LOW_BATTERY'])


if __name__ == "__main__":
    unittest.main()
