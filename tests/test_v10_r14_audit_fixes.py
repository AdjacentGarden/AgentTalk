"""Round 14 P0/P1 audit regressions."""
from __future__ import annotations

import asyncio
from datetime import datetime
import json
from pathlib import Path
import sys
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

from embodied_skill_runtime import async_orchestrator as orchestrator_runtime
from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.async_proactive_agent import AsyncProactiveAgent
from embodied_skill_runtime.embodied_memory_mixin import parse_due_timestamp
from embodied_skill_runtime.hal import HardwareSnapshot
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.proactive_agent import ProactiveController, WakeupPulse
from embodied_skill_runtime.reactive_planner import ReactivePlanner
from embodied_skill_runtime.skill_registry import SkillRouter
from embodied_skill_runtime.voiceprint_fusion import VoiceprintEngine, extract_deoverlapped_slices
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, ProactiveEvent, TaskFrame, WorldBlackboard, WorldGraphStore
from server import smart_duplex_embodied_server as server


class RuntimeGenerationAdmissionTests(unittest.TestCase):
    def test_admission_observes_published_generation_without_a_blackboard_lock(self):
        published = mock.Mock(return_value=4)
        locked = mock.Mock(side_effect=AssertionError("Admission must use the lock-free getter"))
        session = server.EmbodiedDuplexSession.__new__(server.EmbodiedDuplexSession)
        session.hub = SimpleNamespace(bb=SimpleNamespace(
            get_reset_generation_fast=published, get_reset_generation=locked,
        ))
        session.session_reset_gen = 2

        self.assertEqual(session._current_gen_pair(), (4, 2))
        self.assertFalse(session._is_gen_stale(4, 2))
        self.assertTrue(session._is_gen_stale(4, 1))

        published.return_value = 5
        self.assertTrue(session._is_gen_stale(4, 2))
        self.assertFalse(session._is_gen_stale(5, 2))
        locked.assert_not_called()


class FitnessTerminalAdmissionTests(unittest.TestCase):
    def test_edit_after_terminal_generation_is_refused(self):
        hal = MockRobotHAL(speed_scale=0.01)
        mutex = hal._lock
        on_unlock = None
        edits = []

        class TerminalProbe:
            def __enter__(self):
                mutex.acquire()

            def __exit__(self, *_exc):
                nonlocal on_unlock
                mutex.release()
                if on_unlock is not None:
                    callback, on_unlock = on_unlock, None
                    callback()

        hal._lock = TerminalProbe()

        def arm_boundary(*_args):
            nonlocal on_unlock
            on_unlock = lambda: edits.append(hal.fitness_update_target(2, expected_run_id="run"))

        result = hal.fitness_start(target_count=1, on_rep=arm_boundary, run_id="run")
        self.assertEqual(result["target_count"], 1)
        self.assertEqual(len(edits), 1)
        self.assertFalse(edits[0]["ok"])

    def test_edit_before_terminal_commit_changes_the_target(self):
        hal = MockRobotHAL(speed_scale=0.01)
        edits = []

        def extend_after_first_rep(count, *_args):
            if count == 1:
                edits.append(hal.fitness_update_target(2, expected_run_id="run"))

        result = hal.fitness_start(target_count=1, on_rep=extend_after_first_rep, run_id="run")
        self.assertTrue(edits[0]["ok"])
        self.assertEqual((result["count"], result["target_count"]), (2, 2))


class FallbackReminderCalendarTests(unittest.TestCase):
    def test_day_after_tomorrow_reaches_the_store_with_its_day(self):
        with WorldGraphStore(":memory:") as store:
            bb = WorldBlackboard(store, HardwareStateBlackboard())
            planner = ReactivePlanner(None, bb, store, SkillRouter())
            _reply, tasks, _rejected, _leases, _observe = planner.offline_fallback_plan(
                "后天晚上7点提醒我喝水", [], {},
            )
            reminder = next(task for task in tasks if task["tool"] == "reminder_manage")
        time_text = reminder["args"]["time_text"]
        self.assertEqual(time_text, "后天晚上7点")
        now = datetime(2026, 1, 5, 17).timestamp()
        due = datetime.fromtimestamp(parse_due_timestamp(time_text, now=now))
        self.assertEqual(due, datetime(2026, 1, 7, 19))

    def test_clock_minutes_are_not_a_relative_delay(self):
        now = datetime(2026, 1, 5, 17).timestamp()
        clock = parse_due_timestamp("明天早上8点30分", now=now)
        self.assertEqual(datetime.fromtimestamp(clock), datetime(2026, 1, 6, 8, 30))
        self.assertEqual(parse_due_timestamp("30分钟后", now=now), now + 1800)


class _Socket:
    def __init__(self):
        self.closed = False
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()
        self.sent = []

    async def prepare(self, _request):
        pass

    async def close(self, **_kwargs):
        self.closed = True

    async def send_json(self, frame):
        self.sent.append(frame)
        self.outgoing.put_nowait(frame)

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.incoming.get()

    async def wait_for_type(self, frame_type):
        while True:
            frame = await asyncio.wait_for(self.outgoing.get(), 1.0)
            if frame["type"] == frame_type:
                return frame


class Round14VoiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.socket = _Socket()
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        hardware = HardwareStateBlackboard()
        self.hub = SimpleNamespace(
            instance_id="offline", hw_bb=hardware, hal=MockRobotHAL(),
            wg=self.store, bb=WorldBlackboard(self.store, hardware),
            orch=SimpleNamespace(
                epoch_id=0, has_active_tasks=lambda: False,
                cleanup=SimpleNamespace(has_active_leases=lambda: False),
            ),
            proactive=SimpleNamespace(shell=SimpleNamespace(record_user_reaction=mock.Mock())),
            async_proactive=SimpleNamespace(touch_user_activity=mock.Mock()),
            current_gate_task_state=lambda *_: "无",
            should_promote_c_to_k=lambda _text: (False, ""),
            enqueue_memory_event=mock.Mock(), register_session=mock.Mock(), unregister_session=mock.Mock(),
        )
        self.engine = SimpleNamespace(
            active_sessions=set(), cpu_exec=None, fast_gpu_exec=None, voiceprint=None,
            new_pvad_session=lambda: None, qwen_model="offline", qwen_voice="offline",
            classify_gate_5state=lambda **_: ("C", {"C": 1.0, "K": 0.0}, 0.0),
        )
        self.session = server.EmbodiedDuplexSession(
            self.socket, self.engine, self.hub, asyncio.get_running_loop(), principal_id="resident",
        )
        self.session._run_text_turn_pipeline = mock.AsyncMock(side_effect=self._complete_turn)
        self.session._run_turn_pipeline = mock.AsyncMock(side_effect=self._complete_turn)
        self.session._push_robot_state = mock.AsyncMock()
        self.addAsyncCleanup(self._close_session)

    @staticmethod
    async def _complete_turn(turn, *_args, **_kwargs):
        turn.generating = False

    async def _close_session(self):
        self.session.closed = True
        await self.session.stop_background_loops()
        tasks = [*self.session._bg_tasks, *self.session._turn_tasks, *self.session._cancel_tasks]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.session.close_upstream()

    def _start_buffered_alert(self):
        alert = server.TurnPlayback(
            turn_id=1, priority_tag="P0", allow_while_muted=True, generating=False, last_sent_ack=1,
        )
        self.session.turn_counter = alert.turn_id
        self.session.ack_counter = alert.last_sent_ack
        self.session.current_turn = alert
        self.session.playout_end_mono = time.monotonic() + 5.0
        return alert

    async def test_active_alert_blocks_ordinary_output_until_playback_ack(self):
        alert = self._start_buffered_alert()
        session = self.session
        await session._start_text_turn("Typed reply", expected_replace_turn_id=alert.turn_id)
        wav = np.full(640, 0.1, dtype=np.float32)
        await session._dispatch_from_5state(
            "C", wav, "你好", [], proposal_id="__NO_PROPOSAL__", expected_replace_turn_id=alert.turn_id,
        )
        self.assertIsNone(await session._stop_conversational_playback(alert.turn_id))
        self.assertIs(session.current_turn, alert)
        self.assertFalse(alert.cancel_event.is_set())
        self.assertFalse(any(frame["type"] in ("cancel", "state") for frame in self.socket.sent))

        session.last_played_ack = alert.last_sent_ack
        await session._dispatch_from_5state(
            "C", wav, "你好", [], proposal_id="__NO_PROPOSAL__", expected_replace_turn_id=alert.turn_id,
        )
        self.assertEqual(session.current_turn.priority_tag, "P1")
        await session.current_turn.task
        session._run_turn_pipeline.assert_awaited_once()

    async def test_typed_unmute_defers_its_ack_until_alert_playback_finishes(self):
        alert = self._start_buffered_alert()
        self.session._set_voice_muted(True)
        self.session.start_background_loops = mock.Mock()
        app = server.create_embodied_app(self.engine, self.hub)
        handler = next(route.handler for route in app.router.routes() if route.resource.canonical == "/ws")
        request = SimpleNamespace(query={"video": "0"}, get=lambda _: None)
        with (
            mock.patch.object(server.web, "WebSocketResponse", return_value=self.socket),
            mock.patch.object(server, "EmbodiedDuplexSession", return_value=self.session),
        ):
            served = asyncio.create_task(handler(request))
            try:
                await self.socket.wait_for_type("ready")
                self.socket.incoming.put_nowait(SimpleNamespace(
                    type=WSMsgType.TEXT,
                    data=json.dumps({"type": "text_utterance", "text": "你可以说话了"}),
                ))
                self.assertFalse((await self.socket.wait_for_type("voice_mute_status"))["muted"])
                await self.socket.wait_for_type("input_text")
                await asyncio.wait_for(self.session._text_queue.join(), 1.0)
                self.assertIs(self.session.current_turn, alert)
                self.assertFalse(alert.cancel_event.is_set())
                self.session._run_text_turn_pipeline.assert_not_awaited()

                self.socket.incoming.put_nowait(SimpleNamespace(
                    type=WSMsgType.TEXT, data=json.dumps({"type": "played", "ack": alert.last_sent_ack}),
                ))
                await asyncio.wait_for(asyncio.gather(*tuple(self.session._bg_tasks)), 1.0)
                self.assertEqual(self.session.current_turn.priority_tag, "P2")
                await self.session.current_turn.task
                self.session._run_text_turn_pipeline.assert_awaited_once()
            finally:
                self.socket.incoming.put_nowait(SimpleNamespace(type=WSMsgType.CLOSE))
                await asyncio.wait_for(served, 1.0)

    async def test_cancelled_provider_releases_queued_notice_without_new_turn(self):
        session = self.session
        session.current_turn = server.TurnPlayback(turn_id=1, priority_tag="P1")
        upstream = SimpleNamespace(closed=False, send_json=mock.AsyncMock(), close=mock.AsyncMock())
        session.qwen_ws = upstream
        session._qwen_active_conn_gen = session._active_turn_conn_gen = 1
        session._active_turn_attempt_id = 1
        session.qwen_active_response_id = "offline-response"
        session.active_turn_queue = server.QwenResponseQueue()
        session.qwen_in_flight = True
        session.qwen_idle_event.clear()
        notice_started = asyncio.Event()
        session._call_start_text_turn = mock.AsyncMock(side_effect=lambda *_args, **_kwargs: notice_started.set())
        event = ProactiveEvent(seq=1, ts=time.time(), kind="FINAL_SUMMARY", text="Notice", priority="P1")
        session._arbiter_seq = server.enqueue_arbiter_event(session._arbiter_heap, session._arbiter_seq, event)
        session._arbiter_task = asyncio.create_task(session._arbiter_loop())

        with mock.patch.object(server.base_srv, "QWEN_CANCEL_GRACE_S", 0.03):
            self.assertTrue(await session.cancel_active_turn("pure_stop"))
            await asyncio.wait_for(notice_started.wait(), 1.0)
        upstream.send_json.assert_awaited_once_with({"type": "response.cancel"})
        upstream.close.assert_awaited_once()
        self.assertIsNone(session.qwen_ws)
        self.assertFalse(session.qwen_in_flight)

    async def test_expired_cancel_watchdog_leaves_successor_attempt_on_same_socket(self):
        session = self.session
        sent_cancel = asyncio.Event()
        upstream = SimpleNamespace(
            closed=False, close=mock.AsyncMock(),
            send_json=mock.AsyncMock(side_effect=lambda _payload: sent_cancel.set()),
        )
        session.qwen_ws = upstream
        session._qwen_active_conn_gen = session._active_turn_conn_gen = 1
        session._active_turn_attempt_id = 1
        session.qwen_active_response_id = "old-response"
        session.qwen_in_flight = True
        session.qwen_idle_event.clear()
        with mock.patch.object(server.base_srv, "QWEN_CANCEL_GRACE_S", 0.1):
            session._abandon_qwen_attempt(1, 1)
            await asyncio.wait_for(sent_cancel.wait(), 1.0)
            watchdog, = session._cancel_tasks
            session._active_turn_attempt_id = 2
            session.qwen_active_response_id = "successor-response"
            await asyncio.wait_for(watchdog, 1.0)

        upstream.close.assert_not_awaited()
        self.assertIs(session.qwen_ws, upstream)
        self.assertTrue(session.qwen_in_flight)

    async def test_unmatched_voice_uses_unknown_speaker_and_keeps_read_ttl_until_new_speech(self):
        enrolled_voice = [1.0] + [0.0] * 191
        unmatched_voice = [0.0, 1.0] + [0.0] * 190
        profile = self.store.upsert_person(
            "Resident", [1.0] + [0.0] * 511, voice_embedding=enrolled_voice,
            caller_role="user", caller_principal_id="resident",
        )
        session = self.session
        session.av_fusion.vp_engine = VoiceprintEngine(
            embed_fn=lambda pcm, _sr: enrolled_voice if pcm[0] > 0.0 else unmatched_voice,
        )

        async def speak(amplitude, turn_id):
            await session._evaluate_and_route(
                np.full(16000, amplitude, dtype=np.float32), is_prefix_probe=False, ai_speaking=False,
                epoch=1, delta_t_s=1.0, pre_sv=("你好", ["Speech"], 0.99), target_turn_id=turn_id,
            )
            await session.current_turn.task
            await asyncio.gather(*tuple(session._bg_tasks))

        await speak(0.1, 0)
        person_id = profile["person_id"]
        session._commit_visual_fusion_result({"cam_on": False, "people": []}, observed_speech=False)
        self.assertEqual(session._get_valid_speaker_snapshot()["speaker_ref"], person_id)
        self.assertEqual(self.hub.enqueue_memory_event.call_args.args[1]["speaker"], person_id)

        await speak(-0.1, session.current_turn.turn_id)
        self.assertEqual(session.current_turn.speaker_snap["speaker_ref"], "")
        self.assertEqual(self.hub.enqueue_memory_event.call_args.args[1]["speaker"], "")
        self.assertEqual(session._get_valid_speaker_snapshot()["speaker_ref"], "")

    async def test_identity_deletion_reads_off_loop_and_fences_revocation(self):
        profile = self.store.upsert_person(
            "Resident", [1.0, 0.0], caller_role="user", caller_principal_id="resident",
        )
        loop = asyncio.get_running_loop()
        loop_thread = threading.get_ident()
        lookup_started = asyncio.Event()
        finish_lookup = threading.Event()
        revoked = threading.Event()
        original_resolve = self.store.resolve_owned_person_ids

        def lookup(principal_id):
            self.assertNotEqual(threading.get_ident(), loop_thread)
            loop.call_soon_threadsafe(lookup_started.set)
            if not finish_lookup.wait(2.0):
                raise TimeoutError("ownership lookup was not released")
            return original_resolve(principal_id)

        with (
            mock.patch.object(self.store, "resolve_owned_person_ids", side_effect=lookup),
            mock.patch.object(self.store, "forget_person", wraps=self.store.forget_person) as forget,
            mock.patch.object(self.session, "is_auth_valid", side_effect=lambda: not revoked.is_set()),
        ):
            deleting = asyncio.create_task(self.session._dispatch_from_5state(
                "C", None, "忘掉我", [], proposal_id="__NO_PROPOSAL__",
            ))
            try:
                await asyncio.wait_for(lookup_started.wait(), 1.0)
                self.assertFalse(deleting.done())
                revoked.set()
            finally:
                finish_lookup.set()
                await asyncio.wait_for(deleting, 1.0)
            forget.assert_not_called()
        self.assertEqual(self.store.list_persons()[0]["person_id"], profile["person_id"])

        await self.session._dispatch_from_5state("C", None, "忘掉我", [], proposal_id="__NO_PROPOSAL__")
        self.assertEqual(self.store.list_persons(), [])
        await self.session.current_turn.task
        self.assertIn("已经帮你删掉", self.session._run_text_turn_pipeline.await_args.args[1])


class Round14FusionTests(unittest.TestCase):
    def test_observed_overlap_cannot_reenter_through_adjacent_solo_window(self):
        timeline = [
            {"ts": 0.02 + i * 0.165, "active_ids": ["a", "b"] if i in (4, 5) else ["a"]}
            for i in range(15)
        ]
        result = extract_deoverlapped_slices(list(range(2500)), sr=1000, speech_start_mono=0.0, lip_timeline=timeline)
        samples = result["solo_audio_by_track"]["a"]
        self.assertGreater(result["overlap_ratio"], 0.0)
        self.assertIn(100, samples)
        self.assertIn(1800, samples)
        self.assertNotIn(540, samples)


class _ReminderCancelPlanner:
    configured = True

    def __init__(self, reminder_id: str) -> None:
        self.reminder_id = reminder_id

    def chat_stream_lines(self, _messages, *, on_line, **_kwargs):
        on_line(json.dumps({
            "type": "task", "id": "cancel_reminder", "tool": "reminder_manage",
            "args": {"action": "cancel", "reminder_id": self.reminder_id},
        }))
        return "", {"ok": True}


class SliceBSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = WorldGraphStore(Path(temp.name) / "world.sqlite")
        self.addCleanup(self.store.close)
        self.hal = MockRobotHAL(speed_scale=0.03)
        hardware = HardwareStateBlackboard()
        self.bb = WorldBlackboard(self.store, hardware)
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, self.store, self.bb, hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def _suspended_frame(
        self, tool: str, args: dict, *, owner: str = "resident", role: str = "user",
        utterance: str = "继续此前的测试任务", reason: str = "SIDE_PREEMPT",
    ) -> TaskFrame:
        frame = TaskFrame(
            "test-frame", utterance, reason,
            nodes=[{"id": "remaining", "tool": tool, "args": args, "status": "PAUSED"}],
            checkpoints={"_caller": {"role": role, "principal_id": owner}},
        )
        self.assertIsNotNone(self.bb.push_task_frame(frame))
        return frame

    def _start_movie(self) -> None:
        result = self.orch.handle_utterance(
            "播放电影", async_mode=False, wait_timeout=4.0, caller_role="admin", caller_principal_id="admin",
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "playing")
        self.assertEqual(self.orch.cleanup.get_lease_owner("media_playing"), ("admin", "admin"))

    def test_resume_refusal_targets_requester_instead_of_current_epoch_owner(self) -> None:
        current = self.orch.handle_utterance(
            "开灯", async_mode=False, wait_timeout=4.0, caller_role="user", caller_principal_id="resident",
        )
        self.assertEqual(self.orch.get_epoch_owner(current["epoch_id"]), "resident")
        self.hal.patch_hardware({"back_cam_ok": False})
        frame = self._suspended_frame(
            "camera_capture", {"camera": "back"}, owner="admin", role="admin",
            utterance="Private sample recording", reason="USER_PAUSE",
        )

        result = self.orch.handle_utterance(
            "继续", caller_role="admin", caller_principal_id="admin",
            session_id="admin-session", origin_session_reset_gen=4,
        )
        self.assertEqual(result["mode"], "RESUME_BLOCKED", result)
        event = self.bb.proactive_events[-1]
        self.assertEqual(event.kind, "SAFETY_REFUSAL")
        self.assertIn(frame.original_utterance, event.text)
        self.assertIsNone(event.epoch_id)
        self.assertTrue(event.meta["scoped_to_requester"])
        self.assertEqual(event.meta["target_role"], "admin")
        self.assertEqual(event.meta["target_principal_id"], "admin")
        self.assertEqual(event.meta["target_session_id"], "admin-session")
        self.assertEqual(event.meta["target_session_reset_gen"], 4)
        self.assertEqual(event.meta["reset_generation"], self.bb.get_reset_generation())

    def test_automatic_resume_holds_conflicting_frame_without_releasing_foreign_movie(self) -> None:
        self._start_movie()
        frame = self._suspended_frame("navigate_to_room", {"room_name": "客厅"}, utterance="去客厅")
        side = self.orch.handle_utterance(
            "关灯", async_mode=False, wait_timeout=4.0, caller_role="user", caller_principal_id="resident",
        )

        final = side["final"]
        self.assertEqual(final["resume_decision"]["decision"], "HOLD", final)
        self.assertEqual(final["resume_decision"]["reason"], "hardware_session_occupied")
        self.assertEqual(self.orch.epoch_id, side["epoch_id"])
        self.assertEqual(frame.status, "SUSPENDED")
        event = next(e for e in reversed(self.bb.proactive_events) if e.kind == "FINAL_SUMMARY")
        self.assertEqual(event.meta["resume_decision"]["decision"], "HOLD")
        self.assertNotIn("接着继续", event.text)
        actuators = self.hal.get_hardware_snapshot().actuators
        self.assertEqual(actuators["projector_power"], "on")
        self.assertEqual(actuators["media_state"], "playing")
        self.assertEqual(self.orch.cleanup.get_lease_owner("media_playing"), ("admin", "admin"))

    def test_automatic_resume_keeps_unrelated_foreign_lease(self) -> None:
        self._start_movie()
        frame = self._suspended_frame("camera_capture", {"camera": "back"}, utterance="拍张照片")
        side = self.orch.handle_utterance(
            "关灯", async_mode=False, wait_timeout=4.0, caller_role="user", caller_principal_id="resident",
        )
        final = side["final"]
        self.assertEqual(frame.status, "RESUMED", final)
        self.assertGreater(final["epoch_id"], side["epoch_id"])
        self.assertEqual([(node["tool"], node["status"]) for node in final["nodes"]], [("camera_capture", "DONE")])
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "playing")
        self.assertEqual(self.orch.cleanup.get_lease_owner("media_playing"), ("admin", "admin"))

    def test_cancelled_pet_inspection_cannot_commit_temporary_light(self) -> None:
        did = "light_living_01"
        self.assertTrue(self.hal.set_iot_device(did, "off")["ok"])
        original_write_seq = self.hal.get_iot_write_seq(did)
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        original = self.hal.set_iot_device

        def delay_temporary_light(device_id, power, **kwargs):
            if device_id == did and power == "on":
                entered.set()
                if not release.wait(3):
                    raise AssertionError("Temporary light test did not release the fixture")
            return original(device_id, power, **kwargs)

        with patch.object(self.hal, "set_iot_device", side_effect=delay_temporary_light):
            queued = self.orch.handle_utterance(
                "找猫", caller_role="user", caller_principal_id="resident", wait_ack_timeout=2.0,
            )
            self.assertTrue(entered.wait(2), queued)
            try:
                result = self.orch.handle_utterance(
                    "猫别找了，其他任务继续", caller_role="user", caller_principal_id="resident",
                    wait_ack_timeout=2.0,
                )
                self.assertEqual(result["mode"], "PARTIAL_CANCEL", result)
                self.assertTrue(result["cancelled_ids"])
            finally:
                release.set()
            final = self.orch.wait_until_idle(timeout=4, expected_epoch=result["epoch_id"])

        self.assertTrue(final.get("partial_cancelled_all"), final)
        self.assertEqual(self.hal.get_iot_write_seq(did), original_write_seq)

    def test_session_reset_prevents_pending_reminder_cancel(self) -> None:
        reminder = self.store.add_reminder(
            "Local fixture", time_text="5分钟后", caller_role="user", caller_principal_id="resident",
        )
        self.orch.llm = _ReminderCancelPlanner(reminder["id"])
        entered, release, invalidated = threading.Event(), threading.Event(), threading.Event()
        self.addCleanup(release.set)
        original = self.store.cancel_reminder

        def delay_cancel(*args, **kwargs):
            entered.set()
            if not release.wait(3):
                raise AssertionError("Reminder cancel test did not release the fixture")
            return original(*args, **kwargs)

        with patch.object(self.store, "cancel_reminder", side_effect=delay_cancel):
            queued = self.orch.handle_utterance(
                "取消提醒", caller_role="user", caller_principal_id="resident",
                session_id="resident-session", origin_session_reset_gen=0, abort_check=invalidated.is_set,
                wait_ack_timeout=2.0,
            )
            self.assertTrue(entered.wait(2), queued)
            invalidated.set()
            release.set()
            final = self.orch.wait_until_idle(timeout=4, expected_epoch=queued["epoch_id"])

        self.assertTrue(final.get("cancelled"), final)
        stored = self.store.list_reminders(caller_role="user", caller_principal_id="resident")
        self.assertEqual([item["id"] for item in stored], [reminder["id"]])

    def test_reminder_cancel_rolls_back_after_transaction_loses_admission(self) -> None:
        reminder = self.store.add_reminder("Local commit fixture", time_text="5分钟后")
        generation = self.store.get_memory_generation()
        checks = iter((True, False))

        cancelled = self.store.cancel_reminder(reminder["id"], can_commit=lambda: next(checks))

        self.assertEqual(cancelled.get("aborted"), "request_cancelled", cancelled)
        self.assertEqual(self.store.get_memory_generation(), generation)
        self.assertEqual([item["id"] for item in self.store.list_reminders()], [reminder["id"]])

    def test_scheduled_proactive_write_rechecks_window_at_commit(self) -> None:
        did = "light_living_01"
        grant = self.store.upsert_autonomy_grant(
            "scheduled-light", "Scheduled fixture", allowed_tools=["iot_set_device"], room_scope="客厅",
            target_dids=[did], allowed_actions=["off"], trigger_condition="scheduled_time",
            time_window={"start_hour": 12, "end_hour": 12},
            caller_role="user", caller_principal_id="resident", person_id="resident",
        )
        self.assertTrue(grant["ok"], grant)
        controller = ProactiveController(
            self.store, self.bb, orch=self.orch,
            reasoner_fn=lambda *_args: {
                "decision": "ACT", "topic_key": "scheduled-fixture", "action_goal": "关闭客厅灯",
                "action_tasks": [{"tool": "iot_set_device", "args": {"did": did, "power": "off"}}],
            },
        )
        wall = datetime(2026, 12, 2, 12, 0, 59).timestamp()
        clock = SimpleNamespace(time=lambda: wall)
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        original = self.hal.set_iot_device

        def delay_commit(*args, **kwargs):
            event = kwargs["cancel_event"]

            def wait(_timeout=None):
                entered.set()
                if not release.wait(3):
                    raise AssertionError("Authorization window test did not release the fixture")
                return event.is_set()

            with patch.object(event, "wait", side_effect=wait):
                return original(*args, **kwargs)

        with patch.object(self.hal, "set_iot_device", side_effect=delay_commit):
            with patch.object(orchestrator_runtime, "time", clock):
                out = controller.evaluate_pulse(
                    WakeupPulse(source="ambient_heartbeat", summary="Scheduled fixture"),
                    owner_principal_id="resident", now=wall,
                )
                result = out["result"]
                self.assertEqual(result["action"], "EXECUTED", result)
                self.assertTrue(entered.wait(2), result)
                epoch = result["exec_result"]["epoch_id"]
                with self.orch._state_lock:
                    finished = self.orch._epoch_done_events[epoch]
                wall += 1
                release.set()
                self.assertTrue(finished.wait(4))

        final = self.orch.wait_until_idle(timeout=4, expected_epoch=epoch)
        self.assertEqual(final["nodes"][0]["status"], "CANCELLED")
        self.assertEqual(next(device["power"] for device in self.hal.list_iot_devices() if device["did"] == did), "on")


class PresenceAndSightingMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db_path = Path(directory.name) / "memory.sqlite"
        self.store = WorldGraphStore(self.db_path)
        self.addCleanup(self.store.close)

    def test_wipe_rejects_a_sighting_captured_before_it_and_allows_a_fresh_sighting(self) -> None:
        saved = self.store.upsert_person("Resident", [1.0] * 8)
        person_id = saved["person_id"]
        hal = MockRobotHAL(speed_scale=0.01)
        hw = HardwareStateBlackboard()
        hw.update_snapshot(hal.get_hardware_snapshot())
        bb = WorldBlackboard(self.store, hw)
        controller = ProactiveController(self.store, bb)
        first_capture = True

        def read_presence() -> dict:
            nonlocal first_capture
            presence = {"has_sessions": True, "cam_on": True, "visual_present": [person_id]}
            if first_capture:
                first_capture = False
                runtime_generation = bb.begin_reset_barrier()
                self.store.reset_learned_memory()
                bb.finish_reset_runtime(runtime_generation)
                agent.reset()
            return presence

        agent = AsyncProactiveAgent(
            controller=controller,
            hw_bb=hw,
            bb=bb,
            context_provider=read_presence,
            on_memory_event=self.store.enqueue_memory_event,
            memory_reset_generation_fn=self.store.get_reset_epoch_generation_fast,
        )
        observed_at = time.time()
        agent.run_single_tick(now_mono=100.0, now_wall=observed_at)
        self.assertEqual(self.store.count_pending_inbox(), 0)
        self.assertEqual(self.store.get_person_profile(person_id)["last_room"], "")

        agent.run_single_tick(now_mono=101.0, now_wall=observed_at + 1)
        events = self.store.fetch_pending_inbox_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["ts"], observed_at + 1)
        with WorldGraphStore(self.db_path) as worker_store:
            self.assertEqual(AsyncMemoryProcessor(worker_store, use_llm=False).process_pending_batch()["processed"], 1)
        self.assertEqual(self.store.get_person_profile(person_id)["last_room"], "客厅")

    def test_mock_hal_pet_receipts_persist_only_detected_sightings(self) -> None:
        hal = MockRobotHAL(speed_scale=0.01)
        absent = hal.inspect_pet_here(room_name="客厅")
        self.assertIs(absent["pet_detected"], False)
        self.assertTrue(hal.nav_goto(3.2, 1.6, -0.3, room_name="卧室", wait=True)["ok"])
        found = hal.inspect_pet_here(room_name="卧室")
        self.assertIs(found["pet_detected"], True)
        self.assertNotIn("found", found)
        absent["found"] = True
        legacy = {"ok": True, "found": True, "room": "书房", "pet_name": "Legacy Pet"}
        for receipt in (absent, found, legacy):
            self.store.enqueue_memory_event(
                "task_receipt",
                {"tool": "inspect_pet_here", "ok": receipt["ok"], "room_name": receipt["room"], "receipt": receipt},
            )

        with WorldGraphStore(self.db_path) as worker_store:
            self.assertEqual(AsyncMemoryProcessor(worker_store, use_llm=False).process_pending_batch()["processed"], 3)
        pet = self.store.get_pet("豆豆")
        self.assertEqual(pet["last_room"], "卧室")
        self.assertEqual(pet["room_freq"], {"卧室": 1})
        self.assertEqual(self.store.get_pet("Legacy Pet")["last_room"], "书房")

    def test_return_episode_retains_profile_owner_and_legacy_visibility(self) -> None:
        owned_id = self.store.upsert_person(
            "Private Resident", [1.0] * 8, caller_role="user", caller_principal_id="resident",
        )["person_id"]
        legacy_id = self.store.upsert_person("Legacy Resident", [1.0, -1.0] * 4)["person_id"]
        observed_at = time.time()
        self.store._conn.execute("UPDATE person_memory SET last_seen_at = ?", (observed_at - 7200,))
        self.store._conn.commit()
        self.store.add_episode("Existing unscoped encounter", actors=["Private Resident"], ts=observed_at - 1)
        for person_id in (owned_id, legacy_id):
            self.store.enqueue_memory_event(
                "vision_person_seen", {"person_id": person_id, "room_name": "书房"}, ts=observed_at,
            )

        with WorldGraphStore(self.db_path) as worker_store:
            self.assertEqual(AsyncMemoryProcessor(worker_store, use_llm=False).process_pending_batch()["processed"], 2)
        own_history = self.store.query_memory(domain="episode", caller_role="user", caller_principal_id="resident")["episodes"]
        self.assertEqual(len(own_history), 1)
        self.assertEqual(own_history[0]["owner_principal_id"], "resident")
        self.assertEqual(own_history[0]["actors"], [owned_id])
        other_history = self.store.query_memory(domain="episode", caller_role="user", caller_principal_id="another")["episodes"]
        self.assertEqual(other_history, [])

        admin_history = self.store.list_recent_episodes()
        self.assertEqual(len(admin_history), 3)
        legacy_return = next(episode for episode in admin_history if episode["actors"] == ["Legacy Resident"])
        self.assertEqual(legacy_return["owner_principal_id"], "")
        self.assertNotIn("owner_principal_id", self.store.get_person_profile(owned_id))


class _R14ServiceRequest(dict):
    method = "POST"

    def __init__(self, body):
        super().__init__(
            principal_id="api_user",
            auth_role="user",
            auth_jti="request-session",
            auth_expires_at=1.0,
            auth_cred_version="test-version",
        )
        self.body = body

    async def json(self):
        return self.body


class _R14TurnAdmission:
    def __init__(self):
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()

    async def __aenter__(self):
        self.waiting.set()
        await self.release.wait()

    async def __aexit__(self, *_exc):
        return None


class Round14ServiceDispatchTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.loop = asyncio.get_running_loop()
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.request_current = threading.Event()
        self.request_current.set()
        self.engine = SimpleNamespace(
            cpu_exec=None,
            fast_gpu_exec=None,
            classify_gate_5state=Mock(return_value=("C", {"C": 1.0, "K": 0.0}, 1.0)),
        )
        self.hub = server.EmbodiedRuntimeHub.__new__(server.EmbodiedRuntimeHub)
        self.hub.auth = SimpleNamespace(
            is_jti_active_cached=lambda *_claims: self.request_current.is_set(),
            is_jti_active=lambda *_claims: self.request_current.is_set(),
        )
        self.hub.wg = self.store
        self.hub.bb = SimpleNamespace(
            get_reset_generation=lambda: 1,
            get_pending_proposal=lambda: None,
            get_pending_identity_bind=lambda **_kw: None,
            clear_pending_identity_bind=Mock(),
            has_awaiting_resume_confirm=lambda: False,
            has_resumable_frame=lambda **_kw: False,
        )
        self.hub.hw_bb = HardwareStateBlackboard()
        self.hub.hal = SimpleNamespace()
        self.hub.orch = SimpleNamespace(
            has_active_tasks=lambda: False,
            cleanup=SimpleNamespace(has_active_leases=lambda: False),
        )
        self.hub.async_proactive = SimpleNamespace(touch_user_activity=Mock())
        self.hub.proactive = SimpleNamespace(shell=SimpleNamespace(record_user_reaction=Mock()))
        self.hub.enqueue_memory_event = Mock(return_value=1)
        self.hub.current_gate_task_state = lambda *_args: "无"
        self.hub.should_promote_c_to_k = lambda _text: (False, "")
        self.hub.state_after_utterance = Mock(return_value={"instance_id": "test-instance", "reset_generation": 1})

        self.session = server.EmbodiedDuplexSession.__new__(server.EmbodiedDuplexSession)
        self.session.hub = self.hub
        self.session.loop = self.loop
        self.session.engine = self.engine
        self.session.session_id = "test-session"
        self.session.principal_id = "api_user"
        self.session.session_reset_gen = 0
        self.session.closed = False
        self.session.video_enabled = False
        self.session._reset_in_progress = False
        self.session._biometric_write_gate = threading.Lock()
        self.session._biometric_writes = set()
        self.session._bg_tasks = set()
        self.session._turn_tasks = set()
        self.session.turn_counter = 0
        self.session.current_turn = None
        self.session.send_json = AsyncMock()
        self.session._get_valid_speaker_snapshot = Mock(return_value={})
        self.session._push_robot_state = AsyncMock()
        self.session._run_text_turn_pipeline = AsyncMock()
        self.session._append_history_entry = Mock()
        self.hub.get_session_by_id = lambda sid: self.session if sid == self.session.session_id else None

        app = server.create_embodied_app(self.engine, self.hub)
        self.handler = next(
            route.handler for route in app.router.routes()
            if route.resource.canonical == "/api/utterance" and route.method == "POST"
        )
        self.error_middleware = app.middlewares[1]

    async def request(self, text, *, bound=True):
        body = {"text": text}
        if bound:
            body["session_id"] = self.session.session_id
        return await self.error_middleware(_R14ServiceRequest(body), self.handler)

    async def test_dispatch_rejects_a_session_already_resetting(self):
        self.session._reset_in_progress = True
        self.session.session_reset_gen = 1
        response = await self.request("你好")
        self.assertEqual(response.status, 409)
        self.assertEqual(json.loads(response.text)["dropped"], "reset_during_dispatch")
        self.engine.classify_gate_5state.assert_not_called()
        self.session.send_json.assert_not_awaited()

    async def test_reset_while_bound_text_waits_for_turn_admission_is_reported(self):
        admission = _R14TurnAdmission()
        self.session._turn_switch_lock = admission
        operation = asyncio.create_task(self.request("你好"))
        try:
            await asyncio.wait_for(admission.waiting.wait(), timeout=2)
            self.session._reset_in_progress = True
            self.session.session_reset_gen += 1
        finally:
            admission.release.set()
            response = await asyncio.wait_for(operation, timeout=2)
        self.assertEqual(response.status, 409)
        self.assertEqual(json.loads(response.text)["dropped"], "reset_during_dispatch")
        self.assertIsNone(self.session.current_turn)
        self.hub.enqueue_memory_event.assert_not_called()
        self.assertFalse(any(call.args[0]["type"] == "input_text" for call in self.session.send_json.await_args_list))

    async def test_request_authority_is_rechecked_at_turn_admission(self):
        admission = _R14TurnAdmission()
        self.session._turn_switch_lock = admission
        operation = asyncio.create_task(self.request("你好"))
        try:
            await asyncio.wait_for(admission.waiting.wait(), timeout=2)
            self.request_current.clear()
        finally:
            admission.release.set()
            response = await asyncio.wait_for(operation, timeout=2)
        self.assertEqual(response.status, 401)
        self.assertEqual(json.loads(response.text)["error"], "authentication_expired")
        self.assertTrue(self.session.is_auth_valid())
        self.assertIsNone(self.session.current_turn)
        self.hub.enqueue_memory_event.assert_not_called()
        self.assertFalse(any(call.args[0]["type"] == "input_text" for call in self.session.send_json.await_args_list))

    async def test_legacy_bound_session_without_admission_result_still_dispatches(self):
        dispatched = []

        async def legacy_dispatch(gate, waveform, text, keyframes, *, proposal_id):
            dispatched.append((gate, waveform, text, keyframes, proposal_id))

        self.session._dispatch_from_5state = legacy_dispatch
        response = await self.request("你好")
        self.assertEqual(response.status, 200)
        self.assertEqual(dispatched, [("C", None, "你好", [], "__NO_PROPOSAL__")])
        self.session.send_json.assert_awaited_once()

    async def test_worker_rejection_reaches_bound_rest_response(self):
        self.engine.classify_gate_5state.return_value = ("K", {"C": 0.0, "K": 1.0}, 1.0)
        queued = asyncio.Event()
        release = threading.Event()

        def handle_utterance(_text, *, abort_check, **_kwargs):
            self.loop.call_soon_threadsafe(queued.set)
            if not release.wait(timeout=3):
                raise AssertionError("Test did not release the command worker")
            return {"ok": False, "dropped": "reset_before_utterance"} if abort_check() else {"ok": True}

        self.hub.orch.handle_utterance = handle_utterance
        operation = asyncio.create_task(self.request("查一下记忆"))
        try:
            await asyncio.wait_for(queued.wait(), timeout=2)
            self.session.session_reset_gen += 1
        finally:
            release.set()
            response = await asyncio.wait_for(operation, timeout=2)
        self.assertEqual(response.status, 409)
        self.assertEqual(json.loads(response.text)["dropped"], "reset_during_dispatch")
        self.hub.enqueue_memory_event.assert_not_called()
        self.session._append_history_entry.assert_not_called()

    def enrollment_result(self, *, display_name, session_write_fence, **_kw):
        person = self.store.upsert_person(
            display_name, [1.0, 0.0], caller_role="user",
            caller_principal_id=self.session.principal_id, session_write_fence=session_write_fence,
        )
        return {"ok": bool(person.get("person_id")), "person": person}

    def attach_enrollment_tracker(self, bind):
        self.session.video_enabled = True
        self.session.visual_tracker = SimpleNamespace(
            get_generation=lambda: 1,
            select_keyframes=lambda *_args, **_kwargs: [],
            bind_person_from_live_view=bind,
        )

    async def test_enrollment_checks_originating_login_inside_write_transaction(self):
        self.attach_enrollment_tracker(self.enrollment_result)
        writing = asyncio.Event()
        release = threading.Event()
        begin_transaction = self.store._begin_tx_if_needed_locked

        def start_transaction():
            begin_transaction()
            self.loop.call_soon_threadsafe(writing.set)
            if not release.wait(timeout=3):
                raise AssertionError("Test did not release the SQLite writer")

        with patch.object(self.store, "_begin_tx_if_needed_locked", side_effect=start_transaction):
            operation = asyncio.create_task(self.request("左边的是小明"))
            try:
                await asyncio.wait_for(writing.wait(), timeout=2)
                self.request_current.clear()
            finally:
                release.set()
                response = await asyncio.wait_for(operation, timeout=2)
        self.assertEqual(response.status, 401)
        self.assertTrue(self.session.is_auth_valid())
        self.assertEqual(self.store.list_persons(), [])
        self.assertEqual(self.session._biometric_writes, set())

    async def test_completed_enrollment_is_still_accepted_after_request_expires(self):
        def enroll_and_expire(**kwargs):
            result = self.enrollment_result(**kwargs)
            self.request_current.clear()
            return result

        self.attach_enrollment_tracker(enroll_and_expire)
        response = await self.request("左边的是小明")
        payload = json.loads(response.text)
        self.assertEqual(response.status, 200)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["snapshot_pending"])
        self.assertEqual([person["display_name"] for person in self.store.list_persons()], ["小明"])
        self.session.send_json.assert_not_awaited()
        self.hub.state_after_utterance.assert_not_called()

    async def test_hardware_reply_scopes_ownership_on_the_worker(self):
        loop_thread = threading.get_ident()
        self.hub.hal.get_hardware_snapshot = lambda: HardwareSnapshot(
            ts=1.0,
            actuators={"media_state": "playing", "media_title": "Private title", "_media_title_owner": "admin"},
        )

        def dag_for(role, principal_id):
            self.assertNotEqual(threading.get_ident(), loop_thread)
            self.assertEqual((role, principal_id), ("user", "api_user"))
            return {}

        self.hub.orch.get_dag_snapshot = dag_for
        resolve_owners = self.store.resolve_owned_person_ids

        def resolve_on_worker(principal_id):
            self.assertNotEqual(threading.get_ident(), loop_thread)
            return resolve_owners(principal_id)

        with patch.object(self.store, "resolve_owned_person_ids", side_effect=resolve_on_worker) as scoped:
            response = await self.request("硬件状态", bound=False)
        self.assertEqual(response.status, 200)
        payload = json.loads(response.text)
        self.assertEqual(payload["route"], "HW_STATE_FAST_QUERY")
        self.assertIn("playing", payload["reply"])
        self.assertNotIn("Private title", payload["reply"])
        scoped.assert_called_once_with("api_user")


if __name__ == "__main__":
    unittest.main()
