"""Round-20 P0/P1 audit regressions."""
from __future__ import annotations


import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta
from itertools import count
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import tempfile
from threading import Event
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.async_proactive_agent import AsyncProactiveAgent
from embodied_skill_runtime.embodied_memory_mixin import parse_due_timestamp
from embodied_skill_runtime.intent_router import IntentRouter
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.proactive_agent import ProactiveController, ProactiveDecision
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, WorldBlackboard, WorldGraphStore
from server import smart_duplex_embodied_server as server
from test_v10_r5_audit_fixes import _DummyEngine, _FakeWS


class Round20OfflineIntentTests(unittest.TestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hal = MockRobotHAL(speed_scale=0.02)
        hw = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, hw)
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, self.store, self.board, hw, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def _submit(self, utterance, *, async_mode=False):
        result = self.orch.handle_utterance(
            utterance, async_mode=async_mode, wait_timeout=5,
            caller_role="user", caller_principal_id="resident",
        )
        self.assertTrue(result["ok"], result)
        return result

    def _plan(self, utterance):
        _, tasks, rejected, _, _ = self.orch.planner.offline_fallback_plan(
            utterance, self.hal.list_iot_devices(), self.hal.get_hardware_snapshot().to_dict(),
        )
        self.assertEqual(rejected, [])
        return tasks

    @contextmanager
    def _running_recording(self):
        started = threading.Event()
        release = threading.Event()
        record = self.hal.camera_record

        def record_after_release(*args, **kwargs):
            started.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release recording")
            return record(*args, **kwargs)

        with patch.object(self.hal, "camera_record", side_effect=record_after_release):
            try:
                self._submit("请用后摄录一段三秒视频", async_mode=True)
                self.assertTrue(started.wait(2))
                yield
            finally:
                release.set()
                self.orch.wait_until_idle(timeout=3)

    def test_speaker_unmute_preserves_ongoing_projection(self):
        self._submit("播放电影")
        self.assertTrue(self.orch.wait_until_idle(timeout=3))
        before = self.hal.get_hardware_snapshot().actuators
        self.assertEqual(before["media_state"], "playing")
        self.assertTrue(self.hal.set_audio_volume("mute")["muted"])
        self._submit("取消静音")
        self.assertTrue(self.orch.wait_until_idle(timeout=3))
        after = self.hal.get_hardware_snapshot().actuators
        self.assertFalse(after["muted"])
        self.assertEqual(after["media_state"], "playing")
        self.assertEqual(after["media_title"], before["media_title"])
        self.assertEqual(after["projector_power"], "on")

    def test_speaker_unmute_preserves_a_running_task(self):
        self.assertTrue(self.hal.set_audio_volume("mute")["muted"])
        unmuted = threading.Event()
        volume = self.hal.set_audio_volume

        def set_volume(*args, **kwargs):
            result = volume(*args, **kwargs)
            if result.get("ok") and result["action"] == "unmute":
                unmuted.set()
            return result

        with self._running_recording(), patch.object(self.hal, "set_audio_volume", side_effect=set_volume):
            self._submit("取消静音", async_mode=True)
            self.assertTrue(unmuted.wait(2))
            nodes = self.orch.get_dag_snapshot()["nodes"]
            recording = next(node for node in nodes if node["tool"] == "camera_record")
            self.assertEqual(recording["status"], "RUNNING")

    def test_reminder_subjects_never_admit_immediate_activities(self):
        subjects = ("做十个深蹲", "去书房", "打开客厅灯", "播放电影", "关掉投影", "取消播放", "现在打开灯")
        for subject in subjects:
            with self.subTest(subject=subject):
                [reminder] = self._plan(f"十分钟后，提醒我，{subject}")
                self.assertEqual(reminder["tool"], "reminder_manage")
                self.assertEqual(reminder["args"]["action"], "add")
                self.assertEqual(reminder["args"]["time_text"], "十分钟后")
                self.assertIn(subject, reminder["args"]["title"])

    def test_follow_speed_reflex_ignores_the_subject_of_a_reminder(self):
        snapshot = {"mobility": {"motion_mode": "FOLLOW"}}
        reminder = IntentRouter.route("提醒我慢一点", snapshot, has_active_tasks=True, gate_label="K")
        self.assertEqual(reminder.route, "EMBODIED_SKILL_DAG")
        self.assertIsNone(reminder.reflex_action)
        self.assertEqual(IntentRouter.route("慢一点", snapshot, has_active_tasks=True).reflex_action, "SLOW_DOWN")

    def test_independent_immediate_action_survives_before_or_after_reminder(self):
        for utterance in (
            "先打开客厅灯，十分钟后提醒我做深蹲",
            "十分钟后提醒我做深蹲，另外现在打开客厅灯",
        ):
            with self.subTest(utterance=utterance):
                tasks = self._plan(utterance)
                self.assertEqual({task["tool"] for task in tasks}, {"iot_set_device", "reminder_manage"})
                reminder = next(task for task in tasks if task["tool"] == "reminder_manage")
                self.assertNotIn("打开客厅灯", reminder["args"]["title"])

    def test_one_time_reminder_preserves_the_spoken_date_and_clock(self):
        for utterance in ("明天早上八点提醒我喂猫", "明天早上八点，帮我提醒我喝水"):
            with self.subTest(utterance=utterance):
                [reminder] = self._plan(utterance)
                self.assertEqual(reminder["tool"], "reminder_manage")
                when = reminder["args"]["time_text"]
                self.assertEqual(when, "明天早上八点")
                due = parse_due_timestamp(when, now=datetime(2026, 5, 5, 13, 0).timestamp())
                self.assertEqual(datetime.fromtimestamp(due), datetime(2026, 5, 6, 8, 0))

    def test_unresolved_reminder_date_or_clock_asks_for_clarification(self):
        for utterance in ("明天早上提醒我喝水", "下周一早上八点提醒我喝水", "明天，提醒我喝水"):
            with self.subTest(utterance=utterance):
                [question] = self._plan(utterance)
                self.assertEqual(question["tool"], "suspend_goal_and_ask")
                self.assertIn("几点", question["args"]["spoken_reply"])

    def test_chassis_fault_checkpoints_following_and_leaves_recording_running(self):
        self._submit("跟着我走")
        self.assertTrue(self.orch.wait_until_idle(timeout=3))
        self.assertTrue(self.hal.is_moving())
        with self._running_recording():
            self.assertGreater(self.orch.cleanup.get_lease_token("following"), 0)
            self.hal.inject_fault("wheel_lock", {"locked": True})
            nodes = self.orch.get_dag_snapshot()["nodes"]
            recording = next(node for node in nodes if node["tool"] == "camera_record")
            self.assertEqual(recording["status"], "RUNNING")
            self.assertFalse(self.hal.is_moving())
            [frame] = self.board.iter_active_task_frames()
            self.assertEqual(frame.pause_reason, "HW_FAULT")
            self.assertEqual(frame.checkpoints["_caller"]["principal_id"], "resident")
            self.assertEqual([node["tool"] for node in frame.remaining_nodes()], ["start_follow_user"])


class Round20MemoryWriteTests(unittest.IsolatedAsyncioTestCase):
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

    def _node(self, utterance):
        orch = self.hub.orch
        _, tasks, _, _, _ = orch.planner.offline_fallback_plan(utterance, [], {})
        task = next(task for task in tasks if task["tool"] == "autonomy_grant_manage")
        return self._make_session_node(task, utterance)

    def _make_session_node(self, task, utterance):
        orch = self.hub.orch
        runtime_gen, session_gen = self.session._current_gen_pair()
        return orch._make_dag_node(
            task, 0, orch.epoch_id, utterance=utterance, origin_session_id=self.session.session_id,
            caller_role="user", caller_principal_id="resident",
            abort_check=lambda: self.session._session_dispatch_stale(runtime_gen, session_gen),
        )

    def _profile_node(self, domain):
        entity = {"person": "我", "pet": "豆豆", "scene": "projection"}[domain]
        return self._make_session_node({
            "id": "remember",
            "tool": "memory_upsert",
            "args": {"domain": domain, "entity": entity, "key": "偏好", "value": "安静"},
        }, "记住这个偏好")

    def _start_work(self, node):
        return self.loop.run_in_executor(self.engine.cpu_exec, self.hub.orch._execute_node_work, node)

    def _finish_reset(self, generation, captured):
        return self.session.finish_session_reset(
            self.hub.bb.get_reset_generation(), 1, expected_sgen=generation, captured_tasks=captured,
        )

    async def _reset_before_write(self, node):
        waiting = asyncio.Event()
        release = threading.Event()
        begin_tx = self.hub.wg._begin_tx_if_needed_locked

        def wait_for_reset():
            self.loop.call_soon_threadsafe(waiting.set)
            if not release.wait(4):
                raise TimeoutError("Test did not release grant writer")
            begin_tx()

        with patch.object(self.hub.wg, "_begin_tx_if_needed_locked", side_effect=wait_for_reset):
            work = self._start_work(node)
            try:
                await asyncio.wait_for(waiting.wait(), 2)
                generation, captured = self.session.begin_session_reset()
                self.assertFalse(self.session._reset_biometric_writes[generation])
                await asyncio.wait_for(self._finish_reset(generation, captured), 2)
            finally:
                release.set()
                result = await asyncio.wait_for(work, 3)
        return result

    async def test_reset_invalidates_a_waiting_autonomy_grant(self):
        result = await self._reset_before_write(self._node("每天晚上八点自动播放电影"))
        self.assertTrue(result["cancelled"], result)
        self.assertEqual(self.hub.wg.list_autonomy_grants(), [])

    async def _reset_during_commit(self, node):
        committing = asyncio.Event()
        release = threading.Event()
        commit = self.hub.wg._commit_if_not_batched_locked
        cleanup = None

        def hold_commit():
            self.loop.call_soon_threadsafe(committing.set)
            if not release.wait(4):
                raise TimeoutError("Test did not release grant revocation")
            commit()

        with patch.object(self.hub.wg, "_commit_if_not_batched_locked", side_effect=hold_commit):
            work = self._start_work(node)
            try:
                await asyncio.wait_for(committing.wait(), 2)
                generation, captured = self.session.begin_session_reset()
                self.assertEqual(len(self.session._reset_biometric_writes[generation]), 1)
                cleanup = asyncio.create_task(self._finish_reset(generation, captured))
                await asyncio.sleep(0)
                self.assertFalse(cleanup.done())
            finally:
                release.set()
                result = await asyncio.wait_for(work, 3)
                if cleanup is not None:
                    await asyncio.wait_for(cleanup, 3)
        return result

    async def test_reset_drains_an_admitted_autonomy_revocation(self):
        created = await self._start_work(self._node("每天晚上八点自动播放电影"))
        self.assertTrue(created["ok"], created)
        result = await self._reset_during_commit(self._node("撤销自动播放电影的授权"))
        self.assertTrue(result["revoked"], result)
        self.assertEqual(self.hub.wg.list_autonomy_grants(), [])

    async def test_reset_invalidates_pending_person_pet_and_scene_writes(self):
        for domain in ("person", "pet", "scene"):
            with self.subTest(domain=domain):
                result = await self._reset_before_write(self._profile_node(domain))
                self.assertFalse(result["ok"], result)
                self.assertEqual(result["aborted"], "request_cancelled")
        store = self.hub.wg
        self.assertEqual(store.list_persons(), [])
        self.assertIsNone(store.get_pet("豆豆"))
        self.assertEqual(store.get_scene_preferences("projection", owner_scope="resident"), {})

    async def test_reset_drains_an_admitted_scene_write(self):
        result = await self._reset_during_commit(self._profile_node("scene"))
        self.assertTrue(result["ok"], result)
        profile = self.hub.wg.get_scene_preferences("projection", owner_scope="resident")
        self.assertEqual(profile["偏好"]["value"], "安静")


class Round20VoiceCaptureTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.loop = asyncio.get_running_loop()
        self.engine = _DummyEngine(self.loop)
        self.addCleanup(self.engine.shutdown)
        self.hal = MockRobotHAL(speed_scale=0.02)
        with (
            patch.dict(os.environ, {"EMBODIED_ASYNC_MEMORY_DAEMON": "0"}),
            patch.object(server, "CloudPlannerClient", return_value=SimpleNamespace(configured=False)),
            patch.object(server, "DeepSeekFlashClient", return_value=SimpleNamespace(configured=False)),
        ):
            self.hub = server.EmbodiedRuntimeHub(
                hal=self.hal, db_path=Path(directory.name) / "memory.sqlite",
                auth_store_path=Path(directory.name) / "local-auth.json",
            )
        self.addCleanup(self.hub.shutdown)
        self.socket = _FakeWS()
        self.session = server.EmbodiedDuplexSession(
            self.socket, self.engine, self.hub, self.loop, principal_id="resident",
        )
        self.session._pvad_step = lambda frame: float(np.max(np.abs(frame)) > 0.01)
        self.text_turn = AsyncMock(return_value=True)

        async def start_text_turn(prompt, **kwargs):
            return await self.text_turn(prompt, **kwargs)

        self.session._start_text_turn = start_text_turn

    async def _feed_voice(self):
        sample_times = np.arange(16 * server.base_srv.FRAME_SAMPLES) / server.IN_RATE
        voice = (8192 * np.sin(2 * np.pi * 220 * sample_times)).astype("<i2")
        await self.session.feed_pcm_bytes(voice.tobytes())
        self.assertTrue(self.session.in_speech)

    async def _feed_silence(self, milliseconds):
        await self.session.feed_pcm_bytes(bytes(server.base_srv.FRAME_BYTES * (milliseconds // 20)))

    def _start_following(self):
        token = self.hal.get_chassis_stop_token()
        self.assertTrue(self.hal.start_follow(stop_token=token)["ok"])
        self.hub.hw_bb.update_snapshot(self.hal.get_hardware_snapshot())
        return token

    def _start_new_motion_generation(self):
        self.assertTrue(self.hal.stop_motion(chassis_only=True)["ok"])
        return self._start_following()

    async def _type_mute(self):
        await self.session._enter_voice_mute("persistent", target_turn_id=None, can_commit=lambda: True)
        self.assertTrue(self.session._is_voice_muted_now())

    async def _change_state_during_asr(self, text, silence_ms, change_state):
        asr_started = asyncio.Event()
        finish_asr = Event()

        def transcribe(_audio):
            self.loop.call_soon_threadsafe(asr_started.set)
            if not finish_asr.wait(4):
                raise TimeoutError("The test did not release the offline recognizer")
            return text, ["NEUTRAL", "Speech"]

        with patch.object(self.engine, "transcribe_sv", side_effect=transcribe):
            await self._feed_voice()
            await self._feed_silence(silence_ms)
            task = self.session.pending_task
            self.assertIsNotNone(task)
            try:
                await asyncio.wait_for(asr_started.wait(), timeout=2)
                state = await change_state()
            finally:
                finish_asr.set()
                await asyncio.wait_for(task, timeout=3)
        return state

    async def _assert_old_stop_does_not_affect_new_motion(self, silence_ms):
        self._start_following()

        async def change_motion():
            return self._start_new_motion_generation()

        new_token = await self._change_state_during_asr("别动", silence_ms, change_motion)
        self.assertEqual(self.hal.get_chassis_stop_token(), new_token)
        self.assertTrue(self.hal.is_moving())
        self.assertFalse(any(frame.get("type") == "input_text" for frame in self.socket.sent))

    async def test_eot_stop_preserves_motion_generation_across_asr(self):
        await self._assert_old_stop_does_not_affect_new_motion(server.base_srv.SILENCE_FAST_MS)

    async def test_short_barge_stop_preserves_motion_generation_across_asr(self):
        self.session.current_turn = server.TurnPlayback(turn_id=1)
        await self._assert_old_stop_does_not_affect_new_motion(server.base_srv.BARGE_SHORT_END_MS)
        self.assertFalse(self.session.current_turn.cancel_event.is_set())

    async def test_silence_wait_finalization_keeps_the_original_stop_generation(self):
        self._start_following()
        self.engine.transcribe_sv = Mock(return_value=("别动", ["NEUTRAL", "Speech"]))
        self.engine.predict_eou = Mock(return_value=0.0)
        await self._feed_voice()
        new_token = self._start_new_motion_generation()
        await self._feed_silence(server.base_srv.SILENCE_FAST_MS)
        first_check = self.session.pending_task
        await asyncio.wait_for(first_check, timeout=3)
        self.assertTrue(self.session.in_speech)
        await self._feed_silence(server.base_srv.SILENCE_WAIT_MS - server.base_srv.SILENCE_FAST_MS)
        self.assertIsNot(self.session.pending_task, first_check)
        await asyncio.wait_for(self.session.pending_task, timeout=3)
        self.assertFalse(self.session.in_speech)
        self.assertEqual(self.hal.get_chassis_stop_token(), new_token)
        self.assertTrue(self.hal.is_moving())

    async def _assert_motion_generation_is_rechecked_at_dispatch(self, text):
        self.engine.transcribe_sv = Mock(return_value=(text, ["NEUTRAL", "Speech"]))
        self.engine.classify_gate_5state = Mock(return_value=("K", {"K": 0.99, "R": 0.01}, 0.0))

        async def publish_gate_decision(decision, label, text, meta):
            self.assertEqual(label, "K")
            self._start_new_motion_generation()

        self.session._emit_gate_debug = AsyncMock(side_effect=publish_gate_decision)
        before = self.hal.get_chassis_stop_token()
        await self._feed_voice()
        await self._feed_silence(server.base_srv.SILENCE_FAST_MS)
        await asyncio.wait_for(self.session.pending_task, timeout=3)
        self.session._emit_gate_debug.assert_awaited_once()
        self.assertTrue(self.hal.is_moving())
        self.assertEqual(self.hal.get_chassis_stop_token(), before + 1)

    async def test_semantic_dispatch_also_checks_the_captured_stop_generation(self):
        await self._assert_motion_generation_is_rechecked_at_dispatch("别动")

    async def test_compound_stop_dispatch_checks_the_captured_stop_generation(self):
        await self._assert_motion_generation_is_rechecked_at_dispatch("停下，改去书房")

    async def test_current_compound_stop_can_dispatch_its_follow_up(self):
        token = self._start_following()
        command = "停下，改去书房"
        self.engine.transcribe_sv = Mock(return_value=(command, ["NEUTRAL", "Speech"]))
        self.engine.classify_gate_5state = Mock(return_value=("K", {"K": 0.99, "R": 0.01}, 0.0))
        handle_utterance = Mock(return_value={"ok": True})
        with patch.object(self.hub.orch, "handle_utterance", handle_utterance):
            await self._feed_voice()
            await self._feed_silence(server.base_srv.SILENCE_FAST_MS)
            await asyncio.wait_for(self.session.pending_task, timeout=3)
        self.assertEqual(self.hal.get_chassis_stop_token(), token + 1)
        self.assertFalse(self.hal.is_moving())
        handle_utterance.assert_called_once()
        self.assertEqual(handle_utterance.call_args.args, (command,))
        self.assertIsNone(handle_utterance.call_args.kwargs["reflex_action"])

    async def test_typed_mute_supersedes_voice_unmute_in_asr(self):
        await self._type_mute()
        await self._change_state_during_asr("你可以说话了", server.base_srv.SILENCE_FAST_MS, self._type_mute)
        self.assertTrue(self.session._is_voice_muted_now())
        self.text_turn.assert_not_awaited()
        self.assertFalse(any(frame.get("muted") is False for frame in self.socket.sent))

    async def test_buffered_unmute_does_not_inherit_a_new_mute_generation(self):
        await self._type_mute()
        self.engine.transcribe_sv = Mock(return_value=("你可以说话了", ["NEUTRAL", "Speech"]))
        self.engine.predict_eou = Mock(return_value=0.0)
        await self._feed_voice()
        await self._type_mute()
        await self._feed_silence(server.base_srv.SILENCE_FAST_MS)
        first_check = self.session.pending_task
        await asyncio.wait_for(first_check, timeout=3)
        await self._feed_silence(server.base_srv.SILENCE_WAIT_MS - server.base_srv.SILENCE_FAST_MS)
        self.assertIsNot(self.session.pending_task, first_check)
        await asyncio.wait_for(self.session.pending_task, timeout=3)
        self.assertTrue(self.session._is_voice_muted_now())
        self.text_turn.assert_not_awaited()

        self.engine.predict_eou.return_value = 0.99
        await self._feed_voice()
        await self._feed_silence(server.base_srv.SILENCE_FAST_MS)
        await asyncio.wait_for(self.session.pending_task, timeout=3)
        self.assertFalse(self.session._is_voice_muted_now())
        self.text_turn.assert_awaited_once()

    async def test_current_local_stop_still_works_while_voice_is_muted(self):
        await self._type_mute()
        token = self._start_following()
        self.engine.transcribe_sv = Mock(return_value=("别动", ["NEUTRAL", "Speech"]))
        self.engine.predict_eou = Mock()
        await self._feed_voice()
        await self._feed_silence(server.base_srv.SILENCE_FAST_MS)
        await asyncio.wait_for(self.session.pending_task, timeout=3)
        self.assertTrue(self.session._is_voice_muted_now())
        self.assertFalse(self.hal.is_moving())
        self.assertEqual(self.hal.get_chassis_stop_token(), token + 1)
        self.engine.predict_eou.assert_not_called()


class Round20ScheduledPlaybackTests(unittest.TestCase):
    def start_runtime(self, database: str = ":memory:") -> None:
        self.store = WorldGraphStore(database)
        self.addCleanup(self.store.close)
        self.hal = MockRobotHAL(speed_scale=0.02)
        hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, hardware)
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, self.store, self.board, hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)
        self.controller = ProactiveController(wg=self.store, bb=self.board, orch=self.orch)
        self.sessions = {"resident-tab": 0, "other-tab": 0}
        self.context = {
            "has_sessions": True,
            "primary_session_id": "other-tab",
            "primary_principal_id": "other",
            "primary_principal_role": "user",
            "session_principals": [
                {"session_id": "other-tab", "session_reset_gen": 0, "principal_id": "other", "role": "user"},
                {"session_id": "resident-tab", "session_reset_gen": 0, "principal_id": "resident", "role": "user"},
            ],
        }
        self.agent = AsyncProactiveAgent(
            controller=self.controller, hw_bb=hardware, bb=self.board, context_provider=lambda: self.context,
            session_gen_fn=self.sessions.get, poll_interval_s=0.2,
        )
        self.addCleanup(self.agent.stop)

    def submit(self, text: str, **kwargs) -> dict:
        result = self.orch.handle_utterance(
            text, caller_role="user", caller_principal_id="resident", **kwargs,
        )
        self.assertTrue(result["ok"], result)
        return result

    def grant(self, room: str = "客厅", scheduled_at: datetime | None = None) -> datetime:
        scheduled_at = (scheduled_at or datetime.now()).replace(second=0, microsecond=0)
        result = self.submit(
            f"每天{scheduled_at:%H:%M}在{room}自动播放电影《星河》", async_mode=False, wait_timeout=4,
        )
        self.assertEqual(
            [(node["tool"], node["status"]) for node in result["final"]["nodes"]],
            [("autonomy_grant_manage", "DONE")],
        )
        return scheduled_at

    def propose_movie(self) -> dict:
        return self.controller.shell.handle_decision(
            ProactiveDecision(
                decision="ACT", action_goal="播放电影《星河》", topic_key="scheduled-movie",
                action_tasks=[{"id": "play", "tool": "media_player", "args": {"action": "play", "title": "星河"}}],
            ),
            orch=self.orch, owner_principal_id="resident", owner_principal_role="user",
        )

    def poll(self, now: datetime | None = None) -> bool:
        return self.agent._poll_scheduled_playback(
            self.context, self.board.get_reset_generation(), now_wall=now.timestamp() if now else None,
        )

    def assert_projection_idle(self) -> None:
        actuators = self.hal.get_hardware_snapshot().actuators
        self.assertEqual(
            (actuators["head_pitch_deg"], actuators["projector_power"], actuators["media_state"]),
            (0, "off", "stopped"),
        )

    def assert_playback_started(self) -> None:
        epoch = self.orch.epoch_id
        final = self.orch.wait_until_idle(expected_epoch=epoch, timeout=4)
        self.assertEqual([(node["tool"], node["status"]) for node in final["nodes"]], [("media_player", "DONE")])
        self.assertEqual(self.orch.get_epoch_owner(epoch), "resident")
        actuators = self.hal.get_hardware_snapshot().actuators
        self.assertEqual(
            (actuators["projector_power"], actuators["projector_mode"], actuators["media_state"], actuators["media_title"]),
            ("on", "movie", "playing", "星河"),
        )

    def test_clock_starts_due_movie_for_connected_owner_without_reasoner(self) -> None:
        self.start_runtime()
        scheduled_at = self.grant()
        self.assertFalse(self.agent._has_reasoner())
        self.assertFalse(self.poll(scheduled_at - timedelta(seconds=1)))
        self.assertFalse(self.poll(scheduled_at + timedelta(minutes=45)))
        self.assert_projection_idle()

        played = Event()
        media_set = self.hal.media_set

        def observe_playback(action, *args, **kwargs):
            result = media_set(action, *args, **kwargs)
            if action == "play" and result.get("ok"):
                played.set()
            return result

        with patch.object(self.hal, "media_set", side_effect=observe_playback):
            self.agent.start()
            self.assertTrue(played.wait(4))
            self.assert_playback_started()

    def test_clock_defers_when_owner_is_disconnected_or_grant_room_is_inactive(self) -> None:
        self.start_runtime()
        self.grant()
        self.sessions.pop("resident-tab")
        self.assertFalse(self.poll())
        self.assert_projection_idle()

        self.sessions["resident-tab"] = 0
        self.submit("取消客厅自动播放电影", async_mode=False, wait_timeout=4)
        self.grant(room="书房")
        self.assertFalse(self.poll())
        self.assert_projection_idle()

    def test_proactive_act_waits_for_the_scheduled_movie_time(self) -> None:
        self.start_runtime()
        self.grant(scheduled_at=datetime.now() + timedelta(minutes=10))
        result = self.propose_movie()
        self.assertNotEqual(result.get("outcome"), "ADMITTED", result)
        self.assert_projection_idle()

    def test_clock_defers_during_an_unrelated_recording(self) -> None:
        self.start_runtime()
        self.grant()
        recording_started = Event()
        release_recording = Event()
        camera_record = self.hal.camera_record

        def hold_recording(*args, **kwargs):
            recording_started.set()
            release_recording.wait(5)
            return camera_record(*args, **kwargs)

        with patch.object(self.hal, "camera_record", side_effect=hold_recording):
            self.submit("用后摄录像25秒", async_mode=True)
            self.assertTrue(recording_started.wait(2))
            recording_epoch = self.orch.epoch_id
            try:
                self.assertFalse(self.poll())
                self.assertEqual(self.orch.epoch_id, recording_epoch)
                self.assert_projection_idle()
            finally:
                release_recording.set()
            final = self.orch.wait_until_idle(expected_epoch=recording_epoch, timeout=4)
            self.assertEqual([(node["tool"], node["status"]) for node in final["nodes"]], [("camera_record", "DONE")])

        self.assertTrue(self.poll())
        self.assert_playback_started()

    def test_owner_disconnect_before_commit_rolls_back_and_can_retry(self) -> None:
        self.start_runtime()
        self.grant()
        media_set = self.hal.media_set

        def disconnect_before_play(action, *args, **kwargs):
            if action == "play":
                self.sessions.pop("resident-tab")
            return media_set(action, *args, **kwargs)

        with patch.object(self.hal, "media_set", side_effect=disconnect_before_play):
            self.assertTrue(self.poll())
            final = self.orch.wait_until_idle(expected_epoch=self.orch.epoch_id, timeout=4)
            self.assertTrue(final.get("cancelled"), final)
            self.assertEqual(final.get("dropped"), "session_reset")
        self.assert_projection_idle()
        self.assertFalse(self.poll())

        self.sessions["resident-tab"] = 0
        self.assertTrue(self.poll())
        self.assert_playback_started()

    def test_occurrence_is_shared_with_proactive_act_and_survives_restart(self) -> None:
        with TemporaryDirectory() as tempdir:
            database = str(Path(tempdir) / "world.sqlite")
            self.start_runtime(database)
            self.grant()
            self.assertTrue(self.poll())
            self.assert_playback_started()
            self.submit("关闭投影", async_mode=False, wait_timeout=4)
            self.assert_projection_idle()
            self.assertFalse(self.poll())

            result = self.propose_movie()
            self.assertEqual(result.get("outcome"), "ADMITTED", result)
            final = self.orch.wait_until_idle(expected_epoch=result["exec_result"]["epoch_id"], timeout=4)
            self.assertEqual(final["nodes"][0]["status"], "CANCELLED")
            self.assertEqual(final["nodes"][0]["result"]["error"], "scheduled_playback_occurrence_unavailable")
            self.assert_projection_idle()
            self.orch.shutdown()
            self.store.close()

            self.start_runtime(database)
            try:
                self.assertFalse(self.poll())
                self.assert_projection_idle()
            finally:
                self.orch.shutdown()
                self.store.close()

    def test_time_window_over_midnight_uses_start_day(self) -> None:
        day = datetime(2026, 12, 2, 23, 59)
        overnight = {"start_hour": 23, "start_minute": 30, "end_hour": 0, "end_minute": 30}
        point = {"hour": 23, "minute": 59, "tolerance_min": 30}
        for window in (overnight, point):
            for now in (day, day + timedelta(minutes=10)):
                with self.subTest(window=window, now=now):
                    self.assertEqual(
                        WorldGraphStore.scheduled_playback_day(window, now.timestamp()),
                        "2026-12-02",
                    )


class Round20PersonNameForgetTests(unittest.TestCase):
    @staticmethod
    def _queue_health_note(store, speaker, event_ts):
        store.enqueue_memory_event(
            "dialogue_turn",
            {
                "role": "user",
                "speaker": speaker,
                "caller_role": "admin",
                "caller_principal_id": "admin",
                "text": "记住我最近膝盖不太舒服",
            },
            ts=event_ts,
        )

    def test_delayed_display_name_or_alias_does_not_recreate_a_deleted_profile(self):
        for speaker in ("Lin", "  ＬＩＮ  ", "小林"):
            with self.subTest(speaker=speaker), TemporaryDirectory() as directory:
                path = Path(directory) / "memory.sqlite"
                with WorldGraphStore(path) as store:
                    person = store.upsert_person("Lin", embedding=[1.0] * 8, aliases=["小林"])
                    self._queue_health_note(store, speaker, time.time() - 10)
                    self.assertTrue(store.forget_person(person["person_id"]))

                with WorldGraphStore(path) as worker_store:
                    processor = AsyncMemoryProcessor(worker_store, use_llm=False)
                    self.assertEqual(processor.process_pending_batch()["processed"], 1)
                    self.assertEqual(worker_store.list_persons(), [])

    def test_reenrolled_display_name_accepts_fresh_dialogue_patches(self):
        with WorldGraphStore(":memory:") as store:
            old_person = store.upsert_person("小林", embedding=[1.0] * 8)
            self._queue_health_note(store, "小林", time.time() - 10)
            self.assertTrue(store.forget_person(old_person["person_id"]))
            new_person = store.upsert_person("小林", embedding=[1.0] * 8)
            self.assertNotEqual(new_person["person_id"], old_person["person_id"])

            processor = AsyncMemoryProcessor(store, use_llm=False)
            self.assertEqual(processor.process_pending_batch()["processed"], 1)
            self.assertEqual(store.list_person_attributes(new_person["person_id"]), [])

            self._queue_health_note(store, "小林", time.time())
            self.assertEqual(processor.process_pending_batch()["processed"], 1)
            attributes = store.list_person_attributes(new_person["person_id"])
            self.assertEqual([item["attr_key"] for item in attributes], ["健康约束"])


class Round20ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.cpu = ThreadPoolExecutor(max_workers=1)
        self.control = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.cpu.shutdown)
        self.addCleanup(self.control.shutdown)
        self.hal = MockRobotHAL()
        hw = HardwareStateBlackboard()
        self.bb = WorldBlackboard(self.store, hw)
        self.engine = SimpleNamespace(
            active_sessions=set(), cpu_exec=self.cpu, control_exec=self.control,
            fast_gpu_exec=None, proactive_exec=None, vision_exec=None,
            voiceprint=None, new_pvad_session=lambda: None,
            qwen_model="offline", qwen_voice="offline",
            classify_gate_5state=Mock(return_value=("C", {"C": 1.0, "K": 0.0}, 1.0)),
            vision=SimpleNamespace(analyze_jpeg=Mock()),
        )
        hub = SimpleNamespace(
            auth=SimpleNamespace(
                COOKIE_NAME="offline_sid", _rev_db_enabled=False,
                authenticate_request_with_meta=Mock(return_value=("operator", "admin", {})),
            ),
            hal=self.hal, wg=self.store, bb=self.bb, hw_bb=hw,
            orch=SimpleNamespace(reset_runtime=Mock(side_effect=self._reset_runtime)),
            async_proactive=SimpleNamespace(start=Mock(), reset=Mock()),
            current_gate_task_state=Mock(return_value="无"),
            instance_id="offline-instance", next_state_version=count(1).__next__,
            register_session=Mock(), unregister_session=Mock(), refresh_health_cache=Mock(), shutdown=Mock(),
        )
        self.hub = hub
        background_loops = patch.object(server.EmbodiedDuplexSession, "start_background_loops")
        background_loops.start()
        self.addCleanup(background_loops.stop)
        self.client = TestClient(TestServer(server.create_embodied_app(self.engine, hub)))
        self.addAsyncCleanup(self.client.close)
        await self.client.start_server()

    def _reset_runtime(self, **_options):
        generation = self.bb.begin_reset_barrier()
        self.hal.reset_state()
        self.bb.finish_reset_runtime(generation)
        return {"ok": True}

    async def test_queued_hardware_requests_are_discarded_after_shared_reset(self) -> None:
        release = threading.Event()
        busy_worker = self.cpu.submit(release.wait, 5)
        submitted = asyncio.Event()
        submit = self.cpu.submit
        commands = (
            ("/api/hw/patch", {"battery_pct": 41}),
            ("/api/hw/inject", {"preset": "low_battery", "params": {"battery_pct": 18}}),
        )
        requests = []

        def observe_submission(*args, **kwargs):
            future = submit(*args, **kwargs)
            submitted.set()
            return future

        try:
            with patch.object(self.cpu, "submit", side_effect=observe_submission):
                for path, payload in commands:
                    submitted.clear()
                    requests.append(asyncio.create_task(self.client.post(path, json=payload)))
                    await asyncio.wait_for(submitted.wait(), timeout=2)
                reset = await asyncio.wait_for(self.client.post("/api/reset", json={"scope": "shared"}), timeout=2)
                self.assertTrue((await reset.json())["shared_runtime_reset"])
                reset_battery = self.hal.get_hardware_snapshot().power["battery_pct"]
                release.set()
                responses = await asyncio.wait_for(asyncio.gather(*requests), timeout=2)
                for response in responses:
                    self.assertEqual(response.status, 503)
                    self.assertEqual((await response.json())["error"], "reset_in_progress")
            self.assertEqual(self.hal.get_hardware_snapshot().power["battery_pct"], reset_battery)
        finally:
            release.set()
            await asyncio.gather(asyncio.wrap_future(busy_worker), *requests, return_exceptions=True)

        for path, payload in commands:
            response = await self.client.post(path, json=payload)
            self.assertEqual(response.status, 200)

    async def test_shared_reset_orders_an_admitted_hardware_write_before_reset(self) -> None:
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()
        patch_hardware = self.hal.patch_hardware
        original_battery = self.hal.get_hardware_snapshot().power["battery_pct"]

        def pause_commit(body):
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(timeout=5):
                raise TimeoutError("Hardware write did not receive the test release")
            return patch_hardware(body)

        with patch.object(self.hal, "patch_hardware", side_effect=pause_commit):
            mutation = asyncio.create_task(self.client.post("/api/hw/patch", json={"battery_pct": 41}))
            reset = None
            try:
                await asyncio.wait_for(entered.wait(), timeout=2)
                reset = asyncio.create_task(self.client.post("/api/reset", json={"scope": "shared"}))
                completed, _ = await asyncio.wait({reset}, timeout=0.05)
                self.assertFalse(completed)
                release.set()
                self.assertEqual((await asyncio.wait_for(mutation, timeout=2)).status, 200)
                self.assertEqual((await asyncio.wait_for(reset, timeout=2)).status, 200)
            finally:
                release.set()
                await asyncio.gather(*(task for task in (mutation, reset) if task is not None), return_exceptions=True)

        self.assertEqual(self.hal.get_hardware_snapshot().power["battery_pct"], original_battery)

    async def test_session_reset_retires_the_active_text_worker_and_delivers_new_text(self) -> None:
        old_started = asyncio.Event()
        old_cancelling = asyncio.Event()
        finish_old = asyncio.Event()

        async def task_state():
            if not old_started.is_set():
                old_started.set()
                try:
                    await finish_old.wait()
                except asyncio.CancelledError:
                    old_cancelling.set()
                    await finish_old.wait()
            return "无"

        async with self.client.ws_connect("/ws?video=0") as socket:
            ready = await socket.receive_json(timeout=2)
            initial_generation = ready["session_reset_gen"]
            session, = self.engine.active_sessions

            async def send_text(request_id, generation):
                await socket.send_json({
                    "type": "text_utterance", "request_id": request_id,
                    "session_reset_gen": generation, "text": f"Hello {request_id}",
                })

            async def receive_frame(message_type):
                while True:
                    frame = await socket.receive_json()
                    if frame["type"] == message_type:
                        return frame

            with (
                patch.object(session, "_scoped_gate_task_state", side_effect=task_state),
                patch.object(session, "_read_gate_activity", new=AsyncMock(return_value={})),
                patch.object(session, "_dispatch_from_5state", new=AsyncMock(return_value=None)) as dispatch,
            ):
                try:
                    await send_text(1, initial_generation)
                    await asyncio.wait_for(old_started.wait(), timeout=2)
                    old_queue = session._text_queue
                    old_worker = session._text_worker_task
                    reset = await self.client.post("/api/reset", json={"session_id": ready["session_id"]})
                    self.assertEqual(reset.status, 200)
                    ack = await asyncio.wait_for(receive_frame("reset_ack"), timeout=2)
                    await asyncio.wait_for(old_cancelling.wait(), timeout=2)
                    await send_text(2, ack["session_reset_gen"])
                    receipt = await asyncio.wait_for(receive_frame("input_text"), timeout=2)
                    self.assertEqual(receipt["request_id"], 2)
                    self.assertEqual(receipt["session_reset_gen"], initial_generation + 1)
                    self.assertIsNot(session._text_queue, old_queue)
                    self.assertFalse(old_worker.done())
                finally:
                    finish_old.set()
                await asyncio.wait_for(old_queue.join(), timeout=2)
                dispatch.assert_awaited_once()
                self.assertEqual(dispatch.await_args.args[2], "Hello 2")

    async def test_photo_enrollment_requires_one_face_in_the_selected_region(self) -> None:
        bystander = {"bbox": [70, 0, 170, 100], "embedding": [0.0, 1.0] + [0.0] * 6, "area": 10000}
        subject = {
            "bbox": [460, 0, 540, 60], "embedding": [1.0] + [0.0] * 7, "area": 4800, "face_px": 60.0,
        }
        other_subject = {"bbox": [525, 0, 605, 70], "embedding": [0.0, 0.0, 1.0] + [0.0] * 5, "area": 5600}
        image = base64.b64encode(b"Offline enrollment fixture").decode()
        request = {"name": "Selected person", "side_hint": "中", "image_b64": image}

        invalid_side = await self.client.post("/api/persons/register", json={**request, "side_hint": "画面"})
        self.assertEqual(invalid_side.status, 400)
        self.engine.vision.analyze_jpeg.assert_not_called()

        for faces in ([bystander], [bystander, subject, other_subject]):
            self.engine.vision.analyze_jpeg.return_value = {"img_w": 1000, "faces": faces}
            response = await self.client.post("/api/persons/register", json=request)
            self.assertEqual(response.status, 400)
            self.assertEqual(self.store.list_persons(), [])

        self.engine.vision.analyze_jpeg.return_value = {"img_w": 1000, "faces": [bystander, subject]}
        accepted = await self.client.post("/api/persons/register", json=request)
        self.assertEqual(accepted.status, 200)
        body = await accepted.json()
        self.assertEqual(body["face_px"], subject["face_px"])
        person, _ = self.store.match_person(subject["embedding"])
        self.assertEqual(person["person_id"], body["person"]["person_id"])

        automatic = await self.client.post(
            "/api/persons/register", json={**request, "name": "Main face", "side_hint": ""},
        )
        self.assertEqual(automatic.status, 200)
        main, _ = self.store.match_person(bystander["embedding"])
        self.assertEqual(main["display_name"], "Main face")


class Round20CompoundControlReminderTests(unittest.TestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hal = MockRobotHAL(speed_scale=0.02)
        hw = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, hw)
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, self.store, self.board, hw, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def submit(self, text, *, async_mode=False, abort_check=None):
        result = self.orch.handle_utterance(
            text, async_mode=async_mode, wait_timeout=4,
            caller_role="user", caller_principal_id="resident", session_id="living-room",
            origin_session_reset_gen=1, abort_check=abort_check,
        )
        self.assertTrue(result["ok"], result)
        return result

    def reminders(self):
        return self.store.list_reminders(caller_role="user", caller_principal_id="resident")

    def start_following(self):
        self.submit("跟着我走")
        self.assertTrue(self.hal.is_moving())

    def test_cancel_current_task_then_saves_reminder(self):
        self.start_following()
        result = self.submit("取消当前任务，五分钟后提醒我喝水")
        self.assertEqual(result["mode"], "CANCEL_ALL")
        self.assertTrue(result["reminder"]["queued"])
        self.assertFalse(self.hal.is_moving())
        [reminder] = self.reminders()
        self.assertEqual(reminder["time_text"], "五分钟后")
        self.assertIn("喝水", reminder["title"])

    def test_resume_appends_reminder_without_replacing_running_work(self):
        self.start_following()
        self.assertEqual(self.submit("暂停一下")["mode"], "PAUSE_CURRENT")
        [frame] = self.board.iter_active_task_frames()
        activity_started = threading.Event()
        activity_release = threading.Event()
        reminder_started = threading.Event()
        reminder_release = threading.Event()
        execute_node = self.orch._execute_node_work

        def hold_nodes(node):
            if node.tool == "start_follow_user":
                activity_started.set()
                activity_release.wait(4)
            elif node.tool == "reminder_manage":
                reminder_started.set()
                reminder_release.wait(4)
            return execute_node(node)

        with patch.object(self.orch, "_execute_node_work", side_effect=hold_nodes):
            try:
                result = self.submit("继续刚才的任务，五分钟后提醒我喝水", async_mode=True)
                self.assertEqual(result["mode"], "RESUME_TASK")
                self.assertEqual(result["resumed_frame_id"], frame.frame_id)
                self.assertEqual(
                    result["reminder"], {"ok": True, "queued": True, "epoch_id": result["epoch_id"]},
                )
                self.assertTrue(activity_started.wait(2))
                self.assertTrue(reminder_started.wait(2))
                self.assertEqual(self.reminders(), [])
            finally:
                activity_release.set()
                reminder_release.set()
            self.orch.wait_until_idle(timeout=4, expected_epoch=result["epoch_id"])
        self.assertTrue(self.hal.is_moving())
        [reminder] = self.reminders()
        self.assertIn("喝水", reminder["title"])

    def test_declining_a_paused_task_keeps_the_reminder_clarification(self):
        self.start_following()
        self.assertEqual(self.submit("暂停一下")["mode"], "PAUSE_CURRENT")
        result = self.submit("不用了，明天早上提醒我喝水")
        self.assertEqual(result["mode"], "DROP_RESUMABLE")
        self.assertTrue(result["reminder"]["queued"])
        self.assertFalse(self.board.has_resumable_frame())
        self.assertEqual(self.reminders(), [])
        [goal] = self.board.active_suspended_goals(caller_role="user", caller_principal_id="resident")
        self.assertIn("明天早上提醒我喝水", goal["description"])

    def test_pausing_and_adding_a_reminder_keeps_the_paused_task(self):
        self.start_following()
        result = self.submit("暂停一下，五分钟后提醒我喝水")
        self.assertEqual(result["mode"], "PAUSE_CURRENT")
        self.assertTrue(result["reminder"]["queued"])
        [frame] = self.board.iter_active_task_frames()
        self.assertEqual(frame.frame_id, result["paused_frame"]["frame_id"])
        self.assertFalse(self.hal.is_moving())
        self.assertEqual(len(self.reminders()), 1)

    def test_session_reset_before_followup_admission_keeps_control_only(self):
        self.start_following()
        session_stale = threading.Event()
        plan = self.orch.planner.offline_fallback_plan

        def reset_session_while_planning(text, devices, snapshot):
            result = plan(text, devices, snapshot)
            if text == "五分钟后提醒我喝水":
                session_stale.set()
            return result

        with patch.object(self.orch.planner, "offline_fallback_plan", side_effect=reset_session_while_planning):
            result = self.submit("取消当前任务，五分钟后提醒我喝水", abort_check=session_stale.is_set)
        self.assertEqual(result["mode"], "CANCEL_ALL")
        self.assertEqual(
            result["reminder"], {"ok": False, "queued": False, "dropped": "session_reset_before_act"},
        )
        self.assertFalse(self.hal.is_moving())
        self.assertEqual(self.reminders(), [])

    def test_new_user_turn_cannot_inherit_an_old_control_reminder(self):
        self.start_following()
        plan = self.orch.planner.offline_fallback_plan

        def next_turn_during_planning(text, devices, snapshot):
            result = plan(text, devices, snapshot)
            if text == "五分钟后提醒我喝水":
                self.submit("跟着我走")
            return result

        with patch.object(self.orch.planner, "offline_fallback_plan", side_effect=next_turn_during_planning):
            result = self.submit("取消当前任务，五分钟后提醒我喝水")
        self.assertEqual(result["mode"], "CANCEL_ALL")
        self.assertEqual(
            result["reminder"], {"ok": False, "queued": False, "dropped": "stale_control_followup"},
        )
        self.assertTrue(self.hal.is_moving())
        self.assertEqual(self.reminders(), [])


if __name__ == "__main__":
    unittest.main()
