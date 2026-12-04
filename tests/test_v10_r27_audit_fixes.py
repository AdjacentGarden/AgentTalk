'Round-27 P0/P1 audit regressions.'
from __future__ import annotations

import unittest
from unittest.mock import patch
from embodied_skill_runtime.safety_kernel import SafetyKernel
import test_v10_r25_audit_fixes as r25
import time
from unittest.mock import AsyncMock, Mock
from embodied_skill_runtime.voice_policy import parse_natural_identity_intent
import test_v10_r23_audit_fixes as r23
from test_v10_r16_audit_fixes import LEFT_FACE, face, push_frame
import json
import threading
from types import SimpleNamespace
from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, WorldBlackboard, WorldGraphStore
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import asyncio
import base64
from server import smart_duplex_embodied_server as server


class Round27MixedLightingTests(unittest.TestCase):
    setUp = r25.Round25SingleSessionRuntimeTests.setUp

    def test_room_lamp_and_named_lamp_each_execute_their_own_action(self):
        self.hal.set_iot_device("light_study_01", "off")
        self.hal.set_iot_device("light_living_01", "on")
        self.hal.set_iot_device("light_bedroom_01", "on")

        outcome = self.orch.handle_utterance(
            "打开书房灯并关闭吸顶灯", async_mode=False, wait_timeout=3.0,
        )
        self.assertTrue(outcome["ok"], outcome)
        powers = {device["did"]: device["power"] for device in self.hal.list_iot_devices()}
        self.assertEqual(powers["light_study_01"], "on")
        self.assertEqual(powers["light_living_01"], "off")
        self.assertEqual(powers["light_bedroom_01"], "on")

    def test_same_lamp_keeps_clause_order_across_name_and_room(self):
        with patch.object(self.hal, "set_iot_device", wraps=self.hal.set_iot_device) as select_power:
            outcome = self.orch.handle_utterance(
                "关闭吸顶灯，然后打开客厅灯", async_mode=False, wait_timeout=3.0,
            )
        self.assertTrue(outcome["ok"], outcome)
        self.assertEqual([call.args for call in select_power.call_args_list], [
            ("light_living_01", "off"), ("light_living_01", "on"),
        ])

    def test_room_alignment_uses_affirmative_and_exact_named_action_only(self):
        devices = self.hal.list_iot_devices()
        text = "打开书房灯，关闭吸顶灯"
        self.assertTrue(SafetyKernel.check_iot_room_alignment("light_living_01", devices, text, power="off")[0])
        self.assertFalse(SafetyKernel.check_iot_room_alignment("light_living_01", devices, text, power="on")[0])
        self.assertFalse(SafetyKernel.check_iot_room_alignment("light_bedroom_01", devices, text, power="off")[0])
        self.assertFalse(SafetyKernel.check_iot_room_alignment(
            "light_living_01", devices, "打开书房灯，不要关闭吸顶灯", power="off",
        )[0])


class Round27IdentityConsentParserTests(unittest.TestCase):
    def test_unconfirmed_identity_text_does_not_request_enrollment(self):
        cases = (
            "左边不是示例乙",
            "右边的人不叫示例乙",
            "左边不可以叫示例乙",
            "中间的那位并非是示例乙",
            "左边没有人叫示例乙",
            "右边好像就是示例乙",
            "右边好像真的是示例乙",
            "右边是示例乙，不对",
            "右边是示例乙不对",
            "请别记住我叫示例乙",
            "不要记住，我叫示例乙",
            "我叫示例乙说错了",
            "我叫示例乙别登记",
            "我不叫示例乙",
            "不方便说",
            "嗯不方便",
        )
        for text in cases:
            for pending in (False, True):
                with self.subTest(text=text, pending=pending):
                    self.assertIsNone(parse_natural_identity_intent(text, has_pending_bind=pending))

    def test_affirmative_naming_keeps_descriptions_and_supported_names(self):
        cases = (
            ("礼想同学，麻烦你记住，左边的是示例甲", "示例甲", "左"),
            ("右边没戴帽子的叫不凡", "不凡", "右"),
            ("左边那位朋友是示例甲", "示例甲", "左"),
            ("理想同学，帮我记住我叫示例甲", "示例甲", ""),
            ("嗯，请先记一下我叫示例甲", "示例甲", ""),
            ("您好，我叫示例甲，很高兴认识你", "示例甲", ""),
            ("以后叫我Ken42", "Ken42", ""),
            ("嗨，我是莫小七", "莫小七", ""),
        )
        for text, name, side in cases:
            with self.subTest(text=text):
                self.assertEqual(
                    parse_natural_identity_intent(text),
                    {"action": "remember", "name": name, "side_hint": side},
                )

    def test_pending_name_reply_and_explicit_deletion_keep_their_intents(self):
        self.assertEqual(
            parse_natural_identity_intent("示例甲就行", has_pending_bind=True),
            {"action": "lazy_bind", "name": "示例甲", "side_hint": ""},
        )
        self.assertEqual(
            parse_natural_identity_intent("别记住我了"),
            {"action": "forget", "name": ""},
        )


class Round27IdentityConsentDispatchTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = r23.Round23TypedAdmissionTests.asyncSetUp

    async def test_typed_correction_keeps_profile_and_affirmative_rename_updates_it(self):
        self.hub.auth.authenticate_request_with_meta = lambda _request: ("resident", "user", {})
        self.hub.async_proactive.touch_user_activity = Mock()
        self.hub.enqueue_memory_event = Mock()
        original = self.store.upsert_person(
            "示例甲", embedding=LEFT_FACE, caller_role="user", caller_principal_id="resident",
        )
        original_profiles = self.store.list_persons()

        async with self.client.ws_connect("/ws?video=1") as socket:
            ready = await socket.receive_json(timeout=2)
            session = self.sessions[ready["session_id"]]

            async def submit(text):
                push_frame(session.visual_tracker, time.monotonic(), face(60, LEFT_FACE))
                async with self.client.post("/api/utterance", json={
                    "session_id": session.session_id, "text": text,
                }) as response:
                    self.assertEqual(response.status, 200)
                    self.assertTrue((await response.json())["ok"])

            async def start_text_turn(_prompt, **_kwargs):
                return True

            with (
                patch.object(self.engine, "classify_gate_5state", return_value=("C", {"C": 1.0}, 0.0)),
                patch.object(session, "_start_text_turn", start_text_turn),
                patch.object(session, "_push_robot_state", new_callable=AsyncMock),
            ):
                await submit("左边不是示例乙")
                self.assertEqual(self.store.list_persons(), original_profiles)
                await submit("请记住，左边的是示例乙")
                profiles = self.store.list_persons()
                self.assertEqual(len(profiles), 1)
                self.assertEqual(profiles[0]["person_id"], original["person_id"])
                self.assertEqual(profiles[0]["display_name"], "示例乙")


class Round27StreamingRuntimeTests(unittest.TestCase):
    actor = {"caller_role": "user", "caller_principal_id": "resident"}

    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hal = MockRobotHAL(speed_scale=0.2)
        hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, hardware)
        self.planner = SimpleNamespace(configured=True)
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.store, self.board, hardware, self.planner)
        self.addCleanup(self.orch.shutdown)

    def submit(self, text, *, async_mode=False):
        return self.orch.handle_utterance(
            text, async_mode=async_mode, wait_timeout=4, wait_ack_timeout=0,
            session_id="resident-session", origin_session_reset_gen=1, **self.actor,
        )

    def wait_for(self, condition):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            value = condition()
            if value:
                return value
            time.sleep(0.01)
        self.fail("The orchestrator did not reach the expected test state")

    @staticmethod
    def emit_task(on_line, node_id, tool, **args):
        on_line(json.dumps({
            "type": "task", "id": node_id, "tool": tool, "args": args, "depends_on": [],
        }))

    def test_named_cancel_stops_late_recording_and_preserves_other_work(self):
        queued = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def stream(_messages, *, on_line, **_kwargs):
            self.emit_task(on_line, "front", "camera_record", camera="front", duration_s=30)
            queued.set()
            self.assertTrue(release.wait(3))
            self.emit_task(on_line, "back", "camera_record", camera="back", duration_s=5)
            self.emit_task(on_line, "photo", "camera_capture", camera="front")
            return "", {"ok": True}

        self.planner.chat_stream_lines = stream
        self.assertTrue(self.submit("用前摄录像30秒，同时用后摄录像5秒，并用前摄拍照", async_mode=True)["queued"])
        self.assertTrue(queued.wait(3))
        self.wait_for(lambda: any(node["status"] == "RUNNING" for node in self.orch.get_active_tasks_summary()))
        cancelled = self.submit("取消录像")
        self.assertEqual(cancelled["mode"], "PARTIAL_CANCEL")
        self.assertEqual(cancelled["cancelled_ids"], ["front"])
        release.set()
        final = self.orch.wait_until_idle(timeout=4, expected_epoch=cancelled["epoch_id"], **self.actor)
        self.assertEqual({node["id"]: node["status"] for node in final["nodes"]}, {"front": "CANCELLED", "photo": "DONE"})

        self.planner.configured = False
        replacement = self.submit("用后摄录像五秒")
        self.assertGreater(replacement["epoch_id"], cancelled["epoch_id"])
        self.assertEqual([node["status"] for node in replacement["final"]["nodes"]], ["DONE"])

    def test_named_cancel_before_first_node_survives_fallback(self):
        opened = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def stream(_messages, *, on_line, **_kwargs):
            on_line(json.dumps({"type": "ack", "text": "好的，我开始处理。"}))
            opened.set()
            self.assertTrue(release.wait(3))
            return "", {"ok": False, "mid_stream_abort": True, "error": "fixture_stream_closed"}

        self.planner.chat_stream_lines = stream
        self.assertTrue(self.submit("用前摄拍张照，然后用后摄录像五秒", async_mode=True)["queued"])
        self.assertTrue(opened.wait(3))
        cancelled = self.submit("取消录像")
        self.assertEqual(cancelled["mode"], "PARTIAL_CANCEL")
        release.set()
        new_epoch = self.wait_for(lambda: self.orch.epoch_id if self.orch.epoch_id > cancelled["epoch_id"] else None)
        final = self.orch.wait_until_idle(timeout=4, expected_epoch=new_epoch, **self.actor)
        self.assertEqual([(node["tool"], node["status"]) for node in final["nodes"]], [("camera_capture", "DONE")])

    def test_fallback_preserves_reordered_reminders_and_original_due_time(self):
        for duplicate_request in (False, True):
            with self.subTest(duplicate_request=duplicate_request):
                committed = []

                def reminders():
                    return self.store.list_reminders(**self.actor)

                before = len(reminders())

                def stream(_messages, *, on_line, **_kwargs):
                    self.emit_task(on_line, "later", "reminder_manage", action="add", title="关窗", time_text="一小时后")
                    rows = self.wait_for(lambda: reminders() if len(reminders()) == before + 1 else None)
                    committed.extend(rows)
                    return "", {"ok": False, "mid_stream_abort": True, "error": "fixture_stream_closed"}

                self.planner.chat_stream_lines = stream
                utterance = "30分钟后提醒我喝水，然后60分钟后提醒我关窗"
                if duplicate_request:
                    utterance += "，然后60分钟后提醒我关窗"
                result = self.submit(utterance)
                expected = 3 if duplicate_request else 2
                self.assertEqual([node["status"] for node in result["final"]["nodes"]], ["DONE"] * expected)
                rows = reminders()
                self.assertEqual(len(rows), before + expected)
                replayed = next(node["result"]["reminder"] for node in result["final"]["nodes"] if node["args"]["time_text"] == "60分钟后")
                original = next(row for row in committed if row["reminder_id"] == replayed["reminder_id"])
                self.assertEqual(replayed["due_at"], original["due_at"])
                self.assertEqual(replayed["title"], "关窗")
                self.assertTrue(any(row["title"] == "30分钟后提醒我喝水" for row in rows))

    def test_reminder_operation_replay_rejects_another_subject(self):
        original = self.store.add_reminder("关窗", "一小时后", operation_id="test", now=10000, **self.actor)
        replay = self.store.add_reminder("60分钟后提醒我关窗", "60分钟后", operation_id="test", now=11000, **self.actor)
        self.assertEqual(replay["id"], original["id"])
        self.assertEqual(replay["due_at"], original["due_at"])
        conflict = self.store.add_reminder("喝水", "60分钟后", operation_id="test", now=11000, **self.actor)
        self.assertEqual(conflict, {"ok": False, "error": "reminder_operation_mismatch"})
        self.assertEqual([row["title"] for row in self.store.list_reminders(**self.actor)], ["关窗"])


class Round27CheckpointPublicationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = Path(directory.name) / "world.sqlite"
        self.store = WorldGraphStore(self.database)
        self.addCleanup(self.store.close)
        self.hal = MockRobotHAL(speed_scale=0.02)
        hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, hardware)
        self.admit_write = Mock()
        self.orchestrator = AsyncPreemptibleOrchestrator(
            self.hal, self.store, self.board, hardware, SimpleNamespace(configured=False),
            admit_session_memory_write=self.admit_write,
        )
        self.addCleanup(self.orchestrator.shutdown)

    def submit(self, text, *, async_mode=False, abort_check=None):
        return self.orchestrator.handle_utterance(
            text, async_mode=async_mode, wait_timeout=5.0, caller_role="user",
            caller_principal_id="resident", session_id="resident-session",
            origin_session_reset_gen=0, abort_check=abort_check,
        )

    def assert_no_checkpoint(self):
        self.assertEqual(self.board.list_active_task_frames(), [])
        with WorldGraphStore(self.database) as reopened:
            self.assertEqual(reopened.load_resumable_task_frames(), [])

    def cancel_before_publication(self, command, checkpoint_tool):
        checkpoint_ready, allow_publication = Event(), Event()
        push = self.board.push_task_frame

        def pause_publication(frame, **kwargs):
            self.assertEqual(frame.pause_reason, "SIDE_PREEMPT")
            self.assertIn(checkpoint_tool, [node["tool"] for node in frame.remaining_nodes()])
            checkpoint_ready.set()
            if not allow_publication.wait(4):
                raise TimeoutError("Checkpoint publication was not released")
            return push(frame, **kwargs)

        with (
            patch.object(self.board, "push_task_frame", side_effect=pause_publication),
            ThreadPoolExecutor(max_workers=1) as workers,
        ):
            side_task = workers.submit(self.submit, command)
            try:
                self.assertTrue(checkpoint_ready.wait(3))
                cancelled = self.submit("取消")
                self.assertEqual(cancelled["mode"], "CANCEL_ALL", cancelled)
                self.assertTrue(cancelled["ok"])
            finally:
                allow_publication.set()
            side_task.result(timeout=6)
        self.assert_no_checkpoint()

    def test_cancel_fences_checkpoint_staged_for_persistent_playback(self):
        self.assertTrue(self.submit("打开投影播放大雄兔")["ok"])
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "playing")
        self.cancel_before_publication("先去卧室拍张照", "media_player")
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "stopped")

    def test_cancel_fences_checkpoint_staged_when_preempting_an_active_task(self):
        self.assertTrue(self.submit("打开投影播放大雄兔")["ok"])
        recording_entered, allow_recording = Event(), Event()
        record = self.hal.camera_record

        def hold_recording(*args, **kwargs):
            recording_entered.set()
            if not allow_recording.wait(6):
                raise TimeoutError("Mock recording was not released")
            return record(*args, **kwargs)

        with patch.object(self.hal, "camera_record", side_effect=hold_recording):
            try:
                self.assertTrue(self.submit("用后摄录像30秒", async_mode=True)["ok"])
                self.assertTrue(recording_entered.wait(3))
                self.cancel_before_publication("先帮我拍张照", "camera_record")
            finally:
                allow_recording.set()

    def test_session_retired_in_sqlite_cannot_publish_checkpoint(self):
        self.assertTrue(self.submit("打开投影播放大雄兔")["ok"])
        retired = Event()
        begin = self.store._begin_tx_if_needed_locked
        upsert = self.store.upsert_task_frames

        def begin_and_retire():
            begin()
            retired.set()

        def retire_in_checkpoint_transaction(frames, **kwargs):
            self.assertEqual(frames[0].pause_reason, "SIDE_PREEMPT")
            with patch.object(self.store, "_begin_tx_if_needed_locked", side_effect=begin_and_retire):
                return upsert(frames, **kwargs)

        with patch.object(self.store, "upsert_task_frames", side_effect=retire_in_checkpoint_transaction):
            self.submit("先去卧室拍张照", abort_check=retired.is_set)
        self.assertTrue(retired.is_set())
        self.admit_write.assert_not_called()
        self.assert_no_checkpoint()


class Round27SynchronousCompletionTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = r25.Round25ServiceReceiptTests.asyncSetUp
    post = r25.Round25ServiceReceiptTests.post

    async def command(self, text):
        with patch.object(
            r25._StubEngine, "classify_gate_5state",
            return_value=("K", {"K": 1.0, "C": 0.0}, 1.0),
        ):
            return await self.post("/api/utterance", {"text": text, "async_mode": False})

    async def test_failed_reminder_returns_its_terminal_result(self):
        status, receipt, headers = await self.command("取消喝水提醒")
        self.assertEqual(status, 409, receipt)
        self.assertFalse(receipt["ok"])
        self.assertTrue(receipt["accepted"])
        self.assertEqual(receipt["error"], "completion_failed")
        self.assertIn("没有找到", receipt["reply"])
        nodes = receipt["result"]["final"]["nodes"]
        self.assertEqual([(node["tool"], node["status"]) for node in nodes], [("reminder_manage", "FAILED")])
        self.assertNotIn("Retry-After", headers)

    async def test_ordinary_clarification_uses_the_completed_question(self):
        status, receipt, _ = await self.command("明天提醒我休息")
        self.assertEqual(status, 200, receipt)
        self.assertTrue(receipt["ok"])
        self.assertIn("几点", receipt["reply"])
        self.assertEqual(receipt["reply"], receipt["result"]["final"]["reply"])
        nodes = receipt["result"]["final"]["nodes"]
        self.assertEqual([(node["tool"], node["status"]) for node in nodes], [("suspend_goal_and_ask", "DONE")])

    async def test_partial_execution_preserves_the_successful_step(self):
        store_add_reminder = self.hub.wg.add_reminder

        def add_reminder(**kwargs):
            if kwargs["time_text"] == "二十分钟后":
                raise RuntimeError("Fixture reminder write failed")
            return store_add_reminder(**kwargs)

        with patch.object(self.hub.wg, "add_reminder", side_effect=add_reminder):
            status, receipt, _ = await self.command("十分钟后提醒我喝水，然后二十分钟后提醒我休息")
        self.assertEqual(status, 409, receipt)
        self.assertFalse(receipt["ok"])
        self.assertTrue(receipt["accepted"])
        self.assertTrue(receipt["partial"])
        nodes = receipt["result"]["final"]["nodes"]
        self.assertCountEqual([node["status"] for node in nodes], ["DONE", "FAILED"])
        self.assertEqual(len(self.hub.wg.list_reminders()), 1)

    async def test_shared_epoch_only_uses_this_commands_nodes(self):
        def dispatch(text, *, abort_check, include_command_completion, **options):
            epoch = 1
            self.hub.orch._register_node_runtime(epoch, "earlier", abort_check=lambda: False)
            self.hub.orch._register_node_runtime(epoch, "current", abort_check=abort_check)
            final = {
                "epoch_id": epoch, "reply": "两条指令的合并结果",
                "nodes": [
                    {"id": "earlier", "utterance": text, "status": "FAILED", "error": "前一条指令失败"},
                    {"id": "current", "utterance": text, "status": "DONE"},
                ],
            }
            with patch.object(self.hub.orch, "wait_until_idle", return_value=final):
                completion = self.hub.orch._wait_for_utterance_completion(
                    epoch, 1.0, caller_role=options["caller_role"],
                    caller_principal_id=options["caller_principal_id"],
                    abort_check=abort_check, include_command_completion=include_command_completion,
                )
            return {"ok": True, "mode": "APPEND_QUEUE", "reply": "已接收追加", **completion}

        with patch.object(self.hub.orch, "handle_utterance", side_effect=dispatch):
            status, receipt, _ = await self.command("打开台灯")

        self.assertEqual(status, 200, receipt)
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["reply"], "已接收追加")
        self.assertEqual(len(receipt["result"]["final"]["nodes"]), 2)


class Round27CameraPlaybackTests(unittest.IsolatedAsyncioTestCase):
    asyncTearDown = r23.Round23SliceAConversationTests.asyncTearDown

    async def asyncSetUp(self):
        await r23.Round23SliceAConversationTests.asyncSetUp(self)
        self.upstream_requested = asyncio.Event()

        async def send_upstream(frame):
            if frame["type"] == "response.create":
                self.upstream_requested.set()

        self.session.qwen_ws = SimpleNamespace(closed=False, send_json=send_upstream, close=AsyncMock())
        self.session._qwen_active_conn_gen = 1
        self.session.ensure_upstream = AsyncMock(return_value=1)

    async def _answer(self, text: str, *, camera: bool):
        session = self.session
        self.upstream_requested.clear()
        self.assertTrue(await session._start_text_turn(
            text, speaker_snap=server._QWEN_NO_SPEAKER_CONTEXT,
            keyframes=["synthetic-frame"] if camera else [],
            expected_camera_gen=session._capture_camera_generation() if camera else None,
        ))
        turn = session.current_turn
        await asyncio.wait_for(self.upstream_requested.wait(), timeout=2)
        response = session.active_turn_queue
        response.offer({"type": "response.audio_transcript.delta", "delta": text}, "caption")
        pcm = base64.b64encode(b"\x00\x00" * 320).decode("ascii")
        response.offer({"type": "response.audio.delta", "delta": pcm}, "audio")
        response.offer({"type": "response.done"}, "done", terminal=True)
        session.qwen_in_flight = False
        session.qwen_idle_event.set()
        await asyncio.wait_for(turn.task, timeout=2)
        self.assertTrue(turn.terminal_sent)
        self.assertGreater(turn.last_sent_ack, session.last_played_ack)
        return turn

    async def _drain_retirement(self):
        await asyncio.wait_for(asyncio.gather(*self.session._bg_tasks), timeout=2)

    def _past_playout_estimate(self):
        self.session.playout_end_mono = time.monotonic() - 1
        self.assertFalse(self.session.is_ai_speaking())

    def _camera_cancellations(self):
        return [
            frame for frame in self.session.ws.sent
            if frame.get("type") == "cancel" and frame.get("reason") == "camera_source_lost"
        ]

    async def test_unplayed_visual_turn_is_cancelled_after_its_terminal_frame(self):
        visual = await self._answer("镜头里是什么？", camera=True)
        self._past_playout_estimate()

        self.session._retire_video_source(permanent=False)
        await self._drain_retirement()

        self.assertEqual(
            [frame["type"] for frame in self.session.ws.sent if frame.get("turn") == visual.turn_id],
            ["state", "text", "audio", "turn_end", "cancel"],
        )
        cancel, = self._camera_cancellations()
        self.assertEqual(cancel["session_reset_gen"], visual.session_reset_gen)
        self.assertTrue(visual.cancel_event.is_set())

    async def test_acknowledged_visual_turn_needs_no_cancel(self):
        visual = await self._answer("镜头里是什么？", camera=True)
        self.session._record_playback_ack(visual.last_sent_ack)

        self.session._retire_video_source()
        await self._drain_retirement()

        self.assertEqual(self._camera_cancellations(), [])
        self.assertFalse(visual.cancel_event.is_set())

    async def test_camera_retirement_targets_old_playback_after_task_feedback_starts(self):
        visual = await self._answer("镜头里是什么？", camera=True)
        self._past_playout_estimate()
        feedback = await self._answer("客厅灯已打开。", camera=False)
        playout_deadline = self.session.playout_end_mono

        self.session._retire_video_source()
        await self._drain_retirement()

        self.assertEqual([frame["turn"] for frame in self._camera_cancellations()], [visual.turn_id])
        self.assertIs(self.session.current_turn, feedback)
        self.assertFalse(feedback.cancel_event.is_set())
        self.assertEqual(self.session.playout_end_mono, playout_deadline)

    async def test_delayed_retirement_preserves_replacement_turn_after_resume(self):
        visual = await self._answer("镜头里是什么？", camera=True)
        self._past_playout_estimate()
        self.session._retire_video_source(permanent=False)
        self.session._resume_video_source()
        # Start the replacement before the asynchronous retirement coroutine runs.
        self.assertTrue(await self.session._start_text_turn(
            "继续看新的画面", keyframes=["next synthetic frame"],
            speaker_snap=server._QWEN_NO_SPEAKER_CONTEXT,
            expected_camera_gen=self.session._capture_camera_generation(),
        ))
        replacement = self.session.current_turn
        await self._drain_retirement()

        self.assertEqual([frame["turn"] for frame in self._camera_cancellations()], [visual.turn_id])
        self.assertNotEqual(replacement.camera_generation, visual.camera_generation)
        self.assertFalse(replacement.cancel_event.is_set())

    async def test_camera_cancel_fences_transport_after_session_reset(self):
        await self._answer("镜头里是什么？", camera=True)
        self._past_playout_estimate()
        async with self.session.ws_send_lock:
            self.session._retire_video_source()
            await asyncio.sleep(0)
            self.session.session_reset_gen += 1
        await self._drain_retirement()

        self.assertEqual(self._camera_cancellations(), [])


if __name__ == "__main__":
    unittest.main()
