'Round-26 P0/P1 audit regressions.'
from __future__ import annotations

import time
import unittest
from unittest.mock import Mock, patch
from embodied_skill_runtime.proactive_agent import ProactiveController
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, WorldBlackboard, WorldGraphStore
import test_v10_r25_audit_fixes as r25
import asyncio
import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock
import threading
from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.llm_client import CloudPlannerClient
from embodied_skill_runtime.mock_hal import MockRobotHAL
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
from embodied_skill_runtime.world_memory import TaskFrame
from embodied_skill_runtime.intent_router import RouteDecision
from server import smart_duplex_embodied_server as server
import io
from PIL import Image
from embodied_skill_runtime.visual_perception_v2 import SessionVisualTrackerV2
import test_v10_r23_audit_fixes as r23


class Round26ProposalAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.board = WorldBlackboard(self.store, HardwareStateBlackboard())
        self.orch = Mock()
        self.orch.handle_utterance.return_value = {"ok": False, "dropped": "planning_busy", "retryable": True}
        self.controller = ProactiveController(self.store, self.board, orch=self.orch)
        self.log_id = self.store.log_proactive_decision(
            trigger_source="fixture", decision="SPEAK", topic_key="desk-light", utterance="要打开台灯吗？",
            action_goal="打开台灯", thought="", outcome="SPOKEN",
        )
        self.proposal = self.board.set_pending_proposal(
            proposal_id="desk-offer", summary="打开台灯", goal_text="打开台灯", session_id="resident-call",
            owner_principal_id="resident", session_reset_gen=1, log_id=self.log_id,
        )
        self.generation = 1

    def _confirm(self):
        return self.controller.resolve_pending_proposal(
            True, proposal_id="desk-offer", session_id="resident-call", caller_role="user",
            caller_principal_id="resident", expected_session_gen=1, session_gen_fn=lambda: self.generation,
            reply_text="开吧",
        )

    def test_saturation_returns_retry_and_retains_exact_offer_until_admitted_once(self):
        refusal = self._confirm()
        self.assertEqual((refusal["ok"], refusal["accepted"], refusal["error"], refusal["retryable"]),
                         (False, False, "planning_busy", True))
        self.assertEqual(self.board.get_pending_proposal(), self.proposal)
        self.assertEqual(self.store.list_recent_proactive_logs()[0]["outcome"], "SPOKEN")

        self.orch.handle_utterance.return_value = {"ok": True, "queued": True}
        self.assertTrue(self._confirm()["accepted"])
        self.assertIsNone(self.board.get_pending_proposal())
        self.assertEqual(self.store.list_recent_proactive_logs()[0]["outcome"], "ENGAGED")
        self.assertFalse(self._confirm()["ok"])
        self.assertEqual(self.orch.handle_utterance.call_count, 2)

    def test_busy_does_not_restore_retired_or_superseded_offer(self):
        def refused_after_reset(*args, **kwargs):
            self.generation = 2
            return self.orch.handle_utterance.return_value

        self.orch.handle_utterance.side_effect = refused_after_reset
        self.assertFalse(self._confirm()["retryable"])
        self.assertIsNone(self.board.get_pending_proposal())

    def test_busy_does_not_extend_a_proposal_that_expired_during_admission(self):
        time_value = self.proposal["created_at"]

        def refuse_after_deadline(*args, **kwargs):
            nonlocal time_value
            time_value = self.proposal["expires_at"] + 1.0
            return self.orch.handle_utterance.return_value

        self.orch.handle_utterance.side_effect = refuse_after_deadline
        with patch("embodied_skill_runtime.world_memory.time.time", side_effect=lambda: time_value):
            self.assertFalse(self._confirm()["retryable"])
            self.assertIsNone(self.board.get_pending_proposal())

    def test_replacement_revision_survives_even_after_newer_offer_is_consumed(self):
        def refused_after_new_offer(*args, **kwargs):
            newer = self.board.set_pending_proposal(
                proposal_id="replacement", summary="关闭台灯", goal_text="关闭台灯",
                session_id="resident-call", owner_principal_id="resident", session_reset_gen=1,
            )
            self.assertIsNotNone(newer)
            self.assertIsNotNone(self.board.clear_pending_proposal(session_id="resident-call"))
            return self.orch.handle_utterance.return_value

        self.orch.handle_utterance.side_effect = refused_after_new_offer
        self.assertFalse(self._confirm()["retryable"])
        self.assertIsNone(self.board.get_pending_proposal())


class Round26OfflineCompoundPlanningTests(unittest.TestCase):
    setUp = r25.Round25SingleSessionRuntimeTests.setUp

    def test_each_named_lamp_uses_the_action_in_its_own_clause(self):
        for command in ("打开台灯，然后关闭吸顶灯", "打开台灯并关闭吸顶灯"):
            with self.subTest(command=command):
                self.hal.set_iot_device("light_study_01", "off")
                self.hal.set_iot_device("light_living_01", "on")
                result = self.orch.handle_utterance(command, async_mode=False, wait_timeout=2.0)
                self.assertTrue(result["ok"], result)
                lights = {device["did"]: device["power"] for device in self.hal.list_iot_devices()}
                self.assertEqual(lights["light_study_01"], "on")
                self.assertEqual(lights["light_living_01"], "off")

    def test_independent_timed_reminders_are_persisted_separately(self):
        result = self.orch.handle_utterance(
            "十分钟后提醒我喝水，然后二十分钟后提醒我休息", async_mode=False, wait_timeout=2.0,
        )
        self.assertTrue(result["ok"], result)
        first, second = self.wg.list_reminders()
        self.assertIn("喝水", first["title"])
        self.assertNotIn("休息", first["title"])
        self.assertIn("休息", second["title"])
        self.assertNotIn("喝水", second["title"])
        self.assertAlmostEqual(second["due_at"] - first["due_at"], 600.0, delta=2.0)

    def test_missing_time_only_clarifies_its_own_reminder(self):
        _, tasks, _, _, _ = self.orch.planner.offline_fallback_plan(
            "十分钟后提醒我喝水，另外明天提醒我休息", [], {},
        )
        self.assertEqual([task["tool"] for task in tasks], ["reminder_manage", "suspend_goal_and_ask"])
        self.assertEqual(tasks[0]["args"]["time_text"], "十分钟后")
        self.assertIn("休息", tasks[1]["args"]["goal_description"])

    def test_complete_half_hour_phrases_reach_durable_reminders(self):
        for phrase, delay in (("一个半小时后", 5400.0), ("两小时半后", 9000.0)):
            with self.subTest(phrase=phrase):
                started = time.time()
                result = self.orch.handle_utterance(f"{phrase}提醒我喝水", async_mode=False, wait_timeout=2.0)
                self.assertTrue(result["ok"], result)
                reminder = next(item for item in self.wg.list_reminders() if item["time_text"] == phrase)
                self.assertAlmostEqual(reminder["due_at"] - started, delay, delta=2.0)

    def test_cancel_uses_subject_and_time_after_an_ambiguous_request(self):
        for clock in ("明天早上8点", "明天早上9点"):
            self.orch.handle_utterance(f"{clock}提醒我喝水", async_mode=False, wait_timeout=2.0)
        self.orch.handle_utterance("取消喝水提醒", async_mode=False, wait_timeout=2.0)
        self.assertEqual(len(self.wg.list_reminders()), 2)

        self.orch.handle_utterance("取消明天早上八点的喝水提醒", async_mode=False, wait_timeout=2.0)
        self.assertEqual([item["time_text"] for item in self.wg.list_reminders()], ["明天早上9点"])

    def test_cancel_resolves_equivalent_relative_schedule_without_guessing(self):
        for schedule in ("十分钟后", "二十分钟后"):
            self.orch.handle_utterance(f"{schedule}提醒我休息", async_mode=False, wait_timeout=2.0)
        self.orch.handle_utterance("取消20分钟后的休息提醒", async_mode=False, wait_timeout=2.0)
        self.assertEqual([item["time_text"] for item in self.wg.list_reminders()], ["十分钟后"])


class Round26ProposalHttpTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = r25.Round25ServiceReceiptTests.asyncSetUp
    post = r25.Round25ServiceReceiptTests.post

    async def test_headless_proposal_busy_is_retryable_with_original_deadline(self):
        offer = self.hub.bb.set_pending_proposal(
            proposal_id="desk-offer", summary="打开台灯", goal_text="打开台灯",
        )
        busy = {"ok": False, "dropped": "planning_busy", "retryable": True}
        command = {"text": "开吧", "proposal_id": "desk-offer", "async_mode": False}
        with patch.object(self.hub.orch, "handle_utterance", return_value=busy):
            status, body, headers = await self.post("/api/utterance", command)
        self.assertEqual(status, 503, body)
        self.assertEqual(headers.get("Retry-After"), "1")
        self.assertFalse(body["ok"])
        self.assertTrue(body["retryable"])
        self.assertEqual(self.hub.bb.get_pending_proposal(), offer)

        with patch.object(self.hub.orch, "handle_utterance", return_value={"ok": True, "queued": True}):
            status, body, _ = await self.post("/api/utterance", command)
        self.assertEqual(status, 200, body)
        self.assertTrue(body["proposal"]["accepted"])
        self.assertIsNone(self.hub.bb.get_pending_proposal())


class Round26ProposalPlaybackTests(unittest.IsolatedAsyncioTestCase):
    _publish_offer = r23.Round23SliceAConversationTests._publish_offer
    asyncTearDown = r23.Round23SliceAConversationTests.asyncTearDown

    async def asyncSetUp(self) -> None:
        await r23.Round23SliceAConversationTests.asyncSetUp(self)
        self.proposal_time = time.time()
        read_proposal = self.board.get_pending_proposal
        proposal_clock = patch.object(
            self.board, "get_pending_proposal", side_effect=lambda: read_proposal(now=self.proposal_time),
        )
        proposal_clock.start()
        self.addCleanup(proposal_clock.stop)
        self.requested = asyncio.Event()
        self.session.qwen_ws = SimpleNamespace(
            closed=False, send_json=AsyncMock(side_effect=self._send_upstream), close=AsyncMock(),
        )
        self.session._qwen_active_conn_gen = 1
        self.session.ensure_upstream = AsyncMock(return_value=1)

    async def _send_upstream(self, frame: dict) -> None:
        if frame["type"] == "response.create":
            self.requested.set()

    async def _start_offer(self):
        event = self._publish_offer()
        self.assertTrue(await self.session._start_text_turn(
            event.text, priority_tag=event.priority, proposal_id=event.meta["proposal_id"],
        ))
        return self.session.current_turn

    def _expire_offer(self) -> None:
        self.proposal_time = self.board.get_pending_proposal()["expires_at"] + 0.1

    def _enqueue_reply(self, *, ending: bool = False) -> None:
        queue = self.session.active_turn_queue
        pcm = base64.b64encode(b"\x00\x00" * 320).decode("ascii")
        queue.offer({"type": "response.audio_transcript.delta", "delta": "Would you like a light check?"}, "caption")
        queue.offer({"type": "response.audio.delta", "delta": pcm}, "audio")
        if ending:
            queue.offer({"type": "response.done"}, "done", terminal=True)
            self.session.qwen_in_flight = False
            self.session.qwen_idle_event.set()

    def _turn_frames(self, turn):
        return [frame for frame in self.session.ws.sent if frame.get("turn") == turn.turn_id]

    def _observe_frames(self, kind: str) -> asyncio.Event:
        observed = asyncio.Event()
        send_json = self.session.ws.send_json

        async def send(frame):
            await send_json(frame)
            if frame["type"] == kind:
                observed.set()

        self.session.ws.send_json = send
        return observed

    async def test_expiry_during_upload_retires_unsent_provider_input(self) -> None:
        reached_update = asyncio.Event()
        release_update = asyncio.Event()
        upstream = self.session.qwen_ws

        async def send(frame):
            if frame["type"] == "session.update":
                reached_update.set()
                await release_update.wait()

        upstream.send_json.side_effect = send
        turn = await self._start_offer()
        try:
            await asyncio.wait_for(reached_update.wait(), 2)
            self._expire_offer()
        finally:
            release_update.set()
        await asyncio.wait_for(turn.task, 2)

        self.assertEqual([call.args[0]["type"] for call in upstream.send_json.await_args_list], ["session.update"])
        upstream.close.assert_awaited_once()
        self.assertEqual([frame["type"] for frame in self._turn_frames(turn)], ["state", "turn_end"])
        self.assertTrue(turn.terminal_sent)

    async def test_expiry_before_first_media_blocks_the_provider_reply(self) -> None:
        turn = await self._start_offer()
        await asyncio.wait_for(self.requested.wait(), 2)
        self._expire_offer()
        self._enqueue_reply(ending=True)
        await asyncio.wait_for(turn.task, 2)

        self.assertEqual([frame["type"] for frame in self._turn_frames(turn)], ["state", "turn_end"])
        self.assertTrue(turn.terminal_sent)
        self.assertEqual(turn.last_sent_ack, 0)
        self.assertEqual(self.session._capture_speech_fences().proposal_id, "")
        self.assertFalse(self.session.qwen_committed_history)

    async def test_replaced_offer_cancels_in_progress_playback(self) -> None:
        audio_sent = self._observe_frames("audio")
        turn = await self._start_offer()
        await asyncio.wait_for(self.requested.wait(), 2)
        self._enqueue_reply()
        await asyncio.wait_for(audio_sent.wait(), 2)
        self.board.clear_pending_proposal()
        replacement = self._publish_offer("replacement-offer")
        self._enqueue_reply(ending=True)
        await asyncio.wait_for(turn.task, 2)

        frames = self._turn_frames(turn)
        self.assertEqual([frame["type"] for frame in frames], ["state", "text", "audio", "cancel"])
        self.assertEqual(frames[-1]["reason"], "stale_proposal")
        self.assertTrue(turn.cancel_event.is_set())
        self.assertFalse(self.session.qwen_committed_history)
        self.assertEqual(self.board.get_pending_proposal()["proposal_id"], replacement.meta["proposal_id"])

    async def test_arbiter_cancels_expired_buffered_playback(self) -> None:
        cancelled = self._observe_frames("cancel")
        for append in (self.session._append_history_entry, self.session._append_qwen_committed):
            append("assistant", "Previous completed announcement", turn_id=0, proactive=True)
        turn = await self._start_offer()
        await asyncio.wait_for(self.requested.wait(), 2)
        self._enqueue_reply(ending=True)
        await asyncio.wait_for(turn.task, 2)
        self.assertTrue(turn.terminal_sent)
        self.assertGreater(turn.last_sent_ack, self.session.last_played_ack)
        self.assertEqual([item["turn_id"] for item in self.session._select_qwen_replay_items()], [0, turn.turn_id])
        self.session.playout_end_mono = time.monotonic() - 0.1
        self._expire_offer()
        self.session._arbiter_task = asyncio.create_task(self.session._arbiter_loop())
        try:
            self.session._arbiter_wake.set()
            await asyncio.wait_for(cancelled.wait(), 2)
            async with self.session._turn_switch_lock:
                self.assertTrue(self.session._qwen_context_dirty)
                self.assertEqual([item["turn_id"] for item in self.session.history], [0])
                self.assertEqual([item["turn_id"] for item in self.session._select_qwen_replay_items()], [0])
            self.session._record_playback_ack(turn.last_sent_ack)
            self.assertEqual(self.session._capture_speech_fences().proposal_id, "")
            self.assertTrue(turn.cancel_event.is_set())
        finally:
            await self.session.stop_background_loops()

    async def test_within_window_playback_still_opens_confirmation(self) -> None:
        turn = await self._start_offer()
        await asyncio.wait_for(self.requested.wait(), 2)
        self._enqueue_reply(ending=True)
        await asyncio.wait_for(turn.task, 2)
        self.assertEqual([frame["type"] for frame in self._turn_frames(turn)], ["state", "text", "audio", "turn_end"])
        self.assertEqual(self.session._capture_speech_fences().proposal_id, "")

        self.session._record_playback_ack(turn.last_sent_ack)
        self.assertEqual(self.session._capture_speech_fences().proposal_id, turn.proposal_id)
        self.assertEqual([item["turn_id"] for item in self.session._select_qwen_replay_items()], [turn.turn_id])


class Round26ScopedControlTests(unittest.TestCase):
    def setUp(self):
        store = WorldGraphStore(":memory:")
        self.addCleanup(store.close)
        self.hal = MockRobotHAL(speed_scale=0.02)
        hardware = HardwareStateBlackboard()
        self.bb = WorldBlackboard(store, hardware)
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, store, self.bb, hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def submit(self, text, *, async_mode=False):
        return self.orch.handle_utterance(
            text, async_mode=async_mode, wait_timeout=5.0,
            caller_role="admin", caller_principal_id="resident", session_id="resident-session",
        )

    def hold_first_recording(self):
        recording = self.hal.camera_record
        started, release = threading.Event(), threading.Event()

        def hold(*args, **kwargs):
            if not started.is_set():
                started.set()
                if not release.wait(5):
                    raise TimeoutError("Fixture did not release the recorder")
            return recording(*args, **kwargs)

        recorder = patch.object(self.hal, "camera_record", side_effect=hold)
        recorder.start()
        self.addCleanup(recorder.stop)
        self.addCleanup(release.set)
        return started, release

    def check_named_cancel(self, start, cancel, lease, state):
        self.assertTrue(self.submit(start)["ok"])
        self.assertIn(lease, self.orch.cleanup.snapshot()["active_leases"])
        self.assertTrue(state())
        started, release = self.hold_first_recording()
        recording = self.submit("用后摄录像30秒", async_mode=True)
        self.assertTrue(started.wait(2))
        try:
            result = self.submit(cancel)
            self.assertEqual(result["mode"], "PARTIAL_CANCEL", result)
            self.assertEqual(result["epoch_id"], recording["epoch_id"])
            self.assertNotIn(lease, result["active_leases"])
            self.assertFalse(state())
            self.assertTrue(any(task.endswith(":camera_record") for task in result["remaining_live"]))
        finally:
            release.set()
        completion = self.orch.wait_until_idle(timeout=4, expected_epoch=recording["epoch_id"])
        self.assertFalse(completion.get("timeout"), completion)
        recorder, = [node for node in self.orch.nodes.values() if node.tool == "camera_record"]
        self.assertEqual(recorder.status, "DONE")

    def test_named_follow_cancel_preserves_recording(self):
        self.check_named_cancel(
            "跟着我走", "取消跟随", "following",
            lambda: self.hal.get_hardware_snapshot().mobility["motion_mode"] == "FOLLOW",
        )

    def test_named_playback_cancel_preserves_recording(self):
        self.check_named_cancel(
            "播放电影", "取消播放", "media_playing",
            lambda: self.hal.get_hardware_snapshot().actuators["media_state"] == "playing",
        )
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "on")

    def test_named_playback_cancel_stops_committed_play_before_its_receipt(self):
        self.check_playback_cancel_at_receipt(receipt_before_stop=False)

    def test_playback_receipt_cannot_publish_after_the_cancel_mark(self):
        self.check_playback_cancel_at_receipt(receipt_before_stop=True)

    def check_playback_cancel_at_receipt(self, *, receipt_before_stop):
        media_set = self.hal.media_set
        run_node = self.orch._worker_run_node
        cancel_media = self.hal.cancel_media
        media_started, release_receipt = threading.Event(), threading.Event()
        worker_finished = threading.Event()
        recording_started, release_recording = self.hold_first_recording()

        def delay_play_receipt(action, *args, **kwargs):
            receipt = media_set(action, *args, **kwargs)
            if action == "play" and receipt.get("ok"):
                media_started.set()
                if not release_receipt.wait(5):
                    raise TimeoutError("Fixture did not release the playback receipt")
            return receipt

        def observe_worker(node):
            try:
                run_node(node)
            finally:
                if node.tool == "media_player":
                    worker_finished.set()

        def stop_play(cancel_event, *, epoch_id):
            if receipt_before_stop:
                release_receipt.set()
                self.assertTrue(worker_finished.wait(2))
                self.assertNotIn("media_playing", self.orch.cleanup.snapshot()["active_leases"])
            return cancel_media(cancel_event, epoch_id=epoch_id)

        with (
            patch.object(self.hal, "media_set", side_effect=delay_play_receipt),
            patch.object(self.hal, "cancel_media", side_effect=stop_play),
            patch.object(self.orch, "_worker_run_node", side_effect=observe_worker),
        ):
            result = self.submit("播放电影，同时用后摄录像30秒", async_mode=True)
            try:
                self.assertTrue(media_started.wait(2), result)
                self.assertTrue(recording_started.wait(2), result)
                self.assertNotIn("media_playing", self.orch.cleanup.snapshot()["active_leases"])
                self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "playing")
                cancelled = self.submit("取消播放")
                self.assertEqual(cancelled["mode"], "PARTIAL_CANCEL", cancelled)
                self.assertEqual(cancelled["epoch_id"], result["epoch_id"])
                self.assertTrue(any(task.endswith(":camera_record") for task in cancelled["remaining_live"]))
                self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "stopped")
            finally:
                release_receipt.set()
                release_recording.set()
            completion = self.orch.wait_until_idle(timeout=4, expected_epoch=result["epoch_id"])
        self.assertFalse(completion.get("timeout"), completion)
        terminals = {node["tool"]: node["status"] for node in completion["nodes"]}
        self.assertEqual(terminals["media_player"], "CANCELLED", completion)
        self.assertEqual(terminals["camera_record"], "DONE", completion)
        self.assertNotIn("media_playing", self.orch.cleanup.snapshot()["active_leases"])

    def test_media_cleanup_cannot_stop_replacement_before_lease_publication(self):
        self.assertTrue(self.submit("播放电影")["ok"])
        old_node, = [node for node in self.orch.nodes.values() if node.tool == "media_player"]
        # Simulate the next HAL commit before its receipt reaches lease publication.
        replacement = self.hal.media_set(
            "play", title="Replacement fixture", epoch_id=self.orch.epoch_id,
            cancel_event=threading.Event(),
        )
        self.assertTrue(replacement["ok"])
        self.orch._cancel_node_execution(old_node)
        self.assertEqual(self.hal.get_active_media_token(), replacement["_media_token"])

        cancelled = self.submit("取消播放")
        self.assertEqual(cancelled["mode"], "PARTIAL_CANCEL", cancelled)
        self.assertNotIn("media_playing", cancelled["active_leases"])
        self.assertEqual(self.hal.get_active_media_token(), replacement["_media_token"])

    def test_named_follow_cancel_stops_a_committed_start_before_its_receipt(self):
        start_follow = self.hal.start_follow
        started, release = threading.Event(), threading.Event()

        def delay_follow_receipt(*args, **kwargs):
            receipt = start_follow(*args, **kwargs)
            if receipt.get("ok"):
                started.set()
                if not release.wait(5):
                    raise TimeoutError("Fixture did not release the follow receipt")
            return receipt

        with patch.object(self.hal, "start_follow", side_effect=delay_follow_receipt):
            result = self.submit("跟着我走", async_mode=True)
            try:
                self.assertTrue(started.wait(2), result)
                self.assertNotIn("following", self.orch.cleanup.snapshot()["active_leases"])
                cancelled = self.submit("取消跟随")
                self.assertEqual(cancelled["mode"], "PARTIAL_CANCEL", cancelled)
                self.assertIsNone(self.hal.get_active_follow_token())
            finally:
                release.set()
            completion = self.orch.wait_until_idle(timeout=4, expected_epoch=result["epoch_id"])
        self.assertFalse(completion.get("timeout"), completion)
        self.assertNotIn("following", self.orch.cleanup.snapshot()["active_leases"])

    def test_light_preemption_preserves_established_follow_execution(self):
        self.assertTrue(self.submit("跟着我走")["ok"])
        follow_token = self.orch.cleanup.get_lease_token("following")
        self.assertIsNotNone(follow_token)
        started, release = self.hold_first_recording()
        self.submit("用后摄录像30秒", async_mode=True)
        self.assertTrue(started.wait(2))
        try:
            light = self.submit("打开客厅灯", async_mode=True)
            self.assertTrue(light["ok"], light)
        finally:
            release.set()
        completion = self.orch.wait_until_idle(timeout=4, expected_epoch=light["epoch_id"])
        self.assertFalse(completion.get("timeout"), completion)
        self.assertTrue(any(
            node["tool"] == "camera_record" and node["status"] == "DONE" for node in completion["nodes"]
        ), completion)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["motion_mode"], "FOLLOW")
        self.assertEqual(self.orch.cleanup.get_lease_token("following"), follow_token)
        self.assertEqual(self.bb.get_task_state(), "FOLLOWING_USER")

    def test_navigation_still_hands_off_the_chassis(self):
        self.assertTrue(self.submit("跟着我走")["ok"])
        self.assertIn("following", self.orch.cleanup.snapshot()["active_leases"])
        started, release = self.hold_first_recording()
        self.submit("用后摄录像30秒", async_mode=True)
        self.assertTrue(started.wait(2))
        try:
            result = self.submit("去卧室", async_mode=True)
            self.assertTrue(result["ok"], result)
        finally:
            release.set()
        completion = self.orch.wait_until_idle(timeout=4, expected_epoch=result["epoch_id"])
        self.assertFalse(completion.get("timeout"), completion)
        self.assertNotIn("following", self.orch.cleanup.snapshot()["active_leases"])
        mobility = self.hal.get_hardware_snapshot().mobility
        self.assertEqual(mobility["pose"]["known_room"], "卧室")
        self.assertEqual(mobility["motion_mode"], "IDLE")

    def test_retired_follow_lease_cannot_stop_a_new_execution(self):
        self.assertTrue(self.orch.handle_utterance(
            "跟着我走", async_mode=False, session_id="retiring-session", abort_check=lambda: False,
        )["ok"])
        old_token = self.orch.cleanup.get_lease_token("following")
        # A replacement HAL start may complete before the orchestrator records its new lease.
        replacement = self.hal.start_follow(
            epoch_id=self.orch.epoch_id, stop_token=self.hal.get_chassis_stop_token(),
        )
        self.assertTrue(replacement["ok"])
        self.assertNotEqual(old_token, replacement["follow_token"])
        self.orch.retire_session_follow("retiring-session")
        self.assertEqual(self.hal.get_active_follow_token(), replacement["follow_token"])

    def test_cancel_retires_react_finalizer_waiting_for_provider(self):
        client = Round26ContinuationCapacityTests.planner()
        conn, provider = r25.Round25PlannerCapacityTests._connection(self)
        self.orch.planner.llm = client
        with patch.object(client, "_open_conn", return_value=(conn, "/plan")) as open_conn:
            search = self.submit("帮我找一下眼镜落在哪儿了", async_mode=True)
            r25.Round25PlannerCapacityTests._receive_request(self, provider)
            self.assertTrue(conn.awaiting_headers.wait(2))
            with self.orch._state_lock:
                worker, = [
                    thread for thread in self.orch._active_threads
                    if thread.name == f"finalize-ep{search['epoch_id']}"
                ]
            result = self.submit("取消所有任务")
            self.assertEqual(result["mode"], "CANCEL_ALL", result)
            worker.join(1.5)
            self.assertFalse(worker.is_alive())
            open_conn.assert_called_once()


class Round26ContinuationCapacityTests(unittest.TestCase):
    _connection = r25.Round25PlannerCapacityTests._connection
    _receive_request = r25.Round25PlannerCapacityTests._receive_request

    @staticmethod
    def planner():
        return CloudPlannerClient(
            api_key="fixture", config_path="",
            primary_base_url="http://127.0.0.1:1", backup_base_url="http://127.0.0.1:2",
        )

    def test_only_two_blocking_followups_and_cancel_releases_their_slots(self):
        client = self.planner()
        first, first_provider = self._connection()
        second, second_provider = self._connection()
        third, third_provider = self._connection()
        abort = threading.Event()
        self.addCleanup(abort.set)
        output = {}
        body = b'{"choices":[{"message":{"content":"ready"}}]}'
        header = f"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {len(body)}\r\n\r\n".encode()

        def call(role, abort_check):
            output[role] = client.chat([], role=role, timeout=5.0, should_abort=abort_check)

        calls = [
            threading.Thread(target=call, args=("react_loop", abort.is_set), daemon=True),
            threading.Thread(target=call, args=("resume_arbiter", abort.is_set), daemon=True),
        ]
        with patch.object(client, "_open_conn", side_effect=[
            (first, "/plan"), (second, "/plan"), (third, "/plan"),
        ]) as open_conn:
            for thread, conn, provider in zip(calls, (first, second), (first_provider, second_provider)):
                thread.start()
                self._receive_request(provider)
                self.assertTrue(conn.awaiting_headers.wait(2))
            first_provider.sendall(header + body[:1])
            self.assertTrue(first.headers_read.wait(2))
            self.assertIsNone(first.sock)
            self.assertEqual(client.chat([], role="resume_arbiter")[1]["error"], "planning_busy")
            self.assertEqual(open_conn.call_count, 2)
            abort.set()
            for thread in calls:
                thread.join(1.5)
                self.assertFalse(thread.is_alive())
            for role in ("react_loop", "resume_arbiter"):
                self.assertTrue(output[role][1]["aborted"])
            third_provider.sendall(header + body)
            self.assertEqual(client.chat([], role="resume_arbiter")[0], "ready")
            self.assertEqual(open_conn.call_count, 3)

    def test_incomplete_body_uses_the_wall_clock_deadline(self):
        client = self.planner()
        conn, provider = self._connection()
        results = []
        waiter = threading.Thread(target=lambda: results.append(client.chat([], timeout=0.3)), daemon=True)
        with patch.object(client, "_open_conn", return_value=(conn, "/plan")) as open_conn:
            waiter.start()
            self._receive_request(provider)
            provider.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 50\r\n\r\n{")
            self.assertTrue(conn.headers_read.wait(1))
            waiter.join(1.5)
            self.assertFalse(waiter.is_alive())
            self.assertEqual(results[0][1]["error"], "planner_wall_clock_timeout")
            open_conn.assert_called_once()

    def test_fallback_only_receives_the_remaining_budget(self):
        client = self.planner()
        first, first_provider = self._connection()
        second, second_provider = self._connection()
        results = []
        waiter = threading.Thread(target=lambda: results.append(client.chat([], timeout=1.0)), daemon=True)
        with patch.object(client, "_open_conn", side_effect=[(first, "/plan"), (second, "/plan")]) as open_conn:
            waiter.start()
            self._receive_request(first_provider)
            first_provider.sendall(b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
            self._receive_request(second_provider)
            second_provider.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 50\r\n\r\n{")
            self.assertTrue(second.headers_read.wait(1))
            waiter.join(1.5)
            self.assertFalse(waiter.is_alive())
            self.assertEqual(results[0][1]["error"], "planner_wall_clock_timeout")
            self.assertEqual(open_conn.call_count, 2)
            primary, fallback = [call.kwargs["timeout"] for call in open_conn.call_args_list]
            self.assertLess(fallback, primary)


class Round26FollowLogoutTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = r25.Round25ServiceReceiptTests.asyncSetUp
    post = r25.Round25ServiceReceiptTests.post

    async def issue_skill(self, text, **context):
        with patch.object(
            r25._StubEngine, "classify_gate_5state",
            return_value=("K", {"K": 1.0, "C": 0.0}, 1.0),
        ):
            return await self.post("/api/utterance", {"text": text, "async_mode": False, **context})

    async def start_follow(self, **context):
        status, result, _ = await self.issue_skill("跟着我走", **context)
        self.assertEqual(status, 200, result)
        self.assertEqual(self.hub.hal.get_hardware_snapshot().mobility["motion_mode"], "FOLLOW", result)
        self.assertIn("following", self.hub.orch.cleanup.snapshot()["active_leases"])

    def assert_follow_retired(self):
        self.assertEqual(self.hub.hal.get_hardware_snapshot().mobility["motion_mode"], "IDLE")
        self.assertNotIn("following", self.hub.orch.cleanup.snapshot()["active_leases"])

    async def test_logout_retires_follow_before_the_next_login(self):
        async with self.client.ws_connect("/ws?video=0", headers=self.origin) as socket:
            ready = await socket.receive_json(timeout=2)
            self.assertEqual(ready["type"], "ready")
            await self.start_follow(session_id=ready["session_id"])
            status, result, _ = await self.post("/api/auth/logout", {})
            self.assertEqual(status, 200, result)
            self.assert_follow_retired()
        status, result, _ = await self.post("/api/auth/login", {"token": self.hub.auth.api_token})
        self.assertEqual(status, 200, result)
        status, result, _ = await self.issue_skill("去卧室")
        self.assertEqual(status, 200, result)
        self.assertEqual(self.hub.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "卧室")

    async def test_logout_retires_follow_started_without_a_websocket(self):
        await self.start_follow()
        status, result, _ = await self.post("/api/auth/logout", {})
        self.assertEqual(status, 200, result)
        self.assert_follow_retired()


class Round26ProfileEvidenceTests(unittest.TestCase):
    def test_delayed_self_reference_cannot_repopulate_an_enrolled_replacement(self):
        embedding = [1.0] + [0.0] * 7
        dialogue = {
            "role": "user",
            "text": "我喜欢爵士乐",
            "caller_role": "admin",
            "caller_principal_id": "fixture-admin",
        }

        def preference_patch(event_id):
            return {
                "patches": [{
                    "op": "UPSERT_PERSON_ATTR", "source_event_id": event_id,
                    "person": "我", "key": "音乐偏好", "value": "爵士乐",
                }],
            }, "", {"ok": True}

        for replacement_name in ("样例住户", "新样例住户"):
            with self.subTest(replacement_name=replacement_name), TemporaryDirectory() as directory:
                database = Path(directory) / "profile.sqlite"
                with WorldGraphStore(database) as foreground, WorldGraphStore(database) as worker:
                    original = foreground.upsert_person("样例住户", embedding)
                    self.assertTrue(foreground.upsert_person_attribute(original["person_id"], "音乐偏好", "爵士乐")["ok"])
                    old_event = foreground.enqueue_memory_event("dialogue_turn", dialogue)
                    replacement = {}

                    def re_enroll_during_consolidation(*_args, **_kwargs):
                        self.assertTrue(foreground.forget_person(original["person_id"]))
                        replacement.update(foreground.upsert_person(replacement_name, embedding))
                        self.assertNotEqual(replacement["person_id"], original["person_id"])
                        return preference_patch(old_event)

                    provider = SimpleNamespace(configured=True, chat_json=re_enroll_during_consolidation)
                    processor = AsyncMemoryProcessor(worker, llm=provider)
                    self.assertEqual(processor.process_pending_batch()["processed"], 1)
                with WorldGraphStore(database) as reopened:
                    self.assertEqual(reopened.list_person_attributes(replacement["person_id"]), [])
                    fresh_event = reopened.enqueue_memory_event("dialogue_turn", dialogue)
                    provider.chat_json = lambda *_args, **_kwargs: preference_patch(fresh_event)
                    processor = AsyncMemoryProcessor(reopened, llm=provider)
                    self.assertEqual(processor.process_pending_batch()["processed"], 1)
                    self.assertEqual(
                        [row["attr_value"] for row in reopened.list_person_attributes(replacement["person_id"])],
                        ["爵士乐"],
                    )

    def test_canonical_attribute_target_honors_the_display_name_cutoff(self):
        with WorldGraphStore(":memory:") as store:
            embedding = [1.0] + [0.0] * 7
            original = store.upsert_person("样例住户", embedding)
            observed_at = time.time()
            self.assertTrue(store.forget_person(original["person_id"]))
            replacement = store.upsert_person("样例住户", embedding)
            result = store.upsert_person_attribute(
                replacement["person_id"], "音乐偏好", "爵士乐", event_ts=observed_at,
            )
            self.assertEqual(result.get("rejected"), "tombstoned")
            self.assertEqual(store.list_person_attributes(replacement["person_id"]), [])

    def test_named_evidence_can_add_multiple_attributes_to_a_metadata_only_profile(self):
        with WorldGraphStore(":memory:") as store:
            observed_at = time.time() - 60.0
            for key, value in (("音乐偏好", "爵士乐"), ("饮食偏好", "水果")):
                result = store.upsert_person_attribute("样例住户", key, value, event_ts=observed_at)
                self.assertTrue(result["ok"], result)
            self.assertEqual(
                {row["attr_value"] for row in store.list_person_attributes("样例住户")},
                {"爵士乐", "水果"},
            )


class Round26ResumeAdmissionTests(unittest.TestCase):
    def test_reset_preserves_the_checkpoint_until_resumed_work_is_installed(self):
        for stage in ("sqlite_admission", "sqlite_commit", "resume_handoff"):
            with self.subTest(stage=stage), TemporaryDirectory() as directory:
                database = Path(directory) / "checkpoint.sqlite"
                self.assert_checkpoint_preserved(database, stage)

    def assert_checkpoint_preserved(self, database, stage):
        retired = Event()
        admit = Mock()
        release = Mock()

        def admit_current_session(session_id, is_current):
            self.assertEqual(session_id, "fixture-session")
            self.assertTrue(is_current())
            return release

        admit.side_effect = admit_current_session
        with WorldGraphStore(database) as store:
            hardware = HardwareStateBlackboard()
            board = WorldBlackboard(store, hardware)
            hal = MockRobotHAL()
            orch = AsyncPreemptibleOrchestrator(
                hal, store, board, hardware, SimpleNamespace(configured=False),
                admit_session_memory_write=admit,
            )
            try:
                frame = TaskFrame(
                    "saved-checkpoint", "播放电影", "USER_PAUSE", status="AWAITING_CONFIRM",
                    checkpoints={"_caller": {"role": "user", "principal_id": "resident"}},
                    nodes=[{"id": "media", "status": "PAUSED", "tool": "media_player", "args": {"action": "resume"}}],
                )
                self.assertIs(board.push_task_frame(frame), frame)
                newer = TaskFrame(
                    "newer-checkpoint", "深蹲计数", "USER_PAUSE", status="AWAITING_CONFIRM",
                    paused_at=frame.paused_at + 0.01,
                    checkpoints=frame.checkpoints,
                    nodes=[{
                        "id": "count", "status": "PAUSED", "tool": "fitness_counter", "args": {"exercise": "squat"},
                    }],
                )
                self.assertIs(board.push_task_frame(newer), newer)
                begin_transaction = store._begin_tx_if_needed_locked
                commit = store._commit_if_not_batched_locked
                release_unused = orch.cleanup.release_unused

                def begin_resume_write():
                    begin_transaction()
                    if stage == "sqlite_admission":
                        retired.set()

                def commit_resume_write():
                    if stage == "sqlite_commit" and admit.called:
                        retired.set()
                    commit()

                def hand_off_leases(*args, **kwargs):
                    if stage == "resume_handoff" and kwargs.get("reason") == "resume_handoff":
                        retired.set()
                    return release_unused(*args, **kwargs)

                with (
                    patch.object(store, "_begin_tx_if_needed_locked", side_effect=begin_resume_write),
                    patch.object(store, "_commit_if_not_batched_locked", side_effect=commit_resume_write),
                    patch.object(orch.cleanup, "release_unused", side_effect=hand_off_leases),
                    patch.object(hal, "media_set", wraps=hal.media_set) as media_set,
                ):
                    result = orch.handle_utterance(
                        "继续播放", async_mode=False, wait_timeout=4,
                        caller_role="user", caller_principal_id="resident",
                        session_id="fixture-session", origin_session_reset_gen=0,
                        abort_check=retired.is_set,
                    )
                    self.assertFalse(any(call.args[:1] == ("resume",) for call in media_set.call_args_list))
                self.assertEqual(result.get("dropped"), "session_reset")
                self.assertIs(board.peek_resumable_frame(), newer)
                self.assertEqual(
                    [(saved.frame_id, saved.status) for saved in board.iter_active_task_frames()],
                    [("saved-checkpoint", "AWAITING_CONFIRM"), ("newer-checkpoint", "AWAITING_CONFIRM")],
                )
                if stage == "sqlite_admission":
                    admit.assert_not_called()
                    release.assert_not_called()
                else:
                    admit.assert_called_once()
                    release.assert_called_once()
            finally:
                orch.shutdown()
        with WorldGraphStore(database) as reopened:
            self.assertEqual(
                [(saved.frame_id, saved.status) for saved in reopened.load_resumable_task_frames()],
                [("saved-checkpoint", "AWAITING_CONFIRM"), ("newer-checkpoint", "AWAITING_CONFIRM")],
            )


class Round26SynchronousReceiptTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = r25.Round25ServiceReceiptTests.asyncSetUp
    post = r25.Round25ServiceReceiptTests.post
    pause_worker = r25.Round25ServiceReceiptTests.pause_worker

    async def test_shared_reset_interrupts_an_admitted_synchronous_command(self):
        loop = asyncio.get_running_loop()
        projector_started = asyncio.Event()
        release_projector = threading.Event()
        projector_set = self.hub.hal.projector_set
        wait, wait_started, release_wait = self.pause_worker(self.hub.orch.wait_until_idle)

        def delay_projector(power, *args, **kwargs):
            if power == "on":
                loop.call_soon_threadsafe(projector_started.set)
                if not release_projector.wait(5):
                    raise TimeoutError("Fixture did not release the mock projector")
            return projector_set(power, *args, **kwargs)

        with (
            patch.object(self.hub.hal, "projector_set", side_effect=delay_projector),
            patch.object(self.hub.orch, "wait_until_idle", side_effect=wait),
        ):
            command = asyncio.create_task(self.post(
                "/api/utterance", {"text": "请打开会议PPT", "async_mode": False},
            ))
            try:
                await asyncio.wait_for(asyncio.gather(wait_started.wait(), projector_started.wait()), timeout=2)
                admitted_epoch = self.hub.orch.epoch_id
                status, reset, _ = await self.post("/api/reset", {"scope": "shared"})
                self.assertEqual(status, 200, reset)
                self.assertTrue(reset["shared_runtime_reset"])
                release_wait.set()
                status, response, headers = await asyncio.wait_for(command, timeout=3)
            finally:
                release_wait.set()
                release_projector.set()
                if not command.done():
                    command.cancel()
                    await asyncio.gather(command, return_exceptions=True)

        self.assertEqual(status, 409, response)
        self.assertFalse(response["ok"])
        self.assertTrue(response["accepted"])
        self.assertEqual(response["error"], "superseded")
        self.assertGreater(response["superseded_by"], admitted_epoch)
        self.assertEqual(response["result"]["final"]["superseded_by"], response["superseded_by"])
        self.assertNotIn("Retry-After", headers)
        self.assertEqual(self.hub.hal.get_hardware_snapshot().actuators["presentation_state"], "closed")

    async def test_synchronous_completion_reports_the_wait_outcome(self):
        cases = (
            ({"cancelled": True, "dropped": "session_reset"}, 409, "session_reset", {"dropped": "session_reset"}),
            ({"cancelled": True}, 409, "cancelled", {"cancelled": True}),
            ({"timeout": True}, 504, "completion_timeout", {"timeout": True}),
        )
        for final, expected_status, reason, details in cases:
            with self.subTest(final=final):
                result = {"ok": True, "epoch_id": 1, "final": final}
                with patch.object(self.hub.orch, "handle_utterance", return_value=result) as dispatch:
                    status, response, headers = await self.post(
                        "/api/utterance", {"text": "请打开会议PPT", "async_mode": False},
                    )
                self.assertEqual(status, expected_status, response)
                self.assertFalse(response["ok"])
                self.assertTrue(response["accepted"])
                self.assertEqual(response["error"], reason)
                self.assertEqual(response["result"]["final"], final)
                for key, value in details.items():
                    self.assertEqual(response[key], value)
                self.assertNotIn("Retry-After", headers)
                dispatch.assert_called_once()

    async def test_synchronous_failure_preserves_a_committed_prelude(self):
        async def committed_brake(*_args, **_kwargs):
            return {"ok": True, "hal": {"stop_token": 1}}

        route = RouteDecision("EMBODIED_SKILL_DAG", "Fixture compound command", reflex_action="STOP_CHASSIS")
        result = {"ok": True, "epoch_id": 1, "final": {"timeout": True}}
        with (
            patch.object(server, "_run_emergency_brake", new=committed_brake),
            patch.object(server.IntentRouter, "route", return_value=route),
            patch.object(self.hub.orch, "handle_utterance", return_value=result) as dispatch,
        ):
            status, response, headers = await self.post(
                "/api/utterance", {"text": "请打开会议PPT", "async_mode": False},
            )

        self.assertEqual(status, 504, response)
        self.assertFalse(response["ok"])
        self.assertTrue(response["committed"])
        self.assertTrue(response["timeout"])
        self.assertEqual(response["error"], "completion_timeout")
        self.assertNotIn("Retry-After", headers)
        dispatch.assert_called_once()

    async def test_async_command_can_still_return_an_admission_receipt(self):
        with patch.object(self.hub.orch, "handle_utterance", return_value={"ok": True, "queued": True}):
            status, response, _ = await self.post("/api/utterance", {"text": "请打开会议PPT"})

        self.assertEqual(status, 200, response)
        self.assertTrue(response["ok"])
        self.assertTrue(response["result"]["queued"])


def _jpeg(color: tuple[int, int, int]) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _seed_scene_transition(tracker: SessionVisualTrackerV2) -> tuple[str, str]:
    old = _jpeg((240, 10, 10))
    current = _jpeg((10, 210, 10))
    now = time.monotonic()
    for offset, image, sharpness in (
        (1.50, old, 100.0),
        (1.25, old, 250.0),
        (1.00, old, 180.0),
        (0.75, old, 160.0),
        (0.50, old, 120.0),
        (0.25, current, 10.0),
    ):
        tracker.push_frame(now - offset, image, {"n_faces": 0, "faces": [], "sharpness": sharpness})
    return old, current


class Round26TypedCurrentFrameTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = r23.Round23TypedAdmissionTests.asyncSetUp

    async def _submit(self, *, bound_http: bool, stale_view: bool):
        self.hub.async_proactive.touch_user_activity = Mock()
        self.hub.enqueue_memory_event = Mock()
        start = AsyncMock(return_value=True)

        async def start_text_turn(prompt_text, **kwargs):
            return await start(prompt_text, **kwargs)

        async with self.client.ws_connect("/ws?video=1") as socket:
            ready = await socket.receive_json(timeout=2)
            session = self.sessions[ready["session_id"]]
            camera_generation = session._capture_camera_generation()
            if stale_view:
                session.visual_tracker.push_frame(
                    time.monotonic() - 2.8, _jpeg((240, 10, 10)),
                    {"n_faces": 0, "faces": [], "sharpness": 250.0},
                )
            else:
                _seed_scene_transition(session.visual_tracker)
            text = "镜头里现在是什么颜色？"
            with (
                patch.object(self.engine, "classify_gate_5state", return_value=("C", {"C": 1.0}, 0.0)),
                patch.object(session, "_start_text_turn", new=start_text_turn),
            ):
                if bound_http:
                    async with self.client.post("/api/utterance", json={
                        "session_id": ready["session_id"], "text": text,
                    }) as response:
                        self.assertEqual(response.status, 200)
                else:
                    await socket.send_json({
                        "type": "text_utterance", "text": text, "request_id": 1,
                        "session_reset_gen": ready["session_reset_gen"],
                    })
                    while True:
                        receipt = await socket.receive_json(timeout=2)
                        if receipt.get("request_id") == 1:
                            self.assertEqual(receipt["type"], "input_text")
                            break

        start.assert_awaited_once()
        self.assertEqual(start.await_args.kwargs["expected_camera_gen"], camera_generation)
        return start.await_args.kwargs["keyframes"]

    def _assert_current_scene(self, keyframes):
        self.assertEqual(len(keyframes), 1)
        with Image.open(io.BytesIO(base64.b64decode(keyframes[0]))) as image:
            red, green, blue = image.getpixel((16, 16))
        self.assertGreater(green, 180)
        self.assertLess(red, 35)
        self.assertLess(blue, 35)

    async def test_typed_websocket_uses_the_current_scene(self):
        self._assert_current_scene(await self._submit(bound_http=False, stale_view=False))

    async def test_bound_http_uses_the_current_scene(self):
        self._assert_current_scene(await self._submit(bound_http=True, stale_view=False))

    async def test_typed_paths_send_no_frame_when_the_live_observation_has_expired(self):
        for bound_http in (False, True):
            with self.subTest(bound_http=bound_http):
                self.assertEqual(await self._submit(bound_http=bound_http, stale_view=True), [])


class Round26KeyframeSelectionTests(unittest.TestCase):
    def test_live_selection_preserves_explicit_speech_window_selection(self):
        tracker = SessionVisualTrackerV2()
        old, current = _seed_scene_transition(tracker)
        summary = tracker.get_summary()
        now = time.monotonic()

        self.assertEqual(tracker.select_keyframes(summary=summary, live_only=True, max_width=0), [current])
        self.assertEqual(tracker.select_keyframes(now - 1.75, end_mono=now, max_width=0), [old, old])

        tracker.retire_live_frames()
        tracker.push_frame(time.monotonic(), _jpeg((10, 10, 240)), {"n_faces": 0, "faces": []})
        self.assertEqual(tracker.select_keyframes(summary=summary, live_only=True, max_width=0), [])


if __name__ == "__main__":
    unittest.main()
