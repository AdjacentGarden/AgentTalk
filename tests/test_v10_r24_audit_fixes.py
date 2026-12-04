'Round-24 P0/P1 audit regressions.'
from __future__ import annotations

import asyncio
import threading
import time
import unittest
from unittest.mock import AsyncMock, Mock, patch
import test_v10_r23_audit_fixes as r23
from server import smart_duplex_embodied_server as server
from types import SimpleNamespace
from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.plan_compiler import PlanCompiler
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, TaskFrame, WorldBlackboard, WorldGraphStore
from test_v10_r13_audit_fixes import _ScriptedPlanner
import json
from embodied_skill_runtime.safety_kernel import RELATIVE_MOTION_TOOLS, SafetyKernel
from pathlib import Path
from tempfile import TemporaryDirectory
from embodied_skill_runtime.embodied_memory_mixin import DEFAULT_TOMBSTONE_TTL_S
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
import numpy as np
import base64
import os
from smart_duplex_vision_server import QwenTurnStale
from test_v10_r5_audit_fixes import _DummyEngine


_VISIBLE_SCENE = {
    "cam_on": True,
    "scene": "单人",
    "pose": "正视",
    "lip": "未知",
    "people": [{
        "registered": True,
        "person_id": "fixture_resident",
        "display_name": "Resident",
        "track_id": "fixture_track",
    }],
    "scene_card": "Fixture visual evidence",
}
_CHAT_RESULT = ("C", {"C": 1.0}, 0.0)


class _PauseWorker:
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.entered = asyncio.Event()
        self.release = threading.Event()

    def wait(self) -> None:
        self.loop.call_soon_threadsafe(self.entered.set)
        if not self.release.wait(3):
            raise TimeoutError("The fixture did not release its worker")


class Round24VoiceCameraFallbackTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = r23.Round23SliceAConversationTests.asyncSetUp
    asyncTearDown = r23.Round23SliceAConversationTests.asyncTearDown

    async def _evaluate_during_camera_pause(self, text, gate_result):
        session = self.session
        worker = _PauseWorker(self.loop)
        classify_camera = []

        def classify(**kwargs):
            classify_camera.append(kwargs["cam_on"])
            if len(classify_camera) == 1:
                worker.wait()
            return gate_result

        with (
            patch.object(self.engine, "classify_gate_5state", side_effect=classify),
            patch.object(session.visual_tracker, "get_summary", return_value=_VISIBLE_SCENE) as summary,
            patch.object(session.visual_tracker, "select_keyframes", return_value=["fixture-image"]) as select,
            patch.object(session, "_call_dispatch_from_5state", new_callable=AsyncMock) as dispatch,
        ):
            evaluation = asyncio.create_task(session._evaluate_and_route(
                self.pcm, is_prefix_probe=False, ai_speaking=False, epoch=1,
                delta_t_s=None, pre_sv=(text, ["Speech"], 0.95),
            ))
            try:
                await asyncio.wait_for(worker.entered.wait(), 2)
                session._retire_video_source(permanent=False)
                session._resume_video_source()
            finally:
                worker.release.set()
                await asyncio.wait_for(evaluation, 2)

        self.assertEqual(classify_camera, [True, False])
        summary.assert_called_once()
        select.assert_not_called()
        return dispatch

    async def test_voice_rechecks_the_gate_without_using_the_resumed_camera(self) -> None:
        dispatch = await self._evaluate_during_camera_pause("请介绍一下自然语言识别", _CHAT_RESULT)

        dispatch.assert_awaited_once()
        self.assertEqual(dispatch.await_args.args[3], [])
        evidence = dispatch.await_args.kwargs["speaker_snap"]
        self.assertEqual(evidence["speaker_ref"], "")
        self.assertFalse(evidence["registered_present"])
        self.assertIsNone(dispatch.await_args.kwargs["expected_camera_gen"])

    async def test_voice_camera_fallback_retains_the_deterministic_post_guard(self) -> None:
        self.hub.orch.has_active_tasks.return_value = False
        self.hub.orch.cleanup.has_active_leases.return_value = False
        dispatch = await self._evaluate_during_camera_pause("暂停", ("K", {"K": 1.0}, 0.0))

        dispatch.assert_not_awaited()
        self.assertTrue(any(frame.get("decision") == "R_IDLE_BARE_PAUSE_GUARD" for frame in self.session.ws.sent))

    async def test_late_dispatch_clears_captured_media_before_conversation(self) -> None:
        session = self.session
        self.hub.should_promote_c_to_k = Mock(return_value=(False, ""))
        worker = _PauseWorker(self.loop)

        def pending_activity():
            worker.wait()
            return False

        camera_gen = session._capture_camera_generation()
        speaker_snap = {
            "speaker_ref": "fixture_resident",
            "registered_present": ["fixture_resident"],
            "scene_card": "Fixture visual evidence",
            "_camera_generation": camera_gen,
        }
        with (
            patch.object(self.hub.orch, "has_active_tasks", side_effect=pending_activity),
            patch.object(server.DuplexSession, "_start_response_turn", new_callable=AsyncMock) as start,
        ):
            dispatch = asyncio.create_task(session._dispatch_from_5state(
                "C", self.pcm, "请介绍一下自然语言识别", ["fixture-image"],
                expected_camera_gen=camera_gen, speaker_snap=speaker_snap, allow_camera_fallback=True,
            ))
            try:
                await asyncio.wait_for(worker.entered.wait(), 2)
                session._retire_video_source(permanent=False)
                session._resume_video_source()
            finally:
                worker.release.set()
                self.assertIsNone(await asyncio.wait_for(dispatch, 2))

        start.assert_awaited_once()
        self.assertEqual(start.await_args.args[2], [])
        self.assertIsNone(start.await_args.kwargs["camera_generation"])
        self.assertEqual(start.await_args.kwargs["speaker_snap"]["speaker_ref"], "")

    async def test_voice_uses_audio_only_when_the_source_retires_at_playback_admission(self) -> None:
        session = self.session
        self.hub.should_promote_c_to_k = Mock(return_value=(False, ""))
        entering_turn = asyncio.Event()
        start = server.DuplexSession._start_response_turn

        async def observe_start(*args, **kwargs):
            entering_turn.set()
            await start(*args, **kwargs)

        camera_gen = session._capture_camera_generation()
        pipeline = AsyncMock()
        with (
            patch.object(server.DuplexSession, "_start_response_turn", new=observe_start),
            patch.object(session, "_run_turn_pipeline", new=pipeline),
        ):
            async with session._turn_switch_lock:
                dispatch = asyncio.create_task(session._dispatch_from_5state(
                    "C", self.pcm, "请介绍一下自然语言识别", ["fixture-image"],
                    expected_camera_gen=camera_gen, allow_camera_fallback=True,
                ))
                await asyncio.wait_for(entering_turn.wait(), 2)
                session._retire_video_source(permanent=False)
            self.assertIsNone(await asyncio.wait_for(dispatch, 2))
            await session.current_turn.task

        pipeline.assert_awaited_once()
        self.assertEqual(pipeline.await_args.args[3], [])
        self.assertIsNone(session.current_turn.camera_generation)

    async def test_camera_fallback_cannot_enroll_against_a_replacement_view(self) -> None:
        session = self.session
        original_gen = session._capture_camera_generation()
        session._retire_video_source(permanent=False)
        session._resume_video_source()
        with (
            patch.object(session.visual_tracker, "bind_person_from_live_view") as bind,
            patch.object(session, "_call_start_text_turn", new_callable=AsyncMock, return_value=True) as reply,
        ):
            await session._dispatch_from_5state(
                "C", None, "左边叫小明", [], expected_camera_gen=original_gen,
                enrollment_reference_mono=time.monotonic(), allow_camera_fallback=True,
            )

        bind.assert_not_called()
        self.assertIn("还没确认要登记哪位", reply.await_args.args[0])


    async def test_hardware_reply_survives_a_camera_pause_at_playback_admission(self) -> None:
        session = self.session
        camera_gen = session._capture_camera_generation()
        real_send = session.send_json

        async def send(payload, **kwargs):
            if payload.get("state") == "thinking":
                session._retire_video_source(permanent=False)
            return await real_send(payload, **kwargs)

        with (
            patch.object(session, "send_json", new=send),
            patch.object(session, "_run_text_turn_pipeline", new_callable=AsyncMock) as pipeline,
            patch.object(self.hub, "read_scoped_hardware_facts", create=True,
                         return_value=(self.hub.hal.get_hardware_snapshot(), "电量 82%")),
        ):
            receipt = await session._dispatch_from_5state(
                "K", self.pcm, "电量还有多少", [], expected_camera_gen=camera_gen, allow_camera_fallback=True,
            )
            self.assertIsNone(receipt)
            await session.current_turn.task

        pipeline.assert_awaited_once()
        turn, prompt = pipeline.await_args.args
        self.assertIsNone(turn.camera_generation)
        self.assertIn("电量 82%", prompt)


class Round24TypedCameraFallbackTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = r23.Round23TypedAdmissionTests.asyncSetUp

    async def _read_until_receipt(self, socket, request_id: int):
        while True:
            frame = await socket.receive_json(timeout=2)
            if frame.get("request_id") == request_id:
                return frame

    async def _check_typed_camera_fallback(self, *, bound_http: bool) -> None:
        self.hub.async_proactive.touch_user_activity = Mock()
        self.hub.enqueue_memory_event = Mock()
        worker = _PauseWorker(self.loop)
        text = "请介绍一下自然语言识别"
        start = AsyncMock(return_value=True)

        async def start_text_turn(prompt_text, **kwargs):
            return await start(prompt_text, **kwargs)

        def select_keyframes(*_args, **_kwargs):
            worker.wait()
            return ["fixture-image"]

        async with self.client.ws_connect("/ws?video=1") as socket:
            ready = await socket.receive_json(timeout=2)
            session = self.sessions[ready["session_id"]]
            with (
                patch.object(session.visual_tracker, "get_summary", return_value=_VISIBLE_SCENE),
                patch.object(session.visual_tracker, "select_keyframes", side_effect=select_keyframes) as select,
                patch.object(self.engine, "classify_gate_5state", return_value=_CHAT_RESULT) as classify,
                patch.object(session, "_start_text_turn", new=start_text_turn),
            ):
                if bound_http:
                    request = asyncio.create_task(self.client.post("/api/utterance", json={
                        "session_id": ready["session_id"], "text": text,
                    }))
                else:
                    await socket.send_json({
                        "type": "text_utterance", "session_reset_gen": ready["session_reset_gen"],
                        "request_id": 1, "text": text,
                    })
                try:
                    await asyncio.wait_for(worker.entered.wait(), 2)
                    session._retire_video_source(permanent=False)
                    session._resume_video_source()
                finally:
                    worker.release.set()

                if bound_http:
                    response = await asyncio.wait_for(request, 2)
                    async with response:
                        self.assertEqual(response.status, 200)
                else:
                    self.assertEqual((await self._read_until_receipt(socket, 1))["type"], "input_text")

                start.assert_awaited_once()
                classify.assert_called_once()
                select.assert_called_once()
                self.assertEqual(start.await_args.kwargs["keyframes"], [])
                self.assertIsNone(start.await_args.kwargs["expected_camera_gen"])
                self.assertEqual(start.await_args.kwargs["speaker_snap"]["speaker_ref"], "")

    async def test_websocket_text_keeps_its_receipt_after_camera_pause(self) -> None:
        await self._check_typed_camera_fallback(bound_http=False)

    async def test_bound_http_text_discards_keyframes_from_a_retired_source(self) -> None:
        await self._check_typed_camera_fallback(bound_http=True)


class Round24OrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hal = MockRobotHAL(speed_scale=0.06)
        hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, hardware)
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, self.store, self.board, hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def submit(self, text, principal="resident", **kwargs):
        return self.orch.handle_utterance(
            text, caller_role="user", caller_principal_id=principal, wait_timeout=4.0, **kwargs,
        )

    def save_checkpoint(self, *, status="SUSPENDED"):
        frame = TaskFrame(
            "saved-checkpoint", "播放电影", "USER_PAUSE", status=status,
            checkpoints={"_caller": {"role": "user", "principal_id": "resident"}},
            nodes=[{"id": "media", "status": "PAUSED", "tool": "media_player", "args": {"action": "resume"}}],
        )
        self.assertIsNotNone(self.board.push_task_frame(frame))
        return frame

    def test_decline_pause_ack_targets_requester(self):
        initial = self.submit("打开客厅灯", principal="another-resident", async_mode=False)
        self.assertTrue(initial["ok"], initial)
        self.assertEqual(self.orch.get_epoch_owner(self.orch.epoch_id), "another-resident")
        frame = self.save_checkpoint(status="AWAITING_CONFIRM")
        receipt = self.submit(
            "不用继续了", async_mode=False, session_id="resident-session", origin_session_reset_gen=3,
        )
        self.assertEqual(receipt["mode"], "DROP_RESUMABLE")
        self.assertEqual(receipt["dropped_frame_id"], frame.frame_id)
        ack = next(e for e in self.board.proactive_events if e.meta.get("mode") == "DROP_RESUMABLE")
        self.assertIsNone(ack.epoch_id)
        self.assertTrue(ack.meta["scoped_to_requester"])
        self.assertEqual(ack.meta["target_principal_id"], "resident")
        self.assertEqual((ack.meta["target_session_id"], ack.meta["target_session_reset_gen"]), ("resident-session", 3))

    def test_named_cancel_preserves_recording_and_checkpoint(self):
        checkpoint = self.save_checkpoint()
        self.orch.llm = _ScriptedPlanner([
            {"id": "navigation", "tool": "navigate_to_room", "args": {"room_name": "书房"}},
            {"id": "recording", "tool": "camera_record", "args": {"camera": "back", "duration_s": 3}},
        ])
        nav_ready, recording_ready, release = threading.Event(), threading.Event(), threading.Event()

        def hold_action(ready):
            def run(*_args, **_kwargs):
                ready.set()
                if not release.wait(5.0):
                    raise TimeoutError("Test did not release task")
                return {"ok": True}
            return run

        with (
            patch.object(self.hal, "nav_goto", side_effect=hold_action(nav_ready)),
            patch.object(self.hal, "camera_record", side_effect=hold_action(recording_ready)),
        ):
            try:
                self.assertTrue(self.submit("去书房并在后台用后摄录一段视频", async_mode=True)["ok"])
                self.assertTrue(nav_ready.wait(2.0))
                self.assertTrue(recording_ready.wait(2.0))
                receipt = self.submit(
                    "取消导航", async_mode=False, session_id="resident-session", origin_session_reset_gen=7,
                )
                self.assertEqual(receipt["mode"], "PARTIAL_CANCEL")
                self.assertEqual(receipt["cancelled_ids"], ["navigation"])
                self.assertEqual(receipt["remaining_live"], ["recording:camera_record"])
                self.assertIn(checkpoint.frame_id, {frame.frame_id for frame in self.board.iter_active_task_frames()})
                ack = next(e for e in self.board.proactive_events if e.meta.get("mode") == "PARTIAL_CANCEL")
                self.assertEqual((ack.meta["target_session_id"], ack.meta["target_session_reset_gen"]), ("resident-session", 7))
            finally:
                release.set()

    def test_worker_and_finalizer_launch_failures_settle_epoch(self):
        self.orch.llm = _ScriptedPlanner([
            {"id": "first", "tool": "run_hardware_self_check", "args": {"scope": "sensors"}},
            {"id": "recording", "tool": "camera_record", "args": {"camera": "back", "duration_s": 3}},
        ])
        start = threading.Thread.start
        failed = set()

        def start_thread(worker):
            if worker.name == "dag-first":
                category = "worker"
            elif worker.name.startswith("finalize-ep"):
                category = "finalizer"
            else:
                category = ""
            if category and category not in failed:
                failed.add(category)
                raise RuntimeError("Fixture rejected thread startup once")
            return start(worker)

        with patch.object(threading.Thread, "start", new=start_thread):
            result = self.submit("请自检并用后摄录一段视频", async_mode=False)
        self.assertEqual(failed, {"worker", "finalizer"})
        nodes = {node["id"]: node for node in result["final"]["nodes"]}
        self.assertEqual(nodes["first"]["status"], "FAILED")
        self.assertEqual(nodes["recording"]["status"], "DONE")
        self.assertEqual(nodes["first"]["error"], "worker_start_failed")
        with self.orch._state_lock:
            self.assertTrue(all(thread.ident is not None for thread in self.orch._active_threads))
        self.assertFalse(self.orch.has_active_tasks())

    def test_reset_of_editing_session_preserves_original_fitness_target_at_start(self):
        before_start, allow_start, edit_reset = threading.Event(), threading.Event(), threading.Event()
        real_start = self.hal.fitness_start

        def hold_start(**kwargs):
            before_start.set()
            if not allow_start.wait(5.0):
                raise TimeoutError("Test did not release fitness startup")
            return real_start(**kwargs)

        with patch.object(self.hal, "fitness_start", side_effect=hold_start):
            try:
                self.assertTrue(self.submit("帮我数7个俯卧撑", async_mode=True, session_id="original")["ok"])
                self.assertTrue(before_start.wait(2.0))
                epoch = self.orch.epoch_id
                scheduled = self.submit(
                    "改成4个", async_mode=False, session_id="editing", abort_check=edit_reset.is_set,
                )
                self.assertEqual(scheduled["hot_scheduled"], ["fitness_counter.target_count=4"])
                edit_reset.set()
            finally:
                allow_start.set()
            result = self.orch.wait_until_idle(expected_epoch=epoch, timeout=4.0)
        fitness = next(node for node in result["nodes"] if node["tool"] == "fitness_counter")
        self.assertEqual(fitness["result"]["target_count"], 7)

    def test_fitness_edit_rechecks_its_session_at_live_hal_commit(self):
        edit_reset = threading.Event()
        real_update = self.hal.fitness_update_target
        self.hal.speed_scale = 0.12

        def update_after_reset(*args, **kwargs):
            edit_reset.set()
            return real_update(*args, **kwargs)

        self.assertTrue(self.submit("帮我数10个俯卧撑", async_mode=True, session_id="original")["ok"])
        deadline = time.monotonic() + 3.0
        while self.hal.get_hardware_snapshot().actuators["fitness_state"] != "running" and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["fitness_state"], "running")
        with patch.object(self.hal, "fitness_update_target", side_effect=update_after_reset):
            result = self.submit("改成4个", async_mode=False, session_id="editing", abort_check=edit_reset.is_set)
        self.assertEqual(result.get("dropped"), "session_reset")
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["fitness_target"], 10)

    def test_fitness_start_uses_latest_authorized_edit_after_other_sessions_retire(self):
        before_start, allow_start = threading.Event(), threading.Event()
        retire_b, retire_c = threading.Event(), threading.Event()
        real_start = self.hal.fitness_start
        self.hal.speed_scale = 0.2

        def hold_start(**kwargs):
            before_start.set()
            if not allow_start.wait(5.0):
                raise TimeoutError("Test did not release fitness startup")
            return real_start(**kwargs)

        def edit_target(target, session, abort_check):
            return self.submit(f"改成{target}个", async_mode=True, session_id=session, abort_check=abort_check)

        with (
            patch.object(self.hal, "fitness_start", side_effect=hold_start),
            patch("embodied_skill_runtime.async_orchestrator.MAX_FITNESS_EDIT_SESSIONS", 2),
        ):
            try:
                self.assertTrue(self.submit("帮我数8个俯卧撑", async_mode=True, session_id="original")["ok"])
                self.assertTrue(before_start.wait(2.0))
                epoch = self.orch.epoch_id
                self.assertEqual(edit_target(5, "editing-a", lambda: False)["hot_scheduled"], ["fitness_counter.target_count=5"])
                self.assertEqual(edit_target(4, "editing-b", retire_b.is_set)["hot_scheduled"], ["fitness_counter.target_count=4"])
                self.assertEqual(edit_target(3, "editing-c", retire_c.is_set)["error"], "fitness_edit_capacity")
                self.assertEqual(edit_target(6, "editing-a", lambda: False)["hot_scheduled"], ["fitness_counter.target_count=6"])
                retire_b.set()
                self.assertEqual(edit_target(3, "editing-c", retire_c.is_set)["hot_scheduled"], ["fitness_counter.target_count=3"])
                retire_c.set()
            finally:
                allow_start.set()
            deadline = time.monotonic() + 2.0
            while self.hal.get_hardware_snapshot().actuators["fitness_state"] != "running" and time.monotonic() < deadline:
                time.sleep(0.01)
            active = self.hal.get_hardware_snapshot().actuators
            self.assertEqual((active["fitness_state"], active["fitness_target"]), ("running", 6))
            with self.orch._state_lock:
                frame = self.orch._freeze_current_epoch_to_frame_locked("USER_PAUSE")
            self.assertEqual(frame.checkpoints["fitness"]["target_count"], 6)
            result = self.orch.wait_until_idle(expected_epoch=epoch, timeout=4.0)
        fitness = next(node for node in result["nodes"] if node["tool"] == "fitness_counter")
        self.assertEqual(fitness["result"]["target_count"], 6)

    def test_chained_recovery_defers_streamed_navigation_to_live_hardware_check(self):
        steps = [
            {"id": "recover", "tool": "recover_motion_safe_stop", "args": {}},
            {"id": "diag", "tool": "run_hardware_self_check", "args": {"scope": "mobility"}, "depends_on": ["recover"]},
            {"id": "nav", "tool": "navigate_to_room", "args": {"room_name": "书房"}, "depends_on": ["diag"]},
        ]
        self.assertEqual(PlanCompiler.deferred_safe_stop_ids(steps), {"diag", "nav"})
        self.hal.inject_fault("safe_stop")
        self.hal.inject_fault("clear_obstacle")
        self.orch.llm = _ScriptedPlanner(steps)
        result = self.submit("先恢复急停，自检一下，然后去书房", async_mode=False)
        self.assertEqual({node["id"]: node["status"] for node in result["final"]["nodes"]}, {
            "recover": "DONE", "diag": "DONE", "nav": "DONE",
        })
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "书房")

    def test_appended_recovery_admits_ordered_motion_after_auto_wiring(self):
        self.orch.llm = _ScriptedPlanner([
            {"id": "recording", "tool": "camera_record", "args": {"camera": "back", "duration_s": 3}},
        ])
        recording_ready, release_recording = threading.Event(), threading.Event()

        def hold_recording(*_args, **_kwargs):
            recording_ready.set()
            if not release_recording.wait(5.0):
                raise TimeoutError("Test did not release recording")
            return {"ok": True}

        class AppendPlanner(_ScriptedPlanner):
            def chat_stream_lines(self, messages, *, on_line, **kwargs):
                on_line(json.dumps({"type": "decision", "mode": "APPEND_QUEUE"}))
                return super().chat_stream_lines(messages, on_line=on_line, **kwargs)

        with (
            patch.object(self.hal, "camera_record", side_effect=hold_recording),
            patch.object(self.hal, "move_delta", wraps=self.hal.move_delta) as movement,
        ):
            try:
                self.assertTrue(self.submit("在后台用后摄录一段视频", async_mode=True)["ok"])
                self.assertTrue(recording_ready.wait(2.0))
                self.hal.inject_fault("safe_stop")
                self.hal.inject_fault("clear_obstacle")
                self.assertEqual(self.hal.get_hardware_snapshot().mobility["nav_stack_state"], "SAFE_STOP")
                self.orch.llm = AppendPlanner([
                    {"id": "recover", "tool": "recover_motion_safe_stop", "args": {}},
                    {"id": "diag", "tool": "run_hardware_self_check", "args": {"scope": "mobility"}, "depends_on": ["recover"]},
                    {"id": "first", "tool": "move_delta", "args": {"forward_m": 0.2}, "depends_on": ["diag"]},
                    {"id": "second", "tool": "move_delta", "args": {"forward_m": -0.1}},
                ])
                appended = self.submit("顺便恢复急停，然后自检，然后前进0.2米，再后退0.1米", async_mode=True)
                self.assertEqual(appended["mode"], "APPEND_QUEUE")
            finally:
                release_recording.set()
            result = self.orch.wait_until_idle(expected_epoch=appended["epoch_id"], timeout=4.0)
        self.assertEqual({node["tool"] for node in result["nodes"] if node["status"] == "DONE"}, {
            "camera_record", "recover_motion_safe_stop", "run_hardware_self_check", "move_delta",
        })
        self.assertEqual([call.args[0] for call in movement.call_args_list], [0.2, -0.1])

    def test_pause_preserves_an_authorized_edit_of_pending_fitness(self):
        before_head, allow_head = threading.Event(), threading.Event()
        later_edit_retired = threading.Event()
        real_head = self.hal.set_head_pitch

        def hold_head(pitch_deg, *args, **kwargs):
            if pitch_deg >= 12:
                before_head.set()
                if not allow_head.wait(5.0):
                    raise TimeoutError("Test did not release fitness preparation")
            return real_head(pitch_deg, *args, **kwargs)

        with patch.object(self.hal, "set_head_pitch", side_effect=hold_head):
            try:
                self.assertTrue(self.submit("帮我数7个俯卧撑", async_mode=True, session_id="original")["ok"])
                self.assertTrue(before_head.wait(2.0))
                scheduled = self.submit(
                    "改成4个", async_mode=True, session_id="editing", abort_check=lambda: False,
                )
                self.assertEqual(scheduled["hot_scheduled"], ["fitness_counter.target_count=4"])
                later_edit = self.submit(
                    "改成3个", async_mode=True, session_id="editing-later", abort_check=later_edit_retired.is_set,
                )
                self.assertEqual(later_edit["hot_scheduled"], ["fitness_counter.target_count=3"])
                later_edit_retired.set()
                paused = self.submit("暂停一下", async_mode=False, session_id="original")
                self.assertEqual(paused["mode"], "PAUSE_CURRENT")
                frame = self.board.iter_active_task_frames()[0]
                fitness = next(node for node in frame.remaining_nodes() if node["tool"] == "fitness_counter")
                self.assertEqual(fitness["args"]["target_count"], 4)
                self.assertEqual(frame.checkpoints["fitness"]["target_count"], 4)
            finally:
                allow_head.set()


class RelativeMotionSequenceTests(unittest.TestCase):
    utterance = "理想同学，先往前走半米，然后再后退20厘米"
    forward = {"id": "first", "tool": "move_delta", "args": {"forward_m": 0.5}}
    backward = {"id": "second", "tool": "move_delta", "args": {"forward_m": -0.2}}

    def setUp(self):
        store = WorldGraphStore(":memory:")
        self.addCleanup(store.close)
        self.hal = MockRobotHAL(speed_scale=0.02)
        hardware = HardwareStateBlackboard()
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, store, WorldBlackboard(store, hardware), hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def _submit(self, may_move=None, text=None, **kwargs):
        return self.orch.handle_utterance(
            self.utterance if text is None else text,
            async_mode=kwargs.pop("async_mode", False), wait_timeout=3, caller_role="user",
            caller_principal_id="resident", abort_check=may_move, **kwargs,
        )

    def _compile(self, tasks):
        return PlanCompiler.compile(
            self.utterance, tasks, [], self.hal.list_iot_devices(),
            self.hal.get_hardware_snapshot().to_dict(),
        )

    def _record_motion_calls(self):
        return patch.object(self.hal, "move_delta", wraps=self.hal.move_delta)

    def test_offline_planner_and_worker_apply_distinct_steps_in_order(self):
        with self._record_motion_calls() as movement:
            result = self._submit()

        nodes = [node for node in result["final"]["nodes"] if node["tool"] in RELATIVE_MOTION_TOOLS]
        self.assertEqual([node["status"] for node in nodes], ["DONE", "DONE"])
        self.assertEqual([node["relative_motion_index"] for node in nodes], [0, 1])
        self.assertIn(nodes[0]["id"], nodes[1]["depends_on"])
        self.assertEqual([call.args[0] for call in movement.call_args_list], [0.5, -0.2])

    def test_batch_requires_the_complete_ordered_sequence_and_binds_dependencies(self):
        result = self._compile([self.forward, self.backward])
        self.assertEqual([task["id"] for task in result.tasks], ["first", "second"])
        self.assertEqual(result.tasks[1]["depends_on"], ["first"])

        backwards_first = {**self.forward, "depends_on": ["second"]}
        for tasks in (
            [self.forward],
            [self.backward, self.forward],
            [self.forward, {**self.backward, "args": {"forward_m": -0.1}}],
            [self.forward, self.backward, {**self.forward, "id": "extra"}],
            [backwards_first, {**self.backward, "depends_on": ["first"]}],
        ):
            with self.subTest(tasks=tasks):
                rejected = self._compile(tasks)
                self.assertFalse(rejected.tasks)
                self.assertTrue(rejected.rejected)

    def test_explicit_magnitude_and_axis_are_checked_against_each_clause(self):
        cases = (
            ("左转一百八十度随后前进30厘米再右转45度", (180, 0.3, -45)),
            ("先前进0.2米，再前进半米", (0.2, 0.5)),
            ("先往前走半米，再左转90度，然后看看周围", (0.5, 90)),
        )
        for text, values in cases:
            with self.subTest(text=text):
                sequence = SafetyKernel.relative_motion_sequence(text)
                self.assertEqual(tuple(step.value for step in sequence), values)
        for text in (
            "左转九十度，右转九十度",
            "左转负90度然后右转90度",
            "左转一百五度然后右转90度",
            "先前进半圈，然后后退20厘米",
            "先前进半米，然后不要再后退20厘米",
            "不要再前进半米然后后退20厘米",
        ):
            with self.subTest(text=text), self._record_motion_calls() as movement:
                self.assertEqual(SafetyKernel.relative_motion_sequence(text), ())
                self._submit(text=text)
                movement.assert_not_called()

    def test_stream_waits_to_launch_until_the_sequence_is_complete(self):
        first_staged = threading.Event()
        finish_plan = threading.Event()
        moved = threading.Event()
        original_move = self.hal.move_delta

        def observe_motion(*args, **kwargs):
            moved.set()
            return original_move(*args, **kwargs)

        def stream(_messages, *, on_line, **_kwargs):
            on_line(json.dumps(self.forward))
            first_staged.set()
            if not finish_plan.wait(3):
                raise TimeoutError("test did not release planner")
            on_line(json.dumps(self.backward))
            return "", {"ok": True}

        self.orch.llm = SimpleNamespace(configured=True, chat_stream_lines=stream)
        with patch.object(self.hal, "move_delta", side_effect=observe_motion) as movement:
            self._submit(async_mode=True, wait_ack_timeout=0)
            try:
                self.assertTrue(first_staged.wait(2))
                self.assertFalse(moved.wait(0.14))
            finally:
                finish_plan.set()
            final = self.orch.wait_until_idle(expected_epoch=self.orch.epoch_id, timeout=3)
            self.assertFalse(final.get("timeout"), final)
            self.assertEqual([call.args[0] for call in movement.call_args_list], [0.5, -0.2])

    def test_mismatched_stream_never_runs_the_already_staged_prefix(self):
        def stream(_messages, *, on_line, **_kwargs):
            on_line(json.dumps(self.forward))
            on_line(json.dumps({**self.backward, "args": {"forward_m": 0.2}, "_relative_motion_index": 1}))
            return "", {"ok": True}

        self.orch.llm = SimpleNamespace(configured=True, chat_stream_lines=stream)
        with self._record_motion_calls() as movement:
            result = self._submit()
            movement.assert_not_called()

        self.assertTrue(result["final"]["rejected"])
        self.assertEqual(result["dag"]["nodes"][0]["status"], "FAILED")

    def test_incomplete_stream_or_missing_prerequisite_blocks_every_step(self):
        choices = (
            [self.forward],
            [self.forward, {**self.backward, "depends_on": ["missing"]}],
        )
        for tasks in choices:
            def stream(_messages, *, on_line, **_kwargs):
                for task in tasks:
                    on_line(json.dumps(task))
                return "", {"ok": True}

            self.orch.llm = SimpleNamespace(configured=True, chat_stream_lines=stream)
            with self.subTest(tasks=tasks), self._record_motion_calls() as movement:
                result = self._submit()
                movement.assert_not_called()
                self.assertTrue(result["final"]["rejected"])

    def test_batch_pruning_a_dependency_rejects_the_entire_chain(self):
        interposed = {
            "id": "capture", "tool": "camera_capture", "args": {"camera": "front"},
            "depends_on": ["first"],
        }
        hardware = self.hal.get_hardware_snapshot().to_dict()
        hardware["sensors_and_compute"]["front_cam_ok"] = False
        compiled = PlanCompiler.compile(
            self.utterance, [self.forward, interposed, {**self.backward, "depends_on": ["capture"]}],
            [], self.hal.list_iot_devices(), hardware,
        )
        self.assertFalse(compiled.tasks)
        self.assertTrue(compiled.rejected)

    def test_worker_keeps_own_admission_and_rejects_unbound_motion_hints(self):
        with self._record_motion_calls() as movement:
            node = self.orch._make_dag_node(
                {**self.backward, "_relative_motion_index": 1}, 0, self.orch.epoch_id,
                utterance=self.utterance,
            )
            self.assertTrue(self.orch._execute_node_work(node)["safety_blocked"])
            bound_but_retired = self.orch._make_dag_node(
                self.backward, 0, self.orch.epoch_id, utterance=self.utterance,
                relative_motion_index=1, abort_check=lambda: True,
            )
            self.assertTrue(self.orch._execute_node_work(bound_but_retired)["cancelled"])
            bound_but_stale = self.orch._make_dag_node(
                self.forward, 0, self.orch.epoch_id, utterance=self.utterance,
                relative_motion_index=0, chassis_stop_token=self.hal.get_chassis_stop_token() - 1,
            )
            self.assertTrue(self.orch._execute_node_work(bound_but_stale)["cancelled"])
            movement.assert_not_called()


class Round24SliceCMemoryTests(unittest.TestCase):
    def test_room_deletion_fences_durable_scene_updates_across_reteach(self) -> None:
        room = "书房"
        dialogue = {
            "role": "user",
            "text": "默认在书房投影",
            "caller_role": "user",
            "caller_principal_id": "resident",
        }
        receipt = {
            "tool": "media_player",
            "scene": "projection",
            "ok": True,
            "receipt": {"room": room, "media": {"title": "Sample", "state": "playing"}},
            "caller_role": "user",
            "caller_principal_id": "resident",
        }
        drift = {
            "tool": "navigate_to_room",
            "ok": False,
            "room_name": room,
            "receipt": {"error": "pose drift"},
            "caller_role": "user",
            "caller_principal_id": "resident",
        }
        with TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite"
            with WorldGraphStore(database) as writer:
                writer.upsert_scene_preference("projection", "default_location", room, owner_scope="resident")
                writer.upsert_scene_preference("projection", "habit", "dim", owner_scope="resident", room_name="卧室")
                # Older stores recorded a default location in the value without a room column.
                writer._conn.execute("UPDATE scene_preferences SET room_name = '' WHERE pref_key = 'default_location'")
                writer._conn.execute("UPDATE scene_memory SET room_name = '' WHERE mem_key = 'resident:default_location'")
                writer._conn.commit()
                old_ts = time.time() - 10.0
                writer.enqueue_memory_event("dialogue_turn", dialogue, ts=old_ts)
                writer.enqueue_memory_event("task_receipt", receipt, ts=old_ts + 1)
                writer.enqueue_memory_event("task_receipt", drift, ts=old_ts + 2)
                self.assertTrue(writer.delete_room(room))
                self.assertIsNone(writer.get_room(room))
                self.assertIsNone(writer._conn.execute(
                    "SELECT 1 FROM scene_memory WHERE mem_key = 'resident:default_location'"
                ).fetchone())
                self.assertEqual(set(writer.get_scene_preferences("projection", owner_scope="resident")), {"habit"})
                writer.upsert_room(room, -2.0, 2.0, 0.0)

            with WorldGraphStore(database) as worker:
                processor = AsyncMemoryProcessor(worker, use_llm=False)
                self.assertEqual(processor.process_pending_batch()["processed"], 3)
                self.assertEqual(set(worker.get_scene_preferences("projection", owner_scope="resident")), {"habit"})
                self.assertEqual(worker.get_room(room)["stale"], 0)
                fresh_ts = time.time() + 1.0
                worker.enqueue_memory_event("dialogue_turn", dialogue, ts=fresh_ts)
                worker.enqueue_memory_event("task_receipt", receipt, ts=fresh_ts + 1)
                self.assertEqual(processor.process_pending_batch()["processed"], 2)
                preferences = worker.get_scene_preferences("projection", owner_scope="resident")
                self.assertEqual(preferences["default_location"]["value"], room)
                self.assertEqual(preferences["last_session"]["value"]["recorded_at"], round(fresh_ts + 1, 2))
                self.assertEqual(preferences["last_session"]["room_name"], room)
                worker.enqueue_memory_event("task_receipt", drift, ts=fresh_ts + 2)
                self.assertEqual(processor.process_pending_batch()["processed"], 1)
                self.assertEqual(worker.get_room(room)["stale"], 1)

    def test_room_cutoff_outlives_its_ttl_while_older_evidence_is_pending(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite"
            cutoff = time.time()
            with WorldGraphStore(database) as writer:
                writer.enqueue_memory_event("dialogue_turn", {
                    "role": "user", "text": "默认在书房投影",
                    "caller_role": "user", "caller_principal_id": "resident",
                }, ts=cutoff - 10.0)
                with patch("embodied_skill_runtime.embodied_memory_mixin.time.time", return_value=cutoff):
                    self.assertTrue(writer.delete_room("书房"))

            aged = cutoff + DEFAULT_TOMBSTONE_TTL_S + 60.0
            with WorldGraphStore(database) as worker:
                processor = AsyncMemoryProcessor(worker, use_llm=False)
                self.assertEqual(worker.prune_expired_tombstones(now=aged), 0)
                with patch("embodied_skill_runtime.embodied_memory_mixin.time.time", return_value=aged):
                    self.assertEqual(processor.process_pending_batch()["processed"], 1)
                self.assertEqual(worker.get_scene_preferences("projection", owner_scope="resident"), {})
                self.assertEqual(worker.prune_expired_tombstones(now=aged), 1)

    def test_room_deletion_and_cutoff_rollback_together(self) -> None:
        with TemporaryDirectory() as directory, WorldGraphStore(Path(directory) / "memory.sqlite") as store:
            room = "书房"
            old_ts = time.time() - 10.0
            with patch.object(store, "_bump_generation_locked", side_effect=RuntimeError("storage write failed")):
                with self.assertRaises(RuntimeError):
                    store.delete_room(room)
            self.assertIsNotNone(store.get_room(room))
            written = store.upsert_scene_preference("projection", "default_location", room, event_ts=old_ts)
            self.assertTrue(written["ok"])

    def test_feeding_updates_only_the_uniquely_named_pet(self) -> None:
        with TemporaryDirectory() as directory, WorldGraphStore(Path(directory) / "memory.sqlite") as store:
            for name in ("米粒", "豆豆"):
                store.upsert_pet(name, species="猫")
            processor = AsyncMemoryProcessor(store, use_llm=False)
            observed = time.time() - 20.0
            texts = (
                "米粒我刚喂过了", "两只都刚喂完了", "米粒和豆豆我刚喂过了",
                "豆豆刚喂过了吗？", "豆豆我没有刚喂完", "我还没给豆豆喂过了",
                "我没有按照今天下午既定的时间和上周写好的宠物照护安排刚给豆豆喂完",
            )
            for offset, text in enumerate(texts):
                store.enqueue_memory_event("dialogue_turn", {
                    "role": "user", "text": text, "caller_role": "user", "caller_principal_id": "resident",
                }, ts=observed + offset)
            self.assertEqual(processor.process_pending_batch()["processed"], len(texts))
            self.assertEqual(store.get_pet("米粒")["last_fed_at"], observed)
            self.assertEqual(store.get_pet("豆豆")["last_fed_at"], 0.0)
            episodes = store.list_recent_episodes(allowed_owner_principals=["resident"])
            self.assertEqual([episode["pets"] for episode in episodes], [["米粒"]])

            store.enqueue_memory_event("dialogue_turn", {
                "role": "user", "text": "豆豆还在睡，刚给米粒喂完了", "caller_role": "user", "caller_principal_id": "resident",
            }, ts=observed + len(texts))
            self.assertEqual(processor.process_pending_batch()["processed"], 1)
            self.assertEqual(store.get_pet("米粒")["last_fed_at"], observed + len(texts))
            self.assertEqual(store.get_pet("豆豆")["last_fed_at"], 0.0)


class Round24PVADAdmissionTests(unittest.IsolatedAsyncioTestCase):
    def test_missing_pvad_prevents_startup_before_application_serves(self):
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.device_count.return_value = 1
        cuda.get_device_name.return_value = "Fixture 4090"
        missing_model = FileNotFoundError("fixture pVAD is unavailable")
        with (
            patch.dict(server.os.environ, {
                "EMBODIED_EXPECT_GPU_SUBSTR": "",
                "EMBODIED_GPU_MEM_FRACTION": "0.24",
            }),
            patch.object(server.torch, "cuda", cuda),
            patch.object(server.sys, "setswitchinterval"),
            patch.object(server.AutoTokenizer, "from_pretrained"),
            patch.object(server.ort, "InferenceSession", side_effect=missing_model) as load_model,
            patch.object(server, "EmbodiedRuntimeHub") as create_hub,
            patch.object(server.web, "run_app") as run_app,
        ):
            with self.assertRaisesRegex(FileNotFoundError, "fixture pVAD is unavailable"):
                server.main()
        load_model.assert_called_once_with(
            str(server.MODEL_ROOT / "FireRedChat-pvad" / "pvad.onnx"),
            providers=["CPUExecutionProvider"],
        )
        create_hub.assert_not_called()
        run_app.assert_not_called()

    async def test_calls_share_preloaded_pvad_with_independent_recurrence(self):
        def infer(_output_names, inputs):
            return (
                None,
                [[0.5]],
                inputs["mel_buffer"] + 1,
                inputs["gru_buffer"] + 1,
            )

        runtime = SimpleNamespace(run=infer)
        engine = object.__new__(server.Embodied5StateEngine)
        engine.pvad_model_path = str(server.MODEL_ROOT / "FireRedChat-pvad" / "pvad.onnx")
        engine._pvad_session = runtime
        engine.voiceprint = None
        hub = SimpleNamespace(wg=None)
        loop = asyncio.get_running_loop()
        with patch.object(server.ort, "InferenceSession") as load_model:
            first = server.EmbodiedDuplexSession(SimpleNamespace(closed=False), engine, hub, loop)
            second = server.EmbodiedDuplexSession(SimpleNamespace(closed=False), engine, hub, loop)
        load_model.assert_not_called()
        self.assertIs(first.pvad_sess, runtime)
        self.assertIs(second.pvad_sess, runtime)

        frame = np.zeros(server.base_srv.PVAD_CHUNK, dtype=np.float32)
        self.assertEqual(first._pvad_10ms(frame), 0.5)
        self.assertEqual(first._pvad_10ms(frame), 0.5)
        self.assertEqual(second._pvad_10ms(frame), 0.5)
        for first_state, second_state in ((first.mel_buf, second.mel_buf), (first.gru_buf, second.gru_buf)):
            np.testing.assert_array_equal(first_state, np.full_like(first_state, 2))
            np.testing.assert_array_equal(second_state, np.ones_like(second_state))

        first._reset_pvad_state()
        np.testing.assert_array_equal(first.mel_buf, np.zeros_like(first.mel_buf))
        np.testing.assert_array_equal(first.gru_buf, np.zeros_like(first.gru_buf))
        np.testing.assert_array_equal(second.mel_buf, np.ones_like(second.mel_buf))
        np.testing.assert_array_equal(second.gru_buf, np.ones_like(second.gru_buf))


class Round24TurnAuthorizationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        args = (directory / "credentials.json", directory / "revocations.sqlite")
        with patch.dict(os.environ, {
            "EMBODIED_API_TOKEN": "fixture-user",
            "EMBODIED_ADMIN_TOKEN": "fixture-admin",
            "EMBODIED_COOKIE_SECRET": "fixture-signing",
        }):
            self.writer = server.EmbodiedAuthManager(*args)
            self.addCleanup(self.writer.close)
            self.reader = server.EmbodiedAuthManager(*args)
            self.addCleanup(self.reader.close)
        self.engine = _DummyEngine(asyncio.get_running_loop())
        self.addCleanup(self.engine.shutdown)

    def _session(self):
        _, cookie = self.writer.issue_session_cookie(principal_id="resident")
        principal, role, jti, expires, version = self.reader.verify_session_cookie_with_meta(cookie)
        self.assertEqual(principal, "resident")
        ws = SimpleNamespace(closed=False, send_json=AsyncMock(), close=AsyncMock())
        hub = SimpleNamespace(
            bb=SimpleNamespace(get_reset_generation=lambda: 2), auth=self.reader,
            instance_id="offline", wg=None, unregister_session=Mock(),
        )
        session = server.EmbodiedDuplexSession(
            ws, self.engine, hub, asyncio.get_running_loop(), principal_id=principal, principal_role=role,
            auth_jti=jti, auth_expires_at=expires, auth_cred_version=version,
        )
        self.engine.active_sessions.add(session)
        session.current_turn = turn = server.TurnPlayback(
            turn_id=1, user_text="测试称呼", reset_generation=2, session_reset_gen=session.session_reset_gen,
        )
        return session, turn, cookie

    async def test_unrelated_logout_allows_both_pipelines_to_finish(self):
        for modality in ("audio", "text"):
            with self.subTest(modality=modality):
                session, turn, _ = self._session()
                _, peer_cookie = self.writer.issue_session_cookie(principal_id="another-resident")
                _, second_peer = self.writer.issue_session_cookie(principal_id="third-resident")
                sent = []

                async def upstream_send(frame):
                    if frame["type"] != "response.create":
                        return
                    self.assertTrue(self.writer.revoke_cookie(peer_cookie))
                    self.assertFalse(session.is_auth_valid())
                    response = session.active_turn_queue
                    transcript = {"type": "response.audio_transcript.delta", "delta": "你好"}
                    pcm = base64.b64encode(b"\x00\x00" * 320).decode("ascii")
                    response.offer(transcript, "fixture transcript")
                    response.offer({"type": "response.audio.delta", "delta": pcm}, "fixture audio")
                    response.offer({"type": "response.done"}, "fixture done", terminal=True)
                    session.qwen_in_flight = False

                async def downstream_send(frame):
                    sent.append(frame)
                    if frame["type"] == "audio":
                        self.assertTrue(self.writer.revoke_cookie(second_peer))
                        self.assertFalse(session.is_auth_valid())

                session.ws.send_json.side_effect = downstream_send
                session.qwen_ws = SimpleNamespace(closed=False, send_json=upstream_send)
                session._qwen_active_conn_gen = 1
                with (
                    patch.object(session, "ensure_upstream", return_value=1),
                    patch.object(session, "_build_turn_qwen_instructions", return_value="offline fixture"),
                    patch.object(self.reader, "is_jti_active", wraps=self.reader.is_jti_active) as refresh,
                ):
                    if modality == "audio":
                        await session._run_turn_pipeline(turn, np.zeros(640, dtype=np.float32), turn.user_text, [])
                    else:
                        await session._run_text_turn_pipeline(turn, turn.user_text)
                    self.assertEqual(refresh.call_count, 2)

                expected = ["text", "audio", "turn_end"]
                if modality == "text":
                    expected.insert(0, "state")
                self.assertEqual([frame["type"] for frame in sent], expected)
                self.assertEqual(turn.last_sent_ack, 1)
                self.assertTrue(sent[-1]["terminal"])
                self.assertFalse(turn.generating)
                self.assertIsNone(session._auth_close_task)
                session.ws.close.assert_not_awaited()
                self.engine.active_sessions.discard(session)

    async def test_own_logout_rejects_pending_upstream_and_downstream_frames(self):
        session, turn, cookie = self._session()
        session.qwen_ws = SimpleNamespace(closed=False, send_json=AsyncMock())
        with (
            patch.object(session, "begin_session_reset") as reset,
            patch.object(session, "close_upstream", new_callable=AsyncMock),
        ):
            self.assertTrue(self.writer.revoke_cookie(cookie))
            with self.assertRaises(QwenTurnStale):
                await session._qwen_send_json({"type": "response.create"}, turn=turn)
            self.assertFalse(await session._send_turn_text(turn, "等待发送的文字"))
            await asyncio.wait_for(session._auth_close_task, timeout=2.0)
            reset.assert_called_once()
        session.qwen_ws.send_json.assert_not_awaited()
        session.ws.send_json.assert_not_awaited()
        session.ws.close.assert_awaited_once_with(code=4401, message=b"auth_revoked", drain=False)
        self.assertFalse(session.is_auth_valid())
        self.assertNotIn(session, self.engine.active_sessions)

    async def test_reset_during_auth_refresh_prevents_pending_frame(self):
        session, turn, _ = self._session()
        _, peer_cookie = self.writer.issue_session_cookie(principal_id="another-resident")
        self.assertTrue(self.writer.revoke_cookie(peer_cookie))
        entered = asyncio.Event()
        release = asyncio.Event()
        original = session._revalidate_auth

        async def refresh():
            entered.set()
            await release.wait()
            return await original()

        with patch.object(session, "_revalidate_auth", side_effect=refresh):
            sender = asyncio.create_task(session._emit_qwen_pcm(turn, 0, b"\x00\x00" * 320))
            try:
                await asyncio.wait_for(entered.wait(), timeout=1.0)
                session.ws.send_json.assert_not_awaited()
                session.session_reset_gen += 1
            finally:
                release.set()
                self.assertEqual(await asyncio.wait_for(sender, timeout=2.0), (0, False))

        session.ws.send_json.assert_not_awaited()
        self.assertEqual(turn.last_sent_ack, 0)
        self.assertIsNone(session._auth_close_task)

    async def test_overlapping_unrelated_logouts_refresh_latest_snapshot(self):
        session, turn, _ = self._session()
        _, first_peer = self.writer.issue_session_cookie(principal_id="another-resident")
        _, second_peer = self.writer.issue_session_cookie(principal_id="third-resident")
        self.assertTrue(self.writer.revoke_cookie(first_peer))
        original = self.reader.is_jti_active
        calls = 0

        def refresh(*claims):
            nonlocal calls
            calls += 1
            active = original(*claims)
            if calls == 1:
                self.assertTrue(self.writer.revoke_cookie(second_peer))
            return active

        with patch.object(self.reader, "is_jti_active", side_effect=refresh):
            self.assertTrue(await session._send_turn_text(turn, "等待发送的文字"))
        self.assertEqual(calls, 2)
        self.assertIsNone(session._auth_close_task)
        session.ws.send_json.assert_awaited_once()

    async def test_camera_retirement_settles_an_unsent_terminal_without_evidence(self):
        session, turn, _ = self._session()
        session.video_enabled = True
        turn.camera_generation = session._capture_camera_generation()
        turn.generating = False
        async with session.ws_send_lock:
            completion = asyncio.create_task(session._send_turn_status(turn, {
                "type": "error", "turn": turn.turn_id, "terminal": True, "error": "Stale view details",
                "reset_generation": turn.reset_generation,
            }))
            await asyncio.sleep(0)
            session._retire_video_source(permanent=False)
            background = tuple(session._bg_tasks)

        await asyncio.wait_for(asyncio.gather(completion, *background), timeout=2.0)
        session.ws.send_json.assert_awaited_once()
        frame = session.ws.send_json.await_args.args[0]
        self.assertEqual((frame["type"], frame["turn"], frame["terminal"]), ("turn_end", turn.turn_id, True))
        self.assertNotIn("error", frame)
        self.assertTrue(turn.terminal_sent)

    async def test_camera_cancel_is_delivered_when_an_unrelated_logout_refreshes_authority(self):
        session, turn, _ = self._session()
        session.video_enabled = True
        turn.camera_generation = session._capture_camera_generation()
        _, peer_cookie = self.writer.issue_session_cookie(principal_id="another-resident")
        self.assertTrue(self.writer.revoke_cookie(peer_cookie))
        session._retire_video_source(permanent=False)
        await asyncio.wait_for(asyncio.gather(*session._bg_tasks), timeout=2.0)

        session.ws.send_json.assert_awaited_once()
        frame = session.ws.send_json.await_args.args[0]
        self.assertEqual((frame["type"], frame["reason"], frame["turn"]), ("cancel", "camera_source_lost", turn.turn_id))
        self.assertTrue(turn.cancel_event.is_set())
        self.assertIsNone(session._auth_close_task)


if __name__ == "__main__":
    unittest.main()
