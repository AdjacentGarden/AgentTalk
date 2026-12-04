"""Round-22 P0/P1 audit regressions."""
from __future__ import annotations

import asyncio
from collections import deque
import json
import os
from pathlib import Path
import secrets
import sqlite3
import tempfile
from tempfile import TemporaryDirectory
import threading
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from embodied_skill_runtime import gate_5state_schema as gate
from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator, DAGNode
from embodied_skill_runtime.async_proactive_agent import AsyncProactiveAgent
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.plan_compiler import PlanCompiler
from embodied_skill_runtime.proactive_agent import ProactiveController
from embodied_skill_runtime.tool_registry import affected_lease_names, resolve_node_resources
from embodied_skill_runtime.visual_perception_v2 import SessionVisualTrackerV2
from embodied_skill_runtime.voice_policy import is_narrow_emergency_chassis_stop
from embodied_skill_runtime.voiceprint_fusion import AudioVisualIdentityFusion
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, ProactiveEvent, TaskFrame, WorldBlackboard, WorldGraphStore
from server import smart_duplex_embodied_server as embodied
from server import smart_duplex_embodied_server as server
from test_v10_r5_audit_fixes import _DummyEngine, _FakeWS
from test_v10_r13_audit_fixes import _ScriptedPlanner
from test_v10_r15_audit_fixes import LEFT_FACE, RIGHT_FACE, face_observation
from vision_base import smart_duplex_vision_server as vision


class Round22ChassisCommitTests(unittest.TestCase):
    def test_navigation_checks_admission_at_each_pose_update(self):
        hal = MockRobotHAL(speed_scale=0.02)
        initial_pose = hal.get_hardware_snapshot().mobility["pose"]
        check = Mock(side_effect=[True, True, False])
        receipt = hal.nav_goto(2.0, 0.0, wait=True, can_commit=check)
        self.assertTrue(receipt["started"])
        self.assertEqual(check.call_count, 3)
        final = hal.get_hardware_snapshot().mobility
        self.assertGreater(final["pose"]["x"], initial_pose["x"])
        self.assertLess(final["pose"]["x"], 2.0)
        self.assertEqual(final["motion_mode"], "IDLE")
        self.assertIsNone(final["nav_target"])

    def test_recovery_and_follow_require_commit_admission(self):
        hal = MockRobotHAL()
        self.assertFalse(hal.start_follow(can_commit=lambda _actuators: False)["ok"])
        self.assertFalse(hal.is_moving())
        with hal._lock:
            hal._mobility["nav_stack_state"] = "SAFE_STOP"
        receipt = hal.recover_safe_stop(can_commit=lambda _actuators: False)
        self.assertFalse(receipt["ok"])
        self.assertEqual(hal.get_hardware_snapshot().mobility["nav_stack_state"], "SAFE_STOP")


class Round22CameraSourceTests(unittest.IsolatedAsyncioTestCase):
    async def test_camera_source_loss_retires_live_and_pending_observations(self):
        session = server.EmbodiedDuplexSession.__new__(server.EmbodiedDuplexSession)
        session.video_enabled = True
        session._buffered_camera_playback = deque()
        session.visual_tracker = tracker = SessionVisualTrackerV2()
        session._last_vis_full = {"cam_on": True}
        pending = asyncio.create_task(asyncio.sleep(10))
        session._vision_tasks = {pending}
        ts = time.monotonic()
        tracker.push_frame(ts, "test_frame", {"faces": []})
        old_generation = tracker.get_generation()
        self.assertTrue(tracker.live_observation_is_current((ts, old_generation, 2.0)))

        session._retire_video_source()
        await asyncio.gather(pending, return_exceptions=True)
        self.assertTrue(pending.cancelled())
        self.assertFalse(session.video_enabled)
        self.assertEqual(session._last_vis_full, {})
        self.assertFalse(tracker.live_observation_is_current((ts, old_generation, 2.0)))
        tracker.push_frame(ts, "late_frame", {"faces": []}, expected_generation=old_generation)
        self.assertFalse(tracker.get_summary()["cam_on"])


class Round22OrchestratorStateTests(unittest.TestCase):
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

    def _submit(self, text, *, async_mode=False):
        result = self.orch.handle_utterance(
            text, async_mode=async_mode, wait_timeout=5,
            caller_role="user", caller_principal_id="resident",
        )
        self.assertTrue(result["ok"], result)
        return result

    def test_session_retirement_settles_an_overlapping_partial_cancel(self):
        with self.orch._state_lock:
            epoch = self.orch.epoch_id = 1
            self.orch._epoch_abort_check = lambda: True
            self.orch._partial_cancel_pending = (epoch, ["retiring_node"])
            self.orch._finalizing_epoch = epoch
        with patch.object(self.orch.cleanup, "release_unused") as ordinary_cleanup:
            self.orch._finalize_epoch_async_inner(epoch, [], [], [])
        ordinary_cleanup.assert_not_called()
        self.assertEqual(self.orch._retiring_session_epoch, epoch)
        self.orch._finalize_retired_session(epoch, "user", "resident", "test_session")
        self.assertFalse(self.orch.has_active_tasks())
        summary = self.orch.wait_until_idle(timeout=0.5, expected_epoch=epoch)
        self.assertEqual(summary["dropped"], "session_reset")

    def test_pause_saves_independent_playback_and_recording(self):
        self._submit("播放电影")
        self.assertTrue(self.orch.wait_until_idle(timeout=3))
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "playing")
        started, release = threading.Event(), threading.Event()
        record = self.hal.camera_record

        def hold_recording(*args, **kwargs):
            started.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release recording")
            return record(*args, **kwargs)

        with patch.object(self.hal, "camera_record", side_effect=hold_recording):
            try:
                self._submit("请用后摄录一段三秒视频", async_mode=True)
                self.assertTrue(started.wait(2))
                self.assertEqual(self._submit("暂停一下")["mode"], "PAUSE_CURRENT")
            finally:
                release.set()

        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "paused")
        frames = self.board.iter_active_task_frames()
        self.assertEqual(len(frames), 2)
        self.assertEqual({frame.pause_reason for frame in frames}, {"USER_PAUSE"})
        self.assertEqual({frame.checkpoints["_caller"]["principal_id"] for frame in frames}, {"resident"})
        by_tool = {node["tool"]: node for frame in frames for node in frame.remaining_nodes()}
        self.assertEqual(set(by_tool), {"media_player", "camera_record"})
        self.assertEqual(by_tool["media_player"]["args"]["action"], "resume")

    def test_partial_navigation_cancel_clears_only_navigation_state(self):
        self.orch.llm = _ScriptedPlanner([
            {"id": "navigation", "tool": "navigate_to_room", "args": {"room_name": "书房"}},
            {"id": "recording", "tool": "camera_record", "args": {"camera": "back", "duration_s": 3}},
        ])
        navigation_started, recording_started = threading.Event(), threading.Event()
        release_nav, release_recording = threading.Event(), threading.Event()
        nav_goto = self.hal.nav_goto
        record = self.hal.camera_record

        def hold_nav_receipt(*args, **kwargs):
            receipt = nav_goto(*args, **kwargs)
            navigation_started.set()
            if not release_nav.wait(5):
                raise TimeoutError("Test did not release navigation")
            return receipt

        def hold_recording(*args, **kwargs):
            recording_started.set()
            if not release_recording.wait(5):
                raise TimeoutError("Test did not release recording")
            return record(*args, **kwargs)

        with (
            patch.object(self.hal, "nav_goto", side_effect=hold_nav_receipt),
            patch.object(self.hal, "camera_record", side_effect=hold_recording),
        ):
            try:
                self._submit("去书房并在后台用后摄录一段视频", async_mode=True)
                self.assertTrue(navigation_started.wait(2))
                self.assertTrue(recording_started.wait(2))
                self.assertEqual(self.board.get_task_state(), "NAVIGATING")
                result = self.orch._execute_partial_cancel(
                    "取消导航", cancel_node_ids=["navigation"], caller_role="user", caller_principal_id="resident",
                )
                self.assertEqual(result["cancelled_ids"], ["navigation"])
                release_nav.set()
                deadline = time.monotonic() + 2
                while self.board.get_task_state() == "NAVIGATING" and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertEqual(self.board.get_task_state(), "IDLE")
                self.assertTrue(self.orch.has_active_tasks())
            finally:
                release_nav.set()
                release_recording.set()


class Round22ProactiveRecipientTests(unittest.TestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, self.hardware)
        self.hal = MockRobotHAL()
        self.hal.patch_hardware({"battery_pct": 22})
        self.hardware.update_snapshot(self.hal.get_hardware_snapshot())
        self.session = SimpleNamespace(closed=False, session_reset_gen=1, is_auth_valid=Mock(return_value=True))
        hub = SimpleNamespace(get_session_by_id=lambda _session_id: self.session)
        self.reasoner = Mock(return_value={"decision": "SILENT"})
        controller = ProactiveController(wg=self.store, bb=self.board, reasoner_fn=self.reasoner)
        self.agent = AsyncProactiveAgent(
            controller=controller, hw_bb=self.hardware, bb=self.board,
            context_provider=lambda: {
                "has_sessions": True, "primary_session_id": "session", "primary_session_reset_gen": 1,
                "primary_principal_id": "resident", "primary_principal_role": "user",
            },
            session_gen_fn=lambda sid: server.EmbodiedRuntimeHub.get_session_reset_gen(hub, sid),
        )

    def test_losing_recipient_authority_drops_pending_output(self):
        def deliberate(*_args):
            self.session.is_auth_valid.return_value = False
            return {"decision": "SPEAK", "utterance": "电量较低，提醒充电。", "topic_key": "hw:charge"}

        self.reasoner.side_effect = deliberate
        result = self.agent.run_single_tick()
        self.reasoner.assert_called_once()
        self.assertFalse(result["delivered"])
        self.assertEqual(self.store.list_recent_proactive_logs(), [])
        self.assertEqual(self.agent.get_status()["hw_transitions"], 0)

    def test_soft_battery_transition_is_evaluated_after_an_earlier_delivery(self):
        with patch.object(self.agent, "_poll_reminders", side_effect=[
            [{"result": {"action": "SPOKEN"}}], [], [],
        ]):
            self.assertTrue(self.agent.run_single_tick()["delivered"])
            self.reasoner.assert_not_called()
            self.agent.run_single_tick()
            self.reasoner.assert_called_once()
            self.assertEqual(self.reasoner.call_args.args[0]["pulse"]["source"], "hardware_delta")
            self.agent.run_single_tick()
        self.reasoner.assert_called_once()
        self.assertEqual(self.agent.get_status()["hw_transitions"], 1)


class Round22SliceAAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.loop = asyncio.get_running_loop()
        self.engine = _DummyEngine(self.loop)
        self.addCleanup(self.engine.shutdown)
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hal = MockRobotHAL(speed_scale=0.02)
        self.hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, self.hardware)
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, self.store, self.board, self.hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)
        self.hub = SimpleNamespace(
            instance_id="round22-offline", hal=self.hal, wg=self.store, bb=self.board,
            hw_bb=self.hardware, orch=self.orch,
            auth=SimpleNamespace(
                COOKIE_NAME="test_sid", _rev_db_enabled=False,
                authenticate_request_with_meta=lambda _request: ("resident", "admin", {}),
            ),
            current_gate_task_state=lambda *args: "无",
            scope_pending_proposal=lambda *args, **kwargs: None,
            should_promote_c_to_k=lambda _text: (False, ""),
            state_after_utterance=lambda **kwargs: {"snapshot_pending": True},
            enqueue_memory_event=Mock(),
            async_proactive=SimpleNamespace(start=Mock(), touch_user_activity=Mock()),
            shutdown=Mock(),
        )
        self.session = server.EmbodiedDuplexSession(
            _FakeWS(), self.engine, self.hub, self.loop, principal_id="resident", principal_role="admin",
        )
        self.hub.get_session_by_id = lambda session_id: (
            self.session if session_id == self.session.session_id else None
        )
        self.session._push_robot_state = AsyncMock()
        self.session._run_turn_pipeline = AsyncMock()
        self.session._run_text_turn_pipeline = AsyncMock()
        self.pcm = np.full(server.IN_RATE, 0.1, dtype=np.float32)

    async def asyncTearDown(self):
        self.session.closed = True
        await asyncio.gather(*self.session._bg_tasks, *self.session._turn_tasks, return_exceptions=True)

    async def _voice(self, text, label, fences):
        with patch.object(self.engine, "classify_gate_5state", return_value=(label, {label: 1.0}, 0.0)):
            await self.session._evaluate_and_route(
                self.pcm, is_prefix_probe=False, ai_speaking=False, epoch=1, delta_t_s=None,
                pre_sv=(text, ["Speech"], 0.95), capture_fences=fences,
            )

    def _wait_for_plan(self):
        handle_utterance = self.orch.handle_utterance

        def complete_plan(text, **kwargs):
            return handle_utterance(text, **{**kwargs, "async_mode": False, "wait_timeout": 3.0})

        return patch.object(self.orch, "handle_utterance", side_effect=complete_plan)

    async def test_voice_motion_keeps_capture_generation_and_other_turns_continue(self):
        capture = self.session._capture_speech_fences()
        self.assertTrue(self.hal.stop_motion()["ok"])
        with self._wait_for_plan() as plan, patch.object(self.hal, "move_delta", wraps=self.hal.move_delta) as move:
            await self._voice("往前走20厘米", "K", capture)
            self.assertEqual(plan.call_args.kwargs["expected_motion_stop_token"], capture.motion_stop_token)
            move.assert_not_called()
            await self._voice("打开客厅灯", "K", capture)
            await self._voice("往前走20厘米", "K", self.session._capture_speech_fences())
            move.assert_called_once()
        self.assertTrue(any(
            device.get("room_name") == "客厅" and device.get("power") == "on"
            for device in self.hal.list_iot_devices()
        ))
        await self._voice("你好", "C", capture)
        await self.session.current_turn.task
        self.session._run_turn_pipeline.assert_awaited_once()

    async def test_compound_voice_brake_passes_its_receipt_to_the_offline_planner(self):
        capture = self.session._capture_speech_fences()
        self.assertTrue(self.hal.start_follow(stop_token=capture.motion_stop_token)["ok"])
        self.hardware.update_snapshot(self.hal.get_hardware_snapshot(), force=True)
        with self._wait_for_plan() as plan:
            await self._voice("停下，改去书房", "K", capture)
        self.assertEqual(plan.call_args.kwargs["expected_motion_stop_token"], capture.motion_stop_token + 1)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "书房")

    async def test_regulated_follow_speed_uses_current_chassis_generation(self):
        prior = self.session._capture_speech_fences()
        self.assertTrue(self.hal.stop_motion()["ok"])
        current = self.session._capture_speech_fences()
        self.assertTrue(self.hal.start_follow(stop_token=current.motion_stop_token)["ok"])
        self.hardware.update_snapshot(self.hal.get_hardware_snapshot(), force=True)
        with patch.object(self.hal, "modify_follow", wraps=self.hal.modify_follow) as modify:
            await self._voice("慢一点", "K", prior)
            modify.assert_not_called()
            await self._voice("慢一点", "K", current)
            self.assertEqual(modify.call_args.kwargs["expected_stop_token"], current.motion_stop_token)
        receipt = self.orch.handle_reflex_signal("SPEED_UP", expected_motion_stop_token=prior.motion_stop_token)
        self.assertFalse(receipt["ok"])
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["follow_speed_mps"], 0.45)

    def _voice_identity_snapshot(self, identity, *, observed_speech):
        identity = {**identity, "registered": True, "track_id": "guest"}
        self.session.video_enabled = True
        return self.session._get_valid_speaker_snapshot(
            vis_override={"cam_on": True, "people": [identity], "active_speaker": identity},
            observed_speech=observed_speech,
        )

    async def test_typed_self_deletion_uses_authenticated_profile_instead_of_the_camera(self):
        guest = self.store.upsert_person("resident", LEFT_FACE)
        snapshot = self._voice_identity_snapshot(guest, observed_speech=False)
        await self.session._dispatch_from_5state("C", None, "忘掉我", [], speaker_snap=snapshot)
        self.assertEqual([person["person_id"] for person in self.store.list_persons()], [guest["person_id"]])
        await self.session.current_turn.task
        self.assertIn("哪位成员", self.session._run_text_turn_pipeline.await_args.args[1])

        self.store.upsert_person("Home owner", RIGHT_FACE, person_id="resident")
        await self.session._dispatch_from_5state("C", None, "忘掉我", [], speaker_snap=snapshot)
        self.assertEqual([person["person_id"] for person in self.store.list_persons()], [guest["person_id"]])

    async def test_remote_typed_self_deletion_cannot_use_the_target_sessions_profile(self):
        self.store.upsert_person("Home owner", LEFT_FACE, person_id="resident")
        await self.session._dispatch_from_5state("C", None, "忘掉我", [], request_principal_id="operator")
        self.assertEqual([person["person_id"] for person in self.store.list_persons()], ["resident"])

    async def test_voice_self_deletion_uses_current_utterance_evidence(self):
        guest = self.store.upsert_person("Guest", LEFT_FACE)
        snapshot = self._voice_identity_snapshot(guest, observed_speech=True)
        await self.session._dispatch_from_5state("C", self.pcm, "忘掉我", [], speaker_snap=snapshot)
        self.assertEqual(self.store.list_persons(), [])

    def _pending_identity(self):
        stamp = time.monotonic()
        self.session.video_enabled = True
        for index, opening in enumerate((0.04, 0.17, 0.07, 0.19)):
            self.session.visual_tracker.push_frame(stamp - 0.5 + index * 0.1, "", {
                "img_w": 400, "n_faces": 1, "faces": [face_observation(0, LEFT_FACE, opening)],
            })
        summary = self.session.visual_tracker.get_summary()
        active = summary["active_speaker"]
        scope = {"session_id": self.session.session_id, "principal_id": self.session.principal_id}
        self.board.set_pending_identity_bind(
            track_id=active["track_id"], embedding=LEFT_FACE, **scope,
        )
        snapshot = self.session._get_valid_speaker_snapshot(vis_override=summary, observed_speech=True)
        return snapshot, scope

    async def test_pending_identity_replacement_is_respected_at_write_and_completion(self):
        for replace_after_commit in (False, True):
            with self.subTest(replace_after_commit=replace_after_commit):
                snapshot, scope = self._pending_identity()
                previous = self.board.get_pending_identity_bind(**scope)
                reached_write = asyncio.Event()
                resume_write = threading.Event()
                upsert = self.store.upsert_person

                def around_upsert(*args, **kwargs):
                    result = upsert(*args, **kwargs) if replace_after_commit else None
                    self.loop.call_soon_threadsafe(reached_write.set)
                    if not resume_write.wait(3.0):
                        raise TimeoutError("Identity fixture did not release the write")
                    return result if replace_after_commit else upsert(*args, **kwargs)

                with patch.object(self.store, "upsert_person", side_effect=around_upsert):
                    enrollment = asyncio.create_task(self.session._dispatch_from_5state(
                        "C", self.pcm, "小林就行", [], speaker_snap=snapshot,
                    ))
                    try:
                        await asyncio.wait_for(reached_write.wait(), 2.0)
                        self.board.set_pending_identity_bind(track_id="next", embedding=RIGHT_FACE, **scope)
                        replacement = self.board.get_pending_identity_bind(**scope)
                    finally:
                        resume_write.set()
                        await asyncio.wait_for(enrollment, 2.0)
                self.assertNotEqual(replacement["bind_id"], previous["bind_id"])
                self.assertEqual(self.board.get_pending_identity_bind(**scope), replacement)
                self.assertEqual(len(self.store.list_persons()), int(replace_after_commit))

    async def test_bound_http_text_keeps_mute_and_person_generations(self):
        interview = self.store.upsert_person("Interviewee", LEFT_FACE)
        app = server.create_embodied_app(self.engine, self.hub)
        body = {"session_id": self.session.session_id, "text": "你好"}
        async with TestClient(TestServer(app)) as client:
            for change in ("mute", "forget"):
                with self.subTest(change=change):
                    in_classifier = asyncio.Event()
                    release = threading.Event()

                    def classify(**_kwargs):
                        self.loop.call_soon_threadsafe(in_classifier.set)
                        if not release.wait(3.0):
                            raise TimeoutError("Classification fixture did not release")
                        return "C", {"C": 1.0}, 0.0

                    with (
                        patch.object(self.engine, "classify_gate_5state", side_effect=classify),
                        patch.object(self.session, "_dispatch_from_5state", new_callable=AsyncMock) as dispatch,
                    ):
                        receipt = asyncio.create_task(client.post("/api/utterance", json=body))
                        try:
                            await asyncio.wait_for(in_classifier.wait(), 2.0)
                            if change == "mute":
                                self.session._set_voice_muted(True)
                                self.session._set_voice_muted(False)
                            else:
                                self.assertTrue(self.store.forget_person(interview["person_id"]))
                        finally:
                            release.set()
                        response = await asyncio.wait_for(receipt, 2.0)
                        async with response:
                            self.assertEqual(response.status, 409)
                        dispatch.assert_not_awaited()
            dispatch = AsyncMock(return_value=None)

            async def dispatch_text(*args, **kwargs):
                return await dispatch(*args, **kwargs)

            with patch.object(self.session, "_dispatch_from_5state", dispatch_text):
                async with client.post("/api/utterance", json=body) as response:
                    self.assertEqual(response.status, 200)
                self.assertEqual(dispatch.await_args.kwargs["expected_mute_gen"], self.session._voice_mute_gen)
                self.assertEqual(dispatch.await_args.kwargs["expected_person_forget_gen"], self.store.get_person_forget_state()[0])


class Round22SliceBOrchestrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hal = MockRobotHAL(speed_scale=0.02)
        hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, hardware)
        self.llm = SimpleNamespace(configured=False)
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.store, self.board, hardware, self.llm)
        self.addCleanup(self.orch.shutdown)

    def _save_planner_frame(self, origin: str = "user") -> TaskFrame:
        frame = TaskFrame(
            frame_id="round22-reading",
            original_utterance="检查硬件状态",
            pause_reason="USER_PAUSE",
            nodes=[{"id": "reading", "tool": "query_hardware_state", "status": "DONE", "origin": origin}],
            checkpoints={"_caller": {"role": "user", "principal_id": "resident"}, "pending_react": True},
        )
        self.assertIsNotNone(self.board.push_task_frame(frame))
        return frame

    def test_proposal_scope_is_checked_at_admission_and_by_worker(self) -> None:
        teach = {"id": "mapping", "tool": "teach_room_here", "args": {"room_name": "测试房"}}
        result = self.orch.execute_proactive_tasks("记录当前房间", [teach], origin="proposal_resolve")
        self.assertFalse(result["ok"])
        self.assertFalse(self.orch.nodes)

        node = self.orch._make_dag_node(teach, 0, self.orch.epoch_id, origin="proposal_resolve")
        receipt = self.orch._execute_node_work(node)
        self.assertEqual(receipt["error"], "proposal_tool_not_authorized")
        self.assertIsNone(self.store.get_room("测试房"))

    def test_resumed_proposal_keeps_its_continuation_tool_scope(self) -> None:
        frame = self._save_planner_frame("proposal_resolve")
        with patch.object(self.orch.planner, "plan_react_next_step", return_value={
            "action": "CONTINUE",
            "tasks": [{"id": "mapping", "tool": "teach_room_here", "args": {"room_name": "测试房"}}],
        }):
            result = self.orch._execute_resume_frame(frame, caller_role="user", caller_principal_id="resident")
        self.assertEqual(result["mode"], "RESUME_TASK")
        completion = self.orch.wait_until_idle(timeout=4, expected_epoch=result["epoch_id"])
        self.assertTrue(completion["rejected"])
        self.assertFalse(self.orch.nodes)
        self.assertIsNone(self.store.get_room("测试房"))

    def test_planner_clarification_belongs_to_the_saved_frame_owner(self) -> None:
        frame = self._save_planner_frame()
        with patch.object(self.orch.planner, "plan_react_next_step", return_value={
            "action": "ASK", "question": "要检查哪项硬件？",
        }):
            result = self.orch._execute_resume_frame(frame, caller_role="admin", caller_principal_id="operator")
        self.assertTrue(result["ok"], result)
        visible = self.board.active_suspended_goals(caller_role="user", caller_principal_id="resident")
        self.assertEqual(len(visible), 1)
        self.assertEqual(visible[0]["owner_principal_id"], "resident")
        self.assertFalse(self.board.active_suspended_goals(caller_role="user", caller_principal_id="visitor"))

    def test_planner_clarification_checks_generation_at_goal_publication(self) -> None:
        frame = self._save_planner_frame()
        publish = self.board.push_goal

        def publish_after_reset(*args, **kwargs):
            self.store.reset_learned_memory()
            return publish(*args, **kwargs)

        with (
            patch.object(self.orch.planner, "plan_react_next_step", return_value={
                "action": "ASK", "question": "要检查哪项硬件？",
            }),
            patch.object(self.board, "push_goal", side_effect=publish_after_reset),
        ):
            result = self.orch._execute_resume_frame(frame, caller_role="user", caller_principal_id="resident")
        self.assertEqual(result["dropped"], "stale_resume_clarification")
        self.assertFalse(self.board.active_suspended_goals())

    def test_room_teaching_holds_a_session_ticket_through_the_store_write(self) -> None:
        release = Mock()
        admit = Mock(return_value=release)
        self.orch._admit_session_memory_write = admit
        node = self.orch._make_dag_node({
            "id": "mapping", "tool": "teach_room_here", "args": {"room_name": "测试房"},
        }, 0, self.orch.epoch_id, origin_session_id="local")
        receipt = self.orch._execute_node_work(node)
        self.assertTrue(receipt["ok"], receipt)
        self.assertEqual(admit.call_args.args[0], "local")
        release.assert_called_once_with()
        self.assertIsNotNone(self.store.get_room("测试房"))

    def test_room_and_device_deletes_require_store_write_admission(self) -> None:
        self.store.upsert_room("测试房", 1.0, 1.0, 0.0)
        refuse = Mock(return_value=None)
        self.assertFalse(self.store.delete_room("测试房", session_write_fence=refuse))
        self.assertFalse(self.store.delete_device_binding("light_living_01", session_write_fence=refuse))
        self.assertIsNotNone(self.store.get_room("测试房"))
        self.assertTrue(any(device["did"] == "light_living_01" for device in self.store.find_devices_for_room("客厅")))
        self.assertEqual(refuse.call_count, 2)

    def test_presentation_page_query_preserves_an_independent_follow_lease(self) -> None:
        self.assertTrue(self.hal.start_follow()["ok"])
        self.orch.cleanup.acquire(0, "following", caller_role="user", caller_principal_id="resident")
        self.orch.cleanup.set_keep_alive({"following"})
        leases = self.orch.cleanup.snapshot_instances()
        stop_token = self.hal.get_chassis_stop_token()
        result = self.orch.handle_utterance("现在放到第几页了？", async_mode=False)
        self.assertEqual(result["mode"], "SIDE_QUERY")
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.orch.epoch_id, 0)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["motion_mode"], "FOLLOW")
        self.assertEqual(self.hal.get_chassis_stop_token(), stop_token)
        self.assertEqual(self.orch.cleanup.snapshot_instances(), leases)
        self.assertEqual(resolve_node_resources("presentation_control", {"action": "status"}), ["telemetry"])
        self.assertFalse(affected_lease_names("presentation_control", {"action": "status"}))

    def test_compiler_retains_transitive_prerequisites_of_reused_nodes(self) -> None:
        snapshot = self.hal.get_hardware_snapshot().to_dict()
        snapshot["actuators"].update(head_pitch_deg=26.0, projector_power="on")
        tasks = [
            {"id": "summary", "tool": "query_hardware_state", "depends_on": ["projection"]},
            {"id": "reading", "tool": "query_hardware_state"},
            {"id": "head", "tool": "head_control", "args": {"pitch_deg": 26.0}, "depends_on": ["reading"]},
            {"id": "projection", "tool": "projector_control", "args": {"power": "on"}, "depends_on": ["head"]},
        ]
        compiled = PlanCompiler.compile("检查投影和硬件状态", tasks, [], [], hw_snap=snapshot)
        self.assertFalse(compiled.rejected, compiled.rejected)
        self.assertEqual({task["id"]: task["depends_on"] for task in compiled.tasks}, {
            "summary": ["reading"], "reading": [],
        })

    def test_stream_reuse_keeps_the_producer_and_original_prerequisites(self) -> None:
        tasks = [
            {"id": "setup", "tool": "head_control", "args": {"pitch_deg": 22.0}},
            {"id": "summary", "tool": "query_hardware_state", "depends_on": ["reused_head"]},
            {"id": "reading", "tool": "query_hardware_state"},
            {"id": "reused_head", "tool": "head_control", "args": {"pitch_deg": 26.0}, "depends_on": ["reading"]},
        ]

        def stream(_messages, *, on_line, **_kwargs):
            for task in tasks:
                on_line(json.dumps({"type": "task", **task}))
            self.llm.configured = False
            return "", {"ok": True}

        self.llm.configured = True
        self.llm.chat_stream_lines = stream
        result = self.orch.handle_utterance("抬头并检查硬件状态", async_mode=False, wait_timeout=4)
        nodes = {node["id"]: node for node in result["final"]["nodes"]}
        self.assertEqual(set(nodes), {"setup", "reading", "summary"})
        self.assertEqual(nodes["summary"]["depends_on"], ["reading", "setup"])
        self.assertTrue(all(node["status"] == "DONE" for node in nodes.values()))

    def test_stale_session_waits_for_worker_and_keeps_old_projection_leases(self) -> None:
        self.assertTrue(self.hal.set_head_pitch(26.0)["ok"])
        self.assertTrue(self.hal.projector_set("on")["ok"])
        protected = ("head_up", "head_tilted", "projector_on")
        self.orch.cleanup.acquire(0, *protected, caller_role="user", caller_principal_id="resident")
        self.orch.cleanup.set_keep_alive(set(protected))
        prior = self.orch.cleanup.snapshot_instances()
        abort, committed, release = Event(), Event(), Event()
        abort_check = abort.is_set
        media_set = self.hal.media_set

        def media_after_release(action, *args, **kwargs):
            receipt = media_set(action, *args, **kwargs)
            if action == "play" and receipt.get("ok"):
                committed.set()
                release.wait(4)
            return receipt

        with patch.object(self.hal, "media_set", side_effect=media_after_release):
            try:
                with self.orch._state_lock:
                    epoch = self.orch.epoch_id = 1
                    self.hal.advance_epoch(epoch)
                    self.orch.cleanup.advance_epoch(epoch)
                    self.orch._set_control_epoch_owner_locked("user", "resident", "local", 0, abort_check)
                    self.orch._streaming_open = True
                    self.orch._streaming_open_epoch = epoch
                    node = self.orch._make_dag_node({
                        "id": "play", "tool": "media_player", "args": {"action": "play"},
                    }, 0, epoch, origin_session_id="local", abort_check=abort_check)
                    self.orch.nodes[node.id] = node
                    self.orch.node_order.append(node.id)
                    finished = self.orch._get_or_create_epoch_event_locked(epoch)
                self.assertTrue(committed.wait(2))
                abort.set()
                self.assertTrue(self.orch._settle_stale_session_epoch(epoch, abort_check))
                self.assertFalse(finished.is_set())
            finally:
                release.set()
            summary = self.orch.wait_until_idle(timeout=4, expected_epoch=epoch)
        self.assertEqual(summary["dropped"], "session_reset")
        self.assertEqual(summary["cleaned"], ["media_stop"])
        self.assertEqual(self.orch.cleanup.snapshot_instances(), prior)
        hardware = self.hal.get_hardware_snapshot().actuators
        self.assertEqual(hardware["media_state"], "stopped")
        self.assertEqual(hardware["projector_power"], "on")

    def test_stale_cleanup_does_not_commit_against_a_replaced_lease(self) -> None:
        self.assertTrue(self.hal.set_head_pitch(26.0)["ok"])
        self.assertTrue(self.hal.projector_set("on")["ok"])
        guard = self.orch.cleanup
        guard.acquire(1, "projector_on", lease_session=("local", lambda: True))
        instance, serial, _ = guard.snapshot_session_leases(1, "admin", "", "local")["projector_on"]
        projector_set = self.hal.projector_set

        def after_replacement(*args, **kwargs):
            guard.acquire(1, "projector_on", lease_session=("local", lambda: False))
            return projector_set(*args, **kwargs)

        with patch.object(self.hal, "projector_set", side_effect=after_replacement):
            actions = guard.release_instances(
                {"projector_on": instance}, fence_epoch=1, expected_serials={"projector_on": serial},
            )
        self.assertEqual(actions, [])
        self.assertEqual(guard.get_lease_instance("projector_on"), instance)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "on")


class Round22MemoryForgetTransactionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.caller = {"caller_role": "user", "caller_principal_id": "resident"}
        profile = self.store.upsert_person(
            "样例住户", [1.0] + [0.0] * 7, person_id="profile", **self.caller,
        )
        self.assertEqual(profile["person_id"], "profile")
        self.release = Mock()
        self.admit = Mock(return_value=self.release)
        hardware = HardwareStateBlackboard()
        self.orch = AsyncPreemptibleOrchestrator(
            MockRobotHAL(), self.store, WorldBlackboard(self.store, hardware), hardware,
            SimpleNamespace(configured=False), admit_session_memory_write=self.admit,
        )
        self.addCleanup(self.orch.shutdown)

    def test_foreground_forget_rolls_back_exact_and_related_changes(self) -> None:
        self.store.upsert_person_attribute("profile", "书签", "蓝色书签", **self.caller)
        self.store.upsert_scene_preference("welcome", "habit", "蓝色书签", owner_scope="resident")
        matching = self.store.add_episode("蓝色书签笔记", owner_principal_id="resident")
        unrelated = self.store.add_episode("蓝色书签另一条笔记", owner_principal_id="other")
        before = self.store.get_memory_generation()
        node = DAGNode(
            "forget-note", "memory_forget", "遗忘书签",
            {"domain": "person", "entity": "profile", "key": "书签"},
            [], [], self.orch.epoch_id, utterance="忘掉蓝色书签记忆",
            origin_mem_reset_gen=self.store.get_reset_epoch_generation(),
            origin_session_id="resident-session", **self.caller,
        )
        self.store._conn.executescript("""
            CREATE TEMP TRIGGER failed_episode_delete BEFORE DELETE ON episodes
            BEGIN
                SELECT RAISE(ABORT, 'synthetic episode write failure');
            END;
        """)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "synthetic episode write failure"):
            self.orch._execute_node_work(node)

        self.assertEqual(self.store.get_memory_generation(), before)
        self.assertEqual(self.store.get_memory_generation_fast(), before)
        self.assertEqual([row["attr_value"] for row in self.store.list_person_attributes("profile")], ["蓝色书签"])
        self.assertIn("habit", self.store.get_scene_preferences("welcome", owner_scope="resident"))
        self.assertEqual({e["episode_id"] for e in self.store.list_recent_episodes()}, {matching, unrelated})
        self.assertFalse(self.store.is_tombstoned("person_attribute", "profile", "书签"))
        self.admit.assert_called_once()
        self.release.assert_called_once()

        self.store._conn.execute("DROP TRIGGER failed_episode_delete")
        result = self.orch._execute_node_work(node)
        self.assertTrue(result["deleted"], result)
        self.assertEqual(self.store.list_person_attributes("profile"), [])
        self.assertEqual(self.store.get_scene_preferences("welcome", owner_scope="resident"), {})
        self.assertEqual([e["episode_id"] for e in self.store.list_recent_episodes()], [unrelated])
        self.assertEqual(self.admit.call_count, 2)
        self.assertEqual(self.release.call_count, 2)

    def test_person_forget_invalidates_identity_only_after_commit(self) -> None:
        original = self.store.get_person_forget_state()
        seen = []

        def notify(person_ids: tuple[str, ...]) -> None:
            seen.append((person_ids, self.store._conn.in_transaction, self.store.get_person_profile("profile")))

        self.store.set_person_forget_listener(notify)
        with self.assertRaisesRegex(RuntimeError, "synthetic write failure"):
            with self.store.forget_memory_transaction():
                self.assertTrue(self.store.forget_person("profile", **self.caller))
                self.assertEqual(self.store.get_person_forget_state(), original)
                raise RuntimeError("synthetic write failure")

        self.assertEqual(seen, [])
        self.assertIsNotNone(self.store.get_person_profile("profile"))
        with self.store.forget_memory_transaction():
            self.assertTrue(self.store.forget_person("profile", **self.caller))
            self.assertEqual(seen, [])
        self.assertEqual(seen, [(("profile",), False, None)])
        self.assertEqual(self.store.get_person_forget_state(), (original[0] + 1, 0))

    def test_foreground_forget_requires_session_admission(self) -> None:
        self.admit.return_value = None
        self.store.upsert_scene_preference("welcome", "habit", "蓝色书签", owner_scope="resident")
        node = DAGNode(
            "forget-habit", "memory_forget", "遗忘书签",
            {"domain": "scene", "entity": "welcome", "key": "habit"},
            [], [], self.orch.epoch_id, utterance="忘掉书签记忆",
            origin_mem_reset_gen=self.store.get_reset_epoch_generation(),
            origin_session_id="resident-session", **self.caller,
        )
        self.assertEqual(self.orch._execute_node_work(node)["aborted"], "request_cancelled")
        self.assertIn("habit", self.store.get_scene_preferences("welcome", owner_scope="resident"))
        self.release.assert_not_called()


class Round22TaskFramePersistenceTests(unittest.TestCase):
    def test_failed_replacement_and_transition_preserve_resumable_frame(self) -> None:
        with WorldGraphStore(":memory:") as store:
            board = WorldBlackboard(store, HardwareStateBlackboard())
            original = TaskFrame("original", "Sample activity", "USER_PAUSE")
            replacement = TaskFrame("replacement", original.original_utterance, "SIDE_PREEMPT")
            self.assertIs(board.push_task_frame(original), original)
            store._conn.executescript("""
                CREATE TEMP TRIGGER failed_frame_insert BEFORE INSERT ON task_frames
                WHEN NEW.frame_id = 'replacement' OR NEW.status = 'RESUMED'
                BEGIN
                    SELECT RAISE(ABORT, 'synthetic frame write failure');
                END;
            """)
            with self.assertRaisesRegex(sqlite3.IntegrityError, "synthetic frame write failure"):
                board.push_task_frame(replacement)
            self.assertIs(board.peek_resumable_frame(), original)
            self.assertEqual(replacement.pause_reason, "SIDE_PREEMPT")

            with self.assertRaisesRegex(sqlite3.IntegrityError, "synthetic frame write failure"):
                board.transition_frame_status("original", ("SUSPENDED",), "RESUMED", inc_asked=True)
            self.assertIs(board.peek_resumable_frame(), original)
            self.assertEqual((original.status, original.asked_count), ("SUSPENDED", 0))
            self.assertEqual([frame.frame_id for frame in store.load_resumable_task_frames()], ["original"])

            store._conn.execute("DROP TRIGGER failed_frame_insert")
            self.assertIs(board.transition_frame_status("original", ("SUSPENDED",), "RESUMED"), original)
            self.assertIsNone(board.peek_resumable_frame())
            self.assertEqual(store.load_resumable_task_frames(), [])

    def test_failed_reset_preserves_live_and_durable_task_frames(self) -> None:
        with WorldGraphStore(":memory:") as store:
            board = WorldBlackboard(store, HardwareStateBlackboard())
            original = TaskFrame("original", "Sample activity", "USER_PAUSE")
            board.push_task_frame(original)
            store._conn.executescript("""
                CREATE TEMP TRIGGER failed_frame_delete BEFORE DELETE ON task_frames
                BEGIN
                    SELECT RAISE(ABORT, 'synthetic reset write failure');
                END;
            """)
            generation = board.begin_reset_barrier()
            with self.assertRaisesRegex(sqlite3.IntegrityError, "synthetic reset write failure"):
                board.finish_reset_runtime(generation)
            self.assertIs(board.peek_resumable_frame(), original)
            self.assertEqual([frame.frame_id for frame in store.load_resumable_task_frames()], ["original"])

            store._conn.execute("DROP TRIGGER failed_frame_delete")
            board.reset_runtime()
            self.assertIsNone(board.peek_resumable_frame())
            self.assertEqual(store.load_resumable_task_frames(), [])


class Round22SightingOrderTests(unittest.TestCase):
    def test_delayed_sightings_do_not_replace_latest_room(self) -> None:
        with WorldGraphStore(":memory:") as store:
            now = time.time()
            person = store.upsert_person("样例住户", [1.0] + [0.0] * 7)["person_id"]
            store.upsert_pet("样例宠物", forbidden_zones=["卧室"])
            processor = AsyncMemoryProcessor(store, use_llm=False)
            for room, observed_at in (("客厅", now), ("卧室", now - 30)):
                store.enqueue_memory_event("vision_person_seen", {"person_id": person, "room_name": room}, ts=observed_at)
                store.enqueue_memory_event("pet_sighting", {"pet_name": "样例宠物", "room_name": room}, ts=observed_at)
                batch = processor.process_pending_batch()
                self.assertEqual(batch["processed"], 2, batch)
                self.assertFalse(any(insight["kind"] == "pet_forbidden_zone" for insight in batch["insights"]))

            profile = store.get_person_profile(person)
            self.assertEqual((profile["last_room"], profile["last_room_observed_at"]), ("客厅", now))
            pet = store.get_pet("样例宠物")
            self.assertEqual((pet["last_room"], pet["last_seen_at"]), ("客厅", now))
            self.assertEqual(pet["room_freq"], {"客厅": 1, "卧室": 1})

    def test_live_biometric_update_preserves_the_room_observation_clock(self) -> None:
        with WorldGraphStore(":memory:") as store:
            now = time.time()
            person = store.upsert_person("样例住户", [1.0] + [0.0] * 7)["person_id"]
            self.assertTrue(store.update_person_last_room(person, "客厅", ts=now + 1))
            with patch("embodied_skill_runtime.world_memory.time.time", return_value=now + 3):
                self.assertTrue(store.update_person_voiceprint(person, f0_hz=160))

            self.assertTrue(store.update_person_last_room(person, "书房", ts=now + 2))
            self.assertFalse(store.update_person_last_room(person, "卧室", ts=now + 1))
            profile = store.get_person_profile(person)
            self.assertEqual(profile["last_room"], "书房")
            self.assertEqual(profile["last_room_observed_at"], now + 2)
            self.assertEqual(profile["last_seen_at"], now + 3)

    def test_room_observation_clock_migrates_existing_profiles(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "world.db"
            with WorldGraphStore(path) as store:
                person = store.upsert_person("样例住户", [1.0] + [0.0] * 7)["person_id"]
                now = time.time() + 1
                self.assertTrue(store.update_person_last_room(person, "客厅", ts=now))
                store._conn.execute("ALTER TABLE person_memory DROP COLUMN last_room_observed_at")
            with WorldGraphStore(path) as store:
                self.assertFalse(store.update_person_last_room(person, "书房", ts=now - 1))
                profile = store.get_person_profile(person)
                self.assertEqual((profile["last_room"], profile["last_room_observed_at"]), ("客厅", now))


class Round22ExplicitMemoryEvidenceTests(unittest.TestCase):
    def test_confirmed_default_requires_matching_source_evidence(self) -> None:
        with WorldGraphStore(":memory:") as store:
            self.assertTrue(store.upsert_scene_preference("projection", "default_location", "客厅")["ok"])
            model = Mock(configured=True)
            processor = AsyncMemoryProcessor(store, llm=model)
            for text, proposed, expected in (
                ("今天在书房投影", "书房", "客厅"),
                ("以后不要在书房投影", "书房", "客厅"),
                ("以后投影都在书房", "客厅白墙", "客厅"),
                ("以后投影都在书房", "书房", "书房"),
            ):
                with self.subTest(text=text, proposed=proposed):
                    event = store.enqueue_memory_event("dialogue_turn", {"text": text, "caller_role": "admin"})
                    model.chat_json.return_value = (
                        {"patches": [{
                            "op": "PROPOSE_SCENE_PREF", "source_event_id": event, "scene": "projection",
                            "owner_scope": "global", "key": "default_location", "value": proposed,
                            "room_name": proposed, "is_explicit_default": True,
                        }]},
                        "", {"ok": True},
                    )
                    batch = processor.process_pending_batch()
                    self.assertEqual(batch["processed"], 1, batch)
                    self.assertEqual(store.get_scene_preferences("projection")["default_location"]["value"], expected)

    def test_direct_offline_preference_keeps_explicit_authority(self) -> None:
        with WorldGraphStore(":memory:") as store:
            store.enqueue_memory_event("dialogue_turn", {"text": "默认在书房投影", "caller_role": "admin"})
            self.assertEqual(AsyncMemoryProcessor(store, use_llm=False).process_pending_batch()["processed"], 1)
            preference = store.get_scene_preferences("projection")["default_location"]
            self.assertEqual((preference["value"], preference["source"]), ("书房", "user_explicit"))


class Round22ServiceRevocationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        settings = patch.dict(os.environ, {
            "EMBODIED_API_TOKEN": secrets.token_urlsafe(32),
            "EMBODIED_ADMIN_TOKEN": secrets.token_urlsafe(32),
            "EMBODIED_COOKIE_SECRET": secrets.token_urlsafe(32),
        })
        settings.start()
        self.addCleanup(settings.stop)

    def open_auth(self, store_name="revocations.sqlite"):
        manager = server.EmbodiedAuthManager(self.root / "auth.json", self.root / store_name)
        self.addCleanup(manager.close)
        self.assertTrue(manager.is_revocation_store_healthy())
        return manager

    def test_persisted_store_keeps_its_signing_epoch(self):
        initial = self.open_auth()
        _, cookie = initial.issue_session_cookie("fixture_user")
        initial_scope = initial.browser_auth_scope(cookie)
        initial.close()

        restarted = self.open_auth()
        self.assertEqual(restarted.verify_session_cookie(cookie), "fixture_user")
        self.assertEqual(restarted.browser_auth_scope(cookie), initial_scope)

        fresh = self.open_auth("another-store.sqlite")
        self.assertIsNone(fresh.verify_session_cookie(cookie))
        _, fresh_cookie = fresh.issue_session_cookie("fixture_user")
        self.assertEqual(fresh.verify_session_cookie(fresh_cookie), "fixture_user")

    def test_committed_logout_invalidates_the_shared_worker_snapshot(self):
        writer = self.open_auth()
        reader = self.open_auth()
        _, first_cookie = writer.issue_session_cookie("fixture_user")
        _, second_cookie = writer.issue_session_cookie("fixture_admin", role="admin")
        _, role, jti, expiry, credential_version = reader.verify_session_cookie_with_meta(first_cookie)
        claims = jti, expiry, role, credential_version

        with reader._revoked_lock:
            self.assertTrue(reader.is_jti_active_cached(*claims))
            self.assertTrue(writer.revoke_cookie(first_cookie))
            self.assertFalse(reader.is_jti_active_cached(*claims))
        self.assertIsNone(reader.verify_session_cookie(first_cookie))
        self.assertEqual(reader.verify_session_cookie(second_cookie), "fixture_admin")
        writer.close()
        reader.close()
        restarted = self.open_auth()
        self.assertIsNone(restarted.verify_session_cookie(first_cookie))
        self.assertEqual(restarted.verify_session_cookie(second_cookie), "fixture_admin")


class Round22ServicePublicationTests(unittest.IsolatedAsyncioTestCase):
    def make_session(self):
        session = server.EmbodiedDuplexSession.__new__(server.EmbodiedDuplexSession)
        session.closed = False
        session.ws = SimpleNamespace(closed=False, send_json=AsyncMock())
        session.ws_send_lock = asyncio.Lock()
        session.session_reset_gen = 1
        session._reset_in_progress = False
        session._bg_tasks = set()
        session._PROACTIVE_PUBLICATION_CAPACITY = 3
        session.hub = SimpleNamespace(
            bb=SimpleNamespace(get_reset_generation=lambda: 2),
            instance_id="offline",
        )
        return session

    @staticmethod
    def event(seq, priority="P2"):
        return ProactiveEvent(seq=seq, ts=0, kind="HW_ALERT", text="Fixture notice", priority=priority)

    async def test_queue_keeps_high_priority_events_and_coalesces_state(self):
        session = self.make_session()
        entered = asyncio.Event()
        release = asyncio.Event()
        sent = []

        async def publish(frame, **_options):
            sequence = frame["event"]["seq"]
            if not sent:
                entered.set()
                await release.wait()
            sent.append(sequence)
            return True

        session.send_json = publish
        session._push_robot_state = AsyncMock()
        session._publish_proactive_event(self.event(1))
        try:
            await asyncio.wait_for(entered.wait(), 1.0)
            worker = session._proactive_publication_task
            session._publish_proactive_event(self.event(2, "P0"))
            for sequence in range(3, 9):
                session._publish_proactive_event(self.event(sequence))
            self.assertIs(session._proactive_publication_task, worker)
            self.assertEqual(len(session._bg_tasks), 1)
            self.assertEqual(len(session._pending_proactive_publications), 3)
        finally:
            release.set()
            await asyncio.wait_for(session._proactive_publication_task, 1.0)
        self.assertEqual(sent, [1, 2, 7, 8])
        self.assertLessEqual(session._push_robot_state.await_count, 2)

    async def test_thread_ingress_uses_one_callback_and_the_same_bound(self):
        session = self.make_session()
        session._proactive_ingress_lock = threading.Lock()
        session._proactive_ingress_scheduled = False
        session._proactive_ingress = deque()
        session.loop = SimpleNamespace(call_soon_threadsafe=Mock())
        session.on_proactive_event = Mock()

        session.queue_proactive_event(self.event(1, "P0"))
        for sequence in range(2, 8):
            session.queue_proactive_event(self.event(sequence))

        session.loop.call_soon_threadsafe.assert_called_once()
        self.assertEqual(len(session._proactive_ingress), 3)
        session.loop.call_soon_threadsafe.call_args.args[0]()
        self.assertEqual([call.args[0].seq for call in session.on_proactive_event.call_args_list], [1, 6, 7])

    async def test_protected_output_rechecks_the_original_epoch_at_publication(self):
        session = self.make_session()
        async with session.ws_send_lock:
            outgoing = asyncio.create_task(session.send_json(
                {"type": "input_text", "text": "Fixture output"}, expected_session_epoch=(2, 1),
            ))
            await asyncio.sleep(0)
            session.session_reset_gen = 2
        self.assertFalse(await outgoing)
        session.ws.send_json.assert_not_awaited()
        self.assertTrue(await session.send_json({"type": "input_text"}, expected_session_epoch=(2, 2)))

    async def test_late_bound_control_keeps_acceptance_without_stale_publication(self):
        session = self.make_session()
        loop = asyncio.get_running_loop()
        committed = asyncio.Event()
        complete = threading.Event()
        self.addCleanup(complete.set)

        def finish_control(_action, **options):
            self.assertFalse(options["abort_check"]())
            loop.call_soon_threadsafe(committed.set)
            if not complete.wait(2.0):
                raise TimeoutError("Fixture did not release control completion")
            return {"ok": True}

        session.loop = loop
        session.engine = SimpleNamespace(cpu_exec=None, control_exec=None)
        session.hub.orch = SimpleNamespace(
            has_active_tasks=lambda: True, epoch_id=5, handle_reflex_signal=finish_control,
        )
        session.hub.hw_bb = SimpleNamespace(snapshot=lambda: {})
        session.hub.bb.has_awaiting_resume_confirm = lambda: False
        session.hub.bb.emit_proactive = Mock()
        session.hub.wg = SimpleNamespace()
        session._get_valid_speaker_snapshot = lambda **_: {}
        session._push_robot_state = AsyncMock()
        route = SimpleNamespace(route="S_MOTION_REFLEX", reflex_action="SLOW_DOWN", reason="Fixture control")

        with patch.object(server.IntentRouter, "route", return_value=route):
            dispatch = asyncio.create_task(session._dispatch_from_5state(
                "K", None, "Fixture request", [], proposal_id="__NO_PROPOSAL__",
                expected_reset_gen=2, expected_sess_gen=1, authorization_check=lambda: True,
            ))
            try:
                await asyncio.wait_for(committed.wait(), 1.0)
                session.session_reset_gen = 2
            finally:
                complete.set()
            self.assertIsNone(await asyncio.wait_for(dispatch, 2.0))
        session.hub.bb.emit_proactive.assert_not_called()
        session.ws.send_json.assert_not_awaited()

    async def test_media_capture_must_match_the_server_epoch(self):
        session = self.make_session()
        session._client_media_sgen = 0
        self.assertFalse(session._admit_media_generation(None))
        self.assertFalse(session._admit_media_generation(session.session_reset_gen + 1))
        self.assertFalse(session._admit_media_generation(None))
        self.assertTrue(session._admit_media_generation(session.session_reset_gen))
        self.assertTrue(session._admit_media_generation(None))

        session._reset_in_progress = True
        self.assertFalse(session._admit_media_generation(session.session_reset_gen))


class Round22ServiceEnrollmentTests(unittest.IsolatedAsyncioTestCase):
    async def test_jpeg_enrollment_preserves_actionable_name_conflict(self):
        store = SimpleNamespace(
            get_reset_epoch_generation_fast=lambda: 1, get_person_forget_state=lambda: (0, 0),
            upsert_person=Mock(return_value={
                "ok": False, "name_collision": True, "error": "Choose a distinct name.",
            }),
        )
        engine = SimpleNamespace(
            vision=SimpleNamespace(analyze_jpeg=lambda *_args, **_kwargs: {
                "n_faces": 1, "faces": [{"embedding": [1.0], "bbox": [1, 1, 8, 8]}],
            }),
            vision_exec=None, cpu_exec=None,
        )
        app = server.create_embodied_app(engine, SimpleNamespace(wg=store))
        handler = next(
            route.handler for route in app.router.routes()
            if route.method == "POST" and route.resource.canonical == "/api/persons/register"
        )
        request = SimpleNamespace(
            json=AsyncMock(return_value={"name": "Fixture member", "image_b64": "AA=="}),
            get=lambda _key: None,
        )
        response = await handler(request)
        self.assertEqual(response.status, 409)
        self.assertIn('"code": "person_name_conflict"', response.text)
        self.assertIn("Choose a distinct name.", response.text)


class CharacterTokenizer:
    def apply_chat_template(self, messages, **_kwargs):
        return "\n".join(message["content"] for message in messages)

    def encode(self, text, **_kwargs):
        return list(map(ord, text))


class Round22GateBudgetTests(unittest.TestCase):
    def test_history_can_be_removed_without_changing_the_transcript(self):
        tokenizer = CharacterTokenizer()
        transcript = "请完整解释\n多轮对话的上下文。"
        fields = dict(
            text=transcript, ai_speaking=False, is_prefix=False, delta_t_s=None, eou_prob=0.95,
            loudness_dbfs=None, hf_ratio=0.03, dur_s=2.0, tags=["Speech"],
        )
        empty_history_prompt = gate.format_gate_5state_user_prompt(**fields, recent_history=[])
        prompt = gate.format_gate_5state_user_prompt(
            **fields, recent_history=[{"role": "assistant", "content": "历史回复" * 10}] * 6,
        )
        budget = len(gate.encode_gate_prompt_ids(tokenizer, empty_history_prompt))
        trimmed_prompt, ids, trimmed = gate.trim_user_prompt_to_budget(tokenizer, prompt, max_prompt_tokens=budget)
        self.assertTrue(trimmed)
        self.assertEqual(gate.parse_gate_5state_prompt(trimmed_prompt)["text"], gate.normalize_gate_transcript(transcript))
        self.assertLessEqual(len(ids), budget)

    def test_full_transcript_must_fit_even_with_empty_history(self):
        tokenizer = CharacterTokenizer()
        prompt = gate.format_gate_5state_user_prompt(
            text="请说明这个故事的细节。" * 35, ai_speaking=False, is_prefix=False, delta_t_s=None,
            eou_prob=0.95, loudness_dbfs=None, hf_ratio=0.03, dur_s=10.0, tags=["Speech"], recent_history=[],
        )
        budget = len(gate.encode_gate_prompt_ids(tokenizer, prompt)) - 1
        with self.assertRaises(gate.GatePromptTooLong):
            gate.trim_user_prompt_to_budget(tokenizer, prompt, max_prompt_tokens=budget)


class Round22TypedGateTests(unittest.IsolatedAsyncioTestCase):
    async def test_bound_http_guard_and_dispatch_share_the_gate_transcript(self):
        dispatch = AsyncMock(return_value=None)

        async def dispatch_text(*args, **kwargs):
            return await dispatch(*args, **kwargs)

        engine = SimpleNamespace(
            cpu_exec=None, fast_gpu_exec=None, classify_gate_5state=Mock(return_value=("C", {"C": 1.0}, 1.0)),
        )
        session = SimpleNamespace(
            session_id="offline", session_reset_gen=0, principal_id="resident", video_enabled=False,
            _dispatch_from_5state=dispatch_text, send_json=AsyncMock(),
            _is_voice_muted_now=Mock(return_value=False), _voice_mute_gen=0, _person_forget_state=Mock(return_value=(0, 0)),
        )
        hub = SimpleNamespace(
            get_session_by_id=Mock(return_value=session), current_gate_task_state=Mock(return_value="无"),
            scope_pending_proposal=Mock(return_value=None), should_promote_c_to_k=Mock(return_value=(False, "")),
            state_after_utterance=Mock(return_value={}), hal=SimpleNamespace(),
            bb=SimpleNamespace(
                get_reset_generation=Mock(return_value=0), get_pending_proposal=Mock(return_value=None),
                has_resumable_frame=Mock(return_value=False),
            ),
            hw_bb=SimpleNamespace(snapshot=Mock(return_value={})),
            orch=SimpleNamespace(
                has_active_tasks=Mock(return_value=False), cleanup=SimpleNamespace(has_active_leases=Mock(return_value=False)),
            ),
        )
        app = embodied.create_embodied_app(engine, hub)
        handler = next(route.handler for route in app.router.routes()
                       if route.method == "POST" and route.resource.canonical == "/api/utterance")

        class Request(dict):
            async def json(self):
                return {"text": "请解释\n  这个故事。", "session_id": "offline"}

        with patch.object(embodied.IntentRouter, "apply_gate_5state_post_guard", return_value=("C", "")) as guard:
            response = await handler(Request(auth_role="user", principal_id="resident"))

        self.assertEqual(response.status, 200)
        admitted = "请解释 这个故事。"
        self.assertEqual(engine.classify_gate_5state.call_args.kwargs["text"], admitted)
        self.assertEqual(guard.call_args.kwargs["text"], admitted)
        self.assertEqual(dispatch.await_args.args[2], admitted)


class Round22EmergencyPhraseTests(unittest.TestCase):
    def test_questions_leave_local_braking_to_the_guarded_route(self):
        moving = {"mobility": {"motion_mode": "NAV"}}
        for text in ("停下？", "停下?", "理想同学，先停下？！", "停下吗。", "为什么停下？"):
            with self.subTest(text=text):
                self.assertFalse(is_narrow_emergency_chassis_stop(text, moving))

    def test_direct_commands_keep_local_braking(self):
        moving = {"mobility": {"motion_mode": "NAV"}}
        for text in ("理想同学，停下！", "请停下来。", "别跟了"):
            with self.subTest(text=text):
                self.assertTrue(is_narrow_emergency_chassis_stop(text, moving))


class Round22UpstreamInputTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.session = vision.DuplexSession(
            SimpleNamespace(closed=False, send_json=AsyncMock()),
            SimpleNamespace(new_pvad_session=Mock()),
            asyncio.get_running_loop(),
        )
        self.addAsyncCleanup(self.session.close_upstream)

    def _install_upstream(self, generation, send_json):
        upstream = SimpleNamespace(closed=False, send_json=send_json, close=AsyncMock())
        self.session._qwen_active_conn_gen = generation
        self.session.qwen_ws = upstream
        self.session.qwen_rx_task = asyncio.create_task(asyncio.Event().wait())
        return upstream

    async def _check_retirement(self, *, cancel_task):
        upload_started = asyncio.Event()
        finish_append = asyncio.Event()

        async def send(payload):
            if payload["type"] == "input_audio_buffer.append":
                upload_started.set()
                await finish_append.wait()

        old = self._install_upstream(1, AsyncMock(side_effect=send))
        self.session.current_turn = turn = vision.TurnPlayback(turn_id=1)
        with patch.object(vision, "prepare_qwen_pcm16", return_value=bytes(6400)):
            task = asyncio.create_task(self.session._run_turn_pipeline(turn, None, "一段音频", []))
            try:
                await asyncio.wait_for(upload_started.wait(), 2.0)
                if cancel_task:
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await asyncio.wait_for(task, 2.0)
                else:
                    self.assertTrue(await self.session.cancel_active_turn("barge_in"))
                    finish_append.set()
                    await asyncio.wait_for(task, 2.0)
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, *self.session._cancel_tasks, return_exceptions=True)

        old.close.assert_awaited_once()
        self.assertEqual(self.session._qwen_active_conn_gen, 0)
        self.assertIsNone(self.session.qwen_ws)
        self.assertTrue(self.session.qwen_idle_event.is_set())
        with patch.object(self.session, "_open_upstream_locked", new=AsyncMock(return_value=2)) as reopen:
            self.assertEqual(await self.session.ensure_upstream(), 2)
            reopen.assert_awaited_once()

    async def test_cancel_during_input_upload_retires_the_upstream(self):
        await self._check_retirement(cancel_task=False)

    async def test_task_cancellation_during_input_upload_also_retires_the_upstream(self):
        await self._check_retirement(cancel_task=True)


class Round22VADResetTests(unittest.IsolatedAsyncioTestCase):
    async def test_session_reset_reinitializes_recurrence_and_burst_reset_preserves_it(self):
        mel = np.ones((1, 80, 15), dtype=np.float32)
        gru = np.ones((2, 1, 256), dtype=np.float32)
        detector = SimpleNamespace(run=Mock(return_value=(None, [[0.5]], mel, gru)))
        session = embodied.EmbodiedDuplexSession(
            SimpleNamespace(closed=False), SimpleNamespace(new_pvad_session=Mock(return_value=detector), voiceprint=None),
            SimpleNamespace(wg=None, bb=Mock()), asyncio.get_running_loop(),
        )
        frame = np.zeros(vision.PVAD_CHUNK, dtype=np.float32)
        session._pvad_10ms(frame)
        session._reset_speech_burst()
        session._pvad_10ms(frame)
        before = detector.run.call_args.args[1]
        self.assertIs(before["mel_buffer"], mel)
        self.assertIs(before["gru_buffer"], gru)

        session.pcm_leftover.extend(b"\x00\x00")
        generation, _ = session.begin_session_reset()
        await session._perception_reset_job
        self.assertEqual(generation, 1)
        self.assertEqual(session.pcm_leftover, b"")
        session._pvad_10ms(frame)
        after = detector.run.call_args.args[1]
        np.testing.assert_array_equal(after["mel_buffer"], np.zeros_like(mel))
        np.testing.assert_array_equal(after["gru_buffer"], np.zeros_like(gru))


class Round22FusionCandidateTests(unittest.TestCase):
    def test_off_camera_override_requires_an_advantage_over_the_selected_in_view_speaker(self):
        prior = {"person_id": "first", "track_id": "first", "is_active_speaker": True, "vis_tier": "LOW", "lip": "静止"}
        selected = {"person_id": "second", "track_id": "second", "is_active_speaker": False, "vis_tier": "LOW", "lip": "静止"}
        outside = {"person_id": "third", "display_name": "旁边的说话人", "voice_sim": 0.90}
        profile = {"acoustic_samples": 3, "hf_ratio_frontal": 0.10}
        pcm = np.zeros(24000, dtype=np.float32)
        engine = SimpleNamespace(extract_embedding=Mock(return_value={
            "embedding": [1.0, 0.0], "voiced_pcm": pcm, "voiced_dur_s": 1.5, "f0_hz": 120.0, "ms": 0.0,
        }))
        store = SimpleNamespace(match_person_by_voice=Mock(), get_person_acoustic_profile=Mock(return_value=None))
        fusion = AudioVisualIdentityFusion(wg=store, vp_engine=engine)
        scores = {"first": (0.20, 0.20, None), "second": (0.72, 0.75, profile)}

        for outside_score, expected_id, expected_similarity in ((0.63, "second", 0.75), (0.93, "third", 0.90)):
            with self.subTest(outside_score=outside_score):
                store.match_person_by_voice.return_value = (outside, outside_score, None)
                with patch.object(fusion, "_score_in_view_person", side_effect=lambda person, *_: scores[person["person_id"]]):
                    fused = fusion.fuse_utterance(
                        pcm_f32=pcm, vis_summary={"people": [prior, selected], "active_speaker": prior},
                        hf_ratio=0.10, apply_writes=False,
                    )
                self.assertEqual(fused["resolved_speaker_key"], expected_id)
                self.assertEqual(fused["voice_match"]["voice_sim"], expected_similarity)
                self.assertEqual(fused["acoustic_facing_hint"], "frontal" if expected_id == "second" else "neutral")


if __name__ == "__main__":
    unittest.main()
