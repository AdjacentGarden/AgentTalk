"""Round-21 P0/P1 audit regressions."""
from __future__ import annotations


import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import partial
import json
import os
from pathlib import Path
import sqlite3
import stat
import tempfile
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.memory_daemon import AsyncMemoryDaemon
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.plan_compiler import PlanCompiler
from embodied_skill_runtime.proactive_agent import ProactiveAgent, ProactiveController, WakeupPulse
from embodied_skill_runtime.world_memory import (
    HardwareStateBlackboard, ProactiveEvent, TaskFrame, WorldBlackboard, WorldGraphStore,
)
from server import smart_duplex_embodied_server as server
from test_v10_r5_audit_fixes import _DummyEngine, _FakeWS
from test_v10_server_auth_ttl_and_loop import _StubEngine


class Round21HALCommitTests(unittest.TestCase):
    def test_relative_actions_commit_only_while_current(self):
        for method, amount in (("move_delta", 0.2), ("rotate_deg", 10)):
            with self.subTest(method=method):
                hal = MockRobotHAL(speed_scale=0.02)
                initial_pose = hal.get_hardware_snapshot().mobility["pose"]
                receipt = getattr(hal, method)(
                    amount, epoch_id=hal.current_epoch(), stop_token=hal.get_chassis_stop_token(),
                    action_id=method, can_commit=Mock(side_effect=[True, False]),
                )
                self.assertFalse(receipt["ok"], receipt)
                self.assertTrue(receipt["cancelled"], receipt)
                self.assertEqual(hal.get_hardware_snapshot().mobility["pose"], initial_pose)
                self.assertFalse(hal.is_action_committed(method))
                self.assertFalse(hal.is_moving())

    def test_camera_observation_receipts_require_current_work(self):
        for method, result_key in (("camera_capture", "saved_path"), ("face_recognition", "recognized")):
            with self.subTest(method=method):
                hal = MockRobotHAL(speed_scale=0.02)
                receipt = getattr(hal, method)(can_commit=Mock(side_effect=[True, False]))
                self.assertFalse(receipt["ok"], receipt)
                self.assertTrue(receipt["cancelled"], receipt)
                self.assertNotIn(result_key, receipt)

    def test_rear_camera_selection_is_consistent_through_compilation_and_hal(self):
        hal = MockRobotHAL(speed_scale=0.02)
        for tool, utterance in (
            ("camera_capture", "用后摄拍一张照片"),
            ("camera_record", "用后摄录一段三秒视频"),
        ):
            with self.subTest(tool=tool):
                plan = PlanCompiler.compile(
                    utterance, [{"id": "camera", "tool": tool, "args": {"camera": " Back "}}],
                    [], hal.list_iot_devices(), hal.get_hardware_snapshot().to_dict(),
                )
                self.assertFalse(plan.rejected, plan.rejected)
                [task] = plan.tasks
                self.assertEqual(task["args"]["camera"], "back")
                self.assertIn("back_cam", task["resources"])
                self.assertNotIn("front_cam", task["resources"])
                receipt = getattr(hal, tool)(camera=" Back ")
                self.assertTrue(receipt["ok"], receipt)
                self.assertEqual(receipt["camera"], "back")

    def test_unknown_camera_does_not_fall_back_to_front(self):
        hal = MockRobotHAL(speed_scale=0.02)
        plan = PlanCompiler.compile(
            "拍一张照片", [{"id": "camera", "tool": "camera_capture", "args": {"camera": "side"}}],
            [], hal.list_iot_devices(), hal.get_hardware_snapshot().to_dict(),
        )
        self.assertFalse(plan.tasks)
        self.assertTrue(plan.rejected)
        self.assertFalse(hal.camera_capture("side")["ok"])


class Round21OrchestratorCommitTests(unittest.TestCase):
    def setUp(self):
        store = WorldGraphStore(":memory:")
        self.addCleanup(store.close)
        self.hal = MockRobotHAL(speed_scale=0.02)
        hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(store, hardware)
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, store, self.board, hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def _submit(self, text, *, async_mode=False, **kwargs):
        receipt = self.orch.handle_utterance(
            text, async_mode=async_mode, wait_timeout=5, caller_role="user", caller_principal_id="resident",
            **kwargs,
        )
        self.assertTrue(receipt["ok"], receipt)
        return receipt

    def test_current_camera_work_receives_the_session_commit_check(self):
        with patch.object(self.hal, "camera_capture", wraps=self.hal.camera_capture) as capture:
            self._submit(
                "请用后摄拍一张照片", session_id="resident_session", origin_session_reset_gen=0,
                abort_check=lambda: False,
            )
            self.assertTrue(self.orch.wait_until_idle(timeout=3))
        capture.assert_called_once()
        self.assertEqual(capture.call_args.args, ("back",))
        self.assertIsInstance(capture.call_args.kwargs["cancel_event"], threading.Event)
        self.assertTrue(capture.call_args.kwargs["can_commit"]({}))

    def test_pause_preserves_both_running_dag_and_independent_follow_lease(self):
        self._submit("跟着我走")
        self.assertTrue(self.orch.wait_until_idle(timeout=3))
        self.assertTrue(self.hal.is_moving())
        self.assertIsNotNone(self.orch.cleanup.get_lease_token("following"))
        started = threading.Event()
        finish = threading.Event()
        record = self.hal.camera_record

        def wait_recording(*args, **kwargs):
            started.set()
            if not finish.wait(5):
                raise TimeoutError("Test did not finish recording")
            return record(*args, **kwargs)

        with patch.object(self.hal, "camera_record", side_effect=wait_recording):
            try:
                self._submit("请用后摄录一段三秒视频", async_mode=True)
                self.assertTrue(started.wait(2))
                receipt = self._submit("暂停一下")
            finally:
                finish.set()

        self.assertEqual(receipt["mode"], "PAUSE_CURRENT")
        self.assertFalse(self.hal.is_moving())
        self.assertIsNone(self.orch.cleanup.get_lease_token("following"))
        frames = self.board.iter_active_task_frames()
        self.assertEqual(len(frames), 2)
        self.assertEqual({frame.pause_reason for frame in frames}, {"USER_PAUSE"})
        self.assertEqual({frame.checkpoints["_caller"]["principal_id"] for frame in frames}, {"resident"})
        by_tool = {node["tool"]: frame for frame in frames for node in frame.remaining_nodes()}
        self.assertEqual(set(by_tool), {"camera_record", "start_follow_user"})
        self.assertEqual(receipt["paused_frame"]["frame_id"], by_tool["camera_record"].frame_id)


class Round21PersonListSnapshotTests(unittest.IsolatedAsyncioTestCase):
    async def test_registry_snapshots_identify_their_shared_reset_generation(self):
        engine = _StubEngine()
        self.addCleanup(engine.shutdown)
        storage = TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        with (
            patch.dict(os.environ, {
                "EMBODIED_ASYNC_MEMORY_DAEMON": "0",
                "EMBODIED_API_TOKEN": "",
                "EMBODIED_ADMIN_TOKEN": "",
                "EMBODIED_COOKIE_SECRET": "",
            }),
            patch.object(server, "CloudPlannerClient", return_value=SimpleNamespace(configured=False)),
            patch.object(server, "DeepSeekFlashClient", return_value=SimpleNamespace(configured=False)),
        ):
            auth = server.EmbodiedAuthManager()
            with patch.object(server, "EmbodiedAuthManager", return_value=auth):
                hub = server.EmbodiedRuntimeHub(
                    hal=MockRobotHAL(speed_scale=0.02), db_path=Path(storage.name) / "memory.sqlite",
                )
        self.addCleanup(hub.shutdown)
        app = server.create_embodied_app(engine, hub)
        admin = {"X-Admin-Token": auth.admin_token}
        hub.wg.upsert_person("Fixture person", embedding=[1.0, 0.0])
        async with TestClient(TestServer(app, host="127.0.0.1")) as client:
            async with client.get("/api/persons", headers=admin) as response:
                self.assertEqual(response.status, 200)
                before = await response.json()
            self.assertEqual(before["instance_id"], hub.instance_id)
            self.assertEqual([person["display_name"] for person in before["persons"]], ["Fixture person"])
            async with client.post(
                "/api/reset", headers=admin, json={"scope": "full", "confirm_wipe": True, "clear_persons": True},
            ) as response:
                self.assertEqual(response.status, 200)
                reset = await response.json()
            async with client.get("/api/persons", headers=admin) as response:
                self.assertEqual(response.status, 200)
                after = await response.json()
            self.assertEqual(after["instance_id"], hub.instance_id)
            self.assertEqual(after["reset_generation"], reset["reset_generation"])
            self.assertGreater(after["reset_generation"], before["reset_generation"])
            self.assertEqual(after["persons"], [])


class Round21VoiceCaptureFenceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.loop = asyncio.get_running_loop()
        self.engine = _DummyEngine(self.loop)
        self.addCleanup(self.engine.shutdown)
        store = WorldGraphStore(":memory:")
        self.addCleanup(store.close)
        hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(store, hardware)
        self.motion_token = 4
        self.hal = SimpleNamespace(
            get_chassis_stop_token=lambda: self.motion_token,
            is_moving=Mock(return_value=False),
        )
        self.handle_utterance = Mock(return_value={"ok": True})
        orchestrator = SimpleNamespace(
            handle_utterance=self.handle_utterance,
            has_active_tasks=Mock(return_value=False),
        )
        self.hub = SimpleNamespace(
            hal=self.hal, wg=store, bb=self.board, hw_bb=hardware, orch=orchestrator,
            proactive=ProactiveController(store, self.board, orch=orchestrator),
            instance_id="offline-round-21",
            async_proactive=SimpleNamespace(touch_user_activity=Mock()),
            enqueue_memory_event=Mock(),
            _principal_owns_id=lambda principal, owner: principal == owner,
            should_promote_c_to_k=Mock(return_value=(False, "")),
        )
        self.hub.scope_pending_proposal = partial(server.EmbodiedRuntimeHub.scope_pending_proposal, self.hub)
        self.hub.get_session_reset_gen = lambda _session_id: self.session.session_reset_gen
        self.session = server.EmbodiedDuplexSession(
            _FakeWS(), self.engine, self.hub, self.loop, principal_id="resident",
        )
        self.session._pvad_step = lambda frame: float(np.max(np.abs(frame)) > 0.01)
        self.session._scoped_gate_task_state = AsyncMock(return_value="无")
        self.session._read_gate_activity = AsyncMock(return_value={})
        self.session._publish_proactive_event = Mock()
        self.session._push_robot_state = AsyncMock()
        self.engine.transcribe_sv = Mock(return_value=("好的", ["NEUTRAL", "Speech"]))
        self.engine.classify_gate_5state = Mock(return_value=("C", {"C": 0.99, "R": 0.01}, 0.0))

    async def asyncTearDown(self):
        tasks = self.session._pending_tasks | self.session._bg_tasks
        if self.session.pending_task is not None:
            tasks.add(self.session.pending_task)
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _voice(self, frame_count=16):
        seconds = np.arange(frame_count * server.base_srv.FRAME_SAMPLES) / server.IN_RATE
        pcm = (8192 * np.sin(2 * np.pi * 220 * seconds)).astype("<i2")
        await self.session.feed_pcm_bytes(pcm.tobytes())

    async def _silence(self, milliseconds):
        await self.session.feed_pcm_bytes(bytes(server.base_srv.FRAME_BYTES * (milliseconds // 20)))

    def _present_proposal(self, proposal_id, goal):
        proposal = self.board.set_pending_proposal(
            proposal_id=proposal_id, summary=goal, goal_text=goal,
            session_id=self.session.session_id, owner_principal_id=self.session.principal_id,
            session_reset_gen=self.session.session_reset_gen,
        )
        self.assertIsNotNone(proposal)
        self.assertTrue(self.session.on_proactive_event(ProactiveEvent(
            seq=1, ts=time.time(), kind="PROACTIVE_SPEAK", text=goal, priority="P2",
            meta={"proposal_id": proposal_id},
        )))
        # This fixture starts at completed announcement playback.
        self.session._presented_proposal_id = proposal_id

    async def _open_stop_only_clip(self):
        self.hal.is_moving.return_value = True
        self.engine.transcribe_sv.return_value = ("停下", ["NEUTRAL", "Speech"])
        self.session.pending_task = self.loop.create_future()
        await self._silence(server.base_srv.BARGE_SHORT_END_MS)
        await self._voice()

    async def test_stop_only_clip_keeps_the_motion_generation_from_its_onset(self):
        await self._open_stop_only_clip()
        self.motion_token += 1
        with patch.object(server, "_run_emergency_brake", new_callable=AsyncMock) as brake:
            brake.return_value = {"dropped": "offline"}
            await self._silence(server.base_srv.BARGE_SHORT_END_MS)
            if self.session._stop_only_task is not None:
                await asyncio.wait_for(self.session._stop_only_task, timeout=2)
        brake.assert_not_awaited()

    async def test_current_stop_only_clip_reaches_brake_admission(self):
        await self._open_stop_only_clip()
        with patch.object(server, "_run_emergency_brake", new_callable=AsyncMock) as brake:
            brake.return_value = {"dropped": "offline"}
            await self._silence(server.base_srv.BARGE_SHORT_END_MS)
            await asyncio.wait_for(self.session._stop_only_task, timeout=2)
        brake.assert_awaited_once()
        self.engine.transcribe_sv.assert_called_once()

    async def test_reply_keeps_its_original_proposal_while_waiting_for_asr(self):
        self._present_proposal("first-offer", "Read the first status panel")
        asr_started = asyncio.Event()
        release_asr = threading.Event()

        def transcribe(_wav):
            self.loop.call_soon_threadsafe(asr_started.set)
            if not release_asr.wait(4):
                raise TimeoutError("The test did not release offline ASR")
            return "好的", ["NEUTRAL", "Speech"]

        with patch.object(self.engine, "transcribe_sv", side_effect=transcribe):
            await self._voice()
            await self._silence(server.base_srv.SILENCE_FAST_MS)
            pending = self.session.pending_task
            try:
                await asyncio.wait_for(asr_started.wait(), timeout=2)
                self.board.clear_pending_proposal()
                self._present_proposal("second-offer", "Read the second status panel")
            finally:
                release_asr.set()
                await asyncio.wait_for(pending, timeout=2)

        self.handle_utterance.assert_not_called()
        self.assertEqual(self.board.get_pending_proposal()["proposal_id"], "second-offer")
        self.assertEqual(self.session._presented_proposal_id, "second-offer")

        await self._voice()
        await self._silence(server.base_srv.SILENCE_FAST_MS)
        await asyncio.wait_for(self.session.pending_task, timeout=2)
        self.handle_utterance.assert_called_once()
        self.assertEqual(self.handle_utterance.call_args.args, ("Read the second status panel",))
        self.assertIsNone(self.board.get_pending_proposal())
        self.assertEqual(self.session._presented_proposal_id, "")

    async def test_silence_wait_keeps_absence_of_a_proposal_at_speech_onset(self):
        self.engine.predict_eou = Mock(return_value=0.0)
        await self._voice(frame_count=32)
        await self._silence(server.base_srv.SILENCE_FAST_MS)
        await asyncio.wait_for(self.session.pending_task, timeout=2)
        self.assertTrue(self.session.in_speech)
        self._present_proposal("new-offer", "Read a status panel")

        with patch.object(server.DuplexSession, "_start_response_turn", new_callable=AsyncMock) as start_chat:
            await self._silence(server.base_srv.SILENCE_WAIT_MS - server.base_srv.SILENCE_FAST_MS)
            await asyncio.wait_for(self.session.pending_task, timeout=2)
        start_chat.assert_awaited_once()
        self.handle_utterance.assert_not_called()
        self.assertEqual(self.board.get_pending_proposal()["proposal_id"], "new-offer")

    async def test_completed_resolution_cannot_clear_an_offer_published_during_its_receipt(self):
        self._present_proposal("first-offer", "Read the first status panel")

        async def publish_receipt(frame):
            if frame.get("route") == "PROPOSAL_RESOLVE":
                self._present_proposal("next-offer", "Read the next status panel")

        with patch.object(self.session, "send_json", side_effect=publish_receipt):
            result = await self.session._dispatch_from_5state("C", None, "好的", [], proposal_id="first-offer")

        self.assertIsNone(result)
        self.assertEqual(self.handle_utterance.call_args.args, ("Read the first status panel",))
        self.assertEqual(self.board.get_pending_proposal()["proposal_id"], "next-offer")
        self.assertEqual(self.session._presented_proposal_id, "next-offer")

    async def test_proactive_floor_stays_busy_until_tracked_voice_evaluation_finishes(self):
        self.hub._sessions = {self.session}
        self.hub._sessions_lock = threading.Lock()
        self.hub.refresh_health_cache = Mock()
        release = asyncio.Event()
        pending = self.session._track_pending_task(asyncio.create_task(release.wait()))

        async def read_context():
            return await asyncio.to_thread(server.EmbodiedRuntimeHub._aggregate_session_context, self.hub)

        self.assertTrue((await read_context())["in_speech"])
        release.set()
        await pending
        self.assertFalse((await read_context())["in_speech"])


class _Round21ReadOnlyPlanner:
    configured = True

    def __init__(self) -> None:
        self.initial_id = "initial"

    def chat_stream_lines(self, _messages, *, on_line, **_kwargs):
        on_line(json.dumps({"type": "task", "id": self.initial_id, "tool": "query_hardware_state", "args": {}}))
        on_line(json.dumps({"type": "meta", "needs_observe_loop": True}))
        return "", {"ok": True}

    def chat(self, *_args, **_kwargs):
        return "", {"ok": False}


class Round21ContinuationContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.hal = MockRobotHAL(speed_scale=0.02)
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hw = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, self.hw)
        self.planner = _Round21ReadOnlyPlanner()
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.store, self.board, self.hw, self.planner)
        self.addCleanup(self.orch.shutdown)

    def _submit(self, text: str):
        return self.orch.handle_utterance(
            text, async_mode=False, wait_timeout=4, caller_role="user", caller_principal_id="reader",
        )

    def _continuation(self, tasks):
        with patch.object(self.orch.planner, "plan_react_next_step", side_effect=[
            {"action": "CONTINUE", "tasks": tasks}, {"action": "DONE"},
        ]):
            return self._submit("看看硬件状态")["final"]

    def _save_frame(self, *, pending_react: bool, origin: str = "") -> TaskFrame:
        frame = TaskFrame(
            frame_id="read-only-frame",
            original_utterance="看看硬件状态",
            pause_reason="USER_PAUSE",
            nodes=[{
                "id": "initial",
                "tool": "query_hardware_state",
                "status": "DONE" if pending_react else "PAUSED",
                **({"origin": origin} if origin else {}),
            }],
            checkpoints={
                "_caller": {"role": "user", "principal_id": "reader"},
                "pending_react": pending_react,
                "react_round": 1,
            },
        )
        self.assertIsNotNone(self.board.push_task_frame(frame))
        return frame

    def test_continuation_keeps_canonical_forward_and_prior_dependencies(self) -> None:
        final = self._continuation([
            {"id": "result", "tool": "query_hardware_state", "depends_on": ["r2_reading", "initial"]},
            {"id": "reading", "tool": "query_hardware_state"},
            {"tool": "query_hardware_state", "depends_on": ["result"]},
        ])
        nodes = {node["id"]: node for node in final["nodes"]}
        self.assertEqual(set(nodes), {"initial", "r2_result", "r2_reading", "r2_t3"})
        self.assertEqual(nodes["r2_result"]["depends_on"], ["r2_reading", "initial"])
        self.assertEqual(nodes["r2_t3"]["depends_on"], ["r2_result"])
        self.assertTrue(all(node["status"] == "DONE" for node in nodes.values()))

    def test_continuation_leaves_existing_id_and_receipt_intact(self) -> None:
        self.planner.initial_id = "r2_reading"
        final = self._continuation([{"id": "reading", "tool": "query_hardware_state", "args": {"domains": "power"}}])
        self.assertEqual([(node["id"], node["status"]) for node in final["nodes"]], [("r2_reading", "DONE")])
        self.assertEqual(final["nodes"][0]["result"]["domains"], "all")
        self.assertTrue(any("步骤标识" in item["reason"] for item in final["rejected"]))

    def test_pending_continuation_retains_frame_and_can_replan(self) -> None:
        frame = self._save_frame(pending_react=True)
        epoch = self.orch.epoch_id
        with patch.object(self.orch.planner, "plan_react_next_step", return_value={
            "action": "CONTINUE",
            "tasks": [
                {"id": "reading", "tool": "query_hardware_state"},
                {"id": "r2_reading", "tool": "query_hardware_state"},
            ],
        }):
            blocked = self._submit("继续")
        self.assertEqual(blocked["mode"], "RESUME_BLOCKED")
        self.assertEqual(self.orch.epoch_id, epoch)
        self.assertEqual(frame.status, "SUSPENDED")
        self.assertFalse(self.orch._node_cancel_events)

        with patch.object(self.orch.planner, "plan_react_next_step", return_value={
            "action": "CONTINUE",
            "tasks": [{"id": "reading", "tool": "query_hardware_state", "depends_on": ["initial"]}],
        }):
            resumed = self._submit("继续")
        self.assertEqual(resumed["mode"], "RESUME_TASK")
        self.assertEqual(frame.status, "RESUMED")
        node, = resumed["final"]["nodes"]
        self.assertEqual((node["id"], node["status"], node["depends_on"]), ("r2_reading", "DONE", []))

    def test_both_resume_paths_use_the_checkpoint_owner_and_user_origin(self) -> None:
        for pending_react in (False, True):
            with self.subTest(pending_react=pending_react):
                proactive = self.orch.execute_proactive_tasks(
                    "读取硬件状态",
                    [{"id": "background", "tool": "query_hardware_state"}],
                    async_mode=False,
                    wait_timeout=4,
                    proactive_auth={"read_only_safe": True, "context": {"independent": True}},
                    caller_role="user",
                    caller_principal_id="background-reader",
                )
                self.assertTrue(proactive["ok"], proactive)
                self.assertEqual(proactive["final"]["nodes"][0]["status"], "DONE")
                frame = self._save_frame(pending_react=pending_react)
                with patch.object(self.orch.planner, "plan_react_next_step", return_value={
                    "action": "CONTINUE", "tasks": [{"id": "reading", "tool": "query_hardware_state"}],
                }):
                    resumed = self._submit("继续")
                self.assertEqual(resumed["mode"], "RESUME_TASK")
                self.assertEqual(frame.status, "RESUMED")
                result, = resumed["final"]["nodes"]
                self.assertEqual(result["status"], "DONE")
                with self.orch._state_lock:
                    node = self.orch.nodes[result["id"]]
                    self.assertEqual((node.caller_role, node.caller_principal_id, node.origin), ("user", "reader", "user"))
                    self.assertFalse(node.origin_proactive)
                    self.assertIsNone(node.proactive_auth)
                    self.assertIsNone(node.proactive_grant_version)

    def test_planner_only_resume_preserves_saved_proposal_origin(self) -> None:
        self._save_frame(pending_react=True, origin="proposal_resolve")
        with patch.object(self.orch.planner, "plan_react_next_step", return_value={
            "action": "CONTINUE", "tasks": [{"id": "reading", "tool": "query_hardware_state"}],
        }):
            resumed = self._submit("继续")
        self.assertEqual(resumed["mode"], "RESUME_TASK")
        node, = resumed["final"]["nodes"]
        self.assertEqual(node["status"], "DONE")
        self.assertEqual(node["origin"], "proposal_resolve")
        self.assertEqual(self.orch._epoch_origin, "proposal_resolve")


class Round21SliceCPersonAttributePersistenceTests(unittest.TestCase):
    def test_forgetting_a_profile_cascades_its_attributes(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "world.sqlite"
            with WorldGraphStore(path) as store, WorldGraphStore(path) as reader:
                for principal in ("resident", "neighbor"):
                    self.assertTrue(store.upsert_person_attribute(
                        principal, "favorite_drink", "tea", caller_role="user", caller_principal_id=principal,
                    )["ok"])
                self.assertTrue(store.forget_person("resident", caller_role="user", caller_principal_id="resident"))
                self.assertEqual(reader._conn.execute(
                    "SELECT person_id FROM person_attributes ORDER BY person_id"
                ).fetchone()[0], "neighbor")
                self.assertEqual(reader._conn.execute("PRAGMA foreign_keys").fetchone()[0], 1)
                self.assertTrue(store.upsert_person_attribute(
                    "resident", "favorite_fruit", "pear", caller_role="user", caller_principal_id="resident",
                )["ok"])
                self.assertEqual(
                    [attr["attr_key"] for attr in reader.list_person_attributes("resident")],
                    ["favorite_fruit"],
                )
                self.assertEqual(len(reader.list_person_attributes("neighbor")), 1)

    def test_legacy_migration_preserves_only_attributes_with_a_profile(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.sqlite"
            conn = sqlite3.connect(path)
            try:
                conn.executescript("""
                    CREATE TABLE person_memory (
                        person_id TEXT PRIMARY KEY, display_name TEXT NOT NULL, embeddings_json TEXT NOT NULL,
                        aliases_json TEXT DEFAULT '[]', created_at REAL NOT NULL, last_seen_at REAL NOT NULL,
                        seen_count INTEGER DEFAULT 1
                    );
                    CREATE TABLE person_attributes (
                        person_id TEXT NOT NULL, attr_key TEXT NOT NULL, attr_value TEXT NOT NULL,
                        category TEXT DEFAULT 'preference', source TEXT NOT NULL, authority_rank INTEGER NOT NULL DEFAULT 1,
                        status TEXT NOT NULL DEFAULT 'VERIFIED', confidence REAL NOT NULL DEFAULT 0.8,
                        evidence_count INTEGER NOT NULL DEFAULT 1, verified_at REAL DEFAULT 0,
                        updated_at REAL NOT NULL, expires_at REAL DEFAULT 0, conflict_value TEXT DEFAULT '',
                        PRIMARY KEY (person_id, attr_key)
                    );
                    INSERT INTO person_memory (person_id, display_name, embeddings_json, created_at, last_seen_at)
                    VALUES ('current', 'Current', '[]', 100, 100);
                    INSERT INTO person_attributes (person_id, attr_key, attr_value, source, updated_at)
                    VALUES ('current', 'drink', 'tea', 'user_explicit', 100),
                           ('removed', 'drink', 'coffee', 'user_explicit', 100);
                """)
            finally:
                conn.close()
            for _ in range(2):
                with WorldGraphStore(path) as store:
                    attribute, = store.list_person_attributes("current")
                    self.assertEqual(attribute["attr_value"], "tea")
                    self.assertEqual(attribute["source_event_ts"], 0)
                    self.assertEqual(store._conn.execute("SELECT COUNT(*) FROM person_attributes").fetchone()[0], 1)
                    self.assertEqual(store._conn.execute("PRAGMA foreign_key_check(person_attributes)").fetchall(), [])


class Round21SliceCMemoryGenerationTests(unittest.TestCase):
    def test_late_generation_hint_cannot_lower_the_local_high_water_mark(self) -> None:
        with WorldGraphStore(":memory:") as store:
            initial = store.get_memory_generation_fast()
            store.add_episode("committed note")
            store._cached_generation = initial
            self.assertEqual(store.get_memory_generation_fast(), initial + 1)

    def test_generation_stays_committed_during_a_batch_and_after_rollback(self) -> None:
        with WorldGraphStore(":memory:") as store:
            initial = store.get_memory_generation_fast()
            reset_generation = store.get_reset_epoch_generation()

            def rolled_back_write():
                store.add_episode("temporary note")
                self.assertEqual(store.get_memory_generation_fast(), initial)
                raise RuntimeError("simulated rollback")

            with self.assertRaisesRegex(RuntimeError, "simulated rollback"):
                store.commit_memory_daemon_batch(
                    expected_reset_gen=reset_generation, event_ids=[], apply_fn=rolled_back_write,
                )
            self.assertEqual(store.get_memory_generation_fast(), initial)
            self.assertEqual(store.list_recent_episodes(), [])
            store.add_episode("committed note")
            self.assertEqual(store.get_memory_generation_fast(), initial + 1)

    def test_spawned_worker_and_delayed_server_publish_keep_latest_generation(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "world.sqlite"
            with WorldGraphStore(path) as store, WorldGraphStore(path) as producer:
                daemon = AsyncMemoryDaemon(path, use_llm=False, poll_interval_s=0.05)
                daemon.bind_world_graph(store)
                daemon.start()
                entered, release = threading.Event(), threading.Event()
                initial = store.get_memory_generation_fast()
                failures = []
                publish = store._publish_committed_generation

                def publish_later(generation):
                    entered.set()
                    if not release.wait(10):
                        raise TimeoutError("test did not release generation publication")
                    publish(generation)

                def save_episode():
                    try:
                        store.add_episode("server observation")
                    except Exception as exc:
                        failures.append(exc)

                try:
                    with patch.object(store, "_publish_committed_generation", side_effect=publish_later):
                        writer = threading.Thread(target=save_episode, daemon=True)
                        writer.start()
                        try:
                            self.assertTrue(entered.wait(5))
                            self.assertGreater(producer.enqueue_memory_event(
                                "proactive_note", {"summary": "worker observation"},
                            ), 0)
                            daemon.notify()
                            deadline = time.monotonic() + 5
                            while store.get_memory_generation_fast() < initial + 2 and time.monotonic() < deadline:
                                time.sleep(0.01)
                            self.assertEqual(store.get_memory_generation_fast(), initial + 2)
                        finally:
                            release.set()
                            writer.join(timeout=5)
                    self.assertFalse(writer.is_alive())
                    self.assertEqual(failures, [])
                    self.assertEqual(tuple(daemon.shared_content_gen), (initial + 1, initial + 2))
                    self.assertEqual(store.get_memory_generation(), initial + 2)
                finally:
                    daemon.stop()

    def test_server_can_publish_with_worker_stopped_and_restart_keeps_the_generation(self) -> None:
        with TemporaryDirectory() as directory, WorldGraphStore(Path(directory) / "world.sqlite") as store:
            daemon = AsyncMemoryDaemon(store.db_path, use_llm=False, poll_interval_s=0.05)
            daemon.bind_world_graph(store)
            initial = store.get_memory_generation_fast()
            store.add_episode("observation before the worker starts")
            self.assertEqual(tuple(daemon.shared_content_gen), (initial + 1, 0))
            try:
                daemon.start()
                store.enqueue_memory_event("proactive_note", {"summary": "first worker observation"})
                self.assertTrue(daemon.wait_until_idle(store))
                self.assertEqual(store.get_memory_generation_fast(), initial + 2)

                daemon.stop()
                previous_slots = daemon.shared_content_gen
                worker_generation = previous_slots[1]
                store.add_episode("observation during worker downtime")
                self.assertEqual(tuple(previous_slots), (initial + 3, worker_generation))
                self.assertEqual(store.get_memory_generation_fast(), initial + 3)

                daemon.start()
                self.assertIsNot(daemon.shared_content_gen, previous_slots)
                self.assertEqual(store.get_memory_generation_fast(), initial + 3)
                store.enqueue_memory_event("proactive_note", {"summary": "worker observation after restart"})
                self.assertTrue(daemon.wait_until_idle(store))
                self.assertEqual(tuple(daemon.shared_content_gen), (initial + 3, initial + 4))
                self.assertEqual(store.get_memory_generation_fast(), initial + 4)
            finally:
                daemon.stop()

    def test_rebinding_transfers_the_server_slot_to_the_new_store(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "world.sqlite"
            with WorldGraphStore(path) as first, WorldGraphStore(path) as replacement:
                daemon = AsyncMemoryDaemon(path, use_llm=False, poll_interval_s=0.05)
                daemon.bind_world_graph(first)
                initial = first.get_memory_generation_fast()
                try:
                    daemon.start()
                    first.enqueue_memory_event("proactive_note", {"summary": "worker observation before rebind"})
                    self.assertTrue(daemon.wait_until_idle(first))
                    self.assertEqual(first.get_memory_generation_fast(), initial + 1)

                    daemon.bind_world_graph(replacement)
                    self.assertEqual(replacement.get_memory_generation_fast(), initial + 1)
                    slots_at_rebind = tuple(daemon.shared_content_gen)
                    first.add_episode("observation through the unbound store")
                    self.assertEqual(tuple(daemon.shared_content_gen), slots_at_rebind)
                    replacement.add_episode("observation through the bound store")
                    self.assertEqual(tuple(daemon.shared_content_gen), (initial + 3, initial + 1))
                    self.assertEqual(replacement.get_memory_generation_fast(), initial + 3)
                    self.assertEqual(first.get_memory_generation_fast(), initial + 2)
                finally:
                    daemon.stop()


class Round21SliceCPlaybackWeekdayTests(unittest.TestCase):
    def test_overnight_due_selection_and_authorization_use_the_start_weekday(self) -> None:
        start = datetime(2026, 12, 7, 23, 50)
        after_midnight = start + timedelta(minutes=20)
        windows = (
            {"hour": 23, "minute": 50, "tolerance_min": 30},
            {"start_hour": 23, "start_minute": 50, "end_hour": 0, "end_minute": 30},
        )
        for window in windows:
            for allowed, weekday in ((True, start.weekday()), (False, after_midnight.weekday())):
                with self.subTest(window=window, allowed=allowed), WorldGraphStore(":memory:") as store:
                    save = store.upsert_autonomy_grant(
                        "movie", "Evening playback", allowed_tools=["media_player"],
                        time_window={**window, "weekdays": [weekday]}, trigger_condition="scheduled_time",
                        caller_role="user", caller_principal_id="resident",
                        constraints={"allowed_actions_by_tool": {"media_player": ["play"]}},
                    )
                    self.assertTrue(save["ok"])
                    due = store.list_due_scheduled_playbacks({"resident"}, "", after_midnight.timestamp())
                    self.assertEqual([rule["day"] for rule in due], [start.date().isoformat()] if allowed else [])
                    is_authorized, _ = store.is_tool_set_authorized_for_proactive_act(
                        ["media_player"], owner_principal_id="resident", action="play",
                        now_ts=after_midnight.timestamp(),
                    )
                    self.assertEqual(is_authorized, allowed)


class Round21SliceCFrameCancellationTests(unittest.TestCase):
    def test_persistence_failure_leaves_all_live_and_durable_frames_unchanged(self) -> None:
        with WorldGraphStore(":memory:") as store:
            blackboard = WorldBlackboard(store, HardwareStateBlackboard())
            goal = blackboard.push_goal("Plan a later activity")
            frames = [
                TaskFrame("first", "First activity", "USER_PAUSE"),
                TaskFrame("second", "Second activity", "USER_PAUSE"),
            ]
            for frame in frames:
                self.assertIs(blackboard.push_task_frame(frame), frame)
            store._conn.executescript("""
                CREATE TRIGGER write_failure BEFORE UPDATE ON task_frames
                WHEN NEW.frame_id = 'second' AND NEW.status = 'DROPPED'
                BEGIN
                    SELECT RAISE(ABORT, 'simulated write failure');
                END;
            """)
            with self.assertRaisesRegex(sqlite3.IntegrityError, "simulated write failure"):
                blackboard.cancel_all_goals_and_frames()
            self.assertEqual([frame.status for frame in frames], ["SUSPENDED", "SUSPENDED"])
            self.assertEqual(blackboard.iter_active_task_frames(), frames)
            self.assertEqual({frame.frame_id for frame in store.load_resumable_task_frames()}, {"first", "second"})
            self.assertEqual(goal.status, "SUSPENDED")
            store._conn.execute("DROP TRIGGER write_failure")
            self.assertEqual(blackboard.cancel_all_goals_and_frames(), (2, 1))
            self.assertEqual(blackboard.iter_active_task_frames(), [])
            self.assertEqual(store.load_resumable_task_frames(), [])


class Round21SliceCWorkingCardExpiryTests(unittest.TestCase):
    def test_card_cache_observes_episode_expiration_without_a_write(self) -> None:
        now = 1000.0
        with WorldGraphStore(":memory:") as store:
            expiring = store.add_episode("brief observation", ts=now, ttl_s=5)
            permanent = store.add_episode("long term observation", ts=now - 1, ttl_s=0)
            with patch("embodied_skill_runtime.embodied_memory_mixin.time.time", side_effect=lambda: now):
                with patch.object(store, "list_recent_episodes", wraps=store.list_recent_episodes) as list_episodes:
                    first = store.build_working_card()
                    self.assertEqual(store.build_working_card(), first)
                    self.assertEqual(list_episodes.call_count, 1)
                    self.assertEqual([e["episode_id"] for e in first["data"]["episodes"]], [expiring, permanent])
                    now += 5
                    latest = store.build_working_card()
                    self.assertEqual(list_episodes.call_count, 2)
                    self.assertEqual(latest["generation"], first["generation"])
                    self.assertEqual([e["episode_id"] for e in latest["data"]["episodes"]], [permanent])


_LOCAL_CREDENTIAL_ENV = {
    "EMBODIED_API_TOKEN": "",
    "EMBODIED_ADMIN_TOKEN": "",
    "EMBODIED_COOKIE_SECRET": "",
}


class Round21ServiceCredentialTests(unittest.TestCase):
    def setUp(self) -> None:
        environment = patch.dict(os.environ, _LOCAL_CREDENTIAL_ENV)
        environment.start()
        self.addCleanup(environment.stop)

    def test_standalone_signatures_have_separate_purposes(self) -> None:
        auth = server.EmbodiedAuthManager()
        sample = "standalone message for signing-domain checks"
        session_signature = auth._sign(sample)
        scope = auth.browser_auth_scope(sample)
        self.assertTrue(scope.startswith("scope-v1."), "Expected a versioned browser scope")
        _, _, scope_signature = scope.partition(".")
        self.assertEqual(len(session_signature), len(scope_signature))
        self.assertFalse(session_signature == scope_signature)

    def test_current_format_obeys_expiration_and_canonical_issuance(self) -> None:
        auth = server.EmbodiedAuthManager()
        with patch.object(server.time, "time", return_value=1000):
            _, cookie = auth.issue_session_cookie("resident.profile", ttl_s=3)
            self.assertEqual(auth.verify_session_cookie(cookie), "resident.profile")
        with patch.object(server.time, "time", return_value=1003):
            self.assertIsNone(auth.verify_session_cookie(cookie))
        with self.assertRaisesRegex(ValueError, "Invalid session principal"):
            auth.issue_session_cookie("Resident Display Name")

    def test_concurrent_initializers_share_one_published_credential_set(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / "credentials.json"
            launch = threading.Barrier(2)

            def initialize() -> dict[str, str]:
                launch.wait(timeout=3.0)
                return server.EmbodiedAuthManager._load_credentials(store)

            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(initialize)
                second = pool.submit(initialize)
                initial = first.result(timeout=4.0)
                self.assertTrue(initial == second.result(timeout=4.0))

            self.assertEqual(stat.S_IMODE(store.stat().st_mode), 0o600)
            self.assertTrue(initial == server.EmbodiedAuthManager._load_credentials(store))


class Round21DiagnosticGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = server.Embodied5StateEngine.__new__(server.Embodied5StateEngine)
        self.engine.gate_lock = Mock()
        self.engine.gate_tok = object()
        self.engine.gate_buckets = ()
        self.engine.gate_stream = object()
        tokenizer = patch.object(server.g5, "trim_user_prompt_to_budget", return_value=("", [1], False))
        stream = patch.object(server.torch.cuda, "stream", create=True)
        tokenizer.start()
        self.addCleanup(tokenizer.stop)
        self.enter_stream = stream.start()
        self.addCleanup(stream.stop)

    def test_busy_gate_wait_is_limited_to_the_remaining_deadline(self) -> None:
        self.engine.gate_lock.acquire.return_value = False
        with patch.object(server.time, "monotonic", return_value=10.0):
            with self.assertRaises(asyncio.TimeoutError):
                self.engine.classify_user_prompt("diagnostic fixture", (0,), admission_deadline=10.5)

        self.engine.gate_lock.acquire.assert_called_once_with(timeout=0.5)
        self.engine.gate_lock.release.assert_not_called()
        self.enter_stream.assert_not_called()

    def test_acquired_gate_rechecks_deadline_and_authority_before_inference(self) -> None:
        self.engine.gate_lock.acquire.return_value = True
        for authorized, checked_at, error in (
            (True, 11.0, asyncio.TimeoutError),
            (False, 10.2, server.RequestAuthorizationExpired),
        ):
            with self.subTest(authorized=authorized):
                self.engine.gate_lock.reset_mock()
                authorization_check = Mock(return_value=authorized)
                with patch.object(server.time, "monotonic", side_effect=(10.0, checked_at)):
                    with self.assertRaises(error):
                        self.engine.classify_user_prompt(
                            "diagnostic fixture", (0,), admission_deadline=11.0,
                            authorization_check=authorization_check,
                        )
                self.engine.gate_lock.acquire.assert_called_once_with(timeout=1.0)
                authorization_check.assert_called_once_with()
                self.engine.gate_lock.release.assert_called_once_with()
                self.enter_stream.assert_not_called()


class Round21ServiceRequestTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        with patch.dict(os.environ, _LOCAL_CREDENTIAL_ENV):
            self.auth = server.EmbodiedAuthManager()
        self.gpu = ThreadPoolExecutor(max_workers=1)
        cpu = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.gpu.shutdown)
        self.addCleanup(cpu.shutdown)
        self.classifier = Mock(return_value=("C", {"C": 1.0}, 1.0))
        engine = SimpleNamespace(
            active_sessions=set(), cpu_exec=cpu, fast_gpu_exec=self.gpu, classify_user_prompt=self.classifier,
        )
        hub = SimpleNamespace(
            auth=self.auth, hw_bb=SimpleNamespace(snapshot=dict),
            async_proactive=SimpleNamespace(start=Mock()), shutdown=Mock(),
        )
        self.client = TestClient(TestServer(server.create_embodied_app(engine, hub)))
        self.addAsyncCleanup(self.client.close)
        await self.client.start_server()
        self.origin_headers = {"Origin": str(self.client.make_url("/")).rstrip("/")}

    async def _login(self, credential: str):
        response = await self.client.post(
            "/api/auth/login", json={"token": credential}, headers=self.origin_headers,
        )
        self.assertEqual(response.status, 200)
        await response.read()
        return response

    async def test_cookie_and_scope_round_trip_through_login_and_logout(self) -> None:
        for credential, principal, role in (
            (self.auth.api_token, "api_user", "user"),
            (self.auth.admin_token, "admin", "admin"),
        ):
            with self.subTest(role=role):
                login = await self._login(credential)
                cookie = login.cookies[self.auth.COOKIE_NAME]
                self.assertTrue(cookie.value.startswith("session-v1|"), "Expected a versioned session cookie")
                self.assertTrue(cookie["httponly"])
                self.assertEqual(cookie["samesite"], "Strict")
                self.assertEqual(int(cookie["max-age"]), self.auth.COOKIE_TTL_S)
                self.assertEqual(self.auth.verify_session_cookie_with_role(cookie.value), (principal, role))

                scope = login.headers[server.BROWSER_AUTH_SCOPE_HEADER]
                self.assertTrue(scope == self.auth.browser_auth_scope(cookie.value))
                identity = await self.client.get("/api/auth/me")
                self.assertEqual((await identity.json())["role"], role)
                self.assertTrue(scope == identity.headers[server.BROWSER_AUTH_SCOPE_HEADER])

                logout = await self.client.post("/api/auth/logout", headers=self.origin_headers)
                self.assertEqual(logout.status, 200)
                await logout.read()
                self.assertIsNone(self.auth.verify_session_cookie(cookie.value))

    async def test_debug_checks_cookie_authority_in_the_worker(self) -> None:
        await self._login(self.auth.api_token)
        event_loop_thread = threading.get_ident()
        checked_in_worker = threading.Event()
        is_active = self.auth.is_jti_active_cached

        def check(*claims):
            if threading.get_ident() != event_loop_thread:
                checked_in_worker.set()
            return is_active(*claims)

        with patch.object(self.auth, "is_jti_active_cached", side_effect=check):
            response = await self.client.post(
                "/classify_debug", json={"text": "普通问题"}, headers=self.origin_headers,
            )
        self.assertEqual(response.status, 200)
        await response.read()
        self.assertTrue(checked_in_worker.is_set())
        self.classifier.assert_called_once()

    async def test_queued_diagnostic_timeout_returns_the_slot(self) -> None:
        entered = threading.Event()
        release = threading.Event()

        def occupy_worker() -> None:
            entered.set()
            release.wait(timeout=4.0)

        blocker = self.gpu.submit(occupy_worker)
        headers = {"X-API-Token": self.auth.api_token}
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1.0))
            with patch.object(server, "_CLASSIFY_DEBUG_TIMEOUT_S", 0.2):
                response = await self.client.post("/classify_debug", json={"text": "普通问题"}, headers=headers)
            self.assertEqual(response.status, 504)
            self.assertEqual((await response.json())["error"], "classify_debug_timeout")
        finally:
            release.set()
            await asyncio.wrap_future(blocker)

        await asyncio.wrap_future(self.gpu.submit(lambda: None))
        self.classifier.assert_not_called()
        response = await self.client.post("/classify_debug", json={"text": "普通问题"}, headers=headers)
        self.assertEqual(response.status, 200)
        await response.read()
        self.classifier.assert_called_once()


class Round21ProactiveProposalHTTPTests(unittest.IsolatedAsyncioTestCase):
    async def _request_ok(self, client, method, path, *, headers, **kwargs):
        async with client.request(method, path, headers=headers, timeout=5, **kwargs) as response:
            self.assertEqual(response.status, 200, f"{method} {path}")
            payload = await response.json()
        self.assertIs(payload.get("ok"), True, f"{method} {path}: {payload.get('error')}")
        return payload

    async def test_owner_can_confirm_published_proposal_and_turn_off_light(self):
        engine = _StubEngine()
        self.addCleanup(engine.shutdown)
        storage = TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        hal = MockRobotHAL(speed_scale=0.02)
        light_id = "light_living_01"
        hal.set_iot_device(light_id, "on")
        reasoner = Mock(return_value={
            "decision": "SPEAK",
            "topic_key": "fixture:living_room_light",
            "utterance": "客厅灯还亮着，要关掉吗？",
            "pending_proposal": {"summary": "关闭客厅灯", "goal_text": "把客厅吸顶灯关掉"},
        })
        with (
            patch.dict(os.environ, {
                "EMBODIED_ASYNC_MEMORY_DAEMON": "0",
                "EMBODIED_API_TOKEN": "",
                "EMBODIED_ADMIN_TOKEN": "",
                "EMBODIED_COOKIE_SECRET": "",
            }),
            patch.object(server, "CloudPlannerClient", return_value=SimpleNamespace(configured=False)),
            patch.object(server, "DeepSeekFlashClient", return_value=SimpleNamespace(configured=False)),
            patch.object(server, "ProactiveController", partial(server.ProactiveController, reasoner_fn=reasoner)),
        ):
            # Generate fresh in-memory tokens for the real authorization middleware.
            auth = server.EmbodiedAuthManager()
            with patch.object(server, "EmbodiedAuthManager", return_value=auth):
                hub = server.EmbodiedRuntimeHub(hal=hal, db_path=Path(storage.name) / "memory.sqlite")
        self.addCleanup(hub.shutdown)
        app = server.create_embodied_app(engine, hub)
        admin = {"X-Admin-Token": auth.admin_token}
        user = {"X-API-Token": auth.api_token}

        async with TestClient(TestServer(app, host="127.0.0.1")) as client:
            identity = await self._request_ok(client, "GET", "/api/auth/me", headers=user)
            self.assertEqual(identity["role"], "user")
            owner = identity["principal_id"]
            self.assertTrue(owner)

            before = await self._request_ok(client, "GET", "/api/state", headers=user)
            self.assertIsNone(before["pending_proposal"])
            self.assertEqual({d["did"]: d["power"] for d in before["iot_devices"]}[light_id], "on")

            pulse = await self._request_ok(
                client, "POST", "/api/proactive/pulse", headers=admin,
                json={"source": "post_action", "summary": "客厅灯还亮着", "owner_principal_id": owner},
            )
            reasoner.assert_called_once()
            self.assertEqual(pulse["result"]["action"], "SPOKEN")
            proposal = pulse["result"]["pending_proposal"]
            self.assertIsNotNone(proposal)
            proposal_id = proposal["proposal_id"]
            self.assertTrue(proposal_id)
            self.assertEqual(proposal["owner_principal_id"], owner)

            visible = await self._request_ok(client, "GET", "/api/state", headers=user)
            self.assertIsNotNone(visible["pending_proposal"])
            self.assertEqual(visible["pending_proposal"]["proposal_id"], proposal_id)
            self.assertEqual({d["did"]: d["power"] for d in visible["iot_devices"]}[light_id], "on")

            reply = await self._request_ok(
                client, "POST", "/api/utterance", headers=user,
                json={"text": "是的。", "async_mode": False},
            )
            self.assertEqual(reply["route"], "PROPOSAL_RESOLVE")
            self.assertIs(reply["proposal"]["accepted"], True)
            self.assertEqual(reply["proposal"]["proposal_id"], proposal_id)

            deadline = asyncio.get_running_loop().time() + 5
            while True:
                after = await self._request_ok(client, "GET", "/api/state", headers=user)
                light_power = {d["did"]: d["power"] for d in after["iot_devices"]}[light_id]
                if light_power == "off" or asyncio.get_running_loop().time() >= deadline:
                    break
                await asyncio.sleep(0.05)
            self.assertEqual(light_power, "off")
            self.assertIsNone(after["pending_proposal"])


class Round21ProactiveFeedbackTests(unittest.TestCase):
    def test_silent_observations_do_not_displace_owner_feedback_in_model_context(self):
        with WorldGraphStore(":memory:") as store:
            hardware = HardwareStateBlackboard()
            board = WorldBlackboard(store, hardware)
            reasoner = ProactiveAgent(store, board)
            now = time.time()
            for decision, outcome, topic, owner in (
                ("SPEAK", "ENGAGED", "accepted", "resident"),
                ("SPEAK", "REJECTED", "declined", "resident"),
                ("ACT", "EXECUTED", "completed-action", "resident"),
                ("SPEAK", "ENGAGED", "another-account", "other"),
            ):
                store.log_proactive_decision(
                    trigger_source="task_completed", decision=decision, topic_key=topic,
                    utterance="需要我帮你调整灯光吗？", outcome=outcome, owner_principal_id=owner, ts=now - 60,
                )
            for decision, outcome in (("NOTE_ONLY", "RECORDED"), ("SPEAK", "DEFERRED")):
                store.log_proactive_decision(
                    trigger_source="task_completed", decision=decision, topic_key=outcome,
                    outcome=outcome, owner_principal_id="resident", ts=now - 30,
                )
            for index in range(8):
                store.log_proactive_decision(
                    trigger_source="task_completed", decision="SILENT", topic_key=f"internal-{index}",
                    outcome="SILENT", owner_principal_id="resident", ts=now - 20 + index,
                )
            bundle = reasoner.build_situation_bundle(
                WakeupPulse(source="task_completed", summary="客厅观影已开始"),
                caller_role="user", caller_principal_id="resident",
            )
            self.assertEqual(
                {(item["outcome"], item["topic_key"]) for item in bundle["recent_proactive_feedback"]},
                {("ENGAGED", "accepted"), ("REJECTED", "declined"), ("EXECUTED", "completed-action")},
            )
            self.assertEqual(store.list_recent_proactive_logs(limit=1)[0]["outcome"], "SILENT")


if __name__ == "__main__":
    unittest.main()
