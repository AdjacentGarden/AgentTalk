"""Round 17 P0/P1 audit regressions."""
from __future__ import annotations

import asyncio
import base64
from datetime import datetime
import io
import os
from pathlib import Path
import sqlite3
import tempfile
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image

from embodied_skill_runtime import async_orchestrator as orchestrator_module
from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator, DAGNode
from embodied_skill_runtime.async_proactive_agent import AsyncProactiveAgent
from embodied_skill_runtime.embodied_memory_mixin import reminder_repeat_rule
from embodied_skill_runtime.hal import darkness_trigger_active
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.plan_compiler import PlanCompiler
from embodied_skill_runtime.proactive_agent import ProactiveController, ProactiveDecision, WakeupPulse
from embodied_skill_runtime.safety_kernel import SafetyKernel
from embodied_skill_runtime.visual_perception_v2 import VisionPerceptionEngineV2
from embodied_skill_runtime.voiceprint_fusion import AudioVisualIdentityFusion
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, WorldBlackboard, WorldGraphStore
from server import smart_duplex_embodied_server as server
from server.smart_duplex_embodied_server import EmbodiedDuplexSession, EmbodiedRuntimeHub, create_embodied_app
from test_v10_server_auth_ttl_and_loop import _StubEngine


class Round17ObservationAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, self.hardware)

    def test_visual_sample_keeps_its_original_session_generation(self):
        hub = server.EmbodiedRuntimeHub.__new__(server.EmbodiedRuntimeHub)
        session = server.EmbodiedDuplexSession.__new__(server.EmbodiedDuplexSession)
        hub.bb = self.board
        hub.wg = self.store
        hub._sessions_lock = threading.Lock()
        hub._sessions = {session}
        hub.refresh_health_cache = Mock()
        session.hub = hub
        session.closed = False
        session.video_enabled = True
        session.in_speech = False
        session.session_id = "fixture"
        session.session_reset_gen = 5
        session.is_ai_speaking = lambda: False
        session._get_valid_speaker_snapshot = Mock(return_value={
            "cam_on": True, "registered_present": ["resident"], "visual_present": ["resident"],
            "visible_people_count": 1, "speaker_ref": "resident", "mutual_chat": False,
        })

        def reset_during_capture(**_kwargs):
            session.session_reset_gen += 1
            return ["old-frame"]

        session.visual_tracker = SimpleNamespace(get_summary=lambda: {}, select_keyframes=reset_during_capture)
        self.assertFalse(hub._aggregate_session_context()["has_sessions"])

        session.visual_tracker.select_keyframes = lambda **_: ["current-frame"]
        context = hub._aggregate_session_context()
        self.assertEqual(context["primary_session_reset_gen"], 6)
        self.assertEqual(context["session_principals"][0]["session_reset_gen"], 6)
        self.assertEqual(context["latest_keyframe"], "current-frame")
        self.assertTrue(context["observation_is_current"]())
        session.session_reset_gen += 1
        self.assertFalse(context["observation_is_current"]())

    def test_queued_observation_rechecks_after_situation_bundle_preparation(self):
        generation = 3
        reasoner = Mock(return_value={"decision": "SILENT"})
        controller = ProactiveController(self.store, self.board, reasoner_fn=reasoner)
        context = {
            "has_sessions": True, "cam_on": True, "visual_present": ["resident"],
            "present": ["resident"], "primary_session_id": "fixture",
            "primary_session_reset_gen": 3, "primary_principal_id": "resident",
            "latest_keyframe": "offline-frame", "observation_is_current": lambda: generation == 3,
        }
        agent = AsyncProactiveAgent(
            controller=controller, hw_bb=self.hardware, bb=self.board, context_provider=lambda: context,
            session_gen_fn=lambda _sid: generation,
        )
        agent.trigger_pulse_async(WakeupPulse("task_completed", "Mock task completed"), now_mono=100.0)
        original_builder = controller.agent.build_situation_bundle

        def build_and_reset(*args, **kwargs):
            nonlocal generation
            bundle = original_builder(*args, **kwargs)
            generation = 4
            return bundle

        with patch.object(controller.agent, "build_situation_bundle", side_effect=build_and_reset) as build:
            agent.run_single_tick(now_mono=101.0, now_wall=10_000.0)
            build.assert_called_once()
        reasoner.assert_not_called()
        self.assertIsNone(self.board.get_pending_proposal())
        result = controller.evaluate_pulse(
            WakeupPulse("context_event", "Fresh observation", image_b64="fresh-frame"),
            expected_session_reset_gen=4, session_gen_fn=lambda: generation,
            observation_is_current=lambda: generation == 4,
        )
        self.assertEqual(result["decision"]["decision"], "SILENT")
        self.assertEqual(reasoner.call_args.args[1], "fresh-frame")

    def test_deferred_visual_decision_drops_after_its_observation_is_forgotten(self):
        visible = threading.Event()
        visible.set()
        reasoner = Mock(return_value={
            "decision": "SPEAK", "utterance": "I have a visual update.",
            "pending_proposal": {"goal_text": "Check the lighting"},
        })
        controller = ProactiveController(self.store, self.board, reasoner_fn=reasoner)
        outcome = controller.evaluate_pulse(
            WakeupPulse("vision_change", "Scene changed"), in_speech=True,
            observation_is_current=visible.is_set,
        )
        self.assertEqual(outcome["result"]["action"], "DEFERRED")
        visible.clear()
        with patch.object(self.board, "emit_proactive") as emit:
            results = controller.shell.flush_deferred()
        self.assertEqual(results[0]["reason"], "stale_observation")
        self.assertIsNone(self.board.get_pending_proposal())
        emit.assert_not_called()

class Round17AdmissionCommitTests(unittest.TestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, self.hardware)
        self.hal = MockRobotHAL(speed_scale=0.01)
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.store, self.board, self.hardware, None)
        self.addCleanup(self.orch.shutdown)

    def test_late_stop_cleanup_preserves_a_newer_same_owner_turn(self):
        brake = self.orch.handle_reflex_signal("STOP_CHASSIS", caller_role="user", caller_principal_id="resident")
        self.assertTrue(brake["ok"])
        with self.orch._state_lock:
            self.orch._turn_seq += 1
            node = DAGNode(
                "new-reader", "query_hardware_state", "Read state", {}, [], [],
                self.orch.epoch_id, status="RUNNING", caller_principal_id="resident",
            )
            self.orch.nodes[node.id] = node
            self.orch.node_order.append(node.id)

        late = self.orch._execute_cancel_all(
            "停下", caller_role="user", caller_principal_id="resident", expected_stop_fence=brake["_cancel_fence"],
        )
        self.assertEqual(late["dropped"], "stop_superseded")
        self.assertEqual(node.status, "RUNNING")

        current = self.orch.handle_reflex_signal("STOP_CHASSIS", caller_role="user", caller_principal_id="resident")
        accepted = self.orch._execute_cancel_all(
            "停下", caller_role="user", caller_principal_id="resident", expected_stop_fence=current["_cancel_fence"],
        )
        self.assertTrue(accepted["ok"], accepted)
        self.assertEqual(node.status, "CANCELLED")
        self.assertEqual(self.hal.get_chassis_stop_token(), current["_cancel_fence"][-1])

    def _camera_light_action(self, invalidate_during_commit, *, room_dark=True):
        did = "light_living_01"
        power_before = "off" if room_dark else "on"
        self.assertTrue(self.hal.set_iot_device(did, power_before)["ok"])
        grant = self.store.upsert_autonomy_grant(
            "mock_camera_dark", "暗时开启客厅灯", allowed_tools=["iot_set_device"],
            room_scope="客厅", target_dids=[did], allowed_actions=["on"],
            trigger_condition="ambient_dark", caller_role="user", caller_principal_id="resident",
        )
        self.assertTrue(grant["ok"], grant)
        controller = ProactiveController(
            self.store, self.board, orch=self.orch,
            reasoner_fn=lambda *_: {
                "decision": "ACT", "action_goal": "打开客厅灯",
                "action_tasks": [{"tool": "iot_set_device", "args": {"did": did, "power": "on"}}],
            },
        )
        ctx = {
            "has_sessions": True, "cam_on": True, "visible_people_count": 1,
            "primary_principal_id": "resident", "primary_principal_role": "user",
            "latest_keyframe": "mock-annotated-frame",
        }
        luma = Mock(return_value=(25.0, 0.2))
        agent = AsyncProactiveAgent(
            controller=controller, hw_bb=self.hardware, bb=self.board, context_provider=lambda: ctx,
            luma_delta_fn=luma,
        )
        actual_set = self.hal.set_iot_device

        def commit(did, power, **kwargs):
            if invalidate_during_commit:
                self.hal.patch_hardware({"front_cam_ok": False})
            return actual_set(did, power, **kwargs)

        with patch.object(self.hal, "set_iot_device", side_effect=commit):
            tick = agent.run_single_tick()
            self.assertEqual(tick["evaluated"], 1)
            final = self.orch.wait_until_idle(timeout=3.0)
        luma.assert_called_once_with("mock-annotated-frame")
        nodes = final.get("nodes") or []
        return nodes[0]["status"] if nodes else None, next(
            device["power"] for device in self.hal.list_iot_devices() if device["did"] == did
        )

    def test_dark_camera_sample_authorizes_light_in_the_observed_room(self):
        self.assertEqual(self._camera_light_action(False), ("DONE", "on"))

    def test_hardware_camera_loss_before_commit_keeps_the_light_off(self):
        self.assertEqual(self._camera_light_action(True), ("CANCELLED", "off"))

    def test_dark_browser_view_does_not_authorize_a_lit_robot_room(self):
        self.assertEqual(self._camera_light_action(False, room_dark=False), (None, "on"))
        self.assertIsNotNone(self.board.get_pending_proposal())

    def test_robot_camera_light_does_not_authorize_another_room(self):
        sensors = {"mean_luma": 20.0}
        self.assertTrue(darkness_trigger_active(sensors, current_room="客厅", target_room="客厅"))
        self.assertTrue(darkness_trigger_active(sensors, current_room="客厅白墙", target_room="客厅"))
        self.assertFalse(darkness_trigger_active(sensors, current_room="客厅", target_room="书房"))


RESIDENT_FACE = [1.0] + [0.0] * 511
OTHER_FACE = [0.0, 1.0] + [0.0] * 510
RESIDENT_VOICE = [1.0] + [0.0] * 191
SAMPLE_RATE = 16_000


class Round17LiveEnrollmentTests(unittest.TestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.loop = asyncio.new_event_loop()
        self.addCleanup(self.loop.close)
        self.now = time.monotonic()
        jpg = io.BytesIO()
        with Image.new("RGB", (640, 360)) as image:
            image.save(jpg, "JPEG")
        self.jpeg = jpg.getvalue()
        self.b64_jpeg = base64.b64encode(self.jpeg).decode("ascii")

        vision = self.vision = VisionPerceptionEngineV2.__new__(VisionPerceptionEngineV2)
        vision.max_tracked_faces = 4
        vision.reid_every_n_frames = 3
        vision._frame_seq = 0
        vision._lock = threading.Lock()
        vision.kps106_sess = SimpleNamespace(run=lambda *_: [np.zeros((1, 212), dtype=np.float32)])
        vision.kps_in_name = "input"
        vision.reid_sess = object()
        vision.detect_faces = Mock()
        vision.extract_embedding = Mock(side_effect=self._embed)
        self.engine = SimpleNamespace(
            vision=vision, voiceprint=None, vision_exec=None, new_pvad_session=lambda: None,
        )
        self.session = EmbodiedDuplexSession(
            SimpleNamespace(), self.engine, SimpleNamespace(wg=self.store), self.loop, video_enabled=True,
        )
        self.tracker = self.session.visual_tracker

    def _embed(self, image, keypoints):
        self.assertFalse(self.store._conn.in_transaction)
        self.assertFalse(self.tracker._frame_lock.locked())
        self.assertEqual(image.size, (640, 360))
        return RESIDENT_FACE if keypoints[0, 1] == 1 else OTHER_FACE

    @staticmethod
    def _face(left, label=1):
        return {
            "bbox": np.array([left, 50, left + 75, 155], dtype=np.float32),
            "kps5": np.full((5, 2), label, dtype=np.float32),
            "score": 0.98,
            "area": 7875.0,
        }

    def _observe(self, sequence, *faces):
        self.vision.detect_faces.return_value = list(faces)
        with self._frontal_pose():
            return self.vision.analyze_jpeg(self.jpeg, session_frame_seq=sequence)

    @staticmethod
    def _frontal_pose():
        pose = dict(yaw_deg=0, pitch_deg=0, roll_deg=0, yaw_ratio=0, pitch_ratio=0.5)
        return patch("embodied_skill_runtime.visual_perception_v2.solve_head_pose_3d", return_value=pose)

    def _push(self, observation, offset=0):
        self.tracker.push_frame(self.now + offset, self.b64_jpeg, observation)

    def test_unsampled_live_frame_enrolls_from_its_own_current_detections(self):
        async def receive_frame():
            self.session.schedule_video_frame(self.b64_jpeg, self.jpeg)
            await asyncio.gather(*self.session._vision_tasks)

        self.vision.detect_faces.return_value = [self._face(50)]
        with self._frontal_pose():
            self.loop.run_until_complete(receive_frame())
        observation = self.tracker.frames[-1]["obs"]
        self.vision.extract_embedding.assert_not_called()

        result = self.tracker.bind_person_from_live_view("Resident", side_hint="左")

        self.assertTrue(result["ok"], result)
        self.vision.extract_embedding.assert_called_once()
        self.assertIsNone(observation["faces"][0]["embedding"])
        self.assertEqual(self.store.list_persons()[0]["display_name"], "Resident")

    def test_incomplete_visual_detection_is_rejected_on_capture_and_at_sqlite_admission(self):
        crowd = self._observe(1, *(self._face(x) for x in (30, 255, 355, 470, 130)))
        self.assertTrue(crowd["truncated"])
        self._push(crowd)
        result = self.tracker.bind_person_from_live_view("Resident", side_hint="左")
        self.assertEqual(result["reason"], "partial_faces_truncated")
        self.vision.extract_embedding.assert_not_called()

        self.tracker.reset_session()
        self._push(self._observe(3, self._face(50)))

        def admit():
            self.assertTrue(self.store._conn.in_transaction)
            self._push(crowd, 0.01)
            return lambda: None

        result = self.tracker.bind_person_from_live_view("Resident", side_hint="左", session_write_fence=admit)
        self.assertEqual(result["reason"], "view_changed")
        self.assertFalse(self.store.list_persons())

    def test_still_upload_enrollment_rejects_incomplete_detections(self):
        self.vision.detect_faces.return_value = [self._face(x) for x in (30, 255, 355, 470, 130)]
        app = create_embodied_app(self.engine, SimpleNamespace(wg=self.store))
        register = next(
            route.handler for route in app.router.routes()
            if route.method == "POST" and route.resource.canonical == "/api/persons/register"
        )
        request = SimpleNamespace(
            get=lambda key: None,
            json=AsyncMock(return_value={"name": "Resident", "image_b64": self.b64_jpeg, "side_hint": "左"}),
        )
        with self._frontal_pose():
            response = self.loop.run_until_complete(register(request))

        self.assertEqual(response.status, 400)
        self.assertEqual(self.vision.extract_embedding.call_count, 4)
        self.assertFalse(self.store.list_persons())

    def test_new_unsampled_frame_is_reidentified_outside_sqlite_before_retrying(self):
        self._push(self._observe(3, self._face(50)))
        replacement = self._observe(4, self._face(85))
        admissions = []

        def admit():
            self.assertTrue(self.store._conn.in_transaction)
            admissions.append(True)
            if len(admissions) == 1:
                self._push(replacement, 0.01)
            return lambda: None

        result = self.tracker.bind_person_from_live_view("Resident", side_hint="左", session_write_fence=admit)

        self.assertTrue(result["ok"], result)
        self.assertEqual(len(admissions), 2)
        self.assertEqual(self.vision.extract_embedding.call_count, 2)
        self.assertEqual(len(self.store.list_persons()), 1)

    def test_unsampled_replacement_cannot_change_the_selected_subject(self):
        self._push(self._observe(3, self._face(50)))
        replacement = self._observe(4, self._face(50, label=2))

        def admit():
            self._push(replacement, 0.01)
            return lambda: None

        result = self.tracker.bind_person_from_live_view("Resident", side_hint="左", session_write_fence=admit)

        self.assertEqual(result["reason"], "view_changed")
        self.assertFalse(self.store.list_persons())


class Round17VoiceEnrollmentTests(unittest.TestCase):
    @staticmethod
    def _voice_features(pcm, *, sr, apply_vad_trim):
        return {
            "voiced_pcm": pcm,
            "voiced_dur_s": len(pcm) / sr,
            "embedding": RESIDENT_VOICE,
            "f0_hz": 135.0,
            "ms": 0,
        }

    def _fuse(self, store, fusion, person_id, duration, *, apply_writes):
        dominant = {
            "track_id": "first", "anon_id": "first", "person_id": person_id,
            "is_active_speaker": True, "lip": "同步", "lip_act": 2.0,
            "pose": "正视", "vis_tier": "HIGH", "registered": True,
        }
        peer = {"track_id": "second", "anon_id": "second", "is_active_speaker": False, "vis_tier": "HIGH"}
        isolated = np.full(round(duration * SAMPLE_RATE), 0.1, dtype=np.float32)
        deoverlap = {
            "overlap_ratio": 0.10, "coverage_ratio": 0.9, "distinct_active_tids": ["first", "second"],
            "solo_audio_by_track": {"first": isolated}, "solo_dur_by_track": {"first": duration},
        }
        with patch("embodied_skill_runtime.voiceprint_fusion.extract_deoverlapped_slices", return_value=deoverlap):
            result = fusion.fuse_utterance(
                pcm_f32=np.tile(isolated, 2),
                vis_summary={
                    "cam_on": True, "reason": "dominant_active_speaker", "active_speaker": dominant,
                    "people": [dominant, peer], "pose": "正视", "vis_tier": "HIGH",
                },
                snr_db=20.0, speech_start_mono=100.0, lip_timeline=[{"ts": 100.1}], apply_writes=apply_writes,
            )
        if not apply_writes:
            writes = result["_pending_fusion_writes"]
            self.assertEqual(len(writes), 1)
            fusion.commit_fusion_writes(writes)
        return store.get_person_acoustic_profile(person_id)

    def test_short_overlap_sample_counts_once_and_retains_pitch_fallback(self):
        for apply_writes in (False, True):
            with self.subTest(apply_writes=apply_writes), WorldGraphStore(":memory:") as store:
                person_id = store.upsert_person("Resident", RESIDENT_FACE)["person_id"]
                fusion = AudioVisualIdentityFusion(wg=store, vp_engine=SimpleNamespace(extract_embedding=self._voice_features))

                first = self._fuse(store, fusion, person_id, 0.8, apply_writes=apply_writes)
                second = self._fuse(store, fusion, person_id, 0.8, apply_writes=apply_writes)

                self.assertEqual(first["voice_centroid_count"], 0)
                self.assertEqual(first["f0_mean_hz"], 135.0)
                self.assertEqual(second["voice_centroid_count"], 1)

    def test_long_overlap_sample_updates_profile_once(self):
        for apply_writes in (False, True):
            with self.subTest(apply_writes=apply_writes), WorldGraphStore(":memory:") as store:
                person_id = store.upsert_person("Resident", RESIDENT_FACE)["person_id"]
                fusion = AudioVisualIdentityFusion(wg=store, vp_engine=SimpleNamespace(extract_embedding=self._voice_features))
                with patch.object(store, "update_person_voiceprint", wraps=store.update_person_voiceprint) as update:
                    profile = self._fuse(store, fusion, person_id, 1.25, apply_writes=apply_writes)
                update.assert_called_once()
                self.assertEqual(profile["voice_centroid_count"], 1)


class Round17SliceBRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.graph = WorldGraphStore(":memory:")
        self.addCleanup(self.graph.close)
        self.hardware = HardwareStateBlackboard()
        self.bb = WorldBlackboard(self.graph, self.hardware)
        self.hal = MockRobotHAL(speed_scale=0.12)
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, self.graph, self.bb, self.hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def submit(self, text, *, asynchronous=False, **kwargs):
        return self.orch.handle_utterance(
            text, caller_role="user", caller_principal_id="resident",
            async_mode=asynchronous, wait_timeout=4, **kwargs,
        )

    def wait_for(self, predicate):
        deadline = time.monotonic() + 4
        while not predicate():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.005)

    def test_emergency_stop_generation_survives_routine_handoff(self):
        self.submit("去卧室", asynchronous=True, wait_ack_timeout=0)
        self.wait_for(self.hal.is_moving)
        entering_handoff = threading.Event()
        complete_handoff = threading.Event()
        stop_motion = self.hal.stop_motion

        def wait_at_handoff(*args, **kwargs):
            if kwargs.get("reason") == "preempt":
                entering_handoff.set()
                self.assertTrue(complete_handoff.wait(4))
            return stop_motion(*args, **kwargs)

        with patch.object(self.hal, "stop_motion", side_effect=wait_at_handoff):
            try:
                self.submit("改去书房", asynchronous=True, wait_ack_timeout=0)
                self.assertTrue(entering_handoff.wait(4))
                stopped = self.orch.handle_reflex_signal("STOP_CHASSIS")
                self.assertTrue(stopped["ok"], stopped)
                epoch = self.orch.epoch_id
                stopped_token = stopped["hal"]["stop_token"]
            finally:
                complete_handoff.set()
            self.orch.wait_until_idle(expected_epoch=epoch, timeout=4)
        self.assertEqual(self.hal.get_chassis_stop_token(), stopped_token)
        self.assertFalse(self.hal.is_moving())
        self.assertNotEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "书房")

        fresh = self.submit("去书房")
        navigation = next(node for node in fresh["final"]["nodes"] if node["tool"] == "navigate_to_room")
        self.assertEqual(navigation["status"], "DONE")

    def test_live_epoch_prunes_terminal_history_and_preserves_prerequisites(self):
        self.orch._stop_event.set()
        self.orch._sched_thread.join(timeout=2)
        self.assertFalse(self.orch._sched_thread.is_alive())
        with self.orch._state_lock:
            self.orch.epoch_id = 1
            self.hal.advance_epoch(1)
            self.orch._set_control_epoch_owner_locked("user", "resident", "", None, None)
            self.orch.epoch_utterance = "继续原任务"
            for ident, status, deps in (
                ("required", "DONE", []),
                ("active", "RUNNING", ["required"]),
            ):
                node = self.orch._make_dag_node(
                    {"id": ident, "tool": "query_online_info", "depends_on": deps}, 0, 1,
                )
                node.status = status
                self.orch.nodes[ident] = node
                self.orch.node_order.append(ident)

        with patch.object(orchestrator_module, "MAX_EPOCH_NODES", 5), patch.object(
            orchestrator_module, "MAX_EPOCH_UTTERANCE_CHARS", 64,
        ):
            for _ in range(12):
                appended = self.submit("顺便帮我开灯", asynchronous=True)
                self.assertTrue(appended["ok"], appended)
                self.assertEqual(appended["mode"], "APPEND_QUEUE")
                with self.orch._state_lock:
                    self.orch.nodes[self.orch.node_order[-1]].status = "DONE"
                    self.assertLessEqual(len(self.orch.node_order), 5)
                    self.assertLessEqual(len(self.orch.epoch_utterance), 64)
            self.assertIn("required", self.orch.nodes)
            self.assertEqual(self.orch.nodes["active"].depends_on, ["required"])
            self.assertEqual(len(self.orch._node_cancel_events), len(self.orch.nodes))

    def test_delayed_camera_fault_preserves_replacement_follow_lease(self):
        self.assertTrue(self.submit("跟着我")["ok"])
        old_token = self.orch.cleanup.get_lease_token("following")
        event_ready = threading.Event()
        publish_event = threading.Event()
        emitted = self.hal._emit

        def delay_fault(*args, **kwargs):
            if args[2] == "FRONT_CAM_OFFLINE":
                event_ready.set()
                self.assertTrue(publish_event.wait(4))
            return emitted(*args, **kwargs)

        with patch.object(self.hal, "_emit", side_effect=delay_fault):
            worker = threading.Thread(target=self.hal.patch_hardware, args=({"front_cam_ok": False},))
            worker.start()
            try:
                self.assertTrue(event_ready.wait(4))
                self.assertFalse(self.hal.is_moving())
                self.hal.patch_hardware({"front_cam_ok": True})
                self.assertTrue(self.submit("跟着我")["ok"])
                replacement_token = self.orch.cleanup.get_lease_token("following")
                self.assertIsNotNone(replacement_token)
                self.assertNotEqual(replacement_token, old_token)
            finally:
                publish_event.set()
                worker.join(timeout=4)
            self.assertFalse(worker.is_alive())
        self.assertEqual(self.orch.cleanup.get_lease_token("following"), replacement_token)
        self.assertEqual(self.bb.get_task_state(), "FOLLOWING_USER")
        self.assertTrue(self.hal.is_moving())

        self.hal.inject_fault("front_cam_offline")
        self.assertIsNone(self.orch.cleanup.get_lease_token("following"))
        self.assertFalse(self.hal.is_moving())

    def test_fitness_edit_between_dispatch_and_hal_start_is_adopted(self):
        before_start = threading.Event()
        start_run = threading.Event()
        start = self.hal.fitness_start

        def wait_before_start(**kwargs):
            before_start.set()
            self.assertTrue(start_run.wait(4))
            return start(**kwargs)

        with patch.object(self.hal, "fitness_start", side_effect=wait_before_start):
            try:
                self.submit("帮我数12个俯卧撑", asynchronous=True, wait_ack_timeout=0)
                self.assertTrue(before_start.wait(4))
                epoch = self.orch.epoch_id
                modified = self.submit("改成4个", asynchronous=True)
                self.assertTrue(modified["ok"], modified)
                self.assertEqual(modified["hot_scheduled"], ["fitness_counter.target_count=4"])
            finally:
                start_run.set()
            final = self.orch.wait_until_idle(expected_epoch=epoch, timeout=4)
        fitness = next(node for node in final["nodes"] if node["tool"] == "fitness_counter")
        self.assertEqual(fitness["result"]["count"], 4)
        self.assertEqual(fitness["result"]["target_count"], 4)

    def test_lighting_rooms_are_scoped_to_each_switch_clause(self):
        utterance = "打开卧室的灯，然后去书房"
        devices = self.hal.list_iot_devices()
        _, tasks, rejected, _, _ = self.orch.planner.offline_fallback_plan(
            utterance, devices, self.hal.get_hardware_snapshot().to_dict(),
        )
        self.assertFalse(rejected)
        self.assertEqual(
            [task["args"] for task in tasks if task["tool"] == "iot_set_device"],
            [{"did": "light_bedroom_01", "power": "on"}],
        )
        self.assertTrue(any(task["tool"] == "navigate_to_room" for task in tasks))
        self.assertFalse(SafetyKernel.check_iot_room_alignment("light_study_01", devices, utterance)[0])

        mixed = "打开卧室的灯，然后关闭书房的灯"
        _, tasks, _, _, _ = self.orch.planner.offline_fallback_plan(
            mixed, devices, self.hal.get_hardware_snapshot().to_dict(),
        )
        self.assertEqual(
            {task["args"]["did"]: task["args"]["power"] for task in tasks if task["tool"] == "iot_set_device"},
            {"light_bedroom_01": "on", "light_study_01": "off"},
        )

    def test_movie_trigger_does_not_change_the_authorized_light_direction(self):
        utterance = "每次开始播放电影时自动关闭客厅灯"
        result = self.submit(utterance)
        grant_node = next(node for node in result["final"]["nodes"] if node["tool"] == "autonomy_grant_manage")
        self.assertEqual(grant_node["status"], "DONE", grant_node)
        parsed = self.graph.parse_autonomy_constraints(utterance, allowed_tools=["iot_set_device"], room_scope="客厅")
        self.assertEqual(parsed["allowed_actions"], ["off"])
        self.assertEqual(parsed["trigger_condition"], "movie_start")
        for direction, expected in (("off", True), ("on", False)):
            allowed, _ = PlanCompiler.check_proactive_act_authorization(
                [{"tool": "iot_set_device", "args": {"did": "light_living_01", "power": direction}}],
                self.graph, self.hal.list_iot_devices(), room_name="客厅", owner_principal_id="resident",
                context={"hw_snap": {"actuators": {"media_state": "playing"}}},
            )
            self.assertEqual(allowed, expected)


class Round17SessionMemoryAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = WorldGraphStore(Path(directory.name) / "memory.db")
        self.addCleanup(self.store.close)
        hw_bb = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, hw_bb)
        self.hub = SimpleNamespace(bb=self.board, wg=self.store, instance_id="offline")
        self.session = EmbodiedDuplexSession(
            SimpleNamespace(closed=False),
            SimpleNamespace(cpu_exec=None, voiceprint=None, new_pvad_session=lambda: None),
            self.hub,
            asyncio.get_running_loop(),
            principal_id="resident",
            video_enabled=False,
        )
        self.session.close_upstream = AsyncMock()
        self.session.send_json = AsyncMock()
        self.hub.get_session_by_id = {self.session.session_id: self.session}.get
        self.orch = AsyncPreemptibleOrchestrator(
            MockRobotHAL(), self.store, self.board, hw_bb, None,
            admit_session_memory_write=lambda session_id, can_write: EmbodiedRuntimeHub._admit_session_memory_write(
                self.hub, session_id, can_write,
            ),
        )
        self.addCleanup(self.orch.shutdown)

    def make_object_memory_node(self):
        session_generation = self.session.session_reset_gen
        runtime_generation = self.board.get_reset_generation()
        return self.orch._make_dag_node(
            {
                "tool": "memory_upsert",
                "args": {"domain": "object", "entity": "蓝色钥匙", "value": "书房"},
            },
            0,
            self.orch.epoch_id,
            caller_role="user",
            caller_principal_id="resident",
            origin_session_id=self.session.session_id,
            abort_check=lambda: self.session._session_dispatch_stale(runtime_generation, session_generation),
        )

    def start_session_reset(self):
        generation, tasks = self.session.begin_session_reset()
        return asyncio.create_task(self.session.finish_session_reset(
            self.board.get_reset_generation(), 1, expected_sgen=generation, captured_tasks=tasks,
        ))

    async def test_object_write_waiting_for_sqlite_aborts_after_session_reset(self):
        write_attempted = threading.Event()
        original_begin = self.store._begin_tx_if_needed_locked

        def begin_write():
            write_attempted.set()
            return original_begin()

        node = self.make_object_memory_node()
        blocker = sqlite3.connect(self.store.db_path)
        self.addCleanup(blocker.close)
        blocker.execute("BEGIN IMMEDIATE")
        with patch.object(self.store, "_begin_tx_if_needed_locked", side_effect=begin_write):
            write = asyncio.create_task(asyncio.to_thread(self.orch._execute_node_work, node))
            try:
                self.assertTrue(await asyncio.to_thread(write_attempted.wait, 2.0))
                await asyncio.wait_for(self.start_session_reset(), 2.0)
                self.assertEqual(self.session.send_json.await_args.args[0]["type"], "reset_ack")
                self.assertFalse(write.done())
            finally:
                blocker.rollback()
            self.assertEqual((await asyncio.wait_for(write, 2.0))["aborted"], "session_reset")
        self.assertEqual(self.store.list_object_locations(), [])

    async def test_session_reset_drains_an_admitted_object_write_before_acknowledging(self):
        commit_started = threading.Event()
        release_commit = threading.Event()
        original_commit = self.store._commit_if_not_batched_locked

        def commit_write():
            commit_started.set()
            if not release_commit.wait(3.0):
                raise AssertionError("test did not release the commit")
            return original_commit()

        node = self.make_object_memory_node()
        with patch.object(self.store, "_commit_if_not_batched_locked", side_effect=commit_write):
            write = asyncio.create_task(asyncio.to_thread(self.orch._execute_node_work, node))
            reset = None
            try:
                self.assertTrue(await asyncio.to_thread(commit_started.wait, 2.0))
                reset = self.start_session_reset()
                with self.assertRaises(asyncio.TimeoutError):
                    await asyncio.wait_for(asyncio.shield(reset), 0.1)
                self.session.send_json.assert_not_awaited()
            finally:
                release_commit.set()
            self.assertTrue((await asyncio.wait_for(write, 2.0))["ok"])
            await asyncio.wait_for(reset, 2.0)
        self.assertEqual(self.session.send_json.await_args.args[0]["type"], "reset_ack")
        self.assertEqual(self.store.list_object_locations()[0]["room_name"], "书房")


class Round17PersistentMemoryTests(unittest.TestCase):
    def test_delayed_dialogue_pet_patch_preserves_a_newer_explicit_care_rule(self):
        with WorldGraphStore(":memory:") as store:
            store.enqueue_memory_event(
                "dialogue_turn",
                {"role": "user", "text": "豆豆是我的橘猫，爱吃鸡肉", "caller_role": "user", "caller_principal_id": "resident"},
                ts=time.time() - 60.0,
            )
            self.assertTrue(store.upsert_pet("豆豆", care_rules={"food": "鱼"})["ok"])
            processor = AsyncMemoryProcessor(store, use_llm=False)
            self.assertEqual(processor.process_pending_batch()["processed"], 1)
            self.assertEqual(store.get_pet("豆豆")["care_rules"], {"food": "鱼"})

    def test_sighting_does_not_advance_the_pet_profile_event_timestamp(self):
        with WorldGraphStore(":memory:") as store:
            now = time.time()
            self.assertTrue(store.upsert_pet("豆豆", care_rules={"food": "鸡肉"}, event_ts=now - 60)["ok"])
            self.assertTrue(store.record_pet_sighting("豆豆", "客厅", ts=now)["ok"])
            self.assertTrue(store.upsert_pet("豆豆", care_rules={"food": "鱼"}, event_ts=now - 30)["ok"])
            self.assertEqual(store.get_pet("豆豆")["care_rules"], {"food": "鱼"})

    def test_daily_reminder_survives_its_first_delivery(self):
        with WorldGraphStore(":memory:") as store:
            hw_bb = HardwareStateBlackboard()
            board = WorldBlackboard(store, hw_bb)
            hal = MockRobotHAL()
            orch = AsyncPreemptibleOrchestrator(hal, store, board, hw_bb, None)
            try:
                utterance = "每天早上八点提醒我喝水"
                _, tasks, _, _, _ = orch.planner.offline_fallback_plan(utterance, [], {})
                raw = next(task for task in tasks if task["tool"] == "reminder_manage")
                node = orch._make_dag_node(
                    raw, 0, orch.epoch_id, utterance=utterance,
                    caller_role="user", caller_principal_id="resident",
                )
                item = orch._execute_node_work(node)["reminder"]
                self.assertEqual(item["repeat_rule"], "daily")
                first_due = item["due_at"]
                self.assertEqual(datetime.fromtimestamp(first_due).hour, 8)
                self.assertEqual(store.claim_due_reminders(first_due)[0]["id"], item["id"])
                [next_occurrence] = store.list_reminders()
                self.assertGreater(next_occurrence["due_at"], first_due)
                self.assertEqual(store.claim_due_reminders(first_due + 60), [])
            finally:
                orch.shutdown()

    def test_reminder_subject_does_not_create_recurrence(self):
        self.assertEqual(reminder_repeat_rule("8点提醒我阅读每日新闻"), "")
        self.assertEqual(reminder_repeat_rule("提醒我每天早上8点喝水"), "daily")
        self.assertEqual(reminder_repeat_rule("每周日8点提醒我喝水"), "unsupported")

    def test_grant_scope_migration_preserves_aliases_and_stable_ids(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.db"
            with sqlite3.connect(path) as conn:
                conn.executescript("""
                    CREATE TABLE autonomy_grants (
                        grant_id TEXT PRIMARY KEY, scope_key TEXT UNIQUE NOT NULL, description TEXT NOT NULL,
                        allowed_tools_json TEXT DEFAULT '[]', room_scope TEXT DEFAULT '', person_id TEXT DEFAULT '',
                        autonomy_tier INTEGER NOT NULL DEFAULT 1, enabled INTEGER NOT NULL DEFAULT 1,
                        source TEXT NOT NULL DEFAULT 'user_explicit', created_at REAL NOT NULL, updated_at REAL NOT NULL
                    );
                    INSERT INTO autonomy_grants VALUES (
                        'prior_id', 'night_light', '原有授权', '["iot_set_device"]', '客厅',
                        'alice_face', 2, 1, 'user_explicit', 1.0, 2.0
                    );
                """)
            with WorldGraphStore(path) as store:
                store.upsert_person(
                    "Alice", embedding=[1.0] * 8, person_id="alice_face",
                    caller_role="user", caller_principal_id="alice",
                )
                self.assertTrue(store.upsert_autonomy_grant(
                    "night_light", "更新后的授权", allowed_tools=["iot_set_device"], room_scope="客厅",
                    person_id="alice_face", caller_role="user", caller_principal_id="alice",
                )["ok"])
                self.assertTrue(store.upsert_autonomy_grant(
                    "night_light", "Bob 的授权", allowed_tools=["iot_set_device"], room_scope="客厅",
                    caller_role="user", caller_principal_id="bob",
                )["ok"])
                [alice] = store.list_autonomy_grants(caller_role="user", caller_principal_id="alice")
                [bob] = store.list_autonomy_grants(caller_role="user", caller_principal_id="bob")
                self.assertEqual(alice["grant_id"], "prior_id")
                self.assertEqual(alice["description"], "更新后的授权")
                self.assertEqual(alice["scope_key"], bob["scope_key"])
                self.assertNotEqual(alice["grant_id"], bob["grant_id"])
                self.assertFalse(store.delete_autonomy_grant("night_light"))
                self.assertFalse(store.delete_autonomy_grant(
                    "night_light", grant_id=alice["grant_id"], caller_role="user", caller_principal_id="bob",
                ))
                self.assertTrue(store.delete_autonomy_grant("night_light", grant_id=bob["grant_id"]))
                self.assertTrue(store.delete_autonomy_grant("night_light"))
                self.assertEqual(store.list_autonomy_grants(), [])


class TestRound17ServiceLifecycle(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name)
        self.engine = _StubEngine()
        local_settings = {
            "EMBODIED_ASYNC_MEMORY_DAEMON": "0",
            "EMBODIED_API_TOKEN": "local-user",
            "EMBODIED_ADMIN_TOKEN": "local-admin",
            "EMBODIED_COOKIE_SECRET": "local-test-signing",
            "CLOUD_OMNI_API_KEY": "",
            "DEEPSEEK_API_KEY": "",
        }
        with patch.dict(os.environ, local_settings):
            self.hub = server.EmbodiedRuntimeHub(
                hal=MockRobotHAL(speed_scale=0.02),
                db_path=path / "memory.sqlite",
                auth_store_path=path / "local-auth.json",
            )
        self.hub.async_proactive.start = Mock()
        self.app = server.create_embodied_app(self.engine, self.hub)
        self.client = TestClient(TestServer(self.app))
        self.addAsyncCleanup(self.client.close)
        await self.client.start_server()
        self.origin = {"Origin": str(self.client.make_url("/").origin())}
        self.admin_header = {"X-Admin-Token": self.hub.auth.admin_token}
        self.user_header = {"X-API-Token": self.hub.auth.api_token}

    async def _admin_cookie(self) -> dict[str, str]:
        response = await self.client.post(
            "/api/auth/login", json={"token": self.hub.auth.admin_token}, headers=self.origin,
        )
        self.assertEqual(response.status, 200)
        return {self.hub.auth.COOKIE_NAME: response.cookies[self.hub.auth.COOKIE_NAME].value}

    async def _logout(self, cookie: dict[str, str]) -> None:
        response = await self.client.post("/api/auth/logout", headers=self.origin, cookies=cookie)
        self.assertEqual(response.status, 200)

    def _pause_worker(self, operation):
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def paused(*args, **kwargs):
            if threading.current_thread() is threading.main_thread():
                raise AssertionError("blocking operation ran on the event loop")
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release the worker")
            return operation(*args, **kwargs)

        return paused, entered, release

    async def test_health_is_available_during_state_activity_lock_wait(self):
        original = self.hub.orch.has_active_tasks
        session = object.__new__(server.EmbodiedDuplexSession)
        session.hub = self.hub
        session.engine = self.engine
        session.loop = asyncio.get_running_loop()
        session.closed = False
        session.video_enabled = False
        session._last_pushed_sig = ""
        session._push_robot_state = AsyncMock()
        lock_acquired = asyncio.Event()
        activity_started = asyncio.Event()
        unlock = threading.Event()

        def hold_state_lock():
            with self.hub.orch._state_lock:
                session.loop.call_soon_threadsafe(lock_acquired.set)
                unlock.wait(timeout=5)

        def read_activity():
            self.assertIsNot(threading.current_thread(), threading.main_thread())
            session.loop.call_soon_threadsafe(activity_started.set)
            return original()

        holder = asyncio.create_task(asyncio.to_thread(hold_state_lock))
        push = None
        try:
            await asyncio.wait_for(lock_acquired.wait(), timeout=1)
            with patch.object(self.hub.orch, "has_active_tasks", side_effect=read_activity):
                push = asyncio.create_task(session._state_push_loop())
                await asyncio.wait_for(activity_started.wait(), timeout=1)
                response = await asyncio.wait_for(self.client.get("/health"), timeout=1)
                self.assertEqual(response.status, 200)
        finally:
            unlock.set()
            await holder
            if push is not None:
                push.cancel()
                await asyncio.gather(push, return_exceptions=True)

    async def test_logout_during_deletion_receipt_omits_person_directory(self):
        cookie = await self._admin_cookie()
        person = self.hub.wg.upsert_person("Local enrollment", embedding=[1.0, 0.0])
        self.hub.wg.upsert_person("Another local enrollment", embedding=[0.0, 1.0])
        paused, entered, release = self._pause_worker(self.hub.wg.list_persons)
        with patch.object(self.hub.wg, "list_persons", side_effect=paused):
            deletion = asyncio.create_task(self.client.delete(
                f"/api/persons/{person['person_id']}", cookies=cookie, headers=self.origin,
            ))
            try:
                await asyncio.wait_for(entered.wait(), timeout=1)
                await self._logout(cookie)
            finally:
                release.set()
            response = await asyncio.wait_for(deletion, timeout=2)
            self.assertEqual(response.status, 200)
            self.assertEqual(await response.json(), {
                "ok": True, "committed": True, "authentication_expired": True,
            })
        remaining = {entry["display_name"] for entry in self.hub.wg.list_persons()}
        self.assertEqual(remaining, {"Another local enrollment"})

    async def test_logout_during_manual_pulse_discards_deliberation(self):
        cookie = await self._admin_cookie()
        decision = ProactiveDecision(
            decision="SPEAK", utterance="Would you like a lighting update?", topic_key="local-lighting",
            pending_proposal={"goal_text": "Check the kitchen light status"},
        )
        paused, entered, release = self._pause_worker(lambda *_args, **_kw: (decision, {}))
        with patch.object(self.hub.proactive.agent, "deliberate", side_effect=paused):
            pulse = asyncio.create_task(self.client.post(
                "/api/proactive/pulse", json={"summary": "Kitchen lighting status"},
                cookies=cookie, headers=self.origin,
            ))
            try:
                await asyncio.wait_for(entered.wait(), timeout=1)
                await self._logout(cookie)
            finally:
                release.set()
            response = await asyncio.wait_for(pulse, timeout=2)
            self.assertEqual(response.status, 401)
            self.assertEqual((await response.json())["error"], "authentication_expired")
        self.assertIsNone(self.hub.bb.get_pending_proposal())
        self.assertEqual(self.hub.bb.snapshot()["proactive_events"], [])
        self.assertEqual(self.hub.wg.list_recent_proactive_logs(), [])

    async def test_shutdown_during_manual_deliberation_does_not_enqueue_a_note(self):
        decision = ProactiveDecision(decision="NOTE_ONLY", note_summary="Room appears lit.")
        paused, entered, release = self._pause_worker(lambda *_args, **_kw: (decision, {}))
        with (
            patch.object(self.hub.proactive.agent, "deliberate", side_effect=paused),
            patch.object(self.hub.wg, "enqueue_memory_event") as enqueue,
        ):
            pulse = asyncio.create_task(self.client.post(
                "/api/proactive/pulse", json={"summary": "Kitchen lighting status"},
                headers=self.admin_header,
            ))
            try:
                await asyncio.wait_for(entered.wait(), timeout=1)
                with patch.object(self.hub, "_runtime_stopping", True, create=True):
                    release.set()
                    response = await asyncio.wait_for(pulse, timeout=2)
                    self.assertEqual(response.status, 503)
                    self.assertEqual((await response.json())["error"], "server_shutting_down")
            finally:
                release.set()
            enqueue.assert_not_called()

    async def test_logout_during_proactive_publication_releases_staged_proposal(self):
        cookie = await self._admin_cookie()
        decision = ProactiveDecision(
            decision="SPEAK", utterance="Would you like a status check?", topic_key="local-status",
            pending_proposal={"goal_text": "Check kitchen lighting"},
        )
        paused, entered, release = self._pause_worker(self.hub.bb.emit_proactive)
        with (
            patch.object(self.hub.proactive.agent, "deliberate", return_value=(decision, {})),
            patch.object(self.hub.bb, "emit_proactive", side_effect=paused),
        ):
            pulse = asyncio.create_task(self.client.post(
                "/api/proactive/pulse", json={"summary": "Kitchen lighting status"},
                cookies=cookie, headers=self.origin,
            ))
            try:
                await asyncio.wait_for(entered.wait(), timeout=1)
                self.assertIsNotNone(self.hub.bb.get_pending_proposal())
                await self._logout(cookie)
            finally:
                release.set()
            response = await asyncio.wait_for(pulse, timeout=2)
            self.assertEqual(response.status, 401)
            self.assertEqual((await response.json())["error"], "authentication_expired")
        self.assertIsNone(self.hub.bb.get_pending_proposal())
        self.assertEqual(self.hub.bb.snapshot()["proactive_events"], [])

    async def test_deferred_proactive_decision_drops_after_logout(self):
        cookie = await self._admin_cookie()
        decision = ProactiveDecision(
            decision="SPEAK", utterance="The latest status is ready.", topic_key="queued-local-status",
        )
        with patch.object(self.hub.proactive.agent, "deliberate", return_value=(decision, {})):
            response = await self.client.post(
                "/api/proactive/pulse", json={"summary": "Wait for a pause", "in_speech": True},
                cookies=cookie, headers=self.origin,
            )
            self.assertEqual(response.status, 200)
            self.assertEqual((await response.json())["result"]["action"], "DEFERRED")
        await self._logout(cookie)
        dropped = await asyncio.to_thread(self.hub.proactive.shell.flush_deferred)
        self.assertEqual([item["action"] for item in dropped], ["DROPPED_AUTHORIZATION"])
        self.assertEqual(self.hub.bb.snapshot()["proactive_events"], [])

    async def test_shared_reset_holds_normal_http_admission_until_cleanup(self):
        paused, entered, release = self._pause_worker(self.hub.async_proactive.reset)
        with patch.object(self.hub.async_proactive, "reset", side_effect=paused):
            reset = asyncio.create_task(self.client.post(
                "/api/reset", headers=self.admin_header, json={"scope": "shared"},
            ))
            try:
                await asyncio.wait_for(entered.wait(), timeout=1)
                with patch.object(self.engine, "classify_gate_5state", wraps=self.engine.classify_gate_5state) as classify:
                    response = await self.client.post(
                        "/api/utterance", headers=self.user_header, json={"text": "查询机器人状态"},
                    )
                    self.assertEqual(response.status, 503)
                    self.assertEqual((await response.json())["error"], "reset_in_progress")
                    classify.assert_not_called()
                state = await self.client.get("/api/state", headers=self.user_header)
                self.assertEqual(state.status, 503)
            finally:
                release.set()
            result = await asyncio.wait_for(reset, timeout=2)
            self.assertEqual(result.status, 200)
        response = await self.client.get("/api/state", headers=self.user_header)
        self.assertEqual(response.status, 200)

    async def test_shutdown_quiesces_runtime_and_denies_delayed_http_dispatch(self):
        paused, entered, release = self._pause_worker(self.engine.classify_gate_5state)
        with (
            patch.object(self.engine, "classify_gate_5state", side_effect=paused),
            patch.object(self.hub.orch, "handle_utterance", wraps=self.hub.orch.handle_utterance) as dispatch,
        ):
            command = asyncio.create_task(self.client.post(
                "/api/utterance", headers=self.user_header, json={"text": "查询机器人状态"},
            ))
            try:
                await asyncio.wait_for(entered.wait(), timeout=1)
                await asyncio.wait_for(self.app.shutdown(), timeout=2)
                self.assertTrue(self.hub.orch._stop_flag)
            finally:
                release.set()
            response = await asyncio.wait_for(command, timeout=2)
            self.assertEqual(response.status, 503)
            self.assertEqual((await response.json())["error"], "server_shutting_down")
            dispatch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
