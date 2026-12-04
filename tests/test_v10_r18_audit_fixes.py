"""Round 18 P0/P1 audit regressions."""
from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from scripts import https_proxy_18428 as proxy

from embodied_skill_runtime import embodied_memory_mixin, mock_hal as mock_hal_module, visual_perception_v2
from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.async_proactive_agent import AsyncProactiveAgent
from embodied_skill_runtime.embodied_memory_mixin import MemoryInboxAdmissionError
from embodied_skill_runtime.intent_router import RouteDecision
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.proactive_agent import ProactiveController, ProactiveDecision
from embodied_skill_runtime.visual_perception_v2 import SessionVisualTrackerV2
from embodied_skill_runtime.voiceprint_fusion import AudioVisualIdentityFusion, VoiceprintEngine
from embodied_skill_runtime.world_memory import (
    HardwareStateBlackboard,
    ProactiveEvent,
    TaskFrame,
    WorldBlackboard,
    WorldGraphStore,
)
from server import smart_duplex_embodied_server as server
from server.smart_duplex_embodied_server import EmbodiedDuplexSession
from test_v10_r5_audit_fixes import _DummyEngine, _FakeWS
from test_v10_server_auth_ttl_and_loop import _StubEngine


class Round18LocalVoiceStopTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        loop = asyncio.get_running_loop()
        self.engine = _DummyEngine(loop)
        self.addCleanup(self.engine.shutdown)
        self.hal = MockRobotHAL(speed_scale=0.02)
        with patch.dict(os.environ, {"EMBODIED_ASYNC_MEMORY_DAEMON": "0"}):
            self.hub = server.EmbodiedRuntimeHub(
                hal=self.hal, db_path=Path(directory.name) / "memory.sqlite",
                auth_store_path=Path(directory.name) / "local-auth.json",
            )
        self.addCleanup(self.hub.shutdown)
        self.socket = _FakeWS()
        self.session = server.EmbodiedDuplexSession(
            self.socket, self.engine, self.hub, loop, principal_id="resident", principal_role="user",
        )
        self.session._pvad_step = lambda frame: float(np.max(np.abs(frame)) > 0.01)
        self.session.noise_floor._floor_dbfs = -55.0
        self.assertTrue(self.hal.start_follow()["ok"])
        self.hub.hw_bb.update_snapshot(self.hal.get_hardware_snapshot())

    def _voice_wave(self) -> np.ndarray:
        sample_times = np.arange(16 * server.base_srv.FRAME_SAMPLES) / server.IN_RATE
        return (0.25 * np.sin(2 * np.pi * 220 * sample_times)).astype(np.float32)

    async def _feed_separate_utterance_during_rearm(self) -> None:
        self.session._reject_conversational_burst()
        silence = bytes(server.base_srv.FRAME_BYTES)
        wave_bytes = (self._voice_wave() * 32768).astype("<i2").tobytes()
        await self.session.feed_pcm_bytes(silence * 8 + wave_bytes + silence * 13)
        self.assertTrue(self.session.rejected_until_silence)
        task = self.session._stop_only_task
        self.assertIsNotNone(task)
        await asyncio.wait_for(task, timeout=3)

    async def test_separate_stop_during_conversational_rearm_brakes_mock_motion(self):
        self.engine.transcribe_sv = Mock(return_value=("别动", ["NEUTRAL", "Speech"]))
        self.engine.predict_eou = Mock()
        self.session._set_voice_muted(True, mode="persistent")
        stop_token = self.hal.get_chassis_stop_token()
        await self._feed_separate_utterance_during_rearm()
        self.assertFalse(self.hal.is_moving())
        self.assertEqual(self.hal.get_chassis_stop_token(), stop_token + 1)
        self.assertTrue(self.session._is_voice_muted_now())
        self.engine.transcribe_sv.assert_called_once()
        self.engine.predict_eou.assert_not_called()

    async def test_rearm_safety_recognition_leaves_normal_utterances_unadmitted(self):
        self.engine.transcribe_sv = Mock(return_value=("客厅灯开了吗", ["NEUTRAL", "Speech"]))
        self.session._call_dispatch_from_5state = AsyncMock()
        stop_token = self.hal.get_chassis_stop_token()
        await self._feed_separate_utterance_during_rearm()
        self.assertTrue(self.hal.is_moving())
        self.assertEqual(self.hal.get_chassis_stop_token(), stop_token)
        self.session._call_dispatch_from_5state.assert_not_called()

    async def test_late_rejection_keeps_already_observed_quiet(self):
        self.session.silence_ms = server.base_srv.SILENCE_RESET_REJECT_MS
        self.session._reject_conversational_burst()
        self.assertFalse(self.session.rejected_until_silence)
        wave_bytes = (self._voice_wave() * 32768).astype("<i2").tobytes()
        await self.session.feed_pcm_bytes(wave_bytes)
        self.assertTrue(self.session.in_speech)

    async def test_unfinished_prefix_does_not_brake_even_if_asr_returns_a_stop(self):
        self.session.in_speech = True
        self.session.burst_epoch = 7
        self.session.burst_voiced_seq = 20
        did_stop = await self.session._try_local_emergency_stop(
            self._voice_wave(), "别动", ["NEUTRAL", "Speech"], ai_speaking=True, epoch=7,
            expected_gen_pair=self.session._current_gen_pair(), target_turn_id=0,
            snap_voiced_seq=19, is_prefix_probe=True,
        )
        self.assertFalse(did_stop)
        self.assertTrue(self.hal.is_moving())
        self.assertTrue(self.session.in_speech)

    async def test_narrow_stop_prefix_keeps_audio_for_the_end_of_phrase_check(self):
        self.session.in_speech = True
        self.session.burst_epoch = 7
        self.session.burst_voiced_seq = 20
        self.engine.transcribe_sv = Mock(return_value=("别动", ["NEUTRAL", "Speech"]))
        self.session._scoped_gate_task_state = AsyncMock()
        await self.session._evaluate_and_route(
            self._voice_wave(), is_prefix_probe=True, ai_speaking=True, epoch=7, delta_t_s=0.0,
            snap_voiced_seq=20,
        )
        self.assertTrue(self.session.in_speech)
        self.assertFalse(self.session.rejected_until_silence)
        self.assertTrue(self.hal.is_moving())
        self.session._scoped_gate_task_state.assert_not_awaited()

    async def test_end_of_phrase_revalidates_continuation_at_brake_admission(self):
        self.session.in_speech = True
        self.session.burst_epoch = 7
        self.session.burst_voiced_seq = 20
        stop_token = self.hal.get_chassis_stop_token()

        async def continue_before_admission(*args, **kwargs):
            self.session.burst_voiced_seq += 1
            self.assertTrue(kwargs["abort_check"]())
            return {"ok": False, "dropped": "reflex_admission_aborted"}

        with patch.object(server, "_run_emergency_brake", side_effect=continue_before_admission) as brake:
            await self.session._try_local_emergency_stop(
                self._voice_wave(), "别动", ["NEUTRAL", "Speech"], ai_speaking=False, epoch=7,
                expected_gen_pair=self.session._current_gen_pair(), target_turn_id=0,
                snap_voiced_seq=20, reset_burst_on_commit=True,
            )
        brake.assert_awaited_once()
        self.assertEqual(self.hal.get_chassis_stop_token(), stop_token)
        self.assertTrue(self.session.in_speech)


class Round18StreamFallbackTests(unittest.TestCase):
    def test_stream_fallback_settles_all_queued_proactive_receipts(self):
        store = WorldGraphStore(":memory:")
        self.addCleanup(store.close)
        hardware = HardwareStateBlackboard()
        board = WorldBlackboard(store, hardware)
        hal = MockRobotHAL(speed_scale=0.02)
        terminal = Mock()

        class TruncatedPlanner:
            configured = True

            def chat_stream_lines(_self, _messages, *, on_line, **_kwargs):
                on_line(json.dumps({"type": "task", "id": "planned", "tool": "navigate_to_room", "args": {"room_name": "卧室"}}))
                batch = orch.execute_proactive_tasks(
                    "Read hardware information",
                    [
                        {"id": "first", "tool": "query_hardware_state", "args": {}},
                        {"id": "second", "tool": "query_hardware_state", "args": {}, "depends_on": ["first"]},
                    ],
                    proactive_auth={"read_only_safe": True, "on_terminal_receipt": terminal},
                    caller_role="user", caller_principal_id="resident",
                )
                self.assertTrue(batch["spliced"], batch)
                self.assertEqual(len(orch._pa_batches), 1)
                return "", {"ok": False, "mid_stream_abort": True}

        # Keep the scheduler parked so the planner interruption reaches both pending nodes.
        with patch.object(AsyncPreemptibleOrchestrator, "_scheduler_loop", return_value=None):
            orch = AsyncPreemptibleOrchestrator(hal, store, board, hardware, TruncatedPlanner())
        self.addCleanup(orch.shutdown)
        result = orch.handle_utterance(
            "去卧室", async_mode=False, wait_timeout=0.05,
            caller_role="user", caller_principal_id="resident",
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(orch._pa_batches, {})
        terminal.assert_called_once()
        self.assertFalse(terminal.call_args.args[0])
        self.assertIn("first:CANCELLED", terminal.call_args.args[1])
        self.assertIn("second:CANCELLED", terminal.call_args.args[1])


class Round18ReminderCancellationTests(unittest.TestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        hardware = HardwareStateBlackboard()
        board = WorldBlackboard(self.store, hardware)
        self.orch = AsyncPreemptibleOrchestrator(
            MockRobotHAL(speed_scale=0.02), self.store, board, hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def _add(self, name, owner="resident"):
        res = self.store.add_reminder(name, time_text="5分钟后", caller_role="user", caller_principal_id=owner)
        self.assertTrue(res["ok"], res)
        return res["id"]

    def _cancel(self, utterance):
        result = self.orch.handle_utterance(
            utterance, async_mode=False, wait_timeout=3, caller_role="user", caller_principal_id="resident",
        )
        nodes = result["final"]["nodes"]
        self.assertEqual(len(nodes), 1, result)
        return nodes[0]["result"]

    def test_named_offline_cancellation_removes_only_the_callers_match(self):
        own = self._add("5分钟后提醒我喝水")
        foreign = self._add("喝水", owner="other-resident")
        unrelated = self._add("吃饭")
        result = self._cancel("把喝水的提醒取消")
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["removed"], 1)
        self.assertEqual({entry["id"] for entry in self.store.list_reminders()}, {foreign, unrelated})
        self.assertNotIn(own, {entry["id"] for entry in self.store.list_reminders()})

    def test_ambiguous_named_cancellation_preserves_both_matches(self):
        first = self._add("早上提醒我喝水")
        second = self._add("下午提醒我喝水")
        result = self._cancel("取消喝水提醒")
        self.assertTrue(result["needs_clarification"], result)
        self.assertEqual({entry["id"] for entry in self.store.list_reminders()}, {first, second})

    def test_explicit_bulk_reminder_cancellation_stays_within_owner_scope(self):
        self._add("喝水")
        self._add("吃饭")
        other = self._add("喝水", owner="other-resident")
        result = self._cancel("取消所有提醒")
        self.assertEqual(result["removed"], 2, result)
        self.assertEqual([entry["id"] for entry in self.store.list_reminders()], [other])

    def test_title_cancellation_treats_normal_punctuation_literally(self):
        marked = self._add("Plan_1")
        similar = self._add("PlanA1")
        result = self.store.cancel_reminder(title="plan_1", caller_role="user", caller_principal_id="resident")
        self.assertEqual(result["removed_ids"], [marked])
        self.assertEqual([entry["id"] for entry in self.store.list_reminders()], [similar])


class Round18VisualEvidenceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.scope = {"caller_role": "user", "caller_principal_id": "resident"}
        self.resident_face = [1.0] + [0.0] * 511
        self.resident = self.store.upsert_person("Resident", self.resident_face, **self.scope)

    @staticmethod
    def face(x, embedding, mouth=0.04):
        return {
            "bbox": [x, 10, x + 65, 75], "face_px": 65, "vis_tier": "HIGH",
            "pose": "正视", "yaw_deg": 0.0, "pitch_deg": 0.0,
            "inner_mar": mouth, "outer_mar": mouth + 0.03,
            "embedding": embedding + [0.0] * (512 - len(embedding)),
        }

    @staticmethod
    def push(tracker, ts, faces, *, truncated=False, frame=""):
        tracker.push_frame(ts, frame, {
            "img_w": 400, "n_faces": len(faces) + int(truncated),
            "truncated": truncated, "faces": faces,
        })

    def session(self):
        session = EmbodiedDuplexSession.__new__(EmbodiedDuplexSession)
        session.hub = SimpleNamespace(
            bb=SimpleNamespace(get_reset_generation=lambda: 0), wg=self.store, instance_id="test",
        )
        session.video_enabled = True
        session.principal_role = "user"
        session.principal_id = "resident"
        session._last_vis_full = {}
        session.visual_tracker = SessionVisualTrackerV2(wg=self.store)
        session.visual_tracker.set_auth_scope(session.principal_role, session.principal_id)
        session.av_fusion = AudioVisualIdentityFusion(
            wg=self.store, vp_engine=VoiceprintEngine(embed_fn=lambda _pcm, _rate: [1.0] + [0.0] * 191),
        )
        return session

    def test_voiceprint_admission_uses_detection_completeness(self):
        pcm = np.full(27200, 0.12, dtype=np.float32)
        embeddings = (
            self.resident_face, [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0],
        )

        def fusion_result(truncated):
            session = self.session()
            for index in range(12):
                faces = [
                    self.face(95 * subject, emb, 0.20 if subject == 0 and index % 2 else 0.04)
                    for subject, emb in enumerate(embeddings)
                ]
                self.push(session.visual_tracker, 100.0 + index * 0.15, faces, truncated=truncated)
            result = session._speech_visual_summary(
                pcm, hf_ratio=0.02, eff_rms_dbfs=-18.0, snr_db=20.0,
                speech_start_mono=100.0, speech_end_mono=101.65, pcm_start_mono=100.0,
            )
            self.assertEqual(result["active_speaker"]["person_id"], self.resident["person_id"])
            return session.av_fusion, result["_pending_fusion_writes"]

        _, incomplete = fusion_result(truncated=True)
        self.assertEqual(incomplete, [])
        fusion, complete = fusion_result(truncated=False)
        self.assertTrue(complete)
        self.assertEqual(fusion.commit_fusion_writes(complete, **self.scope), 1)
        self.assertEqual(self.store.get_person_acoustic_profile(self.resident["person_id"])["voice_centroid_count"], 1)

    def test_shared_summary_and_lip_timeline_keep_distinct_speaker_ids(self):
        tracker = self.session().visual_tracker
        self.push(tracker, 100.0, [
            self.face(10, self.resident_face), self.face(280, [0.0, 1.0, 0.0, 0.0]),
        ])
        prior = tracker.get_summary(now_mono=100.0)
        previous_ids = [p["track_id"] for p in prior["people"]]
        for index in range(12):
            self.push(tracker, 103.0 + index * 0.15, [
                self.face(10, self.resident_face, 0.19 if index < 5 and index % 2 else 0.04),
                self.face(280, [0.86, 0.51, 0.0, 0.0], 0.17 if index >= 7 and index % 2 else 0.04),
            ])
        combined = tracker.get_summary(start_mono=103.0, end_mono=104.65, include_lip_timeline=True)
        self.assertEqual([p["track_id"] for p in combined["people"]], previous_ids)
        timeline = combined["_lip_timeline"]
        early = {tid for frame in timeline if frame["ts"] < 103.7 for tid in frame["active_ids"]}
        late = {tid for frame in timeline if frame["ts"] > 104.0 for tid in frame["active_ids"]}
        self.assertEqual(early, {previous_ids[0]})
        self.assertEqual(late, {previous_ids[1]})

    def test_live_presence_tracks_latest_people_while_speech_keeps_its_window(self):
        session = self.session()
        tracker = session.visual_tracker
        resident_id = self.resident["person_id"]
        self.push(tracker, 100.0, [self.face(10, self.resident_face)])
        with patch.object(visual_perception_v2.time, "monotonic", return_value=100.0):
            initial = session._live_vision_presence()
            self.assertEqual(initial["visual_present"], [resident_id])
            self.assertTrue(initial["observation_is_current"]())

        self.push(tracker, 100.2, [self.face(12, self.resident_face)])
        with patch.object(visual_perception_v2.time, "monotonic", return_value=100.2):
            self.assertTrue(initial["observation_is_current"]())

        self.push(tracker, 100.4, [self.face(290, [0.0, 1.0, 0.0, 0.0])])
        with patch.object(visual_perception_v2.time, "monotonic", return_value=100.4):
            self.assertFalse(initial["observation_is_current"]())
            replacement = session._live_vision_presence()
            self.assertEqual(replacement["visual_present"], [])
            self.assertEqual(replacement["visible_people_count"], 1)

        self.push(tracker, 100.5, [])
        self.push(tracker, 100.7, [])
        with patch.object(visual_perception_v2.time, "monotonic", return_value=100.7):
            self.assertFalse(replacement["observation_is_current"]())
            empty = session._live_vision_presence()
            self.assertTrue(empty["cam_on"])
            self.assertEqual(empty["visual_present"], [])
            self.assertEqual(empty["visible_people_count"], 0)
        speech = tracker.get_summary(start_mono=100.0, end_mono=100.2)
        self.assertEqual(speech["people"][0]["person_id"], resident_id)

    def test_live_capture_expires_and_keyframe_stays_with_its_observation(self):
        session = self.session()
        tracker = session.visual_tracker
        self.push(tracker, 100.0, [self.face(10, self.resident_face)], frame="frame-history")
        self.push(tracker, 100.2, [self.face(12, self.resident_face)], frame="frame-current")
        with patch.object(visual_perception_v2.time, "monotonic", return_value=100.2), patch.object(
            visual_perception_v2, "annotate_som_keyframe", side_effect=lambda frame, *_args, **_kwargs: frame,
        ):
            observation = session._live_vision_presence()
            self.assertEqual(observation["latest_keyframe"], "frame-current")
            self.assertTrue(observation["observation_is_current"]())
        with patch.object(visual_perception_v2.time, "monotonic", return_value=102.8):
            self.assertFalse(observation["observation_is_current"]())
            expired = session._live_vision_presence()
            self.assertFalse(expired["cam_on"])
            self.assertEqual(expired["latest_keyframe"], "")

    async def test_queued_vision_status_is_fenced_by_latest_observation(self):
        session = self.session()
        session.ws = SimpleNamespace(closed=False, send_json=AsyncMock())
        session.ws_send_lock = asyncio.Lock()
        tracker = session.visual_tracker
        self.push(tracker, time.monotonic(), [self.face(10, self.resident_face)])
        first = tracker.get_summary()
        async with session.ws_send_lock:
            publication = asyncio.create_task(session.send_json(
                {"type": "vision_status", "people": first["people"]},
                expected_live_observation=first["_live_observation"],
            ))
            await asyncio.sleep(0)
            self.push(tracker, time.monotonic(), [])
        await publication
        session.ws.send_json.assert_not_awaited()

        latest = tracker.get_summary()
        await session.send_json(
            {"type": "vision_status", "people": latest["people"]},
            expected_live_observation=latest["_live_observation"],
        )
        session.ws.send_json.assert_awaited_once()
        self.assertEqual(session.ws.send_json.await_args.args[0]["people"], [])


class Round18MockHardwareTests(unittest.TestCase):
    def test_inflight_camera_operations_require_camera_health_at_completion(self):
        for method, args, sensor in (
            ("active_visual_inspect", ("看看现在的房间",), "front_cam_ok"),
            ("inspect_pet_here", ("客厅",), "front_cam_ok"),
            ("camera_capture", ("back",), "back_cam_ok"),
            ("face_recognition", (), "front_cam_ok"),
        ):
            with self.subTest(method=method):
                hal = MockRobotHAL(speed_scale=0.01)
                with patch.object(
                    mock_hal_module, "time",
                    SimpleNamespace(time=time.time, sleep=lambda _seconds: hal.patch_hardware({sensor: False})),
                ):
                    receipt = getattr(hal, method)(*args)
                self.assertFalse(receipt["ok"], receipt)
                self.assertIn("摄像头离线", receipt["error"])
                for evidence_field in ("camera_vlm_observation", "saved_path", "recognized"):
                    self.assertNotIn(evidence_field, receipt)


    def test_fitness_stop_for_an_old_run_leaves_the_current_run_intact(self):
        hal = MockRobotHAL(speed_scale=0.01)
        active = threading.Event()
        finish = threading.Event()
        result = {}

        def on_rep(*_):
            active.set()
            finish.wait(4)

        worker = threading.Thread(
            target=lambda: result.update(hal.fitness_start(target_count=1, on_rep=on_rep, run_id="current")),
        )
        worker.start()
        try:
            self.assertTrue(active.wait(4))
            token = hal.get_fitness_cancel_token()
            refused = hal.fitness_stop(epoch_id=hal.current_epoch(), run_id="previous")
            self.assertTrue(refused.get("stale_run_id"), refused)
            self.assertEqual(hal.get_fitness_cancel_token(), token)
        finally:
            finish.set()
            worker.join(timeout=4)
        self.assertFalse(worker.is_alive())
        self.assertTrue(result["ok"], result)


class Round18OrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(self.store, self.hardware)
        self.hal = MockRobotHAL(speed_scale=0.01)
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, self.store, self.board, self.hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def submit(self, text, *, asynchronous=False, **kwargs):
        return self.orch.handle_utterance(
            text, caller_role="user", caller_principal_id="resident", async_mode=asynchronous,
            wait_timeout=4, **kwargs,
        )

    def test_fault_stop_checks_current_safety_state_at_hal_commit(self):
        self.assertTrue(self.submit("自检一下")["ok"])
        epoch = self.orch.epoch_id
        stop_token = self.hal.get_chassis_stop_token()
        actual_stop = self.hal.stop_motion
        receipts = []

        def recover_before_commit(**kwargs):
            self.hal.inject_fault("clear_obstacle")
            self.assertTrue(self.hal.recover_safe_stop(epoch_id=epoch)["recovered"])
            receipt = actual_stop(**kwargs)
            receipts.append(receipt)
            return receipt

        with patch.object(self.hal, "stop_motion", side_effect=recover_before_commit):
            self.hal.inject_fault("safe_stop")
        self.assertEqual(len(receipts), 1)
        self.assertTrue(receipts[0].get("cancelled"), receipts)
        self.assertEqual(self.hal.get_chassis_stop_token(), stop_token)

    def test_delayed_fault_keeps_its_original_epoch(self):
        first = self.submit("自检一下")
        self.assertTrue(first["ok"], first)
        epoch_before_fault = self.orch.epoch_id
        stop_token = self.hal.get_chassis_stop_token()
        actual_emit = self.hal._emit

        def recover_before_notification(*args, **kwargs):
            if args[2] == "SAFE_STOP_TOF_NEAR_OBSTACLE":
                self.hal.inject_fault("clear_obstacle")
                self.assertTrue(self.submit("恢复急停")["ok"])
                self.assertGreater(self.orch.epoch_id, epoch_before_fault)
            return actual_emit(*args, **kwargs)

        with patch.object(self.hal, "_emit", side_effect=recover_before_notification):
            fault = self.hal.patch_hardware({"tof_front_m": 0.18})
        self.assertEqual(fault["events"][0]["epoch_id"], epoch_before_fault)
        self.assertEqual(self.hal.get_chassis_stop_token(), stop_token)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["nav_stack_state"], "NAVIGATION")

    def test_fault_settles_an_authorized_proactive_task_that_never_launched(self):
        grant = self.store.upsert_autonomy_grant(
            "projection_off", "可自动关闭投影仪", allowed_tools=["projector_control"],
            allowed_actions=["off"], caller_role="user", caller_principal_id="resident",
        )
        self.assertTrue(grant["ok"], grant)
        controller = ProactiveController(self.store, self.board, orch=self.orch)
        decision = ProactiveDecision(
            decision="ACT", action_goal="关闭投影仪", topic_key="projection",
            action_tasks=[{"id": "close", "tool": "projector_control", "args": {"power": "off"}}],
        )
        with self.orch._state_lock:
            admitted = controller.shell.handle_decision(
                decision, orch=self.orch, owner_principal_id="resident", owner_principal_role="user",
            )
            self.assertEqual(admitted.get("outcome"), "ADMITTED", admitted)
            self.hal.inject_fault("safe_stop")
            self.assertEqual(self.orch._pa_batches, {})
        logs = self.store.list_recent_proactive_logs(caller_role="user", caller_principal_id="resident")
        self.assertEqual(logs[0]["outcome"], "FAILED")

    def test_manual_relative_resume_requires_verified_origin_and_preserves_frame(self):
        for origin_room in ("书房", ""):
            with self.subTest(origin_room=origin_room):
                frame = TaskFrame(
                    frame_id=f"relative-{origin_room}", original_utterance="左转90度", pause_reason="USER_PAUSE",
                    origin_room=origin_room,
                    nodes=[{"id": "turn", "tool": "rotate_deg", "status": "PAUSED", "args": {"delta_deg": 90.0}}],
                    checkpoints={"_caller": {"role": "user", "principal_id": "resident"}},
                )
                self.assertIsNotNone(self.board.push_task_frame(frame))
                with patch.object(self.hal, "rotate_deg") as rotate:
                    result = self.submit("继续")
                    rotate.assert_not_called()
                self.assertEqual(result["mode"], "RESUME_BLOCKED", result)
                self.assertEqual(self.board.peek_resumable_frame().frame_id, frame.frame_id)
                self.assertEqual(self.board.peek_resumable_frame().status, "SUSPENDED")
                self.board.transition_frame_status(frame.frame_id, ("SUSPENDED",), "DROPPED")

    def test_recover_safe_stop_preserves_imu_fault_until_sensor_is_online(self):
        self.hal.patch_hardware({"imu_ok": False})
        response = self.submit("恢复急停")
        receipt = next(node for node in response["final"]["nodes"] if node["tool"] == "recover_motion_safe_stop")
        self.assertEqual(receipt["status"], "FAILED", receipt)
        self.assertIn("IMU", receipt["error"])
        mobility = self.hal.get_hardware_snapshot().mobility
        self.assertEqual(mobility["nav_stack_state"], "SAFE_STOP")
        self.assertEqual(mobility["last_fault_code"], "IMU_OFFLINE")

        self.hal.patch_hardware({"imu_ok": True})
        recovery = self.submit("恢复急停")
        receipt = next(node for node in recovery["final"]["nodes"] if node["tool"] == "recover_motion_safe_stop")
        self.assertTrue(receipt["result"]["recovered"], receipt)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["nav_stack_state"], "NAVIGATION")

    def test_offline_camera_plan_honors_independent_photo_and_recording_clauses(self):
        result = self.submit("用前摄拍张照，再用后摄录像十秒")
        nodes = result["final"]["nodes"]
        self.assertEqual([node["tool"] for node in nodes], ["camera_capture", "camera_record"])
        photo, recording = nodes
        self.assertEqual((photo["status"], photo["result"]["camera"]), ("DONE", "front"))
        self.assertEqual((recording["status"], recording["result"]["camera"]), ("DONE", "back"))
        self.assertEqual(recording["result"]["duration_s"], 10.0)
        self.assertEqual(recording["depends_on"], [photo["id"]])

    def test_offline_camera_plan_requires_a_current_recording_request(self):
        for text in ("请不要用后摄录像", "刚才录像了吗", "三分钟后提醒我再用后摄录像十秒"):
            with self.subTest(text=text), patch.object(self.hal, "camera_record", Mock()) as record:
                self.submit(text)
                record.assert_not_called()

    def test_offline_fitness_target_amendment_uses_chinese_numerals(self):
        before_start = threading.Event()
        allow_start = threading.Event()
        actual_start = self.hal.fitness_start

        def pause_admission(**kwargs):
            before_start.set()
            self.assertTrue(allow_start.wait(4))
            return actual_start(**kwargs)

        with patch.object(self.hal, "fitness_start", side_effect=pause_admission):
            try:
                initial = self.submit("帮我数12个俯卧撑", asynchronous=True, wait_ack_timeout=0)
                self.assertTrue(initial["ok"], initial)
                self.assertTrue(before_start.wait(4))
                epoch = self.orch.epoch_id
                changed = self.submit("改成十个", asynchronous=True)
                self.assertEqual(changed.get("hot_scheduled"), ["fitness_counter.target_count=10"], changed)
            finally:
                allow_start.set()
            final = self.orch.wait_until_idle(expected_epoch=epoch, timeout=4)
        result = next(node["result"] for node in final["nodes"] if node["tool"] == "fitness_counter")
        self.assertEqual((result["count"], result["target_count"]), (10, 10))


class SliceCMemoryInboxTests(unittest.TestCase):
    def test_bounded_inbox_preserves_existing_pending_rows_across_worker_downtime(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "world.sqlite"
            with patch.object(embodied_memory_mixin, "MAX_PENDING_MEMORY_EVENTS", 1):
                with WorldGraphStore(db) as store:
                    event_id = store.enqueue_memory_event("context_event", {"summary": "accepted earlier"})
                with WorldGraphStore(db) as restarted:
                    with self.assertRaisesRegex(MemoryInboxAdmissionError, "^memory_inbox_full$"):
                        restarted.enqueue_memory_event("dialogue_turn", {"text": "ordinary dialogue"})
                    self.assertEqual([ev["id"] for ev in restarted.fetch_pending_inbox_events()], [event_id])
                    result = AsyncMemoryProcessor(restarted, use_llm=False).process_pending_batch()
                    self.assertEqual(result["processed"], 1)
                    self.assertEqual(restarted.count_pending_inbox(), 0)

    def test_pending_capacity_is_atomic_and_rejections_do_not_evict(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "world.sqlite"
            with (
                WorldGraphStore(db) as left,
                WorldGraphStore(db) as right,
                patch.object(embodied_memory_mixin, "MAX_PENDING_MEMORY_EVENTS", 1),
                patch.object(embodied_memory_mixin, "MAX_MEMORY_EVENT_BYTES", 100),
            ):
                barrier = threading.Barrier(2)

                def enqueue(store):
                    barrier.wait(timeout=5)
                    try:
                        return store.enqueue_memory_event("context_event", {"summary": "event"})
                    except MemoryInboxAdmissionError as exc:
                        return exc.reason

                with ThreadPoolExecutor(max_workers=2) as pool:
                    writes = [pool.submit(enqueue, store) for store in (left, right)]
                    outcomes = [write.result(timeout=10) for write in writes]
                self.assertIn("memory_inbox_full", outcomes)
                accepted = next(event_id for event_id in outcomes if isinstance(event_id, int))
                self.assertEqual([ev["id"] for ev in left.fetch_pending_inbox_events()], [accepted])
                self.assertEqual(left.mark_inbox_processed([accepted]), 1)

                with self.assertRaisesRegex(MemoryInboxAdmissionError, "^memory_event_too_large$"):
                    right.enqueue_memory_event("context_event", {"summary": "宠" * 40})
                self.assertEqual(right.count_pending_inbox(), 0)
                self.assertGreater(right.enqueue_memory_event("context_event", {"summary": "new event"}), accepted)


class SliceCPetCutoffTests(unittest.TestCase):
    @staticmethod
    def queue_sighting_receipt(store, when):
        return store.enqueue_memory_event(
            "task_receipt",
            {
                "tool": "inspect_pet_here",
                "scene": "pet_care",
                "ok": True,
                "room_name": "书房",
                "receipt": {"ok": True, "pet_name": "米粒", "pet_detected": True},
                "caller_role": "user",
                "caller_principal_id": "resident",
            },
            ts=when,
        )

    def test_pet_forget_records_cutoff_before_first_profile_is_materialized(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "world.sqlite"
            with WorldGraphStore(db) as store:
                self.queue_sighting_receipt(store, time.time() - 10)
                self.assertFalse(store.forget_pet("米粒"))
            with WorldGraphStore(db) as worker_store:
                result = AsyncMemoryProcessor(worker_store, use_llm=False).process_pending_batch()
                self.assertEqual(result["processed"], 1)
                self.assertIsNone(worker_store.get_pet("米粒"))
                self.assertEqual(worker_store.get_scene_preferences("pet_care", owner_scope="resident"), {})
                self.assertEqual(worker_store.list_recent_episodes(), [])

    def test_recreated_pet_accepts_fresh_observations_and_rejects_old_ones(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "world.sqlite"
            old_observation = time.time() - 10
            with WorldGraphStore(db) as store:
                initial = store.upsert_pet("米粒", species="猫")
                self.queue_sighting_receipt(store, old_observation)
                self.assertTrue(store.forget_pet(initial["pet_id"]))
                recreated = store.upsert_pet("米粒", species="猫", event_ts=time.time() + 1)
                self.assertTrue(recreated["ok"])
                self.assertNotEqual(recreated["pet_id"], initial["pet_id"])
            with WorldGraphStore(db) as worker_store:
                result = AsyncMemoryProcessor(worker_store, use_llm=False).process_pending_batch()
                self.assertEqual(result["processed"], 1)
                self.assertEqual(worker_store.get_pet("米粒")["room_freq"], {})
                self.assertFalse(worker_store.record_pet_fed(recreated["pet_id"], ts=old_observation))
                self.assertEqual(worker_store.get_pet("米粒")["last_fed_at"], 0)
                fresh_observation = time.time() + 2
                self.assertTrue(worker_store.record_pet_sighting("米粒", "客厅", ts=fresh_observation)["ok"])
                self.assertTrue(worker_store.record_pet_fed("米粒", ts=fresh_observation))
                self.assertEqual(worker_store.get_pet("米粒")["last_room"], "客厅")
                self.assertEqual(worker_store.get_pet("米粒")["last_fed_at"], fresh_observation)


class SliceCTaskReceiptTests(unittest.TestCase):
    def test_existing_receipts_consolidate_only_bounded_facts_under_their_owner(self):
        class InMemorySemanticProvider:
            configured = True

            def __init__(self):
                self.events = []

            def chat_json(self, _system, prompt, **_kwargs):
                batch = prompt.split("条):\n", 1)[1].split("\n\n请输出", 1)[0]
                events = json.loads(batch)
                self.events.extend(events)
                patches = [
                    {
                        "op": "ADD_EPISODE",
                        "source_event_id": event["id"],
                        "kind": "task",
                        "summary": event["payload"]["summary"],
                    }
                    for event in events
                ]
                return {"patches": patches}, "", {"ok": True}

        provider = InMemorySemanticProvider()
        with tempfile.TemporaryDirectory() as td, WorldGraphStore(Path(td) / "world.sqlite") as store:
            for owner, ok in (("resident", True), ("guest", False)):
                store.enqueue_memory_event(
                    "task_receipt",
                    {
                        "tool": "fitness_counter",
                        "scene": "fitness",
                        "ok": ok,
                        "room_name": "客厅",
                        "caller_role": "user",
                        "caller_principal_id": owner,
                        "receipt": {
                            "ok": ok, "exercise": "squat", "count": 10, "target_count": 10,
                            "raw_output": "debug details for local use only",
                        },
                    },
                )
            result = AsyncMemoryProcessor(store, llm=provider).process_pending_batch()
            self.assertEqual(result["processed"], 2)
            self.assertEqual(len(provider.events), 1)
            payload = provider.events[0]["payload"]
            self.assertNotIn("receipt", payload)
            self.assertNotIn("raw_output", payload)
            self.assertLessEqual(len(payload["summary"]), 480)
            self.assertIn("count=10", payload["summary"])
            own = store.query_memory(domain="episode", caller_role="user", caller_principal_id="resident")["episodes"]
            self.assertEqual([episode["kind"] for episode in own], ["task"])
            self.assertEqual(store.query_memory(domain="episode", caller_role="user", caller_principal_id="guest")["episodes"], [])


class Round18ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        storage = Path(directory.name)
        self.engine = _StubEngine()
        self.engine.new_pvad_session = lambda: None
        local_settings = {
            "EMBODIED_API_TOKEN": "fixture-user",
            "EMBODIED_ADMIN_TOKEN": "fixture-admin",
            "EMBODIED_COOKIE_SECRET": "fixture-signing",
            "EMBODIED_ASYNC_MEMORY_DAEMON": "0",
            "CLOUD_OMNI_API_KEY": "",
            "DEEPSEEK_API_KEY": "",
        }
        with (
            patch.dict(os.environ, local_settings),
            patch.object(server, "CloudPlannerClient", partial(server.CloudPlannerClient, config_path="")),
            patch.object(
                server, "DeepSeekFlashClient",
                partial(server.DeepSeekFlashClient, key_file=str(storage / "no-provider-key")),
            ),
        ):
            self.hub = server.EmbodiedRuntimeHub(
                hal=MockRobotHAL(speed_scale=0.02),
                db_path=storage / "memory.sqlite",
                auth_store_path=storage / "fixture-auth.json",
            )
        self.hub.auth._rev_db_enabled = False
        self.hub.async_proactive.start = Mock()
        background = patch.object(server.EmbodiedDuplexSession, "start_background_loops")
        background.start()
        self.addCleanup(background.stop)
        self.app = server.create_embodied_app(self.engine, self.hub)
        self.client = TestClient(TestServer(self.app))
        self.addAsyncCleanup(self.client.close)
        await self.client.start_server()
        self.origin = {"Origin": str(self.client.make_url("/").origin())}
        self.user_header = {"X-API-Token": self.hub.auth.api_token}
        self.admin_header = {"X-Admin-Token": self.hub.auth.admin_token}

    async def _login_cookie(self) -> dict[str, str]:
        response = await self.client.post(
            "/api/auth/login", headers=self.origin, json={"token": self.hub.auth.api_token},
        )
        self.assertEqual(response.status, 200)
        name = self.hub.auth.COOKIE_NAME
        return {name: response.cookies[name].value}

    async def _open_session(self, headers: dict[str, str]):
        socket = await self.client.ws_connect("/ws?video=0", headers=headers)
        ready = await socket.receive_json(timeout=2)
        self.assertEqual(ready["type"], "ready")
        return socket, ready

    async def test_sync_http_returns_the_owners_terminal_nodes(self) -> None:
        response = await self.client.post(
            "/api/utterance", headers=self.user_header,
            json={"text": "打开书房的灯", "async_mode": False},
        )
        self.assertEqual(response.status, 200)
        result = await response.json()
        nodes = result["result"]["final"]["nodes"]
        self.assertEqual([(node["tool"], node["status"]) for node in nodes], [("iot_set_device", "DONE")])
        self.assertEqual(nodes[0]["caller_principal_id"], "api_user")

    async def test_unavailable_bound_target_preserves_current_http_authorization(self) -> None:
        cookie = await self._login_cookie()
        name, value = next(iter(cookie.items()))
        socket, ready = await self._open_session({**self.origin, "Cookie": f"{name}={value}"})
        try:
            with patch.object(self.hub.auth, "is_jti_active_cached", return_value=False):
                response = await self.client.post(
                    "/api/utterance", headers=self.user_header,
                    json={"text": "你好", "session_id": ready["session_id"]},
                )
                expired_caller = await self.client.post(
                    "/api/utterance", headers=self.origin, cookies=cookie, json={"text": "你好"},
                )
            self.assertEqual(response.status, 409)
            self.assertEqual(await response.json(), {"ok": False, "dropped": "target_session_unavailable"})
            self.assertEqual(expired_caller.status, 401)
        finally:
            await socket.close()

    async def test_accepted_standby_command_receipt_omits_snapshot_after_expiry(self) -> None:
        cookie = await self._login_cookie()
        current = threading.Event()
        current.set()

        def collect_state(**_kwargs):
            current.clear()
            return {"hardware": {"power": {"battery_pct": 82}}}

        with (
            patch.object(self.hub.auth, "is_jti_active_cached", side_effect=lambda *_: current.is_set()),
            patch.object(self.hub.orch, "handle_utterance", return_value={"ok": True, "queued": True}),
            patch.object(self.hub, "state_after_utterance", side_effect=collect_state),
        ):
            response = await self.client.post(
                "/api/utterance", headers=self.origin, cookies=cookie, json={"text": "打开书房的灯"},
            )
        self.assertEqual(response.status, 200)
        self.assertEqual(await response.json(), {
            "ok": True, "accepted": True, "authentication_expired": True, "snapshot_pending": True,
        })

    async def test_typed_stops_acknowledge_braking_and_cancellation_separately(self) -> None:
        socket, ready = await self._open_session(self.user_header)
        route = RouteDecision("S_MOTION_REFLEX", "Fixture stop", reflex_action="STOP_CHASSIS")
        brake = {"ok": True, "_cancel_fence": (1, 2, 3, 4)}

        async def receive_request_frame(request_id):
            while True:
                frame = await socket.receive_json()
                if frame.get("request_id") == request_id:
                    return frame

        try:
            for request_id, narrow, result, expected in (
                (1, True, {"ok": False, "dropped": "stop_superseded", "dag": {"nodes": [{"id": "private"}]}}, "stop_superseded"),
                (2, False, {"ok": True, "dag": {"nodes": [{"id": "private"}]}}, "cancelled"),
                (3, True, OSError("Fixture cancel worker unavailable"), "cancel_failed"),
            ):
                with (
                    patch.object(server, "is_narrow_emergency_chassis_stop", return_value=narrow),
                    patch.object(server.IntentRouter, "route", return_value=route),
                    patch.object(server, "_run_emergency_brake", AsyncMock(return_value=brake)),
                    patch.object(self.hub.orch, "_execute_cancel_all", side_effect=[result]) as cancel,
                ):
                    await socket.send_json({
                        "type": "text_utterance", "text": "底盘停下", "request_id": request_id,
                        "session_reset_gen": ready["session_reset_gen"],
                    })
                    frame = await asyncio.wait_for(receive_request_frame(request_id), timeout=2)
                    cancel.assert_called_once()
                self.assertEqual(frame["type"], "input_text")
                self.assertEqual(frame["stop"], {"brake_committed": True, "cancellation": expected})
                self.assertNotIn("dag", frame)
                self.assertNotIn("_cancel_fence", frame)
        finally:
            await socket.close()

    async def test_pending_photo_registration_checks_readiness_at_commit(self) -> None:
        def analyze(*_args, **_kwargs):
            self.hub._shared_reset_in_progress = True
            return {"faces": [{"bbox": [0, 0, 64, 64], "embedding": [1.0, 0.0], "area": 4096}]}

        self.engine.vision = SimpleNamespace(analyze_jpeg=Mock(side_effect=analyze))
        image_b64 = base64.b64encode(b"offline camera fixture").decode()
        with patch.object(self.hub, "_shared_reset_in_progress", False):
            response = await self.client.post(
                "/api/persons/register", headers=self.admin_header,
                json={"name": "Fixture enrollee", "image_b64": image_b64},
            )
            self.assertEqual(response.status, 503)
            self.assertEqual((await response.json())["error"], "reset_in_progress")
            self.assertEqual(response.headers["Retry-After"], "1")
            already_resetting = await self.client.post(
                "/api/persons/register", headers=self.admin_header,
                json={"name": "Fixture enrollee", "image_b64": image_b64},
            )
            self.assertEqual(already_resetting.status, 503)
        self.engine.vision.analyze_jpeg.assert_called_once()
        self.assertEqual(self.hub.wg.list_persons(), [])

    async def test_pending_person_deletion_checks_shutdown_at_commit(self) -> None:
        person = self.hub.wg.upsert_person("Fixture enrollee", embedding=[1.0, 0.0])
        forget = self.hub.wg.forget_person

        def forget_while_stopping(*args, **kwargs):
            self.hub._runtime_stopping = True
            return forget(*args, **kwargs)

        with (
            patch.object(self.hub, "_runtime_stopping", False),
            patch.object(self.hub.wg, "forget_person", side_effect=forget_while_stopping),
        ):
            response = await self.client.delete(
                f"/api/persons/{person['person_id']}", headers=self.admin_header,
            )
        self.assertEqual(response.status, 503)
        self.assertEqual(await response.json(), {"ok": False, "error": "server_shutting_down"})
        self.assertEqual([p["person_id"] for p in self.hub.wg.list_persons()], [person["person_id"]])

    async def test_proxy_retains_the_reset_handshake_retry_interval(self) -> None:
        upstream = str(self.client.make_url("")).replace("http://", "ws://", 1)
        proxy_app = proxy.create_proxy_app()
        with (
            patch.object(proxy, "UPSTREAM_WS", upstream),
            patch.object(self.hub, "_shared_reset_in_progress", True),
        ):
            async with TestClient(TestServer(proxy_app)) as client:
                with self.assertRaises(WSServerHandshakeError) as failure:
                    await client.ws_connect("/ws?video=0", headers=self.user_header)
        self.assertEqual(failure.exception.status, 503)
        self.assertEqual(failure.exception.headers["Retry-After"], "1")


class Round18VoiceFloorTests(unittest.IsolatedAsyncioTestCase):
    command = "理想同学，把客厅灯打开"

    async def asyncSetUp(self):
        store = WorldGraphStore(":memory:")
        self.addCleanup(store.close)
        hardware = HardwareStateBlackboard()
        self.handle_utterance = Mock(return_value={"ok": True})
        self.sent = []
        self.started = asyncio.Queue()

        async def send_json(frame):
            self.sent.append(frame)

        async def finish_text_turn(turn, _prompt, **_kwargs):
            turn.generating = False
            self.started.put_nowait(turn)

        hub = SimpleNamespace(
            instance_id="offline", wg=store, hw_bb=hardware, bb=WorldBlackboard(store, hardware),
            orch=SimpleNamespace(
                epoch_id=1,
                has_active_tasks=lambda: False,
                cleanup=SimpleNamespace(has_active_leases=lambda: False),
                handle_utterance=self.handle_utterance,
            ),
            current_gate_task_state=lambda *_args: "无",
            async_proactive=SimpleNamespace(touch_user_activity=Mock()),
            enqueue_memory_event=Mock(),
        )
        engine = SimpleNamespace(
            cpu_exec=None, fast_gpu_exec=None, vision_exec=None, voiceprint=None,
            new_pvad_session=lambda: None,
            transcribe_sv=lambda _wav: (self.command, ["NEUTRAL", "Speech"]),
            predict_eou=lambda _text: 0.98,
            classify_gate_5state=lambda **_kwargs: ("K", {"K": 0.98, "C": 0.02}, 0.0),
        )
        self.session = server.EmbodiedDuplexSession(
            SimpleNamespace(closed=False, send_json=send_json), engine, hub, asyncio.get_running_loop(),
            principal_id="resident",
        )
        self.session._run_text_turn_pipeline = finish_text_turn
        self.session._push_robot_state = AsyncMock()
        self.addAsyncCleanup(self.close_tasks)

    async def close_tasks(self):
        session = self.session
        session.closed = True
        tasks = set(session._pending_tasks) | set(session._turn_tasks) | set(session._bg_tasks)
        if session._arbiter_task is not None:
            tasks.add(session._arbiter_task)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def queue_announcement(self, priority="P1"):
        event = ProactiveEvent(1, time.time(), "HW_ALERT", "设备状态更新", priority)
        self.session._arbiter_seq = server.enqueue_arbiter_event(
            self.session._arbiter_heap, self.session._arbiter_seq, event,
        )
        self.session._arbiter_wake.set()
        return event

    def start_arbiter(self):
        self.session._arbiter_task = asyncio.create_task(self.session._arbiter_loop())

    async def test_final_voice_command_dispatches_before_queued_announcement(self):
        session = self.session
        session.in_speech = True
        session.burst_epoch = 1
        session.burst_voiced_seq = 1
        session.engagement.arm_active_window()
        announcement = self.queue_announcement()
        gate_accepted = asyncio.Event()
        dispatch_ready = asyncio.Event()
        arbiter_checked = asyncio.Event()
        should_defer = server.should_defer_arbiter_event
        emit_debug = session._emit_gate_debug

        def observe_defer(*args, **kwargs):
            if gate_accepted.is_set():
                arbiter_checked.set()
            return should_defer(*args, **kwargs)

        async def pause_at_acceptance(decision, label, text, meta):
            self.assertEqual(label, "K")
            self.assertFalse(session.in_speech)
            gate_accepted.set()
            await dispatch_ready.wait()
            await emit_debug(decision, label, text, meta)

        with (
            patch.object(session, "_emit_gate_debug", side_effect=pause_at_acceptance),
            patch.object(server, "should_defer_arbiter_event", side_effect=observe_defer),
        ):
            now = time.monotonic()
            session._launch_eot_or_finalize(np.full(8000, 0.125, dtype=np.float32), 1, None, now - 0.5, now)
            voice_task = session.pending_task
            await asyncio.wait_for(gate_accepted.wait(), 2)
            self.start_arbiter()
            await asyncio.wait_for(arbiter_checked.wait(), 2)
            self.assertIsNone(session.current_turn)
            self.assertTrue(any(event is announcement for _, _, event in session._arbiter_heap))
            dispatch_ready.set()
            await asyncio.wait_for(voice_task, 2)
            self.handle_utterance.assert_called_once()
            self.assertEqual(self.handle_utterance.call_args.args, (self.command,))
            self.assertTrue(any(frame["type"] == "input_text" and frame["text"] == self.command for frame in self.sent))
        self.assertEqual((await asyncio.wait_for(self.started.get(), 2)).priority_tag, "P1")

    async def test_announcement_waiting_for_playback_lock_rechecks_user_floor(self):
        session = self.session
        launch_waiting = asyncio.Event()
        launch_checked = asyncio.Event()
        complete_voice = asyncio.Event()
        start_text_turn = session._call_start_text_turn

        async def observe_launch(*args, **kwargs):
            launch_waiting.set()
            result = await start_text_turn(*args, **kwargs)
            launch_checked.set()
            return result

        event = self.queue_announcement()
        with patch.object(session, "_call_start_text_turn", side_effect=observe_launch):
            async with session._turn_switch_lock:
                self.start_arbiter()
                await asyncio.wait_for(launch_waiting.wait(), 2)
                voice_task = session._track_pending_task(asyncio.create_task(complete_voice.wait()))
            await asyncio.wait_for(launch_checked.wait(), 2)
            self.assertIsNone(session.current_turn)
            self.assertTrue(any(queued is event for _, _, queued in session._arbiter_heap))
            complete_voice.set()
            await asyncio.wait_for(voice_task, 2)
            self.assertEqual((await asyncio.wait_for(self.started.get(), 2)).priority_tag, "P1")

    async def test_emergency_alert_can_start_while_voice_dispatch_is_pending(self):
        session = self.session
        session._track_pending_task(asyncio.create_task(asyncio.Event().wait()))
        self.queue_announcement("P0")
        self.start_arbiter()
        self.assertEqual((await asyncio.wait_for(self.started.get(), 2)).priority_tag, "P0")
        receipt = await session._dispatch_from_5state("K", None, self.command, [], expected_replace_turn_id=0)
        self.assertEqual(receipt, "dispatch_dropped")
        self.handle_utterance.assert_not_called()


class Round18ProactiveQueueTests(unittest.TestCase):
    def test_post_action_counters_track_actual_queue_admission(self):
        store = WorldGraphStore(":memory:")
        self.addCleanup(store.close)
        hardware = HardwareStateBlackboard()
        board = WorldBlackboard(store, hardware)
        agent = AsyncProactiveAgent(
            controller=ProactiveController(store, board), hw_bb=hardware, bb=board,
            context_provider=lambda: {"has_sessions": True},
        )
        reached, resume = threading.Event(), threading.Event()
        enqueue = agent.trigger_pulse_async

        def wait_before_admission(*args, **kwargs):
            reached.set()
            if not resume.wait(2):
                raise AssertionError("the fixture did not release enqueue")
            return enqueue(*args, **kwargs)

        with ThreadPoolExecutor(max_workers=1) as worker, patch.object(
            agent, "trigger_pulse_async", side_effect=wait_before_admission,
        ):
            request = worker.submit(
                agent.notify_action_completed, utterance="打开客厅灯",
                tools_used=["iot_set_device"], summary_text="灯已开启",
            )
            try:
                self.assertTrue(reached.wait(2))
                status = agent.get_status()
                self.assertEqual((status["post_action_enqueued"], status["queue_depth"]), (0, 0))
            finally:
                resume.set()
            self.assertTrue(request.result(timeout=2))
        status = agent.get_status()
        self.assertEqual((status["post_action_enqueued"], status["queue_depth"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
