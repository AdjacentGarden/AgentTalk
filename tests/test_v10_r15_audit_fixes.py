"""Round 15 safety and reliability audit regressions."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from threading import RLock
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator, DAGNode
from embodied_skill_runtime.async_proactive_agent import AsyncProactiveAgent
from embodied_skill_runtime.hal import HardwareSnapshot
from embodied_skill_runtime.intent_router import IntentRouter
from embodied_skill_runtime.llm_client import CloudPlannerClient
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.proactive_agent import ProactiveController, WakeupPulse
from embodied_skill_runtime.reactive_planner import ReactivePlanner
from embodied_skill_runtime.visual_perception_v2 import SessionVisualTrackerV2
from embodied_skill_runtime.voice_policy import parse_natural_identity_intent
from embodied_skill_runtime.voiceprint_fusion import AudioVisualIdentityFusion
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, WorldBlackboard, WorldGraphStore
from server import smart_duplex_embodied_server as server
from server.smart_duplex_embodied_server import EmbodiedDuplexSession


class BatteryProtectionTests(unittest.TestCase):
    def test_unplugging_critical_battery_stops_follow_and_emits_once(self):
        hal = MockRobotHAL()
        events = []
        hal.subscribe_events(events.append)

        charging = hal.patch_hardware({"battery_pct": 8.0, "charging": True})
        self.assertEqual(charging["events"], [])
        self.assertTrue(hal.start_follow()["ok"])

        unplugged = hal.patch_hardware({"charging": False})
        self.assertEqual(unplugged["snapshot"]["mobility"]["motion_mode"], "IDLE")
        self.assertFalse(hal.start_follow()["ok"])
        self.assertEqual(hal.patch_hardware({"charging": False})["events"], [])
        self.assertEqual([(event.priority, event.code) for event in events], [("P0", "LOW_BATTERY_8")])

    def test_combined_power_patch_applies_the_final_charging_state(self):
        hal = MockRobotHAL()
        self.assertTrue(hal.start_follow()["ok"])

        charging = hal.patch_hardware({"battery_pct": 9.0, "charging": True})
        self.assertEqual(charging["snapshot"]["mobility"]["motion_mode"], "FOLLOW")
        self.assertEqual(charging["events"], [])

        unplugged = hal.patch_hardware({"battery_pct": 7.0, "charging": False})
        self.assertEqual(unplugged["snapshot"]["mobility"]["motion_mode"], "IDLE")
        self.assertEqual([(event["priority"], event["code"]) for event in unplugged["events"]], [("P0", "LOW_BATTERY_7")])


LEFT_FACE = [1.0, 0.0] + [0.0] * 510
RIGHT_FACE = [0.0, 1.0] + [0.0] * 510
RESIDENT_VOICE = [1.0, 0.0] + [0.0] * 190
OTHER_VOICE = [0.0, 1.0] + [0.0] * 190


def face_observation(x, embedding, mouth_opening):
    return {
        "bbox": [x, 60, x + 100, 180],
        "embedding": embedding,
        "face_px": 100,
        "score": 0.95,
        "vis_tier": "HIGH",
        "pose": "正视",
        "yaw_deg": 0.0,
        "inner_mar": mouth_opening,
        "outer_mar": mouth_opening + 0.05,
    }


class Round15VoiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.socket = SimpleNamespace(closed=False, send_json=AsyncMock(), close=AsyncMock())
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        hardware = HardwareStateBlackboard()
        self.engine = SimpleNamespace(
            cpu_exec=None, fast_gpu_exec=None, voiceprint=None, new_pvad_session=lambda: None,
            transcribe_sv=Mock(return_value=("停下", ["Speech"])),
            predict_eou=Mock(side_effect=RuntimeError("End-of-utterance inference unavailable")),
        )
        self.orchestrator = SimpleNamespace(
            handle_reflex_signal=Mock(return_value={"ok": True}), _execute_cancel_all=Mock(),
            has_active_tasks=lambda: False, cleanup=SimpleNamespace(has_active_leases=lambda: False),
        )
        self.hub = SimpleNamespace(
            instance_id="offline",
            hw_bb=hardware,
            hal=SimpleNamespace(is_moving=lambda: True),
            wg=self.store,
            bb=WorldBlackboard(self.store, hardware),
            orch=self.orchestrator,
            current_gate_task_state=lambda *_: "无",
            should_promote_c_to_k=lambda _text: (False, ""),
            async_proactive=SimpleNamespace(touch_user_activity=Mock()),
            proactive=SimpleNamespace(shell=SimpleNamespace(record_user_reaction=Mock())),
            enqueue_memory_event=Mock(),
        )
        self.session = server.EmbodiedDuplexSession(
            self.socket, self.engine, self.hub, asyncio.get_running_loop(), video_enabled=True,
            principal_id="resident", principal_role="user",
        )
        self.session._pvad_step = lambda frame: float(np.any(frame))
        self.session._push_robot_state = AsyncMock()
        self.session._call_start_text_turn = AsyncMock(return_value=True)
        self.addAsyncCleanup(self._close_session)

    async def _close_session(self):
        self.session.closed = True
        await self.session.stop_background_loops()
        tasks = {*self.session._pending_tasks, *self.session._bg_tasks}
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def test_voice_brake_at_normal_silence_boundary_with_eou_unavailable(self):
        self.session._set_voice_muted(True)
        admitted = []
        brake = self.orchestrator.handle_reflex_signal

        def record_at_admission(*_args, **kwargs):
            admitted.append(not kwargs["abort_check"]())
            return brake.return_value

        brake.side_effect = record_at_admission
        frames = np.concatenate((np.full(6400, 4096, dtype="<i2"), np.zeros(6400, dtype="<i2")))
        await self.session.feed_pcm_bytes(frames.tobytes())
        await asyncio.wait_for(self.session.pending_task, 1)
        self.orchestrator.handle_reflex_signal.assert_called_once()
        args = self.orchestrator.handle_reflex_signal.call_args.args
        kwargs = dict(self.orchestrator.handle_reflex_signal.call_args.kwargs)
        self.assertEqual(args, ("STOP_CHASSIS",))
        self.assertEqual(admitted, [True])
        self.assertTrue(kwargs.pop("abort_check")(), "the completed burst is no longer eligible for another brake")
        self.assertEqual(kwargs, {"expected_reset_gen": 0, "caller_role": "user", "caller_principal_id": "resident"})
        self.engine.predict_eou.assert_not_called()
        self.assertTrue(self.session._is_voice_muted_now())

    async def test_short_barge_and_final_audio_keep_the_same_brake_admission(self):
        self.session.current_turn = server.TurnPlayback(turn_id=1)
        frames = np.concatenate((np.full(4800, 4096, dtype="<i2"), np.zeros(4480, dtype="<i2")))
        await self.session.feed_pcm_bytes(frames.tobytes())
        await asyncio.wait_for(self.session.pending_task, 1)
        self.orchestrator.handle_reflex_signal.assert_called_once()
        self.assertTrue(self.session.current_turn.cancel_event.is_set())

        await self.session._evaluate_and_route(
            np.full(6400, 0.125, dtype=np.float32), is_prefix_probe=False,
            ai_speaking=False, epoch=2, delta_t_s=None,
        )
        self.assertEqual(self.orchestrator.handle_reflex_signal.call_count, 2)
        self.engine.predict_eou.assert_not_called()

    async def test_brake_still_requires_clear_audio_and_current_generation(self):
        self.session._set_voice_muted(True)
        self.engine.predict_eou.side_effect = None
        self.engine.predict_eou.return_value = 0.97
        await self.session._evaluate_and_route(
            np.zeros(6400, dtype=np.float32), is_prefix_probe=False,
            ai_speaking=False, epoch=1, delta_t_s=None,
        )
        await self.session._evaluate_and_route(
            np.full(6400, 0.125, dtype=np.float32), is_prefix_probe=False,
            ai_speaking=False, epoch=2, delta_t_s=None, expected_gen_pair=(0, -1),
        )
        self.orchestrator.handle_reflex_signal.assert_not_called()
        self.engine.predict_eou.assert_called_once()

    def _identity_scene(self):
        stamp = time.monotonic()
        for i, opening in enumerate((0.04, 0.17, 0.07, 0.19)):
            self.session.visual_tracker.push_frame(stamp - 0.6 + i * 0.15, "", {
                "img_w": 400,
                "n_faces": 2,
                "faces": [face_observation(0, LEFT_FACE, opening), face_observation(280, RIGHT_FACE, 0.04)],
            })
        return self.session.visual_tracker.get_summary()

    async def _dispatch_with_speaker(self, text, scene, active_side):
        summary = {
            **scene,
            "active_speaker": next(p for p in scene["people"] if active_side in p["side"]),
        }
        snap = self.session._get_valid_speaker_snapshot(vis_override=summary, observed_speech=True)
        return await self.session._dispatch_from_5state(
            "C", None, text, [], proposal_id="__NO_PROPOSAL__", speaker_snap=snap,
            enrollment_reference_mono=scene["summary_ts"],
        )

    async def test_identity_question_preserves_profile_and_affirmative_intent_updates_it(self):
        person = self.store.upsert_person("原姓名", LEFT_FACE, caller_role="user", caller_principal_id="resident")
        scene = self._identity_scene()
        await self._dispatch_with_speaker("左边是小林吗？", scene, "左")
        self.assertEqual(self.store.list_persons()[0]["display_name"], "原姓名")
        self.assertEqual(self.session._call_start_text_turn.await_args.args[0], "左边是小林吗？")

        await self._dispatch_with_speaker("理想同学，请记住，左边的是小林", scene, "左")
        current = self.store.list_persons()[0]
        self.assertEqual((current["person_id"], current["display_name"]), (person["person_id"], "小林"))
        self.assertIsNone(parse_natural_identity_intent("左边是小林吗"))
        self.assertEqual(parse_natural_identity_intent("我是谁？"), {"action": "ask_who"})
        self.assertEqual(
            parse_natural_identity_intent("礼想同学，麻烦你记住，左边的是小林"),
            {"action": "remember", "name": "小林", "side_hint": "左"},
        )

    async def test_lazy_name_reply_preserves_the_original_subject(self):
        known = self.store.upsert_person("小周", RIGHT_FACE, caller_role="user", caller_principal_id="resident")
        scene = self._identity_scene()
        await self._dispatch_with_speaker("我是谁", scene, "左")
        pending_scope = {"session_id": self.session.session_id, "principal_id": "resident"}
        pending = self.hub.bb.get_pending_identity_bind(**pending_scope)
        self.assertEqual(pending["track_id"], scene["active_speaker"]["track_id"])

        await self._dispatch_with_speaker("小林就行", scene, "右")
        self.assertEqual(self.store.list_persons()[0]["display_name"], "小周")
        self.assertEqual(self.hub.bb.get_pending_identity_bind(**pending_scope), pending)

        await self._dispatch_with_speaker("小林就行", scene, "左")
        persons_by_name = {value["display_name"]: value for value in self.store.list_persons()}
        self.assertEqual(set(persons_by_name), {"小周", "小林"})
        self.assertEqual(persons_by_name["小周"]["person_id"], known["person_id"])
        self.assertIsNone(self.hub.bb.get_pending_identity_bind(**pending_scope))

    async def test_queued_vision_status_drops_identity_deleted_before_publication(self):
        person = self.store.upsert_person("小林", LEFT_FACE, caller_role="user", caller_principal_id="resident")
        self._identity_scene()
        self.store.set_person_forget_listener(self.session.invalidate_person_cache)
        captured = asyncio.Event()
        completed = asyncio.Event()
        send_json = self.session.send_json

        async def observe_status(frame, **kwargs):
            self.assertEqual(frame["people"][0]["display_name"], "小林")
            captured.set()
            try:
                await send_json(frame, **kwargs)
            finally:
                completed.set()

        with patch.object(self.session, "send_json", side_effect=observe_status):
            async with self.session.ws_send_lock:
                self.session._state_push_task = asyncio.create_task(self.session._state_push_loop())
                await asyncio.wait_for(captured.wait(), 1)
                self.assertTrue(await asyncio.to_thread(self.store.forget_person, person["person_id"]))
            await asyncio.wait_for(completed.wait(), 1)
        self.socket.send_json.assert_not_awaited()

        await send_json({"type": "vision_status", "people": []}, expected_vision_epoch=(0, 0, 1))
        self.socket.send_json.assert_awaited_once()


class Round15VoiceprintTests(unittest.TestCase):
    def test_held_open_mouth_is_not_active_speaker_evidence(self):
        tracker = SessionVisualTrackerV2()
        start = 100.0
        for i in range(10):
            tracker.push_frame(start + 0.15 * i, "", {
                "img_w": 400, "n_faces": 1, "faces": [face_observation(100, LEFT_FACE, 0.2)],
            })
        scene = tracker.get_summary(start_mono=start, end_mono=start + 1.35)
        self.assertIsNone(scene["active_speaker"])
        self.assertFalse(tracker.get_lip_timeline(start_mono=start, end_mono=start + 1.35))

    def test_deferred_voice_sample_is_checked_against_the_current_durable_template(self):
        with WorldGraphStore(":memory:") as store:
            resident = store.upsert_person(
                "小林", LEFT_FACE, caller_role="user", caller_principal_id="resident",
            )
            person_id = resident["person_id"]
            tracker = SessionVisualTrackerV2(wg=store)
            start = 100.0
            for i, opening in enumerate((0.04, 0.19, 0.09, 0.17, 0.07, 0.18, 0.08, 0.16, 0.08, 0.18)):
                tracker.push_frame(start + i * 0.15, "", {
                    "img_w": 400, "n_faces": 1, "faces": [face_observation(100, LEFT_FACE, opening)],
                })
            summary = tracker.get_summary(start_mono=start, end_mono=start + 1.35)
            lip_timeline = tracker.get_lip_timeline(start_mono=start, end_mono=start + 1.35)
            pcm = np.full(22400, 0.1, dtype=np.float32)
            extracted = {
                "embedding": OTHER_VOICE, "voiced_pcm": pcm, "voiced_dur_s": 1.4,
                "f0_hz": 145.0, "intervals": [], "ms": 1.0,
            }
            fusion = AudioVisualIdentityFusion(wg=store, vp_engine=SimpleNamespace(extract_embedding=Mock(return_value=extracted)))
            scope = {"caller_role": "user", "caller_principal_id": "resident"}
            bad = fusion.fuse_utterance(
                pcm_f32=pcm, vis_summary=summary, speech_start_mono=start,
                lip_timeline=lip_timeline, snr_db=20.0, apply_writes=False, **scope,
            )["_pending_fusion_writes"]
            self.assertTrue(bad)

            self.assertTrue(store.update_person_voiceprint(person_id, RESIDENT_VOICE, **scope))
            self.assertEqual(fusion.commit_fusion_writes(bad, **scope), 0)
            self.assertEqual(store.get_person_acoustic_profile(person_id)["voice_centroid_count"], 1)
            self.assertEqual(store.get_person_acoustic_profile(person_id)["f0_mean_hz"], 0.0)
            self.assertIsNone(store.match_person_by_voice(OTHER_VOICE, candidate_person_ids=[person_id])[0])

            extracted["embedding"] = RESIDENT_VOICE
            good = fusion.fuse_utterance(
                pcm_f32=pcm, vis_summary=summary, speech_start_mono=start,
                lip_timeline=lip_timeline, snr_db=20.0, apply_writes=False, **scope,
            )["_pending_fusion_writes"]
            self.assertEqual(fusion.commit_fusion_writes(good, **scope), 1)
            self.assertEqual(store.get_person_acoustic_profile(person_id)["f0_mean_hz"], 145.0)


class Round15SliceBSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        database = TemporaryDirectory()
        self.addCleanup(database.cleanup)
        self.wg = WorldGraphStore(Path(database.name) / "world.sqlite")
        self.addCleanup(self.wg.close)
        self.hal = MockRobotHAL(speed_scale=0.01)
        self.hardware = HardwareStateBlackboard()
        self.bb = WorldBlackboard(self.wg, self.hardware)
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, self.wg, self.bb, self.hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def _run_as_owner(self, utterance: str):
        return self.orch.handle_utterance(
            utterance, async_mode=False, caller_role="user",
            caller_principal_id="alice", wait_timeout=3.0,
        )

    def _light_power(self, did: str) -> str:
        return next(device["power"] for device in self.hal.list_iot_devices() if device["did"] == did)

    def test_cancel_prevents_publication_of_an_earlier_pause_checkpoint(self):
        self.assertTrue(self._run_as_owner("播放电影")["ok"])
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "playing")
        ready = threading.Event()
        release = threading.Event()
        push_task_frame = self.bb.push_task_frame

        def wait_to_publish(*args, **kwargs):
            ready.set()
            if not release.wait(3.0):
                raise RuntimeError("Pause did not receive the test release")
            return push_task_frame(*args, **kwargs)

        with patch.object(self.bb, "push_task_frame", side_effect=wait_to_publish):
            with ThreadPoolExecutor(max_workers=1) as workers:
                paused = workers.submit(self._run_as_owner, "暂停")
                try:
                    self.assertTrue(ready.wait(3.0))
                    cancelled = self._run_as_owner("取消")
                    self.assertEqual(cancelled["mode"], "CANCEL_ALL", cancelled)
                    self.assertTrue(cancelled["ok"])
                finally:
                    release.set()
                self.assertEqual(paused.result(timeout=3.0)["dropped"], "pause_superseded")
        self.assertEqual(self.bb.list_active_task_frames(), [])
        self.assertEqual(self.wg.load_resumable_task_frames(), [])
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "stopped")

    def _inspect_with_light_restore_interrupted(self, supersede: bool) -> None:
        did = "light_bedroom_01"
        set_iot_device = self.hal.set_iot_device
        retry_reached = threading.Event()
        release_retry = threading.Event()
        retry_done = threading.Event()

        def interrupt_gateway(target, power, **kwargs):
            retrying = (
                target == did and power == "off" and kwargs.get("expected_write_seq") is not None
                and self.hal.get_hardware_snapshot().connectivity["mijia_iot_ok"]
            )
            if retrying:
                retry_reached.set()
                if supersede and not release_retry.wait(3.0):
                    raise RuntimeError("Light restore did not receive the test release")
            result = set_iot_device(target, power, **kwargs)
            if retrying:
                retry_done.set()
            if target == did and power == "on" and result.get("ok"):
                self.hal.patch_hardware({"mijia_iot_ok": False})
            return result

        with patch.object(self.hal, "set_iot_device", side_effect=interrupt_gateway):
            result = self._run_as_owner("去卧室找猫")
            self.assertEqual(result["final"]["nodes"][-1]["tool"], "inspect_pet_here", result)
            self.assertTrue(result["final"]["nodes"][-1]["result"]["auto_lit_room"])
            self.assertEqual(self._light_power(did), "on")
            self.hal.patch_hardware({"mijia_iot_ok": True})
            try:
                self.assertTrue(retry_reached.wait(3.0))
                if supersede:
                    self.assertTrue(set_iot_device(did, "on", epoch_id=self.orch.epoch_id)["ok"])
            finally:
                release_retry.set()
            self.assertTrue(retry_done.wait(3.0))
        self.assertEqual(self._light_power(did), "on" if supersede else "off")

    def test_idle_telemetry_retries_failed_light_restore_after_recovery(self):
        self._inspect_with_light_restore_interrupted(supersede=False)

    def test_light_restore_retry_preserves_a_newer_explicit_write(self):
        self._inspect_with_light_restore_interrupted(supersede=True)

    def _grant_projection_lighting(self, condition: str) -> None:
        grant = self.wg.upsert_autonomy_grant(
            "projection_light", "关闭客厅灯", allowed_tools=["iot_set_device"],
            room_scope="客厅", target_dids=["light_living_01"], allowed_actions=["off"],
            trigger_condition=condition, caller_role="user", caller_principal_id="alice",
        )
        self.assertTrue(grant["ok"], grant)

    def _allowed_to_switch_off(self) -> bool:
        allowed, _ = self.wg.is_tool_set_authorized_for_proactive_act(
            ["iot_set_device"], room_name="客厅", owner_principal_id="alice",
            target_dids=["light_living_01"], device_type="light", action="off",
            context={"hw_snap": self.hal.get_hardware_snapshot().to_dict()},
        )
        return allowed

    def test_movie_and_projector_only_grants_use_distinct_hardware_state(self):
        self.assertTrue(self.hal.set_head_pitch(26.0)["ok"])
        self.assertTrue(self.hal.projector_set("on", mode="meeting")["ok"])
        self._grant_projection_lighting("movie_start")
        self.assertFalse(self._allowed_to_switch_off())
        self._grant_projection_lighting("projector_on")
        self.assertTrue(self._allowed_to_switch_off())
        self.assertEqual(
            ReactivePlanner.detect_autonomy_intent("以后投影开始后自动关闭客厅灯")["trigger_condition"],
            "projector_on",
        )

    def test_proactive_movie_grant_is_rechecked_before_light_commit(self):
        self.assertTrue(self.hal.set_head_pitch(26.0)["ok"])
        self.assertTrue(self.hal.projector_set("on", mode="movie")["ok"])
        self.assertTrue(self.hal.media_set("play", title="Test movie")["ok"])
        self._grant_projection_lighting("movie_start")
        controller = ProactiveController(
            self.wg, self.bb, orch=self.orch,
            reasoner_fn=lambda *_: {
                "decision": "ACT", "action_goal": "关闭客厅灯",
                "action_tasks": [{"tool": "iot_set_device", "args": {"did": "light_living_01", "power": "off"}}],
            },
        )
        set_iot_device = self.hal.set_iot_device

        def pause_before_commit(did, power, **kwargs):
            self.hal.media_set("pause", epoch_id=kwargs["epoch_id"])
            return set_iot_device(did, power, **kwargs)

        with patch.object(self.hal, "set_iot_device", side_effect=pause_before_commit):
            result = controller.evaluate_pulse(
                WakeupPulse("task_completed", "Movie has begun"),
                owner_principal_id="alice", owner_principal_role="user",
            )["result"]
            self.assertEqual(result["outcome"], "ADMITTED", result)
            final = self.orch.wait_until_idle(expected_epoch=result["exec_result"]["epoch_id"], timeout=3.0)
        self.assertEqual(final["nodes"][0]["status"], "CANCELLED", final)
        self.assertEqual(self._light_power("light_living_01"), "on")

    def test_directional_proposal_validates_the_claimed_action(self):
        dispatch = Mock(return_value={"ok": True})
        controller = ProactiveController(self.wg, self.bb, orch=SimpleNamespace(handle_utterance=dispatch))
        proposal = self.bb.set_pending_proposal(
            proposal_id="prop-light", summary="关闭客厅灯", goal_text="关闭客厅开着的灯",
            owner_principal_id="alice", session_id="alice-ws",
        )
        self.assertEqual(proposal["action_direction"], "off")
        route = IntentRouter.route(
            "开吧", {}, False, has_pending_proposal=True, pending_proposal=proposal,
        )
        self.assertNotEqual(route.route, "PROPOSAL_RESOLVE")
        identity = {
            "proposal_id": "prop-light", "session_id": "alice-ws",
            "caller_role": "user", "caller_principal_id": "alice",
        }
        result = controller.resolve_pending_proposal(True, reply_text="开吧", **identity)
        self.assertEqual(result["error"], "opposite_proposal_direction")
        dispatch.assert_not_called()
        self.assertEqual(self.bb.get_pending_proposal()["proposal_id"], "prop-light")
        result = controller.resolve_pending_proposal(True, reply_text="关吧", **identity)
        self.assertTrue(result["accepted"], result)
        self.assertEqual(dispatch.call_args.args[0], proposal["goal_text"])


class Round15SliceBFeedbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_proactive_feedback_follows_the_published_event_and_owner(self):
        with WorldGraphStore(":memory:") as wg:
            bb = WorldBlackboard(wg, HardwareStateBlackboard())
            controller = ProactiveController(
                wg, bb,
                reasoner_fn=lambda *_: {"decision": "SPEAK", "topic_key": "room", "utterance": "Hello"},
            )
            shell = controller.shell
            log_ids = {}
            for owner in ("alice", "bob"):
                outcome = controller.evaluate_pulse(
                    WakeupPulse("task_completed", "Check in"),
                    owner_principal_id=owner, session_id=f"{owner}-ws",
                )["result"]
                self.assertEqual(outcome["action"], "SPOKEN", outcome)
                log_ids[owner] = outcome["log_id"]
            event = next(
                entry for entry in bb.proactive_events
                if entry.kind == "PROACTIVE_SPEAK" and entry.meta["log_id"] == log_ids["alice"]
            )

            session = EmbodiedDuplexSession.__new__(EmbodiedDuplexSession)
            session.hub = SimpleNamespace(bb=bb, proactive=controller)
            session.closed = False
            session.ws = SimpleNamespace(closed=False)
            session.session_id = "alice-ws"
            session.principal_id = "alice"
            session.session_reset_gen = 0
            session.send_json = AsyncMock()
            session.is_auth_valid = lambda: True
            session._push_robot_state = AsyncMock()
            tasks = []
            session._spawn_bg_task = lambda coroutine: tasks.append(asyncio.create_task(coroutine))
            session._publish_proactive_event(event)
            await asyncio.gather(*tasks)
            session.send_json.assert_awaited_once()
            self.assertEqual(session._displayed_proactive_feedback, (log_ids["alice"], 0, 0))

            for wrong_scope in (
                {"session_id": "bob-ws", "principal_id": "bob", "reset_generation": 0, "session_reset_gen": 0},
                {"session_id": "another-alice-ws", "principal_id": "alice", "reset_generation": 0, "session_reset_gen": 0},
                {"session_id": "alice-ws", "principal_id": "alice", "reset_generation": 0, "session_reset_gen": 1},
            ):
                shell.record_user_reaction("ENGAGED", "Unrelated response", log_id=log_ids["alice"], **wrong_scope)
            alice_logs = wg.list_recent_proactive_logs(caller_role="user", caller_principal_id="alice")
            self.assertEqual([row["outcome"] for row in alice_logs], ["SPOKEN"])
            shell.record_user_reaction(
                "ENGAGED", "Alice response", log_id=log_ids["alice"], session_id="alice-ws",
                principal_id="alice", reset_generation=0, session_reset_gen=0,
            )
            alice_logs = wg.list_recent_proactive_logs(caller_role="user", caller_principal_id="alice")
            bob_logs = wg.list_recent_proactive_logs(caller_role="user", caller_principal_id="bob")
            self.assertEqual([(row["outcome"], row["outcome_detail"]) for row in alice_logs], [("ENGAGED", "Alice response")])
            self.assertEqual([(row["id"], row["outcome"]) for row in bob_logs], [(log_ids["bob"], "SPOKEN")])


class Round15MemoryStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)

    def make_orchestrator(self) -> AsyncPreemptibleOrchestrator:
        hardware = HardwareStateBlackboard()
        board = WorldBlackboard(self.store, hardware)
        orch = AsyncPreemptibleOrchestrator(
            MockRobotHAL(speed_scale=0.03), self.store, board, hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(orch.shutdown)
        return orch

    def test_personal_admin_reminder_is_scoped_and_shared_reminder_stays_visible(self) -> None:
        orch = self.make_orchestrator()
        shared = self.store.add_reminder("Shared fixture", due_at=1.0)
        result = orch.handle_utterance(
            "30秒后提醒我喝水", async_mode=False, wait_timeout=4.0,
            caller_role="admin", caller_principal_id="admin",
        )

        self.assertTrue(result["ok"], result)
        personal, = [row for row in self.store.list_reminders() if row["id"] != shared["id"]]
        self.assertEqual(personal["owner_principal_id"], "admin")
        self.assertEqual(personal["target_person_id"], "admin")
        visible = self.store.v9_memory_summary(role="user", principal_id="resident")["reminders"]
        self.assertEqual([row["id"] for row in visible], [shared["id"]])

        later = personal["due_at"] + 1
        resident_due = self.store.claim_due_reminders(later, allowed_owner_ids={"resident"})
        admin_due = self.store.claim_due_reminders(later, allowed_owner_ids={"admin"})
        self.assertEqual([row["id"] for row in resident_due], [shared["id"]])
        self.assertEqual([row["id"] for row in admin_due], [personal["id"]])

    def test_admin_without_face_profile_can_forget_owned_episode_and_preserves_other_owners(self) -> None:
        orch = self.make_orchestrator()
        caller = {"caller_role": "admin", "caller_principal_id": "admin"}
        self.assertEqual(self.store.list_persons(), [])
        self.store.enqueue_memory_event("dialogue_turn", {**caller, "text": "记住我喜欢燕麦"})
        processor = AsyncMemoryProcessor(self.store, use_llm=False)
        self.assertEqual(processor.process_pending_batch()["processed"], 1)
        personal, = self.store.list_recent_episodes()
        self.assertEqual(personal["owner_principal_id"], "admin")

        self.store.add_episode("用户记录的燕麦", actors=["用户"])
        resident = self.store.add_episode("住户记录的燕麦", owner_principal_id="resident")
        result = orch.handle_utterance(
            "忘掉我的燕麦偏好", async_mode=False, wait_timeout=4.0, **caller,
        )

        self.assertTrue(result["ok"], result)
        self.assertEqual([row["episode_id"] for row in self.store.list_recent_episodes()], [resident])

    def test_object_without_new_spot_keeps_detail_only_in_same_room(self) -> None:
        self.assertTrue(self.store.upsert_object_location("钥匙", "客厅", spot_detail="玄关柜")["ok"])
        self.assertTrue(self.store.upsert_object_location("钥匙", "客厅")["ok"])
        same_room, = self.store.query_memory("钥匙", domain="object")["objects"]
        self.assertEqual((same_room["room_name"], same_room["spot_detail"]), ("客厅", "玄关柜"))

        self.assertTrue(self.store.upsert_object_location("钥匙", "书房")["ok"])
        moved, = self.store.query_memory("钥匙", domain="object")["objects"]
        self.assertEqual((moved["room_name"], moved["spot_detail"]), ("书房", ""))

        self.assertTrue(self.store.upsert_object_location("钥匙", "卧室", spot_detail="抽屉")["ok"])
        updated, = self.store.query_memory("钥匙", domain="object")["objects"]
        self.assertEqual((updated["room_name"], updated["spot_detail"]), ("卧室", "抽屉"))


class Round15ServiceRequest(dict):
    method = "POST"

    def __init__(self, body, role, principal, *, cookie=False):
        super().__init__(
            auth_role=role,
            principal_id=principal,
            auth_jti="fixture" if cookie else "",
            auth_expires_at=1.0,
            auth_cred_version="fixture",
        )
        self.body = body

    async def json(self):
        return self.body


class Round15ServiceOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.orch = orch = AsyncPreemptibleOrchestrator.__new__(AsyncPreemptibleOrchestrator)
        orch._state_lock = RLock()
        orch._resetting = True
        orch.epoch_id = 1
        orch._epoch_owners = {1: "another-resident"}
        orch._epoch_caller_principal_id = "another-resident"
        orch._epoch_caller_role = "user"
        orch.epoch_utterance = "other resident's request"
        orch.epoch_rejected = []
        orch._streaming_open = False
        orch._react_thinking_epoch = 0
        orch._last_resume_decision = {"frame_id": "owned-frame", "owner_principal_id": "owned-profile"}
        orch.node_order = ["owned", "foreign"]
        orch.nodes = {
            "owned": DAGNode("owned", "dummy_tool", "Owned", {}, [], [], 1, caller_principal_id="owned-profile"),
            "foreign": DAGNode("foreign", "dummy_tool", "Foreign", {}, [], [], 1, caller_principal_id="another-resident"),
        }
        orch.bb = SimpleNamespace(
            get_task_state=lambda: "IDLE",
            list_active_task_frames=lambda **_kwargs: [
                {"frame_id": "owned-frame", "checkpoints": {"_caller": {"principal_id": "owned-profile"}}},
                {"frame_id": "foreign-frame", "owner_principal_id": "another-resident"},
            ],
        )
        orch.cleanup = SimpleNamespace(snapshot=lambda: {})
        self.lookups_under_lock = []

        def resolve(principal_id):
            self.lookups_under_lock.append(orch._state_lock._is_owned())
            return {principal_id, "owned-profile"}

        orch.wg = SimpleNamespace(resolve_owned_person_ids=resolve)

    def assert_owned_snapshot(self, snapshot):
        self.assertEqual([node["id"] for node in snapshot["nodes"]], ["owned"])
        self.assertEqual([frame["frame_id"] for frame in snapshot["task_frame_stack"]], ["owned-frame"])
        self.assertEqual(snapshot["last_resume_decision"]["frame_id"], "owned-frame")
        self.assertEqual(snapshot["epoch_owner_principal_id"], "")
        self.assertEqual(snapshot["utterance"], "")

    def test_scoped_read_resolves_aliases_outside_state_lock(self):
        self.assert_owned_snapshot(self.orch.get_dag_snapshot("user", "resident"))
        summary = self.orch.get_active_tasks_summary("user", "resident")
        self.assertEqual([node["id"] for node in summary], ["owned"])
        self.assertEqual(self.lookups_under_lock, [False, False])

    def test_nested_refusal_keeps_aliases_without_a_locked_lookup(self):
        result = self.orch._execute_pause_current("暂停一下", caller_role="user", caller_principal_id="resident")
        self.assertEqual(result["dropped"], "stale_or_reset")
        self.assert_owned_snapshot(result["dag"])
        self.assertEqual(self.lookups_under_lock, [False])


class Round15ServiceRoutesTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.engine = SimpleNamespace(
            cpu_exec=None, fast_gpu_exec=None, proactive_exec=None, control_exec=None,
            new_pvad_session=lambda: None, voiceprint=None,
            classify_gate_5state=Mock(return_value=("K", {"K": 1.0, "C": 0.0}, 1.0)),
        )
        self.hub = hub = server.EmbodiedRuntimeHub.__new__(server.EmbodiedRuntimeHub)
        hub.wg = self.store
        hub.instance_id = "fixture"
        hub.memory_daemon = None
        hub._shared_reset_in_progress = False
        hub.hw_bb = HardwareStateBlackboard()
        hub.bb = WorldBlackboard(self.store, hub.hw_bb)
        hub.hal = SimpleNamespace(is_moving=lambda: True)
        hub.orch = SimpleNamespace(
            has_active_tasks=lambda: True,
            cleanup=SimpleNamespace(has_active_leases=lambda: False),
            _execute_pause_current=Mock(),
        )
        hub.proactive = SimpleNamespace(shell=SimpleNamespace(record_user_reaction=Mock()))
        hub.current_gate_task_state = lambda *_: "导航中"
        hub.state_after_utterance = Mock(return_value={})
        hub.auth = SimpleNamespace(is_jti_active_cached=Mock(return_value=True))
        hub.auth.is_jti_active = hub.auth.is_jti_active_cached
        self.target = server.EmbodiedDuplexSession(
            SimpleNamespace(closed=False), self.engine, hub, asyncio.get_running_loop(),
            principal_role="user", principal_id="resident",
        )
        hub.get_session_by_id = lambda sid: self.target if sid == self.target.session_id else None
        self.target.send_json = AsyncMock()
        self.target._push_robot_state = AsyncMock()
        self.target._get_valid_speaker_snapshot = Mock(return_value={})
        self.app = server.create_embodied_app(self.engine, hub)

    async def request(self, path, body, *, role="admin", principal="admin", cookie=False):
        handler = next(
            route.handler for route in self.app.router.routes()
            if route.resource.canonical == path and route.method == "POST"
        )
        req = Round15ServiceRequest(body, role, principal, cookie=cookie)
        return await self.app.middlewares[1](req, handler)

    async def test_bound_pause_preserves_worker_refusal_and_accepts_success(self):
        self.hub.hw_bb.update_snapshot(HardwareSnapshot(ts=1.0, mobility={"motion_mode": "NAV"}))
        self.hub.async_proactive = SimpleNamespace(touch_user_activity=Mock())
        self.hub.orch._execute_pause_current.side_effect = [
            {"ok": False, "forbidden": True, "error": "Task belongs to another resident"},
            {"ok": True},
        ]
        body = {"text": "暂停一下", "session_id": self.target.session_id}

        refused = await self.request("/api/utterance", body, role="user", principal="resident")
        self.assertEqual(refused.status, 403)
        self.assertEqual(json.loads(refused.text)["error"], "Task belongs to another resident")
        self.assertFalse(any(call.args[0]["type"] == "input_text" for call in self.target.send_json.await_args_list))
        self.hub.async_proactive.touch_user_activity.assert_not_called()

        accepted = await self.request("/api/utterance", body, role="user", principal="resident")
        await asyncio.gather(*self.target._bg_tasks)
        self.assertTrue(json.loads(accepted.text)["ok"])
        self.assertEqual(self.target.send_json.await_args.args[0]["type"], "input_text")
        self.hub.async_proactive.touch_user_activity.assert_called_once_with()

    async def test_manual_pulse_keeps_the_submitted_session_generation(self):
        controller = SimpleNamespace(evaluate_pulse=Mock(return_value={"result": {"action": "SILENT"}}))
        agent = AsyncProactiveAgent(
            controller=controller, hw_bb=self.hub.hw_bb, bb=self.hub.bb,
            context_provider=lambda: {"session_principals": [{
                "session_id": self.target.session_id,
                "session_reset_gen": self.target.session_reset_gen,
            }]},
            session_gen_fn=lambda _sid: self.target.session_reset_gen,
        )

        def queued_pulse(*args, **kwargs):
            self.target.session_reset_gen += 1
            return agent.trigger_pulse_sync(*args, **kwargs)

        self.hub.async_proactive = SimpleNamespace(trigger_pulse_sync=queued_pulse)
        body = {"session_id": self.target.session_id, "image_b64": "fixture-frame"}
        stale = await self.request("/api/proactive/pulse", body)
        self.assertEqual(stale.status, 409)
        self.assertEqual(json.loads(stale.text)["error"], "session_reset_before_pulse")
        controller.evaluate_pulse.assert_not_called()

        self.hub.async_proactive = agent
        accepted = await self.request("/api/proactive/pulse", body)
        self.assertTrue(json.loads(accepted.text)["ok"])
        self.assertEqual(controller.evaluate_pulse.call_args.kwargs["expected_session_reset_gen"], 1)

    async def test_inbox_rechecks_cookie_at_transaction_admission(self):
        begin = self.store._begin_tx_if_needed_locked

        def begin_after_wait():
            begin()
            self.hub.auth.is_jti_active_cached.return_value = False

        body = {"event_type": "proactive_note", "payload": {"summary": "Fixture observation"}}
        with patch.object(self.store, "_begin_tx_if_needed_locked", side_effect=begin_after_wait):
            expired = await self.request("/api/memory/event", body, cookie=True)
        self.assertEqual(expired.status, 401)
        self.assertEqual(self.store.count_pending_inbox(), 0)

        self.hub.auth.is_jti_active_cached.return_value = True
        current = await self.request("/api/memory/event", body, cookie=True)
        self.assertTrue(json.loads(current.text)["ok"])
        self.assertEqual(self.store.count_pending_inbox(), 1)


class Round15ThermalObserverTests(unittest.TestCase):
    def test_checkpoint_and_worker_complete_while_thermal_observer_waits(self):
        for patch_temperature in (False, True):
            with self.subTest(patch_temperature=patch_temperature), TemporaryDirectory() as tmp:
                hal = MockRobotHAL(speed_scale=0.09)
                hw_bb = HardwareStateBlackboard()
                graph = WorldGraphStore(Path(tmp) / "world_graph.sqlite")
                bb = WorldBlackboard(graph, hw_bb)
                llm = CloudPlannerClient(api_key="", config_path="/nonexistent/path.json")
                observer_entered = threading.Event()
                release_observer = threading.Event()
                events = []

                def observe(event):
                    if event.code == "NPU_OVERHEAT":
                        observer_entered.set()
                        release_observer.wait(6)

                def overheat():
                    if patch_temperature:
                        events.extend(hal.patch_hardware({"npu_main_temp_c": 89.5})["events"])
                    else:
                        events.append(hal.inject_fault("npu_overheat")["event"])

                hal.subscribe_events(observe)
                orchestrator = AsyncPreemptibleOrchestrator(hal, graph, bb, hw_bb, llm)
                notifier = threading.Thread(target=overheat, daemon=True)
                try:
                    orchestrator.handle_utterance("帮我数10个俯卧撑", async_mode=True)
                    deadline = time.monotonic() + 3
                    while hal.get_hardware_snapshot().actuators["fitness_count"] < 2:
                        self.assertLess(time.monotonic(), deadline, "fitness must start counting")
                        time.sleep(0.005)
                    with orchestrator._state_lock:
                        workers = [worker for worker in orchestrator._active_threads if worker.is_alive()]
                    self.assertTrue(workers)

                    notifier.start()
                    self.assertTrue(observer_entered.wait(2))
                    for worker in workers:
                        worker.join(2)
                        self.assertFalse(worker.is_alive(), "fitness completion must not depend on the HAL observer")
                    self.assertTrue(notifier.is_alive())
                    actuators = hal.get_hardware_snapshot().actuators
                    self.assertEqual(actuators["fitness_state"], "idle")
                    node = next(n for n in orchestrator.get_dag_snapshot()["nodes"] if n["tool"] == "fitness_counter")
                    self.assertEqual(node["status"], "FAILED")
                    self.assertEqual(node["result"]["fault_code"], "NPU_OVERHEAT")
                    self.assertEqual(node["result"]["count"], actuators["fitness_count"])
                    frame = bb.peek_resumable_frame()
                    self.assertIsNotNone(frame)
                    self.assertEqual(frame.pause_reason, "HW_FAULT")
                    self.assertEqual(frame.checkpoints["fitness"]["done_count"], actuators["fitness_count"])
                    self.assertEqual(frame.checkpoints["fitness"]["run_id"], node["fitness_run_id"])

                    release_observer.set()
                    notifier.join(2)
                    self.assertFalse(notifier.is_alive())
                    self.assertEqual([event["code"] for event in events], ["NPU_OVERHEAT"])
                    self.assertNotIn("_fitness_thermal_run_id", events[0])
                    self.assertEqual(bb.peek_resumable_frame().frame_id, frame.frame_id)
                finally:
                    release_observer.set()
                    if notifier.ident is not None:
                        notifier.join(2)
                    orchestrator.shutdown()
                    graph.close()


if __name__ == "__main__":
    unittest.main()
