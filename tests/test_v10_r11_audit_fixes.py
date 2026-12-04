"""Round-11 P0/P1 audit regressions."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
for directory in (ROOT, ROOT / "server", ROOT / "vision_base"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import smart_duplex_embodied_server as emb_srv
import smart_duplex_vision_server as vis_srv
from embodied_skill_runtime import visual_perception_v2 as perception
from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator, DAGNode
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.plan_compiler import PlanCompiler
from embodied_skill_runtime.proactive_agent import ProactiveController
from embodied_skill_runtime.voice_policy import parse_natural_identity_intent
from embodied_skill_runtime.voiceprint_fusion import AudioVisualIdentityFusion
from embodied_skill_runtime.world_memory import (
    HardwareStateBlackboard,
    TaskFrame,
    WorldBlackboard,
    WorldGraphStore,
    scope_private_actuator_fields,
)


class Round11ServerPrivacyTests(unittest.TestCase):
    def test_hardware_title_is_visible_only_to_its_owner_or_admin(self) -> None:
        hardware = {
            "actuators": {
                "media_state": "playing",
                "media_title": "owner supplied content",
                "_media_title_owner": "owner",
                "presentation_title": "unowned content",
            }
        }
        owner = scope_private_actuator_fields(hardware, "user", lambda pid: pid == "owner")["actuators"]
        peer = scope_private_actuator_fields(hardware, "user", lambda pid: False)["actuators"]
        admin = scope_private_actuator_fields(hardware, "admin", lambda pid: False)["actuators"]
        self.assertEqual(owner.get("media_title"), "owner supplied content")
        self.assertNotIn("presentation_title", owner)
        self.assertNotIn("_media_title_owner", owner)
        self.assertNotIn("media_title", peer)
        self.assertEqual(peer["media_state"], "playing")
        self.assertEqual(admin["presentation_title"], "unowned content")
        self.assertIn("_media_title_owner", hardware["actuators"])

    def test_inconsistent_snapshot_never_returns_a_payload(self) -> None:
        hub = emb_srv.EmbodiedRuntimeHub.__new__(emb_srv.EmbodiedRuntimeHub)
        current = 1
        hub.bb = SimpleNamespace(get_reset_generation=lambda: current, _resetting=False)
        hub.wg = SimpleNamespace(
            get_reset_epoch_generation_fast=lambda: 1,
            read_snapshot_with_gen=lambda read: (read(), 2),
        )
        hub.orch = SimpleNamespace(_resetting=False)

        def read_during_reset():
            nonlocal current
            current += 1
            return {"old_content": ["discard"]}

        with self.assertRaises(emb_srv.SnapshotResetInProgress):
            hub.capture_coherent_generations_and_read(read_during_reset)
        hub.bb._resetting = True
        reader = mock.Mock()
        with self.assertRaises(emb_srv.SnapshotResetInProgress):
            hub.capture_coherent_generations_and_read(reader)
        reader.assert_not_called()

    def test_cookie_snapshot_does_not_wait_for_sqlite_lock(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            manager = emb_srv.EmbodiedAuthManager(revocation_db_path=Path(folder) / "revocation.sqlite")
            try:
                _, cookie = manager.issue_session_cookie("owner", ttl_s=120)
                _, role, jti, expires, version = manager.verify_session_cookie_with_meta(cookie)
                with manager._revoked_lock:
                    self.assertTrue(manager.is_jti_active_cached(jti, expires, role, version))
                self.assertTrue(manager.revoke_cookie(cookie))
                self.assertFalse(manager.is_jti_active_cached(jti, expires, role, version))
                _, another_cookie = manager.issue_session_cookie("owner", ttl_s=120)
                _, role, jti, expires, version = manager.verify_session_cookie_with_meta(another_cookie)
                manager._revocation_snapshot = (0.0, {})
                self.assertFalse(manager.is_jti_active_cached(jti, expires, role, version))
            finally:
                manager._rev_conn.close()


class Round11AuthCloseTests(unittest.IsolatedAsyncioTestCase):
    async def test_output_revocation_closes_downstream_despite_upstream_error(self) -> None:
        session = emb_srv.EmbodiedDuplexSession.__new__(emb_srv.EmbodiedDuplexSession)
        session.loop = asyncio.get_running_loop()
        session.closed = False
        session._bg_tasks = set()
        session.engine = SimpleNamespace(active_sessions={session})
        session.hub = SimpleNamespace(unregister_session=mock.Mock())
        session.ws = SimpleNamespace(closed=False, close=mock.AsyncMock())
        session.close_upstream = mock.AsyncMock(side_effect=RuntimeError("upstream disconnected"))

        def reset_background_tasks():
            for task in session._bg_tasks:
                task.cancel()

        session.begin_session_reset = reset_background_tasks
        closing = session._schedule_auth_close("auth_revoked")
        self.assertIs(closing, session._schedule_auth_close("auth_revoked"))
        await closing
        session.ws.close.assert_awaited_once_with(code=4401, message=b"auth_revoked", drain=False)
        session.hub.unregister_session.assert_called_once_with(session)
        self.assertTrue(session.closed)
        self.assertNotIn(session, session.engine.active_sessions)


class SliceAVoiceAndBiometricsTests(unittest.IsolatedAsyncioTestCase):
    def _session(self, store: WorldGraphStore | None = None) -> emb_srv.EmbodiedDuplexSession:
        session = emb_srv.EmbodiedDuplexSession.__new__(emb_srv.EmbodiedDuplexSession)
        session.hub = SimpleNamespace(wg=store)
        session._reset_in_progress = False
        session._voice_mute_gen = 0
        session._reset_captured_tasks = []
        session._biometric_write_gate = threading.Lock()
        session._biometric_writes = set()
        session._reset_biometric_writes = {}
        return session

    def test_identity_deletion_requires_affirmative_directive(self) -> None:
        affirmative = parse_natural_identity_intent("请删除测试成员的人脸记忆")
        self.assertEqual(affirmative, {"action": "forget", "name": "测试成员"})
        for sentence in ("请不要帮我删除测试成员的人脸记忆", "删除测试成员的人脸记忆？"):
            with self.subTest(sentence=sentence):
                action = parse_natural_identity_intent(sentence)
                self.assertEqual((action or {}).get("action"), "forget_error")

    def test_forget_and_rebind_do_not_restore_old_voiceprint(self) -> None:
        with WorldGraphStore(":memory:") as store:
            voice = AudioVisualIdentityFusion(wg=store)
            person = store.upsert_person("Test member", [1.0, 0.0])
            peer = store.upsert_person("Other member", [0.0, 1.0])
            tracker = perception.SessionVisualTrackerV2(wg=store)
            tracker._anon_pool = {
                "anon_member": {"person_id": person["person_id"]},
                "anon_peer": {"person_id": peer["person_id"]},
            }
            with voice._lock:
                voice._update_anon_voice_locked("anon_member", voice_emb=[1.0, 0.0])
                voice._update_anon_voice_locked("anon_peer", voice_emb=[0.0, 1.0])

            def purge(ids: tuple[str, ...]) -> None:
                voice.evict_forgotten_persons(ids, tracker.evict_forgotten_persons(ids))

            store.set_person_forget_listener(purge)
            self.assertTrue(voice.migrate_anon_voice_to_person("anon_member", person["person_id"]))
            self.assertIsNone(voice.get_anon_voice_profile("anon_member"))
            self.assertTrue(store.forget_person(person["person_id"]))
            self.assertNotIn("anon_member", tracker._anon_pool)
            self.assertIsNotNone(voice.get_anon_voice_profile("anon_peer"))
            replacement = store.upsert_person("Test member", [1.0, 0.0])
            self.assertFalse(voice.migrate_anon_voice_to_person("anon_member", replacement["person_id"]))
            self.assertEqual(replacement["voice_centroid_count"], 0)

    def test_classified_text_cannot_clear_a_newer_mute(self) -> None:
        session = self._session()
        admitted_generation = session._voice_mute_gen
        session._set_voice_muted(True, mode="persistent")
        self.assertIsNone(session._commit_text_gate_mute(admitted_generation, False))
        self.assertTrue(session._is_voice_muted_now())
        wake_generation = session._voice_mute_gen
        self.assertGreater(session._commit_text_gate_mute(wake_generation, True), wake_generation)
        self.assertFalse(session._is_voice_muted_now())

    async def test_empty_turn_snapshot_cannot_replace_a_later_alert(self) -> None:
        session = vis_srv.DuplexSession.__new__(vis_srv.DuplexSession)
        alert = vis_srv.TurnPlayback(turn_id=4, priority_tag="P0")
        session.current_turn = alert
        session._cancel_active_turn_locked = mock.AsyncMock()
        await session._start_response_turn(None, "Earlier chat", [], expected_replace_turn_id=0)
        self.assertIs(session.current_turn, alert)
        self.assertEqual(session.current_turn.priority_tag, "P0")
        session._cancel_active_turn_locked.assert_not_awaited()

    def test_track_overlay_drops_conflicting_embeddings(self) -> None:
        tracker = perception.SessionVisualTrackerV2()
        bbox = [10, 10, 100, 100]
        tracker.push_frame(100.1, "test-frame", {"faces": [{"bbox": bbox, "embedding": [0.0, 1.0]}]})
        summary = {
            "summary_ts": 100.0,
            "people": [{"bbox": bbox, "_embedding": [1.0, 0.0], "is_active_speaker": True}],
        }
        with mock.patch.object(perception, "annotate_som_keyframe") as annotate:
            with mock.patch.object(perception, "compress_keyframe_b64", return_value="unannotated"):
                self.assertEqual(
                    tracker.select_keyframes(99.9, end_mono=100.2, annotate_som=True, summary=summary),
                    ["unannotated"],
                )
            annotate.assert_not_called()

    async def test_session_reset_rejects_stale_biometric_transactions(self) -> None:
        with WorldGraphStore(":memory:") as store:
            session = self._session(store)
            person = store.upsert_person("Test member", [1.0, 0.0])
            person_id = person["person_id"]
            admit = session._biometric_write_fence(0, 0)
            done = admit()
            self.assertIsNotNone(done)
            generation, _ = session.begin_session_reset()
            waiting = asyncio.create_task(session._wait_for_biometric_writes(generation))
            await asyncio.sleep(0)
            self.assertFalse(waiting.done())
            assert done is not None
            done()
            await waiting
            self.assertFalse(store.upsert_person("Stale", [0.0, 1.0], session_write_fence=admit)["ok"])
            self.assertFalse(store.update_person_voiceprint(person_id, [1.0, 0.0], session_write_fence=admit))
            self.assertFalse(store.forget_person(person_id, session_write_fence=admit))
            self.assertEqual(store.list_persons()[0]["voice_centroid_count"], 0)

    async def test_vision_debug_keeps_slot_until_worker_completes(self) -> None:
        entered = threading.Event()
        release = threading.Event()

        def classify(_prompt: str, _labels: tuple[int, ...]) -> tuple[str, dict[str, float], float]:
            entered.set()
            release.wait(timeout=2.0)
            return "A", {"A": 1.0}, 0.0

        with ThreadPoolExecutor(max_workers=1) as pool:
            engine = SimpleNamespace(fast_gpu_exec=pool, classify_user_prompt=classify)
            with mock.patch.dict("os.environ", {"VISION_MAX_DEBUG_INFLIGHT": "1", "VISION_ALLOW_UNAUTH_LOCAL": "0"}):
                app = vis_srv.create_app(engine)
            handler = next(route.handler for route in app.router.routes() if route.name is None and route.resource.canonical == "/classify_debug")
            req = SimpleNamespace(json=mock.AsyncMock(return_value={"user_prompt": "Test", "ai_speaking": False}))
            wait_for = asyncio.wait_for

            async def short_deadline(awaitable, timeout):
                return await wait_for(awaitable, timeout=0.01 if timeout == 10.0 else timeout)

            try:
                with mock.patch.object(vis_srv.asyncio, "wait_for", side_effect=short_deadline):
                    self.assertEqual((await handler(req)).status, 504)
                    self.assertTrue(entered.is_set())
                    self.assertEqual((await handler(req)).status, 429)
            finally:
                release.set()


class _SliceBOfflinePlanner:
    configured = False


class _SliceBSidePlanner:
    configured = True

    def chat_stream_lines(self, messages, on_line, **kwargs):
        self.messages = messages
        on_line(json.dumps({"type": "decision", "mode": "SIDE_QUERY"}))
        on_line(json.dumps({"type": "task", "tool": "query_hardware_state", "args": {"domains": "runtime"}}))
        return "", {"ok": True}


class TestRound11SliceBRuntime(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.wg = WorldGraphStore(Path(directory.name) / "world.sqlite")
        self.addCleanup(self.wg.close)
        self.hal = MockRobotHAL(speed_scale=0.04)
        self.hw = HardwareStateBlackboard()
        self.bb = WorldBlackboard(self.wg, self.hw)
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw, _SliceBOfflinePlanner())
        self.addCleanup(self.orch.shutdown)

    def wait_for(self, condition, timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() >= deadline:
                self.fail("Timed out waiting for mock runtime state")
            time.sleep(0.01)

    def test_side_query_scopes_telemetry_and_planner_context(self) -> None:
        planner = _SliceBSidePlanner()
        self.orch.llm = planner
        with self.orch._state_lock:
            self.orch.epoch_id = 1
            self.orch._record_epoch_owner_locked(1, "first", "user")
            self.hal.advance_epoch(1)
            self.orch.nodes["active"] = DAGNode(
                "active", "query_online_info", "private-task-marker", {"query": "private-argument-marker"},
                [], ["network"], 1, status="RUNNING", caller_principal_id="first",
            )
            self.orch.node_order.append("active")
        self.hal.update_runtime_overlay([], [
            {"id": "active", "tool": "query_online_info", "title": "private-task-marker",
             "owner_principal_id": "first", "epoch_id": 1},
        ])

        result = self.orch.handle_utterance(
            "查一下硬件状态", async_mode=False, caller_role="user", caller_principal_id="second",
        )

        self.assertEqual(result.get("mode"), "SIDE_QUERY")
        self.assertNotIn("private-task-marker", str(result))
        self.assertNotIn("private-task-marker", str(planner.messages))
        self.assertNotIn("private-argument-marker", str(planner.messages))
        own = self.orch.scope_hardware_snapshot(self.hal.get_hardware_snapshot().to_dict(), "user", "first")
        self.assertEqual(own["runtime"]["running_tasks"][0]["title"], "private-task-marker")

    def test_generic_media_resume_keeps_the_device_title_implicit(self) -> None:
        snapshot = {"actuators": {"media_title": "private-media-marker"}}
        _, tasks, _, _, _ = self.orch.planner.offline_fallback_plan("继续播放", [], snapshot)
        media = [task for task in tasks if task["tool"] == "media_player"]
        self.assertEqual([task["args"] for task in media], [{"action": "resume"}])

    def test_persistent_leases_guard_proactive_admission_and_follow_dispatch(self) -> None:
        self.orch.cleanup.acquire(0, "projector_on", caller_role="user", caller_principal_id="first")
        self.orch.cleanup.set_keep_alive({"projector_on"})
        result = self.orch.execute_proactive_tasks(
            "test", [{"tool": "projector_control", "args": {"power": "off"}}],
            caller_role="user", caller_principal_id="second",
        )
        self.assertEqual(result.get("dropped"), "persistent_lease_busy")
        self.assertEqual(self.orch.cleanup.get_lease_owner("projector_on"), ("user", "first"))

        self.orch.cleanup.discard("projector_on")
        self.orch.cleanup.acquire(0, "following", caller_role="user", caller_principal_id="first", lease_token=9)
        node = DAGNode(
            "edit", "modify_follow_speed", "edit", {"speed_mps": 0.45}, [], [], 0, caller_principal_id="second",
        )
        with patch.object(self.hal, "modify_follow", return_value={"ok": True}) as edit:
            self.assertTrue(self.orch._execute_node_work(node).get("forbidden"))
            edit.assert_not_called()
            node.caller_principal_id = "first"
            self.assertTrue(self.orch._execute_node_work(node)["ok"])
            edit.assert_called_once_with(0.45, epoch_id=0, expected_follow_token=9)

        self.orch.cleanup.acquire(0, "head_up", caller_role="user", caller_principal_id="first", lease_batch_id="batch")
        self.assertEqual(self.orch.cleanup.blocking_leases(
            {"head_up"}, "user", "first", non_preemptive=True, lease_batch_id="batch",
        ), set())
        self.assertEqual(self.orch.cleanup.blocking_leases(
            {"head_up"}, "user", "first", non_preemptive=True, lease_batch_id="other",
        ), {"head_up"})

    def test_pause_settles_proactive_batch_with_pending_members(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)
        terminal = []

        def wait_for_release(topic, query):
            entered.set()
            release.wait(4.0)
            return {"ok": True}

        with patch.object(self.hal, "query_online_info", side_effect=wait_for_release):
            result = self.orch.execute_proactive_tasks(
                "test", [
                    {"id": "a", "tool": "query_online_info"},
                    {"id": "b", "tool": "query_online_info", "depends_on": ["a"]},
                ],
                proactive_auth={"read_only_safe": True, "on_terminal_receipt": lambda ok, detail: terminal.append(ok)},
                caller_role="user", caller_principal_id="first",
            )
            try:
                self.assertTrue(result["ok"])
                self.assertTrue(entered.wait(3.0))
                self.orch._execute_pause_current("先停一下", caller_role="user", caller_principal_id="first")
                self.assertEqual(terminal, [False])
                self.assertEqual(self.orch._pa_batches, {})
            finally:
                release.set()

    def test_replacement_fitness_uses_the_successor_stop_receipt(self) -> None:
        self.orch.handle_utterance("做俯卧撑30个", async_mode=True, wait_ack_timeout=0.0)
        self.wait_for(lambda: self.hal.get_hardware_snapshot().actuators["fitness_state"] == "running")
        result = self.orch.handle_utterance("换成深蹲3个", async_mode=False, wait_timeout=5.0)
        self.assertEqual(result.get("mode"), "OVERRIDE_REPLACE")
        fit_nodes = [node for node in result["final"]["nodes"] if node["tool"] == "fitness_counter"]
        self.assertEqual([node["status"] for node in fit_nodes], ["DONE"])
        self.assertEqual(fit_nodes[0]["result"]["count"], 3)

    def test_due_reminder_retries_until_the_owner_queue_accepts_it(self) -> None:
        calls = []
        reminder = self.wg.add_reminder(
            "private reminder", due_at=100.0, caller_role="user", caller_principal_id="first",
        )

        def accept(text, meta, reset_gen):
            calls.append((text, meta))
            return len(calls) == 2

        def unexpected_model(*args):
            self.fail("Scheduled reminders must not invoke a reasoner")

        controller = ProactiveController(
            self.wg, self.bb, reasoner_fn=unexpected_model, reminder_enqueue=accept,
        )
        sessions = [
            {"session_id": "other", "principal_id": "second", "session_reset_gen": 6},
            {"session_id": "owner", "principal_id": "first", "session_reset_gen": 8},
        ]
        self.assertEqual(controller.poll_due_reminders(now=101.0, session_principals=sessions), [])
        self.assertEqual(self.wg.list_reminders(status="ACTIVE")[0]["id"], reminder["id"])
        delivered = controller.poll_due_reminders(now=102.0, session_principals=sessions)
        self.assertEqual(delivered[0]["result"]["action"], "SPOKEN")
        self.assertEqual(calls[0][1]["reminder_occurrence"], calls[1][1]["reminder_occurrence"])
        self.assertEqual(calls[1][1]["target_session_id"], "owner")
        self.assertEqual(calls[1][1]["target_session_reset_gen"], 8)
        self.assertEqual(self.wg.list_reminders(status="FIRED")[0]["id"], reminder["id"])
        self.assertEqual(controller.poll_due_reminders(now=120.0, session_principals=sessions), [])

    def test_abandoned_occurrence_claim_can_be_retried_after_expiry(self) -> None:
        reminder = self.wg.add_reminder("daily", due_at=100.0, repeat_rule="daily")
        first = self.wg.claim_due_reminders(now=101.0, for_delivery=True)[0]
        with WorldGraphStore(self.wg.db_path) as reopened:
            self.assertEqual(reopened.claim_due_reminders(now=102.0), [])
            second = reopened.claim_due_reminders(now=132.0, for_delivery=True)[0]
            self.assertFalse(reopened.finish_reminder_delivery(reminder["id"], first["_delivery_claim_id"], accepted=True, now=132.0))
            self.assertTrue(reopened.finish_reminder_delivery(reminder["id"], second["_delivery_claim_id"], accepted=True, now=132.0))
            self.assertEqual(reopened.list_reminders()[0]["due_at"], 86500.0)

    def test_retry_after_the_queue_accepted_does_not_emit_twice(self) -> None:
        self.wg.add_reminder("private reminder", due_at=100.0)
        controller = ProactiveController(self.wg, self.bb)
        with patch.object(self.wg, "finish_reminder_delivery", side_effect=RuntimeError("store unavailable")):
            with self.assertRaises(RuntimeError):
                controller.poll_due_reminders(now=101.0)
        self.assertEqual(len(controller.poll_due_reminders(now=132.0)), 1)
        reminder_events = [event for event in self.bb.snapshot()["proactive_events"] if event["kind"] == "PROACTIVE_SPEAK"]
        self.assertEqual(len(reminder_events), 1)

    def test_compiler_preserves_forward_edges_and_blocks_rejected_descendants(self) -> None:
        snap = self.hal.get_hardware_snapshot().to_dict()
        choices = [
            {"id": "leaf", "tool": "memory_query", "depends_on": ["middle"]},
            {"id": "middle", "tool": "query_hardware_state", "depends_on": ["root"]},
            {"id": "root", "tool": "unregistered", "depends_on": []},
            {"id": "independent", "tool": "query_online_info"},
        ]
        rejected = PlanCompiler.compile("test", choices, [], [], snap)
        self.assertEqual([task["id"] for task in rejected.tasks], ["independent"])
        choices[2]["tool"] = "run_hardware_self_check"
        admitted = PlanCompiler.compile("test", choices, [], [], snap)
        self.assertEqual([task["id"] for task in admitted.tasks], ["root", "middle", "leaf", "independent"])
        self.assertEqual(admitted.tasks[2]["depends_on"], ["middle"])

        snap["actuators"]["head_pitch_deg"] = 26
        alias_resolved = PlanCompiler.compile("test", [
            {"id": "camera", "tool": "camera_capture", "depends_on": ["head"]},
            {"id": "head", "tool": "head_control", "args": {"pitch_deg": 26}},
        ], [], [], snap)
        self.assertEqual([(task["id"], task["depends_on"]) for task in alias_resolved.tasks], [("camera", [])])

    def test_session_reset_settles_the_epoch_during_react_deliberation(self) -> None:
        decision_started = threading.Event()
        allow_decision = threading.Event()
        session_reset = threading.Event()
        self.addCleanup(allow_decision.set)

        def second_round(**kwargs):
            decision_started.set()
            allow_decision.wait(4.0)
            return {
                "action": "CONTINUE", "say": "stale round marker",
                "tasks": [{"id": "unexpected", "tool": "query_online_info"}],
            }

        with patch.object(self.orch.planner, "plan_react_next_step", side_effect=second_round):
            self.orch.handle_utterance(
                "帮我找一下眼镜落在哪儿了", async_mode=True, wait_ack_timeout=0.0,
                caller_role="user", caller_principal_id="first", session_id="session",
                origin_session_reset_gen=3, abort_check=session_reset.is_set,
            )
            try:
                self.assertTrue(decision_started.wait(3.0))
                epoch = self.orch.epoch_id
                session_reset.set()
                allow_decision.set()
                final = self.orch.wait_until_idle(timeout=3.0, expected_epoch=epoch)
                self.assertEqual(final.get("dropped"), "session_reset")
                self.assertFalse(self.orch.has_active_tasks())
                self.assertFalse(any("unexpected" in node_id for node_id in self.orch.nodes))
                self.assertNotIn("stale round marker", str(self.bb.snapshot()["proactive_events"]))
            finally:
                allow_decision.set()


class TestR11SliceCMemory(unittest.TestCase):
    def test_frame_transition_keeps_generation_from_before_reset(self) -> None:
        with WorldGraphStore(":memory:") as store:
            board = WorldBlackboard(store, HardwareStateBlackboard())
            frame = TaskFrame("frame", "user request", "USER_PAUSE", status="AWAITING_CONFIRM")
            board.push_task_frame(frame)
            original_lock = board._lock

            class ResetAfterUnlock:
                def __enter__(self) -> None:
                    original_lock.acquire()

                def __exit__(self, *_exc: object) -> None:
                    original_lock.release()
                    board._lock = original_lock
                    board.reset_runtime()

            with patch.object(board, "_lock", ResetAfterUnlock()):
                board.demote_awaiting_frames_to_dormant()
            self.assertEqual(store.load_resumable_task_frames(), [])
            board.update_task_frame(frame)
            self.assertEqual(store.load_resumable_task_frames(), [])

    def test_object_relearn_rejects_delayed_explicit_replay(self) -> None:
        with WorldGraphStore(":memory:") as store:
            old = time.time() - 60
            store.upsert_object_location("钥匙", "客厅", event_ts=old)
            store.enqueue_memory_event(
                "dialogue_turn",
                {"text": "钥匙平时放在客厅玄关柜", "caller_role": "admin"},
                ts=old + 1,
            )
            self.assertTrue(store.forget_object_location("钥匙"))
            self.assertTrue(store.upsert_object_location("钥匙", "书房", spot_detail="抽屉")["ok"])
            result = AsyncMemoryProcessor(store, use_llm=False).process_pending_batch()
            self.assertEqual(result["processed"], 1)
            saved = store.list_object_locations()[0]
            self.assertEqual((saved["room_name"], saved["spot_detail"]), ("书房", "抽屉"))

    def test_legacy_object_rows_use_updated_at_as_watermark(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.sqlite"
            now = time.time()
            conn = sqlite3.connect(path)
            try:
                conn.execute(
                    "CREATE TABLE object_locations (object_name TEXT PRIMARY KEY, room_name TEXT NOT NULL, "
                    "spot_detail TEXT DEFAULT '', owner_person_id TEXT DEFAULT '', source TEXT NOT NULL, "
                    "authority_rank INTEGER NOT NULL DEFAULT 2, status TEXT NOT NULL DEFAULT 'VERIFIED', "
                    "confidence REAL NOT NULL DEFAULT 0.85, evidence_count INTEGER NOT NULL DEFAULT 1, "
                    "verified_at REAL DEFAULT 0.0, updated_at REAL NOT NULL, conflict_value TEXT DEFAULT '')"
                )
                conn.execute(
                    "INSERT INTO object_locations (object_name, room_name, source, updated_at) VALUES (?, ?, ?, ?)",
                    ("keys", "study", "user_explicit", now),
                )
                conn.commit()
            finally:
                conn.close()
            with WorldGraphStore(path) as store:
                stale = store.upsert_object_location("keys", "other room", event_ts=now - 1)
                self.assertEqual(stale["rejected"], "stale_event_ts")
                self.assertEqual(store.list_object_locations()[0]["room_name"], "study")

    def test_retry_rolls_back_all_patches_for_one_event(self) -> None:
        with WorldGraphStore(":memory:") as store:
            principal = "resident"
            event_id = store.enqueue_memory_event(
                "dialogue_turn",
                {
                    "text": "我膝盖不太舒服",
                    "speaker": principal,
                    "caller_principal_id": principal,
                    "caller_role": "user",
                },
            )
            store.enqueue_memory_event("proactive_note", {"summary": "unrelated observation"})
            proc = AsyncMemoryProcessor(store, use_llm=False)
            add_episode = store.add_episode

            def fail_health_episode(summary: str, **kwargs: object) -> str:
                if "膝盖" in summary:
                    raise sqlite3.IntegrityError("transient write failure in the second patch")
                return add_episode(summary, **kwargs)

            with patch.object(store, "add_episode", side_effect=fail_health_episode):
                self.assertEqual(proc.process_pending_batch()["processed"], 1)
            self.assertIsNone(store.get_person_profile(principal))
            self.assertEqual([e["id"] for e in store.fetch_pending_inbox_events()], [event_id])
            self.assertEqual(proc.process_pending_batch()["processed"], 1)
            attributes = store.list_person_attributes(principal)
            self.assertEqual(len(attributes), 1)
            self.assertEqual(attributes[0]["evidence_count"], 1)
            summaries = [e["summary"] for e in store.list_recent_episodes()]
            self.assertEqual(summaries.count("unrelated observation"), 1)
            self.assertEqual(sum("膝盖" in summary for summary in summaries), 1)

    def test_coalesced_failure_isolated_on_retry(self) -> None:
        with WorldGraphStore(":memory:") as store:
            store.enqueue_memory_event("context_event", {"summary": "valid record"})
            failed_id = store.enqueue_memory_event("context_event", {"summary": "failing record"})
            proc = AsyncMemoryProcessor(store, use_llm=False)
            add_episode = store.add_episode

            def consolidate(events: list[dict], **_scope: object) -> tuple[list[dict], None]:
                return [
                    {"op": "ADD_EPISODE", "summary": event["payload"]["summary"]}
                    for event in events
                ], None

            def maybe_fail(summary: str, **kwargs: object) -> str:
                if summary == "failing record":
                    raise sqlite3.IntegrityError("failed write")
                return add_episode(summary, **kwargs)

            with (
                patch.object(proc, "_consolidate_semantic_batch", side_effect=consolidate),
                patch.object(store, "add_episode", side_effect=maybe_fail),
            ):
                self.assertEqual(proc.process_pending_batch()["processed"], 0)
                self.assertEqual(store.list_recent_episodes(), [])
                self.assertEqual(proc.process_pending_batch()["processed"], 1)
            self.assertEqual([e["summary"] for e in store.list_recent_episodes()], ["valid record"])
            self.assertEqual([e["id"] for e in store.fetch_pending_inbox_events()], [failed_id])

    def test_old_forget_preserves_newer_data_and_same_batch_remember(self) -> None:
        with WorldGraphStore(":memory:") as store:
            principal = "resident"
            owner = {"caller_principal_id": principal, "caller_role": "user"}
            base = time.time() - 30
            store.enqueue_memory_event(
                "dialogue_turn", {**owner, "text": "忘掉我不吃辣", "speaker": principal}, ts=base,
            )
            store.upsert_person_attribute(principal, "饮食", "不吃辣", event_ts=base + 1, **owner)
            store.upsert_scene_preference("welcome", "habit", "不吃辣", owner_scope=principal, event_ts=base + 1)
            store.add_episode("之前不吃辣", source_event_ts=base - 1, owner_principal_id=principal)
            store.add_episode("现在不吃辣", source_event_ts=base + 1, owner_principal_id=principal)
            store.enqueue_memory_event(
                "dialogue_turn", {**owner, "text": "忘掉我的雨伞", "speaker": principal}, ts=base + 2,
            )
            store.enqueue_memory_event(
                "dialogue_turn", {**owner, "text": "记住我的雨伞放在门口", "speaker": principal}, ts=base + 3,
            )
            self.assertEqual(AsyncMemoryProcessor(store, use_llm=False).process_pending_batch()["processed"], 3)
            self.assertEqual(store.list_person_attributes(principal)[0]["attr_value"], "不吃辣")
            self.assertEqual(store.get_scene_preferences("welcome", owner_scope=principal)["habit"]["value"], "不吃辣")
            summaries = [e["summary"] for e in store.list_recent_episodes()]
            self.assertIn("现在不吃辣", summaries)
            self.assertNotIn("之前不吃辣", summaries)
            self.assertTrue(any("雨伞放在门口" in summary for summary in summaries))

    def test_stale_non_admin_revoke_cleanup_cannot_write_in_new_epoch(self) -> None:
        with WorldGraphStore(":memory:") as store:
            old_reset_gen = store.get_reset_epoch_generation()
            store.reset_learned_memory()
            principal = "resident"
            store.upsert_scene_preference("lighting", "habit", "暖光", owner_scope=principal)
            store.add_episode("暖光", owner_principal_id=principal)
            result = store.forget_matching_memory_by_text(
                "暖光",
                reason="autonomy_revoke",
                caller_principal_id=principal,
                caller_role="user",
                expected_mem_reset_gen=old_reset_gen,
            )
            self.assertEqual((result["scene_prefs_deleted"], result["episodes_deleted"]), (0, 0))
            self.assertEqual(store.get_scene_preferences("lighting", owner_scope=principal)["habit"]["value"], "暖光")
            self.assertEqual([e["summary"] for e in store.list_recent_episodes()], ["暖光"])
            self.assertFalse(store.is_tombstoned("episode_kw", principal, "暖光"))


if __name__ == "__main__":
    unittest.main()
