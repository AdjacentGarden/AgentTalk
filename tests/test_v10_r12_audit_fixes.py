"""Round-12 P0/P1 audit regressions."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock
from unittest.mock import Mock, patch

from aiohttp import WSMsgType

ROOT = Path(__file__).resolve().parent.parent
for directory in (ROOT, ROOT / "server", ROOT / "vision_base"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import smart_duplex_embodied_server as emb_srv
import smart_duplex_vision_server as vis_srv
from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.proactive_agent import ProactiveController, ProactiveDecision
from embodied_skill_runtime.visual_perception_v2 import SessionVisualTrackerV2
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, ProactiveEvent, ReminderDispatch, WorldBlackboard, WorldGraphStore
from scripts import https_proxy_18428 as proxy_mod


class Round12EnrollmentTests(unittest.TestCase):
    def test_old_photo_enrollment_cannot_reverse_completed_deletion(self) -> None:
        with WorldGraphStore(":memory:") as store:
            sample = [1.0, 0.0]
            previous = store.upsert_person("Member", sample)
            original_gen = store.get_person_forget_state()[0]
            self.assertTrue(store.forget_person(previous["person_id"]))
            rejected = store.upsert_person("Member", sample, expected_person_forget_gen=original_gen)
            self.assertEqual(rejected.get("aborted"), "person_forgotten_during_enrollment")
            self.assertEqual(store.list_persons(), [])
            new_gen = store.get_person_forget_state()[0]
            fresh = store.upsert_person("Member", sample, expected_person_forget_gen=new_gen)
            self.assertTrue(fresh.get("person_id"))

    def test_invalid_unicode_credential_is_rejected(self) -> None:
        self.assertFalse(emb_srv._secure_string_equal("未配置", "expected"))
        self.assertFalse(emb_srv._secure_string_equal(chr(0xD800), "expected"))
        self.assertTrue(emb_srv._secure_string_equal("expected", "expected"))

    def test_expired_authority_is_rechecked_at_profile_write(self) -> None:
        with WorldGraphStore(":memory:") as store:
            current = store.upsert_person("Existing member", [1.0, 0.0])
            rejected = store.upsert_person("Another member", [0.0, 1.0], authorization_check=lambda: False)
            self.assertEqual(rejected.get("aborted"), "authentication_expired")
            self.assertFalse(store.forget_person(current["person_id"], authorization_check=lambda: False))
            self.assertEqual([p["person_id"] for p in store.list_persons()], [current["person_id"]])


class Round12TransportLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_incomplete_upstream_read_obeys_proxy_response_deadline(self) -> None:
        async def delayed_body(_size):
            await asyncio.Future()
            yield b"response"

        upstream = SimpleNamespace(status=200, headers={}, content=SimpleNamespace(iter_chunked=delayed_body))
        exchange = mock.MagicMock()
        exchange.__aenter__.return_value = upstream
        downstream = SimpleNamespace(
            prepare=mock.AsyncMock(),
            force_close=mock.Mock(),
        )
        transport = SimpleNamespace(abort=mock.Mock())
        req = SimpleNamespace(
            headers={},
            rel_url="/health",
            path="/health",
            host="localhost",
            scheme="https",
            method="GET",
            transport=transport,
            content=SimpleNamespace(read=mock.AsyncMock(return_value=b"")),
            app={"http_session": SimpleNamespace(request=mock.Mock(return_value=exchange))},
        )
        with (
            mock.patch.object(proxy_mod.web, "StreamResponse", return_value=downstream),
            mock.patch.object(proxy_mod, "PROXY_DOWNSTREAM_WRITE_TIMEOUT_S", 0.02),
        ):
            result = await asyncio.wait_for(proxy_mod.proxy_http(req), timeout=0.5)
        self.assertIs(result, downstream)
        transport.abort.assert_called_once_with()

    async def test_invalid_debug_prompt_is_rejected_before_inference(self) -> None:
        app = emb_srv.create_embodied_app(SimpleNamespace(), SimpleNamespace())
        handler = next(route.handler for route in app.router.routes() if route.resource.canonical == "/classify_debug")
        for body in ({"text": "普通命令", "visual_meta": "camera"}, {"user_prompt": "incomplete prompt"}):
            request = SimpleNamespace(json=mock.AsyncMock(return_value=body))
            response = await handler(request)
            self.assertEqual(response.status, 400)

    async def test_proxy_closes_both_relay_directions_when_one_write_stalls(self) -> None:
        class Endpoint:
            def __init__(self, message=None):
                self.message = message
                self.close_code = None
                self.write_started = False
                self.protocol = None

            async def __aiter__(self):
                if self.message is not None:
                    yield self.message
                await asyncio.Future()

            async def send_str(self, _text):
                self.write_started = True
                await asyncio.Future()

            async def prepare(self, _request):
                return None

            async def close(self, *, code):
                self.close_code = code

        upstream = Endpoint(SimpleNamespace(type=WSMsgType.TEXT, data="ordinary state frame"))
        downstream = Endpoint()
        request = SimpleNamespace(
            headers={},
            rel_url="/ws",
            path="/ws",
            host="localhost",
            scheme="https",
            app={"ws_session": SimpleNamespace(ws_connect=mock.AsyncMock(return_value=upstream))},
        )
        with (
            mock.patch.object(proxy_mod.web, "WebSocketResponse", return_value=downstream) as upgrade,
            mock.patch.object(proxy_mod, "PROXY_DOWNSTREAM_WRITE_TIMEOUT_S", 0.02),
        ):
            result = await asyncio.wait_for(proxy_mod.proxy_ws(request), timeout=0.5)
        self.assertIs(result, downstream)
        self.assertEqual(upgrade.call_args.kwargs["protocols"], ())
        self.assertTrue(downstream.write_started)
        self.assertEqual(downstream.close_code, 1011)
        self.assertEqual(upstream.close_code, 1011)

    async def test_pending_handshake_reserves_and_returns_a_session_slot(self) -> None:
        with mock.patch.dict(os.environ, {"EMBODIED_MAX_WS_SESSIONS": "1"}):
            app = emb_srv.create_embodied_app(SimpleNamespace(active_sessions=set()), SimpleNamespace())
        handler = next(route.handler for route in app.router.routes() if route.method == "GET" and route.resource.canonical == "/ws")
        entered = asyncio.Event()

        async def prepare(_request):
            entered.set()
            await asyncio.Future()

        response = SimpleNamespace(prepare=prepare)
        with mock.patch.object(emb_srv.web, "WebSocketResponse", return_value=response):
            first = asyncio.create_task(handler(None))
            try:
                await asyncio.wait_for(entered.wait(), timeout=0.5)
                refused = await asyncio.wait_for(handler(None), timeout=0.5)
                self.assertEqual(refused.status, 503)
            finally:
                first.cancel()
                await asyncio.gather(first, return_exceptions=True)
            entered.clear()
            next_handshake = asyncio.create_task(handler(None))
            try:
                await asyncio.wait_for(entered.wait(), timeout=0.5)
            finally:
                next_handshake.cancel()
                await asyncio.gather(next_handshake, return_exceptions=True)


class SliceAQwenResponseTests(unittest.IsolatedAsyncioTestCase):
    def _pipeline_session(self, session_type):
        session = session_type.__new__(session_type)
        session.loop = asyncio.get_running_loop()
        session.closed = False
        session.video_enabled = False
        session.engine = SimpleNamespace(cpu_exec=None)
        session.hub = SimpleNamespace(
            wg=None, bb=SimpleNamespace(get_reset_generation=lambda: 0),
        )
        session.qwen_turn_lock = asyncio.Lock()
        session.qwen_idle_event = asyncio.Event()
        session.qwen_idle_event.set()
        session.qwen_in_flight = False
        session.qwen_cancel_requested = False
        session._qwen_attempt_seq = 0
        session._qwen_active_conn_gen = 1
        session._poisoned_conn_gens = set()
        session.ensure_upstream = mock.AsyncMock(return_value=1)
        session.close_upstream = mock.AsyncMock()
        session.send_json = mock.AsyncMock()
        session._build_qwen_instructions = mock.Mock(return_value="mock instructions")
        return session

    async def test_stream_overflow_recycles_each_pipeline_attempt_and_reports_terminal_error(self):
        async def upstream_events():
            events = (
                {"type": "response.created", "response": {"id": "mock-response"}},
                {"type": "response.audio_transcript.delta", "response_id": "mock-response", "delta": "one"},
                {"type": "response.audio_transcript.delta", "response_id": "mock-response", "delta": "two"},
            )
            for event in events:
                yield SimpleNamespace(type=vis_srv.WSMsgType.TEXT, data=json.dumps(event))

        for session_type in (vis_srv.DuplexSession, emb_srv.EmbodiedDuplexSession):
            with self.subTest(session_type=session_type.__name__):
                session = self._pipeline_session(session_type)
                turn = vis_srv.TurnPlayback(turn_id=1)

                async def send(payload, **_):
                    if payload["type"] == "response.create":
                        await session._qwen_rx_loop(upstream_events(), conn_gen=1)

                session._qwen_send_json = mock.AsyncMock(side_effect=send)
                with mock.patch.object(vis_srv, "QWEN_RESPONSE_MAX_BYTES", 140):
                    if session_type is vis_srv.DuplexSession:
                        with mock.patch.object(vis_srv, "prepare_qwen_pcm16", return_value=b""):
                            await session._run_turn_pipeline(turn, None, "hello", [])
                    else:
                        await session._run_text_turn_pipeline(turn, "hello")

                session.close_upstream.assert_awaited_once_with(only_conn_gen=1, expected_attempt_id=1)
                self.assertEqual(session._poisoned_conn_gens, {1})
                self.assertIsNone(session.active_turn_queue)
                self.assertFalse(turn.generating)
                terminal = session.send_json.await_args.args[0]
                self.assertEqual(terminal["type"], "error")
                self.assertTrue(terminal["terminal"])

    async def test_absolute_deadline_covers_a_blocked_playout_consumer(self):
        session = self._pipeline_session(vis_srv.DuplexSession)
        queue = vis_srv.QwenResponseQueue()
        queue.offer({"type": "response.audio.delta", "delta": "AA=="}, "mock audio")
        playout_entered = asyncio.Event()
        playout_finished = asyncio.Event()

        async def wait_for_playout(*_):
            playout_entered.set()
            try:
                await asyncio.Future()
            finally:
                playout_finished.set()

        session._emit_qwen_pcm = wait_for_playout
        with mock.patch.object(vis_srv, "QWEN_RESPONSE_DEADLINE_S", 0.04):
            with self.assertRaises(vis_srv.QwenResponseLimitError):
                await session._wait_for_qwen_response(vis_srv.TurnPlayback(turn_id=1), queue)
        self.assertTrue(playout_entered.is_set())
        self.assertTrue(playout_finished.is_set())

    async def test_limited_queue_preserves_lifecycle_signals(self):
        queue = vis_srv.QwenResponseQueue()
        with mock.patch.object(vis_srv, "QWEN_RESPONSE_MAX_EVENTS", 1):
            self.assertTrue(queue.offer({"type": "delta"}, "first"))
            self.assertFalse(queue.offer({"type": "delta"}, "second"))
            self.assertTrue(queue.overflow.done())
            self.assertEqual(queue.qsize(), 1)
            queue.put_nowait({"type": "_turn_cancelled"})
            self.assertEqual(queue.get_nowait()["type"], "delta")
            self.assertEqual(queue.get_nowait()["type"], "_turn_cancelled")


class SliceASessionFenceTests(unittest.IsolatedAsyncioTestCase):
    def _session(self):
        session = emb_srv.EmbodiedDuplexSession.__new__(emb_srv.EmbodiedDuplexSession)
        session.loop = asyncio.get_running_loop()
        session.session_id = "mock-session"
        session.closed = False
        session.engine = SimpleNamespace(cpu_exec=None)
        session.hub = SimpleNamespace(
            bb=SimpleNamespace(get_reset_generation=lambda: 0),
            wg=None,
        )
        session.session_reset_gen = 0
        session.turn_counter = 0
        session.video_enabled = False
        session.history = []
        session._reset_in_progress = False
        session._turn_switch_lock = asyncio.Lock()
        session._voice_mute_gen = 0
        session._turn_tasks = set()
        return session

    async def test_biometric_admission_checks_current_authorization(self):
        session = self._session()
        session._biometric_write_gate = threading.Lock()
        session._biometric_writes = set()
        session.is_auth_valid = mock.Mock(return_value=True)
        with WorldGraphStore(":memory:") as store:
            session.hub.wg = store
            admit = session._biometric_write_fence(0, 0)
            session.is_auth_valid.return_value = False
            saved = store.upsert_person("Mock member", [1.0, 0.0], session_write_fence=admit)
            self.assertFalse(saved["ok"])
            self.assertEqual(store.list_persons(), [])

    async def test_reminder_waits_until_session_arbiter_is_running(self):
        session = self._session()
        session._arbiter_task = None
        session.ws = SimpleNamespace(closed=False)
        session.principal_id = "member"
        session._arbiter_heap = []
        session._arbiter_seq = 0
        session._arbiter_wake = asyncio.Event()
        dispatch = ReminderDispatch(threading.Event())
        metadata = {
            "target_session_id": session.session_id,
            "target_principal_id": session.principal_id,
            "target_session_reset_gen": 0,
            "reminder_occurrence": "test-occurrence",
        }

        self.assertFalse(session._accept_due_reminder("Reminder", metadata, 0, dispatch=dispatch))
        self.assertEqual(session._arbiter_heap, [])
        session._arbiter_task = asyncio.get_running_loop().create_future()
        self.assertTrue(session._accept_due_reminder("Reminder", metadata, 0, dispatch=dispatch))
        self.assertEqual(len(session._arbiter_heap), 1)
        session._arbiter_task.cancel()

    async def test_popped_arbiter_event_cannot_join_new_generation(self):
        session = self._session()
        session.hub.orch = SimpleNamespace(epoch_id=0)
        session._arbiter_wake = asyncio.Event()
        session._arbiter_heap = [(0, 1, ProactiveEvent(
            seq=1, ts=0.0, kind="HW_ALERT", text="Mock announcement", priority="P0",
        ))]
        session.in_speech = False
        session.qwen_in_flight = False
        session._run_text_turn_pipeline = mock.AsyncMock()
        entered = asyncio.Event()
        finished = asyncio.Event()
        start = session._start_text_turn

        async def start_after_lock(prompt, **kwargs):
            entered.set()
            await start(prompt, **kwargs)
            finished.set()

        session._start_text_turn = start_after_lock
        session._arbiter_wake.set()
        async with session._turn_switch_lock:
            arbiter = asyncio.create_task(session._arbiter_loop())
            await asyncio.wait_for(entered.wait(), timeout=1.0)
            session.session_reset_gen += 1
        try:
            await asyncio.wait_for(finished.wait(), timeout=1.0)
            self.assertEqual(session.turn_counter, 0)
            session._run_text_turn_pipeline.assert_not_called()
        finally:
            session.closed = True
            session._arbiter_wake.set()
            await arbiter

    async def test_prompt_identity_is_fenced_at_build_and_socket_send(self):
        session = self._session()
        forget_state = (5, 0)
        session.hub.wg = SimpleNamespace(get_person_forget_state=lambda: forget_state)
        session.qwen_send_lock = asyncio.Lock()
        session.qwen_ws = SimpleNamespace(closed=False, send_json=mock.AsyncMock())
        turn = vis_srv.TurnPlayback(turn_id=1, person_forget_gen=5)

        def build(_has_visual, **_):
            nonlocal forget_state
            forget_state = (6, 0)
            return "mock captured identity"

        session._build_qwen_instructions = build
        with self.assertRaises(vis_srv.QwenTurnStale):
            session._build_turn_qwen_instructions(False, turn)

        forget_state = (5, 0)
        async with session.qwen_send_lock:
            task = asyncio.create_task(session._qwen_send_json({"type": "session.update"}, turn=turn))
            await asyncio.sleep(0)
            forget_state = (6, 0)
        with self.assertRaises(vis_srv.QwenTurnStale):
            await task
        session.qwen_ws.send_json.assert_not_awaited()

    def _mock_socket_context(self):
        session = self._session()
        incoming = asyncio.Queue()
        ready = asyncio.Event()

        class Downstream:
            closed = False
            prepare = mock.AsyncMock()
            close = mock.AsyncMock()

            async def receive(self, **_):
                await asyncio.Future()

            def __aiter__(self):
                return self

            async def __anext__(self):
                return await incoming.get()

        async def send(payload, **_):
            if payload["type"] == "ready":
                ready.set()
            return True

        session.ws = Downstream()
        session.send_json = send
        session.open_upstream = mock.AsyncMock()
        session.close_upstream = mock.AsyncMock()
        session.start_background_loops = mock.Mock()
        session.stop_background_loops = mock.AsyncMock()
        session._pending_tasks = set()
        session._vision_tasks = set()
        session._cancel_tasks = set()
        session._bg_tasks = set()
        session._dispatch_from_5state = mock.AsyncMock()
        session.hub.instance_id = "mock-instance"
        session.hub.register_session = mock.Mock()
        session.hub.unregister_session = mock.Mock()
        session.hub.hal = SimpleNamespace(backend_name="offline-fake")
        session.hub.hw_bb = SimpleNamespace(snapshot=lambda: {})
        session.hub.orch = SimpleNamespace(
            has_active_tasks=lambda: False, cleanup=SimpleNamespace(has_active_leases=lambda: False),
        )
        session.hub.bb.has_resumable_frame = mock.Mock(return_value=False)
        session.hub.current_gate_task_state = lambda *_: "无"
        session.engine.active_sessions = set()
        session.engine.fast_gpu_exec = None
        session.engine.qwen_model = ""
        session.engine.qwen_voice = ""
        session.video_enabled = False

        app = emb_srv.create_embodied_app(session.engine, session.hub)
        handler = next(route.handler for route in app.router.routes() if route.resource.canonical == "/ws")
        request = SimpleNamespace(query={"video": "0"}, transport=None, get=lambda _key: None)
        return session, handler, request, incoming, ready

    async def test_queued_text_cannot_replace_an_alert_started_during_classification(self):
        session, handler, request, incoming, ready = self._mock_socket_context()
        started = asyncio.Event()
        release = threading.Event()

        def classify(**_):
            session.loop.call_soon_threadsafe(started.set)
            if not release.wait(1.0):
                raise TimeoutError("test classifier did not receive release")
            return "C", {"C": 1.0, "K": 0.0}, 0.0

        session.engine.classify_gate_5state = classify
        with (
            mock.patch.object(emb_srv.web, "WebSocketResponse", return_value=session.ws),
            mock.patch.object(emb_srv, "EmbodiedDuplexSession", return_value=session),
            mock.patch.object(emb_srv.IntentRouter, "apply_gate_5state_post_guard", return_value=("C", "")),
        ):
            task = asyncio.create_task(handler(request))
            try:
                await asyncio.wait_for(ready.wait(), timeout=1.0)
                incoming.put_nowait(SimpleNamespace(
                    type=vis_srv.WSMsgType.TEXT,
                    data=json.dumps({"type": "text_utterance", "text": "Hello"}),
                ))
                await asyncio.wait_for(started.wait(), timeout=1.0)
                session.current_turn = vis_srv.TurnPlayback(turn_id=4, priority_tag="P0")
                text_queue = session._text_queue
                release.set()
                await asyncio.wait_for(text_queue.join(), timeout=1.0)
                session._dispatch_from_5state.assert_not_awaited()
                self.assertEqual(session.current_turn.turn_id, 4)
            finally:
                release.set()
                incoming.put_nowait(SimpleNamespace(type=vis_srv.WSMsgType.CLOSE))
                await asyncio.wait_for(task, timeout=1.0)

    async def test_normal_disconnect_cancels_its_temporary_mute_timer(self):
        session, handler, request, incoming, ready = self._mock_socket_context()
        with mock.patch.object(emb_srv.web, "WebSocketResponse", return_value=session.ws), mock.patch.object(
            emb_srv, "EmbodiedDuplexSession", return_value=session,
        ):
            task = asyncio.create_task(handler(request))
            try:
                await asyncio.wait_for(ready.wait(), timeout=1.0)
                session._set_voice_muted(True, mode="temporary", ttl_s=60)
                timer = session._mute_expiry_task
            finally:
                incoming.put_nowait(SimpleNamespace(type=vis_srv.WSMsgType.CLOSE))
                await asyncio.wait_for(task, timeout=1.0)
        self.assertTrue(timer.cancelled())
        self.assertIsNone(session._mute_expiry_task)


class SliceAPerceptionConfidenceTests(unittest.TestCase):
    def test_blurred_close_face_stays_low_in_summary_and_lip_timeline(self):
        tracker = SessionVisualTrackerV2()
        for index in range(6):
            tracker.push_frame(10.0 + 0.1 * index, "", {
                "img_w": 320, "n_faces": 1, "faces": [{
                    "bbox": [10, 10, 130, 130],
                    "face_px": 120,
                    "score": 0.99,
                    "vis_tier": "LOW",
                    "yaw_deg": 3,
                    "inner_mar": 0.10 + 0.03 * index,
                    "outer_mar": 0.08 + 0.03 * index,
                    "embedding": [1.0, 0.0],
                }],
            })
        summary = tracker.get_summary(start_mono=10.0, end_mono=10.6)
        self.assertEqual(summary["vis_tier"], "LOW")
        self.assertEqual(summary["pose"], "未知")
        self.assertEqual(summary["lip"], "未知")
        self.assertEqual(tracker.get_lip_timeline(start_mono=10.0, end_mono=10.6), [])


class OfflinePlanner:
    configured = False


class SliceBRegressions(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.wg = WorldGraphStore(Path(temp.name) / "world.sqlite")
        self.addCleanup(self.wg.close)
        self.hal = MockRobotHAL(speed_scale=0.03)
        self.hw = HardwareStateBlackboard()
        self.bb = WorldBlackboard(self.wg, self.hw)
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw, OfflinePlanner())
        self.addCleanup(self.orch.shutdown)

    def wait_for(self, condition) -> None:
        deadline = time.monotonic() + 3.0
        while not condition():
            if time.monotonic() >= deadline:
                self.fail("Mock worker did not reach the expected state")
            time.sleep(0.005)

    def test_pause_authorizes_persistent_leases_while_caller_owns_current_work(self) -> None:
        with self.orch._state_lock:
            self.orch.cleanup.acquire(0, "media_playing", caller_role="user", caller_principal_id="first")
            self.orch.epoch_id = self.hal.advance_epoch(1)
            self.orch.cleanup.advance_epoch(1)
            self.orch.record_epoch_owner(1, "second")
            node = self.orch._make_dag_node(
                {"id": "current", "tool": "memory_query"}, 0, 1,
                caller_role="user", caller_principal_id="second",
            )
            node.status = "RUNNING"
            self.orch.nodes[node.id] = node
            self.orch.node_order.append(node.id)
            with patch.object(self.hal, "stop_motion") as stop, patch.object(self.hal, "media_set") as media:
                result = self.orch._execute_pause_current("Pause", caller_role="user", caller_principal_id="second")
                self.assertEqual(result.get("mode"), "PAUSE_FORBIDDEN")
                stop.assert_not_called()
                media.assert_not_called()
            self.assertEqual(self.orch.epoch_id, 1)
            self.assertEqual(self.orch.cleanup.get_lease_owner("media_playing"), ("user", "first"))

    def test_owned_node_status_omits_internal_authorization(self) -> None:
        with self.orch._state_lock:
            node = self.orch._make_dag_node(
                {"id": "read", "tool": "query_hardware_state"}, 0, 0,
                origin_proactive=True, caller_role="user", caller_principal_id="owner",
                proactive_auth={"read_only_safe": True, "context": {"hardware": "internal marker"}},
            )
            self.orch.nodes[node.id] = node
            self.orch.node_order.append(node.id)
            for role in ("user", "admin"):
                public = self.orch.get_dag_snapshot(role, "owner")["nodes"][0]
                self.assertEqual(public["id"], node.id)
                self.assertNotIn("proactive_auth", public)
                self.assertNotIn("internal marker", json.dumps(public))
            self.assertIn("context", node.proactive_auth)

    def test_selective_cancellation_leaves_the_successor_generation_valid(self) -> None:
        with self.orch._state_lock:
            ep = self.orch.epoch_id = self.hal.advance_epoch(1)
            self.orch.cleanup.advance_epoch(ep)
            for node_id, count in (("first", 45), ("second", 1)):
                node = self.orch._make_dag_node(
                    {"id": node_id, "tool": "fitness_counter", "args": {"target_count": count}}, 0, ep,
                    caller_role="admin",
                )
                self.orch.nodes[node_id] = node
                self.orch.node_order.append(node_id)

        self.wait_for(lambda: self.hal.get_hardware_snapshot().actuators["fitness_state"] == "running")
        original_tokens = (self.hal.get_chassis_stop_token(), self.hal.get_fitness_cancel_token())
        result = self.orch._execute_partial_cancel("Cancel the current branch", cancel_node_ids=["first"])
        self.assertEqual(result["cancelled_ids"], ["first"])
        final = self.orch.wait_until_idle(timeout=3.0, expected_epoch=ep)
        self.assertFalse(final.get("timeout"), final)
        nodes = {node["id"]: node for node in final["nodes"]}
        self.assertEqual(nodes["first"]["status"], "CANCELLED")
        self.assertEqual(nodes["second"]["status"], "DONE")
        self.assertEqual(nodes["second"]["result"]["count"], 1)
        self.assertEqual((self.hal.get_chassis_stop_token(), self.hal.get_fitness_cancel_token()), original_tokens)

    def test_proposal_execution_carries_a_live_session_check(self) -> None:
        session_generation = 5
        self.bb.set_pending_proposal(
            proposal_id="proposal", summary="A useful reminder", goal_text="A useful reminder",
            session_id="owner-session", session_reset_gen=session_generation, owner_principal_id="owner",
        )
        forwarded = {}

        class QueuedOrchestrator:
            def handle_utterance(self, _text, **kwargs):
                forwarded.update(kwargs)
                return {"ok": True}

        controller = ProactiveController(self.wg, self.bb, orch=QueuedOrchestrator())
        result = controller.resolve_pending_proposal(
            True, proposal_id="proposal", session_id="owner-session", caller_role="user", caller_principal_id="owner",
            expected_session_gen=session_generation, session_gen_fn=lambda: session_generation,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(forwarded["session_id"], "owner-session")
        self.assertEqual(forwarded["origin_session_reset_gen"], 5)
        self.assertFalse(forwarded["abort_check"]())
        session_generation += 1
        self.assertTrue(forwarded["abort_check"]())

    def test_proposal_retirement_targets_the_ended_session_generation(self) -> None:
        self.bb.set_pending_proposal(
            proposal_id="proposal", summary="Summary", goal_text="Goal", session_id="one", session_reset_gen=3,
        )
        self.assertIsNone(self.bb.clear_pending_proposal(session_id="two"))
        self.assertIsNone(self.bb.clear_pending_proposal(session_id="one", through_session_reset_gen=2))
        self.assertIsNotNone(self.bb.clear_pending_proposal(session_id="one", through_session_reset_gen=3))
        self.assertIsNone(self.bb.get_pending_proposal())
        controller = ProactiveController(self.wg, self.bb)
        result = controller.shell.handle_decision(
            ProactiveDecision(decision="SPEAK", utterance="A fresh suggestion",
                              pending_proposal={"goal_text": "Goal"}),
            session_id="one", expected_session_reset_gen=3, session_gen_fn=lambda: None,
        )
        self.assertEqual(result["action"], "DROPPED_RESET")
        self.assertIsNone(self.bb.get_pending_proposal())

    def test_fallback_reuses_committed_reminder_when_worker_receipt_is_delayed(self) -> None:
        committed = threading.Event()
        release_old_worker = threading.Event()
        self.addCleanup(release_old_worker.set)
        list_reminders = self.wg.list_reminders

        def delayed_receipt(*args, **kwargs):
            result = list_reminders(*args, **kwargs)
            if threading.current_thread().name == "dag-t1" and not committed.is_set():
                committed.set()
                release_old_worker.wait(3.0)
            return result

        class TruncatedPlanner:
            configured = True

            def chat_stream_lines(self, _messages, *, on_line, **_kwargs):
                on_line(json.dumps({
                    "type": "task", "id": "t1", "tool": "reminder_manage",
                    "args": {"action": "add", "title": "Morning note", "time_text": "5分钟后"},
                }))
                if not committed.wait(3.0):
                    raise AssertionError("Initial reminder should commit before the retry")
                return "", {"ok": False, "mid_stream_abort": True}

        self.orch.llm = TruncatedPlanner()
        with patch.object(self.wg, "list_reminders", side_effect=delayed_receipt):
            result = self.orch.handle_utterance("5分钟后提醒我喝水", async_mode=False, wait_timeout=5.0)
        release_old_worker.set()
        self.assertFalse(result["final"].get("timeout"), result)
        self.assertEqual([item["title"] for item in list_reminders()], ["Morning note"])
        self.assertEqual(len(self.hal.manage_reminder("list")["reminders"]), 1)

    def test_reminder_cancellation_revokes_an_accepted_queue_reservation(self) -> None:
        reminder = self.wg.add_reminder("Reminder", due_at=100.0)
        reservations = []

        def reserve(_text, _meta, _generation, *, dispatch):
            reservations.append(dispatch)
            self.assertFalse(dispatch.can_deliver())
            self.assertEqual(self.wg.cancel_reminder(reminder["id"])["removed"], 1)
            return True

        controller = ProactiveController(self.wg, self.bb, reminder_enqueue=reserve)
        self.assertEqual(controller.poll_due_reminders(now=101.0), [])
        self.assertTrue(reservations[0].cancelled.is_set())
        self.assertFalse(reservations[0].claim_publication())
        self.assertEqual(self.bb.snapshot()["proactive_events"], [])

    def test_reminder_retry_confirms_the_same_reservation_once(self) -> None:
        reminder = self.wg.add_reminder("Reminder", due_at=100.0, repeat_rule="daily")
        reservations = []

        def reserve(_text, _meta, _generation, *, dispatch):
            reservations.append(dispatch)
            return True

        controller = ProactiveController(self.wg, self.bb, reminder_enqueue=reserve)
        with patch.object(self.wg, "finish_reminder_delivery", side_effect=RuntimeError("store unavailable")):
            with self.assertRaises(RuntimeError):
                controller.poll_due_reminders(now=101.0)
        self.assertFalse(reservations[0].can_deliver())
        self.assertEqual(len(controller.poll_due_reminders(now=132.0)), 1)
        self.assertIs(reservations[0], reservations[1])
        self.assertTrue(reservations[0].claim_publication())
        self.assertFalse(reservations[1].claim_publication())
        self.assertEqual(self.wg.cancel_reminder(reminder["id"])["removed"], 1)
        self.assertFalse(reservations[0].can_deliver())


class SnapshotPublicationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.hub = hub = emb_srv.EmbodiedRuntimeHub.__new__(emb_srv.EmbodiedRuntimeHub)
        hub.wg = self.store
        hub.hw_bb = HardwareStateBlackboard()
        hub.bb = WorldBlackboard(self.store, hub.hw_bb)
        hub.orch = SimpleNamespace(_resetting=False, get_dag_snapshot=lambda **_scope: {"task_frame_stack": []})
        hub.hal = SimpleNamespace(list_iot_devices=lambda: [])
        hub.async_proactive = SimpleNamespace(get_status=lambda **_scope: {})
        hub.memory_daemon = None
        hub.instance_id = "test-instance"
        hub._state_ver_lock = threading.Lock()
        hub._state_version = 0
        hub._health_cache_lock = threading.Lock()
        hub._health_cached_mem_gen = 0

    def capture_in_reverse_publication_order(self, first_snapshot, change_state):
        capture = self.hub.capture_coherent_generations_and_read
        first_captured = threading.Event()
        resume_first = threading.Event()
        main_thread_id = threading.get_ident()

        def pause_first_capture(reader):
            snapshot = capture(reader)
            if threading.get_ident() != main_thread_id and not first_captured.is_set():
                first_captured.set()
                if not resume_first.wait(5):
                    raise TimeoutError("waiting for the second snapshot to publish")
            return snapshot

        with ThreadPoolExecutor(max_workers=1) as workers:
            with patch.object(self.hub, "capture_coherent_generations_and_read", side_effect=pause_first_capture):
                first = workers.submit(first_snapshot)
                try:
                    self.assertTrue(first_captured.wait(5))
                    change_state()
                    second_result = self.hub.full_state_snapshot()
                finally:
                    resume_first.set()
                return first.result(timeout=5), second_result

    def test_full_snapshot_retries_a_superseded_capture_even_without_a_memory_generation_change(self) -> None:
        self.store.upsert_room("study annex", 1, 2, 0)
        memory_gen = self.store.get_memory_generation()
        retried, newer = self.capture_in_reverse_publication_order(
            self.hub.full_state_snapshot,
            lambda: self.store.upsert_room("study annex", 3, 2, 0),
        )
        self.assertEqual(self.store.get_memory_generation(), memory_gen)
        for snapshot in (newer, retried):
            room = next(room for room in snapshot["world_graph"]["rooms"] if room["name"] == "study annex")
            self.assertEqual(room["x"], 3)
        self.assertGreater(retried["state_version"], newer["state_version"])

    def test_memory_and_full_snapshots_share_publication_order(self) -> None:
        self.store.upsert_object_location("keys", "first room")
        retried, newer = self.capture_in_reverse_publication_order(
            lambda: self.hub.memory_state_snapshot(role="admin", principal_id=""),
            lambda: self.store.upsert_object_location("keys", "second room"),
        )
        self.assertEqual(newer["v9_memory"]["objects"][0]["room_name"], "second room")
        self.assertEqual(retried["v9_memory"]["objects"][0]["room_name"], "second room")
        self.assertEqual(retried["memory_generation"], retried["working_card"]["generation"])
        self.assertGreater(retried["state_version"], newer["state_version"])

    def test_memory_snapshot_retries_across_a_reset(self) -> None:
        self.store.upsert_object_location("keys", "first room")
        capture = self.hub.capture_coherent_generations_and_read
        reset_version = None

        def reset_after_first_capture(reader):
            nonlocal reset_version
            captured = capture(reader)
            if reset_version is None:
                reset_gen = self.hub.bb.begin_reset_barrier()
                self.store.reset_learned_memory()
                self.hub.bb.finish_reset_runtime(reset_gen)
                reset_version = self.hub.next_state_version()
            return captured

        with patch.object(self.hub, "capture_coherent_generations_and_read", side_effect=reset_after_first_capture):
            snapshot = self.hub.memory_state_snapshot(role="admin", principal_id="")
        self.assertEqual(snapshot["reset_generation"], self.hub.bb.get_reset_generation())
        self.assertEqual(snapshot["memory_generation"], self.store.get_memory_generation())
        self.assertEqual(snapshot["v9_memory"]["objects"], [])
        self.assertGreater(snapshot["state_version"], reset_version)


class MemoryProvenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.base = time.time() - 60
        self.store.upsert_object_location("keys", "known room", event_ts=self.base + 1)
        self.old_event = self.store.enqueue_memory_event(
            "dialogue_turn", {"text": "I had left the keys in the first room.", "caller_role": "admin"}, ts=self.base,
        )
        self.new_event = self.store.enqueue_memory_event(
            "dialogue_turn", {"text": "Remember that the keys are now in the new room.", "caller_role": "admin"},
            ts=self.base + 2,
        )

    @staticmethod
    def object_patch(room: str, **source: object) -> dict:
        return {"op": "UPSERT_OBJECT", "object_name": "keys", "room_name": room, "is_explicit": True, **source}

    @staticmethod
    def model_reply(*patches: dict) -> tuple:
        return {"patches": list(patches)}, "", {"ok": True}

    def assert_newer_correction_saved(self, result: dict) -> None:
        self.assertEqual(result["processed"], 2)
        self.assertEqual(self.store.count_pending_inbox(), 0)
        saved, = self.store.list_object_locations()
        self.assertEqual(saved["room_name"], "new room")
        self.assertEqual(saved["source_event_ts"], self.base + 2)
        self.assertEqual(saved["evidence_count"], 2)

    def test_batched_model_patch_uses_the_timestamp_of_its_validated_event(self) -> None:
        model = SimpleNamespace(configured=True, chat_json=Mock(return_value=self.model_reply(
            self.object_patch("new room", source_event_id=str(self.new_event)),
            self.object_patch("first room", source_event_id=self.old_event),
        )))
        result = AsyncMemoryProcessor(self.store, llm=model).process_pending_batch()
        self.assert_newer_correction_saved(result)
        model.chat_json.assert_called_once()

    def test_unattributed_legacy_model_output_is_reprocessed_per_event(self) -> None:
        model = SimpleNamespace(configured=True, chat_json=Mock(side_effect=[
            self.model_reply(self.object_patch("new room")),
            self.model_reply(self.object_patch("first room")),
            self.model_reply(self.object_patch("new room")),
        ]))
        result = AsyncMemoryProcessor(self.store, llm=model).process_pending_batch()
        self.assert_newer_correction_saved(result)
        self.assertEqual(model.chat_json.call_count, 3)

    def test_a_model_event_id_outside_its_batch_is_reprocessed_per_event(self) -> None:
        model = SimpleNamespace(configured=True, chat_json=Mock(side_effect=[
            self.model_reply(self.object_patch("unattributed room", source_event_id=self.new_event + 100)),
            self.model_reply(),
            self.model_reply(self.object_patch("new room")),
        ]))
        result = AsyncMemoryProcessor(self.store, llm=model).process_pending_batch()
        self.assert_newer_correction_saved(result)
        self.assertEqual(model.chat_json.call_count, 3)


if __name__ == "__main__":
    unittest.main()
