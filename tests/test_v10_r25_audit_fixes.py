'Round-25 P0/P1 audit regressions.'
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, WorldBlackboard, WorldGraphStore
import test_v10_r23_audit_fixes as r23
import http.client
import queue
import socket
import threading
from embodied_skill_runtime.async_orchestrator import MAX_ASYNC_PLANNERS
from embodied_skill_runtime.llm_client import CloudPlannerClient
from embodied_skill_runtime.world_memory import TaskFrame
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from embodied_skill_runtime.async_proactive_agent import AsyncProactiveAgent
from embodied_skill_runtime.hal import HardwareSnapshot
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
import asyncio
from functools import partial
import os
import tempfile
from unittest.mock import AsyncMock
from aiohttp.test_utils import TestClient, TestServer
from embodied_skill_runtime.intent_router import RouteDecision
from embodied_skill_runtime.proactive_agent import ProactiveDecision
from server import smart_duplex_embodied_server as server
from test_v10_server_auth_ttl_and_loop import _StubEngine
import test_v10_r24_audit_fixes as r24
from test_v10_r13_audit_fixes import _ScriptedPlanner


class Round25SingleSessionRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.wg = WorldGraphStore(":memory:")
        self.addCleanup(self.wg.close)
        self.hal = MockRobotHAL()
        hardware = HardwareStateBlackboard()
        self.bb = WorldBlackboard(self.wg, hardware)
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, self.wg, self.bb, hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def test_completion_receipt_keeps_the_actor_before_next_command(self):
        with self.orch._state_lock:
            self.orch.epoch_id = 1
            self.orch._epoch_speaker_id = "recognized_resident"
            self.orch._epoch_caller_principal_id = "resident"
            self.orch._epoch_session_id = "same-session"
            node = self.orch._make_dag_node(
                {"id": "light", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "on"}},
                0, 1, caller_role="user", caller_principal_id="resident", origin_session_id="same-session",
            )
            node.status = "RUNNING"
        original_trace = self.bb.add_trace

        def start_next_command(kind, message):
            if kind == "DAG_NODE_END":
                # The same authenticated resident sends another command without camera evidence.
                with self.orch._state_lock:
                    self.orch.epoch_id = 2
                    self.orch._epoch_speaker_id = ""
            original_trace(kind, message)

        with (
            patch.object(self.orch, "_execute_node_work", return_value={"ok": True, "power": "on"}),
            patch.object(self.bb, "add_trace", side_effect=start_next_command),
            patch.object(self.wg, "enqueue_memory_event", wraps=self.wg.enqueue_memory_event) as enqueue,
        ):
            self.orch._worker_run_node(node)
        enqueue.assert_called_once()
        kind, payload = enqueue.call_args.args
        self.assertEqual(kind, "task_receipt")
        self.assertEqual(payload["speaker_person_id"], "recognized_resident")
        self.assertEqual(payload["caller_principal_id"], "resident")
        self.assertEqual(enqueue.call_args.kwargs["ts"], node.ended_at)
        self.assertEqual(self.orch.epoch_id, 2)

    def test_offline_plan_keeps_each_explicit_camera_clause(self):
        cases = (
            ("先用前摄拍照，然后用后摄拍照", "camera_capture", [{"camera": "front"}, {"camera": "back"}]),
            ("先用前摄录像三秒，然后用后摄录像五秒", "camera_record", [
                {"camera": "front", "duration_s": 3}, {"camera": "back", "duration_s": 5},
            ]),
        )
        for text, tool, expected_args in cases:
            with self.subTest(tool=tool):
                _, tasks, rejected, _, _ = self.orch.planner.offline_fallback_plan(
                    text, self.hal.list_iot_devices(), self.hal.get_hardware_snapshot().to_dict(),
                )
                selected = [task for task in tasks if task["tool"] == tool]
                self.assertFalse(rejected)
                self.assertEqual([task["args"] for task in selected], expected_args)
                self.assertEqual(selected[1]["depends_on"], [selected[0]["id"]])

    def test_offline_reminder_preserves_complete_requested_time(self):
        now = datetime(2026, 5, 5, 9)
        cases = (
            ("1小时30分钟后提醒我喝水", "1小时30分钟后", datetime(2026, 5, 5, 10, 30), ""),
            ("一百二十秒后提醒我喝水", "一百二十秒后", datetime(2026, 5, 5, 9, 2), ""),
            ("两百零五秒后提醒我喝水", "两百零五秒后", datetime(2026, 5, 5, 9, 3, 25), ""),
            ("现在提醒我喝水", "现在", datetime(2026, 5, 5, 9, 0, 1), ""),
            ("现在帮我设个提醒，十分钟后喝水", "十分钟后", datetime(2026, 5, 5, 9, 10), ""),
            ("现在帮我定个明天早上8点的提醒", "明天早上8点", datetime(2026, 5, 6, 8), ""),
            ("明天凌晨12点提醒我喝水", "明天凌晨12点", datetime(2026, 5, 6), ""),
            ("每天晚上12点提醒我喝水", "每天晚上12点", datetime(2026, 5, 6), "daily"),
        )
        for utterance, expected_text, expected_due, recurrence in cases:
            with self.subTest(utterance=utterance):
                _, tasks, rejected, _, _ = self.orch.planner.offline_fallback_plan(utterance, [], {})
                self.assertFalse(rejected)
                task = next(item for item in tasks if item["tool"] == "reminder_manage")
                args = task["args"]
                self.assertEqual(args["time_text"], expected_text)
                self.assertEqual(args.get("repeat_rule", ""), recurrence)
                reminder = self.wg.add_reminder(
                    args["title"], args["time_text"], repeat_rule=recurrence, now=now.timestamp(),
                )
                self.assertEqual(datetime.fromtimestamp(reminder["due_at"]), expected_due)

    def test_invalid_explicit_reminder_time_requires_clarification(self):
        utterance = "明天凌晨12点80分提醒我喝水"
        _, tasks, _, _, _ = self.orch.planner.offline_fallback_plan(utterance, [], {})
        self.assertEqual([task["tool"] for task in tasks], ["suspend_goal_and_ask"])
        self.assertEqual(self.wg.add_reminder("喝水", "明天凌晨12点80分"), {
            "ok": False, "error": "invalid_reminder_time",
        })
        self.assertFalse(self.wg.list_reminders())

    def test_elapsed_explicit_reminder_requires_clarification(self):
        now = datetime(2026, 5, 5, 10).timestamp()
        reminder = self.wg.add_reminder("喝水", "今天早上9点", now=now)
        self.assertEqual(reminder, {"ok": False, "error": "invalid_reminder_time"})
        self.assertFalse(self.wg.list_reminders())
        reminder = self.wg.add_reminder("喝水", "早上9点", now=now)
        self.assertEqual(datetime.fromtimestamp(reminder["due_at"]), datetime(2026, 5, 6, 9))


class Round25PlannerBusyReceiptsTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = r23.Round23SliceAConversationTests.asyncSetUp
    asyncTearDown = r23.Round23SliceAConversationTests.asyncTearDown

    async def test_planner_overload_settles_voice_and_exposes_retry_to_text(self):
        self.hub.orch.handle_utterance = Mock(return_value={
            "ok": False, "dropped": "planning_busy", "retryable": True,
        })
        speech = await self.session._dispatch_from_5state("K", self.pcm, "打开客厅灯", [])
        self.assertEqual(speech, "planning_busy")
        error = self.session.ws.sent[-1]
        self.assertEqual((error["type"], error["error"], error["terminal"]), ("error", "planning_busy", True))

        typed = await self.session._dispatch_from_5state(
            "K", None, "打开客厅灯", [], require_receipt=True,
        )
        self.assertEqual(typed["error"], "planning_busy")
        self.assertTrue(typed["retryable"])
        self.assertEqual(self.hub.orch.handle_utterance.call_count, 2)


class _PlannerConnection(http.client.HTTPConnection):
    def __init__(self, wire):
        super().__init__("fixture.invalid", timeout=5.0)
        self.sock = wire
        self.awaiting_headers = threading.Event()
        self.headers_read = threading.Event()

    def getresponse(self):
        self.awaiting_headers.set()
        response = super().getresponse()
        self.headers_read.set()
        return response


class Round25PlannerCapacityTests(unittest.TestCase):
    def setUp(self):
        store = WorldGraphStore(":memory:")
        self.addCleanup(store.close)
        hardware = HardwareStateBlackboard()
        self.orch = AsyncPreemptibleOrchestrator(
            MockRobotHAL(speed_scale=0.02), store, WorldBlackboard(store, hardware),
            hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def _submit(self, text="请查一下今天的天气"):
        return self.orch.handle_utterance(
            text, async_mode=True, wait_ack_timeout=0,
            caller_role="user", caller_principal_id="resident",
            session_id="resident-session", origin_session_reset_gen=1,
        )

    def _planner_threads(self):
        with self.orch._state_lock:
            return {thread for thread in self.orch._active_threads if thread.name.startswith("plan-seq")}

    def _connection(self):
        wire, provider = socket.socketpair()
        self.addCleanup(wire.close)
        self.addCleanup(provider.close)
        wire.settimeout(5.0)
        provider.settimeout(3.0)
        return _PlannerConnection(wire), provider

    def _receive_request(self, provider):
        with provider.makefile("rb") as incoming:
            self.assertTrue(incoming.readline().startswith(b"POST /plan "))
            headers = http.client.parse_headers(incoming)
            length = int(headers["Content-Length"])
            self.assertEqual(len(incoming.read(length)), length)

    def test_capacity_is_retryable_and_stays_bounded_across_reset(self):
        release = threading.Event()
        entered = queue.Queue()

        def hold_planning(*_args, **_kwargs):
            entered.put(threading.current_thread())
            release.wait(5)
            return {"ok": True}

        workers = set()
        with patch.object(self.orch, "_run_merged_turn", side_effect=hold_planning):
            try:
                for _ in range(MAX_ASYNC_PLANNERS):
                    self.assertTrue(self._submit()["queued"])
                    workers.add(entered.get(timeout=2))
                self.assertEqual(self._planner_threads(), workers)
                busy = {"ok": False, "dropped": "planning_busy", "retryable": True}
                self.assertEqual(self._submit(), busy)
                self.orch.reset_runtime()
                self.assertEqual(self._submit(), busy)
            finally:
                release.set()
                for worker in workers:
                    worker.join(2)
            self.assertFalse(self._planner_threads())
            self.assertTrue(self._submit()["queued"])
            worker = entered.get(timeout=2)
            worker.join(2)
            self.assertFalse(worker.is_alive())

    def test_failed_planner_start_releases_its_capacity(self):
        real_start = threading.Thread.start

        def refuse_planner(thread):
            if thread.name.startswith("plan-seq"):
                raise RuntimeError("Fixture could not start the worker")
            return real_start(thread)

        with patch.object(threading.Thread, "start", new=refuse_planner):
            for _ in range(MAX_ASYNC_PLANNERS + 1):
                self.assertEqual(self._submit(), {"ok": False, "error": "planning_worker_unavailable"})
        self.assertFalse(self._planner_threads())

    def test_replacement_interrupts_a_stalled_response_body(self):
        headers = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
        first, first_provider = self._connection()
        second, second_provider = self._connection()
        client = CloudPlannerClient(api_key="fixture", config_path="")
        self.orch.llm = client

        with patch.object(client, "_open_conn", side_effect=[(first, "/plan"), (second, "/plan")]) as open_conn:
            self.assertTrue(self._submit()["queued"])
            self._receive_request(first_provider)
            first_provider.sendall(headers)
            self.assertTrue(first.headers_read.wait(2))
            self.assertIsNone(first.sock)  # The response now owns the open socket.
            worker, = self._planner_threads()
            self.assertTrue(self._submit("请查一下明天的天气")["queued"])
            self._receive_request(second_provider)
            second_provider.sendall(headers + b"data: [DONE]\n")
            self.assertTrue(second.headers_read.wait(2))
            worker.join(1)
            self.assertFalse(worker.is_alive())
            self.assertEqual(open_conn.call_count, 2)

    def test_shutdown_interrupts_an_established_connection_waiting_for_headers(self):
        conn, provider = self._connection()
        client = CloudPlannerClient(api_key="fixture", config_path="")
        self.orch.llm = client

        with patch.object(client, "_open_conn", return_value=(conn, "/plan")) as open_conn:
            self.assertTrue(self._submit()["queued"])
            self._receive_request(provider)
            self.assertTrue(conn.awaiting_headers.wait(2))
            worker, = self._planner_threads()
            self.orch.shutdown()
            self.assertFalse(worker.is_alive())
            self.assertEqual(open_conn.call_count, 1)
            self.assertFalse(self._submit()["ok"])


class Round25BusyAdmissionStateTests(unittest.TestCase):
    def setUp(self):
        store = WorldGraphStore(":memory:")
        self.addCleanup(store.close)
        hardware = HardwareStateBlackboard()
        self.board = WorldBlackboard(store, hardware)
        self.hal = MockRobotHAL(speed_scale=0.02)
        self.orch = AsyncPreemptibleOrchestrator(
            self.hal, store, self.board, hardware, SimpleNamespace(configured=False),
        )
        self.addCleanup(self.orch.shutdown)

    def _submit(self, text, *, async_mode=True):
        return self.orch.handle_utterance(
            text, async_mode=async_mode, wait_ack_timeout=0, wait_timeout=4,
            caller_role="user", caller_principal_id="resident",
            session_id="resident-session", origin_session_reset_gen=1,
        )

    def _occupy_planners(self):
        release = threading.Event()
        entered = queue.Queue()
        workers = []

        def hold_planning(*_args, **_kwargs):
            entered.put(threading.current_thread())
            release.wait(5)
            return {"ok": True}

        patcher = patch.object(self.orch, "_run_merged_turn", side_effect=hold_planning)
        patcher.start()
        self.addCleanup(patcher.stop)

        def release_planners():
            release.set()
            for worker in workers:
                worker.join(2)

        self.addCleanup(release_planners)
        for _ in range(MAX_ASYNC_PLANNERS):
            self.assertTrue(self._submit("请查一下今天的天气")["queued"])
            workers.append(entered.get(timeout=2))
        return release_planners

    def test_busy_preserves_turn_history_and_awaiting_resume(self):
        release_planners = self._occupy_planners()
        frame = TaskFrame(
            "awaiting-workout", "帮我数五个俯卧撑", "USER_PAUSE", status="AWAITING_CONFIRM",
            checkpoints={"_caller": {"role": "user", "principal_id": "resident"}},
            nodes=[{"id": "count", "tool": "fitness_counter", "status": "PAUSED"}],
        )
        self.assertIsNotNone(self.board.push_task_frame(frame))
        turn_sequence = self.orch._turn_seq
        history = list(self.board.dialogue_history)

        refusal = self._submit("请查一下明天的天气")
        self.assertEqual(refusal, {"ok": False, "dropped": "planning_busy", "retryable": True})
        self.assertEqual(self.orch._turn_seq, turn_sequence)
        self.assertEqual(self.board.dialogue_history, history)
        self.assertTrue(self.board.has_awaiting_resume_confirm())

        release_planners()
        self.assertTrue(self._submit("请查一下明天的天气")["queued"])
        self.assertEqual(self.orch._turn_seq, turn_sequence + 1)
        self.assertEqual(self.board.dialogue_history[-1]["text"], "请查一下明天的天气")
        self.assertFalse(self.board.has_awaiting_resume_confirm())
        self.assertTrue(self.board.has_dormant_frame())

    def test_cancel_and_its_reminder_can_run_when_planners_are_busy(self):
        following = self._submit("跟着我", async_mode=False)
        self.assertTrue(following["ok"], following)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["motion_mode"], "FOLLOW")
        self._occupy_planners()
        turn_sequence = self.orch._turn_seq
        command = "取消全部任务，5分钟后提醒我喝水"
        build_reminder = self.orch.planner.offline_fallback_plan

        def plan_after_busy_request(*args, **kwargs):
            self.assertEqual(
                self._submit("请查一下明天的天气"),
                {"ok": False, "dropped": "planning_busy", "retryable": True},
            )
            return build_reminder(*args, **kwargs)

        with patch.object(self.orch.planner, "offline_fallback_plan", side_effect=plan_after_busy_request):
            result = self._submit(command)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["mode"], "CANCEL_ALL")
        self.assertTrue(result["reminder"]["queued"], result)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["motion_mode"], "IDLE")
        self.assertEqual(self.orch._turn_seq, turn_sequence + 1)
        user_turns = [entry["text"] for entry in self.board.dialogue_history if entry["role"] == "user"]
        self.assertEqual(user_turns[-1], command)


class Round25PersonReturnTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = WorldGraphStore(":memory:")
        self.addCleanup(self.store.close)
        self.observed_at = time.time()
        with patch("embodied_skill_runtime.world_memory.time.time", return_value=self.observed_at - 3600):
            self.person_id = self.store.upsert_person("样例住户", [1.0] + [0.0] * 7)["person_id"]
        self.session_id = "fixture-session"
        self.session_gen = 0
        self.authenticated = True
        self.insights: list[dict] = []
        hardware = HardwareStateBlackboard()
        hardware.update_snapshot(HardwareSnapshot(ts=self.observed_at, power={"battery_pct": 82}))
        self.evaluate = Mock(return_value={})
        controller = SimpleNamespace(
            wg=self.store, orch=None, evaluate_pulse=self.evaluate,
            shell=SimpleNamespace(check_ignored_timeout=Mock(), flush_deferred=Mock(return_value=[])),
        )
        self.agent = AsyncProactiveAgent(
            controller=controller, hw_bb=hardware, bb=WorldBlackboard(self.store, hardware),
            context_provider=self._context, on_memory_event=self.store.enqueue_memory_event,
            memory_reset_generation_fn=self.store.get_reset_epoch_generation_fast,
            memory_daemon=SimpleNamespace(drain_insights=self._drain),
            session_gen_fn=self._read_session_generation,
        )

    def _read_session_generation(self, session_id: str) -> int | None:
        return self.session_gen if self.authenticated and session_id == self.session_id else None

    def _context(self) -> dict:
        session_id, session_gen = self.session_id, self.session_gen
        return {
            "has_sessions": True, "cam_on": True,
            "present": [self.person_id], "visual_present": [self.person_id],
            "primary_session_id": session_id, "primary_session_reset_gen": session_gen,
            "primary_principal_id": "admin", "primary_principal_role": "admin",
            "observation_is_current": lambda: self._read_session_generation(session_id) == session_gen,
            "session_principals": [{
                "session_id": session_id, "session_reset_gen": session_gen,
                "principal_id": "admin", "role": "admin", "present": [self.person_id],
            }],
        }

    def _tick(self, offset: int) -> None:
        self.agent.run_single_tick(now_mono=100 + offset, now_wall=self.observed_at + offset, poll_reminders=False)

    def _drain(self, *, max_items: int) -> list[dict]:
        drained = self.insights[:max_items]
        del self.insights[:max_items]
        return drained

    def _record_return(self) -> None:
        self.assertEqual(self.store.resolve_owned_person_ids("admin"), {"admin"})
        self._tick(0)
        batch = AsyncMemoryProcessor(self.store, use_llm=False).process_pending_batch()
        self.assertEqual(batch["processed"], 1)
        self.assertEqual([insight["kind"] for insight in batch["insights"]], ["person_returned"])
        self.insights.extend(batch["insights"])

    def test_ownerless_return_reaches_the_admin_who_observed_it(self) -> None:
        self._record_return()
        self._tick(1)

        self.evaluate.assert_called_once()
        pulse = self.evaluate.call_args.args[0]
        recipient = self.evaluate.call_args.kwargs
        self.assertEqual(pulse.extra["person_id"], self.person_id)
        self.assertEqual(recipient["owner_principal_id"], "admin")
        self.assertEqual(recipient["owner_principal_role"], "admin")
        self.assertEqual(recipient["session_id"], self.session_id)
        self.assertEqual(recipient["expected_session_reset_gen"], self.session_gen)
        self.assertTrue(recipient["authorization_check"]())
        self.authenticated = False
        self.assertFalse(recipient["authorization_check"]())

    def test_reset_and_reconnection_cannot_receive_the_previous_observation(self) -> None:
        self._record_return()
        original_insights = self.insights.copy()

        self.session_gen += 1
        self._tick(1)
        self.evaluate.assert_not_called()

        self.insights.extend(original_insights)
        self.session_id = "replacement-session"
        self.session_gen = 0
        self._tick(2)
        self.evaluate.assert_not_called()

    def test_a_forgotten_profile_cannot_produce_a_delayed_return(self) -> None:
        self._record_return()
        self.assertTrue(self.store.forget_person(self.person_id))
        self._tick(1)
        self.evaluate.assert_not_called()


class Round25PersonRoleTests(unittest.TestCase):
    def test_role_patch_cannot_change_a_replacement_profile(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite"
            with WorldGraphStore(database) as foreground, WorldGraphStore(database) as worker:
                name = "样例住户"
                embedding = [1.0] + [0.0] * 7
                original = foreground.upsert_person(name, embedding)
                dialogue = {
                    "role": "user", "caller_role": "admin", "caller_principal_id": "admin",
                    "text": "样例住户是这个家的主人",
                }
                old_event = foreground.enqueue_memory_event("dialogue_turn", dialogue)
                replacement: dict = {}

                def role_patch(event_id: int) -> tuple[dict, str, dict]:
                    return {
                        "patches": [{
                            "op": "SET_PERSON_ROLE", "source_event_id": event_id,
                            "person": name, "role": "owner",
                        }],
                    }, "", {"ok": True}

                def replace_during_consolidation(*args, **kwargs) -> tuple[dict, str, dict]:
                    self.assertTrue(foreground.forget_person(original["person_id"]))
                    replacement.update(foreground.upsert_person(name, embedding))
                    return role_patch(old_event)

                provider = SimpleNamespace(configured=True, chat_json=Mock(side_effect=replace_during_consolidation))
                processor = AsyncMemoryProcessor(worker, llm=provider)
                self.assertEqual(processor.process_pending_batch()["processed"], 1)
                self.assertNotEqual(replacement["person_id"], original["person_id"])
                self.assertEqual(foreground.get_person_profile(replacement["person_id"])["role"], "member")

                new_event = foreground.enqueue_memory_event("dialogue_turn", dialogue, ts=time.time() + 1)
                provider.chat_json.side_effect = None
                provider.chat_json.return_value = role_patch(new_event)
                self.assertEqual(processor.process_pending_batch()["processed"], 1)
                self.assertEqual(foreground.get_person_profile(replacement["person_id"])["role"], "owner")


class Round25ServiceReceiptTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        storage = Path(directory.name)
        engine = _StubEngine()
        self.addCleanup(engine.shutdown)
        settings = {
            "EMBODIED_ASYNC_MEMORY_DAEMON": "0",
            "EMBODIED_API_TOKEN": "fixture-user",
            "EMBODIED_ADMIN_TOKEN": "fixture-admin",
            "EMBODIED_COOKIE_SECRET": "fixture-signing",
            "CLOUD_OMNI_API_KEY": "",
            "DEEPSEEK_API_KEY": "",
        }
        with (
            patch.dict(os.environ, settings),
            patch.object(server, "CloudPlannerClient", partial(server.CloudPlannerClient, config_path="")),
            patch.object(
                server, "DeepSeekFlashClient",
                partial(server.DeepSeekFlashClient, key_file=str(storage / "absent")),
            ),
        ):
            self.hub = server.EmbodiedRuntimeHub(
                hal=MockRobotHAL(speed_scale=0.02),
                db_path=storage / "world.sqlite",
                auth_store_path=storage / "auth.json",
            )
        self.hub.async_proactive.start = lambda: None
        background = patch.object(server.EmbodiedDuplexSession, "start_background_loops")
        background.start()
        self.addCleanup(background.stop)
        self.client = TestClient(TestServer(server.create_embodied_app(engine, self.hub)))
        self.addAsyncCleanup(self.client.close)
        await self.client.start_server()
        self.origin = {"Origin": str(self.client.make_url("/").origin())}
        async with self.client.post(
            "/api/auth/login", json={"token": self.hub.auth.admin_token}, headers=self.origin,
        ) as login:
            self.assertEqual(login.status, 200)

    async def post(self, path, data):
        async with self.client.post(path, json=data, headers=self.origin) as response:
            return response.status, await response.json(), response.headers

    def pause_worker(self, operation):
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def paused(*args, **kwargs):
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(5.0):
                raise TimeoutError("Fixture worker did not resume")
            return operation(*args, **kwargs)

        return paused, entered, release

    async def test_headless_plan_dropped_by_reset_reports_conflict(self):
        def read_plan(*_args, should_abort, **_kwargs):
            self.assertTrue(should_abort())
            return "", {"ok": False, "aborted": True}

        paused, entered, release = self.pause_worker(read_plan)
        planner = SimpleNamespace(configured=True, chat_stream_lines=paused)
        with patch.object(self.hub.orch, "llm", planner):
            command = asyncio.create_task(self.post(
                "/api/utterance", {"text": "请打开演示文稿", "async_mode": False},
            ))
            try:
                await asyncio.wait_for(entered.wait(), timeout=2)
                status, reset, _ = await self.post("/api/reset", {"scope": "shared"})
                self.assertEqual(status, 200, reset)
            finally:
                release.set()
            status, receipt, _ = await asyncio.wait_for(command, timeout=3)
        self.assertEqual(status, 409)
        self.assertEqual(receipt, {"ok": False, "error": "superseded", "dropped": "superseded"})

    async def test_busy_headless_plan_is_retryable_before_any_commit(self):
        busy = {"ok": False, "dropped": "planning_busy", "retryable": True}
        with patch.object(self.hub.orch, "handle_utterance", return_value=busy):
            status, receipt, headers = await self.post("/api/utterance", {"text": "请打开演示文稿"})
        self.assertEqual(status, 503)
        self.assertEqual(headers.get("Retry-After"), "1")
        self.assertEqual(receipt, {**busy, "error": "planning_busy"})

    async def test_dropped_followup_preserves_a_committed_receipt(self):
        busy = {"ok": False, "dropped": "planning_busy", "retryable": True}
        brake = AsyncMock(return_value={"ok": True, "hal": {"stop_token": 1}})
        with (
            patch.object(server, "_run_emergency_brake", brake),
            patch.object(
                server.IntentRouter, "route",
                return_value=RouteDecision("EMBODIED_SKILL_DAG", "Fixture compound command", reflex_action="STOP_CHASSIS"),
            ),
            patch.object(self.hub.orch, "handle_utterance", return_value=busy),
        ):
            status, receipt, headers = await self.post("/api/utterance", {"text": "请打开演示文稿"})
        self.assertEqual(status, 409)
        self.assertNotIn("Retry-After", headers)
        self.assertEqual(receipt, {
            "ok": False, "committed": True, "snapshot_pending": True,
            "error": "planning_busy", "dropped": "planning_busy",
        })
        brake.assert_awaited_once()

    async def test_reset_of_current_call_drops_manual_pulse_deliberation(self):
        await self.check_manual_pulse_reset(during_write=False)

    async def test_reset_of_current_call_fences_manual_pulse_memory_write(self):
        await self.check_manual_pulse_reset(during_write=True)

    async def check_manual_pulse_reset(self, *, during_write):
        decision = ProactiveDecision(decision="NOTE_ONLY", note_summary="Fixture room status")
        if during_write:
            paused, entered, release = self.pause_worker(self.hub.wg.enqueue_memory_event)
            wait = patch.object(self.hub.wg, "enqueue_memory_event", side_effect=paused)
            deliberate = patch.object(self.hub.proactive.agent, "deliberate", return_value=(decision, {}))
        else:
            paused, entered, release = self.pause_worker(lambda *_args, **_kwargs: (decision, {}))
            wait = patch.object(self.hub.proactive.agent, "deliberate", side_effect=paused)
            deliberate = patch.object(self.hub.proactive.wakeup, "set_next_ambient_hint")
        async with self.client.ws_connect("/ws?video=0", headers=self.origin) as socket:
            ready = await socket.receive_json(timeout=2)
            self.assertEqual(ready["type"], "ready")
            session_id = ready["session_id"]
            with wait, deliberate as side_effect:
                pulse = asyncio.create_task(self.post(
                    "/api/proactive/pulse", {"session_id": session_id, "summary": "Fixture pulse"},
                ))
                try:
                    await asyncio.wait_for(entered.wait(), timeout=2)
                    status, reset, _ = await self.post("/api/reset", {"session_id": session_id})
                    self.assertEqual(status, 200, reset)
                finally:
                    release.set()
                status, receipt, _ = await asyncio.wait_for(pulse, timeout=3)
                if not during_write:
                    side_effect.assert_not_called()
            self.assertEqual(status, 409)
            self.assertIs(receipt["ok"], False)
            self.assertEqual(receipt["result"]["action"], "DROPPED_RESET")
            self.assertEqual(receipt["error"], "stale_observation")
        async with self.client.get("/api/auth/me") as identity:
            self.assertTrue((await identity.json())["authenticated"])
        self.assertEqual(self.hub.wg.fetch_pending_inbox_events(), [])
        self.assertEqual(self.hub.wg.list_recent_proactive_logs(), [])


class Round25OptionalSkillCameraTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await r23.Round23SliceAConversationTests.asyncSetUp(self)
        self.hub.hal = MockRobotHAL(speed_scale=0.02)
        self.hub.orch = AsyncPreemptibleOrchestrator(
            self.hub.hal, self.store, self.board, self.hub.hw_bb,
            SimpleNamespace(configured=False),
            admit_session_memory_write=lambda session_id, check: self.session._admit_session_write(check)
            if session_id == self.session.session_id else None,
        )
        self.addCleanup(self.hub.orch.shutdown)
        self.hub.hal.set_iot_device("light_living_01", "off")

    asyncTearDown = r23.Round23SliceAConversationTests.asyncTearDown

    def _speaker_snap(self, person_id):
        return {
            "speaker_ref": person_id,
            "registered_present": [person_id],
            "_camera_generation": self.session._capture_camera_generation(),
        }

    async def _dispatch(self, text, speaker_snap):
        return await self.session._dispatch_from_5state(
            "K", None, text, [], speaker_snap=speaker_snap,
            expected_camera_gen=speaker_snap["_camera_generation"],
            allow_camera_fallback=True, require_receipt=True,
        )

    async def _wait_for_finished_nodes(self):
        orchestrator = self.hub.orch
        result = await asyncio.to_thread(
            orchestrator.wait_until_idle, timeout=3, expected_epoch=orchestrator.epoch_id,
        )
        self.assertIsNotNone(result.get("nodes"), result)
        return result["nodes"]

    async def test_planner_drops_camera_context_that_retires_before_consumption(self):
        orchestrator = self.hub.orch
        worker = r24._PauseWorker(self.loop)
        run_plan = orchestrator._run_merged_turn
        plan_completed = asyncio.Event()

        def paused_plan(*args, **kwargs):
            try:
                worker.wait()
                return run_plan(*args, **kwargs)
            finally:
                self.loop.call_soon_threadsafe(plan_completed.set)

        with (
            patch.object(orchestrator, "_run_merged_turn", side_effect=paused_plan),
            patch.object(orchestrator.planner, "build_streaming_prompt",
                         wraps=orchestrator.planner.build_streaming_prompt) as build_prompt,
        ):
            self.assertIsNone(await self._dispatch("打开客厅灯", self._speaker_snap("resident")))
            try:
                await asyncio.wait_for(worker.entered.wait(), 2)
                self.session._retire_video_source(permanent=False)
                self.session._resume_video_source()
            finally:
                worker.release.set()
                await asyncio.wait_for(plan_completed.wait(), 2)
            nodes = await self._wait_for_finished_nodes()

        self.assertEqual([(node["tool"], node["status"]) for node in nodes], [("iot_set_device", "DONE")])
        self.assertEqual(build_prompt.call_args.kwargs["speaker_person_id"], "")
        self.assertEqual(build_prompt.call_args.kwargs["present_person_ids"], [])

    async def test_admitted_light_write_survives_camera_pause(self):
        worker = r24._PauseWorker(self.loop)
        set_light = self.hub.hal.set_iot_device
        enqueue_event = self.store.enqueue_memory_event
        task_receipts = []
        recorded_receipt = asyncio.Event()

        def record_receipt(event_type, payload, **kwargs):
            receipt = enqueue_event(event_type, payload, **kwargs)
            if event_type == "task_receipt":
                task_receipts.append(payload)
                self.loop.call_soon_threadsafe(recorded_receipt.set)
            return receipt

        def paused_write(*args, **kwargs):
            worker.wait()
            return set_light(*args, **kwargs)

        with (
            patch.object(self.hub.hal, "set_iot_device", side_effect=paused_write),
            patch.object(self.hub.orch.planner, "build_streaming_prompt",
                         wraps=self.hub.orch.planner.build_streaming_prompt) as build_prompt,
            patch.object(self.store, "enqueue_memory_event", side_effect=record_receipt),
        ):
            self.assertIsNone(await self._dispatch("打开客厅灯", self._speaker_snap("resident")))
            try:
                await asyncio.wait_for(worker.entered.wait(), 2)
                self.session._retire_video_source(permanent=False)
            finally:
                worker.release.set()
            nodes = await self._wait_for_finished_nodes()
            self.assertEqual([(node["tool"], node["status"]) for node in nodes], [("iot_set_device", "DONE")])
            await asyncio.wait_for(recorded_receipt.wait(), 2)

        self.assertEqual(build_prompt.call_args.kwargs["speaker_person_id"], "resident")
        self.assertEqual(next(device["power"] for device in self.hub.hal.list_iot_devices()
                              if device["did"] == "light_living_01"), "on")
        self.assertTrue(all(receipt["speaker_person_id"] == "" for receipt in task_receipts))

    async def test_admin_self_targeted_memory_checks_camera_at_database_admission(self):
        self.session.principal_role = "admin"
        person = self.store.upsert_person("Fixture resident", embedding=[1.0, 0.0])
        person_id = person["person_id"]
        task = {
            "id": "remember", "tool": "memory_upsert",
            "args": {"domain": "person", "entity": "我", "key": "周末饮品", "value": "乌龙茶"},
        }
        self.hub.orch.llm = _ScriptedPlanner([task])
        worker = r24._PauseWorker(self.loop)
        write_attribute = self.store.upsert_person_attribute

        def paused_write(*args, **kwargs):
            worker.wait()
            return write_attribute(*args, **kwargs)

        with patch.object(self.store, "upsert_person_attribute", side_effect=paused_write):
            self.assertIsNone(await self._dispatch("记住我周末喜欢喝乌龙茶", self._speaker_snap(person_id)))
            try:
                await asyncio.wait_for(worker.entered.wait(), 2)
                self.session._retire_video_source(permanent=False)
            finally:
                worker.release.set()
            nodes = await self._wait_for_finished_nodes()

        self.assertEqual(self.store.list_person_attributes(person_id), [])
        self.assertEqual([item["display_name"] for item in self.store.list_persons()], ["Fixture resident"])
        self.assertEqual(next(node["status"] for node in nodes if node["tool"] == "memory_upsert"), "FAILED")

        self.session._resume_video_source()
        recorded_preference = asyncio.Event()

        def record_preference(*args, **kwargs):
            result = write_attribute(*args, **kwargs)
            self.loop.call_soon_threadsafe(recorded_preference.set)
            return result

        with patch.object(self.store, "upsert_person_attribute", side_effect=record_preference):
            self.assertIsNone(await self._dispatch("记住我周末喜欢喝乌龙茶", self._speaker_snap(person_id)))
            await asyncio.wait_for(recorded_preference.wait(), 2)
            await self._wait_for_finished_nodes()
        self.assertEqual([item["attr_value"] for item in self.store.list_person_attributes(person_id)], ["乌龙茶"])


if __name__ == "__main__":
    unittest.main()
