"""Regression unit tests for Round-2 P0 & P1 fixes (thread pools, ack unblock, stale FINAL_SUMMARY,
unspecified-room lighting fast path, short-cmd EOT bypass, gate post-guards, SQLite WAL checkpoint)."""
from __future__ import annotations

import ast
import pathlib
import tempfile
import threading
import time
import unittest
from typing import Any

from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.evidence_synthesizer import EvidenceSynthesizer
from embodied_skill_runtime.intent_router import IntentRouter
from embodied_skill_runtime.llm_client import CloudPlannerClient
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, TaskFrame, WorldBlackboard, WorldGraphStore


class _CountingSlowStreamLLM:
    """Stub LLM client simulating slow streaming responses or counting unexpected calls."""

    configured = True

    def __init__(self, delay_s: float = 0.0, lines: list[str] | None = None, raise_chat: Exception | None = None) -> None:
        self.delay_s = float(delay_s)
        self.lines = list(lines or [])
        self.raise_chat = raise_chat
        self.stream_calls = 0
        self.chat_calls: list[dict[str, Any]] = []

    def chat_stream_lines(self, messages, on_line=None, role="streaming_planner", max_tokens=520, temperature=0.0, timeout=20.0, should_abort=None):
        self.stream_calls += 1
        t0 = time.monotonic()
        while (time.monotonic() - t0) < self.delay_s:
            if should_abort is not None and should_abort():
                return "", {"ok": False, "aborted": True, "model": "stub"}
            time.sleep(0.02)
        for ln in self.lines:
            if should_abort is not None and should_abort():
                return "", {"ok": False, "aborted": True, "model": "stub"}
            if on_line is not None:
                on_line(ln)
        return "\n".join(self.lines), {"ok": True, "model": "stub", "latency_s": round(time.monotonic() - t0, 3)}

    def chat(self, messages, role="", max_tokens=200, temperature=0.0, timeout=12.0):
        self.chat_calls.append({"role": role, "timeout": timeout, "max_tokens": max_tokens})
        if self.raise_chat is not None:
            raise self.raise_chat
        return "", {"ok": False, "model": "stub"}


class TestV10P0P1Round2Fixes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = pathlib.Path(self._tmp.name) / "wg_r2.sqlite"
        self.wg = WorldGraphStore(self.db_path)
        self.hal = MockRobotHAL(speed_scale=0.05)
        self.hw_bb = HardwareStateBlackboard()
        self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot(), force=True)
        self.bb = WorldBlackboard(self.wg, self.hw_bb)
        self.llm = CloudPlannerClient(api_key="", config_path="")
        self.orch = AsyncPreemptibleOrchestrator(
            hal=self.hal, wg=self.wg, bb=self.bb, hw_bb=self.hw_bb, llm=self.llm
        )

    def tearDown(self) -> None:
        self.orch.shutdown()
        self.wg.close()
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # P0-1a: Server thread pool isolation (orch_exec separated from cpu_exec)
    # ------------------------------------------------------------------
    def test_01_server_isolates_orch_exec_from_cpu_exec(self) -> None:
        src = pathlib.Path("server/smart_duplex_embodied_server.py").read_text(encoding="utf-8")
        self.assertIn('ThreadPoolExecutor(max_workers=4, thread_name_prefix="emb-cpu")', src)
        self.assertIn('ThreadPoolExecutor(max_workers=6, thread_name_prefix="emb-orch")', src)
        self.assertIn("orch_exec", src)
        self.assertIn("getattr(engine, 'orch_exec', None)", src)
        self.assertIn("wait_ack_timeout=0.0", src)
        tree = ast.parse(src)
        self.assertIsNotNone(tree)

    # ------------------------------------------------------------------
    # P0-1b: Non-blocking wait_ack_timeout=0.0 & prompt ack_ev unblock on empty ack
    # ------------------------------------------------------------------
    def test_02_async_utterance_zero_wait_and_empty_ack_unblock(self) -> None:
        slow_llm = _CountingSlowStreamLLM(
            delay_s=0.35,
            lines=[
                '{"type":"ack","text":""}',
                '{"type":"task","id":"t1","tool":"reminder_manage","args":{"action":"list"},"depends_on":[]}',
                '{"type":"meta","keep_alive":[],"rejected":[],"needs_observe_loop":false}',
            ],
        )
        self.orch.llm = slow_llm  # type: ignore[assignment]
        self.orch.planner.llm = slow_llm  # type: ignore[assignment]

        t0 = time.monotonic()
        r0 = self.orch.handle_utterance("查一下我有哪些待办提醒", async_mode=True, wait_ack_timeout=0.0)
        elapsed0 = time.monotonic() - t0
        self.assertTrue(r0.get("ok"))
        self.assertTrue(r0.get("queued"))
        self.assertLess(elapsed0, 0.25, f"wait_ack_timeout=0.0 blocked for {elapsed0:.2f}s")
        self.orch.wait_until_idle(timeout=5.0)

        # Even with empty ack text (""), once node arrives ack_ev unblocks immediately without waiting full timeout
        slow_stream = _CountingSlowStreamLLM(
            delay_s=0.1,
            lines=[
                '{"type":"ack","text":""}',
                '{"type":"task","id":"t1","tool":"reminder_manage","args":{"action":"list"},"depends_on":[]}',
                '{"type":"meta","keep_alive":[],"rejected":[],"needs_observe_loop":false}',
            ],
        )
        self.orch.llm = slow_stream  # type: ignore[assignment]
        self.orch.planner.llm = slow_stream  # type: ignore[assignment]
        t1 = time.monotonic()
        r1 = self.orch.handle_utterance("帮我看下待办列表", async_mode=True, wait_ack_timeout=3.5)
        elapsed1 = time.monotonic() - t1
        self.assertTrue(r1.get("ok"))
        self.assertLess(elapsed1, 1.5, f"Empty ack stalled handle_utterance for {elapsed1:.2f}s")
        self.orch.wait_until_idle(timeout=5.0)

    # ------------------------------------------------------------------
    # P0-1c: Stale epoch FINAL_SUMMARY is NEVER emitted after newer command arrives
    # ------------------------------------------------------------------
    def test_03_stale_epoch_final_summary_suppressed_by_newer_command(self) -> None:
        r_off = self.orch.handle_utterance("关灯。", async_mode=False)
        self.assertTrue(r_off.get("ok"))
        stale_ep = int(r_off["epoch_id"])
        stale_nodes = [
            n for n in []
        ]
        entered_synth = threading.Event()
        release_synth = threading.Event()
        orig_synth = self.orch.synthesizer.synthesize

        def _slow_synth(nodes, rejected, cleaned=None):
            entered_synth.set()
            release_synth.wait(timeout=3.0)
            return orig_synth(nodes, rejected, cleaned=cleaned)

        self.orch.synthesizer.synthesize = _slow_synth  # type: ignore[method-assign]
        t = threading.Thread(
            target=lambda: self.orch._finalize_epoch_async(stale_ep, stale_nodes, []),
            daemon=True,
        )
        # Re-open same stale_ep scenario using Epoch bump while _finalize_epoch_async is in synth
        self.bb.proactive_events.clear()
        t.start()
        self.assertTrue(entered_synth.wait(timeout=2.0))

        # Newer command arrives and bumps epoch via "开灯。"
        self.orch.synthesizer.synthesize = orig_synth  # type: ignore[method-assign]
        r_on = self.orch.handle_utterance("开灯。", async_mode=False)
        self.assertTrue(r_on.get("ok"))
        self.assertGreater(int(r_on["epoch_id"]), stale_ep)

        release_synth.set()
        t.join(timeout=2.0)

        # Ensure zero FINAL_SUMMARY events belong to stale_ep!
        stale_evs = [
            ev for ev in list(self.bb.proactive_events)
            if getattr(ev, "kind", "") == "FINAL_SUMMARY" and int(getattr(ev, "epoch_id", 0) or 0) == stale_ep
        ]
        self.assertEqual(stale_evs, [], f"Stale epoch emitted FINAL_SUMMARY: {stale_evs}")
        devs = {d["did"]: d["power"] for d in self.hal.list_iot_devices()}
        self.assertEqual(devs["light_living_01"], "on")

    # ------------------------------------------------------------------
    # P0-2 + P1-3: Unspecified room lighting ("我觉得房间有一点暗") keeps movie ON in <0.5s
    # ------------------------------------------------------------------
    def test_04_unspecified_room_dark_keeps_movie_and_uses_fast_path(self) -> None:
        r_mov = self.orch.handle_utterance("打开投影放电影", async_mode=False)
        self.assertTrue(r_mov.get("ok"))
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "on")
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "playing")

        # Install counting stub LLM: implicit dimness fast-path MUST NOT invoke cloud planner or suspend movie!
        spy_llm = _CountingSlowStreamLLM(delay_s=2.0)
        self.orch.llm = spy_llm  # type: ignore[assignment]
        self.orch.planner.llm = spy_llm  # type: ignore[assignment]

        for utt in ("我觉得房间有一点暗。", "我觉得屋里有点黑", "书房太暗了看不清书", "房间有点暗"):
            t0 = time.monotonic()
            res = self.orch.handle_utterance(utt, async_mode=False)
            dt = time.monotonic() - t0
            self.assertTrue(res.get("ok"), (utt, res))
            self.assertLess(dt, 0.8, f"{utt!r} took {dt:.2f}s (expected fast local execution)")

        self.assertEqual(spy_llm.stream_calls, 0, "Implicit dimness fast-path unexpectedly called cloud planner")
        hw_after = self.hal.get_hardware_snapshot().actuators
        self.assertEqual(hw_after["projector_power"], "on", "Movie projector dropped after room dark light command!")
        self.assertEqual(hw_after["media_state"], "playing", "Movie playback stopped after room dark light command!")
        devs = {d["did"]: d["power"] for d in self.hal.list_iot_devices()}
        self.assertEqual(devs["light_living_01"], "on")
        self.assertEqual(list(self.bb.iter_active_task_frames()), [])

    def test_05_complex_utterances_bypass_fast_iot_light_path(self) -> None:
        hw_d = self.hal.get_hardware_snapshot().to_dict()
        devs = self.hal.list_iot_devices()
        for complex_utt in (
            "把客厅灯打开顺便放电影",
            "客厅灯开着吗？",
            "以后每天晚上十点自动关闭客厅灯",
            "去卧室看看暗不暗，暗的话开灯",
            "把客厅和卧室的灯都打开",
            "把空调调到26度",
            "记住我不吃辣",
        ):
            self.assertIsNone(
                self.orch._try_fast_iot_light_plan(complex_utt, hw_d, devs),
                f"Complex utterance {complex_utt!r} wrongly matched fast IoT light path",
            )

    def test_06_synthesize_with_resume_caps_llm_timeout_and_falls_back(self) -> None:
        timeout_llm = _CountingSlowStreamLLM(raise_chat=TimeoutError("simulated cloud timeout"))
        synth = EvidenceSynthesizer(timeout_llm)  # type: ignore[arg-type]
        frame = TaskFrame(
            frame_id="tf_t1",
            original_utterance="去卧室找猫",
            pause_reason="SIDE_PREEMPT",
            status="SUSPENDED",
            created_at=time.time(),
            paused_at=time.time(),
            nodes=[{"id": "n1", "tool": "navigate_to_room", "args": {"room_name": "卧室"}, "status": "PENDING"}],
        )
        spoken, _, _, dec = synth.synthesize_with_resume(
            [],
            [],
            suspended_frame=frame,
            hw_snap=self.hal.get_hardware_snapshot().to_dict(),
            iot_devs=self.hal.list_iot_devices(),
            interrupt_utterance="关灯",
        )
        self.assertTrue(bool(spoken))
        self.assertIn(dec.decision, ("ASK_TO_RESUME", "DROP", "HOLD"))
        self.assertEqual(len(timeout_llm.chat_calls), 1)
        self.assertLessEqual(float(timeout_llm.chat_calls[0]["timeout"]), 4.5)

    # ------------------------------------------------------------------
    # P1-1 & P1-2: Short command EOT bypass, compound PURE_STOP_RE, gate post-guards
    # ------------------------------------------------------------------
    def test_07_short_cmd_eot_bypass_and_compound_pure_stop(self) -> None:
        # Read regexes/functions directly via AST/exec to avoid importing optional heavy GPU deps during unit tests
        vis_src = pathlib.Path("vision_base/smart_duplex_vision_server.py").read_text(encoding="utf-8")
        tree = ast.parse(vis_src)
        re_m = __import__("re")
        ns: dict[str, Any] = {"re": re_m, "strip_all_punct": lambda s: re_m.sub(r"[\s，,。\.！？!?~～、]+", "", (s or "").strip())}
        want_assigns = {"PURE_STOP_RE", "SHORT_COMPLETE_CMD_RE"}
        want_funcs = {"strip_all_punct", "is_pure_stop_command", "is_short_complete_command"}
        mod_nodes = []
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id in want_assigns:
                        mod_nodes.append(node)
            elif isinstance(node, ast.FunctionDef) and node.name in want_funcs:
                mod_nodes.append(node)
        code = compile(ast.Module(body=mod_nodes, type_ignores=[]), "<vis_subset>", "exec")
        exec(code, ns)

        is_pure_stop = ns["is_pure_stop_command"]
        is_short_cmd = ns["is_short_complete_command"]

        for p in ("停一下别说了", "先停一下别说了", "好了别说了", "行了别说了", "停一下", "别说了", "停"):
            self.assertTrue(is_pure_stop(p), f"Expected compound pure stop True for {p!r}")
        for p in ("停一下帮我开灯", "别说了介绍一下英伟达", "停一停去客厅看看"):
            self.assertFalse(is_pure_stop(p), f"Follow-up request {p!r} MUST NOT match is_pure_stop_command")

        for s in ("开灯。", "关灯", "打开灯光", "把客厅吸顶灯关掉", "我觉得房间有一点暗。", "暂停", "大点声"):
            self.assertTrue(is_short_cmd(s), f"Expected short complete cmd True for {s!r}")
        for s in ("把客厅", "帮我打开", "我想看", "嗯", "打开", "客厅"):
            self.assertFalse(is_short_cmd(s), f"Incomplete fragment {s!r} MUST NOT bypass EOT wait")

    def test_08_gate_post_guard_and_selftalk_c_to_k_tightening(self) -> None:
        # Non-robot door-access / OA permission statements -> R
        for txt in ("客厅门禁权限要重新录", "卧室门禁权限要重新录", "老板批了自动报销流程"):
            lbl, rsn = IntentRouter.apply_gate_5state_post_guard("K", {"K": 0.99, "R": 0.01}, text=txt, task_state="无")
            self.assertEqual(lbl, "R", (txt, lbl, rsn))

        # Self-talk muttered lost object -> R, and NO C->K promotion
        for stxt in ("哎我钥匙放哪了", "唉，我手机放哪儿了？"):
            lbl, rsn = IntentRouter.apply_gate_5state_post_guard("K", {"K": 0.98, "R": 0.02}, text=stxt, task_state="无")
            self.assertEqual(lbl, "R", (stxt, lbl, rsn))
            promo, _ = IntentRouter.should_promote_c_to_k(stxt, has_active_tasks=False, has_active_leases=False)
            self.assertFalse(promo, f"Self-talk {stxt!r} promoted C->K")

        # Explicit robot search request MUST still stay K & promote C->K
        for qtxt in ("帮我找一下钥匙", "理想同学我的钥匙放哪了"):
            lbl, _ = IntentRouter.apply_gate_5state_post_guard("K", {"K": 0.95, "R": 0.05}, text=qtxt, task_state="无")
            self.assertEqual(lbl, "K")
            promo, _ = IntentRouter.should_promote_c_to_k(qtxt, has_active_tasks=False, has_active_leases=False)
            self.assertTrue(promo, f"Explicit robot request {qtxt!r} failed C->K")

        # Idle isolated "暂停" -> R, while active/movie "暂停" stays K
        lbl_idle, _ = IntentRouter.apply_gate_5state_post_guard("K", {"K": 0.99}, text="暂停", task_state="无")
        self.assertEqual(lbl_idle, "R")
        lbl_busy, _ = IntentRouter.apply_gate_5state_post_guard(
            "K", {"K": 0.99}, text="暂停", task_state="投影播放中", has_active_leases=True
        )
        self.assertEqual(lbl_busy, "K")

        # Valid autonomy & topic switch MUST stay untouched
        self.assertEqual(
            IntentRouter.apply_gate_5state_post_guard("K", {"K": 0.99}, text="以后每天晚上十点自动关闭客厅灯")[0],
            "K",
        )
        self.assertEqual(
            IntentRouter.apply_gate_5state_post_guard("C", {"C": 0.99}, text="算了，要不你介绍一下英伟达吧。", task_state="投影播放中")[0],
            "C",
        )

    # ------------------------------------------------------------------
    # P1-4: SQLite WAL checkpoint & maintenance cycle integration
    # ------------------------------------------------------------------
    def test_09_world_memory_wal_checkpoint_and_maintenance_cycle(self) -> None:
        for i in range(25):
            self.wg.add_episode(f"测试情景记录 #{i}", room_name="客厅")
        cp = self.wg.checkpoint_wal("PASSIVE")
        self.assertIn("busy", cp)
        self.assertIn("log_frames", cp)
        self.assertIn("checkpointed_frames", cp)
        self.assertEqual(cp["busy"], 0)

        proc = AsyncMemoryProcessor(self.wg, llm=None, use_llm=False)
        m_res = proc.run_maintenance_cycle()
        self.assertIn("wal_checkpointed_frames", m_res)


if __name__ == "__main__":
    unittest.main()
