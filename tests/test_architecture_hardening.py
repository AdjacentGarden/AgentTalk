"""Adversarial & Architectural Hardening Tests Across All 5 Review Domains.

Verifies:
  1. Concurrency, AB-BA deadlock immunity, HAL post-sleep epoch fencing, monotonic telemetry, SQLite crash recovery
  2. Actuator safety invariants (no chassis motion with projector on / head >= 12°, fail-closed SafetyKernel, NPU overheat)
  3. Full-duplex voice policy (gate task_state priority, split-mass dead-zone, valid_through_epoch, P1 non-self-preemption, routing)
  4. Task lifecycle, HW_FAULT diagnostic-before-recovery HOLD, movie close, follow pause/resume, domain frame matching, drift repair
  5. Cloud LLM failure modes (mid-stream truncation, malformed ok=True, superseded abort), APPEND_QUEUE, SIDE_QUERY, pending_react
"""
from __future__ import annotations

import json
import pathlib
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embodied_skill_runtime import (
    AsyncPreemptibleOrchestrator,
    CloudPlannerClient,
    EvidenceSynthesizer,
    HardwareSnapshot,
    HardwareStateBlackboard,
    IntentRouter,
    MockRobotHAL,
    SafetyKernel,
    TaskFrame,
    WorldBlackboard,
    WorldGraphStore,
    can_silent_pure_stop,
    compute_gate_task_state,
    enqueue_arbiter_event,
    is_proactive_event_stale,
    resolve_5state_split_mass,
    should_defer_arbiter_event,
    should_retract_barge_confirmed,
)
from embodied_skill_runtime.world_memory import ProactiveEvent


class _ScriptedLLM(CloudPlannerClient):
    """Configurable test double for CloudPlannerClient failure/edge modes."""

    def __init__(self, mode: str = "mid_abort") -> None:
        super().__init__(api_key="scripted-key", config_path="/nonexistent/path.json")
        self.mode = mode
        self.calls: list[str] = []

    def chat_stream_lines(self, messages, on_line, role="streaming_planner", should_abort=None, **kwargs):
        self.calls.append(f"stream:{role}")
        if self.mode == "mid_abort":
            on_line('{"type":"ack","text":"好的，我这就去。"}')
            on_line('{"type":"task","id":"t1","tool":"navigate_to_room","args":{"room_name":"卧室"},"depends_on":[]}')
            return "", {"ok": False, "mid_stream_abort": True, "error": "stream_truncated_before_done", "model": "mock", "latency_s": 0.01}
        if self.mode == "mid_abort_slow_running":
            on_line('{"type":"ack","text":"好的，我这就去卧室。"}')
            on_line('{"type":"task","id":"t1","tool":"navigate_to_room","args":{"room_name":"卧室"},"depends_on":[]}')
            time.sleep(0.12)  # Let scheduler tick (40ms) actually launch t1 into RUNNING before stream aborts!
            return "", {"ok": False, "mid_stream_abort": True, "error": "tcp_reset_mid_stream", "model": "mock", "latency_s": 0.12}
        if self.mode == "malformed_ok":
            on_line("not-json-garbage")
            return "not-json-garbage", {"ok": True, "model": "mock", "latency_s": 0.01}
        if self.mode == "aborted_superseded":
            return "", {"ok": False, "aborted": True, "model": "mock", "latency_s": 0.01}
        if self.mode == "append_missing_id":
            on_line('{"type":"decision","mode":"APPEND_QUEUE","ack":"好的，顺便追加。"}')
            on_line('{"type":"task","tool":"head_control","args":{"pitch_deg":26.0}}')
            on_line('{"type":"meta","keep_alive":["head_up","projector_on"],"rejected":[]}')
            return "", {"ok": True, "model": "mock", "latency_s": 0.01}
        if self.mode == "side_multi_query":
            on_line('{"type":"decision","mode":"SIDE_QUERY","ack":"","answer":""}')
            on_line('{"type":"task","id":"sq1","tool":"query_online_info","args":{"topic":"weather","query":"今天天气"}}')
            on_line('{"type":"task","id":"sq2","tool":"query_hardware_state","args":{"domains":"power"}}')
            on_line('{"type":"meta","keep_alive":[],"rejected":[]}')
            return "", {"ok": True, "model": "mock", "latency_s": 0.01}
        if self.mode == "react_missing_id":
            return "", {"ok": False, "model": "mock", "latency_s": 0.0}
        return "", {"ok": False, "model": "mock", "latency_s": 0.0}

    def chat(self, messages, role="resume_arbiter", **kwargs):
        self.calls.append(f"chat:{role}")
        if role == "react_loop":
            if self.mode == "react_done":
                return json.dumps({"action": "DONE", "thought": "done", "say": "", "tasks": [], "question": ""}), {"ok": True, "model": "mock", "latency_s": 0.01}
            if self.mode == "react_ask":
                return json.dumps({"action": "ASK", "thought": "need_help", "say": "", "tasks": [], "question": "您记得眼镜大概放在哪个房间吗？"}), {"ok": True, "model": "mock", "latency_s": 0.01}
            if self.mode == "react_crash":
                raise RuntimeError("simulated_react_llm_boom")
            if self.mode == "react_missing_id":
                return json.dumps({
                    "action": "CONTINUE",
                    "thought": "go study",
                    "say": "去书房看看。",
                    "tasks": [
                        {"tool": "navigate_to_room", "args": {"room_name": "书房"}},
                        {"tool": "active_visual_inspect", "args": {"question": "找眼镜", "pitch_deg": 0.0, "restore_head": True}},
                    ],
                }, ensure_ascii=False), {"ok": True, "model": "mock", "latency_s": 0.01}
        if role == "resume_arbiter" and self.mode == "arbiter_crash":
            raise RuntimeError("simulated_resume_arbiter_boom")
        if role == "resume_arbiter" and self.mode == "eager_auto_resume":
            return json.dumps({
                "spoken_reply": "急停已恢复，我马上自己冲过去继续找猫！",
                "resume_decision": "AUTO_RESUME",
                "resume_reason": "eager",
            }, ensure_ascii=False), {"ok": True, "model": "mock", "latency_s": 0.01}
        return "", {"ok": False, "model": "mock", "latency_s": 0.0}


class TestArchitectureHardening(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = pathlib.Path(self._tmp.name) / "world_graph.sqlite"
        self.hal = MockRobotHAL(speed_scale=0.03)
        self.wg = WorldGraphStore(self.db_path)
        self.hw_bb = HardwareStateBlackboard()
        self.bb = WorldBlackboard(self.wg, self.hw_bb)
        self.llm = CloudPlannerClient(api_key="", config_path="/nonexistent/path.json")
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw_bb, self.llm)

    def tearDown(self) -> None:
        self.orch.shutdown()
        self.wg.close()
        self._tmp.cleanup()

    def _wait_active_tool(self, tool_name: str, timeout: float = 4.0) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout:
            snap = self.orch.get_dag_snapshot()
            if any(n.get("tool") == tool_name and n.get("status") in ("PENDING", "RUNNING") for n in snap.get("nodes") or []):
                return True
            time.sleep(0.02)
        return False

    # === Domain 1: Concurrency, Deadlock Immunity, Fencing & SQLite Resilience ===

    def test_01_abba_deadlock_stress_and_hal_post_sleep_fencing(self) -> None:
        """Concurrent cleanup/orchestrator/HAL patch hammering must complete cleanly with zero deadlock,
        and stale-epoch HAL calls must NEVER mutate state after sleep."""
        errors: list[Exception] = []
        stop_ev = threading.Event()

        def worker_cleanup() -> None:
            try:
                for i in range(20):
                    if stop_ev.is_set():
                        return
                    ep = self.orch.epoch_id
                    self.orch.cleanup.acquire(ep, "head_up", "head_tilted")
                    self.orch.cleanup.release_unused(set(), reason="stress", max_epoch=ep, fence_epoch=ep, is_stale=lambda e=ep: self.orch._is_stale(e))
            except Exception as exc:
                errors.append(exc)

        def worker_snapshots() -> None:
            try:
                for _ in range(30):
                    if stop_ev.is_set():
                        return
                    self.orch.get_dag_snapshot()
                    self.bb.snapshot()
                    self.hal.patch_hardware({"power": {"battery_pct": 80}})
            except Exception as exc:
                errors.append(exc)

        def worker_utterances() -> None:
            try:
                for u in ("打开客厅灯", "关闭客厅灯", "前摄拍个照片"):
                    self.orch.handle_utterance(u, async_mode=True)
                    time.sleep(0.02)
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=worker_cleanup),
            threading.Thread(target=worker_cleanup),
            threading.Thread(target=worker_snapshots),
            threading.Thread(target=worker_utterances),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=6.0)
            self.assertFalse(t.is_alive(), "Deadlock detected in concurrent stress test!")
        stop_ev.set()
        self.assertEqual(errors, [])

        # Verify post-sleep HAL epoch fencing on set_iot_device
        self.hal.speed_scale = 0.5
        self.hal.set_iot_device("light_living_01", "off")
        self.hal.advance_epoch(100)
        res_box: dict[str, Any] = {}

        def slow_stale_iot() -> None:
            res_box["r"] = self.hal.set_iot_device("light_living_01", "on", epoch_id=100)

        th = threading.Thread(target=slow_stale_iot)
        th.start()
        time.sleep(0.02)
        self.hal.advance_epoch(101)  # Fence epoch 100 while it is mid-sleep!
        th.join(timeout=3.0)
        self.assertTrue(res_box["r"].get("stale_epoch"))
        devs = {d["did"]: d["power"] for d in self.hal.list_iot_devices()}
        self.assertEqual(devs["light_living_01"], "off", "Stale HAL call mutated IoT state after epoch bump!")

    def test_02_monotonic_telemetry_and_sqlite_crash_recovery(self) -> None:
        """Stale telemetry snapshot must not roll back newer P0 SAFE_STOP; SQLite self-heals corrupt rows & crash recovery."""
        hw_local = HardwareStateBlackboard()
        s_new = HardwareSnapshot(ts=200.0)
        s_new.mobility["nav_stack_state"] = "SAFE_STOP"
        s_old = HardwareSnapshot(ts=199.0)
        s_old.mobility["nav_stack_state"] = "NAVIGATION"
        self.assertTrue(hw_local.update_snapshot(s_new))
        self.assertFalse(hw_local.update_snapshot(s_old))
        self.assertEqual(hw_local.snapshot()["mobility"]["nav_stack_state"], "SAFE_STOP")

        # Insert a corrupt row + AWAITING_CONFIRM + SIDE_PREEMPT into SQLite and simulate process restart
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                "INSERT INTO task_frames (frame_id, status, paused_at, payload_json) VALUES (?, ?, ?, ?)",
                ("tf_corrupt", "SUSPENDED", time.time(), "{broken_json"),
            )
            conn.commit()
        self.bb.push_task_frame(TaskFrame(
            frame_id="tf_await",
            original_utterance="去卧室找猫",
            pause_reason="SIDE_PREEMPT",
            status="AWAITING_CONFIRM",
            nodes=[{"id": "t1", "tool": "navigate_to_room", "args": {"room_name": "卧室"}, "status": "PAUSED"}],
        ))
        bb_reboot = WorldBlackboard(self.wg, self.hw_bb)
        frames = bb_reboot.iter_active_task_frames()
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].frame_id, "tf_await")
        self.assertEqual(frames[0].status, "DORMANT", "AWAITING_CONFIRM must demote to DORMANT across reboot!")
        self.assertEqual(frames[0].pause_reason, "USER_PAUSE", "SIDE_PREEMPT must downgrade to USER_PAUSE across reboot!")
        # Corrupt row must have been purged from SQLite
        with sqlite3.connect(str(self.db_path)) as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM task_frames WHERE frame_id = 'tf_corrupt'").fetchone()[0]
        self.assertEqual(cnt, 0)

    # === Domain 2: Safety & Hardware Preconditions ===

    def test_03_physical_invariant_no_chassis_motion_with_projector_or_head_up(self) -> None:
        """HAL rejects chassis motion if projector is on or head >= 12°, and Orchestrator safely tears down before moving."""
        # 1) Direct HAL physical defense-in-depth guard
        self.hal.set_head_pitch(26.0, wait=True)
        self.hal.projector_set("on", "movie")
        r_nav = self.hal.nav_goto(3.2, 1.6, 0.0, room_name="卧室", wait=True)
        self.assertFalse(r_nav.get("ok"))
        r_md = self.hal.move_delta(0.5)
        self.assertFalse(r_md.get("ok"))
        r_rot = self.hal.rotate_deg(45.0)
        self.assertFalse(r_rot.get("ok"))
        r_fol = self.hal.start_follow(0.6)
        self.assertFalse(r_fol.get("ok"))

        # 2) Orchestrator automatically tears down media -> projector -> head(0) before moving to bedroom
        self.orch.reset_runtime()
        self.orch.handle_utterance("打开投影播放大雄兔", async_mode=False, wait_timeout=10.0)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "on")
        self.assertGreaterEqual(self.hal.get_hardware_snapshot().actuators["head_pitch_deg"], 20.0)

        res = self.orch.handle_utterance("去卧室拍张照", async_mode=False, wait_timeout=10.0)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "卧室")
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "off")
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["head_pitch_deg"], 0.0)

        # 3) Fail-closed SafetyKernel checks
        self.assertFalse(SafetyKernel.check_hardware_preconditions("navigate_to_room", {}, {})[0])
        self.assertFalse(SafetyKernel.check_hardware_preconditions("active_visual_inspect", {}, {})[0])
        self.assertFalse(SafetyKernel.check_iot_device("feeder_01", "on", [])[0])
        self.assertFalse(SafetyKernel.check_iot_device("unknown_switch_99", "on", self.hal.list_iot_devices())[0])
        self.hal.inject_fault("lidar_offline")
        hw_lidar = self.hal.get_hardware_snapshot().to_dict()
        for mob_t in ("navigate_to_room", "move_delta", "rotate_deg", "start_follow_user"):
            self.assertFalse(SafetyKernel.check_hardware_preconditions(mob_t, {}, hw_lidar)[0], f"{mob_t} must fail on lidar offline")

    def test_04_npu_overheat_stops_fitness_and_fails_node_without_zombie_completion(self) -> None:
        """Injecting npu_overheat during fitness_counter must freeze frame, stop fitness_counter, and mark node FAILED."""
        self.hal.speed_scale = 0.2
        self.orch.handle_utterance("帮我数10个俯卧撑", async_mode=True)
        self.assertTrue(self._wait_active_tool("fitness_counter", timeout=4.0))
        time.sleep(0.15)
        self.hal.inject_fault("npu_overheat")
        self.orch.wait_until_idle(timeout=5.0)
        snap = self.orch.get_dag_snapshot()
        fit_nodes = [n for n in snap["nodes"] if n["tool"] == "fitness_counter"]
        self.assertEqual(len(fit_nodes), 1)
        self.assertEqual(fit_nodes[0]["status"], "FAILED", "NPU overheat must fail running fitness_counter (no zombie DONE)!")
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["fitness_state"], "idle")
        self.assertTrue(self.bb.has_resumable_frame())
        self.assertEqual(self.bb.peek_resumable_frame().pause_reason, "HW_FAULT")

    # === Domain 3: Full-Duplex Voice Policy & Intent Routing ===

    def test_05_voice_policy_task_state_split_mass_arbiter_and_pure_stop(self) -> None:
        """Verify voice_policy.py SSOT invariants used by smart_duplex_embodied_server.py."""
        # 1) task_state priority: active FOLLOW + low_battery_warn -> 跟随中 (not masked!)
        hw_fol_low = {
            "mobility": {"nav_stack_state": "NAVIGATION", "wheels_inhibited": False, "motion_mode": "FOLLOW"},
            "power": {"low_battery_warn": True},
            "actuators": {},
            "sensors_and_compute": {"npu_main_temp_c": 50.0, "front_cam_ok": True, "lidar_ok": True, "imu_ok": True},
        }
        self.assertEqual(compute_gate_task_state(hw_fol_low), "跟随中")
        # Halting SAFE_STOP beats everything
        hw_stop = {**hw_fol_low, "mobility": {**hw_fol_low["mobility"], "nav_stack_state": "SAFE_STOP"}}
        self.assertEqual(compute_gate_task_state(hw_stop), "硬件告警中")
        # NPU overheat triggers 硬件告警中 when idle
        hw_hot = {
            "mobility": {"nav_stack_state": "NAVIGATION", "wheels_inhibited": False, "motion_mode": "IDLE"},
            "power": {"low_battery_warn": False},
            "actuators": {},
            "sensors_and_compute": {"npu_main_temp_c": 88.0, "front_cam_ok": True, "lidar_ok": True, "imu_ok": True},
        }
        self.assertEqual(compute_gate_task_state(hw_hot), "硬件告警中")

        # 2) Split-mass dead-zone resolution
        lbl, promoted = resolve_5state_split_mass("R", {"C": 0.34, "K": 0.31, "R": 0.35})
        self.assertTrue(promoted)
        self.assertEqual(lbl, "C")
        lbl2, promoted2 = resolve_5state_split_mass("R", {"C": 0.25, "K": 0.35, "R": 0.40})
        self.assertTrue(promoted2)
        self.assertEqual(lbl2, "K")
        lbl3, promoted3 = resolve_5state_split_mass("R", {"C": 0.15, "K": 0.10, "R": 0.75})
        self.assertFalse(promoted3)
        self.assertEqual(lbl3, "R")

        # 3) Retract false prefix barge-in on overwhelming full-utterance R
        self.assertTrue(should_retract_barge_confirmed("R", {"C": 0.05, "K": 0.05, "R": 0.90}))
        self.assertFalse(should_retract_barge_confirmed("K", {"C": 0.10, "K": 0.85, "R": 0.05}))

        # 4) can_silent_pure_stop NEVER swallows stop during FOLLOW+low_battery, active lease, or AWAITING_CONFIRM
        self.assertFalse(can_silent_pure_stop(True, hw_snap=hw_fol_low, has_active_tasks=False, has_active_leases=False, has_awaiting_resume_confirm=False))
        hw_idle = {"mobility": {"motion_mode": "IDLE"}}
        self.assertFalse(can_silent_pure_stop(True, hw_snap=hw_idle, has_active_tasks=False, has_active_leases=True, has_awaiting_resume_confirm=False))
        self.assertFalse(can_silent_pure_stop(True, hw_snap=hw_idle, has_active_tasks=False, has_active_leases=False, has_awaiting_resume_confirm=True))
        self.assertTrue(can_silent_pure_stop(True, hw_snap=hw_idle, has_active_tasks=False, has_active_leases=False, has_awaiting_resume_confirm=False))

        # 5) VoiceOutputArbiter valid_through_epoch + coalescing + P1 non-self-preemption
        ev_auto = ProactiveEvent(seq=1, ts=1.0, kind="FINAL_SUMMARY", text="已关灯，继续找眼镜", priority="P1", epoch_id=5, meta={"valid_through_epoch": 6})
        self.assertFalse(is_proactive_event_stale(ev_auto, current_epoch=6), "AUTO_RESUME summary must stay valid across ep -> ep+1!")
        self.assertTrue(is_proactive_event_stale(ev_auto, current_epoch=7))

        heap: list[Any] = []
        seq = 0
        seq = enqueue_arbiter_event(heap, seq, ProactiveEvent(seq=1, ts=1.0, kind="FITNESS_REP", text="第1个", priority="P2", epoch_id=3))
        seq = enqueue_arbiter_event(heap, seq, ProactiveEvent(seq=2, ts=2.0, kind="FITNESS_REP", text="第2个", priority="P2", epoch_id=3))
        self.assertEqual(len(heap), 1, "FITNESS_REP should coalesce to latest rep")
        self.assertEqual(heap[0][2].text, "第2个")
        seq = enqueue_arbiter_event(heap, seq, ProactiveEvent(seq=3, ts=3.0, kind="FINAL_SUMMARY", text="完成", priority="P1", epoch_id=3))
        self.assertEqual(len(heap), 1, "FINAL_SUMMARY should prune stale ACK/FITNESS_REP from same epoch")
        self.assertEqual(heap[0][2].kind, "FINAL_SUMMARY")

        # P1 must NOT self-preempt active P1/P0 TTS turn; P0 ALWAYS preempts!
        self.assertTrue(should_defer_arbiter_event(1, in_speech=False, is_ai_speaking=True, qwen_in_flight=True, active_turn_priority="P1"))
        self.assertTrue(should_defer_arbiter_event(1, in_speech=False, is_ai_speaking=True, qwen_in_flight=False, active_turn_priority="P0"))
        self.assertFalse(should_defer_arbiter_event(0, in_speech=True, is_ai_speaking=True, qwen_in_flight=True, active_turn_priority="P1"))

    def test_06_intent_router_and_planner_edge_cases(self) -> None:
        """Verify question guard, FOLLOW-only speed reflex, wakeword strip, chat continuation, and NPU temp vs weather."""
        hw_nav = {"mobility": {"motion_mode": "NAV"}}
        hw_fol = {"mobility": {"motion_mode": "FOLLOW"}}
        # Question form must NOT trigger STOP_CHASSIS
        self.assertEqual(IntentRouter.route("为什么停下来了？", hw_nav, True).route, "HW_STATE_FAST_QUERY")
        # Speed reflex restricted to FOLLOW and excludes speech-rate cues
        self.assertNotEqual(IntentRouter.route("慢点", hw_nav, True).reflex_action, "SLOW_DOWN")
        self.assertEqual(IntentRouter.route("慢点", hw_fol, True).reflex_action, "SLOW_DOWN")
        self.assertNotEqual(IntentRouter.route("说慢点", hw_fol, True).reflex_action, "SLOW_DOWN")
        # Wakeword stripped on resume confirm
        self.assertTrue(IntentRouter.should_promote_c_to_k("理想同学，好，继续吧", has_awaiting_resume_confirm=True)[0])
        self.assertTrue(IntentRouter.should_promote_c_to_k("理想同学，不用了", has_awaiting_resume_confirm=True)[0])
        # Bare "明天还要上班" does not hijack active task
        self.assertFalse(IntentRouter.should_promote_c_to_k("明天还要上班呢", has_active_tasks=True)[0])
        # Expanded CHAT_CONTINUE_PAT protects "接着唱" / "继续刚才的故事"
        for utt in ("接着唱", "继续刚才的故事", "接着刚才的话题"):
            self.assertFalse(IntentRouter.should_promote_c_to_k(utt, has_suspended_frame=True)[0])
        # Lease-only movie not cancelled by pure chat dismissal "算了不聊了"
        self.assertFalse(IntentRouter.should_promote_c_to_k("算了不聊了", has_active_leases=True)[0])
        # NPU temperature vs weather temperature disambiguation
        self.assertEqual(IntentRouter.route("NPU温度多少", {}, False).route, "HW_STATE_FAST_QUERY")
        self.assertEqual(IntentRouter.route("今天温度多少", {}, False).route, "CHAT_OR_LIVE_VISION")

    # === Domain 4: Task Lifecycle, Movie Close, Follow Resume, HW_FAULT HOLD & Domain Matching ===

    def test_07_hw_fault_diagnostic_before_recovery_preserves_frame(self) -> None:
        """SAFE_STOP mid-nav -> '自检一下' returns HOLD (frame preserved!) -> '恢复急停' -> ASK_TO_RESUME -> '继续' finishes!"""
        self.hal.speed_scale = 0.6
        self.orch.handle_utterance("去卧室找猫", async_mode=True)
        self.assertTrue(self._wait_active_tool("navigate_to_room", timeout=3.0))
        self.hal.inject_fault("safe_stop")
        self.orch.wait_until_idle(timeout=5.0)
        self.assertTrue(self.bb.has_resumable_frame())

        # User runs a diagnostic BEFORE recovering SAFE_STOP -> MUST HOLD, NOT DROP!
        self.hal.speed_scale = 0.03
        diag_res = self.orch.handle_utterance("自检一下", async_mode=False, wait_timeout=10.0)
        self.assertEqual(((diag_res.get("final") or {}).get("resume_decision") or {}).get("decision"), "HOLD")
        self.assertTrue(self.bb.has_resumable_frame(), "Diagnostic before recovery must NOT drop HW_FAULT frame!")

        # Recovery requires clearing near obstacle first -> ASK_TO_RESUME!
        self.hal.inject_fault("clear_obstacle")
        rec_res = self.orch.handle_utterance("恢复急停", async_mode=False, wait_timeout=10.0)
        self.assertEqual(((rec_res.get("final") or {}).get("resume_decision") or {}).get("decision"), "ASK_TO_RESUME")
        go_res = self.orch.handle_utterance("继续", async_mode=False, wait_timeout=10.0)
        self.assertEqual(go_res.get("mode"), "RESUME_TASK")
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "卧室")

    def test_08_close_movie_lowers_head_no_zombie_frame_and_user_pause_preserved(self) -> None:
        """Closing a movie lowers head to 0° without freezing a zombie movie frame; all-lights-off does NOT drop paused movie;
        USER_PAUSE movie is never downgraded to SIDE_PREEMPT."""
        self.orch.handle_utterance("打开投影播放大雄兔", async_mode=False, wait_timeout=10.0)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "on")
        self.orch.handle_utterance("关闭电影", async_mode=False, wait_timeout=10.0)
        act = self.hal.get_hardware_snapshot().actuators
        self.assertEqual(act["media_state"], "stopped")
        self.assertEqual(act["projector_power"], "off")
        self.assertEqual(act["head_pitch_deg"], 0.0)
        self.assertFalse(self.bb.has_resumable_frame(), "Explicitly closing movie must NOT freeze a zombie TaskFrame!")

        # Start movie -> USER_PAUSE -> all_lights_off ("把全屋灯都关了") must NOT drop movie (dark room movie watching!)
        self.orch.handle_utterance("打开投影播放大雄兔", async_mode=False, wait_timeout=10.0)
        pause_r = self.orch.handle_utterance("暂停一下", async_mode=False)
        self.assertEqual(pause_r.get("mode"), "PAUSE_CURRENT")
        self.assertEqual(self.bb.peek_resumable_frame().pause_reason, "USER_PAUSE")
        res_off = self.orch.handle_utterance("把全屋灯都关了", async_mode=False, wait_timeout=10.0)
        self.assertEqual(((res_off.get("final") or {}).get("resume_decision") or {}).get("decision"), "HOLD")
        self.assertTrue(self.bb.has_resumable_frame(), "Turning off lights should NOT drop paused movie!")
        self.assertEqual(self.bb.peek_resumable_frame().pause_reason, "USER_PAUSE")

    def test_09_follow_pause_resume_domain_matching_and_relative_drift_drop(self) -> None:
        """FOLLOW mode pauses/resumes cleanly; domain matching picks named task; relative move_delta drops on room drift;
        pet finding does NOT drop glasses search; hard-capped LLM rewrites prose into question."""
        # 1) Persistent FOLLOW pause & resume
        self.orch.handle_utterance("跟我走", async_mode=False, wait_timeout=10.0)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["motion_mode"], "FOLLOW")
        pr = self.orch.handle_utterance("先停一下", async_mode=False)
        self.assertEqual(pr.get("mode"), "PAUSE_CURRENT")
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["motion_mode"], "IDLE")
        rr = self.orch.handle_utterance("继续", async_mode=False, wait_timeout=10.0)
        self.assertEqual(rr.get("mode"), "RESUME_TASK")
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["motion_mode"], "FOLLOW")
        self.orch.handle_utterance("全部停下", async_mode=False)
        self.assertFalse(self.bb.has_resumable_frame(include_dormant=True))
        self.assertFalse(self.bb.has_suspended_goal())

        # 2) Domain-matching frame selection beats blind LIFO
        self.bb.push_task_frame(TaskFrame(
            frame_id="tf_mov",
            original_utterance="播放《大雄兔》",
            pause_reason="USER_PAUSE",
            nodes=[{"id": "m1", "tool": "media_player", "args": {"action": "resume", "title": "大雄兔"}, "status": "PAUSED"}],
            checkpoints={"media": {"title": "大雄兔", "origin_room": "客厅白墙"}},
            origin_room="客厅白墙",
        ))
        self.bb.push_task_frame(TaskFrame(
            frame_id="tf_fit",
            original_utterance="帮我数10个俯卧撑",
            pause_reason="USER_PAUSE",
            nodes=[{"id": "f1", "tool": "fitness_counter", "args": {"exercise": "push_up", "target_count": 10, "start_count": 4}, "status": "PAUSED"}],
            checkpoints={"fitness": {"exercise": "push_up", "done_count": 4, "target_count": 10}},
            origin_room="客厅",
        ))
        picked = self.bb.find_matching_resumable_frame("继续看电影")
        self.assertIsNotNone(picked)
        self.assertEqual(picked.frame_id, "tf_mov")

        # 3) Relative move_delta dropped on room drift; finding pet does NOT drop glasses search
        hw_bed = self.hal.get_hardware_snapshot().to_dict()
        hw_bed["mobility"]["pose"]["known_room"] = "卧室"
        f_rel = TaskFrame(
            frame_id="tf_rel",
            original_utterance="往前走半米",
            pause_reason="SIDE_PREEMPT",
            nodes=[{"id": "m1", "tool": "move_delta", "args": {"forward_m": 0.5}, "status": "PAUSED"}],
            origin_room="客厅",
        )
        forced, _, _ = EvidenceSynthesizer.evaluate_resume_hard_guard(f_rel, hw_bed, [], [])
        self.assertEqual(forced, "DROP")

        f_glasses = TaskFrame(
            frame_id="tf_gl",
            original_utterance="帮我找一下眼镜",
            pause_reason="SIDE_PREEMPT",
            nodes=[{"id": "v1", "tool": "active_visual_inspect", "args": {"question": "找眼镜"}, "status": "PAUSED"}],
            origin_room="客厅",
        )
        pet_node = {"tool": "inspect_pet_here", "status": "DONE", "args": {"room_name": "卧室"}, "result": {"ok": True, "pet_detected": True}}
        forced_g, _, _ = EvidenceSynthesizer.evaluate_resume_hard_guard(f_glasses, self.hal.get_hardware_snapshot().to_dict(), [], [pet_node])
        self.assertIsNone(forced_g, "Finding a pet must NOT drop a suspended glasses search!")

        # 4) Hard-capped LLM AUTO_RESUME -> ASK_TO_RESUME rewrites affirmative prose into question
        synth = EvidenceSynthesizer(llm=_ScriptedLLM(mode="eager_auto_resume"))
        f_hw = TaskFrame(
            frame_id="tf_hw_cap",
            original_utterance="去卧室找猫",
            pause_reason="HW_FAULT",
            nodes=[{"id": "n1", "tool": "navigate_to_room", "args": {"room_name": "卧室"}, "status": "PAUSED"}],
            origin_room="客厅",
        )
        spoken, _, _, rdec = synth.synthesize_with_resume(
            [], [], suspended_frame=f_hw, hw_snap=self.hal.get_hardware_snapshot().to_dict(), iot_devs=[], interrupt_utterance="恢复急停"
        )
        self.assertEqual(rdec.decision, "ASK_TO_RESUME")
        self.assertTrue(rdec.hard_capped)
        self.assertIn("？", spoken)
        self.assertNotIn("冲过去", spoken, "Hard-capped affirmative LLM prose must be rewritten cleanly!")

    # === Domain 5: Cloud LLM Failure Modes, APPEND_QUEUE, SIDE_QUERY & pending_react ===

    def test_10_llm_truncation_malformed_append_side_and_pending_react_outcomes(self) -> None:
        """Verify mid-stream abort recovery, malformed ok=True fallback, APPEND_QUEUE post-finalize & chaining,
        SIDE_QUERY multi-query accumulation, and pending_react DONE/ASK/crash safety."""
        # 1) Mid-stream abort falls back cleanly without leaving partial nodes
        self.orch.shutdown()
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw_bb, _ScriptedLLM("mid_abort"))
        res_ma = self.orch.handle_utterance("把客厅灯关了", async_mode=False, wait_timeout=10.0)
        devs = {d["did"]: d["power"] for d in self.hal.list_iot_devices()}
        self.assertEqual(devs["light_living_01"], "off")
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "客厅", "Aborted partial nav must be cleared!")

        # 2) Malformed ok=True output falls back deterministically
        self.orch.shutdown()
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw_bb, _ScriptedLLM("malformed_ok"))
        self.orch.handle_utterance("打开客厅灯", async_mode=False, wait_timeout=10.0)
        devs2 = {d["did"]: d["power"] for d in self.hal.list_iot_devices()}
        self.assertEqual(devs2["light_living_01"], "on")

        # 3) SIDE_QUERY multi-query accumulates BOTH weather & battery
        self.orch.shutdown()
        self.hal.speed_scale = 0.5
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw_bb, CloudPlannerClient(api_key="", config_path="/nonexistent"))
        self.orch.handle_utterance("去卧室找猫", async_mode=True)
        self.assertTrue(self._wait_active_tool("navigate_to_room", timeout=3.0))
        self.orch.llm = _ScriptedLLM("side_multi_query")
        self.orch.planner.llm = self.orch.llm
        sq_res = self.orch.handle_utterance("顺便查下天气和电量", async_mode=False, wait_timeout=10.0)
        self.assertEqual(sq_res.get("mode"), "SIDE_QUERY")
        self.assertIn("多云转晴", sq_res.get("reply", ""))
        self.assertIn("电量", sq_res.get("reply", ""))
        self.orch.handle_utterance("全部停下", async_mode=False)

        # 4) APPEND_QUEUE with missing id chains head_control after navigate_to_room without KeyError
        self.orch.shutdown()
        self.hal.speed_scale = 0.4
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw_bb, CloudPlannerClient(api_key="", config_path="/nonexistent"))
        self.orch.handle_utterance("去卧室", async_mode=True)
        self.assertTrue(self._wait_active_tool("navigate_to_room", timeout=3.0))
        self.orch.llm = _ScriptedLLM("append_missing_id")
        self.orch.planner.llm = self.orch.llm
        app_res = self.orch.handle_utterance("顺便把头抬起来", async_mode=True)
        self.assertEqual(app_res.get("mode"), "APPEND_QUEUE")
        self.hal.speed_scale = 0.03
        self.orch.wait_until_idle(timeout=10.0)
        snap_app = self.orch.get_dag_snapshot()
        head_nodes = [n for n in snap_app["nodes"] if n["tool"] == "head_control"]
        self.assertEqual(len(head_nodes), 1)
        self.assertTrue(head_nodes[0]["depends_on"], "head_control must be chained after active navigate_to_room!")

        # 5) pending_react resume handles DONE, ASK, and LLM exception without wedging _streaming_open!
        for mode_name, expect_sub in (("react_done", "检查完毕"), ("react_ask", "大概放在哪个房间"), ("react_crash", "检查完毕")):
            self.orch.shutdown()
            llm_r = _ScriptedLLM(mode_name)
            self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw_bb, llm_r)
            fr = TaskFrame(
                frame_id=f"tf_pr_{mode_name}",
                original_utterance="帮我找一下眼镜",
                pause_reason="USER_PAUSE",
                nodes=[{"id": "t1", "tool": "active_visual_inspect", "args": {"question": "找眼镜"}, "status": "DONE"}],
                checkpoints={"pending_react": True, "react_round": 1, "visited_rooms": ["客厅"], "round_history": []},
                origin_room="客厅",
            )
            self.bb.push_task_frame(fr)
            r_out = self.orch.handle_utterance("继续", async_mode=False, wait_timeout=10.0)
            self.assertEqual(r_out.get("mode"), "RESUME_TASK")
            self.assertIn(expect_sub, r_out.get("reply", ""))
            self.assertFalse(self.orch._streaming_open, f"_streaming_open wedged on {mode_name}!")

    def test_11_cloud_planner_client_stream_eof_timeout_list_delta_and_abort(self) -> None:
        """Direct unit tests for CloudPlannerClient.chat_stream_lines: clean-EOF truncation, [DONE], list delta, abort & timeout."""

        class _FakeResp:
            def __init__(self, lines: list[bytes], delay_s: float = 0.0) -> None:
                self.status = 200
                self._lines = list(lines)
                self._delay_s = delay_s

            def readline(self) -> bytes:
                if self._delay_s > 0:
                    time.sleep(self._delay_s)
                return self._lines.pop(0) if self._lines else b""

            def read(self) -> bytes:
                return b""

        class _FakeConn:
            def __init__(self, resp: _FakeResp) -> None:
                self._resp = resp

            def request(self, *args, **kwargs) -> None:
                pass

            def getresponse(self) -> _FakeResp:
                return self._resp

            def close(self) -> None:
                pass

        # 1) Endpoint deduplication & empty filtering
        cli = CloudPlannerClient(
            api_key="k",
            config_path="/nonexistent",
            primary_base_url="https://a.example/v1",
            backup_base_url="https://a.example/v1",
        )
        self.assertEqual(cli._endpoints(), ["https://a.example/v1"])

        # 2) Clean-EOF truncation without [DONE] -> ok=False, mid_stream_abort=True
        trunc_lines = [
            b'data: {"choices":[{"delta":{"content":"{\\"type\\":\\"ack\\",\\"text\\":\\"hi\\"}\\n"}}]}\n',
        ]
        cli._open_conn = lambda base, timeout: (_FakeConn(_FakeResp(trunc_lines)), "/chat/completions")  # type: ignore[method-assign]
        seen: list[str] = []
        _, meta_t = cli.chat_stream_lines([{"role": "user", "content": "hi"}], on_line=seen.append)
        self.assertFalse(meta_t["ok"])
        self.assertTrue(meta_t.get("mid_stream_abort"))
        self.assertEqual(len(seen), 1)

        # 3) List delta.content + [DONE] -> ok=True
        ok_lines = [
            b'data: {"choices":[{"delta":{"content":[{"type":"text","text":"{\\"type\\":\\"ack\\",\\"text\\":\\"ok\\"}"}]}}]}\n',
            b"data: [DONE]\n",
        ]
        cli._open_conn = lambda base, timeout: (_FakeConn(_FakeResp(ok_lines)), "/chat/completions")  # type: ignore[method-assign]
        seen2: list[str] = []
        _, meta_ok = cli.chat_stream_lines([{"role": "user", "content": "hi"}], on_line=seen2.append)
        self.assertTrue(meta_ok["ok"])
        self.assertEqual(len(seen2), 1)

        # 4) should_abort checked before trailing flush (suppresses trailing line!)
        abort_flag = [False]
        trail_lines = [
            b'data: {"choices":[{"delta":{"content":"{\\"type\\":\\"ack\\",\\"text\\":\\"trailing\\"}"}}]}\n',
        ]
        cli._open_conn = lambda base, timeout: (_FakeConn(_FakeResp(trail_lines)), "/chat/completions")  # type: ignore[method-assign]
        seen3: list[str] = []

        def _abort_after_first() -> bool:
            if abort_flag[0]:
                return True
            abort_flag[0] = True
            return False

        _, meta_ab = cli.chat_stream_lines([{"role": "user", "content": "hi"}], on_line=seen3.append, should_abort=_abort_after_first)
        self.assertTrue(meta_ab.get("aborted"))
        self.assertEqual(seen3, [])

        # 5) Wall-clock timeout inside SSE loop
        slow_lines = [
            b'data: {"choices":[{"delta":{"content":"{\\"type\\":\\"ack\\",\\"text\\":\\"1\\"}\\n"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"{\\"type\\":\\"ack\\",\\"text\\":\\"2\\"}\\n"}}]}\n',
        ]
        cli._open_conn = lambda base, timeout: (_FakeConn(_FakeResp(slow_lines, delay_s=0.06)), "/chat/completions")  # type: ignore[method-assign]
        _, meta_to = cli.chat_stream_lines([{"role": "user", "content": "hi"}], on_line=lambda _: None, timeout=0.04)
        self.assertFalse(meta_to["ok"])
        self.assertTrue(meta_to.get("mid_stream_abort"))

    def test_12_mid_abort_running_fence_superseded_react_missing_id_and_exception_survival(self) -> None:
        """Verify mid_abort fences already-RUNNING node, aborted_superseded bails cleanly, react_missing_id works,
        and _runner / synthesize_with_resume / _finalize_epoch_async survive exceptions without hanging."""
        # 1) mid_abort AFTER scheduler launches t1 into RUNNING -> ghost nav MUST be fenced & stopped!
        self.orch.shutdown()
        self.hal.speed_scale = 0.5
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw_bb, _ScriptedLLM("mid_abort_slow_running"))
        self.orch.handle_utterance("把客厅灯关了", async_mode=False, wait_timeout=10.0)
        time.sleep(0.15)
        devs = {d["did"]: d["power"] for d in self.hal.list_iot_devices()}
        self.assertEqual(devs["light_living_01"], "off")
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "客厅", "Ghost RUNNING nav escaped mid_abort fencing!")
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["motion_mode"], "IDLE")

        # 2) aborted_superseded returns dropped=superseded without running fallback
        self.orch.shutdown()
        self.hal.set_iot_device("light_living_01", "on")
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw_bb, _ScriptedLLM("aborted_superseded"))
        r_sup = self.orch.handle_utterance("把客厅灯关了", async_mode=False, wait_timeout=5.0)
        self.assertEqual(r_sup.get("dropped"), "superseded")
        self.assertEqual({d["did"]: d["power"] for d in self.hal.list_iot_devices()}["light_living_01"], "on")

        # 3) react_missing_id (ReAct tasks omit "id") executes without KeyError: ''
        self.orch.shutdown()
        self.hal.speed_scale = 0.03
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw_bb, _ScriptedLLM("react_missing_id"))
        r_mid = self.orch.handle_utterance("帮我找一下眼镜落在哪儿了", async_mode=False, wait_timeout=10.0)
        self.assertIn("黑框眼镜", (r_mid.get("final") or {}).get("reply", ""))

        # 4) _runner exception unblocks ack_ev immediately (no 8s hang!)
        orig_run = self.orch._run_merged_turn
        self.orch._run_merged_turn = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom_runner"))  # type: ignore[method-assign]
        t0 = time.monotonic()
        r_err = self.orch.handle_utterance("把客厅灯打开", async_mode=True)
        elapsed = time.monotonic() - t0
        self.orch._run_merged_turn = orig_run  # type: ignore[method-assign]
        self.assertFalse(r_err.get("ok"))
        self.assertLess(elapsed, 1.5, "_runner exception hung waiting for ack_ev timeout!")

        # 5) synthesize_with_resume LLM chat() crash falls back to offline arbiter cleanly!
        synth_crash = EvidenceSynthesizer(llm=_ScriptedLLM("arbiter_crash"))
        f_fit = TaskFrame(
            frame_id="tf_crash_arb",
            original_utterance="帮我数10个俯卧撑",
            pause_reason="SIDE_PREEMPT",
            nodes=[{"id": "f1", "tool": "fitness_counter", "args": {"exercise": "push_up", "target_count": 10, "start_count": 3}, "status": "PAUSED"}],
            checkpoints={"fitness": {"exercise": "push_up", "done_count": 3, "target_count": 10}},
            origin_room="客厅",
        )
        spoken_c, _, _, rdec_c = synth_crash.synthesize_with_resume(
            [], [], suspended_frame=f_fit, hw_snap=self.hal.get_hardware_snapshot().to_dict(), iot_devs=[], interrupt_utterance="拍张照"
        )
        self.assertEqual(rdec_c.decision, "ASK_TO_RESUME")
        self.assertEqual(rdec_c.source, "offline_arbiter")
        self.assertIn("俯卧撑", spoken_c)

    def test_13_sqlite_pruning_hw_fault_no_duplicate_npu_record_and_pause_head_invariant(self) -> None:
        """Verify SQLite terminal pruning (<=40), HW_FAULT excludes concurrent non-impacted nodes,
        NPU_OVERHEAT aborts camera_record, PAUSE_CURRENT lowers head on fitness and drops completed 5/5."""
        # 1) SQLite terminal row pruning caps DROPPED/RESUMED/COMPLETED rows at 40
        for i in range(52):
            self.wg.upsert_task_frame(TaskFrame(
                frame_id=f"tf_term_{i}",
                original_utterance="测试",
                pause_reason="USER_PAUSE",
                status="DROPPED",
                paused_at=1000.0 + i,
            ))
        with sqlite3.connect(str(self.db_path)) as conn:
            cnt_term = conn.execute("SELECT COUNT(*) FROM task_frames WHERE status = 'DROPPED'").fetchone()[0]
        self.assertLessEqual(cnt_term, 40)

        # 2) HW_FAULT freezes ONLY impacted nav+downstream, NOT concurrent independent reminder_manage!
        self.hal.speed_scale = 0.5
        self.orch.handle_utterance("去卧室找猫，顺便提醒我喝水", async_mode=True)
        self.assertTrue(self._wait_active_tool("navigate_to_room", timeout=3.0))
        self.hal.inject_fault("safe_stop")
        self.orch.wait_until_idle(timeout=5.0)
        rems_before = self.hal.manage_reminder("list")["reminders"]
        self.assertEqual(len(rems_before), 1)
        self.hal.speed_scale = 0.03
        self.hal.inject_fault("clear_obstacle")
        self.orch.handle_utterance("恢复急停", async_mode=False, wait_timeout=10.0)
        self.orch.handle_utterance("继续", async_mode=False, wait_timeout=10.0)
        rems_after = self.hal.manage_reminder("list")["reminders"]
        self.assertEqual(len(rems_after), 1, "Concurrent non-impacted reminder must NOT duplicate on HW_FAULT resume!")

        # 3) NPU_OVERHEAT aborts active camera_record immediately
        self.orch.reset_runtime()
        self.hal.speed_scale = 0.5
        rec_box: dict[str, Any] = {}
        th_rec = threading.Thread(target=lambda: rec_box.update(self.hal.camera_record("front", duration_s=10.0)))
        th_rec.start()
        time.sleep(0.05)
        self.hal.inject_fault("npu_overheat")
        th_rec.join(timeout=3.0)
        self.assertFalse(th_rec.is_alive())
        self.assertFalse(rec_box.get("ok"), "camera_record must abort on NPU_OVERHEAT!")
        self.hal.inject_fault("restore_all")

        # 4) PAUSE_CURRENT during fitness lowers head to 0° (head_up invariant) AND finished 5/5 is not re-queued
        self.hal.speed_scale = 0.12
        self.orch.handle_utterance("帮我数10个俯卧撑", async_mode=True)
        self.assertTrue(self._wait_active_tool("fitness_counter", timeout=3.0))
        time.sleep(0.2)
        pr_fit = self.orch.handle_utterance("暂停一下俯卧撑", async_mode=False)
        self.assertEqual(pr_fit.get("mode"), "PAUSE_CURRENT")
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["head_pitch_deg"], 0.0, "Pausing fitness must level head to 0°!")

        # Reconciling a 5/5 finished workout marks node DONE (remaining_nodes() == [])
        f_done5 = TaskFrame(
            frame_id="tf_done5",
            original_utterance="帮我数5个俯卧撑",
            pause_reason="USER_PAUSE",
            nodes=[{"id": "t2", "tool": "fitness_counter", "args": {"exercise": "push_up", "target_count": 5, "start_count": 4}, "status": "PAUSED"}],
            checkpoints={"fitness": {"exercise": "push_up", "done_count": 4, "target_count": 5}},
        )
        self.orch._sync_fitness_checkpoint_after_stop(f_done5, {"ok": True, "count": 5})
        self.assertEqual(f_done5.remaining_nodes(), [], "Completed 5/5 fitness node must be marked DONE!")

    def test_14_round2_arbiter_drift_pause_and_voice_policy_regressions(self) -> None:
        """Verify multi-arg hard guard, ensure_room_light device_type postcondition, drift_head after existing nav,
        pause/cancel phrasing, domain-scoped '太累了', bystander barge retraction, and P0 non-self-preemption."""
        # 1) Multi-arg camera_capture(front) + camera_capture(back) catches offline back camera
        hw_noback = self.hal.get_hardware_snapshot().to_dict()
        hw_noback["sensors_and_compute"]["back_cam_ok"] = False
        f_cams = TaskFrame(
            frame_id="tf_cams",
            original_utterance="前后摄像头各拍一张",
            pause_reason="SIDE_PREEMPT",
            nodes=[
                {"id": "c1", "tool": "camera_capture", "args": {"camera": "front"}, "status": "PAUSED"},
                {"id": "c2", "tool": "camera_capture", "args": {"camera": "back"}, "status": "PAUSED"},
            ],
            origin_room="客厅",
        )
        forced_c, _, _ = EvidenceSynthesizer.evaluate_resume_hard_guard(f_cams, hw_noback, self.hal.list_iot_devices(), [])
        self.assertEqual(forced_c, "HOLD", "2nd camera_capture(back) must NOT be skipped by seen_tools!")

        # 2) ensure_room_light postcondition checks canonical device_type='light'
        self.hal.set_iot_device("light_bedroom_01", "on")
        f_erl = TaskFrame(
            frame_id="tf_erl",
            original_utterance="开卧室灯",
            pause_reason="SIDE_PREEMPT",
            nodes=[{"id": "e1", "tool": "ensure_room_light", "args": {"room_name": "卧室", "desired_power": "on"}, "status": "PAUSED"}],
            origin_room="客厅",
        )
        forced_e, _, _ = EvidenceSynthesizer.evaluate_resume_hard_guard(f_erl, self.hal.get_hardware_snapshot().to_dict(), self.hal.list_iot_devices(), [])
        self.assertEqual(forced_e, "DROP", "Satisfied ensure_room_light must DROP using device_type='light'!")

        # 3) _build_resume_nodes_with_drift_repair places drift_head AFTER existing navigate_to_room
        f_nav_mov = TaskFrame(
            frame_id="tf_nav_mov",
            original_utterance="去客厅白墙放电影",
            pause_reason="USER_PAUSE",
            nodes=[
                {"id": "n1", "tool": "navigate_to_room", "args": {"room_name": "客厅白墙"}, "status": "PAUSED", "depends_on": []},
                {"id": "p1", "tool": "projector_control", "args": {"power": "on", "mode": "movie"}, "status": "PAUSED", "depends_on": ["n1"]},
                {"id": "m1", "tool": "media_player", "args": {"action": "play", "title": "大雄兔"}, "status": "PAUSED", "depends_on": ["p1"]},
            ],
            checkpoints={"media": {"title": "大雄兔", "mode": "movie", "origin_room": "客厅白墙", "head_pitch_deg": 26.0}},
            origin_room="客厅",
        )
        built_nm, _ = self.orch._build_resume_nodes_with_drift_repair(f_nav_mov, ep=99)
        ids_order = [n.id for n in built_nm]
        self.assertLess(ids_order.index("n1"), ids_order.index("drift_head"), "drift_head must come STRICTLY AFTER existing navigate_to_room!")
        dh = next(n for n in built_nm if n.id == "drift_head")
        self.assertIn("n1", dh.depends_on)

        # 4) '别去卧室了' -> CANCEL_ALL, '继续俯卧撑'/'继续电影' -> RESUME_TASK, '太累了' does NOT drop paused movie
        sc_cancel = self.orch.planner.fast_interrupt_shortcut("别去卧室了", None, [{"id": "t1", "tool": "navigate_to_room"}], False)
        self.assertIsNotNone(sc_cancel)
        self.assertEqual(sc_cancel["mode"], "CANCEL_ALL")
        for resume_txt in ("继续俯卧撑", "接着俯卧撑", "继续电影", "恢复投影"):
            sc_res = self.orch.planner.fast_interrupt_shortcut(resume_txt, None, [], False, has_suspended_frame=True)
            self.assertIsNotNone(sc_res, f"{resume_txt!r} must trigger RESUME_TASK!")
            self.assertEqual(sc_res["mode"], "RESUME_TASK")
        self.assertIsNone(self.orch.planner.fast_interrupt_shortcut("继续讲刚才的笑话", None, [], False, has_suspended_frame=True))
        f_mov = TaskFrame(
            frame_id="tf_mov_tired",
            original_utterance="播放《大雄兔》",
            pause_reason="USER_PAUSE",
            nodes=[{"id": "m1", "tool": "media_player", "args": {"action": "resume", "title": "大雄兔"}, "status": "PAUSED"}],
            checkpoints={"media": {"title": "大雄兔", "origin_room": "客厅白墙"}},
            origin_room="客厅白墙",
        )
        contra_m, _ = EvidenceSynthesizer._is_semantically_contradicted(f_mov, "太累了，先帮我关一下客厅灯", [], self.hal.list_iot_devices())
        self.assertFalse(contra_m, "'太累了' must NOT drop a paused movie!")

        # 5) Voice policy Round 2 fixes: optional legacy visual-veto barge retraction + pure-semantic non-retraction + P0 back-to-back non-self-preemption
        self.assertTrue(should_retract_barge_confirmed("R", {"C": 0.16, "K": 0.16, "R": 0.68}, pose="侧向旁人", vision_veto_enabled=True))
        self.assertTrue(should_retract_barge_confirmed("R", {"C": 0.16, "K": 0.16, "R": 0.68}, lip="静止", vision_veto_enabled=True))
        self.assertFalse(should_retract_barge_confirmed("R", {"C": 0.16, "K": 0.16, "R": 0.68}, pose="侧向旁人", vision_veto_enabled=False))
        self.assertTrue(should_defer_arbiter_event(0, in_speech=False, is_ai_speaking=True, qwen_in_flight=True, active_turn_priority="P0"))
        self.assertFalse(should_defer_arbiter_event(0, in_speech=True, is_ai_speaking=True, qwen_in_flight=True, active_turn_priority="P1"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
