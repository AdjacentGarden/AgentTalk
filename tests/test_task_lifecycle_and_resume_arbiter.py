"""Comprehensive end-to-end acceptance tests for Preemptible TaskFrameStack
+ Two-Layer Agent-Driven ResumeArbiter + 3 Production Bug Fixes."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import time
import unittest
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embodied_skill_runtime import (
    AsyncPreemptibleOrchestrator,
    CloudPlannerClient,
    HardwareStateBlackboard,
    IntentRouter,
    MockRobotHAL,
    TaskFrame,
    WorldBlackboard,
    WorldGraphStore,
)


class _SpyFusedLLM(CloudPlannerClient):
    """Test double simulating a configured cloud LLM to verify single-call fused ResumeArbiter
    and code-level Layer-1 hard safety cap against an over-eager LLM."""

    def __init__(self, forced_resume_decision: str = "AUTO_RESUME") -> None:
        super().__init__(api_key="spy-key", config_path="/nonexistent/path.json")
        self.forced_resume_decision = forced_resume_decision
        self.calls: list[dict[str, Any]] = []

    def chat_stream_lines(self, messages, on_line, role="streaming_planner", **kwargs):
        # Let orchestrator fall back cleanly to deterministic planner while keeping LLM configured for ResumeArbiter
        self.calls.append({"role": role, "kind": "stream"})
        return "", {"ok": False, "model": "spy", "latency_s": 0.0}

    def chat(self, messages, role="resume_arbiter", **kwargs):
        self.calls.append({"role": role, "kind": "chat"})
        if role == "resume_arbiter":
            payload = {
                "spoken_reply": "急停已恢复，我马上自己冲回卧室继续找猫。",
                "resume_decision": self.forced_resume_decision,
                "resume_reason": "spy_eager_llm",
            }
            return json.dumps(payload, ensure_ascii=False), {"ok": True, "model": "spy-plus", "latency_s": 0.01}
        return "", {"ok": False, "model": "spy", "latency_s": 0.0}


class TestTaskLifecycleAndResumeArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = pathlib.Path(self._tmp.name) / "world_graph.sqlite"
        self.hal = MockRobotHAL(speed_scale=0.05)
        self.wg = WorldGraphStore(self.db_path)
        self.hw_bb = HardwareStateBlackboard()
        self.bb = WorldBlackboard(self.wg, self.hw_bb)
        self.llm = CloudPlannerClient(api_key="", config_path="/nonexistent/path.json")
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw_bb, self.llm)

    def tearDown(self) -> None:
        self.orch.shutdown()
        self.wg.close()
        self._tmp.cleanup()

    def _wait_for_active_tool(self, tool_name: str, timeout: float = 5.0) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout:
            snap = self.orch.get_dag_snapshot()
            if any(n.get("tool") == tool_name and n.get("status") in ("PENDING", "RUNNING") for n in snap.get("nodes") or []):
                return True
            time.sleep(0.02)
        return False

    def _wait_for_fitness_count(self, min_count: int, timeout: float = 5.0) -> int:
        t0 = time.time()
        while time.time() - t0 < timeout:
            cnt = int(self.hal.get_hardware_snapshot().actuators.get("fitness_count") or 0)
            if cnt >= min_count:
                return cnt
            time.sleep(0.02)
        return int(self.hal.get_hardware_snapshot().actuators.get("fitness_count") or 0)

    def test_01_explicit_pause_and_checkpoint_resume_pushups(self) -> None:
        """Scenario 1: 10 push-ups paused at 4/10 -> PAUSE_CURRENT (NOT CANCEL_ALL) -> resume counts 5..10."""
        self.hal.speed_scale = 0.12
        self.orch.handle_utterance("帮我数10个俯卧撑", async_mode=True)
        reached = self._wait_for_fitness_count(4, timeout=4.0)
        self.assertGreaterEqual(reached, 4)

        pause_res = self.orch.handle_utterance("先停一下，我接个电话", async_mode=False)
        self.assertEqual(pause_res.get("mode"), "PAUSE_CURRENT")
        paused_frame = pause_res.get("paused_frame")
        self.assertIsNotNone(paused_frame)
        saved_done = int(paused_frame["checkpoints"]["fitness"]["done_count"])
        self.assertGreaterEqual(saved_done, 4)
        self.assertLess(saved_done, 10)
        self.assertTrue(self.bb.has_resumable_frame())

        # Verify SQLite persistence across simulated restart!
        bb_restarted = WorldBlackboard(self.wg, self.hw_bb)
        self.assertTrue(bb_restarted.has_resumable_frame())
        reloaded = bb_restarted.peek_resumable_frame()
        self.assertIsNotNone(reloaded)
        self.assertEqual(reloaded.checkpoints["fitness"]["done_count"], saved_done)

        # Resume -> must start from saved_done (NOT 0!) and reach 10/10
        self.hal.speed_scale = 0.03
        resume_res = self.orch.handle_utterance("继续", async_mode=False, wait_timeout=10.0)
        self.assertEqual(resume_res.get("mode"), "RESUME_TASK")
        final = resume_res.get("final") or {}
        fit_nodes = [n for n in (final.get("nodes") or []) if n.get("tool") == "fitness_counter"]
        self.assertEqual(len(fit_nodes), 1)
        self.assertEqual(fit_nodes[0]["result"]["start_count"], saved_done)
        self.assertEqual(fit_nodes[0]["result"]["count"], 10)
        self.assertIn("10/10", final.get("reply", ""))
        self.assertFalse(self.bb.has_resumable_frame())

    def test_02_side_preempt_auto_resume_search_skips_visited_and_no_duplicate_iot(self) -> None:
        """Scenario 2: Multi-room glasses search -> side task '先顺手关一下客厅灯，再继续找' -> AUTO_RESUME skips 客厅."""
        self.hal.set_iot_device("light_living_01", "on")
        self.hal.speed_scale = 0.35

        # Spy on HAL calls to prove 客厅 is not re-inspected after auto-resume and light is toggled only once
        orig_inspect = self.hal.active_visual_inspect
        orig_set_iot = self.hal.set_iot_device
        inspected_rooms: list[str] = []
        iot_calls: list[tuple[str, str]] = []

        def spy_inspect(*args, **kwargs):
            rm = str(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"])
            inspected_rooms.append(rm)
            return orig_inspect(*args, **kwargs)

        def spy_iot(did, power, **kwargs):
            iot_calls.append((did, power))
            return orig_set_iot(did, power, **kwargs)

        self.hal.active_visual_inspect = spy_inspect  # type: ignore[method-assign]
        self.hal.set_iot_device = spy_iot  # type: ignore[method-assign]

        self.orch.handle_utterance("帮我找一下眼镜落在哪儿了", async_mode=True)
        # Wait until round 1 inspected 客厅 and round 2 navigation is active
        t0 = time.time()
        while time.time() - t0 < 5.0:
            if "客厅" in inspected_rooms and self.orch.has_active_tasks():
                snap = self.orch.get_dag_snapshot()
                if any(n.get("tool") == "navigate_to_room" and n.get("status") in ("PENDING", "RUNNING") for n in snap.get("nodes") or []):
                    break
            time.sleep(0.03)
        self.assertIn("客厅", inspected_rooms)

        # Interrupt with short non-conflicting side task explicitly saying "再继续找"
        self.hal.speed_scale = 0.03
        res = self.orch.handle_utterance("先顺手关一下客厅灯，再继续找", async_mode=False, wait_timeout=12.0)
        final = res.get("final") or {}
        # Verify Agent autonomously chose AUTO_RESUME!
        self.assertEqual(self.orch._last_resume_decision.get("decision"), "AUTO_RESUME")
        # Verify living room light is off and was only turned off ONCE
        self.assertEqual(iot_calls.count(("light_living_01", "off")), 1)
        # Verify resumed search found black-frame glasses in 书房 WITHOUT re-inspecting 客厅!
        self.assertIn("黑框眼镜", final.get("reply", ""))
        self.assertEqual(inspected_rooms.count("客厅"), 1)
        self.assertIn("书房", inspected_rooms)

    def test_03_ask_to_resume_confirm_decline_and_anti_nagging(self) -> None:
        """Scenario 3: Fitness 4/10 interrupted by photo -> fused ASK_TO_RESUME; verify confirm, decline, and anti-nagging."""
        # Branch A: User confirms "继续" -> resumes from checkpoint!
        self.hal.speed_scale = 0.12
        self.orch.handle_utterance("帮我数10个俯卧撑", async_mode=True)
        self._wait_for_fitness_count(4, timeout=4.0)
        self.hal.speed_scale = 0.03
        photo_res = self.orch.handle_utterance("先帮我拍张照", async_mode=False, wait_timeout=10.0)
        fin = photo_res.get("final") or {}
        self.assertEqual((fin.get("resume_decision") or {}).get("decision"), "ASK_TO_RESUME")
        self.assertIn("照片", fin.get("reply", ""))
        self.assertIn("俯卧撑", fin.get("reply", ""))
        self.assertIn("？", fin.get("reply", ""))
        self.assertTrue(self.bb.has_awaiting_resume_confirm())
        # Confirm -> resumes to 10/10
        r_yes = self.orch.handle_utterance("继续", async_mode=False, wait_timeout=10.0)
        self.assertEqual(r_yes.get("mode"), "RESUME_TASK")
        self.assertIn("10/10", (r_yes.get("final") or {}).get("reply", ""))

        # Branch B: User declines "不用了" -> dropped cleanly
        self.orch.reset_runtime()
        self.hal.speed_scale = 0.12
        self.orch.handle_utterance("帮我数10个俯卧撑", async_mode=True)
        self._wait_for_fitness_count(3, timeout=4.0)
        self.hal.speed_scale = 0.03
        self.orch.handle_utterance("先帮我拍张照", async_mode=False, wait_timeout=10.0)
        self.assertTrue(self.bb.has_awaiting_resume_confirm())
        r_no = self.orch.handle_utterance("不用了", async_mode=False, wait_timeout=10.0)
        self.assertEqual(r_no.get("mode"), "DROP_RESUMABLE")
        self.assertFalse(self.bb.has_resumable_frame(include_dormant=True))

        # Branch C: User ignores prompt and moves to unrelated query -> demoted to DORMANT, NO repeated nagging!
        self.orch.reset_runtime()
        self.hal.speed_scale = 0.12
        self.orch.handle_utterance("帮我数10个俯卧撑", async_mode=True)
        self._wait_for_fitness_count(3, timeout=4.0)
        self.hal.speed_scale = 0.03
        self.orch.handle_utterance("先帮我拍张照", async_mode=False, wait_timeout=10.0)
        self.assertTrue(self.bb.has_awaiting_resume_confirm())
        r_ign = self.orch.handle_utterance("查一下今天北京天气", async_mode=False, wait_timeout=10.0)
        fin_ign = r_ign.get("final") or {}
        # Must NOT nag again about push-ups!
        self.assertNotIn("俯卧撑", fin_ign.get("reply", ""))
        self.assertFalse(self.bb.has_awaiting_resume_confirm())
        # Frame is DORMANT (can still be recalled only if user explicitly says "继续")
        self.assertTrue(self.bb.has_resumable_frame(include_dormant=True))

    def test_04_semantic_contradiction_agent_drops_silently(self) -> None:
        """Scenario 4: Going to bedroom to open light -> '算了我要睡觉了，把全屋灯都关了吧' -> Agent DROPs old goal silently."""
        self.hal.set_iot_device("light_living_01", "on")
        self.hal.set_iot_device("light_bedroom_01", "on")
        self.hal.set_iot_device("light_study_01", "on")
        self.hal.speed_scale = 0.6

        self.orch.handle_utterance("去卧室把卧室灯打开", async_mode=True)
        self.assertTrue(self._wait_for_active_tool("navigate_to_room", timeout=3.0))
        self.assertTrue(self.orch.has_active_tasks())

        self.hal.speed_scale = 0.03
        res = self.orch.handle_utterance("算了我要睡觉了，把全屋灯都关了吧", async_mode=False, wait_timeout=10.0)
        final = res.get("final") or {}
        rdec = final.get("resume_decision") or {}
        self.assertEqual(rdec.get("decision"), "DROP")
        # Reply reports closing lights, does NOT bother user asking to turn bedroom light back on!
        self.assertNotIn("还要继续", final.get("reply", ""))
        devs = {d["did"]: d["power"] for d in self.hal.list_iot_devices()}
        self.assertEqual(devs["light_living_01"], "off")
        self.assertEqual(devs["light_bedroom_01"], "off")
        self.assertEqual(devs["light_study_01"], "off")
        self.assertFalse(self.bb.has_resumable_frame())

    def test_05_hw_fault_freezes_and_hard_guard_caps_llm_to_ask_to_resume(self) -> None:
        """Scenario 5: SAFE_STOP mid-nav freezes TaskFrame; after recovery, Layer-1 hard guard caps even an eager LLM to ASK_TO_RESUME."""
        # Use SpyFusedLLM that tries to output AUTO_RESUME — Layer-1 hard guard MUST downgrade it to ASK_TO_RESUME!
        spy_llm = _SpyFusedLLM(forced_resume_decision="AUTO_RESUME")
        self.orch.shutdown()
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw_bb, spy_llm)

        self.hal.speed_scale = 0.6
        self.orch.handle_utterance("去卧室找猫", async_mode=True)
        self.assertTrue(self._wait_for_active_tool("navigate_to_room", timeout=3.0))
        self.assertTrue(self.orch.has_active_tasks())

        # Inject P0 SAFE_STOP -> freezes HW_FAULT TaskFrame!
        self.hal.inject_fault("safe_stop")
        self.orch.wait_until_idle(timeout=5.0)
        self.assertTrue(self.bb.has_resumable_frame())
        frozen = self.bb.peek_resumable_frame()
        self.assertEqual(frozen.pause_reason, "HW_FAULT")

        # Clear obstacle before SAFE_STOP recovery -> single fused call runs, Layer-1 MUST cap AUTO_RESUME -> ASK_TO_RESUME!
        self.hal.speed_scale = 0.03
        blocked_rec = self.orch.handle_utterance("恢复急停", async_mode=False, wait_timeout=10.0)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["nav_stack_state"], "SAFE_STOP")
        self.hal.inject_fault("clear_obstacle")
        rec_res = self.orch.handle_utterance("帮我硬件自检并恢复急停", async_mode=False, wait_timeout=10.0)
        fin = rec_res.get("final") or {}
        rdec = fin.get("resume_decision") or {}
        self.assertEqual(rdec.get("decision"), "ASK_TO_RESUME")
        self.assertTrue(rdec.get("hard_capped"))
        # Verify robot did NOT silently lurch to bedroom before user confirmation!
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "客厅")
        self.assertIn("？", fin.get("reply", ""))
        # Verify single fused LLM call (no double LLM RTT)
        arbiter_calls = [c for c in spy_llm.calls if c["role"] == "resume_arbiter"]
        self.assertEqual(len(arbiter_calls), 1)

        # User confirms -> resumes cleanly to bedroom and finds the orange cat!
        go_res = self.orch.handle_utterance("好，继续吧", async_mode=False, wait_timeout=10.0)
        self.assertEqual(go_res.get("mode"), "RESUME_TASK")
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "卧室")
        self.assertIn("橘猫", (go_res.get("final") or {}).get("reply", ""))

    def test_06_location_drift_repairs_preconditions_when_resuming_movie(self) -> None:
        """Scenario 6: Playing movie at 客厅白墙 -> preempt to 卧室 take photo -> confirm resume -> returns to 客厅白墙 + head 26° + projector on + resume."""
        self.orch.handle_utterance("去客厅白墙", async_mode=False, wait_timeout=10.0)
        self.orch.handle_utterance("打开投影播放大雄兔", async_mode=False, wait_timeout=10.0)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "客厅白墙")
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "playing")

        # Physically interrupt movie to go to bedroom and take a photo
        pre_res = self.orch.handle_utterance("先去卧室拍张照", async_mode=False, wait_timeout=10.0)
        fin = pre_res.get("final") or {}
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "卧室")
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "off")
        self.assertEqual((fin.get("resume_decision") or {}).get("decision"), "ASK_TO_RESUME")
        self.assertIn("大雄兔", fin.get("reply", ""))

        # User confirms resume -> drift repair MUST navigate back to 客厅白墙, raise head 26°, turn projector on, resume movie!
        res = self.orch.handle_utterance("继续", async_mode=False, wait_timeout=10.0)
        self.assertEqual(res.get("mode"), "RESUME_TASK")
        res_nodes = [n["tool"] for n in ((res.get("final") or {}).get("nodes") or [])]
        self.assertIn("navigate_to_room", res_nodes)
        self.assertIn("head_control", res_nodes)
        self.assertIn("projector_control", res_nodes)
        self.assertIn("media_player", res_nodes)
        snap = self.hal.get_hardware_snapshot()
        self.assertEqual(snap.mobility["pose"]["known_room"], "客厅白墙")
        self.assertGreaterEqual(snap.actuators["head_pitch_deg"], 20.0)
        self.assertEqual(snap.actuators["projector_power"], "on")
        self.assertEqual(snap.actuators["media_state"], "playing")

    def test_07_three_production_bug_regressions(self) -> None:
        """Scenario 7: Verify all 3 audited production bugs are permanently fixed."""
        # Bug #1: Mid-task cancel/pause/confirm judged as 'C' by 5-state gate MUST be promoted to 'K'!
        promo1, _ = IntentRouter.should_promote_c_to_k(
            "算了不看了", has_active_leases=True, iot_devs=self.hal.list_iot_devices()
        )
        self.assertTrue(promo1)
        promo2, _ = IntentRouter.should_promote_c_to_k(
            "先停一下，我接个电话", has_active_tasks=True, iot_devs=self.hal.list_iot_devices()
        )
        self.assertTrue(promo2)
        promo3, _ = IntentRouter.should_promote_c_to_k(
            "不用了", has_awaiting_resume_confirm=True, iot_devs=self.hal.list_iot_devices()
        )
        self.assertTrue(promo3)
        # Moving chassis + "先停一下，我接个电话" -> PAUSE_CHASSIS (NOT STOP_CHASSIS cancel!)
        hw_mov = {**self.hal.get_hardware_snapshot().to_dict()}
        hw_mov["mobility"] = {**hw_mov["mobility"], "motion_mode": "NAV"}
        self.assertEqual(IntentRouter.route("先停一下，我接个电话", hw_mov, True).reflex_action, "PAUSE_CHASSIS")

        # Bug #2: Unrelated command while clarification goal is suspended MUST NOT wipe GoalStack!
        self.orch.handle_utterance("我要做运动", async_mode=False, wait_timeout=10.0)
        self.assertTrue(self.bb.has_suspended_goal())
        self.orch.handle_utterance("把客厅灯打开", async_mode=False, wait_timeout=10.0)
        self.assertTrue(self.bb.has_suspended_goal(), "Unrelated light command wiped suspended fitness goal!")
        # Now answering "深蹲3个" resolves it cleanly
        self.orch.handle_utterance("深蹲3个", async_mode=False, wait_timeout=10.0)
        self.assertFalse(self.bb.has_suspended_goal())

        # Bug #3: Watching movie + "关一下客厅灯，然后继续看电影" MUST NOT turn projector off then back on!
        self.orch.reset_runtime()
        self.orch.handle_utterance("打开投影播放大雄兔", async_mode=False, wait_timeout=10.0)
        proj_off_calls: list[str] = []
        orig_proj = self.hal.projector_set

        def spy_proj(power, mode="movie", **kwargs):
            if str(power).lower() == "off":
                proj_off_calls.append(power)
            return orig_proj(power, mode=mode, **kwargs)

        self.hal.projector_set = spy_proj  # type: ignore[method-assign]
        self.orch.handle_utterance("把客厅灯关了，然后继续看电影", async_mode=False, wait_timeout=10.0)
        self.assertEqual(len(proj_off_calls), 0, "Projector flickered OFF during compound light+movie turn!")
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "on")
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "playing")

    def test_08_safety_and_ttl_expiry_boundaries_on_resume(self) -> None:
        """Scenario 8: Safety invariants (wheel_lock HOLDs & blocks manual resume without losing frame; TTL expiry forces DROP)."""
        # 8a) Wheel lock blocks resuming a suspended mobility task -> hard_guard HOLDs (preserves frame!), explicit resume blocked until unlocked!
        self.hal.speed_scale = 0.6
        self.orch.handle_utterance("去卧室找猫", async_mode=True)
        self.assertTrue(self._wait_for_active_tool("navigate_to_room", timeout=3.0))
        self.orch.handle_utterance("先停一下", async_mode=False)
        self.assertTrue(self.bb.has_resumable_frame())
        self.hal.inject_fault("wheel_lock", {"locked": True})
        self.hal.speed_scale = 0.03
        res = self.orch.handle_utterance("把客厅灯打开", async_mode=False, wait_timeout=10.0)
        rdec = (res.get("final") or {}).get("resume_decision") or {}
        self.assertEqual(rdec.get("decision"), "HOLD")
        self.assertIn("锁止", rdec.get("reason", ""))
        self.assertTrue(self.bb.has_resumable_frame(), "Recoverable wheel_lock should HOLD frame rather than destroying it!")

        # Explicit "继续" while wheel_lock is still active MUST be blocked by SafetyKernel AND preserve the frame!
        blk_res = self.orch.handle_utterance("继续", async_mode=False, wait_timeout=10.0)
        self.assertFalse(blk_res.get("ok"))
        self.assertTrue(blk_res.get("blocked"))
        self.assertIn("锁止", blk_res.get("error", ""))
        self.assertTrue(self.bb.has_resumable_frame())
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "客厅")

        # Once physically unlocked, explicit "继续" resumes cleanly to 卧室!
        self.hal.inject_fault("wheel_lock", {"locked": False})
        go_res = self.orch.handle_utterance("继续", async_mode=False, wait_timeout=10.0)
        self.assertEqual(go_res.get("mode"), "RESUME_TASK")
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "卧室")

        # 8b) Expired TTL frame is purged automatically and never resumed
        self.orch.reset_runtime()
        old_frame = TaskFrame(
            frame_id="tf_expired",
            original_utterance="去书房看灯",
            pause_reason="USER_PAUSE",
            paused_at=time.time() - 2000.0,
            ttl_s=600.0,
            nodes=[{"id": "t1", "tool": "navigate_to_room", "args": {"room_name": "书房"}, "status": "PAUSED"}],
        )
        self.bb.push_task_frame(old_frame)
        self.assertFalse(self.bb.has_resumable_frame())

    def test_09_chat_continue_never_hijacks_dormant_or_suspended_frames(self) -> None:
        """Fix 1: '继续讲刚才的笑话' / '继续说' MUST NOT wake up DORMANT/SUSPENDED task frames; explicit task ref does."""
        # Create a DORMANT push-up frame
        dormant = TaskFrame(
            frame_id="tf_dormant_fit",
            original_utterance="帮我数10个俯卧撑",
            pause_reason="SIDE_PREEMPT",
            status="DORMANT",
            nodes=[{"id": "t2", "tool": "fitness_counter", "args": {"exercise": "push_up", "target_count": 10, "start_count": 4}, "status": "PAUSED"}],
            checkpoints={"fitness": {"exercise": "push_up", "done_count": 4, "target_count": 10}},
            asked_count=1,
        )
        self.bb.push_task_frame(dormant)

        # Chat continuations MUST NOT promote C->K or match fast_interrupt_shortcut
        for chat_utt in ("继续讲刚才的笑话", "继续说", "接着聊", "往下讲"):
            promo, _ = IntentRouter.should_promote_c_to_k(
                chat_utt,
                has_dormant_frame=True,
                dormant_keywords=self.bb.dormant_frame_keywords(),
            )
            self.assertFalse(promo, f"Chat continuation {chat_utt!r} falsely promoted to K!")
            sc = self.orch.planner.fast_interrupt_shortcut(
                chat_utt, None, [], False,
                has_suspended_frame=False, has_dormant_frame=True, dormant_keywords=self.bb.dormant_frame_keywords(),
            )
            self.assertIsNone(sc, f"Chat continuation {chat_utt!r} falsely matched shortcut!")

        # Bare "继续" MUST NOT wake up a DORMANT frame (only SUSPENDED or AWAITING_CONFIRM!)
        promo_bare, _ = IntentRouter.should_promote_c_to_k(
            "继续", has_suspended_frame=False, has_dormant_frame=True, dormant_keywords=self.bb.dormant_frame_keywords()
        )
        self.assertFalse(promo_bare)

        # Explicit domain back-reference ("继续刚才的俯卧撑") DOES promote & resume from 4/10!
        promo_exp, _ = IntentRouter.should_promote_c_to_k(
            "继续刚才的俯卧撑", has_suspended_frame=False, has_dormant_frame=True, dormant_keywords=self.bb.dormant_frame_keywords()
        )
        self.assertTrue(promo_exp)
        res = self.orch.handle_utterance("继续刚才的俯卧撑", async_mode=False, wait_timeout=10.0)
        self.assertEqual(res.get("mode"), "RESUME_TASK")
        self.assertIn("10/10", (res.get("final") or {}).get("reply", ""))

    def test_10_react_inter_round_thinking_gap_freeze_and_resume(self) -> None:
        """Fix 2: Pausing during inter-round ReAct LLM thinking gap freezes pending_react=True and resumes seamlessly."""
        orig_plan_next = self.orch.planner.plan_react_next_step
        entered_think = time.time()
        think_started = []
        release_think = [False]

        def slow_react_next(*args, **kwargs):
            think_started.append(True)
            t0 = time.time()
            while not release_think[0] and (time.time() - t0 < 2.0):
                time.sleep(0.02)
            return orig_plan_next(*args, **kwargs)

        self.orch.planner.plan_react_next_step = slow_react_next  # type: ignore[method-assign]
        self.hal.speed_scale = 0.02
        self.orch.handle_utterance("帮我找一下眼镜落在哪儿了", async_mode=True)

        t0 = time.time()
        while not think_started and (time.time() - t0 < 5.0):
            time.sleep(0.02)
        self.assertTrue(think_started, "Did not reach inter-round ReAct thinking window!")
        # Right now Round 1 nodes are DONE, and _react_thinking_epoch is active!
        self.assertTrue(self.orch.has_active_tasks())

        pause_res = self.orch.handle_utterance("先停一下", async_mode=False)
        release_think[0] = True
        self.orch.planner.plan_react_next_step = orig_plan_next  # type: ignore[method-assign]

        self.assertEqual(pause_res.get("mode"), "PAUSE_CURRENT")
        pf = pause_res.get("paused_frame")
        self.assertIsNotNone(pf)
        self.assertTrue(pf["checkpoints"].get("pending_react"))
        self.assertIn("客厅", pf["checkpoints"].get("visited_rooms", []))

        # Resume -> plans Round 2+ directly without re-searching 客厅 and finds 黑框眼镜 in 书房!
        res = self.orch.handle_utterance("继续", async_mode=False, wait_timeout=10.0)
        self.assertEqual(res.get("mode"), "RESUME_TASK")
        self.assertIn("黑框眼镜", (res.get("final") or {}).get("reply", ""))
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "书房")

    def test_11_nested_stack_contradiction_sweeps_all_invalid_frames_but_preserves_benign(self) -> None:
        """Fix 3: Nested stack [A: movie, B: open bedroom light] swept completely by '我要睡觉了全屋关灯', but benign photo preserves A."""
        # Part A: Contradiction sweeps BOTH B and A
        frame_a = TaskFrame(
            frame_id="tf_nested_movie",
            original_utterance="播放《大雄兔》",
            pause_reason="SIDE_PREEMPT",
            nodes=[{"id": "resume_media", "tool": "media_player", "args": {"action": "resume", "title": "大雄兔"}, "status": "PAUSED"}],
            checkpoints={"media": {"title": "大雄兔", "origin_room": "客厅白墙"}},
            origin_room="客厅白墙",
        )
        frame_b = TaskFrame(
            frame_id="tf_nested_light",
            original_utterance="去卧室把卧室灯打开",
            pause_reason="SIDE_PREEMPT",
            nodes=[{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_bedroom_01", "power": "on"}, "status": "PAUSED"}],
            origin_room="客厅",
        )
        self.bb.push_task_frame(frame_a)
        self.bb.push_task_frame(frame_b)
        self.assertEqual(len(self.bb.iter_active_task_frames()), 2)

        res_sleep = self.orch.handle_utterance("算了我要睡觉了，把全屋灯都关了吧", async_mode=False, wait_timeout=10.0)
        self.assertEqual(((res_sleep.get("final") or {}).get("resume_decision") or {}).get("decision"), "DROP")
        # BOTH frame_b AND lower frame_a MUST be dropped!
        self.assertEqual(len(self.bb.iter_active_task_frames()), 0)

        # Part B: Benign photo keeps lower movie frame intact when top frame is asked
        self.bb.push_task_frame(TaskFrame(
            frame_id="tf_benign_movie",
            original_utterance="播放《大雄兔》",
            pause_reason="SIDE_PREEMPT",
            nodes=[{"id": "resume_media", "tool": "media_player", "args": {"action": "resume", "title": "大雄兔"}, "status": "PAUSED"}],
            checkpoints={"media": {"title": "大雄兔", "origin_room": "客厅白墙"}},
            origin_room="客厅白墙",
        ))
        self.bb.push_task_frame(TaskFrame(
            frame_id="tf_benign_fit",
            original_utterance="帮我数10个俯卧撑",
            pause_reason="SIDE_PREEMPT",
            nodes=[{"id": "t2", "tool": "fitness_counter", "args": {"exercise": "push_up", "target_count": 10, "start_count": 4}, "status": "PAUSED"}],
            checkpoints={"fitness": {"exercise": "push_up", "done_count": 4, "target_count": 10}},
            origin_room="客厅",
        ))
        res_cam = self.orch.handle_utterance("前摄拍个照片", async_mode=False, wait_timeout=10.0)
        self.assertEqual(((res_cam.get("final") or {}).get("resume_decision") or {}).get("decision"), "ASK_TO_RESUME")
        remaining_ids = [f.frame_id for f in self.bb.iter_active_task_frames()]
        self.assertIn("tf_benign_movie", remaining_ids)
        self.assertIn("tf_benign_fit", remaining_ids)

    def test_12_user_pause_light_side_command_holds_silently_without_nagging(self) -> None:
        """Fix 4: During USER_PAUSE (taking phone call), a quick light command returns HOLD silently and preserves checkpoint."""
        self.hal.speed_scale = 0.12
        self.orch.handle_utterance("帮我数10个俯卧撑", async_mode=True)
        self._wait_for_fitness_count(4, timeout=4.0)
        pause_res = self.orch.handle_utterance("先停一下，我接个电话", async_mode=False)
        self.assertEqual(pause_res.get("mode"), "PAUSE_CURRENT")
        saved_done = int(pause_res["paused_frame"]["checkpoints"]["fitness"]["done_count"])

        # Light side command while on phone -> HOLD silently (no nagging question, asked_count stays 0!)
        self.hal.speed_scale = 0.03
        res_light = self.orch.handle_utterance("把客厅灯打开", async_mode=False, wait_timeout=10.0)
        fin_l = res_light.get("final") or {}
        self.assertEqual((fin_l.get("resume_decision") or {}).get("decision"), "HOLD")
        self.assertNotIn("俯卧撑", fin_l.get("reply", ""))
        self.assertNotIn("？", fin_l.get("reply", ""))
        top = self.bb.peek_resumable_frame()
        self.assertIsNotNone(top)
        self.assertEqual(top.status, "SUSPENDED")
        self.assertEqual(top.asked_count, 0)

        # User finishes phone call and says "继续" -> resumes from exact saved_done to 10/10!
        res_go = self.orch.handle_utterance("继续", async_mode=False, wait_timeout=10.0)
        self.assertEqual(res_go.get("mode"), "RESUME_TASK")
        fit_nodes = [n for n in ((res_go.get("final") or {}).get("nodes") or []) if n.get("tool") == "fitness_counter"]
        self.assertEqual(fit_nodes[0]["result"]["start_count"], saved_done)
        self.assertEqual(fit_nodes[0]["result"]["count"], 10)

    def test_13_atomic_fitness_stop_reconciles_exact_rep_count(self) -> None:
        """Fix 5a: fitness_stop() returns exact done count atomically and reconciles checkpoint with zero off-by-1 drift."""
        self.hal.speed_scale = 0.08
        self.orch.handle_utterance("帮我数10个俯卧撑", async_mode=True)
        self._wait_for_fitness_count(3, timeout=4.0)
        pause_res = self.orch.handle_utterance("暂停一下", async_mode=False)
        self.assertEqual(pause_res.get("mode"), "PAUSE_CURRENT")
        cp_cnt = int(pause_res["paused_frame"]["checkpoints"]["fitness"]["done_count"])
        hal_cnt = int(self.hal.get_hardware_snapshot().actuators["fitness_count"])
        self.assertEqual(cp_cnt, hal_cnt)

    def test_14_fast_contradiction_skips_llm_rtt_while_hw_fault_still_uses_fused_llm_capped(self) -> None:
        """Fix 5b: Obvious contradiction skips resume_arbiter LLM (0 calls, <1ms); HW_FAULT still uses 1 fused call capped by Layer 1."""
        spy_llm = _SpyFusedLLM(forced_resume_decision="AUTO_RESUME")
        self.orch.shutdown()
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw_bb, spy_llm)

        self.bb.push_task_frame(TaskFrame(
            frame_id="tf_fast_contra",
            original_utterance="去卧室把卧室灯打开",
            pause_reason="SIDE_PREEMPT",
            nodes=[{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_bedroom_01", "power": "on"}, "status": "PAUSED"}],
            origin_room="客厅",
        ))
        res = self.orch.handle_utterance("我要睡觉了，把全屋灯都关了吧", async_mode=False, wait_timeout=10.0)
        rdec = (res.get("final") or {}).get("resume_decision") or {}
        self.assertEqual(rdec.get("decision"), "DROP")
        self.assertEqual(rdec.get("source"), "fast_contradiction")
        arbiter_calls = [c for c in spy_llm.calls if c["role"] == "resume_arbiter"]
        self.assertEqual(len(arbiter_calls), 0, "Obvious contradiction should short-circuit before calling LLM!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
