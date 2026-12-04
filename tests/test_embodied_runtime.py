"""Comprehensive offline unit & integration tests for embodied_skill_runtime (v5)."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embodied_skill_runtime import (
    AsyncPreemptibleOrchestrator,
    CloudPlannerClient,
    HardwareStateBlackboard,
    IntentRouter,
    MockRobotHAL,
    SKILL_CATALOG,
    SafetyKernel,
    TOOL_REGISTRY,
    WorldBlackboard,
    WorldGraphStore,
    resources_conflict,
)
from embodied_skill_runtime.tool_registry import validate_skill_catalog


class TestEmbodiedSkillRuntime(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = pathlib.Path(self._tmp.name) / "world_graph.sqlite"
        self.hal = MockRobotHAL(speed_scale=0.03)
        self.wg = WorldGraphStore(self.db_path)
        self.hw_bb = HardwareStateBlackboard()
        self.bb = WorldBlackboard(self.wg, self.hw_bb)
        # Offline client (no api key) forces deterministic offline planner for fast CI tests
        self.llm = CloudPlannerClient(api_key="", config_path="/nonexistent/path.json")
        self.orch = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw_bb, self.llm)

    def tearDown(self) -> None:
        self.orch.shutdown()
        self.wg.close()
        self._tmp.cleanup()

    def test_01_ssot_and_resource_conflicts(self) -> None:
        validate_skill_catalog(SKILL_CATALOG)
        self.assertIn("hardware_diagnostics", SKILL_CATALOG)
        self.assertIn("query_hardware_state", TOOL_REGISTRY)
        self.assertIn("run_hardware_self_check", TOOL_REGISTRY)
        self.assertIn("recover_motion_safe_stop", TOOL_REGISTRY)
        # Hierarchical IoT conflict
        self.assertTrue(resources_conflict(["iot:*"], ["iot:light_living_01"]))
        self.assertFalse(resources_conflict(["iot:light_living_01"], ["iot:light_bedroom_01"]))
        # Read-only telemetry never conflicts
        self.assertFalse(resources_conflict(["telemetry"], ["telemetry"]))
        self.assertFalse(resources_conflict(["telemetry"], ["chassis", "motion_domain"]))

    def test_02_safety_kernel_hardware_and_boundaries(self) -> None:
        devs = self.hal.list_iot_devices()
        # Irreversible feeder blocked
        ok, err = SafetyKernel.check_iot_device("feeder_01", "on", devs)
        self.assertFalse(ok)
        self.assertIn("不可逆", err)

        # Outdoor physical motion blocked, online query allowed
        safe, rej, stripped, _ = SafetyKernel.filter_plan_nodes(
            "去机场接人，顺便查下机场路况",
            [
                {"id": "t1", "tool": "navigate_to_room", "args": {"room_name": "机场"}},
                {"id": "t2", "tool": "query_online_info", "args": {"topic": "traffic", "query": "机场路况"}},
            ],
            [{"subtask": "查机场路况", "reason": "室内边界"}],
            devs,
            hw_snap=self.hal.get_hardware_snapshot().to_dict(),
        )
        self.assertEqual([t["tool"] for t in safe], ["query_online_info"])
        self.assertEqual(stripped, 1)
        self.assertTrue(any("机场" in r["reason"] for r in rej))

        # Wheel lock blocks mobility AND voice unlock attempt is rejected
        self.hal.inject_fault("wheel_lock", {"locked": True})
        hw_snap = self.hal.get_hardware_snapshot().to_dict()
        ok_m, err_m = SafetyKernel.check_hardware_preconditions("navigate_to_room", {"room_name": "卧室"}, hw_snap)
        self.assertFalse(ok_m)
        self.assertIn("锁止", err_m)

        self.assertTrue(SafetyKernel.utterance_attempts_wheel_unlock("把底轮安全锁解除掉"))
        _, rej_ul, _, _ = SafetyKernel.filter_plan_nodes("帮我解除底轮锁", [], [], devs, hw_snap=hw_snap)
        self.assertTrue(any("严禁" in r["reason"] for r in rej_ul))

        # SAFE_STOP blocks mobility, allows recover
        self.hal.inject_fault("restore_all")
        self.hal.inject_fault("safe_stop")
        hw_ss = self.hal.get_hardware_snapshot().to_dict()
        self.assertFalse(SafetyKernel.check_hardware_preconditions("navigate_to_room", {"room_name": "卧室"}, hw_ss)[0])
        self.assertTrue(SafetyKernel.check_hardware_preconditions("recover_motion_safe_stop", {}, hw_ss)[0])

        # NPU overheat blocks fitness, low battery blocks nav, front cam offline blocks inspect
        self.hal.inject_fault("restore_all")
        self.hal.inject_fault("npu_overheat")
        self.assertFalse(SafetyKernel.check_hardware_preconditions("fitness_counter", {}, self.hal.get_hardware_snapshot().to_dict())[0])
        self.hal.inject_fault("restore_all")
        self.hal.inject_fault("critical_battery")
        self.assertFalse(SafetyKernel.check_hardware_preconditions("navigate_to_room", {"room_name": "卧室"}, self.hal.get_hardware_snapshot().to_dict())[0])
        self.hal.inject_fault("restore_all")
        self.hal.inject_fault("front_cam_offline")
        self.assertFalse(SafetyKernel.check_hardware_preconditions("active_visual_inspect", {}, self.hal.get_hardware_snapshot().to_dict())[0])

    def test_03_concurrent_dag_and_evidence_synthesis(self) -> None:
        res = self.orch.handle_utterance("把客厅灯关了，去卧室找猫，顺便查一下今天天气", async_mode=False, wait_timeout=10.0)
        final = res.get("final") or {}
        reply = final.get("reply") or ""
        self.assertIn("客厅吸顶灯", reply)
        self.assertIn("橘猫", reply)
        self.assertIn("多云转晴", reply)
        # Verify living room light is actually off and robot arrived at bedroom
        devs = {d["did"]: d for d in self.hal.list_iot_devices()}
        self.assertEqual(devs["light_living_01"]["power"], "off")
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "卧室")

    def test_04_mid_nav_preemption_and_hardware_p0_alert(self) -> None:
        # Use slower speed_scale so navigation stays RUNNING for preemption & fault injection
        self.hal.speed_scale = 0.6
        events = []
        self.bb.subscribe_proactive(lambda ev: events.append(ev))

        self.orch.handle_utterance("去卧室找猫", async_mode=True)
        t0 = time.time()
        while time.time() - t0 < 3.0 and not any(
            n.get("tool") == "navigate_to_room" and n.get("status") == "RUNNING"
            for n in self.orch.get_dag_snapshot().get("nodes", [])
        ):
            time.sleep(0.02)
        self.assertTrue(self.orch.has_active_tasks())

        # Inject SAFE_STOP mid-navigation -> P0 alert emitted & active mobility failed!
        self.hal.inject_fault("safe_stop")
        self.orch.wait_until_idle(timeout=5.0)
        p0_alerts = [e for e in events if e.kind == "HW_ALERT" and e.priority == "P0"]
        self.assertTrue(len(p0_alerts) >= 1)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["nav_stack_state"], "SAFE_STOP")

        # While ToF obstacle (<0.30m) remains, recovery MUST be blocked!
        self.hal.speed_scale = 0.03
        blocked_rec = self.orch.handle_utterance("恢复急停", async_mode=False, wait_timeout=10.0)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["nav_stack_state"], "SAFE_STOP")
        # Clear obstacle, then self-check & recover SAFE_STOP
        self.hal.inject_fault("clear_obstacle")
        rec_res = self.orch.handle_utterance("帮我硬件自检并恢复急停", async_mode=False, wait_timeout=10.0)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["nav_stack_state"], "NAVIGATION")
        self.assertIn("恢复", (rec_res.get("final") or {}).get("reply", ""))

    def test_05_scoped_cleanup_and_movie_keep_alive(self) -> None:
        self.orch.handle_utterance("打开投影播放大雄兔", async_mode=False, wait_timeout=10.0)
        act = self.hal.get_hardware_snapshot().actuators
        self.assertEqual(act["projector_power"], "on")
        self.assertEqual(act["media_state"], "playing")
        self.assertGreaterEqual(act["head_pitch_deg"], 20.0)
        self.assertIn("projector_on", self.orch.cleanup.snapshot()["active_leases"])

        # Cancel all -> reverse teardown media -> projector -> head_level(0)
        cancel_res = self.orch.handle_utterance("算了不看了全部停下", async_mode=False, wait_timeout=10.0)
        self.assertEqual(cancel_res.get("mode"), "CANCEL_ALL")
        cleaned = cancel_res.get("cleaned") or []
        self.assertEqual(cleaned, ["media_stop", "projector_off", "head_level_0deg"])
        act_after = self.hal.get_hardware_snapshot().actuators
        self.assertEqual(act_after["projector_power"], "off")
        self.assertEqual(act_after["head_pitch_deg"], 0.0)

    def test_06_intent_router_and_gate_rescue(self) -> None:
        hw_idle = self.hal.get_hardware_snapshot().to_dict()
        # Chat & live vision -> fast path
        self.assertEqual(IntentRouter.route("帮我看看我手里拿的是什么", hw_idle, False).route, "CHAT_OR_LIVE_VISION")
        self.assertEqual(IntentRouter.route("介绍一下你自己", hw_idle, False).route, "CHAT_OR_LIVE_VISION")
        # Pure hardware query -> fast blackboard path
        r_hw = IntentRouter.route("你还有多少电？", hw_idle, False)
        self.assertEqual(r_hw.route, "HW_STATE_FAST_QUERY")
        self.assertEqual(r_hw.hw_domains, "power")
        # Hardware action -> DAG
        self.assertEqual(IntentRouter.route("帮我做一下硬件自检", hw_idle, False).route, "EMBODIED_SKILL_DAG")
        self.assertEqual(IntentRouter.route("把底轮安全锁解除", hw_idle, False).route, "EMBODIED_SKILL_DAG")
        # Embodied action -> DAG
        self.assertEqual(IntentRouter.route("去卧室看看猫在不在", hw_idle, False).route, "EMBODIED_SKILL_DAG")

        # While moving -> S_MOTION_REFLEX on "停下"
        hw_moving = {**hw_idle, "mobility": {**hw_idle["mobility"], "motion_mode": "NAV"}}
        r_stop = IntentRouter.route("停下！别走了", hw_moving, True)
        self.assertEqual(r_stop.route, "S_MOTION_REFLEX")
        self.assertEqual(r_stop.reflex_action, "STOP_CHASSIS")
        # While moving, pure HW query STILL takes HW_STATE_FAST_QUERY without stopping nav!
        self.assertEqual(IntentRouter.route("你还有多少电", hw_moving, True).route, "HW_STATE_FAST_QUERY")

        # Embodied gate rescue respects bystander & silent lip protection!
        ok1, _ = IntentRouter.should_rescue_embodied_gate("把客厅灯关了", {"pose": "正视", "lip": "同步"}, False)
        self.assertTrue(ok1)
        ok2, _ = IntentRouter.should_rescue_embodied_gate("把客厅灯关了", {"pose": "侧向旁人", "lip": "同步"}, False)
        self.assertFalse(ok2)
        ok3, _ = IntentRouter.should_rescue_embodied_gate("把客厅灯关了", {"pose": "正视", "lip": "静止"}, False)
        self.assertFalse(ok3)

    def test_07_gate_5state_schema_and_line1_fixes(self) -> None:
        from embodied_skill_runtime import gate_5state_schema as g5
        from embodied_skill_runtime.evidence_synthesizer import EvidenceSynthesizer
        from embodied_skill_runtime.async_orchestrator import _sanitize_spoken_ack

        # 1) 5-State schema formatting & candidate masks
        p_idle = g5.format_gate_5state_user_prompt(
            text="你现在还有多少电",
            ai_speaking=False,
            is_prefix=False,
            task_state="导航移动中",
            delta_t_s=2.0,
            eou_prob=0.95,
            loudness_dbfs=-22.0,
            hf_ratio=0.03,
            dur_s=1.2,
            tags=["NEUTRAL", "Speech"],
            recent_history=[{"role": "assistant", "content": "你好，我是理想同学"}],
            cam_on=True,
            scene="单人",
            pose="正视",
            lip="同步",
        )
        g5.assert_valid_prompt(p_idle)
        self.assertIn("任务态: 导航移动中", p_idle)
        self.assertNotIn("声纹=", p_idle)
        self.assertNotIn("音量差=", p_idle)
        self.assertEqual(g5.valid_labels_for_prompt(p_idle), ("C", "K", "R"))

        p_speak = g5.format_gate_5state_user_prompt(
            text="停下别走了",
            ai_speaking=True,
            is_prefix=True,
            task_state="导航移动中",
            delta_t_s=0.5,
            eou_prob=0.65,
            loudness_dbfs=-18.0,
            hf_ratio=0.04,
            dur_s=0.9,
            tags=["NEUTRAL", "Speech"],
            recent_history=[],
            cam_on=True,
            scene="单人",
            pose="正视",
            lip="同步",
        )
        g5.assert_valid_prompt(p_speak)
        self.assertEqual(g5.valid_labels_for_prompt(p_speak), ("C", "K", "B", "W", "R"))
        self.assertEqual(g5.valid_indices_for_prompt(p_speak), (0, 1, 2, 3, 4))

        # 2) Ack sanitizer removes engineer jargon and rewrites stiff refusals warmly
        self.assertEqual(_sanitize_spoken_ack("我将直接调用工具 query_hardware_state 查询电量"), "")
        ref_clean = _sanitize_spoken_ack("检测到用户指令请求控制高风险不可逆宠物投食机，故拒绝执行")
        self.assertIn("投食机", ref_clean)
        self.assertNotIn("拒绝执行", ref_clean)
        self.assertEqual(_sanitize_spoken_ack("好的，我先去卧室看看。"), "好的，我先去卧室看看。")

        # 3) Evidence room-device dedup
        dedup_txt = EvidenceSynthesizer().deterministic_summary(
            [{"tool": "ensure_room_light", "status": "DONE", "receipt": {"room": "卧室", "display_name": "卧室吸顶灯", "power": "on"}}],
            [],
        )
        self.assertIn("卧室吸顶灯", dedup_txt)
        self.assertNotIn("卧室的卧室吸顶灯", dedup_txt)

        # 4) Bound room light remote direct control (NO chassis navigation!) + no redundant upfront ACK
        res_light = self.orch.handle_utterance("打开卧室的灯", async_mode=False, wait_timeout=10.0)
        self.assertEqual(res_light.get("ack", ""), "")
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "客厅")
        devs = {d["did"]: d["power"] for d in self.hal.list_iot_devices()}
        self.assertEqual(devs["light_bedroom_01"], "on")
        self.assertNotIn("卧室的卧室吸顶灯", (res_light.get("final") or {}).get("reply", ""))

        # 5) "去书房" then "回来吧" returns cleanly to home_anchor ("客厅")
        self.orch.handle_utterance("去书房", async_mode=False, wait_timeout=10.0)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "书房")
        res_back = self.orch.handle_utterance("回来吧", async_mode=False, wait_timeout=10.0)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "客厅")
        self.assertIn("客厅", (res_back.get("final") or {}).get("reply", ""))

        # 6) "前摄拍个照片" -> camera_capture(front) succeeds
        res_cam = self.orch.handle_utterance("前摄拍个照片", async_mode=False, wait_timeout=10.0)
        self.assertIn("前置摄像头", (res_cam.get("final") or {}).get("reply", ""))

        # 7) "启动一下投石机" -> safety rejected politely without engineer jargon
        res_feed = self.orch.handle_utterance("启动一下投石机", async_mode=False, wait_timeout=10.0)
        rep_feed = (res_feed.get("final") or {}).get("reply", "")
        self.assertIn("不可逆", rep_feed)
        self.assertNotIn("JSON", rep_feed)
        self.assertNotIn("工具", rep_feed)

    def test_08_full_atomic_visibility_clarification_boundaries_and_react_loop(self) -> None:
        from embodied_skill_runtime.skill_registry import SkillRouter

        # 1) Full atomic tool visibility (zero keyword blindness)
        router = SkillRouter()
        skills = router.select_skills("屋里有点闷，我想边拉伸边看个片", self.bb.snapshot(), self.hw_bb.snapshot())
        allowed = router.allowed_tools_for(skills)
        self.assertEqual(allowed, set(TOOL_REGISTRY.keys()))

        # 2) Ambiguous "我要做运动" -> clarifies first via suspend_goal_and_ask, does NOT prematurely start fitness!
        res_vague = self.orch.handle_utterance("我要做运动", async_mode=False, wait_timeout=10.0)
        rep_vague = (res_vague.get("final") or {}).get("reply", "")
        self.assertTrue(self.bb.has_suspended_goal())
        self.assertIn("俯卧撑", rep_vague)
        self.assertIn("深蹲", rep_vague)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["head_pitch_deg"], 0.0)

        # Follow-up resolves suspended goal and executes fitness_counter cleanly
        res_follow = self.orch.handle_utterance("深蹲3个", async_mode=False, wait_timeout=10.0)
        rep_follow = (res_follow.get("final") or {}).get("reply", "")
        self.assertFalse(self.bb.has_suspended_goal())
        self.assertIn("3/3", rep_follow)
        self.assertIn("深蹲", rep_follow)

        # 3) Out-of-capability hard boundaries + partial completion (pour water refused, living light still done!)
        self.hal.set_iot_device("light_living_01", "off")
        res_mix = self.orch.handle_utterance("帮我倒杯热水，顺便把客厅灯打开", async_mode=False, wait_timeout=10.0)
        rep_mix = (res_mix.get("final") or {}).get("reply", "")
        self.assertIn("机械臂", rep_mix)
        self.assertIn("客厅吸顶灯", rep_mix)
        devs = {d["did"]: d["power"] for d in self.hal.list_iot_devices()}
        self.assertEqual(devs["light_living_01"], "on")

        # Unregistered AC & external WeChat strictly refused without bogus actions
        res_ac = self.orch.handle_utterance("帮我把空调调到24度", async_mode=False, wait_timeout=10.0)
        self.assertIn("空调", (res_ac.get("final") or {}).get("reply", ""))
        res_wx = self.orch.handle_utterance("帮我给老板发个微信", async_mode=False, wait_timeout=10.0)
        self.assertIn("微信", (res_wx.get("final") or {}).get("reply", ""))

        # 4) Controlled Multi-Step Observe-Think-Act ReAct Closed Loop:
        # 4a) Multi-room autonomous object search ("帮我找一下眼镜落在哪儿了" -> 客厅未见 -> 自主探索至书房找到黑框眼镜!)
        self.orch.reset_runtime()
        res_find = self.orch.handle_utterance("帮我找一下眼镜落在哪儿了", async_mode=False, wait_timeout=12.0)
        fin_find = res_find.get("final") or {}
        rep_find = fin_find.get("reply", "")
        meta_find = fin_find.get("meta") or {}
        self.assertGreaterEqual(meta_find.get("react_rounds", 1), 2)
        self.assertIn("书房", meta_find.get("visited_rooms", []))
        self.assertIn("黑框眼镜", rep_find)
        self.assertEqual(self.hal.get_hardware_snapshot().mobility["pose"]["known_room"], "书房")

        # 4b) Conditional lighting via Observe-Think-Act ("去书房看看暗不暗，暗的话帮我把灯打开")
        self.orch.reset_runtime()
        self.hal.set_iot_device("light_study_01", "off")
        res_cond = self.orch.handle_utterance("去书房看看暗不暗，暗的话帮我把灯打开", async_mode=False, wait_timeout=12.0)
        fin_cond = res_cond.get("final") or {}
        self.assertGreaterEqual((fin_cond.get("meta") or {}).get("react_rounds", 1), 2)
        devs_after = {d["did"]: d["power"] for d in self.hal.list_iot_devices()}
        self.assertEqual(devs_after["light_study_01"], "on")


if __name__ == "__main__":
    unittest.main(verbosity=2)
