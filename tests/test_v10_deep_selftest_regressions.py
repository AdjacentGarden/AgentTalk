"""Regression tests for the 8 production bugs uncovered during v4.2-Semantic deep self-test."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator, DAGNode
from embodied_skill_runtime.evidence_synthesizer import EvidenceSynthesizer
from embodied_skill_runtime.llm_client import CloudPlannerClient
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.intent_router import IntentRouter
from embodied_skill_runtime.reactive_planner import ReactivePlanner
from embodied_skill_runtime.skill_registry import SkillRouter
from embodied_skill_runtime.voice_policy import parse_natural_identity_intent
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, TaskFrame, WorldBlackboard, WorldGraphStore


class TestV10DeepSelfTestRegressions(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = pathlib.Path(self._tmp.name) / "wg.sqlite"
        self.wg = WorldGraphStore(self.db_path)
        self.hal = MockRobotHAL()
        self.hw_bb = HardwareStateBlackboard()
        self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot(), force=True)
        self.bb = WorldBlackboard(self.wg, self.hw_bb)
        self.llm = CloudPlannerClient(api_key="", config_path="")
        self.orch = AsyncPreemptibleOrchestrator(hal=self.hal, wg=self.wg, bb=self.bb, hw_bb=self.hw_bb, llm=self.llm)

    def tearDown(self) -> None:
        self.orch.shutdown()
        self.wg.close()
        self._tmp.cleanup()

    def _run_tool(self, tool: str, args: dict, ep: int = 1, utt: str = "") -> dict:
        with self.orch._state_lock:
            self.orch.epoch_id = ep
            self.orch.epoch_utterance = utt
        node = DAGNode(id="t1", tool=tool, title=tool, args=args, depends_on=[], resources=[], epoch_id=ep, utterance=utt, caller_role="admin", caller_principal_id="owner")
        return self.orch._execute_node_work(node)

    def test_01_identity_intent_never_hijacks_preference_forget(self) -> None:
        for non_id in (
            "忘掉我不吃辣",
            "忘掉我早起跑步的习惯",
            "忘掉我的咖啡偏好",
            "忘记我办公室在十楼",
            "删掉我怕辣的偏好",
            "忘掉我家猫叫橘子",
        ):
            self.assertIsNone(parse_natural_identity_intent(non_id), f"Hijacked {non_id!r}!")
        for self_forget in ("忘掉我", "忘掉我吧", "别记住我了", "别记我了", "删我人脸", "忘掉我的名字", "忘掉我的人脸记忆"):
            self.assertEqual(parse_natural_identity_intent(self_forget), {"action": "forget", "name": ""})
        self.assertEqual(parse_natural_identity_intent("忘掉小明"), {"action": "forget", "name": "小明"})

    def test_02_no_false_escalation_on_autonomy_memory_commands(self) -> None:
        v1 = ReactivePlanner.verify_plan_contracts(
            "以后晚上客厅暗了你就自动开灯",
            [{"tool": "autonomy_grant_manage", "args": {"action": "grant"}}],
            [],
        )
        v2 = ReactivePlanner.verify_plan_contracts(
            "撤销客厅自动开灯授权",
            [{"tool": "autonomy_grant_manage", "args": {"action": "revoke"}}],
            [],
        )
        v3 = ReactivePlanner.verify_plan_contracts(
            "提醒我晚上十点关灯",
            [{"tool": "reminder_manage", "args": {"action": "add"}}],
            [],
        )
        self.assertEqual(v1, [])
        self.assertEqual(v2, [])
        self.assertEqual(v3, [])
        v_real = ReactivePlanner.verify_plan_contracts("把客厅灯打开", [], [])
        self.assertTrue(any("MISSING_LIGHT_CONTROL" in x for x in v_real))

    def test_03_autonomy_grant_list_and_fuzzy_revoke(self) -> None:
        router = SkillRouter()
        sids = [s.skill_id for s in router.select_skills("有哪些自动执行的任务呢", self.bb.snapshot())]
        self.assertIn("memory_governance", sids)

        res_g = self._run_tool("autonomy_grant_manage", {
            "action": "grant",
            "scope_key": "auto_light_客厅",
            "description": "晚上客厅暗了自动开灯",
            "allowed_tools": ["iot_set_device"],
            "room_scope": "客厅",
            "autonomy_tier": 2,
        }, ep=1, utt="以后晚上客厅暗了你就自动开灯")
        self.assertTrue(res_g.get("ok"))

        res_mq = self._run_tool("memory_query", {"domain": "autonomy", "query": "自动执行"}, ep=2, utt="有哪些自动执行的任务呢")
        self.assertIn("晚上客厅暗了你就自动开灯", res_mq.get("summary_text", ""))

        res_list = self._run_tool("autonomy_grant_manage", {"action": "list"}, ep=3, utt="有哪些自动执行的任务呢")
        self.assertIn("晚上客厅暗了你就自动开灯", res_list.get("summary_text", ""))

        res_rev = self._run_tool("autonomy_grant_manage", {
            "action": "revoke",
            "scope_key": "lighting",
            "description": "撤销客厅自动开灯授权",
        }, ep=4, utt="撤销客厅自动开灯授权")
        self.assertTrue(res_rev.get("revoked"))
        self.assertEqual(self.wg.list_autonomy_grants(enabled_only=True), [])

    def test_04_audio_volume_control_no_phantom_projector(self) -> None:
        res_up = self.orch.handle_utterance("声音大一点", async_mode=False, wait_timeout=8.0)
        self.assertTrue(res_up.get("ok"))
        snap = self.hal.get_hardware_snapshot().to_dict()
        self.assertEqual(snap["actuators"]["volume_pct"], 75)
        self.assertEqual(snap["actuators"]["projector_power"], "off")
        self.assertEqual(snap["actuators"]["head_pitch_deg"], 0.0)

        res_dn = self.orch.handle_utterance("声音太大了", async_mode=False, wait_timeout=8.0)
        self.assertTrue(res_dn.get("ok"))
        self.assertEqual(self.hal.get_hardware_snapshot().to_dict()["actuators"]["volume_pct"], 60)

        res_mute = self.orch.handle_utterance("静音", async_mode=False, wait_timeout=8.0)
        self.assertTrue(res_mute.get("ok"))
        self.assertTrue(self.hal.get_hardware_snapshot().to_dict()["actuators"]["muted"])

        mode, _ = ReactivePlanner.classify_offline_barge_in(
            "声音大一点",
            [{"id": "t1", "tool": "media_player"}],
            active_leases=["head_up", "projector_on", "media_playing"],
        )
        self.assertEqual(mode, "MODIFY_IN_PLACE")

    def test_05_close_projector_contradicts_paused_movie_frame(self) -> None:
        frame = TaskFrame(
            frame_id="tf_movie_1",
            original_utterance="帮我用投影播放电影阿凡达",
            pause_reason="USER_PAUSE",
            status="SUSPENDED",
            nodes=[{"id": "t1", "tool": "media_player", "args": {"action": "resume", "title": "阿凡达"}, "status": "PENDING"}],
        )
        contra, reason = EvidenceSynthesizer._is_semantically_contradicted(
            frame,
            "关掉投影",
            [{"tool": "projector_control", "status": "DONE", "args": {"power": "off"}}],
            [],
        )
        self.assertTrue(contra, f"Expected contradiction DROP on 关掉投影, got {contra} ({reason})")

    def test_06_fuzzy_person_memory_forget(self) -> None:
        self.wg.upsert_person_attribute("owner", "饮食忌口", "不吃辣", source="user_explicit")
        res = self._run_tool(
            "memory_forget",
            {"domain": "person", "entity": "我", "key": "饮食偏好"},
            ep=1,
            utt="忘掉我不吃辣",
        )
        self.assertTrue(res.get("ok"))
        self.assertTrue(res.get("deleted"))
        self.assertEqual(self.wg.list_person_attributes("owner"), [])

    def test_07_c_to_k_autonomy_list_promotion_without_hijacking_general_qa(self) -> None:
        ok1, _ = IntentRouter.should_promote_c_to_k("有哪些自动执行的任务呢")
        ok2, _ = IntentRouter.should_promote_c_to_k("撤销客厅自动开灯授权")
        no1, _ = IntentRouter.should_promote_c_to_k("这种自动功能靠谱吗")
        no2, _ = IntentRouter.should_promote_c_to_k("自动开灯会不会误触发")
        self.assertTrue(ok1)
        self.assertTrue(ok2)
        self.assertFalse(no1)
        self.assertFalse(no2)


if __name__ == "__main__":
    unittest.main()
