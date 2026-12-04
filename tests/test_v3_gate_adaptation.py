from __future__ import annotations

import unittest
from pathlib import Path

from embodied_skill_runtime import gate_5state_schema as g5
from embodied_skill_runtime.voice_policy import (
    EngagementHysteresis,
    WAKEWORD_RE,
    compute_gate_task_state,
)


class TestV3GateAdaptation(unittest.TestCase):
    def test_v4_semantic_schema_and_pending_confirm_state(self) -> None:
        self.assertEqual(g5.SCHEMA_VERSION, "embodied-semantic-5state-lixiang-v4")
        self.assertIn("待确认中", g5.VALID_TASK_STATES)
        self.assertEqual(len(g5.VALID_TASK_STATES), 7)
        self.assertIn("待确认中", g5.GATE_SYSTEM_PROMPT)
        p = g5.format_gate_5state_user_prompt(
            text="好，开吧",
            ai_speaking=False,
            is_prefix=False,
            task_state="待确认中",
            delta_t_s=1.2,
            eou_prob=0.95,
            loudness_dbfs=None,
            hf_ratio=0.03,
            dur_s=0.6,
            tags=["NEUTRAL", "Speech"],
            recent_history=[{"role": "assistant", "content": "书房有点暗，要不要帮你打开吸顶灯？"}],
            cam_on=True,
            scene="单人",
            pose="侧向旁人",
            lip="静止",
        )
        g5.assert_valid_prompt(p)
        self.assertIn("任务态: 待确认中", p)
        self.assertNotIn("视觉特征:", p)
        self.assertNotIn("朝向=", p)
        self.assertNotIn("唇动=", p)
        self.assertEqual(g5.valid_labels_for_prompt(p), ("C", "K", "R"))

    def test_task_state_priority_with_pending_confirm(self) -> None:
        hw_idle = {"mobility": {"nav_stack_state": "IDLE", "motion_mode": "IDLE"}, "actuators": {}, "power": {}, "sensors_and_compute": {}}
        self.assertEqual(compute_gate_task_state(hw_idle), "无")
        self.assertEqual(compute_gate_task_state(hw_idle, has_pending_proposal=True), "待确认中")
        self.assertEqual(compute_gate_task_state(hw_idle, has_awaiting_resume_confirm=True), "待确认中")

        hw_nav = {"mobility": {"nav_stack_state": "ACTIVE", "motion_mode": "NAV"}, "actuators": {}, "power": {}, "sensors_and_compute": {}}
        self.assertEqual(compute_gate_task_state(hw_nav, has_pending_proposal=True), "导航移动中")

        hw_estop = {"mobility": {"nav_stack_state": "SAFE_STOP", "motion_mode": "IDLE"}, "actuators": {}, "power": {}, "sensors_and_compute": {}}
        self.assertEqual(compute_gate_task_state(hw_estop, has_pending_proposal=True), "硬件告警中")

        hw_proj = {"mobility": {"nav_stack_state": "IDLE", "motion_mode": "IDLE"}, "actuators": {"projector_power": "on"}, "power": {}, "sensors_and_compute": {}}
        self.assertEqual(compute_gate_task_state(hw_proj), "投影播放中")
        self.assertEqual(compute_gate_task_state(hw_proj, has_awaiting_resume_confirm=True), "待确认中")

    def test_hysteresis_pending_confirm_and_wakeword_homophone(self) -> None:
        self.assertTrue(bool(WAKEWORD_RE.search("理响同学开灯")))
        self.assertFalse(bool(WAKEWORD_RE.search("小智开灯")))

        # Pure-semantic default (vision_veto_enabled=False): NEVER vetoes side-facing/off-screen commands!
        eh_sem = EngagementHysteresis()
        lbl_sem, rsn_sem, _ = eh_sem.apply_policy(
            "K",
            {"C": 0.05, "K": 0.60, "B": 0.0, "W": 0.0, "R": 0.35},
            text="好",
            vis_summary={"pose": "侧向旁人", "lip": "静止", "vis_tier": "HIGH", "scene": "多人", "mutual_chat": True},
            task_state="待确认中",
        )
        self.assertEqual(lbl_sem, "K")
        self.assertEqual(rsn_sem, "")

        # Optional legacy visual-veto mode (vision_veto_enabled=True) still preserves v3 contract when explicitly enabled
        eh = EngagementHysteresis(vision_veto_enabled=True)
        lbl_bg, rsn_bg, _ = eh.apply_policy(
            "K",
            {"C": 0.05, "K": 0.60, "B": 0.0, "W": 0.0, "R": 0.35},
            text="好",
            vis_summary={"pose": "未知", "lip": "未知", "vis_tier": "LOW", "scene": "多人", "mutual_chat": False},
            task_state="无",
        )
        self.assertEqual(lbl_bg, "R")
        self.assertEqual(rsn_bg, "R_PASSIVE_BG_SUPPRESS")

        lbl_ok, rsn_ok, _ = eh.apply_policy(
            "K",
            {"C": 0.05, "K": 0.60, "B": 0.0, "W": 0.0, "R": 0.35},
            text="好",
            vis_summary={"pose": "未知", "lip": "未知", "vis_tier": "LOW", "scene": "多人", "mutual_chat": False},
            task_state="待确认中",
        )
        self.assertEqual(lbl_ok, "K")
        self.assertEqual(rsn_ok, "")

        lbl_mc, rsn_mc, _ = eh.apply_policy(
            "K",
            {"C": 0.05, "K": 0.60, "B": 0.0, "W": 0.0, "R": 0.35},
            text="好",
            vis_summary={"pose": "侧向旁人", "lip": "同步", "vis_tier": "HIGH", "scene": "多人", "mutual_chat": True},
            task_state="待确认中",
        )
        self.assertEqual(lbl_mc, "R")
        self.assertEqual(rsn_mc, "R_MUTUAL_GAZE_SUPPRESS")

    def test_server_v4_semantic_buckets_and_budget(self) -> None:
        srv_txt = (Path(__file__).resolve().parent.parent / "server/smart_duplex_embodied_server.py").read_text(encoding="utf-8")
        self.assertIn("self.gate_buckets = (512, 640, 768)", srv_txt)
        self.assertIn("max_prompt_tokens=768", srv_txt)
        self.assertIn("has_pending_proposal=", srv_txt)
        self.assertIn("VISION_GATE_VETO", srv_txt)
        self.assertIn("AsyncProactiveAgent", srv_txt)


if __name__ == "__main__":
    unittest.main()
