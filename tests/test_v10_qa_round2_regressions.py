"""Regression tests for all real bugs uncovered by independent QA round (2026-11-30)."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator
from embodied_skill_runtime.evidence_synthesizer import EvidenceSynthesizer
from embodied_skill_runtime.intent_router import IntentRouter
from embodied_skill_runtime.llm_client import CloudPlannerClient
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor
from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.reactive_planner import ReactivePlanner
from embodied_skill_runtime.world_memory import HardwareStateBlackboard, WorldBlackboard, WorldGraphStore


class TestV10QARound2Regressions(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = pathlib.Path(self._tmp.name) / "wg_qa2.sqlite"
        self.wg = WorldGraphStore(self.db_path)
        self.hal = MockRobotHAL()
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

    def test_01_autonomy_grant_normalization_from_misrouted_reminder(self) -> None:
        utt_grant = "以后每天晚上十点自动关闭客厅灯"
        bad_task = {
            "id": "t1",
            "tool": "reminder_manage",
            "args": {"action": "add", "title": "每天晚上十点自动关闭客厅灯", "time_text": "22:00"},
            "depends_on": [],
        }
        norm = ReactivePlanner.normalize_streamed_task(utt_grant, bad_task)
        self.assertEqual(norm["tool"], "autonomy_grant_manage")
        self.assertEqual(norm["args"]["action"], "grant")
        self.assertEqual(norm["args"]["room_scope"], "客厅")
        self.assertIn("iot_set_device", norm["args"]["allowed_tools"])

        # Plain spoken reminder must NOT be hijacked
        utt_rem = "五分钟后提醒我喝水"
        rem_task = {
            "id": "t1",
            "tool": "reminder_manage",
            "args": {"action": "add", "title": "喝水", "time_text": "5分钟后"},
            "depends_on": [],
        }
        norm_rem = ReactivePlanner.normalize_streamed_task(utt_rem, rem_task)
        self.assertEqual(norm_rem["tool"], "reminder_manage")

        # Revoke also normalizes cleanly
        utt_rev = "取消晚上十点自动关客厅灯"
        bad_rev = {"id": "t1", "tool": "reminder_manage", "args": {"action": "cancel", "title": utt_rev}, "depends_on": []}
        norm_rev = ReactivePlanner.normalize_streamed_task(utt_rev, bad_rev)
        self.assertEqual(norm_rev["tool"], "autonomy_grant_manage")
        self.assertEqual(norm_rev["args"]["action"], "revoke")

        # verify_plan_contracts must flag missing autonomy_grant_manage
        viols = ReactivePlanner.verify_plan_contracts(utt_grant, [bad_task], [])
        self.assertTrue(any("MISSING_AUTONOMY_GRANT" in v for v in viols), viols)

    def test_02_autonomy_full_grant_list_revoke_and_pref_cleanup(self) -> None:
        self.wg.upsert_scene_preference(
            "lighting",
            "habit",
            "每天22:00自动关闭客厅灯光",
            room_name="客厅",
            source="user_explicit",
            verified=True,
            is_explicit_default=True,
        )
        self.wg.add_episode("用户在客厅明确提出长期规则：以后每天晚上十点自动关闭客厅灯。", kind="dialogue", room_name="客厅")

        r1 = self.orch.handle_utterance("以后每天晚上十点自动关闭客厅灯", async_mode=False)
        self.assertTrue(r1["ok"])
        grants = self.wg.list_autonomy_grants(enabled_only=True)
        self.assertEqual(len(grants), 1, grants)
        self.assertEqual(self.wg.list_reminders(status="ACTIVE"), [])

        r2 = self.orch.handle_utterance("现在有哪些自动执行的任务呢", async_mode=False)
        self.assertTrue(r2["ok"])
        self.assertIn("每天晚上十点自动关闭客厅灯", str((r2.get("final") or {}).get("reply") or r2.get("reply") or ""))

        r3 = self.orch.handle_utterance("取消晚上十点自动关客厅灯", async_mode=False)
        self.assertTrue(r3["ok"])
        self.assertEqual(self.wg.list_autonomy_grants(enabled_only=True), [])
        self.assertEqual(self.wg.get_scene_preferences("lighting"), {})
        self.assertFalse(any("自动关" in e["summary"] for e in self.wg.list_recent_episodes(limit=10)))

    def test_03_preference_forget_promotes_c_to_k_and_scrubs_episodes_and_working_card(self) -> None:
        promo, _ = IntentRouter.should_promote_c_to_k("忘掉我不吃辣")
        self.assertTrue(promo)
        promo_face, _ = IntentRouter.should_promote_c_to_k("删掉我的人脸")
        self.assertFalse(promo_face)

        self.wg.add_episode("用户在客厅明确要求记住其不吃辣的饮食偏好。", kind="dialogue", room_name="客厅")
        self.wg.add_episode("用户让机器人播放电影《阿凡达》。", kind="dialogue", room_name="客厅")
        wc_before = self.wg.build_working_card(include_episodes=True)
        self.assertIn("不吃辣", wc_before["text"])

        res = self.orch.handle_utterance("忘掉我不吃辣", async_mode=False)
        self.assertTrue(res["ok"])
        eps = self.wg.list_recent_episodes(limit=10)
        self.assertFalse(any("不吃辣" in e["summary"] for e in eps), eps)
        self.assertTrue(any("阿凡达" in e["summary"] for e in eps))
        wc_after = self.wg.build_working_card(include_episodes=True)
        self.assertNotIn("不吃辣", wc_after["text"])
        self.assertEqual(self.wg.list_persons(), [])

        # AsyncMemoryProcessor must NOT re-persist '忘掉我不吃辣' or same-batch '记住我不吃辣'
        engine = AsyncMemoryProcessor(wg=self.wg, llm=None, use_llm=False)
        self.wg.enqueue_memory_event("dialogue_turn", {"role": "user", "text": "记住我不吃辣", "room_name": "客厅", "gate": "C", "caller_role": "admin"})
        self.wg.enqueue_memory_event("dialogue_turn", {"role": "user", "text": "忘掉我不吃辣", "room_name": "客厅", "gate": "K", "caller_role": "admin"})
        engine.process_pending_batch()
        eps2 = self.wg.list_recent_episodes(limit=10)
        self.assertFalse(any("不吃辣" in e["summary"] for e in eps2), eps2)

    def test_04_dag_task_state_clears_paused_after_drop(self) -> None:
        self.orch.handle_utterance("打开投影放阿凡达", async_mode=False)
        self.orch.handle_utterance("先暂停", async_mode=False)
        self.assertEqual(self.bb.get_task_state(), "PAUSED")
        self.orch.handle_utterance("关掉投影", async_mode=False)
        self.assertEqual(self.bb.list_active_task_frames(read_only=True), [])
        self.assertEqual(self.bb.get_task_state(), "IDLE")


    def test_05_short_phrase_remember_persists_with_empty_persons_and_forgets_cleanly(self) -> None:
        self.assertEqual(self.wg.list_persons(), [])
        proc = AsyncMemoryProcessor(wg=self.wg, llm=None, use_llm=False)

        # 1) Direct _apply_typed_patch fallback when LLM emits only UPSERT_PERSON_ATTR with generic person & empty persons=[]
        r_patch = proc._apply_typed_patch(
            {"op": "UPSERT_PERSON_ATTR", "person": "用户", "key": "饮食偏好", "value": "不吃辣", "category": "preference", "is_explicit": True},
            default_speaker="",
            default_room="客厅",
        )
        self.assertTrue(r_patch.get("ok"), r_patch)
        self.assertEqual(self.wg.list_persons(), [])
        eps1 = self.wg.list_recent_episodes(limit=8)
        self.assertTrue(any("不吃辣" in e["summary"] for e in eps1), eps1)

        # Clean up before testing process_pending_batch end-to-end
        self.wg.forget_episodes_matching(["不吃辣"])

        # 2) process_pending_batch on short phrase '记住我不吃辣' with persons=[] must persist to episodes & working_card
        self.wg.enqueue_memory_event("dialogue_turn", {"role": "user", "text": "记住我不吃辣", "room_name": "客厅", "gate": "C", "caller_role": "admin"})
        proc.process_pending_batch()
        eps2 = self.wg.list_recent_episodes(limit=8)
        wc2 = (self.wg.build_working_card(include_episodes=True) or {}).get("text") or ""
        self.assertEqual(self.wg.list_persons(), [])
        self.assertTrue(any("不吃辣" in e["summary"] for e in eps2), eps2)
        self.assertIn("不吃辣", wc2)

        # 3) Subsequent '忘掉我不吃辣' scrubs it cleanly
        r_forget = self.orch.handle_utterance("忘掉我不吃辣", async_mode=False)
        self.assertTrue(r_forget["ok"])
        self.assertFalse(any("不吃辣" in e["summary"] for e in self.wg.list_recent_episodes(limit=8)))
        self.assertNotIn("不吃辣", (self.wg.build_working_card(include_episodes=True) or {}).get("text") or "")
        self.assertEqual(self.wg.list_persons(), [])

    def test_06_close_projector_summary_merges_redundant_stop_clause(self) -> None:
        synth = EvidenceSynthesizer(llm=None)
        ev_combo = [
            {"status": "DONE", "tool": "media_player", "receipt": {"media": {"state": "stopped", "title": "阿凡达"}}},
            {"status": "DONE", "tool": "projector_control", "receipt": {"projector": {"power": "off", "mode": "idle"}}},
            {"status": "DONE", "tool": "head_control", "receipt": {"head_pitch_deg": 0.0}},
        ]
        s_combo = synth.deterministic_summary(ev_combo, [])
        self.assertEqual(s_combo, "投影仪已关闭；头部已回正。")

        ev_stop_only = [
            {"status": "DONE", "tool": "media_player", "receipt": {"media": {"state": "stopped", "title": "阿凡达"}}},
        ]
        s_stop = synth.deterministic_summary(ev_stop_only, [])
        self.assertEqual(s_stop, "投影播放已停止。")

    def test_07_app_js_reset_race_guards_present(self) -> None:
        app_js = pathlib.Path(__file__).resolve().parent.parent / "web" / "app.js"
        txt = app_js.read_text(encoding="utf-8")
        self.assertIn("stateFetchEpoch", txt)
        self.assertIn("pendingPollTimers", txt)
        self.assertGreaterEqual(txt.count("myEpoch !== S.stateFetchEpoch"), 3)
        self.assertIn("clearTimeout(tid)", txt)
        btn_reset_block = txt.split("$('btn-reset').onclick", 1)[1].split("\n};", 1)[0]
        self.assertIn("stateFetchEpoch += 1", btn_reset_block)
        self.assertNotIn("lastEventSeq = 0", btn_reset_block)


if __name__ == "__main__":
    unittest.main()
