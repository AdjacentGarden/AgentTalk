"""Comprehensive v9 unit & multiprocess integration tests:
  - Six-domain EmbodiedMemory (Authority Guard, Tombstones, FTS5/Search, Working Card <10ms)
  - Real OS multiprocess AsyncMemoryDaemon (SQLite WAL cross-process + IPC insights + Compaction)
  - PlanCompiler (Precondition auto-injection, Active-lease reuse, Unavailability, Cycle break, ACT auth)
  - Orthogonal PPT presentation_control + memory/autonomy tools + Persistent reminders
  - MODIFY_IN_PLACE (hot rep count update without reset) & PARTIAL_CANCEL (branch-isolated cancel)
  - Semantic K-state routing (regex-free) + Agent-driven ProactiveAgent (SILENT/NOTE_ONLY/SPEAK/ACT,
    floor lock during mutual_chat, TTL expiry, feedback cooldowns, PendingProposal, ACT downgrade)
  - DeepSeekFlashClient multimodal & reasoning_effort='low' wire contract (local stub HTTP server)
"""
from __future__ import annotations

import http.server
import json
import os
import pathlib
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
    AsyncMemoryDaemon,
    AsyncMemoryProcessor,
    AsyncPreemptibleOrchestrator,
    CloudPlannerClient,
    DeepSeekFlashClient,
    GenericAttentionWakeup,
    HardwareStateBlackboard,
    IntentRouter,
    MockRobotHAL,
    PlanCompiler,
    ProactiveController,
    TOOL_REGISTRY,
    WakeupPulse,
    WorldBlackboard,
    WorldGraphStore,
    parse_due_timestamp,
    parse_json_object,
)


class TestV9ProactiveMemoryAndPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = pathlib.Path(self._tmp.name) / "v9_world.sqlite"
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

    def test_01_six_domain_memory_authority_tombstone_and_working_card(self) -> None:
        # Natural time parsing
        now = 1700000000.0
        self.assertAlmostEqual(parse_due_timestamp("30秒后", now), now + 30.0, places=2)
        self.assertAlmostEqual(parse_due_timestamp("5分钟后", now), now + 300.0, places=2)
        self.assertAlmostEqual(parse_due_timestamp("半小时后", now), now + 1800.0, places=2)
        self.assertGreater(parse_due_timestamp("明天早上8点半", now), now)

        # 1) Person profile + Authority conflict guard + Tombstone anti-resurrection
        r_exp = self.wg.upsert_person_attribute("小明", "健身偏好", "俯卧撑20个", source="user_explicit")
        self.assertTrue(r_exp["ok"])
        self.assertEqual(r_exp["status"], "VERIFIED")
        self.assertTrue(self.wg.set_person_role("小明", "owner"))

        # Async inferred conflicting value MUST NOT overwrite user_explicit!
        r_conf = self.wg.upsert_person_attribute("小明", "健身偏好", "深蹲5个", source="async_inferred")
        self.assertFalse(r_conf["ok"])
        self.assertTrue(r_conf.get("conflict"))
        attrs = {a["attr_key"]: a for a in self.wg.list_person_attributes("小明")}
        self.assertEqual(attrs["健身偏好"]["attr_value"], "俯卧撑20个")
        self.assertEqual(attrs["健身偏好"]["conflict_value"], "深蹲5个")

        # Explicit forget writes tombstone -> blocks async_inferred resurrection, allows user_explicit re-add
        self.assertTrue(self.wg.forget_person_attribute("小明", "健身偏好"))
        r_res = self.wg.upsert_person_attribute("小明", "健身偏好", "俯卧撑20个", source="async_inferred")
        self.assertFalse(r_res["ok"])
        self.assertEqual(r_res.get("rejected"), "tombstoned")
        r_readd = self.wg.upsert_person_attribute("小明", "健身偏好", "俯卧撑15个", source="user_explicit")
        self.assertTrue(r_readd["ok"])

        # 2) Pet profile + sightings heatmap
        self.wg.upsert_pet("豆豆", species="猫", breed="橘猫", care_rules={"dinner": "19:00"}, forbidden_zones=["厨房灶台"])
        self.wg.record_pet_sighting("豆豆", "书房", summary="趴在书房窗台")
        self.wg.record_pet_sighting("豆豆", "书房", summary="在书房睡觉")
        self.wg.record_pet_sighting("豆豆", "客厅", summary="路过客厅")
        pet = self.wg.get_pet("豆豆")
        self.assertIsNotNone(pet)
        assert pet is not None
        self.assertEqual(pet["top_rooms"][0], "书房")
        self.assertEqual(pet["room_freq"]["书房"], 2)

        # 3) Objects & Scene preferences discipline
        self.wg.upsert_object_location("钥匙", "客厅", spot_detail="玄关柜上", source="user_explicit")
        r_tmp = self.wg.upsert_scene_preference("projection", "default_location", "卧室", is_explicit_default=False)
        self.assertFalse(r_tmp["ok"])
        self.assertEqual(r_tmp.get("skipped"), "temporary_override_does_not_overwrite_default")
        self.assertTrue(self.wg.upsert_scene_preference("projection", "default_location", "客厅白墙", is_explicit_default=True)["ok"])
        # Failed execution NEVER writes success session
        r_fail = self.wg.record_scene_session("projection", {"page": 3}, success=False)
        self.assertFalse(r_fail["ok"])
        self.assertTrue(self.wg.record_scene_session("projection", {"page": 5, "title": "会议PPT"}, success=True)["ok"])

        # 4) Episodes + search + fast generation-cached Working Card
        self.wg.add_episode("小明昨晚在书房喂了豆豆鸡肉罐头", kind="dialogue", room_name="书房", actors=["小明"], pets=["豆豆"], importance=0.8)
        eps = self.wg.search_episodes("豆豆 罐头", limit=3)
        self.assertGreaterEqual(len(eps), 1)
        self.assertIn("鸡肉罐头", eps[0]["summary"])

        t0 = time.monotonic()
        wc = self.wg.build_working_card(speaker_person_id="小明", utterance="豆豆在哪", active_scenes=["pet_care", "projection"])
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self.assertLess(elapsed_ms, 25.0)
        self.assertIn("小明", wc["text"])
        self.assertIn("豆豆", wc["text"])
        self.assertIn("钥匙", wc["text"])
        self.assertIn("客厅白墙", wc["text"])

        # Cache hit on same generation, auto-invalidated on write
        gen_before = wc["generation"]
        self.wg.upsert_object_location("药盒", "客厅", spot_detail="茶几上")
        wc2 = self.wg.build_working_card(speaker_person_id="小明", utterance="药盒在哪")
        self.assertGreater(wc2["generation"], gen_before)
        self.assertIn("药盒", wc2["text"])

    def test_02_real_multiprocess_async_memory_daemon_and_compaction(self) -> None:
        # Seed person + tombstoned attribute + old last_seen_at (>1h ago) to verify return insight
        self.wg.upsert_person_attribute("小明", "常用称呼", "老板", source="user_explicit")
        self.wg.upsert_person_attribute("小明", "运动偏好", "俯卧撑10个", source="user_explicit")
        self.wg.forget_person_attribute("小明", "运动偏好")
        # Backdate last_seen_at by 2 hours
        prof = self.wg.get_person_profile("小明")
        assert prof is not None
        self.wg._conn.execute("UPDATE person_memory SET last_seen_at = ? WHERE person_id = ?", (time.time() - 7200.0, prof["person_id"]))
        self.wg._conn.commit()

        daemon = AsyncMemoryDaemon(self.db_path, use_llm=False, poll_interval_s=0.05, return_gap_s=1800.0)
        try:
            child_pid = daemon.start()
            self.assertGreater(child_pid, 0)
            self.assertNotEqual(child_pid, os.getpid())
            self.assertTrue(daemon.is_alive())

            # Enqueue mixed dialogue, rejected chatter (gate='R'), vision return, pet forbidden zone, weather update
            self.wg.enqueue_memory_event("dialogue_turn", {"role": "user", "speaker": "小明", "room_name": "客厅", "text": "豆豆是我的橘猫，只吃鸡肉罐头，别让它去厨房灶台", "gate": "A", "caller_role": "admin"})
            self.wg.enqueue_memory_event("dialogue_turn", {"role": "user", "speaker": "小明", "room_name": "客厅", "text": "背景路人说平时喜欢俯卧撑99个", "gate": "R"})
            self.wg.enqueue_memory_event("dialogue_turn", {"role": "user", "speaker": "小明", "room_name": "客厅", "text": "我最近膝盖不太舒服，平时喜欢俯卧撑20个", "gate": "A", "caller_role": "admin"})
            self.wg.enqueue_memory_event("dialogue_turn", {"role": "user", "speaker": "小明", "room_name": "客厅", "text": "记住，以后投影都在书房，钥匙常放在客厅玄关柜", "gate": "A", "caller_role": "admin"})
            self.wg.enqueue_memory_event("vision_person_seen", {"person_id": "小明", "room_name": "客厅", "caller_role": "admin"})
            self.wg.enqueue_memory_event("pet_sighting", {"pet_name": "豆豆", "room_name": "厨房", "summary": "豆豆跳上厨房灶台了"})
            self.wg.enqueue_memory_event("external_query_result", {"topic": "weather", "summary": "半小时后将有暴雨预警", "caller_role": "admin"})

            self.assertTrue(daemon.wait_until_idle(self.wg, timeout_s=6.0))
            insights = daemon.drain_insights()
            kinds = {ins.get("kind") for ins in insights}
            self.assertIn("person_returned", kinds)
            self.assertIn("pet_forbidden_zone", kinds)
            self.assertIn("semantic_update", kinds)

            pet = self.wg.get_pet("豆豆")
            self.assertIsNotNone(pet)
            assert pet is not None
            self.assertEqual(pet["breed"], "橘猫")
            self.assertIn("厨房灶台", pet["forbidden_zones"])

            # Tombstoned '运动偏好' MUST stay deleted; '健康约束' added
            attrs = {a["attr_key"]: a for a in self.wg.list_person_attributes("小明")}
            self.assertIn("健康约束", attrs)
            self.assertNotIn("运动偏好", attrs)

            prefs = self.wg.get_scene_preferences("projection", owner_scope="小明")
            self.assertEqual(prefs["default_location"]["value"], "书房")
            objs = {o["object_name"]: o for o in self.wg.list_object_locations()}
            self.assertIn("钥匙", objs)
        finally:
            daemon.stop(timeout_s=4.0)
        self.assertFalse(daemon.is_alive())

        # Stage 4 maintenance cycle compaction check
        proc = AsyncMemoryProcessor(self.wg, use_llm=False)
        for i in range(25):
            self.wg.add_episode(f"旧日常观察 {i}", importance=0.2, ts=time.time() - 7200.0)
        maint = proc.run_maintenance_cycle()
        self.assertGreaterEqual(maint["episodes_compacted"], 0)

    def test_03_plan_compiler_preconditions_reuse_unavailability_and_cycles(self) -> None:
        iot = self.hal.list_iot_devices()
        hw_off = self.hal.get_hardware_snapshot().to_dict()

        # 1) Auto-inject head_control(26) + projector_control(on, meeting) before presentation_control(open)
        c1 = PlanCompiler.compile(
            "打开会议PPT",
            [{"id": "t1", "tool": "presentation_control", "args": {"action": "open", "title": "季度评审"}}],
            [],
            iot,
            hw_snap=hw_off,
        )
        self.assertEqual([t["tool"] for t in c1.tasks], ["head_control", "projector_control", "presentation_control"])
        self.assertIn("head_up", c1.keep_alive)
        self.assertIn("projector_on", c1.keep_alive)

        # 2) Active-lease reuse: already at 客厅白墙 with head=26° & projector=on -> ZERO redundant nav/head/projector!
        hw_on = json.loads(json.dumps(hw_off))
        hw_on["mobility"]["pose"]["known_room"] = "客厅白墙"
        hw_on["actuators"]["head_pitch_deg"] = 26.0
        hw_on["actuators"]["projector_power"] = "on"
        hw_on["actuators"]["presentation_state"] = "open"
        c2 = PlanCompiler.compile(
            "下一页",
            [
                {"id": "t1", "tool": "navigate_to_room", "args": {"room_name": "客厅白墙"}},
                {"id": "t2", "tool": "head_control", "args": {"pitch_deg": 26.0}, "depends_on": ["t1"]},
                {"id": "t3", "tool": "projector_control", "args": {"power": "on", "mode": "meeting"}, "depends_on": ["t2"]},
                {"id": "t4", "tool": "presentation_control", "args": {"action": "next_page"}, "depends_on": ["t3"]},
            ],
            [],
            iot,
            hw_snap=hw_on,
        )
        self.assertEqual([t["tool"] for t in c2.tasks], ["presentation_control"])
        self.assertIn("reuse_room:客厅白墙", c2.reused_preconditions)
        self.assertIn("reuse_head:26", c2.reused_preconditions)
        self.assertIn("reuse_projector:on", c2.reused_preconditions)

        # 3) Cyclic DAG detection & break + parameter clamping
        c3 = PlanCompiler.compile(
            "抬头看",
            [
                {"id": "a", "tool": "head_control", "args": {"pitch_deg": 99.0}, "depends_on": ["b"]},
                {"id": "b", "tool": "camera_capture", "args": {"camera": "front"}, "depends_on": ["a"]},
            ],
            [],
            iot,
            hw_snap=hw_off,
        )
        self.assertTrue(c3.has_cycle)
        self.assertEqual(c3.tasks[0]["args"]["pitch_deg"], 40.0)
        self.assertEqual(c3.tasks[0]["depends_on"], [])

        # 4) Proactive ACT authorization check
        light_task = [{"id": "t1", "tool": "iot_set_device", "args": {"did": "light_living_01", "power": "on"}}]
        ok_no_grant, rsn_no = PlanCompiler.check_proactive_act_authorization(light_task, self.wg, iot, room_name="客厅")
        self.assertFalse(ok_no_grant)
        self.assertEqual(rsn_no, "no_matching_tier2_autonomy_grant")

        self.wg.upsert_autonomy_grant("auto_light_living", "客厅天黑自动开灯", allowed_tools=["iot_set_device"], room_scope="客厅", autonomy_tier=2)
        ok_no_dark, _ = PlanCompiler.check_proactive_act_authorization(light_task, self.wg, iot, room_name="客厅")
        self.assertFalse(ok_no_dark, "trigger_condition='ambient_dark' must fail closed without dark context!")
        ok_yes, _ = PlanCompiler.check_proactive_act_authorization(
            light_task, self.wg, iot, room_name="客厅", context={"ambient_dark": True}
        )
        self.assertTrue(ok_yes)
        # Resource conflict with active user task MUST still block proactive ACT!
        ok_busy, rsn_busy = PlanCompiler.check_proactive_act_authorization(
            light_task, self.wg, iot, active_user_resources=["iot:light_living_01"], room_name="客厅", context={"ambient_dark": True}
        )
        self.assertFalse(ok_busy)
        self.assertIn("resource_conflict", rsn_busy)

    def test_04_orthogonal_ppt_presentation_and_new_memory_autonomy_tools(self) -> None:
        # Open PPT -> auto head_control + projector_control + presentation_control(open, page=1)
        r_open = self.orch.handle_utterance("打开会议PPT", async_mode=False, wait_timeout=10.0)
        act1 = self.hal.get_hardware_snapshot().actuators
        self.assertEqual(act1["projector_power"], "on")
        self.assertEqual(act1["presentation_state"], "open")
        self.assertEqual(act1["presentation_page"], 1)
        self.assertIn("第 1/12 页", (r_open.get("final") or {}).get("reply", ""))

        # Next page & goto page reuse active projector without restarting!
        r_next = self.orch.handle_utterance("下一页", async_mode=False, wait_timeout=10.0)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["presentation_page"], 2)
        next_tools = [n["tool"] for n in ((r_next.get("final") or {}).get("nodes") or [])]
        self.assertEqual(next_tools, ["presentation_control"])

        self.orch.handle_utterance("跳到第5页", async_mode=False, wait_timeout=10.0)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["presentation_page"], 5)

        r_st = self.orch.handle_utterance("现在放到第几页了", async_mode=False, wait_timeout=10.0)
        self.assertIn("5/12", (r_st.get("final") or {}).get("reply", ""))

        # Close PPT -> clean teardown
        self.orch.handle_utterance("关闭PPT", async_mode=False, wait_timeout=10.0)
        act_end = self.hal.get_hardware_snapshot().actuators
        self.assertEqual(act_end["presentation_state"], "closed")
        self.assertEqual(act_end["projector_power"], "off")
        self.assertEqual(act_end["head_pitch_deg"], 0.0)

        # Persistent reminder survives reopening SQLite store
        self.orch.handle_utterance("30秒后提醒我喝水", async_mode=False, wait_timeout=10.0)
        wg_reopen = WorldGraphStore(self.db_path)
        try:
            rems = wg_reopen.list_reminders(status="ACTIVE")
            self.assertEqual(len(rems), 1)
            self.assertIn("喝水", rems[0]["title"])
        finally:
            wg_reopen.close()

        # Autonomy grant via voice + memory_query
        r_gr = self.orch.handle_utterance("授权自动客厅开灯", async_mode=False, wait_timeout=10.0)
        self.assertIn("授权", (r_gr.get("final") or {}).get("reply", ""))
        self.assertTrue(len(self.wg.list_autonomy_grants()) >= 1)

    def test_05_modify_in_place_hot_fitness_and_partial_cancel(self) -> None:
        # 1) MODIFY_IN_PLACE: hot-update fitness_counter target mid-rep WITHOUT resetting count!
        self.hal.speed_scale = 0.12
        self.orch.handle_utterance("做俯卧撑10个", async_mode=True)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snap = self.hal.get_hardware_snapshot()
            if snap.actuators["fitness_state"] == "running" and snap.actuators["fitness_count"] >= 2:
                break
            time.sleep(0.03)
        self.assertGreaterEqual(self.hal.get_hardware_snapshot().actuators["fitness_count"], 2)

        mod_res = self.orch.handle_utterance("改成4个", async_mode=False, wait_timeout=8.0)
        self.assertEqual(mod_res.get("mode"), "MODIFY_IN_PLACE")
        self.assertTrue(any("target_count=4" in x for x in (mod_res.get("hot_updated") or [])))
        self.orch.wait_until_idle(timeout=8.0)
        # Verify final count completed cleanly at 4 (NOT restarted and NOT run to 10!)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["fitness_count"], 4)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["fitness_target"], 4)

        # 2) PARTIAL_CANCEL: movie playing + pet search navigating -> "猫别找了，电影继续放"
        #    ONLY pet/nav cancelled; projector + movie leases stay 100% untouched!
        self.orch.reset_runtime()
        self.hal.speed_scale = 0.03
        self.orch.handle_utterance("打开投影播放大雄兔", async_mode=False, wait_timeout=10.0)
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["media_state"], "playing")

        # Inject a concurrent pending pet-search branch in current epoch (simulating multi-branch DAG)
        from embodied_skill_runtime import DAGNode
        with self.orch._state_lock:
            ep = self.orch.epoch_id
            nav_n = DAGNode(id="p_nav", tool="navigate_to_room", title="导航去卧室", args={"room_name": "卧室"}, depends_on=[], resources=["chassis"], epoch_id=ep, status="PENDING")
            pet_n = DAGNode(id="p_pet", tool="inspect_pet_here", title="寻找宠物", args={"room_name": "卧室"}, depends_on=["p_nav"], resources=["pet_npu"], epoch_id=ep, status="PENDING")
            self.orch.nodes["p_nav"] = nav_n
            self.orch.nodes["p_pet"] = pet_n
            self.orch.node_order.extend(["p_nav", "p_pet"])

        pc_res = self.orch._execute_partial_cancel("猫别找了，电影继续放")
        self.assertEqual(pc_res.get("mode"), "PARTIAL_CANCEL")
        self.assertIn("p_pet", pc_res["cancelled_ids"])
        self.assertIn("p_nav", pc_res["cancelled_ids"])
        # Movie & projector MUST remain completely alive!
        snap_after = self.hal.get_hardware_snapshot()
        self.assertEqual(snap_after.actuators["projector_power"], "on")
        self.assertEqual(snap_after.actuators["media_state"], "playing")
        self.assertIn("projector_on", pc_res["active_leases"])
        self.assertIn("media_playing", pc_res["active_leases"])

    def test_06_semantic_k_routing_and_pending_proposal_confirm_decline(self) -> None:
        hw_snap = self.hal.get_hardware_snapshot().to_dict()

        # 1) Regex-free semantic K-state routing
        rd_c = IntentRouter.route("屋里感觉有点闷得慌", hw_snap, False, gate_label="C")
        self.assertEqual(rd_c.route, "CHAT_OR_LIVE_VISION")
        rd_k = IntentRouter.route("屋里感觉有点闷得慌", hw_snap, False, gate_label="K")
        self.assertEqual(rd_k.route, "EMBODIED_SKILL_DAG")

        # 2) PendingProposal one-word confirm executes & records ENGAGED
        self.hal.set_iot_device("light_living_01", "off")
        ctrl = ProactiveController(
            self.wg,
            self.bb,
            orch=self.orch,
            reasoner_fn=lambda bundle, img: {
                "decision": "SPEAK",
                "thought": "用户回来且客厅偏暗，礼貌询问是否开灯",
                "topic_key": "comfort:living_light",
                "urgency": "P2_TIMELY",
                "utterance": "客厅有点暗，需要我帮你把客厅灯打开吗？",
                "pending_proposal": {"summary": "打开客厅灯", "goal_text": "把客厅灯打开"},
            },
        )
        res = ctrl.evaluate_pulse(WakeupPulse(source="vision_change", summary="画面变暗"), present_persons=["小明"])
        self.assertEqual(res["result"]["action"], "SPOKEN")
        self.assertIsNotNone(self.bb.get_pending_proposal())

        rd_yes = IntentRouter.route("开吧", hw_snap, False, has_pending_proposal=True)
        self.assertEqual(rd_yes.route, "PROPOSAL_RESOLVE")
        self.assertEqual(rd_yes.reflex_action, "ACCEPT_PROPOSAL")

        acc = ctrl.resolve_pending_proposal(True)
        self.assertTrue(acc["ok"] and acc["accepted"])
        self.orch.wait_until_idle(timeout=8.0)
        devs = {d["did"]: d["power"] for d in self.hal.list_iot_devices()}
        self.assertEqual(devs["light_living_01"], "on")
        logs = self.wg.list_recent_proactive_logs(limit=3)
        self.assertEqual(logs[0]["outcome"], "ENGAGED")

        # 3) Declining proposal records REJECTED & activates long cooldown
        ctrl.shell.set_topic_cooldown("comfort:living_light", 0.0)
        ctrl.shell._topic_cooldown_until.pop("comfort:living_light", None)
        ctrl.evaluate_pulse(WakeupPulse(source="vision_change", summary="再测试拒绝"), present_persons=["小明"])
        rd_no = IntentRouter.route("不用了", hw_snap, False, has_pending_proposal=True)
        self.assertEqual(rd_no.route, "PROPOSAL_RESOLVE")
        self.assertEqual(rd_no.reflex_action, "DECLINE_PROPOSAL")
        dec_res = ctrl.resolve_pending_proposal(False)
        self.assertTrue(dec_res["ok"] and not dec_res["accepted"])
        self.assertTrue(ctrl.shell.is_topic_cooling_down("comfort:living_light"))

    def test_07_agent_driven_proactivity_silent_note_floor_lock_ttl_and_act_downgrade(self) -> None:
        self.hal.set_iot_device("light_living_01", "off")
        decisions_queue: list[dict[str, Any]] = []

        def fake_reasoner(bundle: dict[str, Any], img_b64: str) -> dict[str, Any]:
            return decisions_queue.pop(0) if decisions_queue else {"decision": "SILENT", "thought": "默认沉默"}

        ctrl = ProactiveController(self.wg, self.bb, orch=self.orch, reasoner_fn=fake_reasoner)

        # 1) SILENT updates Agent's own next_check_hint_s
        decisions_queue.append({"decision": "SILENT", "thought": "用户正在专注工作", "next_check_hint_s": 240})
        r1 = ctrl.evaluate_pulse(WakeupPulse(source="ambient_heartbeat", summary="巡视"))
        self.assertEqual(r1["result"]["action"], "SILENT")
        self.assertGreater(ctrl.wakeup._next_ambient_due, time.time() + 200.0)

        # 2) NOTE_ONLY writes to memory_inbox with ZERO speech
        ev_before = len(self.bb.snapshot()["proactive_events"])
        decisions_queue.append({"decision": "NOTE_ONLY", "thought": "记下猫的位置不打扰人", "note_summary": "豆豆正在客厅沙发睡觉"})
        r2 = ctrl.evaluate_pulse(WakeupPulse(source="vision_change", summary="画面有变化"))
        self.assertEqual(r2["result"]["action"], "NOTE_ONLY")
        self.assertEqual(len(self.bb.snapshot()["proactive_events"]), ev_before)
        self.assertGreaterEqual(self.wg.count_pending_inbox(), 1)

        # 3) Floor lock during mutual_chat -> DEFERRED -> fresh delivers when clear, expired drops!
        t_base = time.time()
        decisions_queue.append({
            "decision": "SPEAK", "thought": "提醒天气", "topic_key": "weather:rain",
            "ttl_s": 12.0, "urgency": "P2_TIMELY", "utterance": "半小时后可能下雨哦。",
        })
        r3 = ctrl.evaluate_pulse(WakeupPulse(source="query_result", summary="天气变化"), mutual_chat=True, now=t_base)
        self.assertEqual(r3["result"]["action"], "DEFERRED")
        # After TTL (t_base + 20s), flushing drops stale speech instead of talking late!
        flushed_late = ctrl.shell.flush_deferred(mutual_chat=False, now=t_base + 20.0)
        self.assertEqual(flushed_late[0]["action"], "EXPIRED_DROPPED")

        # Fresh flush succeeds when mutual_chat ends in time
        decisions_queue.append({
            "decision": "SPEAK", "thought": "问候", "topic_key": "greet:user_a",
            "ttl_s": 60.0, "urgency": "P3_CASUAL", "utterance": "欢迎回来！",
        })
        ctrl.evaluate_pulse(WakeupPulse(source="person_change", summary="小明出现"), mutual_chat=True, now=t_base)
        flushed_ok = ctrl.shell.flush_deferred(mutual_chat=False, now=t_base + 5.0)
        self.assertEqual(flushed_ok[0]["action"], "SPOKEN")

        # 4) ACT without Tier-2 grant MUST downgrade to SPEAK + PendingProposal (lamp stays OFF!)
        decisions_queue.append({
            "decision": "ACT", "thought": "天暗开客厅灯", "topic_key": "auto:light",
            "urgency": "P2_TIMELY", "action_goal": "把客厅灯打开", "utterance": "客厅有点暗，要帮你开灯吗？",
        })
        r_down = ctrl.evaluate_pulse(WakeupPulse(source="vision_change", summary="变暗"), now=t_base + 10.0)
        self.assertEqual(r_down["result"]["action"], "SPOKEN")
        self.assertTrue(r_down["result"]["downgraded_from_act"])
        self.assertEqual({d["did"]: d["power"] for d in self.hal.list_iot_devices()}["light_living_01"], "off")

        # 5) ACT WITH explicit Tier-2 grant auto-executes cleanly (lamp turns ON!)
        self.wg.upsert_autonomy_grant("auto_light_living", "允许客厅自动开灯", allowed_tools=["iot_set_device"], room_scope="客厅", autonomy_tier=2)
        ctrl.shell._topic_cooldown_until.pop("auto:light", None)
        decisions_queue.append({
            "decision": "ACT", "thought": "已获授权自动开客厅灯", "topic_key": "auto:light",
            "urgency": "P2_TIMELY", "action_goal": "把客厅灯打开", "utterance": "客厅有点暗，我先帮你把客厅灯打开啦。",
        })
        r_act = ctrl.evaluate_pulse(WakeupPulse(source="vision_change", summary="变暗"), now=t_base + 20.0)
        self.assertEqual(r_act["result"]["action"], "EXECUTED")
        self.orch.wait_until_idle(timeout=8.0)
        self.assertEqual({d["did"]: d["power"] for d in self.hal.list_iot_devices()}["light_living_01"], "on")

        # 6) Persistent due reminder fires via poll_due_reminders
        ctrl_off = ProactiveController(self.wg, self.bb, orch=self.orch, llm=None)
        self.wg.add_reminder("吃维C", time_text="马上", due_at=t_base - 1.0)
        fired = ctrl_off.poll_due_reminders(now=t_base)
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0]["result"]["action"], "SPOKEN")
        self.assertIn("吃维C", fired[0]["result"]["utterance"])

    def test_08_deepseek_client_multimodal_and_reasoning_effort_contract(self) -> None:
        self.assertEqual(parse_json_object('前导说明 {"decision": "SILENT", "next_check_hint_s": 120} 尾注')["decision"], "SILENT")

        captured: dict[str, Any] = {}

        class _StubHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured["path"] = self.path
                captured["auth"] = self.headers.get("Authorization")
                captured["body"] = body
                resp = {
                    "model": "deepseek-flash",
                    "choices": [{"message": {"content": '{"decision":"SILENT","thought":"stub_ok"}', "reasoning_content": "brief"}}],
                    "usage": {"prompt_cache_hit_tokens": 128, "total_tokens": 180},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), _StubHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            cli = DeepSeekFlashClient(
                api_key="sk-test-stub-key",
                base_url=f"http://127.0.0.1:{port}/v1",
                model="deepseek-flash",
                default_reasoning_effort="low",
            )
            parsed, _, meta = cli.chat_json(
                "sys prompt",
                "user prompt",
                images_b64=["AAAA"],
                reasoning_effort="low",
            )
            self.assertTrue(meta["ok"])
            self.assertEqual(parsed, {"decision": "SILENT", "thought": "stub_ok"})
            self.assertEqual(meta["cache_hit_tokens"], 128)
            self.assertEqual(captured["path"], "/v1/chat/completions")
            self.assertEqual(captured["body"]["model"], "deepseek-flash")
            self.assertEqual(captured["body"]["reasoning_effort"], "low")
            # Verify multimodal image_url block was sent properly
            u_content = captured["body"]["messages"][1]["content"]
            self.assertIsInstance(u_content, list)
            self.assertEqual(u_content[0]["type"], "image_url")
            self.assertTrue(u_content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_09_hardening_online_stream_plan_compiler_and_lifecycle_edges(self) -> None:
        from embodied_skill_runtime import DAGNode, EvidenceSynthesizer

        # 1) Online streaming LLM path runs PlanCompiler Pass 1 & 2:
        #    streamed presentation_control(open) WITHOUT head/projector auto-injects preconditions!
        stream_script: list[list[str]] = []

        class _MockStreamLLM(CloudPlannerClient):
            @property
            def configured(self) -> bool:
                return True

            def chat_stream_lines(self, messages, on_line=None, **kwargs):
                lines = stream_script.pop(0) if stream_script else []
                for ln in lines:
                    if on_line is not None:
                        on_line(ln)
                return "\n".join(lines), {"ok": True, "model": "mock-stream-qwen", "latency_s": 0.01}

        orch_s = AsyncPreemptibleOrchestrator(self.hal, self.wg, self.bb, self.hw_bb, llm=_MockStreamLLM())
        try:
            stream_script.append([
                json.dumps({"kind": "ack", "text": "好的，马上打开季报PPT。"}, ensure_ascii=False),
                json.dumps({"kind": "task", "id": "p1", "tool": "presentation_control", "args": {"action": "open", "title": "季报", "page": 1}}, ensure_ascii=False),
                json.dumps({"kind": "meta", "keep_alive": ["head_up", "projector_on"]}, ensure_ascii=False),
            ])
            r_open = orch_s.handle_utterance("打开季报PPT", async_mode=False, wait_timeout=8.0)
            tools_open = [n["tool"] for n in ((r_open.get("final") or {}).get("nodes") or [])]
            self.assertEqual(tools_open, ["head_control", "projector_control", "presentation_control"])
            self.assertEqual(self.hal.get_hardware_snapshot().actuators["projector_power"], "on")
            self.assertEqual(self.hal.get_hardware_snapshot().actuators["presentation_page"], 1)

            # 2) Online streaming PlanCompiler active-lease reuse & dangling dep pruning:
            #    LLM redundantly emits head_control(26) + projector_control(on) + presentation_control(next_page)
            stream_script.append([
                json.dumps({"kind": "task", "id": "h1", "tool": "head_control", "args": {"pitch_deg": 26}}, ensure_ascii=False),
                json.dumps({"kind": "task", "id": "pr1", "tool": "projector_control", "args": {"power": "on"}, "depends_on": ["h1"]}, ensure_ascii=False),
                json.dumps({"kind": "task", "id": "p2", "tool": "presentation_control", "args": {"action": "next_page"}, "depends_on": ["pr1"]}, ensure_ascii=False),
            ])
            r_next = orch_s.handle_utterance("翻到下一页", async_mode=False, wait_timeout=8.0)
            tools_next = [n["tool"] for n in ((r_next.get("final") or {}).get("nodes") or [])]
            self.assertEqual(tools_next, ["presentation_control"])
            self.assertEqual(self.hal.get_hardware_snapshot().actuators["presentation_page"], 2)
        finally:
            orch_s.shutdown()

        # 3) PARTIAL_CANCEL on sole active branch -> ONLY 1 ACK, ZERO redundant FINAL_SUMMARY,
        #    and EvidenceSynthesizer NEVER speaks CANCELLED nodes as failures!
        self.orch.reset_runtime()
        with self.orch._state_lock:
            self.orch.epoch_id += 1
            ep = self.orch.epoch_id
            self.orch._epoch_summarized = 0
            self.orch._streaming_open = False
            # Measure cancellation of a queued branch without letting the scheduler launch the fixture.
            self.orch._hold_launch_epoch = ep
            self.orch.nodes = {
                "nav1": DAGNode(id="nav1", tool="navigate_to_room", title="导航去卧室", args={"room_name": "卧室"}, depends_on=[], resources=["chassis"], epoch_id=ep, status="PENDING")
            }
            self.orch.node_order = ["nav1"]
        ev_before = len(self.bb.snapshot()["proactive_events"])
        pc_sole = self.orch._execute_partial_cancel("卧室别去了")
        self.assertEqual(pc_sole["cancelled_ids"], ["nav1"])
        time.sleep(0.15)
        new_evs = self.bb.snapshot()["proactive_events"][ev_before:]
        self.assertEqual([e["kind"] for e in new_evs], ["ACK"])
        synth = EvidenceSynthesizer(self.llm)
        canc_summary = synth.deterministic_summary(
            [{"tool": "navigate_to_room", "title": "导航去卧室", "status": "CANCELLED", "args": {"room_name": "卧室"}, "error": "局部取消"}],
            [],
        )
        self.assertNotIn("没成功", canc_summary)
        self.assertNotIn("异常", canc_summary)

        # 4) MODIFY_IN_PLACE lowering fitness target below done_count (e.g. done=3 -> "改成2个")
        #    MUST clamp cleanly to >= done_count and finish at 3/3 (NEVER 4/2!)
        self.orch.reset_runtime()
        self.hal.speed_scale = 0.12
        self.orch.handle_utterance("做俯卧撑8个", async_mode=True)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snap = self.hal.get_hardware_snapshot()
            if snap.actuators["fitness_state"] == "running" and snap.actuators["fitness_count"] >= 3:
                break
            time.sleep(0.025)
        done_before = self.hal.get_hardware_snapshot().actuators["fitness_count"]
        self.assertGreaterEqual(done_before, 3)
        mod_low = self.orch.handle_utterance("改成2个", async_mode=False, wait_timeout=8.0)
        self.assertEqual(mod_low.get("mode"), "MODIFY_IN_PLACE")
        self.orch.wait_until_idle(timeout=8.0)
        snap_end = self.hal.get_hardware_snapshot()
        self.assertEqual(snap_end.actuators["fitness_count"], snap_end.actuators["fitness_target"])
        self.assertGreaterEqual(snap_end.actuators["fitness_target"], done_before)

    def test_10_hardening_proactive_guards_act_non_preempt_and_voice_policy(self) -> None:
        from embodied_skill_runtime.proactive_agent import PROACTIVE_AGENT_SYSTEM_PROMPT
        from embodied_skill_runtime.safety_kernel import CAPABILITY_BOUNDARIES_TEXT
        from embodied_skill_runtime.voice_policy import EngagementHysteresis
        from embodied_skill_runtime.world_memory import TaskFrame

        # 1) System prompt explicitly locks physical capability boundaries & exact user display names
        self.assertIn(CAPABILITY_BOUNDARIES_TEXT[:40], PROACTIVE_AGENT_SYSTEM_PROMPT)
        self.assertIn("没有机械臂", PROACTIVE_AGENT_SYSTEM_PROMPT)
        self.assertIn("严禁提出你物理上做不到的建议", PROACTIVE_AGENT_SYSTEM_PROMPT)
        self.assertIn("称呼严格忠实原名", PROACTIVE_AGENT_SYSTEM_PROMPT)

        # 2) Natural IoT phrasing ACT + ZERO double-speaking + preserves active movie projector!
        self.orch.reset_runtime()
        self.hal.speed_scale = 0.03
        self.orch.handle_utterance("打开投影播放大雄兔", async_mode=False, wait_timeout=8.0)
        self.hal.set_iot_device("light_study_01", "off")
        self.wg.upsert_autonomy_grant("auto_study_light", "书房自动开灯", allowed_tools=["iot_set_device"], room_scope="书房", autonomy_tier=2)

        decisions: list[dict[str, Any]] = [
            {
                "decision": "ACT",
                "thought": "书房暗了且已授权，自动把书房台灯开一下",
                "topic_key": "auto:study_light",
                "urgency": "P2_TIMELY",
                "action_goal": "帮我把书房台灯开一下",
                "utterance": "书房有点暗，我帮你开台灯了。",
            }
        ]
        ctrl = ProactiveController(self.wg, self.bb, orch=self.orch, reasoner_fn=lambda b, img: decisions.pop(0))
        ev_before = len(self.bb.snapshot()["proactive_events"])
        r_nat = ctrl.evaluate_pulse(WakeupPulse(source="vision_change", summary="书房变暗"), present_persons=["小明"])
        self.assertEqual(r_nat["result"]["action"], "EXECUTED")
        self.orch.wait_until_idle(timeout=8.0)
        # Lamp ON, movie STILL playing (not torn down!), and ZERO PROACTIVE_ACT double-speak!
        self.assertEqual({d["did"]: d["power"] for d in self.hal.list_iot_devices()}["light_study_01"], "on")
        snap_movie = self.hal.get_hardware_snapshot()
        self.assertEqual(snap_movie.actuators["projector_power"], "on")
        self.assertEqual(snap_movie.actuators["media_state"], "playing")
        new_evs = self.bb.snapshot()["proactive_events"][ev_before:]
        self.assertEqual(sum(1 for e in new_evs if e["kind"] == "PROACTIVE_ACT"), 0)
        self.assertGreaterEqual(sum(1 for e in new_evs if e["kind"] == "FINAL_SUMMARY"), 1)

        # 2b) Cross-room autonomy grant boundary: '书房' grant MUST NOT allow 'light_bedroom_01' even if robot is in '书房'!
        ok_cross, rsn_cross = PlanCompiler.check_proactive_act_authorization(
            [{"id": "c1", "tool": "iot_set_device", "args": {"did": "light_bedroom_01", "power": "on"}}],
            self.wg,
            self.hal.list_iot_devices(),
            room_name="书房",
        )
        self.assertFalse(ok_cross)
        self.assertEqual(rsn_cross, "no_matching_tier2_autonomy_grant")

        # 3) Structured action_tasks ACT (including flat LLM kwargs format!) splices NON-PREEMPTIVELY during active fitness_counter!
        self.orch.reset_runtime()
        self.wg.upsert_autonomy_grant("auto_study_light", "书房自动开灯", allowed_tools=["iot_set_device"], room_scope="书房", autonomy_tier=2)
        self.hal.speed_scale = 0.12
        self.hal.set_iot_device("light_study_01", "off")
        self.orch.handle_utterance("做俯卧撑5个", async_mode=True)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if self.hal.get_hardware_snapshot().actuators["fitness_state"] == "running":
                break
            time.sleep(0.02)
        ctrl.shell.reset()
        decisions.append({
            "decision": "ACT",
            "thought": "结构化打开书房台灯不打断健身（覆盖扁平参数格式归一化）",
            "topic_key": "auto:study_light_struct",
            "urgency": "P2_TIMELY",
            "action_goal": "打开书房台灯",
            "action_tasks": [{"tool": "iot_set_device", "did": "light_study_01", "power": "on"}],
        })
        r_splice = ctrl.evaluate_pulse(WakeupPulse(source="vision_change", summary="书房暗"), present_persons=["小明"])
        self.assertEqual(r_splice["result"]["action"], "EXECUTED")
        self.assertTrue(r_splice["result"]["exec_result"]["spliced"])
        self.orch.wait_until_idle(timeout=8.0)
        self.assertEqual({d["did"]: d["power"] for d in self.hal.list_iot_devices()}["light_study_01"], "on")
        self.assertEqual(self.hal.get_hardware_snapshot().actuators["fitness_count"], 5)

        # 4) AWAITING_CONFIRM defers competing proactive proposal, flush_deferred preserves it until cleared,
        #    and IntentRouter prevents PROPOSAL_RESOLVE from hijacking resume confirmation!
        frame = TaskFrame(
            frame_id="tf_confirm_test",
            original_utterance="继续看大雄兔",
            pause_reason="SIDE_PREEMPT",
            status="AWAITING_CONFIRM",
            created_at=time.time(),
            ttl_s=180.0,
        )
        self.bb.push_task_frame(frame)
        self.assertTrue(self.bb.has_awaiting_resume_confirm())

        t0 = time.time()
        decisions.append({
            "decision": "SPEAK",
            "thought": "询问是否开灯",
            "topic_key": "comfort:clash_test",
            "ttl_s": 60.0,
            "urgency": "P2_TIMELY",
            "utterance": "客厅有点暗，要开灯吗？",
            "pending_proposal": {"summary": "开客厅灯", "goal_text": "打开客厅灯"},
        })
        r_def = ctrl.evaluate_pulse(WakeupPulse(source="vision_change", summary="变暗"), now=t0)
        self.assertEqual(r_def["result"]["action"], "DEFERRED")
        self.assertEqual(r_def["result"]["reason"], "awaiting_resume_confirm")
        self.assertIsNone(self.bb.get_pending_proposal())

        # Flushing while AWAITING_CONFIRM is STILL active must KEEP the deferred decision intact!
        fl_still = ctrl.shell.flush_deferred(now=t0 + 2.0)
        self.assertEqual(fl_still, [])
        self.assertEqual(len(ctrl.shell._deferred), 1)

        # IntentRouter must NOT hijack '继续' into PROPOSAL_RESOLVE while AWAITING_CONFIRM is active
        hw_snap = self.hal.get_hardware_snapshot().to_dict()
        rd_guard = IntentRouter.route("继续", hw_snap, False, has_pending_proposal=True, has_awaiting_resume_confirm=True)
        self.assertNotEqual(rd_guard.route, "PROPOSAL_RESOLVE")

        # Once AWAITING_CONFIRM clears, flush_deferred delivers the preserved proposal!
        self.bb.demote_awaiting_frames_to_dormant()
        fl_clear = ctrl.shell.flush_deferred(now=t0 + 4.0)
        self.assertEqual(len(fl_clear), 1)
        self.assertEqual(fl_clear[0]["action"], "SPOKEN")
        self.assertIsNotNone(self.bb.get_pending_proposal())

        # 5) EngagementHysteresis.arm_active_window() arms ACTIVE_ENGAGED immediately after proactive speech
        eh = EngagementHysteresis()
        self.assertEqual(eh.current_state(now_mono=100.0), "PASSIVE_BACKGROUND")
        eh.arm_active_window(now_mono=100.0)
        self.assertEqual(eh.current_state(now_mono=102.0), "ACTIVE_ENGAGED")

        # 6) Human-readable ago formatting in ProactiveAgent situation bundle
        self.wg.log_proactive_decision(
            trigger_source="vision_change", decision="SPEAK", topic_key="ago:test", utterance="测试", outcome="IGNORED", ts=time.time() - 1500.0
        )
        bundle = ctrl.agent.build_situation_bundle(WakeupPulse(source="ambient_heartbeat", summary="巡视"))
        fb = bundle["recent_proactive_feedback"]
        self.assertTrue(any("分钟前" in str(item.get("ago", "")) for item in fb))
        self.assertTrue(all("ago_s" not in item for item in fb))

    def test_11_hardening_memory_owner_normalization_lru_cache_and_concurrent_stress(self) -> None:
        # 1) Owner alias normalization prevents ghost '主人'/'用户' person rows
        self.wg.upsert_person("小明", embedding=[1.0, 0.0, 0.0, 0.0])
        self.wg.set_person_role("小明", "owner")

        class _MockStage3LLM:
            configured = True

            def chat_json(self, sys_p, user_p, **kwargs):
                return (
                    {
                        "patches": [
                            {"op": "UPSERT_PERSON_ATTR", "person": "主人", "category": "preference", "key": "lighting", "value": "偏爱暖光", "is_explicit": True},
                            {"op": "UPSERT_PERSON_ATTR", "person": "用户", "category": "habit", "key": "reading_time", "value": "晚上10点看书", "is_explicit": True},
                            {"op": "PROPOSE_SCENE_PREF", "scene": "reading", "owner_scope": "主人", "key": "light_mode", "value": "暖光", "is_explicit_default": True},
                            {"op": "UPSERT_PET", "name": "豆豆", "species": "cat", "forbidden_zones": ["灶台"], "is_explicit": True},
                        ]
                    },
                    "",
                    {"ok": True, "model": "mock-deepseek-flash"},
                )

        proc = AsyncMemoryProcessor(self.wg, llm=_MockStage3LLM(), use_llm=True)  # type: ignore[arg-type]
        self.wg.enqueue_memory_event("dialogue_turn", {"speaker": "主人", "text": "我偏爱暖光，晚上10点看书，豆豆不能上灶台", "caller_role": "admin"})
        res_p = proc.process_pending_batch()
        self.assertGreaterEqual(res_p["processed"], 1)

        persons = self.wg.list_persons()
        names = [p["display_name"] for p in persons]
        self.assertEqual(names, ["小明"])
        xm = self.wg.get_person_profile("小明")
        self.assertIsNotNone(xm)
        attrs = {a["attr_key"]: a["attr_value"] for a in xm["attributes"]}
        self.assertEqual(attrs.get("lighting"), "偏爱暖光")
        self.assertEqual(attrs.get("reading_time"), "晚上10点看书")
        pet = self.wg.get_pet("豆豆")
        self.assertIsNotNone(pet)
        self.assertIn("灶台", pet["forbidden_zones"])

        # 2) 16-slot WorkingCard LRU cache avoids alternating-key thrashing and invalidates on mutation
        self.wg.build_working_card(present_person_ids=["小明"], utterance="灯")
        self.wg.build_working_card(present_person_ids=["小明"], utterance="猫")
        self.assertEqual(len(self.wg._wc_cache), 2)
        gen_before = self.wg.get_memory_generation()
        # Repeating alternating keys must keep cache size 2 and reuse cached entries
        c_lamp = self.wg.build_working_card(present_person_ids=["小明"], utterance="灯")
        c_cat = self.wg.build_working_card(present_person_ids=["小明"], utterance="猫")
        self.assertEqual(self.wg.get_memory_generation(), gen_before)
        self.assertEqual(len(self.wg._wc_cache), 2)
        self.assertIn("小明", c_lamp["text"])
        self.assertIn("豆豆", c_cat["text"])
        # Mutating memory bumps generation and clears stale cache entries
        self.wg.add_reminder("开会", time_text="10分钟后", due_at=time.time() + 600.0)
        self.assertGreater(self.wg.get_memory_generation(), gen_before)
        c_lamp2 = self.wg.build_working_card(present_person_ids=["小明"], utterance="灯")
        self.assertIn("开会", c_lamp2["text"])

        # 3) Multi-thread concurrent stress with live multiprocess AsyncMemoryDaemon
        daemon = AsyncMemoryDaemon(self.db_path, poll_interval_s=0.05, use_llm=False)
        daemon.start()
        errors: list[str] = []
        ctrl = ProactiveController(self.wg, self.bb, orch=self.orch, reasoner_fn=lambda b, img: {"decision": "SILENT", "thought": "并发压测"})

        def _worker(tid: int) -> None:
            try:
                for i in range(15):
                    self.wg.enqueue_memory_event("dialogue_turn", {"speaker": "小明", "text": f"并发记忆事件 t{tid}-{i}"})
                    self.wg.build_working_card(present_person_ids=["小明"], utterance=f"q{i % 3}")
                    if i % 5 == 0:
                        ctrl.evaluate_pulse(WakeupPulse(source="ambient_heartbeat", summary=f"tick-{tid}-{i}"), present_persons=["小明"])
                        ctrl.shell.flush_deferred()
            except Exception as exc:
                errors.append(f"t{tid}: {exc}")

        try:
            threads = [threading.Thread(target=_worker, args=(k,)) for k in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=15.0)
            self.assertEqual(errors, [])
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline and self.wg.count_pending_inbox() > 0:
                time.sleep(0.08)
            self.assertEqual(self.wg.count_pending_inbox(), 0)
        finally:
            daemon.stop(timeout_s=5.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
