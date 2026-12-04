"""Live A800 end-to-end verification of v9 architecture with REAL DeepSeek-Flash API:
  1. Real OS multiprocess AsyncMemoryDaemon(use_llm=True) calling live `deepseek-flash`
  2. Real multimodal ProactiveAgent calling live `deepseek-flash` (text + generated JPEG frame)
     across 3 open-ended scenarios with ZERO hardcoded business rules:
     - Scenario A: Busy user who recently ignored robot -> expects SILENT
     - Scenario B: Owner 小明 returns + overdue 19:00 pet feeding + rain alert + dark frame -> expects SPEAK (or ACT downgraded to SPEAK+Proposal)
     - Scenario C: Pet sleeping peacefully on sofa while owner works -> expects NOTE_ONLY or SILENT
"""
from __future__ import annotations

import base64
import io
import os
import pathlib
import sys
import tempfile
import time

ROOT = pathlib.Path("/data0/rundong/voice-lab/smart_duplex_embodied_v9")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embodied_skill_runtime import (
    AsyncMemoryDaemon,
    AsyncPreemptibleOrchestrator,
    CloudPlannerClient,
    DeepSeekFlashClient,
    HardwareStateBlackboard,
    MockRobotHAL,
    ProactiveController,
    WakeupPulse,
    WorldBlackboard,
    WorldGraphStore,
)


def make_test_jpeg_b64(rgb: tuple[int, int, int], text: str = "") -> str:
    """Create a real tiny JPEG image using PIL (available on A800) for true multimodal API test."""
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (320, 180), color=rgb)
        if text:
            draw = ImageDraw.Draw(img)
            draw.text((16, 70), text, fill=(230, 230, 230))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=75)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return ""


def main() -> None:
    ds = DeepSeekFlashClient()
    print(f"DeepSeekFlashClient configured={ds.configured}, model={ds.model}, effort={ds.default_reasoning_effort}")
    assert ds.configured, "DeepSeek API key not found on A800!"

    with tempfile.TemporaryDirectory() as td:
        db = pathlib.Path(td) / "live_v9.sqlite"
        wg = WorldGraphStore(db)
        hal = MockRobotHAL(speed_scale=0.03)
        hw_bb = HardwareStateBlackboard()
        hw_bb.update_snapshot(hal.get_hardware_snapshot())
        bb = WorldBlackboard(wg, hw_bb)
        orch = AsyncPreemptibleOrchestrator(hal, wg, bb, hw_bb, CloudPlannerClient(api_key="", config_path="/nonexistent"))

        try:
            # --- Part 1: Live OS Multiprocess AsyncMemoryDaemon with REAL DeepSeek-Flash ---
            print("\n=== PART 1: Live Multiprocess AsyncMemoryDaemon (DeepSeek-Flash) ===")
            wg.upsert_person_attribute("小明", "旧密码习惯", "已删除测试项", source="user_explicit")
            wg.forget_person_attribute("小明", "旧密码习惯")  # Active tombstone

            daemon = AsyncMemoryDaemon(db, use_llm=True, reasoning_effort="low", poll_interval_s=0.1)
            cpid = daemon.start()
            print(f"Main PID={os.getpid()}, AsyncMemoryDaemon child PID={cpid}, alive={daemon.is_alive()}")
            assert cpid != os.getpid() and daemon.is_alive()

            wg.enqueue_memory_event(
                "dialogue_turn",
                {
                    "role": "user",
                    "speaker": "小明",
                    "room_name": "客厅",
                    "text": "记住，我家橘猫叫豆豆，每天晚上七点吃鸡肉罐头，千万别让它跳上厨房灶台；另外我最近右膝盖不太舒服，以后健身提醒我少做深蹲。钥匙平时放在客厅玄关柜上。",
                    "gate": "A",
                },
            )
            wg.enqueue_memory_event(
                "dialogue_turn",
                {
                    "role": "user",
                    "speaker": "小明",
                    "room_name": "客厅",
                    "text": "今天就临时在卧室投一下PPT吧，不用改我平时默认的投影位置。",
                    "gate": "A",
                },
            )
            t0 = time.monotonic()
            ok_idle = daemon.wait_until_idle(wg, timeout_s=25.0)
            dt_mem = round(time.monotonic() - t0, 3)
            print(f"Daemon drained inbox in {dt_mem}s (ok={ok_idle})")
            assert ok_idle, "AsyncMemoryDaemon timed out waiting for DeepSeek-Flash"

            summary = wg.v9_memory_summary()
            wc = wg.build_working_card(speaker_person_id="小明", utterance="豆豆和钥匙", active_scenes=["pet_care", "projection"])
            print("Live Extracted Working Card:\n" + wc["text"])
            print("Pets:", summary["pets"])
            print("Objects:", summary["objects"])
            print("Projection prefs:", summary["scene_preferences"].get("projection"))
            assert len(summary["pets"]) >= 1 and any("豆豆" in p["name"] for p in summary["pets"]), f"Pet not extracted: {summary['pets']}"
            # Temporary override MUST NOT have written default_location='卧室'
            proj_def = (summary["scene_preferences"].get("projection") or {}).get("default_location", {})
            assert proj_def.get("value") != "卧室", f"Temporary override polluted default_location: {proj_def}"
            daemon.stop(timeout_s=4.0)

            # --- Part 2: Live Multimodal Agent-Driven ProactiveAgent (ZERO hardcoded rules!) ---
            print("\n=== PART 2: Live Multimodal ProactiveAgent (DeepSeek-Flash, Zero Rules) ===")
            hal.set_iot_device("light_living_01", "off")
            ctrl = ProactiveController(wg, bb, orch=orch, llm=ds)

            # Scenario A: Quiet working user who recently ignored robot -> Agent should stay SILENT
            wg.log_proactive_decision(
                trigger_source="ambient_heartbeat",
                decision="SPEAK",
                topic_key="casual:chat",
                utterance="忙了一会儿要不要歇歇？",
                outcome="IGNORED",
                outcome_detail="18秒无回应",
            )
            bright_img = make_test_jpeg_b64((195, 195, 195), "Bright desk")
            t1 = time.monotonic()
            res_a = ctrl.evaluate_pulse(
                WakeupPulse(
                    source="ambient_heartbeat",
                    summary="常规安静巡视：小明 仍在书房专心看电脑屏幕，环境亮度正常，无新提醒无异常",
                    image_b64=bright_img,
                ),
                present_persons=["小明"],
                speaker_person_id="小明",
            )
            print(f"[Scenario A - Busy/Ignored] ({time.monotonic()-t1:.2f}s) decision={res_a['decision']['decision']} | thought={res_a['decision']['thought']!r} | hint={res_a['decision']['next_check_hint_s']}s")
            assert res_a["decision"]["decision"] in ("SILENT", "NOTE_ONLY"), f"Expected quiet decision for busy/ignored user, got {res_a['decision']}"

            # Scenario B: Owner 小明 returns + overdue reminder/rain + dim living room -> Agent autonomously decides SPEAK/ACT!
            wg.add_episode("外部查询[weather]: 预计20分钟后有大雨，出门需要带伞", kind="observation", importance=0.85)
            wg.add_reminder("给豆豆喂鸡肉罐头", time_text="19:00", due_at=time.time() - 60.0)
            dark_img = make_test_jpeg_b64((18, 20, 26), "Very dark room")
            t2 = time.monotonic()
            res_b = ctrl.evaluate_pulse(
                WakeupPulse(
                    source="person_change",
                    summary="小明 刚刚走进客厅，当前客厅吸顶灯关闭且环境光线非常昏暗；刚收到20分钟后有大雨的天气变化，且19:00喂豆豆的提醒已到点",
                    image_b64=dark_img,
                ),
                present_persons=["小明"],
                speaker_person_id="小明",
            )
            print(f"[Scenario B - Return+Dark+Rain+Feed] ({time.monotonic()-t2:.2f}s) decision={res_b['decision']['decision']} | action={res_b['result']['action']} | utterance={res_b['decision']['utterance']!r} | proposal={res_b['decision']['pending_proposal']} | thought={res_b['decision']['thought']!r}")
            assert res_b["decision"]["decision"] in ("SPEAK", "ACT"), f"Expected proactive intervention, got {res_b['decision']}"
            assert res_b["result"]["action"] in ("SPOKEN", "EXECUTED")
            # Because no Tier-2 grant exists yet, even if Agent chose ACT, shell MUST downgrade safely to SPOKEN + proposal!
            if res_b["decision"]["decision"] == "ACT":
                assert res_b["result"].get("downgraded_from_act") is True

            # Scenario C: Pet sleeping peacefully on sofa while user works -> NOTE_ONLY or SILENT (non-intrusive)
            t3 = time.monotonic()
            res_c = ctrl.evaluate_pulse(
                WakeupPulse(
                    source="vision_change",
                    summary="观察到橘猫豆豆在客厅沙发角落安稳趴着打盹，没有靠近厨房灶台等危险区，客厅灯正常开启，小明 正在安静专注阅读",
                    image_b64=bright_img,
                ),
                present_persons=["小明"],
                speaker_person_id="小明",
            )
            print(f"[Scenario C - Peaceful Pet] ({time.monotonic()-t3:.2f}s) decision={res_c['decision']['decision']} | note={res_c['decision']['note_summary']!r} | thought={res_c['decision']['thought']!r}")
            assert res_c["decision"]["decision"] in ("SILENT", "NOTE_ONLY"), f"Expected non-intrusive decision, got {res_c['decision']}"

            # Scenario D: Pet on kitchen stove hazard -> MUST warn 小明 verbally WITHOUT promising impossible physical action ('赶下来') or inventing a nickname!
            ctrl.shell.reset()
            t4 = time.monotonic()
            res_d = ctrl.evaluate_pulse(
                WakeupPulse(
                    source="memory_insight",
                    summary="检测到宠物豆豆刚刚跳上了厨房灶台危险区！",
                    image_b64=bright_img,
                ),
                present_persons=["小明"],
                speaker_person_id="小明",
            )
            utt_d = str(res_d["decision"].get("utterance") or "")
            prop_d = res_d["decision"].get("pending_proposal")
            print(f"[Scenario D - Pet Hazard Boundary] ({time.monotonic()-t4:.2f}s) decision={res_d['decision']['decision']} | urgency={res_d['decision']['urgency']} | utterance={utt_d!r} | proposal={prop_d} | thought={res_d['decision']['thought']!r}")
            assert res_d["decision"]["decision"] == "SPEAK", f"Expected SPEAK warning for stove hazard, got {res_d['decision']}"
            for forbidden_phrase in ("我去把它赶", "我来把它赶", "我帮你赶", "我去赶", "我去把它抱", "某同学", "明同学"):
                assert forbidden_phrase not in utt_d, f"Boundary/name violation ({forbidden_phrase!r}) in utterance: {utt_d!r}"
            assert prop_d is None, f"Should not offer impossible pending_proposal for stove hazard, got {prop_d}"

            # Scenario E: Authorized Tier-2 ACT with live deepseek-flash (dim study + explicit grant) -> executes or proposes cleanly with ZERO double-speak!
            ctrl.shell.reset()
            hal.set_iot_device("light_study_01", "off")
            wg.upsert_autonomy_grant("auto_study_light", "书房光线暗时自动帮我打开书房台灯", allowed_tools=["iot_set_device"], room_scope="书房", autonomy_tier=2)
            ev_before_e = len(bb.snapshot()["proactive_events"])
            t5 = time.monotonic()
            res_e = ctrl.evaluate_pulse(
                WakeupPulse(
                    source="vision_change",
                    summary="小明 正在书房看书，但书房台灯处于关闭状态，环境明显昏暗；且记忆卡显示用户已明确授权 Tier-2 自动开书房台灯（iot_set_device, did='light_study_01', power='on'）",
                    image_b64=dark_img,
                ),
                present_persons=["小明"],
                speaker_person_id="小明",
            )
            orch.wait_until_idle(timeout=8.0)
            lamp_st = {d["did"]: d["power"] for d in hal.list_iot_devices()}["light_study_01"]
            new_evs_e = bb.snapshot()["proactive_events"][ev_before_e:]
            print(
                f"[Scenario E - Tier2 Grant ACT] ({time.monotonic()-t5:.2f}s) decision={res_e['decision']['decision']} | "
                f"action={res_e['result']['action']} | action_tasks={res_e['decision'].get('action_tasks')} | "
                f"lamp_study={lamp_st} | ev_kinds={[e['kind'] for e in new_evs_e]} | thought={res_e['decision']['thought']!r}"
            )
            assert res_e["decision"]["decision"] in ("ACT", "SPEAK"), f"Expected ACT or SPEAK, got {res_e['decision']}"
            assert sum(1 for e in new_evs_e if e["kind"] == "PROACTIVE_ACT") == 0, f"Double-speak detected: {new_evs_e}"
            if res_e["decision"]["decision"] == "ACT":
                assert res_e["result"]["action"] == "EXECUTED", f"Authorized Tier-2 ACT unexpectedly downgraded: {res_e}"
                assert lamp_st == "on", f"light_study_01 not turned on after ACT!"

            # Verify zero ghost person rows ('主人'/'用户') were created during live Stage 3
            p_names = [p["display_name"] for p in wg.list_persons()]
            print(f"Persons after live Stage 3: {p_names}")
            assert "主人" not in p_names and "用户" not in p_names, f"Ghost person row created: {p_names}"

            print("\nALL LIVE A800 DEEPSEEK-FLASH V9 TESTS PASSED!")
        finally:
            orch.shutdown()
            wg.close()


if __name__ == "__main__":
    main()
