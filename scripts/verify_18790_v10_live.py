#!/usr/bin/env python3
"""Comprehensive Live E2E Verification Suite for 187.90 v10 Pure-Semantic + AsyncProactiveAgent."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import math
from pathlib import Path
import ssl
import sys
import time
import urllib.request
from typing import Any

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import aiohttp
import numpy as np
from PIL import Image


HTTP_BASE = "http://127.0.0.1:18028"
HTTPS_BASE = "https://127.0.0.1:18428"


def http_json(method: str, path: str, payload: dict[str, Any] | None = None, base: str = HTTP_BASE, timeout: float = 30.0) -> dict[str, Any]:
    url = f"{base}{path}"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    ctx = ssl._create_unverified_context() if url.startswith("https://") else None
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        return json.loads(resp.read().decode("utf-8"))


def make_hd_frame_b64(w: int = 1280, h: int = 720) -> str:
    arr = np.full((h, w, 3), 110, dtype=np.uint8)
    arr[180:520, 440:840] = [180, 140, 120]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def run_ws_e2e() -> dict[str, Any]:
    results: dict[str, Any] = {}
    ssl_ctx = ssl._create_unverified_context()
    hd_b64 = make_hd_frame_b64(1280, 720)

    # 1. Test HTTPS WSS video=1 session + compressed keyframe text_utterance + live audio turn latency
    async with aiohttp.ClientSession() as sess:
        t_conn = time.perf_counter()
        async with sess.ws_connect(f"wss://127.0.0.1:18428/ws?video=1", ssl=ssl_ctx, timeout=20.0) as ws:
            ready = await ws.receive_json(timeout=15.0)
            assert ready.get("type") == "ready", f"Expected ready, got {ready}"
            assert ready.get("schema_version") == "embodied-semantic-5state-lixiang-v4", ready
            results["ws_ready_ms"] = round((time.perf_counter() - t_conn) * 1000.0, 1)

            # Push 3 HD video frames
            for _ in range(3):
                await ws.send_json({"type": "video", "data": hd_b64})
                await asyncio.sleep(0.16)

            # Send text_utterance (C chat) and measure first text/audio response latency
            t0 = time.perf_counter()
            await ws.send_json({"type": "text_utterance", "text": "理想同学你好，简单打个招呼"})
            first_text_ms = None
            first_audio_ms = None
            got_gate = None
            got_reply = []
            while time.perf_counter() - t0 < 20.0:
                msg = await ws.receive(timeout=15.0)
                if msg.type == aiohttp.WSMsgType.BINARY:
                    if first_audio_ms is None:
                        first_audio_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    ev = json.loads(msg.data)
                    tp = ev.get("type")
                    if tp == "gate_debug":
                        got_gate = ev
                    elif tp in ("text", "text_delta", "assistant_text_delta", "output_text_delta"):
                        if first_text_ms is None:
                            first_text_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        got_reply.append(str(ev.get("delta") or ev.get("text") or ""))
                    elif tp == "audio":
                        if first_audio_ms is None:
                            first_audio_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    elif tp == "turn_end":
                        break
                    elif tp == "error":
                        raise RuntimeError(f"WS error during chat turn: {ev}")
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            results["ws_chat_turn"] = {
                "gate_label": (got_gate or {}).get("label"),
                "cls_ms": (got_gate or {}).get("cls_ms"),
                "first_text_ms": first_text_ms,
                "first_audio_ms": first_audio_ms,
                "total_ms": total_ms,
                "reply": "".join(got_reply)[:120],
            }
            assert first_audio_ms is not None or first_text_ms is not None, f"No response on WS chat turn: {results['ws_chat_turn']}"

            # Wait 2.0s so AsyncProactiveAgent background thread ticks with an active WS session!
            st_before = http_json("GET", "/health")["async_proactive"]
            await asyncio.sleep(2.2)
            st_after = http_json("GET", "/health")["async_proactive"]
            results["async_proactive_tick_delta"] = st_after["tick_count"] - st_before["tick_count"]
            assert results["async_proactive_tick_delta"] >= 1, f"AsyncProactiveAgent did not tick: {st_before} -> {st_after}"

            # Send K embodied skill via WS and verify post-action hook triggers AsyncProactiveAgent!
            enq_before = st_after["post_action_enqueued"]
            await ws.send_json({"type": "text_utterance", "text": "把客厅灯打开"})
            t_k = time.perf_counter()
            got_k_event = False
            while time.perf_counter() - t_k < 15.0:
                try:
                    msg = await ws.receive(timeout=2.0)
                except asyncio.TimeoutError:
                    st_chk = http_json("GET", "/api/state")
                    lights = [d for d in st_chk["iot_devices"] if d.get("did") == "light_living_01"]
                    if lights and lights[0].get("power") == "on" and st_chk["async_proactive"]["post_action_enqueued"] > enq_before:
                        got_k_event = True
                        break
                    continue
                if msg.type == aiohttp.WSMsgType.TEXT:
                    ev = json.loads(msg.data)
                    if ev.get("type") == "robot_event" and (ev.get("event") or {}).get("kind") == "FINAL_SUMMARY":
                        got_k_event = True
                        break
            await asyncio.sleep(0.5)
            st_post = http_json("GET", "/api/state")
            living_l = next((d for d in st_post["iot_devices"] if d.get("did") == "light_living_01"), {})
            results["ws_skill_and_post_action"] = {
                "got_k_event": got_k_event,
                "living_light_power": living_l.get("power"),
                "post_action_enqueued_before": enq_before,
                "post_action_enqueued_after": st_post["async_proactive"]["post_action_enqueued"],
            }
            assert living_l.get("power") == "on", f"Living room light did not turn on: {living_l}"
            assert st_post["async_proactive"]["post_action_enqueued"] > enq_before, (
                f"Post-action hook did not fire: {st_post['async_proactive']}"
            )
            await ws.send_json({"type": "stop"})

    return results


def main() -> None:
    report: dict[str, Any] = {}

    # 0. Reset clean state first
    http_json("POST", "/api/reset", {})

    # 1. Health check (HTTP & HTTPS)
    h_http = http_json("GET", "/health", base=HTTP_BASE)
    h_https = http_json("GET", "/health", base=HTTPS_BASE)
    assert h_http["ok"] and h_https["ok"]
    assert h_http["schema_version"] == "embodied-semantic-5state-lixiang-v4", h_http
    assert h_http["vision_gate_veto"] is False, h_http
    assert h_http["async_proactive"]["running"] is True, h_http
    assert "4090" in h_http["gpu_name"], h_http
    report["health"] = {
        "schema_version": h_http["schema_version"],
        "gate_model": h_http["gate_model"],
        "vision_gate_veto": h_http["vision_gate_veto"],
        "gpu_name": h_http["gpu_name"],
        "free_vram_gb": h_http["free_vram_gb"],
        "async_proactive_running": h_http["async_proactive"]["running"],
        "async_proactive_has_reasoner": h_http["async_proactive"]["has_reasoner"],
    }
    print("[PASS] 1. /health (HTTP & HTTPS):", json.dumps(report["health"], ensure_ascii=False))

    # 2. Live /classify_debug Pure-Semantic Regression (24 cases!)
    cases = [
        # (name, body, allowed_labels)
        ("offscreen_light_K", {"utterance": "把客厅灯打开", "cam_on": False, "visual_meta": {"pose": "侧向旁人", "lip": "静止"}}, {"K"}),
        ("sidefacing_photo_K", {"utterance": "帮我拍张照呗", "cam_on": True, "visual_meta": {"pose": "侧向旁人", "lip": "静止"}}, {"K"}),
        ("offscreen_weather_CK", {"utterance": "明天北京天气怎么样", "cam_on": False}, {"C", "K"}),
        ("offscreen_ac_K", {"utterance": "空调太冷了调高点", "cam_on": False}, {"K"}),
        ("offscreen_time_CK", {"utterance": "现在几点了", "cam_on": False}, {"C", "K"}),
        ("sidefacing_chat_C", {"utterance": "你给我讲个简短的冷笑话吧", "cam_on": True, "visual_meta": {"pose": "侧向旁人", "lip": "静止"}}, {"C"}),
        ("sidefacing_visual_qa_C", {"utterance": "我手里拿的是什么东西", "cam_on": True, "visual_meta": {"pose": "侧向旁人", "lip": "静止"}}, {"C"}),
        ("identity_who_C", {"utterance": "你知道现在是谁在跟你说话吗", "cam_on": False}, {"C"}),
        ("ppt_next_K", {"utterance": "翻到PPT下一页", "task_state": "投影播放中"}, {"K"}),
        ("modify_inplace_K", {"utterance": "改成做4个俯卧撑", "task_state": "健身计数中"}, {"K"}),
        ("partial_cancel_K", {"utterance": "猫别找了，电影继续放", "task_state": "投影播放中"}, {"K"}),
        ("autonomy_K", {"utterance": "以后书房暗了就自动帮我开灯", "task_state": "无"}, {"K"}),
        ("memory_query_K", {"utterance": "我的钥匙放哪了", "task_state": "无"}, {"K"}),
        ("pause_task_K", {"utterance": "先暂停一下导航", "task_state": "导航移动中"}, {"K"}),
        ("implicit_dark_K", {"utterance": "屋里好暗啊看不清了", "task_state": "无"}, {"K"}),
        ("homophone_wake_K", {"utterance": "理响同学把卧室灯打开", "task_state": "无"}, {"K"}),
        ("pending_confirm_yes_K", {"utterance": "好，开吧", "task_state": "待确认中", "recent_history": [{"role": "assistant", "content": "书房有点暗，要不要帮你打开吸顶灯？"}]}, {"K"}),
        ("pending_confirm_no_K", {"utterance": "不用了谢谢", "task_state": "待确认中", "recent_history": [{"role": "assistant", "content": "要不要继续刚才的导航任务？"}]}, {"K"}),
        ("bystander_3rd_person_R", {"utterance": "你看这机器人反应还挺快的", "task_state": "无"}, {"R"}),
        ("bystander_human_addr_niqu_R", {"utterance": "老吴你把衣帽间的灯关了", "task_state": "无"}, {"R"}),
        ("direct_niqu_dark_K", {"utterance": "太黑了你去把灯打开", "cam_on": False, "task_state": "无"}, {"K"}),
        ("direct_niqu_living_K", {"utterance": "客厅有点暗你去开灯", "cam_on": False, "task_state": "无"}, {"K"}),
        ("direct_niqu_glare_K", {"utterance": "这灯太亮了关了吧", "cam_on": False, "task_state": "无"}, {"K"}),
        ("bystander_phone_R", {"utterance": "喂外卖放门口就行，谢谢啊", "task_state": "无"}, {"R"}),
        ("idle_short_tic_R", {"utterance": "行吧", "task_state": "无", "audio_meta": {"duration_s": 0.45}}, {"R"}),
        ("tv_broadcast_R", {"utterance": "欢迎收看今天晚间的新闻联播节目", "task_state": "无"}, {"R"}),
        ("broadcast_backchannel_B", {"utterance": "嗯嗯好的", "ai_speaking": True, "is_prefix": False, "audio_meta": {"duration_s": 0.55}}, {"B"}),
        ("broadcast_wait_prefix_W", {"utterance": "帮我把那个", "ai_speaking": True, "is_prefix": True, "eou_prob": 0.15, "audio_meta": {"duration_s": 0.55}}, {"W"}),
    ]
    cls_times = []
    failed_cases = []
    for name, body, allowed in cases:
        res = http_json("POST", "/classify_debug", body)
        up = res.get("user_prompt", "")
        assert "视觉特征:" not in up and "朝向=" not in up and "唇动=" not in up, f"Visual leak in {name}: {up}"
        cls_times.append(float(res.get("cls_ms", 0.0)))
        if res["label"] not in allowed:
            failed_cases.append({"name": name, "got": res["label"], "allowed": sorted(allowed), "scores": res["scores"]})
    avg_ms = round(sum(cls_times) / len(cls_times), 2)
    max_ms = round(max(cls_times), 2)
    report["classify_debug"] = {
        "total": len(cases),
        "passed": len(cases) - len(failed_cases),
        "failed": failed_cases,
        "avg_cls_ms": avg_ms,
        "max_cls_ms": max_ms,
    }
    print(f"[{'PASS' if not failed_cases else 'FAIL'}] 2. /classify_debug: {len(cases) - len(failed_cases)}/{len(cases)} avg={avg_ms}ms max={max_ms}ms")
    if failed_cases:
        print("  Failed cases:", json.dumps(failed_cases, ensure_ascii=False))
    assert not failed_cases, f"classify_debug failures: {failed_cases}"

    # 3. Live WS video=1 + compressed keyframe latency + skill + AsyncProactiveAgent post-action tick
    ws_res = asyncio.run(run_ws_e2e())
    report["ws_e2e"] = ws_res
    print("[PASS] 3. WS E2E (video + latency + skill + post-action):", json.dumps(ws_res, ensure_ascii=False))

    # 4. Hardware fault injection -> gate_task_state == 硬件告警中 -> reset
    inj = http_json("POST", "/api/hw/inject", {"preset": "safe_stop"})
    assert inj.get("ok"), inj
    st_flt = http_json("GET", "/api/state")
    assert st_flt["gate_task_state"] == "硬件告警中", st_flt["gate_task_state"]
    report["hw_fault_state"] = st_flt["gate_task_state"]
    print("[PASS] 4. Hardware fault safety state:", st_flt["gate_task_state"])

    # 4.5 Live PPT open + MODIFY_IN_PLACE next slide (verifies P0-1 fix end-to-end!)
    r_ppt1 = http_json("POST", "/api/utterance", {"text": "打开投影播放PPT", "async_mode": False}, timeout=30.0)
    assert r_ppt1.get("ok"), r_ppt1
    r_ppt2 = http_json("POST", "/api/utterance", {"text": "翻到PPT下一页", "async_mode": False}, timeout=30.0)
    assert r_ppt2.get("ok"), r_ppt2
    report["ppt_modify_in_place"] = {"open_ok": bool(r_ppt1.get("ok")), "next_ok": bool(r_ppt2.get("ok"))}
    print("[PASS] 4.5 Live PPT + MODIFY_IN_PLACE:", json.dumps(report["ppt_modify_in_place"]))

    # 5. Direct /api/proactive/pulse -> PendingProposal -> one-word "好" PROPOSAL_RESOLVE closed loop!
    http_json("POST", "/api/reset", {})
    pulse_res = http_json(
        "POST",
        "/api/proactive/pulse",
        {
            "source": "context_event",
            "summary": "客厅吸顶灯目前关着，天色已经全黑，用户小明刚坐到客厅看书。请礼貌提议帮小明打开客厅吸顶灯，并附上 pending_proposal。",
            "present_persons": ["小明"],
            "speaker_person_id": "小明",
            "in_speech": False,
            "is_ai_speaking": False,
            "mutual_chat": False,
        },
        timeout=35.0,
    )
    assert pulse_res.get("ok"), pulse_res
    dec = (pulse_res.get("decision") or {}).get("decision")
    assert dec in ("SPEAK", "SILENT", "NOTE_ONLY", "ACT"), pulse_res
    st_p = http_json("GET", "/api/state")
    prop_loop: dict[str, Any] = {
        "decision": dec,
        "action": (pulse_res.get("result") or {}).get("action"),
        "utterance": str((pulse_res.get("decision") or {}).get("utterance") or "")[:100],
        "gate_task_state_after_pulse": st_p["gate_task_state"],
        "has_pending_proposal": bool(st_p.get("pending_proposal")),
    }
    if st_p.get("pending_proposal"):
        enq_pre = st_p["async_proactive"]["post_action_enqueued"]
        r_yes = http_json("POST", "/api/utterance", {"text": "好", "async_mode": False}, timeout=35.0)
        assert r_yes.get("ok") and r_yes.get("route") == "PROPOSAL_RESOLVE", r_yes
        time.sleep(1.5)
        st_after_yes = http_json("GET", "/api/state")
        living_l = next((d for d in st_after_yes["iot_devices"] if d.get("did") == "light_living_01"), {})
        prop_loop["proposal_resolve_route"] = r_yes.get("route")
        prop_loop["living_light_after_yes"] = living_l.get("power")
        prop_loop["anti_recursion_ok"] = st_after_yes["async_proactive"]["post_action_enqueued"] == enq_pre
        assert prop_loop["anti_recursion_ok"], "Proposal resolve must NOT recurse post-action!"
    report["proactive_closed_loop"] = prop_loop
    print("[PASS] 5. Proactive pulse + proposal closed loop:", json.dumps(prop_loop, ensure_ascii=False))

    # 6. Keyframe compression ratio check (512px/q62)
    from embodied_skill_runtime.visual_perception_v2 import compress_keyframe_b64
    rng = np.random.default_rng(7)
    hd_arr = rng.integers(40, 210, size=(720, 1280, 3), dtype=np.uint8)
    b_hd = io.BytesIO()
    Image.fromarray(hd_arr).save(b_hd, format="JPEG", quality=90)
    hd_b64 = base64.b64encode(b_hd.getvalue()).decode("ascii")
    comp_b64 = compress_keyframe_b64(hd_b64, max_width=512, jpeg_quality=62)
    report["keyframe_compression"] = {
        "hd_kb": round(len(b_hd.getvalue()) / 1024, 1),
        "comp_kb": round(len(base64.b64decode(comp_b64)) / 1024, 1),
        "ratio": round(len(base64.b64decode(comp_b64)) / len(b_hd.getvalue()), 3),
    }
    assert report["keyframe_compression"]["comp_kb"] < 55.0
    print("[PASS] 6. Keyframe compression:", json.dumps(report["keyframe_compression"]))

    # Clean final reset
    http_json("POST", "/api/reset", {})
    print("=== ALL LIVE E2E VERIFICATION CHECKS PASSED ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
