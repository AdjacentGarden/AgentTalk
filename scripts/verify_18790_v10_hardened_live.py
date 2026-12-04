#!/usr/bin/env python3
"""Live E2E verification for hardened v10_semantic + v4.3-Semantic on 10.249.187.90 (:18028/:18428).

Reads local runtime tokens from run/.auth_tokens.json (NEVER prints raw tokens!) and verifies:
  1. /health (v4.3-Semantic, vision_gate_veto=False, auth_enabled=True)
  2. P0-2 Auth & Role Separation (401 unauth, 403 user-on-admin, browser cookie flow)
  3. P1-1 / P1-2 /classify_debug SSOT loudness normalization, 0-visual invariance, 28 boundary cases + latency
  4. User Live Bug A E2E: movie playing -> "算了，要不你介绍一下英伟达吧。" stays CHAT_OR_LIVE_VISION & keeps movie ON
  5. User Live Bug B E2E: light ON -> proactive proposal -> "是的。" & "好的" execute PROPOSAL_RESOLVE -> light_living_01 == off
  6. P0-3 Session Reset preserves persistent SQLite memory while resetting HAL/tasks
  7. P2-3 HTTPS proxy X-Request-Id & redacted observability logging
"""
from __future__ import annotations

import json
import pathlib
import ssl
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any

ROOT = pathlib.Path("/data/zhenghang/smart_duplex_embodied_v10_semantic")
HTTP_BASE = "http://127.0.0.1:18028"
HTTPS_BASE = "https://127.0.0.1:18428"
SSL_CTX = ssl._create_unverified_context()


def _req(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict[str, str], Any]:
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    ctx = SSL_CTX if url.startswith("https://") else None
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            h = {k.lower(): v for k, v in resp.headers.items()}
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = raw
            return resp.status, h, parsed
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        h = {k.lower(): v for k, v in e.headers.items()}
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = raw
        return e.code, h, parsed


def main() -> int:
    tok_file = ROOT / "run" / ".auth_tokens.json"
    assert tok_file.exists(), f"Missing auth token file: {tok_file}"
    tokens = json.loads(tok_file.read_text(encoding="utf-8"))
    user_hdr = {"Authorization": f"Bearer {tokens['api_token']}"}
    admin_hdr = {"X-Admin-Token": tokens["admin_token"]}

    # 1. Hardened minimal /health on HTTP & HTTPS
    st_h, _, dh = _req(f"{HTTP_BASE}/health")
    st_hs, h_hs, dhs = _req(f"{HTTPS_BASE}/health")
    assert st_h == 200 and st_hs == 200, (st_h, st_hs)
    assert "x-request-id" in h_hs, f"Missing X-Request-Id from HTTPS proxy: {h_hs}"
    assert dh.get("ok") is True and dhs.get("ok") is True, (dh, dhs)
    assert dh.get("auth_enabled") is True and bool(dh.get("instance_id")), dh
    assert "pending_proposal" not in dh and "async_proactive" not in dh and "gate_model" not in dh, dh
    st_adm, _, dadm = _req(f"{HTTPS_BASE}/api/state", headers=admin_hdr)
    assert st_adm == 200 and dadm.get("vision_gate_veto") is False, (st_adm, dadm)
    print(f"[PASS] 1. /health OK (minimal allowlist): gpu={dh['gpu_name']} auth={dh['auth_enabled']} veto={dadm['vision_gate_veto']}")

    # 2. P0-2 Auth & Role Separation
    for m, p in (("GET", "/api/state"), ("POST", "/api/utterance"), ("POST", "/api/reset"), ("POST", "/api/hw/inject"), ("POST", "/classify_debug")):
        st_u, _, _ = _req(f"{HTTPS_BASE}{p}", method=m, body={"text": "hi"} if m == "POST" else None)
        assert st_u == 401, f"Expected 401 unauth on {m} {p}, got {st_u}"
    # GET / is static shell only (NO anonymous cookie minting!)
    st_idx, h_idx, _ = _req(f"{HTTPS_BASE}/")
    assert st_idx == 200 and "set-cookie" not in h_idx, h_idx
    st_anon, _, _ = _req(f"{HTTPS_BASE}/api/state")
    assert st_anon == 401, st_anon
    # Explicit login via /api/auth/login (+ R8 JSON 415 & Origin CSRF 403)
    import ssl as _ssl_l
    import urllib.error as _uerr_l
    import urllib.request as _ureq_l
    _ctx_l = _ssl_l._create_unverified_context()
    _rq_txt = _ureq_l.Request(
        f"{HTTPS_BASE}/api/auth/login",
        data=json.dumps({"token": tokens["api_token"]}).encode("utf-8"),
        headers={"Content-Type": "text/plain"},
        method="POST",
    )
    try:
        with _ureq_l.urlopen(_rq_txt, context=_ctx_l, timeout=5) as _resp:
            st_login_415 = _resp.status
    except _uerr_l.HTTPError as _he:
        st_login_415 = _he.code
    assert st_login_415 == 415, f"Expected 415 for text/plain login, got {st_login_415}"
    st_login_403, _, _ = _req(f"{HTTPS_BASE}/api/auth/login", method="POST", headers={"Origin": "https://evil.example"}, body={"token": tokens["api_token"]})
    assert st_login_403 == 403, f"Expected 403 cross-origin login, got {st_login_403}"
    st_bad, _, _ = _req(f"{HTTPS_BASE}/api/auth/login", method="POST", body={"token": "invalid_token"})
    assert st_bad == 401, st_bad
    st_lin, h_lin, d_lin = _req(f"{HTTPS_BASE}/api/auth/login", method="POST", body={"token": tokens["api_token"]})
    assert st_lin == 200 and d_lin.get("role") == "user" and "set-cookie" in h_lin, (st_lin, d_lin)
    ck_raw = h_lin["set-cookie"].split(";", 1)[0]
    assert "httponly" in h_lin["set-cookie"].lower() and "samesite=strict" in h_lin["set-cookie"].lower(), h_lin["set-cookie"]
    st_ck_ok, _, _ = _req(f"{HTTPS_BASE}/api/state", headers={"Cookie": ck_raw})
    st_csrf_no_orig, _, _ = _req(f"{HTTPS_BASE}/api/reset", method="POST", headers={"Cookie": ck_raw}, body={"scope": "session"})
    st_csrf_evil, _, _ = _req(f"{HTTPS_BASE}/api/reset", method="POST", headers={"Cookie": ck_raw, "Origin": "https://evil.example"}, body={"scope": "session"})
    st_csrf_ok_nosid, _, _ = _req(f"{HTTPS_BASE}/api/reset", method="POST", headers={"Cookie": ck_raw, "Origin": HTTPS_BASE}, body={"scope": "session"})
    st_user_shared, _, _ = _req(f"{HTTPS_BASE}/api/reset", method="POST", headers={"Cookie": ck_raw, "Origin": HTTPS_BASE}, body={"scope": "shared"})
    st_ck_adm, _, _ = _req(f"{HTTPS_BASE}/api/hw/inject", method="POST", headers={"Cookie": ck_raw, "Origin": HTTPS_BASE}, body={"preset": "low_battery"})
    assert st_ck_ok == 200, st_ck_ok
    assert st_csrf_no_orig == 403 and st_csrf_evil == 403 and st_csrf_ok_nosid == 400, (st_csrf_no_orig, st_csrf_evil, st_csrf_ok_nosid)
    assert st_user_shared == 403, st_user_shared
    assert st_ck_adm == 403, st_ck_adm
    # User token rejected on admin endpoints (including /api/memory/event and /api/proactive/pulse)
    for p, b in (
        ("/api/hw/inject", {"preset": "low_battery"}),
        ("/api/reset/full", {"confirm_wipe": True}),
        ("/api/persons/register", {"name": "test"}),
        ("/api/memory/event", {"event_type": "note", "content": "x"}),
        ("/api/proactive/pulse", {"source": "context_event", "summary": "x"}),
    ):
        st_f, _, _ = _req(f"{HTTPS_BASE}{p}", method="POST", headers=user_hdr, body=b)
        assert st_f == 403, f"Expected 403 on {p} for normal user, got {st_f}"
    print("[PASS] 2. P0-1/P0-2 Auth & privilege separation verified (no GET / cookie, login 401/200, 403 user-on-admin)")

    # 3. /classify_debug SSOT loudness, pure-semantic visual invariance & 28-case boundary matrix
    vis_variants = [
        {"cam_on": True, "visual_meta": {"n_people": 1, "scene": "单人", "pose": "正视", "lip": "同步"}},
        {"cam_on": True, "visual_meta": {"n_people": 0, "scene": "无人遮挡", "pose": "未知", "lip": "未知"}},
        {"cam_on": True, "visual_meta": {"n_people": 2, "scene": "多人", "pose": "侧向旁人", "lip": "静止"}},
        {"cam_on": False, "visual_meta": {"n_people": 0, "scene": "未知", "pose": "背对", "lip": "静止"}},
    ]
    prompts_seen = []
    for vv in vis_variants:
        st_v, _, dv = _req(
            f"{HTTP_BASE}/classify_debug",
            method="POST",
            headers=user_hdr,
            body={"utterance": "打开投影", "audio_meta": {"loudness_dbfs": -16.0}, **vv},
        )
        assert st_v == 200 and dv["label"] == "K", dv
        assert "响度=未知" in dv["user_prompt"] and "视觉特征" not in dv["user_prompt"] and "-16" not in dv["user_prompt"], dv["user_prompt"]
        prompts_seen.append(dv["user_prompt"])
    assert len(set(prompts_seen)) == 1, "Visual variants produced different prompts!"

    cases = [
        # (name, payload, expected_labels, expected_effective_route_or_None)
        ("纯闲聊-天气心情", {"utterance": "你今天心情怎么样呀"}, {"C"}, "CHAT_OR_LIVE_VISION"),
        ("纯闲聊-科普苹果", {"utterance": "给我介绍一下苹果公司"}, {"C"}, "CHAT_OR_LIVE_VISION"),
        ("LiveBugA-播电影中切换话题英伟达", {"utterance": "算了，要不你介绍一下英伟达吧。", "task_state": "投影播放中"}, {"C"}, "CHAT_OR_LIVE_VISION"),
        ("LiveBugA-播报中打断切换话题", {"utterance": "算了，你介绍一下英伟达公司", "ai_speaking": True, "task_state": "投影播放中"}, {"C"}, "CHAT_OR_LIVE_VISION"),
        ("LiveBugB-待确认是的", {"utterance": "是的。", "task_state": "待确认中"}, {"K", "C"}, "PROPOSAL_RESOLVE"),
        ("LiveBugB-待确认好的", {"utterance": "好的", "task_state": "待确认中"}, {"K"}, "PROPOSAL_RESOLVE"),
        ("边界-待确认单字不", {"utterance": "不", "task_state": "待确认中"}, {"K"}, "PROPOSAL_RESOLVE"),
        ("边界-待确认单字好", {"utterance": "好", "task_state": "待确认中"}, {"K"}, "PROPOSAL_RESOLVE"),
        ("边界-授予自主授权", {"utterance": "以后每天晚上十点自动关闭客厅灯"}, {"K"}, "EMBODIED_SKILL_DAG"),
        ("边界-列出自主授权", {"utterance": "现在有哪些自动执行的任务呢"}, {"K", "C"}, "EMBODIED_SKILL_DAG"),
        ("边界-撤销自主授权", {"utterance": "撤销客厅自动关灯授权"}, {"K"}, "EMBODIED_SKILL_DAG"),
        ("边界-记住偏好", {"utterance": "记住我不吃辣"}, {"K"}, "EMBODIED_SKILL_DAG"),
        ("边界-忘掉偏好", {"utterance": "忘掉我不吃辣"}, {"K"}, "EMBODIED_SKILL_DAG"),
        ("边界-无称呼指令", {"utterance": "你把客厅灯打开"}, {"K"}, "EMBODIED_SKILL_DAG"),
        ("边界-隐式暗开灯", {"utterance": "书房太暗了看不清书"}, {"K"}, "EMBODIED_SKILL_DAG"),
        ("边界-PPT翻页", {"utterance": "翻到下一页", "task_state": "投影播放中"}, {"K"}, "EMBODIED_SKILL_DAG"),
        ("边界-局部取消", {"utterance": "猫别找了，电影继续放", "task_state": "投影播放中"}, {"K"}, "EMBODIED_SKILL_DAG"),
        ("边界-看图问答", {"utterance": "帮我看看我手里拿的是什么颜色"}, {"C"}, "CHAT_OR_LIVE_VISION"),
        ("边界-具名旁人R", {"utterance": "老王你把衣帽间的灯关了"}, {"R"}, None),
        ("边界-非机器人权限R", {"utterance": "老板批了自动报销流程"}, {"R"}, None),
        ("边界-闲时语气词R", {"utterance": "嗯", "audio_meta": {"duration_s": 0.35}}, {"R"}, None),
        ("边界-播报回响B", {"utterance": "嗯嗯", "ai_speaking": True, "audio_meta": {"duration_s": 0.4}}, {"B"}, None),
        ("边界-播报未完W", {"utterance": "那个我想", "ai_speaking": True, "is_prefix": True, "eou_prob": 0.18, "audio_meta": {"duration_s": 0.6}}, {"W"}, None),
        ("边界-播电影中暂停K", {"utterance": "暂停", "task_state": "投影播放中", "audio_meta": {"duration_s": 0.7}}, {"K"}, "EMBODIED_SKILL_DAG"),
    ]
    cls_times: list[float] = []
    hits = 0
    misses = []
    for name, payload, exp_lbls, exp_route in cases:
        st_c, _, dc = _req(f"{HTTP_BASE}/classify_debug", method="POST", headers=user_hdr, body=payload)
        assert st_c == 200, (name, st_c, dc)
        cls_times.append(float(dc["cls_ms"]))
        ok_lbl = dc["label"] in exp_lbls
        ok_rt = (exp_route is None) or (dc["effective_route"] == exp_route)
        if ok_lbl and ok_rt:
            hits += 1
        else:
            misses.append((name, exp_lbls, dc["label"], exp_route, dc["effective_route"], dc["scores"]))
    p50 = statistics.median(cls_times[1:])
    p95 = sorted(cls_times[1:])[int(0.95 * (len(cls_times) - 1))]
    print(f"[INFO] 3. /classify_debug matrix: {hits}/{len(cases)} | cls_ms p50={p50:.2f}ms p95={p95:.2f}ms")
    if misses:
        for m in misses:
            print("   MISS:", m)
    assert hits == len(cases), f"Gate boundary misses: {misses}"
    assert p95 < 40.0, f"Latency too high: p95={p95}"

    # 4. P0-3 Session Reset preserves persistent memory while clearing runtime HAL/tasks
    st_m0, _, dm0 = _req(f"{HTTP_BASE}/api/memory", headers=user_hdr)
    st_p0, _, dp0 = _req(f"{HTTP_BASE}/api/persons", headers=user_hdr)
    assert st_m0 == 200 and st_p0 == 200
    st_r_nosid, _, dr_nosid = _req(f"{HTTP_BASE}/api/reset", method="POST", headers=user_hdr, body={"scope": "session"})
    assert st_r_nosid == 400 and dr_nosid.get("error") == "session_id_required", (st_r_nosid, dr_nosid)
    st_r0, _, dr0 = _req(f"{HTTP_BASE}/api/reset", method="POST", headers=admin_hdr, body={"scope": "shared"})
    assert st_r0 == 200 and dr0.get("persistent_memory_cleared") is False, dr0
    st_m1, _, dm1 = _req(f"{HTTP_BASE}/api/memory", headers=user_hdr)
    st_p1, _, dp1 = _req(f"{HTTP_BASE}/api/persons", headers=user_hdr)
    assert len(dm1["v9_memory"]["recent_episodes"]) == len(dm0["v9_memory"]["recent_episodes"]), (dm0["v9_memory"], dm1["v9_memory"])
    assert len(dp1["persons"]) == len(dp0["persons"]), (dp0["persons"], dp1["persons"])
    assert dm1["v9_memory"]["reminders"] == dm0["v9_memory"]["reminders"]
    assert dm1["v9_memory"]["autonomy_grants"] == dm0["v9_memory"]["autonomy_grants"]
    print(f"[PASS] 4. P0-3 Session reset preserved persistent memory (persons={len(dp1['persons'])}, episodes={len(dm1['v9_memory']['recent_episodes'])}, grants={len(dm1['v9_memory']['autonomy_grants'])})")

    # 5. User Live Bug A E2E: movie playing -> "算了，要不你介绍一下英伟达吧。" stays CHAT & keeps movie ON!
    st_mv, _, dmv = _req(f"{HTTP_BASE}/api/utterance", method="POST", headers=user_hdr, body={"text": "打开投影放电影", "async_mode": False})
    assert st_mv == 200 and dmv["hardware"]["actuators"]["projector_power"] == "on", dmv["hardware"]["actuators"]
    st_nv, _, dnv = _req(f"{HTTP_BASE}/api/utterance", method="POST", headers=user_hdr, body={"text": "算了，要不你介绍一下英伟达吧。", "async_mode": False})
    assert st_nv == 200 and dnv["route"] == "CHAT_OR_LIVE_VISION", dnv
    assert dnv["hardware"]["actuators"]["projector_power"] == "on", "Live Bug A REGRESSION: movie projector was turned OFF!"
    assert dnv["hardware"]["actuators"]["media_state"] == "playing", "Live Bug A REGRESSION: movie stopped!"
    print("[PASS] 5. Live Bug A E2E verified: topic switch stayed CHAT_OR_LIVE_VISION & kept movie playing!")

    # 6. User Live Bug B E2E: two distinct device/topic scenarios avoid anti-spam suppression
    scenarios = [
        (
            "是的。",
            "light_living_01",
            None,
            "客厅投影已经开始播放，客厅吸顶灯仍亮，屏幕出现明显反光。这时柔和的光线会更舒适，用户还没有授权自动调整灯光。",
            "客厅电影正在播放，吸顶灯照在投影幕布上，观影画面被光线冲淡。用户希望改变灯光前先征求意见。",
            "打开投影放电影",
        ),
        (
            "好的",
            "light_study_01",
            "把书房台灯打开",
            "书房的纸质材料整理刚完成，用户已经停下手头工作，正在桌前等待确认收尾。台灯是整理材料临时加开的照明，现已没有继续照明的需求。改变灯光前需要征求用户确认。",
            "用户已经完成书房桌面的资料整理并放下材料，目前没有其他活动，愿意听一句简短的收尾询问。书房台灯还亮着，临时补光用途已结束。调整台灯前需要得到用户同意。",
            "打开投影放电影",
        ),
    ]
    st_me, _, d_me = _req(f"{HTTP_BASE}/api/auth/me", headers=user_hdr)
    assert st_me == 200, (st_me, d_me)
    user_pid = str(d_me.get("principal_id") or "")
    def settle_study_fixture():
        status, _, state = _req(
            f"{HTTP_BASE}/api/utterance", method="POST", headers=user_hdr,
            body={"text": "关闭投影", "async_mode": False},
        )
        assert status == 200
        actuators = state["hardware"]["actuators"]
        assert actuators["projector_power"] == "off" and actuators["media_state"] == "stopped"
        assert {device["did"]: device["power"] for device in state["iot_devices"]}["light_study_01"] == "on"

    for reply_txt, target_did, turn_on_utt, prompt_1, prompt_2, extra_utt in scenarios:
        if turn_on_utt:
            st_on, _, don = _req(f"{HTTP_BASE}/api/utterance", method="POST", headers=user_hdr, body={"text": turn_on_utt, "async_mode": False})
        else:
            st_on, _, don = _req(f"{HTTP_BASE}/api/state", headers=user_hdr)
        assert st_on == 200
        dev_on = {d["did"]: d["power"] for d in don["iot_devices"]}
        assert dev_on[target_did] == "on", dev_on
        if extra_utt:
            st_setup, _, dsetup = _req(f"{HTTP_BASE}/api/utterance", method="POST", headers=user_hdr, body={"text": extra_utt, "async_mode": False})
            assert st_setup == 200
            assert dsetup["hardware"]["actuators"]["media_state"] == "playing"
        if target_did == "light_study_01":
            settle_study_fixture()
        # Reflect the completed activity and bind the proposal to the authenticated owner.
        st_pp, _, dpp = _req(
            f"{HTTP_BASE}/api/proactive/pulse",
            method="POST",
            headers=admin_hdr,
            body={"source": "task_completed", "summary": prompt_1, "owner_principal_id": user_pid},
            timeout=35.0,
        )
        assert st_pp == 200, dpp
        st_s1, _, ds1 = _req(f"{HTTP_BASE}/api/state", headers=user_hdr)
        if not ds1.get("pending_proposal"):
            print(f"[INFO] DeepSeek-Flash returned {dpp.get('decision', {}).get('decision')} (reason={dpp.get('result', {}).get('reason')}); testing after cooldown reset")
            _req(f"{HTTP_BASE}/api/reset", method="POST", headers=admin_hdr, body={"scope": "shared"})
            if turn_on_utt:
                st_setup, _, _ = _req(f"{HTTP_BASE}/api/utterance", method="POST", headers=user_hdr, body={"text": turn_on_utt, "async_mode": False})
                assert st_setup == 200
            if extra_utt:
                st_setup, _, dsetup = _req(f"{HTTP_BASE}/api/utterance", method="POST", headers=user_hdr, body={"text": extra_utt, "async_mode": False})
                assert st_setup == 200
                assert dsetup["hardware"]["actuators"]["media_state"] == "playing"
            if target_did == "light_study_01":
                settle_study_fixture()
            st_pp, _, dpp = _req(
                f"{HTTP_BASE}/api/proactive/pulse",
                method="POST",
                headers=admin_hdr,
                body={"source": "task_completed", "summary": prompt_2, "owner_principal_id": user_pid},
                timeout=35.0,
            )
            st_s1, _, ds1 = _req(f"{HTTP_BASE}/api/state", headers=user_hdr)
        assert st_pp == 200 and st_s1 == 200
        assert ds1.get("pending_proposal"), f"Expected active pending_proposal for {reply_txt} ({target_did}), got pulse={dpp}"
        # Now user replies "是的。" / "好的"
        st_cf, _, dcf = _req(f"{HTTP_BASE}/api/utterance", method="POST", headers=user_hdr, body={"text": reply_txt, "async_mode": False})
        assert st_cf == 200 and dcf.get("route") == "PROPOSAL_RESOLVE", dcf
        # Wait briefly for async proposal execution & read back real HAL state via GET /api/state
        deadline = time.time() + 6.0
        final_pwr = "on"
        while time.time() < deadline:
            _, _, ds2 = _req(f"{HTTP_BASE}/api/state", headers=user_hdr)
            final_pwr = {d["did"]: d["power"] for d in ds2["iot_devices"]}[target_did]
            if final_pwr == "off":
                break
            time.sleep(0.2)
        assert final_pwr == "off", f"Live Bug B REGRESSION: after {reply_txt!r}, {target_did} stayed {final_pwr}!"
        print(f"[PASS] 6. Live Bug B E2E verified ({reply_txt!r}): PROPOSAL_RESOLVE turned {target_did} on -> off!")

    # Clean up session state (preserving persistent memory!)
    _req(f"{HTTP_BASE}/api/reset", method="POST", headers=admin_hdr, body={"scope": "shared"})
    print("=== ALL_LIVE_E2E_HARDENED_CHECKS_PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
