#!/usr/bin/env python3
"""Round-6 P0/P1 audit regression suite covering Batches R6-1 through R6-4."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import ssl
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any

from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "server", ROOT / "vision_base", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import smart_duplex_embodied_server as emb_srv  # noqa: E402
import smart_duplex_vision_server as vis_srv  # noqa: E402
import https_proxy_18428 as proxy_mod  # noqa: E402
from vision_perception import SessionVisualTracker  # noqa: E402
from embodied_skill_runtime import (  # noqa: E402
    DAGNode,
    HardwareStateBlackboard,
    MockRobotHAL,
    WorldBlackboard,
    WorldGraphStore,
)
from embodied_skill_runtime.memory_daemon import AsyncMemoryProcessor  # noqa: E402
from embodied_skill_runtime.voice_policy import is_narrow_emergency_chassis_stop  # noqa: E402
from embodied_skill_runtime.voiceprint_fusion import AudioVisualIdentityFusion  # noqa: E402


class _FakeWS:
    def __init__(self) -> None:
        self.closed = False
        self.sent: list[dict[str, Any]] = []

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(dict(payload))

    async def close(self) -> None:
        self.closed = True


class _DummyEngine:
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        from concurrent.futures import ThreadPoolExecutor

        self.cpu_exec = ThreadPoolExecutor(max_workers=2)
        self.control_exec = ThreadPoolExecutor(max_workers=1)
        self.orch_exec = ThreadPoolExecutor(max_workers=2)
        self.vision_exec = ThreadPoolExecutor(max_workers=1)
        self.proactive_exec = ThreadPoolExecutor(max_workers=1)
        self.fast_gpu_exec = ThreadPoolExecutor(max_workers=1)
        self.active_sessions: set[Any] = set()
        self.voiceprint = None
        self.qwen_model = "dummy-qwen"
        self.qwen_voice = "Tina"
        self.qwen_api_key = "dummy-key"
        self.qwen_url = "ws://127.0.0.1:1/dummy"
        self.qwen_system_prompt = "dummy prompt"

    def shutdown(self) -> None:
        for ex in (
            self.cpu_exec,
            self.control_exec,
            self.orch_exec,
            self.vision_exec,
            self.proactive_exec,
            self.fast_gpu_exec,
        ):
            ex.shutdown(wait=False)

    def new_pvad_session(self) -> Any:
        return None

    def transcribe_sv(self, wav_f32: Any) -> tuple[str, list[str]]:
        return "测试语音", ["NEUTRAL", "Speech"]

    def predict_eou(self, text: str) -> float:
        return 0.95

    def classify_gate_5state(self, **kwargs: Any):
        return "C", {"C": 0.92, "K": 0.02, "B": 0.01, "W": 0.01, "R": 0.04}, 1.0


class TestR6MemoryAndPrincipalScoping(unittest.TestCase):
    def test_resolve_owned_person_ids_and_autonomy_grant_scoping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(db_path=Path(td) / "wg_r6.db")
            try:
                wg.upsert_person(
                    "alice",
                    embedding=[1.0, 0.0, 0.0, 0.0],
                    person_id="per_alice",
                    caller_role="user",
                    caller_principal_id="web_alice",
                )
                wg.upsert_person(
                    "bob",
                    embedding=[0.0, 1.0, 0.0, 0.0],
                    person_id="per_bob",
                    caller_role="user",
                    caller_principal_id="web_bob",
                )
                owned_alice = wg.resolve_owned_person_ids("web_alice")
                self.assertIn("web_alice", owned_alice)
                self.assertIn("per_alice", owned_alice)
                self.assertNotIn("per_bob", owned_alice)

                cb_calls: list[int] = []
                cb_in_lock: list[bool] = []

                def on_grant_change() -> None:
                    acquired = wg._lock.acquire(blocking=False)
                    cb_in_lock.append(not acquired)
                    if acquired:
                        wg._lock.release()
                    cb_calls.append(1)

                wg.set_grant_change_callback(on_grant_change)
                r_a = wg.upsert_autonomy_grant(
                    scope_key="iot.light",
                    description="Alice lamp",
                    allowed_tools=("iot_set_device",),
                    person_id="per_alice",
                    enabled=True,
                    caller_role="user",
                    caller_principal_id="web_alice",
                )
                self.assertTrue(r_a.get("ok"), r_a)
                r_s = wg.upsert_autonomy_grant(
                    scope_key="iot.ac",
                    description="Shared blank grant",
                    allowed_tools=("iot_set_device",),
                    person_id="",
                    enabled=True,
                    caller_role="admin",
                    caller_principal_id="",
                )
                self.assertTrue(r_s.get("ok"), r_s)
                r_b = wg.upsert_autonomy_grant(
                    scope_key="iot.fan",
                    description="Bob fan",
                    allowed_tools=("iot_set_device",),
                    person_id="per_bob",
                    enabled=True,
                    caller_role="user",
                    caller_principal_id="web_bob",
                )
                self.assertTrue(r_b.get("ok"), r_b)
                self.assertGreaterEqual(len(cb_calls), 3)
                self.assertTrue(all(in_l is False for in_l in cb_in_lock))

                alice_grants = wg.list_autonomy_grants(
                    enabled_only=True,
                    caller_role="user",
                    caller_principal_id="web_alice",
                )
                self.assertEqual([g["scope_key"] for g in alice_grants], ["iot.light"])

                q_grants = wg.query_memory(
                    domain="autonomy",
                    caller_role="user",
                    caller_principal_id="web_alice",
                )
                self.assertEqual([g["scope_key"] for g in q_grants["autonomy_grants"]], ["iot.light"])

                admin_grants = wg.list_autonomy_grants(enabled_only=True, caller_role="admin")
                self.assertEqual(len(admin_grants), 3)
            finally:
                wg.close()

    def test_pending_proposal_carries_owner_principal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(db_path=Path(td) / "wg_prop.db")
            hal = MockRobotHAL(speed_scale=0.02)
            hw = HardwareStateBlackboard()
            bb = WorldBlackboard(wg=wg, hw=hw)
            try:
                bb.set_pending_proposal(
                    proposal_id="prop_1",
                    summary="是否打开客厅灯",
                    goal_text="打开客厅灯",
                    speaker_person_id="per_alice",
                    owner_principal_id="web_alice",
                )
                prop = bb.get_pending_proposal()
                self.assertIsNotNone(prop)
                self.assertEqual(prop.get("owner_principal_id"), "web_alice")
                self.assertEqual(prop.get("speaker_person_id"), "per_alice")

                wg.upsert_person("alice", embedding=[1.0, 0.0, 0.0, 0.0], person_id="per_alice", caller_role="user", caller_principal_id="web_alice")
                # (a) web_bob cannot claim web_alice's proposal even with speaker_person_id=""
                bad_p, bad_err = bb.claim_pending_proposal(speaker_person_id="", caller_role="user", caller_principal_id="web_bob")
                self.assertIsNone(bad_p)
                self.assertEqual(bad_err, "proposal_owner_mismatch")
                # (b) bystander speaker_person_id="per_bob" on web_alice's call is rejected
                bad_s, bad_serr = bb.claim_pending_proposal(speaker_person_id="per_bob", caller_role="user", caller_principal_id="web_alice")
                self.assertIsNone(bad_s)
                self.assertEqual(bad_serr, "proposal_speaker_mismatch")
                # (c) headless user web_alice with speaker_person_id="" can claim her own per_alice proposal
                ok_p, ok_err = bb.claim_pending_proposal(speaker_person_id="", caller_role="user", caller_principal_id="web_alice")
                self.assertIsNotNone(ok_p)
                self.assertEqual(ok_err, "ok")
            finally:
                wg.close()

    def test_memory_daemon_savepoint_rollback_and_quarantine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(db_path=Path(td) / "wg_sp.db")
            proc = AsyncMemoryProcessor(wg=wg, llm=None, use_llm=False)
            try:
                wg.enqueue_memory_event("proactive_note", {"summary": "客厅发现豆豆", "room_name": "客厅"})
                wg.enqueue_memory_event("proactive_note", {"summary": "POISON_EVENT", "room_name": "卧室"})

                orig_add_ep = wg.add_episode

                def guarded_add_ep(summary: str, **kwargs: Any):
                    if "POISON_EVENT" in summary:
                        raise RuntimeError("simulated sqlite write fault")
                    return orig_add_ep(summary, **kwargs)

                wg.add_episode = guarded_add_ep  # type: ignore[method-assign]
                # Batch 1: event #1 succeeds & persists; event #2 rolls back via SAVEPOINT & marks retry_count=1
                res = proc.process_pending_batch(limit=10)
                eps = wg.list_recent_episodes(limit=20)
                ep_texts = [e.get("summary", "") for e in eps]
                self.assertIn("客厅发现豆豆", ep_texts)
                self.assertNotIn("POISON_EVENT", ep_texts)
                # Retrying through max retries quarantines the poison event so inbox drains cleanly
                for _ in range(5):
                    proc.process_pending_batch(limit=10)
                wg.add_episode = orig_add_ep  # type: ignore[method-assign]

                _, remaining = wg.fetch_pending_inbox_with_reset_gen(limit=10)
                self.assertEqual(remaining, [])
            finally:
                wg.close()


class TestR6HalAndSafetyFencing(unittest.TestCase):
    def test_tof_obstacle_blocks_motion_and_safe_stop_recovery(self) -> None:
        hal = MockRobotHAL(speed_scale=0.02)
        res = hal.inject_fault("safe_stop", {"tof_front_m": 0.18})
        self.assertTrue(res["ok"])
        nav_res = hal.nav_goto(1.0, 0.0, room_name="客厅")
        self.assertFalse(nav_res["ok"])

        rec_blocked = hal.recover_safe_stop()
        self.assertFalse(rec_blocked["ok"])
        self.assertIn("ToF", rec_blocked.get("error", ""))

        hal.inject_fault("clear_obstacle", {"tof_front_m": 0.65})
        rec_ok = hal.recover_safe_stop()
        self.assertTrue(rec_ok["ok"])

    def test_iot_write_seq_and_grant_version_fencing(self) -> None:
        hal = MockRobotHAL(speed_scale=0.02)
        gv0 = hal.get_autonomy_grant_version()
        w0 = hal.get_iot_write_seq("light_living_01")

        r1 = hal.set_iot_device(
            "light_living_01",
            "on",
            expected_grant_version=gv0,
            expected_write_seq=w0,
        )
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["iot_write_seq"], w0 + 1)

        stale_seq = hal.set_iot_device(
            "light_living_01",
            "off",
            expected_grant_version=gv0,
            expected_write_seq=w0,
        )
        self.assertFalse(stale_seq["ok"])
        self.assertTrue(stale_seq.get("superseded_write"))

        hal.bump_autonomy_grant_version()
        stale_gv = hal.set_iot_device(
            "light_living_01",
            "off",
            expected_grant_version=gv0,
            expected_write_seq=r1["iot_write_seq"],
        )
        self.assertFalse(stale_gv["ok"])
        self.assertTrue(stale_gv.get("grant_revoked"))

    def test_dag_node_caller_role_fail_closed(self) -> None:
        node = DAGNode(id="n1", tool="control_iot", title="light", args={}, depends_on=[], resources=[], epoch_id=1)
        self.assertEqual(node.caller_role, "user")


class TestR6VoicePolicyAndVisionServer(unittest.IsolatedAsyncioTestCase):
    def test_pause_phrase_not_emergency_chassis_stop(self) -> None:
        hw_moving = {"mobility": {"nav_stack_state": "NAVIGATION", "motion_mode": "NAV"}}
        self.assertFalse(is_narrow_emergency_chassis_stop("停一下", hw_moving))
        self.assertTrue(is_narrow_emergency_chassis_stop("停下", hw_moving))

    def test_vision_select_keyframes_rejects_stale_frames(self) -> None:
        tracker = SessionVisualTracker()
        t_now = 100.0
        with tracker._lock:
            tracker.frames.append({"ts": t_now - 25.0, "b64": "OLD_B64", "obs": {"sharpness": 99.0}})
            tracker.frames.append({"ts": t_now - 1.0, "b64": "FRESH_B64", "obs": {"sharpness": 10.0}})
        only_fresh = tracker.select_keyframes(t_now - 30.0, end_mono=t_now, max_kf=2, max_stale_s=15.0)
        self.assertEqual(only_fresh, ["FRESH_B64"])

        tracker2 = SessionVisualTracker()
        with tracker2._lock:
            tracker2.frames.append({"ts": 10.0, "b64": "TOO_OLD", "obs": {"sharpness": 50.0}})
        none_fresh = tracker2.select_keyframes(40.0, end_mono=42.0, max_kf=2, max_stale_s=15.0)
        self.assertEqual(none_fresh, [])

    def test_voiceprint_fusion_apply_writes_deferred_until_commit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(db_path=Path(td) / "wg_vp.db")
            try:
                wg.upsert_person("alice", embedding=[1.0, 0.0, 0.0, 0.0], person_id="per_alice")
                updates: list[str] = []

                def track_update(pid: str, voice_embedding: Any = None, **kw: Any) -> bool:
                    updates.append(str(pid))
                    return True

                wg.update_person_voiceprint = track_update  # type: ignore[method-assign]

                import numpy as np

                pcm = (0.2 * np.sin(2 * np.pi * 210.0 * np.arange(32000) / 16000.0)).astype(np.float32)

                class _FakeVP:
                    def extract_embedding(self, raw_pcm: Any, *, sr: int = 16000, apply_vad_trim: bool = True):
                        return {
                            "embedding": [1.0, 0.0, 0.0, 0.0],
                            "voiced_pcm": raw_pcm,
                            "voiced_dur_s": 2.0,
                            "f0_hz": 210.0,
                            "intervals": [(0.0, 2.0)],
                            "ms": 1.0,
                        }

                fusion = AudioVisualIdentityFusion(wg=wg, vp_engine=_FakeVP())  # type: ignore[arg-type]
                vis_sum = {
                    "cam_on": True,
                    "reason": "single_face",
                    "pose": "正视",
                    "lip": "同步",
                    "mutual_chat": False,
                    "vis_tier": "HIGH",
                    "people": [
                        {
                            "slot_idx": 1,
                            "track_id": "访客1",
                            "anon_id": "访客1",
                            "person_id": "per_alice",
                            "display_name": "alice",
                            "registered": True,
                            "side": "画面中央",
                            "bbox": [400, 140, 560, 320],
                            "face_px": 160.0,
                            "vis_tier": "HIGH",
                            "pose": "正视",
                            "yaw_deg": 0.0,
                            "lip": "同步",
                            "lip_act": 1.0,
                            "is_active_speaker": True,
                        }
                    ],
                    "active_speaker": {
                        "track_id": "访客1",
                        "person_id": "per_alice",
                        "display_name": "alice",
                        "pose": "正视",
                        "lip": "同步",
                    },
                }
                out = fusion.fuse_utterance(
                    pcm_f32=pcm,
                    vis_summary=vis_sum,
                    hf_ratio=0.12,
                    apply_writes=False,
                )
                pending = out.get("_pending_fusion_writes") or []
                self.assertGreaterEqual(len(pending), 1)
                self.assertEqual(updates, [])
                committed = fusion.commit_fusion_writes(pending)
                self.assertEqual(committed, len(pending))
                self.assertIn("per_alice", updates)
            finally:
                wg.close()

    async def test_qwen_drops_unbound_deltas_and_retries_failed_response_done(self) -> None:
        loop = asyncio.get_running_loop()
        eng = _DummyEngine(loop)
        ws_cli = _FakeWS()
        sess = vis_srv.DuplexSession(ws_cli, eng, loop, video_enabled=False)
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        sess.active_turn_queue = q
        sess._qwen_active_conn_gen = 1
        sess._active_turn_conn_gen = 1
        sess._qwen_awaiting_created = False
        sess._active_turn_response_id = None  # unbound!
        sess.qwen_in_flight = True

        class _FakeRxWs:
            def __init__(self, msgs: list[str]) -> None:
                self._msgs = msgs

            def __aiter__(self):
                return self

            async def __anext__(self):
                if not self._msgs:
                    raise StopAsyncIteration
                return SimpleNamespace(type=vis_srv.WSMsgType.TEXT, data=self._msgs.pop(0))

        rx_ws = _FakeRxWs([
            json.dumps({"type": "response.audio.delta", "response_id": "resp_orphan", "delta": "AAAA"}),
            json.dumps({"type": "response.audio_transcript.delta", "response_id": "resp_orphan", "delta": "orphan"}),
            json.dumps({"type": "response.created", "response": {"id": "resp_bound"}}),
            json.dumps({"type": "response.audio.delta", "response_id": "resp_bound", "delta": "BBBB"}),
            json.dumps({"type": "response.done", "response": {"id": "resp_bound", "status": "failed", "status_details": {"error": {"message": "upstream err"}}}}),
        ])
        await sess._qwen_rx_loop(rx_ws, conn_gen=1)

        items = []
        while not q.empty():
            ev_i = q.get_nowait()
            if ev_i.get("type") != "_ws_closed":
                items.append(ev_i)
        deltas = [x.get("delta") for x in items if x.get("type") == "response.audio.delta"]
        self.assertEqual(deltas, ["BBBB"])
        dones = [x for x in items if x.get("type") == "response.done"]
        self.assertEqual(len(dones), 1)
        self.assertEqual(dones[0]["response"]["status"], "failed")
        eng.shutdown()


class TestR6ServerAuthSecurityAndProxy(unittest.IsolatedAsyncioTestCase):
    async def test_sqlite_jti_revocation_ws_origin_and_minimal_health(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            old_md = os.environ.get("EMBODIED_ASYNC_MEMORY_DAEMON")
            os.environ["EMBODIED_ASYNC_MEMORY_DAEMON"] = "0"
            auth_path = Path(td) / ".auth_r6.json"
            hub = emb_srv.EmbodiedRuntimeHub(
                hal=MockRobotHAL(speed_scale=0.02),
                db_path=Path(td) / "r6.db",
                auth_store_path=auth_path,
            )
            eng = _DummyEngine(asyncio.get_running_loop())
            try:
                _jti_issued, tok = hub.auth.issue_session_cookie("web_alice", role="user")
                self.assertEqual(hub.auth.verify_session_cookie(tok), "web_alice")
                rev_ok, jti = hub.auth.revoke_cookie_with_jti(tok)
                self.assertTrue(rev_ok and jti)
                auth_reloaded = emb_srv.EmbodiedAuthManager(token_store_path=auth_path)
                self.assertIsNone(auth_reloaded.verify_session_cookie(tok))

                orig_open_up = emb_srv.EmbodiedDuplexSession.open_upstream
                orig_close_up = emb_srv.EmbodiedDuplexSession.close_upstream

                async def _noop_open_up(self_s: Any, **_expected: Any) -> None:
                    return None

                async def _noop_close_up(self_s: Any) -> None:
                    return None

                emb_srv.EmbodiedDuplexSession.open_upstream = _noop_open_up  # type: ignore[method-assign]
                emb_srv.EmbodiedDuplexSession.close_upstream = _noop_close_up  # type: ignore[method-assign]
                app = emb_srv.create_embodied_app(eng, hub)
                async with TestClient(TestServer(app)) as cli:
                    h_resp = await cli.get("/health")
                    self.assertEqual(h_resp.status, 200)
                    h_data = await h_resp.json()
                    self.assertNotIn("pending_proposal", h_data)
                    self.assertNotIn("async_proactive", h_data)
                    self.assertIn("instance_id", h_data)

                    l_resp = await cli.post("/api/auth/login", json={"token": hub.auth.api_token})
                    self.assertEqual(l_resp.status, 200)

                    try:
                        await cli.ws_connect(
                            "/ws?video=0",
                            headers={"Origin": "https://evil.example.com"},
                        )
                        self.fail("Expected 403 for cross-origin /ws")
                    except Exception as exc:
                        self.assertEqual(getattr(exc, "status", None), 403)

                    origin = f"http://{cli.host}:{cli.port}"
                    async with cli.ws_connect("/ws?video=0", headers={"Origin": origin}) as ws:
                        msg = await ws.receive_json(timeout=3.0)
                        self.assertEqual(msg["type"], "ready")

                        lo_resp = await cli.post("/api/auth/logout", headers={"Origin": origin})
                        self.assertEqual(lo_resp.status, 200)
                        import time as _t_ws
                        deadline_ws = _t_ws.monotonic() + 3.0
                        close_msg = None
                        while _t_ws.monotonic() < deadline_ws:
                            m_ws = await ws.receive(timeout=max(0.1, deadline_ws - _t_ws.monotonic()))
                            if m_ws.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.CLOSING):
                                close_msg = m_ws
                                break
                        self.assertIsNotNone(close_msg)
                        self.assertIn(close_msg.type, (WSMsgType.CLOSE, WSMsgType.CLOSED))
            finally:
                emb_srv.EmbodiedDuplexSession.open_upstream = orig_open_up  # type: ignore[method-assign]
                emb_srv.EmbodiedDuplexSession.close_upstream = orig_close_up  # type: ignore[method-assign]
                eng.shutdown()
                hub.shutdown()
                if old_md is None:
                    os.environ.pop("EMBODIED_ASYNC_MEMORY_DAEMON", None)
                else:
                    os.environ["EMBODIED_ASYNC_MEMORY_DAEMON"] = old_md

    async def test_proxy_ssl_default_close_code_1011_and_header_stripping(self) -> None:
        self.assertEqual(proxy_mod._valid_close_code(1006), 1011)
        self.assertEqual(proxy_mod._valid_close_code(None), 1011)
        self.assertEqual(proxy_mod._valid_close_code(1005), 1011)
        self.assertEqual(proxy_mod._valid_close_code(1000), 1000)

        self.assertIsNone(proxy_mod._upstream_ssl("http://127.0.0.1:18028"))
        ssl_ctx = proxy_mod._upstream_ssl("https://127.0.0.1:18428")
        self.assertIsInstance(ssl_ctx, ssl.SSLContext)

        seen_headers: dict[str, str] = {}

        async def up_handler(req: web.Request) -> web.Response:
            seen_headers.clear()
            for k, v in req.headers.items():
                seen_headers[k.lower()] = v
            raw = await req.read()
            return web.Response(text=raw.decode("utf-8"))

        up_app = web.Application()
        up_app.router.add_post("/echo", up_handler)
        async with TestClient(TestServer(up_app)) as up_cli:
            old_up = proxy_mod.UPSTREAM_HTTP
            proxy_mod.UPSTREAM_HTTP = f"http://{up_cli.host}:{up_cli.port}"
            p_app = web.Application()
            p_app.cleanup_ctx.append(proxy_mod.session_ctx)
            p_app.router.add_route("*", "/{path:.*}", proxy_mod.proxy_http)
            try:
                async with TestClient(TestServer(p_app)) as p_cli:
                    r = await p_cli.post(
                        "/echo",
                        data=b'{"hi":1}',
                        headers={"Content-Type": "application/json", "Content-Encoding": "identity"},
                    )
                    self.assertEqual(r.status, 200)
                    self.assertEqual(await r.text(), '{"hi":1}')
                    self.assertNotIn("content-encoding", seen_headers)
                    self.assertEqual(seen_headers.get("content-length"), "8")
            finally:
                proxy_mod.UPSTREAM_HTTP = old_up


if __name__ == "__main__":
    unittest.main()
