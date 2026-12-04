#!/usr/bin/env python3
"""Round-7 P0/P1 audit regression suite covering Report C & Report A remediations."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any
import unittest

import numpy as np
from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "server", ROOT / "vision_base"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import smart_duplex_embodied_server as emb_srv  # noqa: E402
import smart_duplex_vision_server as vis_srv  # noqa: E402
import vision_perception as vis_perc  # noqa: E402
from embodied_skill_runtime import (  # noqa: E402
    AsyncPreemptibleOrchestrator,
    CloudPlannerClient,
    DAGNode,
    HardwareStateBlackboard,
    MockRobotHAL,
    ProactiveController,
    TaskFrame,
    VisionPerceptionEngineV2,
    WorldBlackboard,
    WorldGraphStore,
    strip_private_summary_fields,
)
from embodied_skill_runtime.voiceprint_fusion import AudioVisualIdentityFusion  # noqa: E402


class _StubEngine:
    def __init__(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self.loop = loop
        self.cpu_exec = ThreadPoolExecutor(max_workers=2)
        self.control_exec = ThreadPoolExecutor(max_workers=1)
        self.orch_exec = ThreadPoolExecutor(max_workers=2)
        self.vision_exec = ThreadPoolExecutor(max_workers=1)
        self.proactive_exec = ThreadPoolExecutor(max_workers=1)
        self.fast_gpu_exec = ThreadPoolExecutor(max_workers=1)
        self.active_sessions: set[Any] = set()
        self.voiceprint = None
        self.vision = None
        self.qwen_model = "dummy-qwen"
        self.qwen_voice = "Tina"
        self.qwen_api_key = "dummy-key"
        self.qwen_url = "ws://127.0.0.1:1/dummy"
        self.qwen_system_prompt = "dummy prompt"

    def shutdown(self) -> None:
        for ex in (self.cpu_exec, self.control_exec, self.orch_exec, self.vision_exec, self.proactive_exec, self.fast_gpu_exec):
            ex.shutdown(wait=False)

    def new_pvad_session(self) -> Any:
        return None

    def transcribe_sv(self, wav_f32: Any) -> tuple[str, list[str]]:
        return "停下", ["NEUTRAL", "Speech"]

    def predict_eou(self, text: str) -> float:
        return 0.95

    def classify_gate_5state(self, **kwargs: Any):
        return "C", {"C": 0.92, "K": 0.02, "B": 0.01, "W": 0.01, "R": 0.04}, 1.0


def _make_jpeg_bytes(w: int, h: int) -> bytes:
    im = Image.new("RGB", (w, h), (120, 80, 60))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=70)
    return buf.getvalue()


async def _recv_until_ready(ws: Any, limit: int = 12) -> dict[str, Any]:
    for _ in range(limit):
        msg = await ws.receive_json(timeout=3.0)
        if msg.get("type") == "ready":
            return msg
    raise AssertionError("Did not receive ready frame")


class TestR7MemoryPerceptionAndDaemon(unittest.TestCase):
    def test_strip_private_fields_strips_pending_fusion_writes(self) -> None:
        raw = {
            "scene": "单人",
            "n_people": 1,
            "_pending_fusion_writes": [{"type": "enroll", "person_id": "per_alice"}],
            "_internal_secret": 123,
        }
        cleaned = strip_private_summary_fields(raw)
        self.assertNotIn("_pending_fusion_writes", cleaned)
        self.assertNotIn("_internal_secret", cleaned)
        self.assertEqual(cleaned["scene"], "单人")

    def test_deferred_voiceprint_stitcher_and_reset_fencing(self) -> None:
        class _DummyVP:
            available = True
            def extract_embedding(self, pcm: Any, *, sr: int = 16000, **kwargs: Any) -> dict[str, Any]:
                return {
                    "embedding": [1.0, 0.0, 0.0, 0.0],
                    "voiced_pcm": list(pcm),
                    "voiced_dur_s": 0.4,
                    "f0_hz": 180.0,
                    "intervals": [(0.0, 0.4)],
                    "ms": 0.5,
                }

        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(db_path=Path(td) / "wg_vp.db")
            try:
                fusion = AudioVisualIdentityFusion(wg=wg, vp_engine=_DummyVP())  # type: ignore[arg-type]
                pcm = [0.15 if (i % 40) < 20 else -0.15 for i in range(4800)]
                vis = {
                    "n_people": 1,
                    "scene": "单人",
                    "faces": [{"anon_id": "anon_1", "pose": "正视", "lip": "同步", "confidence": 0.9, "bbox": [10, 10, 90, 90]}],
                }
                before_anon = dict(fusion._anon_voice)
                out = fusion.fuse_utterance(pcm_f32=pcm, vis_summary=vis, apply_writes=False)
                self.assertEqual(dict(fusion._anon_voice), before_anon)
                self.assertEqual(len(fusion.stitcher._buffers), 0)
                pending = out.get("_pending_fusion_writes") or []
                fusion.commit_fusion_writes(
                    pending,
                    expected_mem_reset_gen=wg.get_reset_epoch_generation(),
                    stale_check=lambda: True,
                )
                self.assertEqual(dict(fusion._anon_voice), before_anon)
            finally:
                wg.close()

    def test_jpeg_dimension_cap_enforced_in_both_perceptions(self) -> None:
        oversized = _make_jpeg_bytes(2200, 16)
        onnx_dir = ROOT / "assets" / "models" / "vision_onnx"
        v1 = vis_perc.VisionPerceptionEngine(onnx_dir)
        with self.assertRaises(ValueError) as c1:
            v1.analyze_jpeg(oversized)
        self.assertIn("image_dimensions_too_large", str(c1.exception))
        v2 = VisionPerceptionEngineV2(onnx_dir)
        with self.assertRaises(ValueError) as c2:
            v2.analyze_jpeg(oversized)
        self.assertIn("image_dimensions_too_large", str(c2.exception))

    def test_autonomy_grant_foreign_overwrite_and_fts_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(db_path=Path(td) / "wg_mem.db")
            try:
                wg.upsert_person("Alice", embedding=[1.0, 0.0, 0.0, 0.0], person_id="per_alice_g", caller_role="user", caller_principal_id="alice")
                r1 = wg.upsert_autonomy_grant(
                    "night_light",
                    "晚上十点关客厅灯",
                    allowed_tools=["iot_set_device"],
                    room_scope="客厅",
                    person_id="per_alice_g",
                    caller_role="user",
                    caller_principal_id="alice",
                )
                self.assertTrue(r1.get("ok"), r1)
                r2 = wg.upsert_autonomy_grant(
                    "night_light",
                    "晚上十点开客厅灯",
                    allowed_tools=["iot_set_device"],
                    room_scope="客厅",
                    caller_role="user",
                    caller_principal_id="bob",
                )
                self.assertTrue(r2.get("ok"), r2)
                alice_grants = wg.list_autonomy_grants(caller_role="user", caller_principal_id="alice")
                bob_grants = wg.list_autonomy_grants(caller_role="user", caller_principal_id="bob")
                self.assertEqual([(g["scope_key"], g["description"]) for g in alice_grants], [("night_light", "晚上十点关客厅灯")])
                self.assertEqual([(g["scope_key"], g["description"]) for g in bob_grants], [("night_light", "晚上十点开客厅灯")])
                ep_id = wg.add_episode("alice 喜欢把客厅调暗看电影", room_name="客厅", actors=["alice"], pets=[])
                self.assertTrue(ep_id)
                if wg._fts5_enabled:
                    with wg._lock:
                        wg._rebuild_fts_locked()
                    hits = wg.search_episodes("电影")
                    self.assertTrue(any("电影" in str(h.get("summary") or "") for h in hits), hits)
            finally:
                wg.close()

    def test_private_reminder_owner_isolation_and_set_owned_person_ids(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(db_path=Path(td) / "wg_rem.db")
            try:
                wg.upsert_person("Alice", embedding=[1.0, 0.0, 0.0, 0.0], person_id="per_alice", caller_role="user", caller_principal_id="user_a")
                wg.upsert_person("Bob", embedding=[0.0, 1.0, 0.0, 0.0], person_id="per_bob", caller_role="user", caller_principal_id="user_b")
                owned = wg.resolve_owned_person_ids("user_a")
                self.assertIsInstance(owned, set)
                self.assertIn("per_alice", owned)

                due_at = time.time() - 5.0
                r_add = wg.add_reminder(
                    "吃药",
                    due_at=due_at,
                    target_person_id="per_alice",
                    caller_role="user",
                    caller_principal_id="user_a",
                )
                self.assertTrue(r_add.get("ok"), r_add)
                rem_id = r_add["reminder_id"]
                claimed_bob = wg.claim_due_reminders(now=time.time(), allowed_owner_ids={"per_bob", "user_b"})
                self.assertEqual(claimed_bob, [])
                bb = WorldBlackboard(hw=HardwareStateBlackboard(), wg=wg)
                pc = ProactiveController(wg=wg, bb=bb)
                delivered_bob = pc.poll_due_reminders(present_persons=["per_bob"], owner_principal_id="user_b", owner_principal_role="user")
                self.assertEqual(delivered_bob, [])
                active_after_bob = wg.list_reminders(status="ACTIVE")
                self.assertTrue(any(r.get("reminder_id") == rem_id for r in active_after_bob))
                delivered_alice = pc.poll_due_reminders(present_persons=["per_alice"], owner_principal_id="user_a", owner_principal_role="user")
                self.assertEqual(len(delivered_alice), 1)
                self.assertIn("decision", delivered_alice[0])
                fired_after_alice = wg.list_reminders(status="FIRED")
                self.assertTrue(any(r.get("reminder_id") == rem_id for r in fired_after_alice))
            finally:
                wg.close()


class TestR7OrchestratorAndResetIsolation(unittest.TestCase):
    def test_cross_principal_frame_isolation_and_reset_finally_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(db_path=Path(td) / "wg_orch.db")
            bb = WorldBlackboard(hw=HardwareStateBlackboard(), wg=wg)
            hal = MockRobotHAL(speed_scale=0.02)
            orch = AsyncPreemptibleOrchestrator(
                hal=hal, wg=wg, bb=bb, hw_bb=HardwareStateBlackboard(), llm=CloudPlannerClient()
            )
            try:
                f_bob = TaskFrame(
                    frame_id="tf_bob",
                    original_utterance="巡逻客厅",
                    pause_reason="USER_PAUSE",
                    status="SUSPENDED",
                    checkpoints={"_caller": {"role": "user", "principal_id": "bob"}},
                )
                f_bob_await = TaskFrame(
                    frame_id="tf_bob_await",
                    original_utterance="打开书房灯",
                    pause_reason="SLOT_CLARIFY",
                    status="AWAITING_CONFIRM",
                    checkpoints={"_caller": {"role": "user", "principal_id": "bob"}},
                )
                bb.push_task_frame(f_bob)
                bb.push_task_frame(f_bob_await)

                demoted = bb.demote_awaiting_frames_to_dormant(frame_predicate=lambda fr: fr.frame_id != "tf_bob_await")
                self.assertEqual(demoted, [])
                self.assertEqual(f_bob_await.status, "AWAITING_CONFIRM")

                orch.nodes["n_bob_run"] = DAGNode(
                    id="n_bob_run",
                    tool="move_to_room",
                    title="去客厅",
                    args={"room": "客厅"},
                    depends_on=[],
                    resources=["chassis"],
                    epoch_id=orch.epoch_id,
                    status="RUNNING",
                    caller_role="user",
                    caller_principal_id="bob",
                )
                orch.node_order.append("n_bob_run")
                r_pause = orch._execute_pause_current("先暂停", caller_role="user", caller_principal_id="alice")
                self.assertFalse(r_pause.get("ok"))
                self.assertTrue(r_pause.get("forbidden"), r_pause)

                r_cancel = orch._execute_cancel_all("全部取消", caller_role="user", caller_principal_id="alice")
                self.assertTrue(r_cancel.get("forbidden"))
                self.assertIn("无权取消", str(r_cancel.get("error") or ""))
                self.assertEqual(f_bob.status, "SUSPENDED")

                r_drop = orch._execute_drop_resumable("不用恢复了", caller_role="user", caller_principal_id="alice")
                self.assertFalse(r_drop.get("ok"))

                f_bob.status = "DORMANT"
                bb.wg.upsert_task_frame(f_bob)
                r_res = orch._execute_resume_frame(f_bob, "继续巡逻", caller_role="user", caller_principal_id="alice")
                self.assertFalse(r_res.get("ok"))
                self.assertEqual(f_bob.status, "DORMANT")

                wg.upsert_person("Alice", embedding=[1.0, 0.0, 0.0, 0.0], person_id="per_alice_set", caller_role="user", caller_principal_id="alice")
                node_mem = DAGNode(
                    id="nm1",
                    tool="memory_upsert",
                    title="记住口味偏好",
                    args={"domain": "person", "key": "口味", "value": "不吃辣"},
                    depends_on=[],
                    resources=[],
                    epoch_id=1,
                    caller_role="user",
                    caller_principal_id="alice",
                    origin_mem_reset_gen=wg.get_reset_epoch_generation(),
                )
                out_mem = orch._execute_node_work(node_mem)
                self.assertTrue(out_mem.get("ok"), out_mem)

                orig_clear = wg.reset_learned_memory
                def _boom(**kwargs):
                    raise RuntimeError("disk_boom")
                wg.reset_learned_memory = _boom  # type: ignore[method-assign]
                try:
                    with self.assertRaises(RuntimeError):
                        orch.reset_runtime(clear_persistent_memory=True)
                finally:
                    wg.reset_learned_memory = orig_clear  # type: ignore[method-assign]
                self.assertFalse(bb._resetting, "finish_reset_runtime failed to clear _resetting in finally!")
                bb.set_task_state("IDLE", "ok_after_failed_reset")
                self.assertEqual(bb.snapshot()["task_detail"], "ok_after_failed_reset")
            finally:
                orch.shutdown()
                wg.close()

    def test_planner_working_card_caller_scoping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(db_path=Path(td) / "wg_plan.db")
            try:
                wg.upsert_person("Alice", embedding=[1.0, 0.0, 0.0, 0.0], person_id="per_alice_c", caller_role="user", caller_principal_id="alice")
                r = wg.upsert_autonomy_grant(
                    "alice_secret_grant",
                    "alice secret rule",
                    allowed_tools=["iot_set_device"],
                    room_scope="书房",
                    person_id="per_alice_c",
                    caller_role="user",
                    caller_principal_id="alice",
                )
                self.assertTrue(r.get("ok"), r)
                card_bob = wg.build_working_card(role="user", principal_id="bob")
                self.assertNotIn("alice secret rule", json.dumps(card_bob, ensure_ascii=False))
                card_alice = wg.build_working_card(role="user", principal_id="alice")
                self.assertIn("alice secret rule", json.dumps(card_alice, ensure_ascii=False))
            finally:
                wg.close()


class TestR7ServerAuthCsrfResetAndDuplex(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_open_up = emb_srv.EmbodiedDuplexSession.open_upstream
        self._orig_close_up = emb_srv.EmbodiedDuplexSession.close_upstream

        async def _noop_open_up(self_s: Any, **_expected: Any) -> None:
            return None

        async def _noop_close_up(self_s: Any) -> None:
            return None

        emb_srv.EmbodiedDuplexSession.open_upstream = _noop_open_up  # type: ignore[method-assign]
        emb_srv.EmbodiedDuplexSession.close_upstream = _noop_close_up  # type: ignore[method-assign]
        self.engine = _StubEngine(loop=asyncio.get_running_loop())
        self.hub = emb_srv.EmbodiedRuntimeHub(
            hal=MockRobotHAL(speed_scale=0.02),
            db_path=Path(self._tmp.name) / "srv_r7.sqlite",
            auth_store_path=Path(self._tmp.name) / ".auth_tokens.json",
        )
        self.app = emb_srv.create_embodied_app(self.engine, self.hub)  # type: ignore[arg-type]
        self.server = TestServer(self.app)
        self.client = TestClient(self.server)
        await self.client.start_server()
        self.origin = str(self.server.make_url("")).rstrip("/")
        self.user_hdr = {"Authorization": f"Bearer {self.hub.auth.api_token}"}
        self.admin_hdr = {
            "Authorization": f"Bearer {self.hub.auth.api_token}",
            "X-Admin-Token": self.hub.auth.admin_token,
        }

    async def asyncTearDown(self) -> None:
        try:
            await self.client.close()
        finally:
            emb_srv.EmbodiedDuplexSession.open_upstream = self._orig_open_up  # type: ignore[method-assign]
            emb_srv.EmbodiedDuplexSession.close_upstream = self._orig_close_up  # type: ignore[method-assign]
            self.hub.shutdown(engine=self.engine)
            self.engine.shutdown()
            self._tmp.cleanup()

    async def test_01_cookie_csrf_logout_503_and_cross_instance_revocation(self) -> None:
        r_lin = await self.client.post("/api/auth/login", json={"token": self.hub.auth.api_token})
        self.assertEqual(r_lin.status, 200)
        d_lin = await r_lin.json()
        self.assertEqual(d_lin.get("principal_id"), "api_user")
        ck_morsel = r_lin.cookies.get(self.hub.auth.COOKIE_NAME)
        self.assertIsNotNone(ck_morsel)
        ck_hdr = f"{self.hub.auth.COOKIE_NAME}={ck_morsel.value}"

        s_r7 = emb_srv.EmbodiedDuplexSession.__new__(emb_srv.EmbodiedDuplexSession)
        s_r7.session_id = "r7_csrf_sess"
        s_r7.principal_id = "api_user"
        s_r7.closed = True
        s_r7._arbiter_heap = []
        self.engine.active_sessions.add(s_r7)
        try:
            for ep, payload in (
                ("/api/reset", {"scope": "session", "session_id": "r7_csrf_sess"}),
                ("/api/utterance", {"text": "你好", "async_mode": False}),
                ("/api/auth/logout", {}),
            ):
                r_no_orig = await self.client.post(ep, json=payload, headers={"Cookie": ck_hdr})
                self.assertEqual(r_no_orig.status, 403, f"Expected 403 without Origin on {ep}, got {r_no_orig.status}")
                r_evil = await self.client.post(ep, json=payload, headers={"Cookie": ck_hdr, "Origin": "https://evil.example"})
                self.assertEqual(r_evil.status, 403, f"Expected 403 foreign Origin on {ep}, got {r_evil.status}")

            r_ok = await self.client.post("/api/reset", json={"scope": "session", "session_id": "r7_csrf_sess"}, headers={"Cookie": ck_hdr, "Origin": self.origin})
            self.assertEqual(r_ok.status, 200)
            r_bearer = await self.client.post("/api/reset", json={"scope": "session", "session_id": "r7_csrf_sess"}, headers=self.user_hdr)
            self.assertEqual(r_bearer.status, 200)
        finally:
            self.engine.active_sessions.discard(s_r7)

        mgr2 = emb_srv.EmbodiedAuthManager(token_store_path=Path(self._tmp.name) / ".auth_tokens.json")
        try:
            pid2, role2, *_ = mgr2.verify_session_cookie_with_meta(ck_morsel.value)
            self.assertEqual((pid2, role2), ("api_user", "user"))
            ok_rev, _ = self.hub.auth.revoke_cookie_with_jti(ck_morsel.value)
            self.assertTrue(ok_rev)
            self.assertIsNone(mgr2.verify_session_cookie_with_meta(ck_morsel.value)[0])
        finally:
            if mgr2._rev_conn is not None:
                mgr2._rev_conn.close()

        r_lin2 = await self.client.post("/api/auth/login", json={"token": self.hub.auth.api_token})
        ck2 = r_lin2.cookies.get(self.hub.auth.COOKIE_NAME).value
        orig_rev = self.hub.auth.revoke_cookie_with_jti
        self.hub.auth.revoke_cookie_with_jti = lambda _c: (False, "storage_error")  # type: ignore[method-assign]
        try:
            r_lo_fail = await self.client.post("/api/auth/logout", headers={"Cookie": f"{self.hub.auth.COOKIE_NAME}={ck2}", "Origin": self.origin})
            self.assertEqual(r_lo_fail.status, 503)
        finally:
            self.hub.auth.revoke_cookie_with_jti = orig_rev  # type: ignore[method-assign]
        r_lo_ok = await self.client.post("/api/auth/logout", headers={"Cookie": f"{self.hub.auth.COOKIE_NAME}={ck2}", "Origin": self.origin})
        self.assertEqual(r_lo_ok.status, 200)

    async def test_02_session_scoped_reset_debug_cap_register_guard_and_ws_cap(self) -> None:
        r_big = await self.client.post(
            "/classify_debug",
            json={"utterance": "hi", "user_prompt": "x" * 5000},
            headers=self.user_hdr,
        )
        self.assertEqual(r_big.status, 400)

        r_reg_bad = await self.client.post("/api/persons/register", json={"name": "Alice"}, headers=self.admin_hdr)
        self.assertEqual(r_reg_bad.status, 400)
        r_reg_bad2 = await self.client.post("/api/persons/register", json={"name": "Alice", "use_live_view": True}, headers=self.admin_hdr)
        self.assertEqual(r_reg_bad2.status, 400)

        r_mem = await self.client.get("/api/memory", headers=self.user_hdr)
        self.assertEqual(r_mem.status, 200)
        d_mem = await r_mem.json()
        self.assertIn("memory_generation", d_mem)
        self.assertIn("reset_generation", d_mem)

        old_cap = os.environ.get("EMBODIED_MAX_WS_SESSIONS")
        os.environ["EMBODIED_MAX_WS_SESSIONS"] = "2"
        app_cap = emb_srv.create_embodied_app(self.engine, self.hub)  # type: ignore[arg-type]
        ws1 = ws2 = None
        try:
            async with TestClient(TestServer(app_cap)) as cap_cli:
                ws1 = await cap_cli.ws_connect("/ws", headers=self.user_hdr)
                rdy1 = await _recv_until_ready(ws1)
                sid1 = rdy1["session_id"]
                ws2 = await cap_cli.ws_connect("/ws", headers=self.user_hdr)
                rdy2 = await _recv_until_ready(ws2)
                sid2 = rdy2["session_id"]
                self.assertNotEqual(sid1, sid2)

                r_3rd = await cap_cli.get("/ws", headers=self.user_hdr)
                self.assertEqual(r_3rd.status, 503)

                r_rst1 = await cap_cli.post("/api/reset", json={"scope": "session", "session_id": sid1}, headers=self.user_hdr)
                d_rst1 = await r_rst1.json()
                self.assertEqual(r_rst1.status, 200)
                self.assertFalse(d_rst1.get("shared_runtime_reset"), d_rst1)

                sess1 = self.hub.get_session_by_id(sid1)
                self.assertIsNotNone(sess1)
                sess1.principal_id = "other_user"  # type: ignore[union-attr]
                r_rst_for = await cap_cli.post("/api/reset", json={"scope": "session", "session_id": sid1}, headers=self.user_hdr)
                self.assertEqual(r_rst_for.status, 403)
                await ws1.close()
                await ws2.close()
        finally:
            if old_cap is None:
                os.environ.pop("EMBODIED_MAX_WS_SESSIONS", None)
            else:
                os.environ["EMBODIED_MAX_WS_SESSIONS"] = old_cap

    async def test_03_idle_mute_expiry_live_motion_stop_and_cookie_stale(self) -> None:
        ws = await self.client.ws_connect("/ws", headers=self.user_hdr)
        try:
            rdy = await _recv_until_ready(ws)
            sid = rdy["session_id"]
            sess = self.hub.get_session_by_id(sid)
            self.assertIsNotNone(sess)
            assert sess is not None

            sess._set_voice_muted(True, mode="temporary", ttl_s=0.08)
            self.assertTrue(sess._is_voice_muted_now())
            await asyncio.sleep(0.18)
            self.assertFalse(sess._is_voice_muted_now(), "Idle temporary mute did not expire automatically!")

            sess._set_voice_muted(True, mode="persistent")
            self.hub.hal.is_moving = lambda: True  # type: ignore[method-assign]
            orig_reflex = self.hub.orch.handle_reflex_signal
            reflex_calls: list[str] = []
            self.hub.orch.handle_reflex_signal = lambda sig, **kw: (reflex_calls.append(sig), orig_reflex(sig, **kw))[1]  # type: ignore[method-assign]
            try:
                await ws.send_json({"type": "text_utterance", "text": "停下！"})
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not reflex_calls:
                    await asyncio.sleep(0.03)
                self.assertIn("STOP_CHASSIS", reflex_calls, "Emergency chassis stop while hal.is_moving()=True did not bypass mute!")
            finally:
                self.hub.orch.handle_reflex_signal = orig_reflex  # type: ignore[method-assign]

            r_lin = await self.client.post("/api/auth/login", json={"token": self.hub.auth.api_token})
            ck_val = r_lin.cookies.get(self.hub.auth.COOKIE_NAME).value
            pid, role, jti, exp_ts, cver = self.hub.auth.verify_session_cookie_with_meta(ck_val)
            self.assertEqual((pid, role), ("api_user", "user"))
            sess.auth_jti = jti
            sess.auth_expires_at = float(exp_ts)
            sess.principal_role = str(role)
            sess.auth_cred_version = str(cver)
            turn = vis_srv.TurnPlayback(turn_id=9, reset_generation=0, session_reset_gen=sess.session_reset_gen)
            self.assertFalse(sess._is_turn_stale(turn))
            self.hub.auth.revoke_cookie_with_jti(ck_val)
            self.assertTrue(sess._is_turn_stale(turn), "Revoked session cookie did not mark active turn stale!")
        finally:
            await ws.close()

    async def test_04_vision_incomplete_terminal_error_and_turn_generating_cleanup(self) -> None:
        class _FakeWS:
            def __init__(self) -> None:
                self.closed = False
                self.sent: list[dict[str, Any]] = []
            async def send_json(self, payload: dict[str, Any]) -> None:
                self.sent.append(dict(payload))

        class _FakeRxWs:
            def __init__(self, events: list[dict[str, Any]]) -> None:
                self._events = list(events)
                self.closed = False
                self.sent: list[dict[str, Any]] = []
            async def send_json(self, payload: dict[str, Any]) -> None:
                self.sent.append(dict(payload))
            def __aiter__(self):
                return self
            async def __anext__(self):
                if not self._events:
                    raise StopAsyncIteration
                ev = self._events.pop(0)
                return type("Msg", (), {"type": WSMsgType.TEXT, "data": json.dumps(ev)})()

        fake_ws = _FakeWS()
        vs = vis_srv.DuplexSession(ws=fake_ws, engine=self.engine, loop=asyncio.get_running_loop(), video_enabled=True)  # type: ignore[arg-type]
        turn = vis_srv.TurnPlayback(turn_id=5, reset_generation=0, session_reset_gen=vs.session_reset_gen)
        rx = _FakeRxWs([
            {"type": "response.created", "response": {"id": "resp_inc"}},
            {"type": "response.done", "response": {"id": "resp_inc", "status": "incomplete"}},
        ])
        vs.qwen_ws = rx  # type: ignore[assignment]
        vs._qwen_conn_gen = 1
        vs._qwen_active_conn_gen = 1
        vs._active_turn_conn_gen = 1
        vs._active_turn_attempt_id = 1
        vs._active_turn_response_id = "resp_inc"
        vs.current_turn = turn
        async def _fake_ensure_up(*, expected_turn: Any = None) -> int:
            return 1
        vs.ensure_upstream = _fake_ensure_up  # type: ignore[method-assign]
        rx_task = asyncio.create_task(vs._qwen_rx_loop(rx, conn_gen=1))  # type: ignore[arg-type]
        try:
            await vs._run_turn_pipeline(turn, np.zeros(3200, dtype=np.float32), "看看", [])
            err_frames = [m for m in fake_ws.sent if m.get("type") == "error"]
            end_frames = [m for m in fake_ws.sent if m.get("type") == "turn_end"]
            self.assertTrue(err_frames, f"Expected terminal error frame on incomplete response, got {fake_ws.sent}")
            self.assertTrue(err_frames[-1].get("terminal"))
            self.assertFalse(end_frames, f"Unexpected turn_end after incomplete response: {end_frames}")
            self.assertFalse(turn.generating, "turn.generating stayed True after incomplete error!")
        finally:
            rx_task.cancel()
            await asyncio.gather(rx_task, return_exceptions=True)
            vs.closed = True


if __name__ == "__main__":
    unittest.main()
