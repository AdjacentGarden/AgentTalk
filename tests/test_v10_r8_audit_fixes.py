#!/usr/bin/env python3
"""Round-8 P0/P1 audit regression suite covering Slices A, B, and C."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "server", ROOT / "vision_base"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import smart_duplex_embodied_server as emb_srv  # noqa: E402
from scripts import https_proxy_18428 as proxy_mod  # noqa: E402
from embodied_skill_runtime import (  # noqa: E402
    HardwareStateBlackboard,
    IntentRouter,
    MockRobotHAL,
    ScopedCleanupGuard,
    WorldBlackboard,
    WorldGraphStore,
    parse_natural_identity_intent,
)


class _StubEngine:
    def __init__(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self.loop = loop
        self.cpu_exec = ThreadPoolExecutor(max_workers=2)
        self.control_exec = ThreadPoolExecutor(max_workers=1)
        self.fast_gpu_exec = ThreadPoolExecutor(max_workers=1)
        self.vision_exec = ThreadPoolExecutor(max_workers=1)
        self.proactive_exec = ThreadPoolExecutor(max_workers=1)
        self.orch_exec = ThreadPoolExecutor(max_workers=2)
        self.active_sessions: set[Any] = set()
        self.qwen_model = "stub-qwen"
        self.qwen_voice = "Chelsie"

        class _StubVision:
            def analyze_jpeg(self, _raw: bytes, force_reid: bool = True) -> dict[str, Any]:
                return {"faces": [], "img_w": 640}

        self.vision = _StubVision()

    def classify_user_prompt(self, user_prompt: str, valid_idx: list[int] | None = None):
        return "C", {"C": 0.9, "K": 0.05, "B": 0.01, "W": 0.01, "R": 0.03}, 1.0

    def classify_gate_5state(self, **kw: Any):
        text = str(kw.get("text") or "")
        if len(text) > 2048:
            raise ValueError("utterance exceeds limit")
        k_score = 0.92 if any(w in text for w in ("开", "关", "停", "继续", "暂停")) else 0.08
        lbl = "K" if k_score > 0.5 else "C"
        return lbl, {"C": round(1.0 - k_score, 3), "K": k_score, "B": 0.0, "W": 0.0, "R": 0.0}, 1.0

    def shutdown(self) -> None:
        for ex in (self.cpu_exec, self.control_exec, self.fast_gpu_exec, self.vision_exec, self.proactive_exec, self.orch_exec):
            ex.shutdown(wait=False)


class TestR8ServerAndMemoryFixes(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.loop = asyncio.get_running_loop()
        self.engine = _StubEngine(loop=self.loop)
        self.hub = emb_srv.EmbodiedRuntimeHub(
            hal=MockRobotHAL(speed_scale=0.02),
            db_path=Path(self._tmp.name) / "wm.sqlite3",
            auth_store_path=Path(self._tmp.name) / ".auth_tokens.json",
        )
        self.app = emb_srv.create_embodied_app(self.engine, self.hub)
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()
        self.origin = str(self.client.make_url("/")).rstrip("/")
        self.user_hdr = {"Authorization": f"Bearer {self.hub.auth.api_token}"}
        self.admin_hdr = {"X-Admin-Token": self.hub.auth.admin_token}

    async def asyncTearDown(self) -> None:
        try:
            await self.client.close()
        finally:
            self.hub.shutdown(engine=self.engine)
            self.engine.shutdown()
            self._tmp.cleanup()

    async def test_01_c_p0_01_login_csrf_json_and_origin(self) -> None:
        r_415 = await self.client.post(
            "/api/auth/login",
            data=json.dumps({"token": self.hub.auth.api_token}),
            headers={"Content-Type": "text/plain"},
        )
        self.assertEqual(r_415.status, 415)

        r_evil_orig = await self.client.post(
            "/api/auth/login",
            json={"token": self.hub.auth.api_token},
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(r_evil_orig.status, 403)

        r_evil_ref = await self.client.post(
            "/api/auth/login",
            json={"token": self.hub.auth.api_token},
            headers={"Referer": "https://evil.example/form.html"},
        )
        self.assertEqual(r_evil_ref.status, 403)

        r_sfs = await self.client.post(
            "/api/auth/login",
            json={"token": self.hub.auth.api_token},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(r_sfs.status, 403)

        r_ok = await self.client.post(
            "/api/auth/login",
            json={"token": self.hub.auth.api_token},
            headers={"Origin": self.origin, "Sec-Fetch-Site": "same-origin"},
        )
        self.assertEqual(r_ok.status, 200)
        self.assertIn(self.hub.auth.COOKIE_NAME, r_ok.cookies)

    async def test_02_c_p0_02_cross_instance_revocation_sync(self) -> None:
        tok_path = Path(self._tmp.name) / ".shared_auth.json"
        rev_path = Path(self._tmp.name) / ".shared_rev.sqlite3"
        mgr_a = emb_srv.EmbodiedAuthManager(token_store_path=tok_path, revocation_db_path=rev_path)
        mgr_b = emb_srv.EmbodiedAuthManager(token_store_path=tok_path, revocation_db_path=rev_path)
        try:
            _, ck_x = mgr_a.issue_session_cookie("api_user", "user")
            _, ck_y = mgr_a.issue_session_cookie("admin", "admin")
            ok_x, _ = mgr_b.revoke_cookie_with_jti(ck_x)
            self.assertTrue(ok_x)
            # Instance A now revokes a DIFFERENT cookie Y before ever observing B's write!
            ok_y, _ = mgr_a.revoke_cookie_with_jti(ck_y)
            self.assertTrue(ok_y)
            self.assertIsNone(mgr_a.verify_session_cookie_with_meta(ck_x)[0])
            self.assertIsNone(mgr_a.verify_session_cookie_with_meta(ck_y)[0])
        finally:
            if mgr_a._rev_conn is not None:
                mgr_a._rev_conn.close()
            if mgr_b._rev_conn is not None:
                mgr_b._rev_conn.close()

    async def test_03_c_p0_03_p1_10_stale_mem_reset_gen_409(self) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (120, 120), (180, 150, 130)).save(buf, format="JPEG")
        import base64
        b64_img = base64.b64encode(buf.getvalue()).decode("ascii")

        def _racy_analyze(_raw: bytes, force_reid: bool = True):
            self.hub.orch.reset_runtime(clear_persistent_memory=True, clear_persons=True)
            return {
                "faces": [{"bbox": [10, 10, 110, 110], "area": 10000.0, "face_px": 100.0, "yaw_deg": 0.0, "embedding": [1.0, 0.0, 0.0, 0.0]}],
                "img_w": 120,
            }

        orig_analyze = self.engine.vision.analyze_jpeg
        self.engine.vision.analyze_jpeg = _racy_analyze  # type: ignore[method-assign]
        try:
            r_reg = await self.client.post(
                "/api/persons/register",
                headers=self.admin_hdr,
                json={"name": "StaleFace", "image_b64": b64_img},
            )
            self.assertEqual(r_reg.status, 409)
            self.assertEqual(self.hub.wg.list_persons(), [])
        finally:
            self.engine.vision.analyze_jpeg = orig_analyze  # type: ignore[method-assign]

        orig_enq = self.hub.enqueue_memory_event
        self.hub.enqueue_memory_event = lambda *a, **kw: 0  # type: ignore[method-assign]
        try:
            r_ev = await self.client.post(
                "/api/memory/event",
                headers=self.admin_hdr,
                json={"event_type": "note", "payload": {"text": "test"}},
            )
            self.assertEqual(r_ev.status, 409)
            dev = await r_ev.json()
            self.assertFalse(dev.get("ok"))
            self.assertEqual(dev.get("event_id"), 0)
        finally:
            self.hub.enqueue_memory_event = orig_enq  # type: ignore[method-assign]

    async def test_04_c_p0_08_p1_02_p1_07_scoping_reset_and_classify_debug(self) -> None:
        # C P0-08: Non-admin /api/state scrubs foreign running_tasks in hardware.runtime
        orig_snap = self.hub.hw_bb.snapshot
        self.hub.hw_bb.snapshot = lambda: {  # type: ignore[method-assign]
            **orig_snap(),
            "runtime": {"running_tasks": [{"id": "n_foreign", "title": "秘密任务"}]},
        }
        try:
            r_st = await self.client.get("/api/state", headers=self.user_hdr)
            self.assertEqual(r_st.status, 200)
            dst = await r_st.json()
            self.assertEqual((dst.get("hardware") or {}).get("runtime", {}).get("running_tasks"), [])
        finally:
            self.hub.hw_bb.snapshot = orig_snap  # type: ignore[method-assign]

        # C P1-02: session scope requires active session_id; shared requires admin
        r_no_sid = await self.client.post("/api/reset", headers=self.admin_hdr, json={"scope": "session"})
        self.assertEqual(r_no_sid.status, 400)
        r_bad_sid = await self.client.post("/api/reset", headers=self.user_hdr, json={"scope": "session", "session_id": "nonexistent"})
        self.assertEqual(r_bad_sid.status, 400)
        r_user_shared = await self.client.post("/api/reset", headers=self.user_hdr, json={"scope": "shared"})
        self.assertEqual(r_user_shared.status, 403)
        r_adm_shared = await self.client.post("/api/reset", headers=self.admin_hdr, json={"scope": "shared"})
        self.assertEqual(r_adm_shared.status, 200)

        # C P1-07: huge tags capped before formatting and prompt stays <= 4096 chars
        r_dbg = await self.client.post(
            "/classify_debug",
            headers=self.user_hdr,
            json={"utterance": "打开灯", "tags": ["TAG_" + ("x" * 120) for _ in range(150)]},
        )
        self.assertEqual(r_dbg.status, 200)
        ddbg = await r_dbg.json()
        self.assertLessEqual(len(ddbg.get("user_prompt") or ""), 4096)


class TestR8MemoryAndSafetyUnits(unittest.TestCase):
    def test_05_c_p1_04_p1_08_snapshot_gen_and_no_episode_crowdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wg = WorldGraphStore(Path(tmp) / "wg.sqlite3")
            try:
                wg.upsert_person("Alice", embedding=[1.0, 0.0, 0.0, 0.0], person_id="p_alice")
                wg.upsert_person("Bob", embedding=[0.0, 1.0, 0.0, 0.0], person_id="p_bob")
                wg.add_episode("Alice喜欢早起喝黑咖啡", kind="dialogue", actors=["p_alice"], importance=0.5)
                for i in range(110):
                    wg.add_episode(f"Bob第{i}次喝咖啡记录", kind="dialogue", actors=["p_bob"], importance=0.95)

                rec_a = wg.list_recent_episodes(limit=5, allowed_actors=["p_alice"])
                self.assertEqual(len(rec_a), 1)
                self.assertIn("Alice", rec_a[0]["summary"])

                srch_fts = wg.search_episodes("咖啡", limit=5, allowed_actors=["p_alice"])
                self.assertEqual(len(srch_fts), 1)
                self.assertIn("Alice", srch_fts[0]["summary"])

                orig_fts = wg._fts5_enabled
                wg._fts5_enabled = False
                try:
                    srch_like = wg.search_episodes("咖啡", limit=5, allowed_actors=["p_alice"])
                    self.assertEqual(len(srch_like), 1)
                finally:
                    wg._fts5_enabled = orig_fts

                (res_eps, _), snap_g = wg.read_snapshot_with_gen(lambda: (wg.list_recent_episodes(limit=2), 1))
                self.assertEqual(len(res_eps), 2)
                self.assertEqual(snap_g, wg.get_memory_generation())
            finally:
                wg.close()

    def test_06_a_b_identity_intent_bind_reset_safety_and_proxy_bounds(self) -> None:
        from typing import Any  # noqa: F401
        self.assertEqual(parse_natural_identity_intent("忘掉我"), {"action": "forget", "name": ""})
        self.assertEqual(parse_natural_identity_intent("删掉我的人脸"), {"action": "forget", "name": ""})
        self.assertEqual(parse_natural_identity_intent("删掉张三的人脸"), {"action": "forget", "name": "张三"})
        self.assertEqual(parse_natural_identity_intent("忘掉alice的记忆"), {"action": "forget", "name": "alice"})
        for bad_forget in ("删掉声纹", "删除人脸", "删掉他的人脸", "把人脸记忆删除"):
            err_f = parse_natural_identity_intent(bad_forget)
            self.assertIsNotNone(err_f, bad_forget)
            self.assertEqual((err_f or {}).get("action"), "forget_error", bad_forget)

        with tempfile.TemporaryDirectory() as tmp:
            wg = WorldGraphStore(Path(tmp) / "wg2.sqlite3")
            try:
                hw = HardwareStateBlackboard()
                bb = WorldBlackboard(wg, hw)
                bb.set_pending_identity_bind(track_id="t1", session_id="s1", principal_id="u1", session_reset_gen=1)
                bb.set_pending_identity_bind(track_id="t2", session_id="s2", principal_id="u2", session_reset_gen=1)
                b1 = bb.get_pending_identity_bind(session_id="s1", principal_id="u1", caller_role="user", session_reset_gen=1)
                b2 = bb.get_pending_identity_bind(session_id="s2", principal_id="u2", caller_role="user", session_reset_gen=1)
                self.assertEqual((b1 or {}).get("track_id"), "t1")
                self.assertEqual((b2 or {}).get("track_id"), "t2")
                self.assertIsNone(bb.get_pending_identity_bind(session_id="s1", principal_id="u1", caller_role="user", session_reset_gen=2))

                guard = ScopedCleanupGuard(MockRobotHAL(), bb)
                self.assertTrue(guard.acquire(1, "projector_on", caller_role="user", caller_principal_id="u1"))
                self.assertFalse(guard.is_lease_owned_by("projector_on", "user", "u2"))

                hw_s = hw.snapshot()
                rt_prop = IntentRouter.route("好的", hw_s, False, has_pending_proposal=True, pending_proposal={"proposal_id": "p1", "goal_text": "关客厅灯"})
                self.assertEqual(rt_prop.route, "PROPOSAL_RESOLVE")
                self.assertEqual(rt_prop.reflex_action, "ACCEPT_PROPOSAL")
            finally:
                wg.close()

        self.assertGreater(proxy_mod.PROXY_BODY_READ_TIMEOUT_S, 0.0)
        self.assertGreater(proxy_mod.PROXY_MAX_INBOUND_BYTES_TOTAL, 0)
        self.assertIsNotNone(proxy_mod._INBOUND_SEM)


if __name__ == "__main__":
    unittest.main()
