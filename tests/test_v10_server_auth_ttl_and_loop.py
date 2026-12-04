"""Server-level behavioral tests for P0-2 Auth/Session Isolation, P0-3 Session Reset, P1-1 /classify_debug SSOT,
P1-3 60s Speaker TTL expiration, and P1-6 Zero Sync SQLite on asyncio Event Loop."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import pathlib
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import AsyncMock
from typing import Any

from aiohttp.test_utils import TestClient, TestServer

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embodied_skill_runtime import gate_5state_schema as g5
from embodied_skill_runtime.mock_hal import MockRobotHAL


class _StubEngine:
    """Lightweight GPU-free engine stub matching Embodied5StateEngine's interface for isolated server testing."""

    def __init__(self) -> None:
        self.qwen_model = "stub-qwen"
        self.qwen_voice = "Tina"
        self.active_sessions: set[Any] = set()
        self.cpu_exec = ThreadPoolExecutor(max_workers=4, thread_name_prefix="test-cpu")
        self.fast_gpu_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="test-gpu")
        self.orch_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="test-orch")
        self.proactive_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="test-pro")
        self.control_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="test-ctrl")
        self.vision_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-vis")
        self.voiceprint = None
        self.vision = None

    def new_pvad_session(self) -> None:
        return None

    def classify_gate_5state(self, **kwargs: Any) -> tuple[str, dict[str, float], float]:
        txt = str(kwargs.get("text") or "")
        if any(k in txt for k in ("打开", "关掉", "灯", "投影", "忘掉")):
            return "K", {"C": 0.05, "K": 0.90, "B": 0.01, "W": 0.01, "R": 0.03}, 1.2
        return "C", {"C": 0.92, "K": 0.04, "B": 0.01, "W": 0.01, "R": 0.02}, 1.1

    def classify_user_prompt(self, user_prompt: str, valid_idx: Any) -> tuple[str, dict[str, float], float]:
        if "打开投影" in user_prompt or "不" in user_prompt:
            return "K", {"C": 0.05, "K": 0.92, "B": 0.0, "W": 0.0, "R": 0.03}, 1.5
        return "C", {"C": 0.91, "K": 0.05, "B": 0.0, "W": 0.0, "R": 0.04}, 1.5

    def shutdown(self) -> None:
        for ex in (self.cpu_exec, self.fast_gpu_exec, self.orch_exec, self.proactive_exec, self.control_exec, self.vision_exec):
            ex.shutdown(wait=False)


class _DummySession:
    def __init__(self, session_id: str, principal_id: str) -> None:
        self.session_id = session_id
        self.principal_id = principal_id
        self.closed = False
        self.sent: list[dict[str, Any]] = []
        self.dispatched: list[tuple[str, str, str]] = []
        self.closed_upstream_calls: int = 0
        self.qwen_committed_history: list[dict[str, str]] = [{"role": "user", "content": "old"}]
        self.history: list[dict[str, str]] = [{"role": "user", "content": "old"}]
        self._arbiter_heap: list[Any] = []
        self._last_vis_full: dict[str, Any] = {}
        self._scene_identity_card: str = ""
        self._last_sent_scene_card: str = ""
        self._last_sent_speaker_ref: str = ""
        self._last_sent_qwen_sig: tuple[Any, ...] = ()
        self._last_voice_speaker_mono: float = 0.0
        self._qwen_has_visual: Any = True

    async def send_json(self, obj: dict[str, Any], *, expected_session_epoch=None, can_publish=None) -> None:
        if can_publish is None or can_publish():
            self.sent.append(obj)

    async def _dispatch_from_5state(self, gate_label: str, wav: Any, text: str, kfs: Any, *, proposal_id: str = "") -> None:
        self.dispatched.append((gate_label, text, proposal_id))

    async def cancel_active_turn(self, reason: str = "") -> None:
        pass

    async def close_upstream(self) -> None:
        self.closed_upstream_calls += 1


class TestV10ServerAuthTTLAndLoop(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        import os
        os.environ["EMBODIED_ASYNC_MEMORY_DAEMON"] = "0"
        from server import smart_duplex_embodied_server as srv

        self.srv = srv
        self._tmp = tempfile.TemporaryDirectory()
        self.engine = _StubEngine()
        self.hub = srv.EmbodiedRuntimeHub(
            hal=MockRobotHAL(speed_scale=0.02),
            db_path=pathlib.Path(self._tmp.name) / "srv_test.sqlite",
            auth_store_path=pathlib.Path(self._tmp.name) / ".auth_tokens.json",
        )
        self.app = srv.create_embodied_app(self.engine, self.hub)  # type: ignore[arg-type]
        self.server = TestServer(self.app)
        self.client = TestClient(self.server)
        await self.client.start_server()

    async def asyncTearDown(self) -> None:
        await self.client.close()
        self.hub.shutdown()
        self.engine.shutdown()
        self._tmp.cleanup()

    async def test_01_p0_auth_role_isolation_and_ws_session_binding(self) -> None:
        # 1) Unauthenticated calls to API/WS/debug MUST return 401!
        for method, path in (
            ("GET", "/api/state"),
            ("GET", "/api/persons"),
            ("GET", "/api/memory"),
            ("POST", "/api/utterance"),
            ("POST", "/api/reset"),
            ("POST", "/api/hw/inject"),
            ("POST", "/api/persons/register"),
            ("POST", "/classify_debug"),
            ("GET", "/ws"),
        ):
            r = await self.client.request(method, path, json={"text": "hi"} if method == "POST" else None)
            self.assertEqual(r.status, 401, f"Unauthenticated {method} {path} returned {r.status}, expected 401")

        # /health remains public (200)
        r_h = await self.client.get("/health")
        self.assertEqual(r_h.status, 200)
        dh = await r_h.json()
        self.assertTrue(dh.get("auth_enabled"))

        # 2) User API token -> allowed on user routes, FORBIDDEN (403) on admin/biometric/full-reset routes!
        user_hdr = {"Authorization": f"Bearer {self.hub.auth.api_token}"}
        admin_hdr = {"X-Admin-Token": self.hub.auth.admin_token}

        self.assertEqual((await self.client.get("/api/state", headers=user_hdr)).status, 200)
        self.assertEqual((await self.client.post("/api/hw/inject", headers=user_hdr, json={"preset": "low_battery"})).status, 403)
        self.assertEqual((await self.client.post("/api/hw/patch", headers=user_hdr, json={})).status, 403)
        self.assertEqual((await self.client.post("/api/persons/register", headers=user_hdr, json={"name": "张三"})).status, 403)
        self.assertEqual((await self.client.delete("/api/persons/p1", headers=user_hdr)).status, 403)
        self.assertEqual((await self.client.post("/api/reset/full", headers=user_hdr, json={"confirm_wipe": True})).status, 403)
        self.assertEqual((await self.client.post("/api/reset", headers=user_hdr, json={"scope": "full", "confirm_wipe": True})).status, 403)

        # Admin token succeeds on admin routes (and requires confirm_wipe=True on full reset)
        self.assertEqual((await self.client.post("/api/hw/inject", headers=admin_hdr, json={"preset": "low_battery"})).status, 200)
        self.assertEqual((await self.client.post("/api/reset/full", headers=admin_hdr, json={})).status, 400)

        # 3) Session isolation: /api/utterance WITHOUT session_id NEVER hijacks an active WS session;
        #    WITH session_id owned by another principal -> 403 Forbidden!
        s_alice = _DummySession("ws_alice_1", "usr_alice")
        self.hub._sessions.add(s_alice)  # type: ignore[arg-type]
        self.engine.active_sessions.add(s_alice)

        # Headless request without session_id must NOT dispatch into s_alice!
        r_no_sid = await self.client.post("/api/utterance", headers=user_hdr, json={"text": "你好", "async_mode": True})
        self.assertEqual(r_no_sid.status, 200)
        self.assertEqual(s_alice.dispatched, [], "HTTP /api/utterance without session_id hijacked active WS session!")

        # Request with s_alice's session_id from a DIFFERENT principal ("api_user") -> 403 Forbidden!
        r_hijack = await self.client.post(
            "/api/utterance", headers=user_hdr, json={"text": "你好", "session_id": "ws_alice_1", "async_mode": True}
        )
        self.assertEqual(r_hijack.status, 403, f"Cross-principal session hijack allowed: {r_hijack.status}")
        self.assertEqual(s_alice.dispatched, [])

    async def test_02_p0_http_session_reset_preserves_memory_and_clears_qwen_history(self) -> None:
        user_hdr = {"Authorization": f"Bearer {self.hub.auth.api_token}"}
        admin_hdr = {"X-Admin-Token": self.hub.auth.admin_token}
        self.hub.wg.upsert_person(display_name="小明", embedding=[1.0, 0.0, 0.0, 0.0])
        self.hub.wg.add_episode("小明喜欢喝美式", kind="dialogue", room_name="客厅", actors=["小明"])
        self.hub.wg.add_reminder(title="吃药", time_text="10分钟后")

        # Session-scoped POST /api/reset preserves long-term SQLite memory!
        s_rst = self.srv.EmbodiedDuplexSession.__new__(self.srv.EmbodiedDuplexSession)
        s_rst.session_id = "sess_rst_mem_1"
        s_rst.principal_id = "api_user"
        s_rst.closed = True
        s_rst.engagement = self.srv.EngagementHysteresis(vision_veto_enabled=False)
        s_rst.history = [{"role": "user", "content": "old"}]
        s_rst.qwen_committed_history = [{"role": "user", "content": "old"}]
        s_rst.close_upstream = AsyncMock()
        s_rst._arbiter_heap = []
        s_rst._last_vis_full = {}
        s_rst._scene_identity_card = ""
        s_rst._last_sent_scene_card = ""
        s_rst._last_sent_speaker_ref = ""
        s_rst._last_sent_qwen_sig = ()
        s_rst._last_voice_speaker_mono = 0.0
        s_rst._qwen_has_visual = True
        self.engine.active_sessions.add(s_rst)
        try:
            r1 = await self.client.post("/api/reset", headers=user_hdr, json={"scope": "session", "session_id": "sess_rst_mem_1"})
        finally:
            self.engine.active_sessions.discard(s_rst)
        self.assertEqual(r1.status, 200)
        d1 = await r1.json()
        self.assertEqual(d1.get("scope"), "session")
        self.assertFalse(d1.get("persistent_memory_cleared"))
        self.assertEqual(s_rst.history, [])
        self.assertEqual(s_rst.qwen_committed_history, [])
        s_rst.close_upstream.assert_awaited_once()
        self.assertEqual(len(self.hub.wg.list_persons()), 1)
        self.assertEqual(len(self.hub.wg.list_recent_episodes(limit=10)), 1)
        self.assertEqual(len(self.hub.wg.list_reminders(status="ACTIVE")), 1)

        # Admin POST /api/reset/full with confirm_wipe=True wipes learned memory
        r2 = await self.client.post("/api/reset/full", headers=admin_hdr, json={"confirm_wipe": True, "clear_persons": True})
        self.assertEqual(r2.status, 200)
        self.assertEqual(self.hub.wg.list_persons(), [])
        self.assertEqual(self.hub.wg.list_recent_episodes(limit=10), [])
        self.assertEqual(self.hub.wg.list_reminders(status="ACTIVE"), [])

    async def test_03_p1_classify_debug_ssot_loudness_and_effective_route(self) -> None:
        user_hdr = {"Authorization": f"Bearer {self.hub.auth.api_token}"}
        r1 = await self.client.post(
            "/classify_debug",
            headers=user_hdr,
            json={"utterance": "打开投影", "audio_meta": {"loudness_dbfs": -16.0}},
        )
        self.assertEqual(r1.status, 200)
        d1 = await r1.json()
        # Production SSOT: loudness must be normalized to 未知 by default!
        self.assertIn("响度=未知", d1["user_prompt"])
        self.assertNotIn("-16", d1["user_prompt"])
        self.assertEqual(d1["effective_route"], "EMBODIED_SKILL_DAG")

        # Pending proposal single-char "不" returns PROPOSAL_RESOLVE as effective_route!
        r2 = await self.client.post(
            "/classify_debug",
            headers=user_hdr,
            json={"utterance": "不", "task_state": "待确认中"},
        )
        self.assertEqual(r2.status, 200)
        d2 = await r2.json()
        self.assertEqual(d2["effective_route"], "PROPOSAL_RESOLVE")

    async def test_04_p1_speaker_ttl_60s_expiry_and_event_loop_nonblocking(self) -> None:
        # 1) Speaker identity TTL expiry after 62s with camera off
        sess = self.srv.EmbodiedDuplexSession.__new__(self.srv.EmbodiedDuplexSession)
        sess.hub = self.hub
        sess.closed = False
        sess.session_reset_gen = 0
        sess.video_enabled = False
        sess._last_voice_speaker_mono = 100.0
        sess._last_vis_full = {
            "cam_on": False,
            "active_speaker": {"person_id": "p_alice", "display_name": "爱丽丝", "registered": True},
            "people": [],
            "scene_card": "[说话人: 爱丽丝]",
        }
        sess._scene_identity_card = "[说话人: 爱丽丝]"

        # At t=130s (30s elapsed <= 60s): still valid
        spk_ok, pres_ok, _ = sess._current_speaker_and_present(now_mono=130.0)
        self.assertEqual(spk_ok, "p_alice")
        self.assertIn("p_alice", pres_ok)

        # At t=162s (62s elapsed > 60s): MUST expire across both _current_speaker_and_present and _live_vision_presence!
        spk_exp, pres_exp, _ = sess._current_speaker_and_present(now_mono=162.0)
        self.assertEqual(spk_exp, "", "Cached speaker did not expire after 62s!")
        self.assertEqual(pres_exp, [])
        vp_exp = sess._live_vision_presence(now_mono=162.0)
        self.assertEqual(vp_exp["speaker_ref"], "")
        self.assertEqual(vp_exp["registered_present"], [])

        # 2) P1-6: Hold SQLite lock for 200ms in another thread while firing /api/state -> asyncio loop ticks stay unblocked!
        user_hdr = {"Authorization": f"Bearer {self.hub.auth.api_token}"}
        lock_acquired = threading.Event()
        release_lock = threading.Event()

        def hold_sqlite_lock() -> None:
            with self.hub.wg._lock:
                lock_acquired.set()
                release_lock.wait(timeout=1.0)

        th = threading.Thread(target=hold_sqlite_lock, daemon=True)
        th.start()
        lock_acquired.wait(timeout=1.0)

        max_jitter_ms = 0.0
        ticks = 0
        req_task = asyncio.create_task(self.client.get("/api/state", headers=user_hdr))
        try:
            t_prev = time.perf_counter()
            for _ in range(8):
                await asyncio.sleep(0.02)
                t_now = time.perf_counter()
                jitter = (t_now - t_prev - 0.02) * 1000.0
                max_jitter_ms = max(max_jitter_ms, jitter)
                t_prev = t_now
                ticks += 1
        finally:
            release_lock.set()
            th.join(timeout=1.0)
        resp = await req_task
        self.assertEqual(resp.status, 200)
        self.assertEqual(ticks, 8)
        self.assertLess(max_jitter_ms, 80.0, f"Event loop stalled during SQLite lock: max_jitter={max_jitter_ms:.1f}ms")

    async def test_05_r3_p1_proposal_ownership_fail_closed_and_proposal_id_forwarding(self) -> None:
        user_hdr = {"Authorization": f"Bearer {self.hub.auth.api_token}"}
        self.hub.hal.set_iot_device("light_living_01", "on")
        self.hub.bb.set_pending_proposal(
            proposal_id="prop_alice_only",
            summary="关闭客厅灯",
            goal_text="把客厅吸顶灯关掉",
            topic_key="movie_lights_dim",
            session_id="ws_alice_1",
            speaker_person_id="p_alice",
            ttl_s=35.0,
        )

        # Headless routing must preserve the private proposal and hide its existence.
        for body in (
            {"text": "是的。"},
            {"text": "是的。", "async_mode": False, "proposal_id": "prop_alice_only"},
        ):
            r_unbound = await self.client.post("/api/utterance", headers=user_hdr, json=body)
            self.assertEqual(r_unbound.status, 200)
            unbound = await r_unbound.json()
            self.assertNotEqual(unbound["route"], "PROPOSAL_RESOLVE")
            self.assertNotIn("proposal", unbound)
            self.assertEqual({d["did"]: d["power"] for d in self.hub.hal.list_iot_devices()}["light_living_01"], "on")
            self.assertIsNotNone(self.hub.bb.get_pending_proposal())

        # Direct claim omitting speaker_person_id when owner_spk="p_alice" MUST fail closed!
        claimed_none, err_spk = self.hub.bb.claim_pending_proposal(session_id="ws_alice_1", speaker_person_id="")
        self.assertIsNone(claimed_none)
        self.assertEqual(err_spk, "proposal_speaker_mismatch")
        self.assertIsNotNone(self.hub.bb.get_pending_proposal())

        # 3) Bound session HTTP /api/utterance forwards proposal_id to _dispatch_from_5state!
        s_api = _DummySession("ws_api_owned", "api_user")
        self.hub._sessions.add(s_api)  # type: ignore[arg-type]
        self.engine.active_sessions.add(s_api)
        r_fwd = await self.client.post(
            "/api/utterance",
            headers=user_hdr,
            json={"text": "好的", "session_id": "ws_api_owned", "proposal_id": "prop_wrong_123", "async_mode": True},
        )
        self.assertEqual(r_fwd.status, 200)
        self.assertEqual(s_api.dispatched, [("C", "好的", "prop_wrong_123")])

    async def test_06_r3_p1_demote_awaiting_frames_offloaded_off_event_loop(self) -> None:
        from embodied_skill_runtime.world_memory import TaskFrame

        user_hdr = {"Authorization": f"Bearer {self.hub.auth.api_token}"}
        self.hub.bb.push_task_frame(
            TaskFrame(
                frame_id="tf_await_lock_test",
                original_utterance="做俯卧撑5个",
                pause_reason="USER_PAUSE",
                status="AWAITING_CONFIRM",
                nodes=[{"id": "f1", "tool": "fitness_counter", "args": {"exercise": "push_up", "target_count": 5}, "status": "PAUSED"}],
                checkpoints={"_caller": {"role": "user", "principal_id": "api_user"}},
                required_leases=[],
            )
        )
        self.assertTrue(self.hub.bb.has_awaiting_resume_confirm())

        lock_acquired = threading.Event()
        release_lock = threading.Event()

        def hold_sqlite_lock() -> None:
            with self.hub.wg._lock:
                lock_acquired.set()
                release_lock.wait(timeout=1.0)

        th = threading.Thread(target=hold_sqlite_lock, daemon=True)
        th.start()
        lock_acquired.wait(timeout=1.0)

        max_jitter_ms = 0.0
        req_task = asyncio.create_task(
            self.client.post("/api/utterance", headers=user_hdr, json={"text": "介绍一下英伟达吧", "async_mode": False})
        )
        try:
            t_prev = time.perf_counter()
            for _ in range(10):
                await asyncio.sleep(0.02)
                t_now = time.perf_counter()
                max_jitter_ms = max(max_jitter_ms, (t_now - t_prev - 0.02) * 1000.0)
                t_prev = t_now
        finally:
            release_lock.set()
            th.join(timeout=1.0)

        resp = await req_task
        self.assertEqual(resp.status, 200)
        self.assertFalse(self.hub.bb.has_awaiting_resume_confirm())
        self.assertLess(max_jitter_ms, 80.0, f"P1-D REGRESSION: demote_awaiting_frames stalled event loop: {max_jitter_ms:.1f}ms")

    async def test_07_r3_p2_reset_closes_upstream_and_proxy_preserves_multivalue_set_cookie(self) -> None:
        from aiohttp import web
        from scripts import https_proxy_18428 as proxy_mod

        # 1) P2-B: Session reset closes EmbodiedDuplexSession upstream WS so Qwen reconnects clean!
        user_hdr = {"Authorization": f"Bearer {self.hub.auth.api_token}"}
        sess = self.srv.EmbodiedDuplexSession.__new__(self.srv.EmbodiedDuplexSession)
        sess.session_id = "ws_reset_up"
        sess.principal_id = "api_user"
        sess.closed = True
        sess.engagement = self.srv.EngagementHysteresis(vision_veto_enabled=False)
        sess.history = [{"role": "user", "content": "old"}]
        sess.qwen_committed_history = [{"role": "user", "content": "old"}]
        sess._arbiter_heap = []
        sess._last_vis_full = {}
        sess._scene_identity_card = ""
        sess._last_sent_scene_card = ""
        sess._last_sent_speaker_ref = ""
        sess._last_sent_qwen_sig = ()
        sess._last_voice_speaker_mono = 0.0
        sess._qwen_has_visual = True
        closed_calls: list[str] = []

        async def _fake_cancel(reason: str = "") -> None:
            closed_calls.append(f"cancel:{reason}")

        async def _fake_close_up() -> None:
            closed_calls.append("close_upstream")

        sess.cancel_active_turn = _fake_cancel  # type: ignore[assignment]
        sess.close_upstream = _fake_close_up  # type: ignore[assignment]
        self.engine.active_sessions.add(sess)
        try:
            r_rst = await self.client.post("/api/reset", headers=user_hdr, json={"scope": "session", "session_id": sess.session_id})
            self.assertEqual(r_rst.status, 200)
            self.assertIn("close_upstream", closed_calls, f"P2-B REGRESSION: reset did not close Qwen upstream: {closed_calls}")
        finally:
            self.engine.active_sessions.discard(sess)

        # 2) P2-D: Proxy preserves multiple Set-Cookie headers via CIMultiDict!
        async def _multi_cookie_handler(_req: web.Request) -> web.Response:
            resp = web.Response(text="ok")
            resp.set_cookie("ck_one", "v1", httponly=True)
            resp.set_cookie("ck_two", "v2", httponly=True)
            return resp

        up_app = web.Application()
        up_app.router.add_get("/multi", _multi_cookie_handler)
        up_srv = TestServer(up_app)
        await up_srv.start_server()
        old_up_http = proxy_mod.UPSTREAM_HTTP
        proxy_mod.UPSTREAM_HTTP = str(up_srv.make_url("")).rstrip("/")
        p_app = web.Application()
        p_app.cleanup_ctx.append(proxy_mod.session_ctx)
        p_app.router.add_route("*", "/{path:.*}", proxy_mod.proxy_http)
        p_cli = TestClient(TestServer(p_app))
        await p_cli.start_server()
        try:
            r_mc = await p_cli.get("/multi")
            self.assertEqual(r_mc.status, 200)
            cookies = r_mc.headers.getall("Set-Cookie", [])
            self.assertEqual(len(cookies), 2, f"P2-D REGRESSION: proxy collapsed Set-Cookie headers: {cookies}")
            self.assertIn("X-Request-Id", r_mc.headers)
        finally:
            proxy_mod.UPSTREAM_HTTP = old_up_http
            await p_cli.close()
            await up_srv.close()


if __name__ == "__main__":
    unittest.main()
