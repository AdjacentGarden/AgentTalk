#!/usr/bin/env python3
"""Round-9 P0/P1 audit regression suite covering Slices A, B, and C."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "server", ROOT / "vision_base"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import smart_duplex_embodied_server as emb_srv  # noqa: E402
import smart_duplex_vision_server as vis_srv  # noqa: E402
from scripts import https_proxy_18428 as proxy_mod  # noqa: E402
from embodied_skill_runtime import (  # noqa: E402
    HardwareStateBlackboard,
    IntentRouter,
    MockRobotHAL,
    ScopedCleanupGuard,
    WorldBlackboard,
    WorldGraphStore,
)
from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator  # noqa: E402
from embodied_skill_runtime.async_proactive_agent import AsyncProactiveAgent  # noqa: E402
from embodied_skill_runtime.proactive_agent import ProactiveController, ProactiveDecision  # noqa: E402
from embodied_skill_runtime.visual_perception_v2 import SessionVisualTrackerV2  # noqa: E402
from embodied_skill_runtime.voiceprint_fusion import AudioVisualIdentityFusion  # noqa: E402
from embodied_skill_runtime.world_memory import TaskFrame  # noqa: E402


class _FakeWS:
    def __init__(self) -> None:
        self.closed = False
        self.sent: list[dict] = []

    async def send_json(self, payload: dict) -> None:
        self.sent.append(payload)


class _StubVisionEngine:
    def __init__(self) -> None:
        self.qwen_model = "stub-qwen"
        self.qwen_voice = "Chelsie"
        self.active_sessions: set = set()


class _DummyPlanner:
    pass


class Round9AuditFixesTests(unittest.TestCase):
    def test_default_port_is_18028(self) -> None:
        if "PORT" not in os.environ:
            self.assertEqual(emb_srv.PORT, 18028)

    def test_auth_manager_fails_closed_on_broken_revocation_db(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tok_file = td_p / "tokens.json"
            bad_db_dir = td_p / "dir_as_db"
            bad_db_dir.mkdir()
            mgr = emb_srv.EmbodiedAuthManager(
                token_store_path=tok_file, revocation_db_path=bad_db_dir
            )
            self.assertFalse(mgr._rev_healthy)
            _pid, cookie = mgr.issue_session_cookie("u_test", role="user", ttl_s=600)
            pid_out, role_out, *_ = mgr.verify_session_cookie_with_meta(cookie)
            self.assertIsNone(pid_out)
            self.assertIsNone(role_out)

    def test_vision_unauth_local_refuses_non_loopback_host(self) -> None:
        eng = _StubVisionEngine()
        with mock.patch.dict(os.environ, {"VISION_ALLOW_UNAUTH_LOCAL": "1"}):
            with mock.patch.object(vis_srv, "HOST", "0.0.0.0"):
                with self.assertRaises(RuntimeError):
                    vis_srv.create_app(eng)

    def test_vision_unauth_local_rejects_forwarded_headers_even_from_loopback(self) -> None:
        async def _run() -> None:
            eng = _StubVisionEngine()
            with mock.patch.dict(os.environ, {"VISION_ALLOW_UNAUTH_LOCAL": "1", "VISION_API_TOKEN": "tok123"}):
                with mock.patch.object(vis_srv, "HOST", "127.0.0.1"):
                    app = vis_srv.create_app(eng)
                    app.router.add_get("/probe", lambda _r: web.json_response({"ok": True}))
                    async with TestClient(TestServer(app)) as cli:
                        r1 = await cli.get("/probe")
                        self.assertEqual(r1.status, 200)
                        r2 = await cli.get("/probe", headers={"X-Forwarded-For": "1.2.3.4"})
                        self.assertEqual(r2.status, 401)

        asyncio.run(_run())

    def test_visual_perception_splits_disagreeing_embeddings_even_under_high_iou(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(Path(td) / "wg.sqlite")
            try:
                tr = SessionVisualTrackerV2(wg=wg, anon_match_thr=0.42)
                emb_a = [1.0, 0.0, 0.0, 0.0]
                emb_b = [0.0, 1.0, 0.0, 0.0]
                obs_a = {
                    "img_w": 640, "img_h": 480, "n_faces": 1, "sharpness": 120.0,
                    "faces": [{"bbox": [100, 100, 220, 240], "score": 0.95, "face_px": 120.0, "vis_tier": "HIGH", "pose": "正视", "yaw_deg": 0.0, "pitch_deg": 0.0, "inner_mar": 0.02, "outer_mar": 0.05, "embedding": emb_a}],
                }
                obs_b = {
                    "img_w": 640, "img_h": 480, "n_faces": 1, "sharpness": 120.0,
                    "faces": [{"bbox": [101, 101, 221, 241], "score": 0.95, "face_px": 120.0, "vis_tier": "HIGH", "pose": "正视", "yaw_deg": 0.0, "pitch_deg": 0.0, "inner_mar": 0.02, "outer_mar": 0.05, "embedding": emb_b}],
                }
                tr.push_frame(100.0, "", obs_a)
                tr.push_frame(100.2, "", obs_b)
                summ = tr.get_summary(start_mono=99.5, end_mono=100.5, now_mono=100.3, max_stale_s=3.0)
                tids = {p["track_id"] for p in (summ.get("people") or [])}
                self.assertEqual(len(tids), 2)

                stale_bind = tr.bind_person_from_live_view(
                    "Alice", max_stale_s=1.0, now_mono=105.0, caller_role="admin",
                )
                self.assertFalse(stale_bind["ok"])

                mismatch_gen = tr.bind_person_from_live_view(
                    "Alice", max_stale_s=5.0, now_mono=100.3, expected_session_gen=9,
                    session_gen_getter=lambda: 10, caller_role="admin",
                )
                self.assertFalse(mismatch_gen["ok"])
            finally:
                wg.close()

    def test_voiceprint_fusion_reset_session_clears_stitcher_and_bumps_gen(self) -> None:
        av = AudioVisualIdentityFusion(vp_engine=None)
        g0 = av._session_gen
        res = av.stitcher.push_and_maybe_stitch("seg_1", np.zeros(8000, dtype=np.int16), now_mono=1.0)
        self.assertIsNone(res)
        self.assertGreater(len(av.stitcher._buffers), 0)
        av.reset_session()
        self.assertEqual(av._session_gen, g0 + 1)
        self.assertEqual(len(av.stitcher._buffers), 0)

    def test_scope_hardware_and_detailed_facts_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = emb_srv.EmbodiedRuntimeHub(db_path=Path(td) / "wg.sqlite", auth_store_path=Path(td) / "tok.json")
            try:
                hw_snap = {
                    "battery_pct": 85,
                    "runtime": {
                        "running_tasks": [
                            {"id": "t_u1", "skill": "FOLLOW", "owner_principal_id": "u1", "epoch_id": 1},
                            {"id": "t_u2", "skill": "DELIVER", "owner_principal_id": "u2", "epoch_id": 1},
                        ],
                    },
                }
                dag_snap = {
                    "epoch_id": 1,
                    "nodes": [{"id": "t_u1", "owner_principal_id": "u1", "epoch_id": 1}],
                }
                scoped = hub._scope_hardware_for_principal(hw_snap, dag_snap, "user", "u1")
                ids = [t["id"] for t in scoped["runtime"]["running_tasks"]]
                self.assertEqual(ids, ["t_u1"])
                facts = hub.hw_bb.format_detailed_facts(domains="all", hw_override={"power": {"battery_pct": 42}, "runtime": {"running_tasks": []}})
                self.assertIn("42", facts)
            finally:
                hub.shutdown()

    def test_hal_follow_token_fitness_sequence_and_retire_reminder(self) -> None:
        hal = MockRobotHAL()
        st = hal.start_follow(target_id="owner", speed_mps=0.8, epoch_id=1, stop_token=hal._chassis_stop_token)
        self.assertTrue(st.get("ok"))
        tok = st["follow_token"]
        bad = hal.modify_follow(1.1, epoch_id=1, expected_follow_token=tok + 999)
        self.assertFalse(bad.get("ok", True))
        ok = hal.modify_follow(1.1, epoch_id=1, expected_follow_token=tok)
        self.assertTrue(ok.get("ok"))

        r_add = hal.manage_reminder("add", title="喝水", time_text="1分钟后", epoch_id=1)
        rid = r_add["reminder"]["id"]
        self.assertGreaterEqual(hal.retire_reminder(reminder_id=rid), 1)
        self.assertEqual(hal.retire_reminder(reminder_id=rid), 0)

        with hal._lock:
            hal._actuators["fitness_state"] = "running"
            hal._active_fitness_run_id = "fit_9"
        self.assertFalse(hal.fitness_update_target(20, expected_run_id="wrong_run", edit_seq=1).get("ok"))
        self.assertTrue(hal.fitness_update_target(20, expected_run_id="fit_9", edit_seq=2).get("ok"))
        self.assertFalse(hal.fitness_update_target(15, expected_run_id="fit_9", edit_seq=1).get("ok"))

    def test_intent_router_why_stopped_not_dropped_as_cancel(self) -> None:
        hw = HardwareStateBlackboard().snapshot()
        dec = IntentRouter.route("为什么停下来了？", hw, False)
        self.assertNotEqual(dec.reflex_action, "PAUSE_RESUME")
        self.assertNotEqual(dec.route, "REFLEX")

    def test_world_blackboard_transition_frame_status_rejects_expired_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(Path(td) / "wg.sqlite")
            try:
                bb = WorldBlackboard(wg, HardwareStateBlackboard())
                fr = TaskFrame(
                    frame_id="f_exp", original_utterance="带我去客厅", pause_reason="test",
                    status="SUSPENDED", created_at=time.time() - 2000, paused_at=time.time() - 1000, ttl_s=10.0,
                )
                bb.push_task_frame(fr)
                res = bb.transition_frame_status("f_exp", ("SUSPENDED",), "RESUMED")
                self.assertIsNone(res)
            finally:
                wg.close()

    def test_upsert_device_binding_rejects_stale_mem_reset_gen(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(Path(td) / "wg.sqlite")
            try:
                res = wg.upsert_device_binding("dev1", "客厅灯", "客厅", "light", expected_mem_reset_gen=999)
                self.assertEqual(res, {})
                self.assertIsNone(wg.get_device_binding("dev1"))
                ok = wg.upsert_device_binding("dev1", "客厅灯", "客厅", "light", expected_mem_reset_gen=wg._cached_reset_gen)
                self.assertEqual(ok.get("did"), "dev1")
            finally:
                wg.close()

    def test_proactive_decision_expiry_and_async_agent_session_gen_fn(self) -> None:
        d = ProactiveDecision(decision="SPEAK", ttl_s=5.0, created_at=100.0)
        self.assertFalse(d.is_expired(now=104.0))
        self.assertTrue(d.is_expired(now=106.0))
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(Path(td) / "wg.sqlite")
            try:
                hw_bb = HardwareStateBlackboard()
                bb = WorldBlackboard(wg, hw_bb)
                ctrl = ProactiveController(wg, bb)
                fn = lambda _sid: 42
                agent = AsyncProactiveAgent(
                    controller=ctrl, hw_bb=hw_bb, bb=bb,
                    context_provider=lambda: {}, session_gen_fn=fn,
                )
                self.assertIs(agent._session_gen_fn, fn)
            finally:
                wg.close()

    def test_orchestrator_confirmed_grant_fencing_and_scoped_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(Path(td) / "wg.sqlite")
            try:
                hal = MockRobotHAL()
                hw_bb = HardwareStateBlackboard()
                bb = WorldBlackboard(wg, hw_bb)
                orch = AsyncPreemptibleOrchestrator(hal, wg, bb, hw_bb, _DummyPlanner())
                cid = orch.register_confirmed_autonomy_grant(
                    {"allowed_tools": ["control_iot"]}, caller_role="user", caller_principal_id="u1",
                )
                self.assertIsNone(orch._consume_confirmed_autonomy_grant(
                    cid, caller_role="user", caller_principal_id="u2",
                    requested_tools=["control_iot"], reset_gen=None,
                ))
                got = orch._consume_confirmed_autonomy_grant(
                    cid, caller_role="user", caller_principal_id="u1",
                    requested_tools=["control_iot"], reset_gen=None,
                )
                self.assertIsNotNone(got)

                guard = ScopedCleanupGuard(hal, bb)
                released = guard.release_instances({"nav": {"owner_epoch": 1}}, reason="test_drop")
                self.assertIsInstance(released, list)
            finally:
                wg.close()

    def test_session_reset_per_op_fencing_and_full_state_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = emb_srv.EmbodiedRuntimeHub(db_path=Path(td) / "wg.sqlite", auth_store_path=Path(td) / "tok.json")
            try:
                snap = hub.full_state_snapshot(role="admin", principal_id="admin")
                self.assertIn("state_version", snap)
                loop = asyncio.new_event_loop()
                try:
                    class _Eng:
                        active_sessions = set()
                        cpu_exec = ThreadPoolExecutor(max_workers=1)
                        voiceprint = None
                        vision = None
                        def new_pvad_session(self):
                            return None
                    sess = emb_srv.EmbodiedDuplexSession(_FakeWS(), _Eng(), hub, loop, principal_id="admin", principal_role="admin")
                    g1, t1 = sess.begin_session_reset()
                    t_dummy = loop.create_future()
                    t_dummy.set_result(None)
                    sess._bg_tasks.add(t_dummy)
                    g2, t2 = sess.begin_session_reset()
                    self.assertGreater(g2, g1)
                    self.assertIn(t_dummy, t2)
                    self.assertTrue(sess._reset_in_progress)
                    loop.run_until_complete(sess.finish_session_reset(1, 1, expected_sgen=g1, captured_tasks=t1))
                    self.assertTrue(sess._reset_in_progress)
                    self.assertIn(g2, sess._reset_op_tasks)
                    loop.run_until_complete(sess.finish_session_reset(2, 2, expected_sgen=g2, captured_tasks=t2))
                    self.assertFalse(sess._reset_in_progress)
                finally:
                    loop.close()
            finally:
                hub.shutdown()

    def test_https_proxy_inbound_bytes_do_not_leak_on_413(self) -> None:
        async def _run() -> None:
            orig_bytes = proxy_mod._INBOUND_BYTES_ACTIVE
            proxy_mod._INBOUND_BYTES_ACTIVE = 0
            try:
                with mock.patch.object(proxy_mod, "PROXY_MAX_INBOUND_BYTES_TOTAL", 16):
                    app = web.Application()
                    app["http_session"] = object()
                    app.router.add_route("*", "/{tail:.*}", proxy_mod.proxy_http)
                    async with TestClient(TestServer(app)) as cli:
                        resp = await cli.post("/api/echo", data=b"x" * 64)
                        self.assertEqual(resp.status, 413)
                self.assertEqual(proxy_mod._INBOUND_BYTES_ACTIVE, 0)
            finally:
                proxy_mod._INBOUND_BYTES_ACTIVE = orig_bytes

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main(verbosity=2)
