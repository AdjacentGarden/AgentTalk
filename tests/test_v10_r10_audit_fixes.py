#!/usr/bin/env python3
"""Round-10 P0/P1 audit regression suite covering Slices A, B, and C."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
import threading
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
from embodied_skill_runtime.intent_router import has_affirmative_pause  # noqa: E402
from embodied_skill_runtime.plan_compiler import PlanCompiler  # noqa: E402
from embodied_skill_runtime.tool_registry import ToolSpec  # noqa: E402
from embodied_skill_runtime.async_orchestrator import AsyncPreemptibleOrchestrator  # noqa: E402
from embodied_skill_runtime.async_proactive_agent import AsyncProactiveAgent  # noqa: E402
from embodied_skill_runtime.proactive_agent import ProactiveController, WakeupPulse  # noqa: E402
from embodied_skill_runtime.visual_perception_v2 import SessionVisualTrackerV2  # noqa: E402
from embodied_skill_runtime.voice_policy import parse_natural_identity_intent  # noqa: E402
from embodied_skill_runtime.voiceprint_fusion import extract_deoverlapped_slices  # noqa: E402


class _FakeWS:
    def __init__(self) -> None:
        self.closed = False
        self.sent: list[dict] = []

    async def send_json(self, payload: dict) -> None:
        self.sent.append(payload)


class _StubVisionEngine:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.qwen_model = "stub-qwen"
        self.qwen_voice = "Chelsie"
        self.active_sessions: set = set()
        self.fast_gpu_exec = ThreadPoolExecutor(max_workers=2)
        self.delay_s = delay_s
        self.entered = threading.Event()
        self.release = threading.Event()

    def classify_user_prompt(self, user_prompt: str, valid_idx: tuple[int, ...]) -> tuple[str, dict[str, float], float]:
        self.entered.set()
        if self.delay_s > 0:
            self.release.wait(timeout=self.delay_s)
        return "A", {"A": 0.99}, 1.0


class _DummyPlanner:
    pass


class Round10AuditFixesTests(unittest.TestCase):
    # ---- Slice A ----
    def test_a_voice_policy_natural_identity_guards(self) -> None:
        self.assertIsNone(parse_natural_identity_intent("不要忘记关灯", has_pending_bind=False))
        self.assertIsNone(parse_natural_identity_intent("停止记住这个", has_pending_bind=False))
        self.assertIsNone(parse_natural_identity_intent("你忘记我是谁了吗", has_pending_bind=False))
        self.assertIsNone(parse_natural_identity_intent("别忘记我", has_pending_bind=False))
        self.assertEqual(parse_natural_identity_intent("我是谁呀", has_pending_bind=False), {"action": "ask_who"})
        rem = parse_natural_identity_intent("记住我是Alice", has_pending_bind=False)
        self.assertIsNotNone(rem)
        self.assertEqual(rem.get("action"), "remember")
        self.assertEqual(rem.get("name"), "Alice")
        fgt = parse_natural_identity_intent("删掉我的声纹", has_pending_bind=False)
        self.assertIsNotNone(fgt)
        self.assertEqual(fgt.get("action"), "forget")

    def test_a_deoverlapped_slices_coverage_and_distinct_tracks(self) -> None:
        pcm = np.ones(32000, dtype=np.float32) * 0.1
        lt = [
            {"ts": 100.1, "active_ids": ["t1"]},
            {"ts": 100.4, "active_ids": ["t1"]},
            {"ts": 100.8, "active_ids": ["t1", "t2"]},
            {"ts": 101.4, "active_ids": ["t2"]},
        ]
        out = extract_deoverlapped_slices(pcm, sr=16000, speech_start_mono=100.0, lip_timeline=lt)
        self.assertGreater(out.get("coverage_ratio", 0.0), 0.5)
        self.assertGreater(out.get("overlap_ratio", 0.0), 0.0)
        self.assertEqual(sorted(out.get("distinct_active_tids", [])), ["t1", "t2"])
        self.assertGreater(out["solo_dur_by_track"].get("t1", 0.0), 0.0)

    def test_a_visual_tracker_keyframe_time_iou_fallback_without_embeddings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(Path(td) / "wg.sqlite")
            try:
                tr = SessionVisualTrackerV2(wg=wg)
                obs_no_emb = {
                    "img_w": 640, "img_h": 480, "n_faces": 1, "sharpness": 110.0,
                    "faces": [{"bbox": [100, 100, 220, 240], "score": 0.92, "face_px": 120.0, "vis_tier": "HIGH", "pose": "正视", "yaw_deg": 0.0, "pitch_deg": 0.0, "inner_mar": 0.04, "outer_mar": 0.08}],
                }
                tr.push_frame(200.0, "", obs_no_emb)
                tr.push_frame(200.2, "", obs_no_emb)
                summ = tr.get_summary(start_mono=199.8, end_mono=200.5, now_mono=200.3, max_stale_s=3.0)
                kfs = tr.select_keyframes(start_mono=199.8, end_mono=200.5, summary=summ, max_kf=2)
                self.assertIsInstance(kfs, list)
            finally:
                wg.close()

    def test_a_vision_classify_debug_inflight_limit_and_timeout(self) -> None:
        async def _run() -> None:
            eng = _StubVisionEngine(delay_s=1.0)
            try:
                with mock.patch.dict(os.environ, {"VISION_ALLOW_UNAUTH_LOCAL": "1", "VISION_MAX_DEBUG_INFLIGHT": "1"}):
                    with mock.patch.object(vis_srv, "HOST", "127.0.0.1"):
                        app = vis_srv.create_app(eng)
                        async with TestClient(TestServer(app)) as cli:
                            req1 = asyncio.create_task(cli.post("/classify_debug", json={"user_prompt": "你好", "ai_speaking": False}))
                            await asyncio.sleep(0.05)
                            resp2 = await cli.post("/classify_debug", json={"user_prompt": "你好", "ai_speaking": False})
                            self.assertEqual(resp2.status, 429)
                            eng.release.set()
                            resp1 = await req1
                            self.assertEqual(resp1.status, 200)
                            with mock.patch.object(vis_srv.asyncio, "wait_for", side_effect=asyncio.TimeoutError):
                                resp3 = await cli.post("/classify_debug", json={"user_prompt": "你好", "ai_speaking": False})
                                self.assertEqual(resp3.status, 504)
            finally:
                eng.fast_gpu_exec.shutdown(wait=True)

        asyncio.run(_run())

    def test_a_c_pcm1_sgen_header_and_mute_gen_fencing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = emb_srv.EmbodiedRuntimeHub(db_path=Path(td) / "wg.sqlite", auth_store_path=Path(td) / "tok.json")
            loop = asyncio.new_event_loop()

            class _Eng:
                active_sessions = set()
                cpu_exec = ThreadPoolExecutor(max_workers=1)
                voiceprint = None
                vision = None
                def new_pvad_session(self):
                    return None

            eng = _Eng()
            try:
                sess = emb_srv.EmbodiedDuplexSession(_FakeWS(), eng, hub, loop, principal_id="u1", principal_role="user")
                cur_sgen = sess.session_reset_gen
                self.assertFalse(sess._is_gen_stale(expected_sess_gen=cur_sgen))
                self.assertTrue(sess._is_gen_stale(expected_sess_gen=cur_sgen + 99))

                # expected_mute_gen mismatch drops dispatch cleanly
                sess._voice_mute_gen += 1
                with mock.patch.object(sess, "_start_response_turn") as m_start:
                    loop.run_until_complete(sess._dispatch_from_5state(
                        "A", np.zeros(1600, dtype=np.float32), "打开客厅灯", [],
                        expected_mute_gen=max(0, sess._voice_mute_gen - 1),
                    ))
                    m_start.assert_not_called()
            finally:
                eng.cpu_exec.shutdown(wait=True)
                loop.close()
                hub.shutdown()

    # ---- Slice B ----
    def test_b_scoped_cleanup_owner_and_hal_fitness_iot_cancel(self) -> None:
        hal = MockRobotHAL()
        hw_bb = HardwareStateBlackboard()
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(Path(td) / "wg.sqlite")
            try:
                bb = WorldBlackboard(wg, hw_bb)
                guard = ScopedCleanupGuard(hal, bb)
                guard.acquire(1, "chassis", caller_role="user", caller_principal_id="u1", lease_token=123)
                ok1, tok1 = guard.get_lease_if_owned_by("chassis", caller_principal_id="u1", caller_role="user", allow_admin_any=False)
                self.assertTrue(ok1)
                self.assertEqual(tok1, 123)
                ok2, tok2 = guard.get_lease_if_owned_by("chassis", caller_principal_id="u2", caller_role="user", allow_admin_any=False)
                self.assertFalse(ok2)
                self.assertEqual(tok2, 0)
            finally:
                wg.close()

        # stop_motion bumps & returns fitness_token; set_iot_device respects cancel_event
        ftok_before = hal.get_fitness_cancel_token()
        stop_rc = hal.stop_motion(reason="test_stop")
        self.assertIn("fitness_token", stop_rc)
        self.assertGreater(stop_rc["fitness_token"], ftok_before)

        cev = threading.Event()
        cev.set()
        iot_res = hal.set_iot_device("light_living", "on", cancel_event=cev)
        self.assertFalse(iot_res.get("ok", True))

        r1 = hal.manage_reminder("add", title="测试1", time_text="1分钟后")
        r2 = hal.manage_reminder("add", title="测试2", time_text="2分钟后")
        retired = hal.retire_reminder(reminder_ids=[r1["reminder"]["id"], r2["reminder"]["id"]])
        self.assertEqual(retired, 2)

    def test_b_tool_spec_plan_compiler_and_affirmative_pause(self) -> None:
        spec = ToolSpec(name="move_delta", arg_signature="forward_m, [epoch_id]", summary="move")
        self.assertEqual(spec.accepted_arg_names(), {"forward_m"})
        self.assertIn("forward_m", spec.args_schema.get("properties", {}))
        self.assertFalse(has_affirmative_pause("不要暂停"))
        self.assertFalse(has_affirmative_pause("别停下"))
        self.assertTrue(has_affirmative_pause("请暂停一下"))

        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(Path(td) / "wg.sqlite")
            try:
                wg.upsert_autonomy_grant(
                    "g_u1", "allowed light for u1", allowed_tools=["set_iot_device"],
                    room_scope="客厅", person_id="u1", caller_role="user", caller_principal_id="u1",
                )
                ok_u2, _ = PlanCompiler.check_proactive_act_authorization(
                    [{"tool": "set_iot_device", "args": {"did": "light_1", "power": "on"}}],
                    wg, [{"did": "light_1", "room": "客厅", "type": "light"}],
                    owner_principal_id="u2",
                )
                self.assertFalse(ok_u2)
            finally:
                wg.close()

    def test_b_proactive_proposal_blocks_grant_and_orchestrator_principal_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(Path(td) / "wg.sqlite")
            try:
                hal = MockRobotHAL()
                hw_bb = HardwareStateBlackboard()
                bb = WorldBlackboard(wg, hw_bb)
                ctrl = ProactiveController(wg, bb)
                bb.set_pending_proposal(
                    proposal_id="p_grant_blk", summary="开灯", goal_text="打开客厅灯",
                    owner_principal_id="u1", session_id="s1",
                )
                res = ctrl.resolve_pending_proposal(
                    True, proposal_id="p_grant_blk", session_id="s1",
                    caller_role="user", caller_principal_id="u1", reply_text="好的，以后都这样自动开灯",
                )
                self.assertEqual(len(wg.list_autonomy_grants(caller_role="user", caller_principal_id="u1")), 0)
                self.assertIsInstance(res, dict)

                agent = AsyncProactiveAgent(controller=ctrl, hw_bb=hw_bb, bb=bb, context_provider=lambda: {})
                self.assertEqual(agent._pending_insights.maxlen, 32)
                for i in range(45):
                    agent.notify_action_completed(utterance=f"u{i}", tools_used=["speak"], summary_text=f"s{i}")
                self.assertLessEqual(len(agent._pending_insights), 32)

                orch = AsyncPreemptibleOrchestrator(hal, wg, bb, hw_bb, _DummyPlanner())
                try:
                    with orch._state_lock:
                        orch.epoch_id = 1
                        orch._streaming_open = True
                        orch._record_epoch_owner_locked(1, "u1", "user")
                    pa_rej = orch.execute_proactive_tasks(
                        "关灯", [{"tool": "set_iot_device", "args": {"did": "l1", "power": "off"}}],
                        caller_role="user", caller_principal_id="u2",
                    )
                    self.assertFalse(pa_rej.get("ok", True))
                    self.assertEqual(pa_rej.get("dropped"), "foreign_epoch_active")
                    snap_u2 = orch.get_dag_snapshot(caller_role="user", caller_principal_id="u2")
                    self.assertEqual(snap_u2.get("nodes", []), [])
                    with orch._state_lock:
                        orch._streaming_open = False
                        orch._epoch_summaries[1] = {
                            "epoch_id": 1,
                            "nodes": [{"id": "n_u1", "caller_principal_id": "u1"}],
                            "resume_decision": {"decision": "OFFER_RESUME", "owner_principal_id": "u1"},
                        }
                    sum_u2 = orch.wait_until_idle(timeout=0.5, expected_epoch=1, caller_role="user", caller_principal_id="u2")
                    self.assertEqual(sum_u2.get("nodes"), [])
                    self.assertEqual(sum_u2.get("resume_decision", {}).get("decision"), "NONE")
                    sum_u1 = orch.wait_until_idle(timeout=0.5, expected_epoch=1, caller_role="user", caller_principal_id="u1")
                    self.assertEqual(len(sum_u1.get("nodes", [])), 1)
                    self.assertEqual(sum_u1.get("resume_decision", {}).get("decision"), "OFFER_RESUME")
                    orch.reset_runtime()
                finally:
                    orch.shutdown()
            finally:
                wg.close()

    # ---- Slice C ----
    def test_c_world_memory_reset_gen_fencing_and_session_fence_tx(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wg = WorldGraphStore(Path(td) / "wg.sqlite")
            try:
                bad_eid = wg.enqueue_memory_event("episode", {"summary": "stale"}, expected_mem_reset_gen=wg._cached_reset_gen + 77)
                self.assertEqual(bad_eid, 0)
                stale_person = wg.upsert_person("Bob", embedding=[1.0, 0.0, 0.0, 0.0], caller_role="admin", session_fence_check=lambda: False)
                self.assertFalse(stale_person.get("ok", True)); self.assertTrue(stale_person.get("stale_session"))
                self.assertIsNone(wg.get_person_profile("Bob"))
                ok_person = wg.upsert_person("Bob", embedding=[1.0, 0.0, 0.0, 0.0], caller_role="admin", session_fence_check=lambda: True)
                self.assertTrue(ok_person.get("person_id"))
                self.assertFalse(wg.forget_person("Bob", caller_role="admin", expected_mem_reset_gen=wg._cached_reset_gen + 55))
                self.assertIsNotNone(wg.get_person_profile("Bob"))
            finally:
                wg.close()

    def test_c_auth_atomic_0600_and_revocation_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tok_file = td_p / "tokens.json"
            rev_db = td_p / "rev.sqlite"
            mgr = emb_srv.EmbodiedAuthManager(token_store_path=tok_file, revocation_db_path=rev_db)
            self.assertTrue(mgr.is_revocation_store_healthy())
            mode = stat.S_IMODE(tok_file.stat().st_mode)
            self.assertEqual(mode, 0o600)
            _pid, cookie = mgr.issue_session_cookie("u_rec", role="user", ttl_s=600)
            ok_rev, _jti = mgr.revoke_cookie_with_jti(cookie)
            self.assertTrue(ok_rev)
            with mock.patch.object(mgr, "_rev_healthy", False):
                mgr._try_recover_rev_store_locked(time.time())
            self.assertTrue(mgr.is_revocation_store_healthy())

    def test_c_proxy_write_timeout_constant_and_hub_coherent_state_version(self) -> None:
        self.assertGreater(proxy_mod.PROXY_DOWNSTREAM_WRITE_TIMEOUT_S, 0.0)
        with tempfile.TemporaryDirectory() as td:
            hub = emb_srv.EmbodiedRuntimeHub(db_path=Path(td) / "wg.sqlite", auth_store_path=Path(td) / "tok.json")
            try:
                res, mem_g, frame_g, st_v = hub.capture_coherent_generations_and_read(lambda: "ok_val")
                self.assertEqual(res, "ok_val")
                self.assertGreaterEqual(mem_g, 0)
                self.assertGreaterEqual(frame_g, 0)
                self.assertGreaterEqual(st_v, 0)
            finally:
                hub.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
