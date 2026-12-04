"""Regression tests for long-session voice stability fixes (pure-stop/mute, history TTL, anti-spiral rollback, passive guards)."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import pathlib
import sys
import tempfile
import threading
import time
import types
import unittest
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("EMBODIED_ASYNC_MEMORY_DAEMON", "0")

from embodied_skill_runtime.mock_hal import MockRobotHAL
from embodied_skill_runtime.voice_policy import EngagementHysteresis
from embodied_skill_runtime.world_memory import ProactiveEvent
from server import smart_duplex_embodied_server as srv
from vision_base import smart_duplex_vision_server as vis_srv


class _MockWS:
    def __init__(self) -> None:
        self.closed = False
        self.sent: list[dict[str, Any]] = []

    async def send_json(self, obj: dict[str, Any]) -> None:
        self.sent.append(obj)


class _MockEngine:
    def __init__(self) -> None:
        self.qwen_model = "stub-qwen"
        self.qwen_voice = "Tina"
        self.active_sessions: set[Any] = set()
        self.cpu_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ls-cpu")
        self.fast_gpu_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ls-gpu")
        self.orch_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ls-orch")
        self.proactive_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ls-pro")
        self.control_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ls-ctrl")
        self.vision_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ls-vis")
        self.voiceprint = None
        self.vision = types.SimpleNamespace(init_session=lambda: {})
        self.classify_calls: list[dict[str, Any]] = []
        self.next_cls: tuple[str, dict[str, float], float] = (
            "C", {"C": 0.88, "K": 0.02, "B": 0.02, "W": 0.02, "R": 0.06}, 1.5
        )

    def new_pvad_session(self):
        return None

    def classify_gate_5state(self, **kwargs: Any) -> tuple[str, dict[str, float], float]:
        self.classify_calls.append(dict(kwargs))
        lbl, sc, ms = self.next_cls
        return lbl, dict(sc), ms

    def shutdown(self) -> None:
        for ex in (self.cpu_exec, self.fast_gpu_exec, self.orch_exec, self.proactive_exec, self.control_exec, self.vision_exec):
            ex.shutdown(wait=False)


class TestLongSessionVoiceStability(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.engine = _MockEngine()
        self.hub = srv.EmbodiedRuntimeHub(
            hal=MockRobotHAL(speed_scale=0.02),
            db_path=pathlib.Path(self._tmp.name) / "ls_test.sqlite",
            auth_store_path=pathlib.Path(self._tmp.name) / ".auth_tokens.json",
        )
        self.ws = _MockWS()
        self.loop = asyncio.get_running_loop()
        self.sess = srv.EmbodiedDuplexSession(
            self.ws,
            self.engine,
            self.hub,
            self.loop,
            video_enabled=True,
            session_id="ws_ls_test",
        )
        self.sess.dispatched_calls: list[tuple[str, str]] = []
        self.sess.text_turns: list[tuple[str, str]] = []

        async def _fake_dispatch(gate_label: str, wav: Any, text: str, kfs: Any, *, proposal_id: str = "") -> None:
            self.sess.dispatched_calls.append((gate_label, text))
            self.sess._append_user_history(text)

        async def _fake_start_text_turn(user_text: str, priority_tag: str = "P3") -> None:
            self.sess.text_turns.append((priority_tag, user_text))

        self.sess._dispatch_from_5state = _fake_dispatch  # type: ignore[method-assign]
        self.sess._start_text_turn = _fake_start_text_turn  # type: ignore[method-assign]
        self._stub_vis: dict[str, Any] = {
            "cam_on": True,
            "scene": "单人",
            "pose": "正视",
            "lip": "同步",
            "vis_tier": "HIGH",
            "face_px": 180,
            "yaw_deg": 2.0,
            "lip_act": 0.25,
            "mutual_chat": False,
            "gaze_shift_to_robot": False,
            "reason": "test",
        }

        def _fake_l1(
            wav_f32, text, tags, ai_speaking, speech_start_mono, speech_end_mono, is_prefix_probe,
            pcm_start_mono=None, use_camera=True,
        ):
            vision = dict(self._stub_vis) if use_camera else {"cam_on": False}
            return True, "PASS", {
                "dur_s": round(len(wav_f32) / vis_srv.IN_RATE, 3),
                "hf_ratio": 0.05,
                "active_rms_dbfs": -24.0,
                "eff_active_rms_dbfs": -24.0,
                "noise_floor_dbfs": -55.0,
                "snr_db": 31.0,
                "vision": vision,
            }

        self.sess._acoustic_vision_check = _fake_l1  # type: ignore[method-assign]
        self.wav = np.zeros(vis_srv.IN_RATE, dtype=np.float32)

    async def asyncTearDown(self) -> None:
        self.sess.closed = True
        self.hub.shutdown()
        self.engine.shutdown()
        self._tmp.cleanup()

    def test_01_pure_stop_and_mute_regex_contracts(self) -> None:
        for s in ("呃，不要讲。", "不要说话了。", "你闭嘴。", "闭嘴", "停一下，别再说了", "打住", "别说了", "停一下"):
            self.assertTrue(vis_srv.is_pure_stop_command(s), f"expected pure_stop=True for {s!r}")
        for s in ("停一下，帮我开灯", "静音", "别关灯", "以后不要自动关闭客厅灯", "关闭客厅灯"):
            self.assertFalse(vis_srv.is_pure_stop_command(s), f"expected pure_stop=False for {s!r}")

        for m in ("你从现在开始都不要再说话了。", "接下来都别说话了", "不要说话了。", "你闭嘴。", "闭嘴", "进入静音模式", "开启免打扰", "先安静一会儿"):
            self.assertTrue(vis_srv.is_mute_session_command(m), f"expected mute=True for {m!r}")
        for nm in ("静音", "取消静音", "以后不要自动关闭客厅灯", "停一下", "别说了", "呃，不要讲。", "停一下，帮我开灯"):
            self.assertFalse(vis_srv.is_mute_session_command(nm), f"expected mute=False for {nm!r}")

        for u in ("你可以说话了", "理想同学，退出静音模式", "关闭免打扰", "恢复语音对话"):
            self.assertTrue(vis_srv.is_unmute_session_command(u), f"expected unmute=True for {u!r}")

    def test_02_engagement_force_passive_and_history_ttl(self) -> None:
        eng = EngagementHysteresis(active_ttl_s=15.0)
        eng.arm_active_window()
        self.assertEqual(eng.current_state(), "ACTIVE_ENGAGED")
        self.assertEqual(eng.force_passive(), "PASSIVE_BACKGROUND")
        self.assertEqual(eng.current_state(), "PASSIVE_BACKGROUND")
        # Default EngagementHysteresis behavior remains untouched
        lbl, rsn, _ = eng.apply_policy("C", {"C": 0.70, "R": 0.30}, text="天气怎么样", vis_summary={"pose": "侧向旁人", "lip": "静止"})
        self.assertEqual((lbl, rsn), ("C", ""))

        now = time.monotonic()
        self.sess.history = [
            {"role": "user", "content": "old-u", "ts_mono": now - 600.0},
            {"role": "assistant", "content": "old-a", "ts_mono": now - 595.0},
        ]
        # Idle > 120s clears history fed to 5-state gate
        self.assertEqual(self.sess._get_fresh_gate_history(now_mono=now), [])

        # Recent active turn (<120s) keeps only items <=300s old
        self.sess.history.extend([
            {"role": "user", "content": "new-u", "ts_mono": now - 10.0},
            {"role": "assistant", "content": "new-a", "ts_mono": now - 8.0},
        ])
        fresh = self.sess._get_fresh_gate_history(now_mono=now)
        self.assertEqual([x["content"] for x in fresh], ["new-u", "new-a"])

    async def test_03_anti_spiral_cancel_and_rollback(self) -> None:
        t = vis_srv.TurnPlayback(turn_id=1, user_text="误触发问题")
        t.generating = True
        t.spoken_text = "我觉得你可以这样"
        self.sess.current_turn = t
        self.sess.history.append({"role": "user", "content": "误触发问题", "ts_mono": time.monotonic()})

        await self.sess.cancel_active_turn("pure_stop")
        self.assertIsNone(self.sess.last_turn_end_mono)
        # No "（被打断）" appended on pure_stop!
        self.assertFalse(any("被打断" in (x.get("content") or "") for x in self.sess.history))
        self.assertEqual(len(self.sess.qwen_committed_history), 0)

        now = time.monotonic()
        self.sess.history = [
            {"role": "user", "content": "old", "ts_mono": now - 100.0},
            {"role": "assistant", "content": "old-ans", "ts_mono": now - 98.0},
            {"role": "user", "content": "误触发", "ts_mono": now - 6.0},
            {"role": "assistant", "content": "抱歉我误会了", "ts_mono": now - 4.0},
        ]
        self.sess.qwen_committed_history = list(self.sess.history)
        self.sess.engagement.arm_active_window()
        popped = self.sess._rollback_last_turn_on_stop(window_s=20.0, now_mono=now)
        self.assertEqual(popped, 2)
        self.assertEqual([x["content"] for x in self.sess.history], ["old", "old-ans"])
        self.assertEqual([x["content"] for x in self.sess.qwen_committed_history], ["old", "old-ans"])
        self.assertEqual(self.sess.engagement.current_state(), "PASSIVE_BACKGROUND")

        # Normal barge_in STILL appends interrupted marker and caps qwen_committed_history at 24
        self.sess.qwen_committed_history = [{"role": "user", "content": f"h{i}", "ts_mono": now} for i in range(26)]
        t2 = vis_srv.TurnPlayback(turn_id=2, user_text="正常问题")
        t2.generating = True
        t2.spoken_text = "正常回答"
        self.sess.current_turn = t2
        self.sess.history = [{"role": "user", "content": "正常问题", "ts_mono": now}]
        await self.sess.cancel_active_turn("barge_in")
        self.assertTrue(self.sess.history[-1]["content"].endswith("（被打断）"))
        self.assertLessEqual(len(self.sess.qwen_committed_history), 24)

    async def test_04_voice_mute_arbiter_and_wakeword_unmute(self) -> None:
        now = time.monotonic()
        self.sess.history = [
            {"role": "user", "content": "误触发对话", "ts_mono": now - 5.0},
            {"role": "assistant", "content": "误回复", "ts_mono": now - 3.0},
        ]
        self.sess.engagement.arm_active_window()
        # 1. Mute command enters _voice_muted & rolls back recent false turn without calling 5-state classifier
        await self.sess._evaluate_and_route(
            self.wav, is_prefix_probe=False, ai_speaking=False, epoch=1, delta_t_s=3.0,
            pre_sv=("你从现在开始都不要再说话了。", ["NEUTRAL", "Speech"], 0.99),
        )
        self.assertTrue(self.sess._voice_muted)
        self.assertEqual(self.sess.history, [])
        self.assertEqual(self.sess.engagement.current_state(), "PASSIVE_BACKGROUND")
        self.assertEqual(len(self.engine.classify_calls), 0)
        self.assertTrue(any(m.get("type") == "voice_mute_status" and m.get("muted") is True for m in self.ws.sent))

        # 2. Meeting chatter while muted is blocked immediately as R_VOICE_MUTED
        await self.sess._evaluate_and_route(
            self.wav, is_prefix_probe=False, ai_speaking=False, epoch=2, delta_t_s=10.0,
            pre_sv=("书房客厅卧室这三个场景再限定一下", ["NEUTRAL", "Speech"], 0.99),
        )
        self.assertEqual(len(self.engine.classify_calls), 0)
        self.assertEqual(self.sess.dispatched_calls, [])
        self.assertTrue(any(m.get("type") == "gate_debug" and m.get("decision") == "R_VOICE_MUTED" for m in self.ws.sent))

        # 3. Arbiter suppresses PROACTIVE_SPEAK while muted, but allows P0 emergency alert
        self.sess._arbiter_seq = srv.enqueue_arbiter_event(
            self.sess._arbiter_heap, self.sess._arbiter_seq,
            ProactiveEvent(seq=1, ts=time.time(), priority="P2", kind="PROACTIVE_SPEAK", text="客厅灯还开着", epoch_id=self.hub.orch.epoch_id),
        )
        self.sess._arbiter_seq = srv.enqueue_arbiter_event(
            self.sess._arbiter_heap, self.sess._arbiter_seq,
            ProactiveEvent(seq=2, ts=time.time(), priority="P0", kind="STOP", text="碰撞危险", epoch_id=self.hub.orch.epoch_id),
        )
        self.sess._arbiter_wake.set()
        arb_task = asyncio.create_task(self.sess._arbiter_loop())
        await asyncio.sleep(0.08)
        self.sess.closed = True
        self.sess._arbiter_wake.set()
        await arb_task
        self.sess.closed = False
        self.assertEqual(len(self.sess.text_turns), 1)
        self.assertEqual(self.sess.text_turns[0][0], "P0")

        # 4. Wakeword unmutes and dispatches command in the same turn
        self.engine.next_cls = ("K", {"C": 0.02, "K": 0.96, "B": 0.0, "W": 0.0, "R": 0.02}, 1.1)
        await self.sess._evaluate_and_route(
            self.wav, is_prefix_probe=False, ai_speaking=False, epoch=3, delta_t_s=None,
            pre_sv=("理想同学，把客厅灯打开", ["NEUTRAL", "Speech"], 0.99),
        )
        self.assertFalse(self.sess._voice_muted)
        self.assertEqual(self.sess.dispatched_calls[-1], ("K", "理想同学，把客厅灯打开"))

        # 5. Pure stop immediately post-speech ("呃，不要讲。") cancels silently without calling classifier
        self.engine.classify_calls.clear()
        await self.sess._evaluate_and_route(
            self.wav, is_prefix_probe=False, ai_speaking=False, epoch=4, delta_t_s=2.0,
            pre_sv=("呃，不要讲。", ["NEUTRAL", "Speech"], 0.99),
        )
        self.assertEqual(len(self.engine.classify_calls), 0)
        self.assertFalse(self.sess._voice_muted)
        self.assertTrue(any(m.get("type") == "gate_debug" and m.get("decision") == "A_PURE_STOP_SILENT" for m in self.ws.sent))

    async def test_05_unattended_no_face_and_passive_off_axis_c_guards(self) -> None:
        self.sess.engagement.force_passive()
        self.engine.next_cls = ("C", {"C": 0.858, "K": 0.01, "B": 0.01, "W": 0.02, "R": 0.102}, 1.0)
        self._stub_vis.update({"cam_on": True, "scene": "无人遮挡", "pose": "未知", "lip": "未知"})
        await self.sess._evaluate_and_route(
            self.wav, is_prefix_probe=False, ai_speaking=False, epoch=10, delta_t_s=15.0,
            pre_sv=("对，再看一下后面的场景", ["NEUTRAL", "Speech"], 0.99),
        )
        self.assertEqual(self.sess.dispatched_calls, [])
        self.assertEqual(self.ws.sent[-1].get("decision"), "R_NO_FACE_CHAT_GUARD")

        # Passive off-axis C blocked
        self.engine.next_cls = ("C", {"C": 0.892, "K": 0.01, "B": 0.01, "W": 0.01, "R": 0.078}, 1.0)
        self._stub_vis.update({"cam_on": True, "scene": "单人", "pose": "侧向旁人", "lip": "未知"})
        await self.sess._evaluate_and_route(
            self.wav, is_prefix_probe=False, ai_speaking=False, epoch=11, delta_t_s=None,
            pre_sv=("所以我觉得这个方案可以再聊聊", ["NEUTRAL", "Speech"], 0.99),
        )
        self.assertEqual(self.sess.dispatched_calls, [])
        self.assertEqual(self.ws.sent[-1].get("decision"), "R_OFF_AXIS_PASSIVE_CHAT_GUARD")

        # Embodied K command STILL passes even with scene="无人遮挡"!
        self._stub_vis.update({"cam_on": True, "scene": "无人遮挡", "pose": "未知", "lip": "未知"})
        self.engine.next_cls = ("K", {"C": 0.02, "K": 0.95, "B": 0.0, "W": 0.01, "R": 0.02}, 1.0)
        await self.sess._evaluate_and_route(
            self.wav, is_prefix_probe=False, ai_speaking=False, epoch=12, delta_t_s=None,
            pre_sv=("把客厅灯打开", ["NEUTRAL", "Speech"], 0.99),
        )
        self.assertEqual(self.sess.dispatched_calls[-1], ("K", "把客厅灯打开"))

        # Wakeword C STILL passes even with scene="无人遮挡"!
        self.engine.next_cls = ("C", {"C": 0.85, "K": 0.02, "B": 0.0, "W": 0.01, "R": 0.12}, 1.0)
        await self.sess._evaluate_and_route(
            self.wav, is_prefix_probe=False, ai_speaking=False, epoch=13, delta_t_s=None,
            pre_sv=("理想同学，介绍一下你自己", ["NEUTRAL", "Speech"], 0.99),
        )
        self.assertEqual(self.sess.dispatched_calls[-1], ("C", "理想同学，介绍一下你自己"))


    async def test_06_explicit_unmute_and_qwen_replay_ttl(self) -> None:
        self.sess._voice_muted = True
        self.sess.text_turns.clear()
        await self.sess._evaluate_and_route(
            self.wav, is_prefix_probe=False, ai_speaking=False, epoch=20, delta_t_s=30.0,
            pre_sv=("你可以说话了", ["NEUTRAL", "Speech"], 0.99),
        )
        self.assertFalse(self.sess._voice_muted)
        self.assertTrue(any(m.get("type") == "gate_debug" and m.get("decision") == "C_VOICE_UNMUTED" for m in self.ws.sent))
        self.assertEqual(len(self.sess.text_turns), 1)

        # Verify open_upstream stale replay cutoff constant and filtering logic
        self.assertEqual(vis_srv.QWEN_REPLAY_MAX_AGE_S, 300.0)
        now = time.monotonic()
        hist = [
            {"role": "user", "content": "old-turn", "ts_mono": now - 600.0},
            {"role": "assistant", "content": "old-ans", "ts_mono": now - 595.0},
            {"role": "user", "content": "fresh-turn", "ts_mono": now - 30.0},
        ]
        replayed = [
            it["content"] for it in hist[-12:]
            if it.get("ts_mono") is None or (now - float(it["ts_mono"])) <= vis_srv.QWEN_REPLAY_MAX_AGE_S
        ]
        self.assertEqual(replayed, ["fresh-turn"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
