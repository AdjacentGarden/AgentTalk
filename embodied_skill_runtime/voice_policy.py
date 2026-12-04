"""Pure SSOT Voice Gate, Task-State, and VoiceOutputArbiter Policy Helpers.

Decoupled from CUDA/torch so both `server/smart_duplex_embodied_server.py` and offline
unit/integration tests share the exact same production decision logic.
"""
from __future__ import annotations

from collections import deque
import heapq
import re
import threading
import time
from typing import Any, Optional

from .safety_kernel import NPU_OVERHEAT_THRESHOLD_C, safe_float
from .world_memory import ProactiveEvent


PRIO_RANK: dict[str, int] = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}
WAKEWORD_RE = re.compile(r"(理想同学|礼想同学|理享同学|李想同学|理响同学)")
NON_SPEECH_SV_TAGS: frozenset[str] = frozenset({"Laughter", "Cough", "Applause", "Sneeze", "Cry", "BGM", "NOSPEECH"})


def compute_gate_task_state(
    hw_snap: dict[str, Any],
    *,
    has_pending_proposal: bool = False,
    has_awaiting_resume_confirm: bool = False,
) -> str:
    """Compute canonical 5-State Gate `task_state` (7 Li Xiang v3 states) with strict physical safety priority.

    Priority order:
      1. Halting chassis faults (`SAFE_STOP` / `FAULT` / `wheels_inhibited`) -> 硬件告警中
      2. Active chassis mobility (`NAV` / `MICRO_MOVE` / `FOLLOW`) -> 导航移动中 / 跟随中
         (never masked by non-halting warnings like low-battery!)
      3. Active confirmation slot (`PendingProposal` 35s or `AWAITING_CONFIRM` task resume) -> 待确认中
      4. Non-halting hardware warnings (low battery / NPU overheat / offline cam/lidar/imu) -> 硬件告警中
      5. Active fitness counting -> 健身计数中
      6. Active projector/media playback -> 投影播放中
      7. Idle -> 无
    """
    hw = hw_snap or {}
    mob = hw.get("mobility") or {}
    act = hw.get("actuators") or {}
    pwr = hw.get("power") or {}
    sens = hw.get("sensors_and_compute") or {}

    if mob.get("nav_stack_state") in ("SAFE_STOP", "FAULT") or mob.get("wheels_inhibited"):
        return "硬件告警中"

    mm = str(mob.get("motion_mode") or "IDLE")
    if mm in ("NAV", "MICRO_MOVE"):
        return "导航移动中"
    if mm == "FOLLOW":
        return "跟随中"

    if has_awaiting_resume_confirm or has_pending_proposal:
        return "待确认中"

    if (
        pwr.get("low_battery_warn")
        or safe_float(sens.get("npu_main_temp_c"), 50.0) >= NPU_OVERHEAT_THRESHOLD_C
        or sens.get("front_cam_ok") is False
        or sens.get("lidar_ok") is False
        or sens.get("imu_ok") is False
    ):
        return "硬件告警中"

    if act.get("fitness_state") == "running":
        return "健身计数中"
    if act.get("projector_power") == "on" or act.get("media_state") == "playing":
        return "投影播放中"
    return "无"


def resolve_5state_split_mass(gate_label: str, scores: dict[str, float]) -> tuple[str, bool]:
    """Resolve C/K probability split-mass dead-zone when P(C)+P(K) >= 0.50 beats R.

    Example: C=0.34, K=0.31, R=0.35 -> raw argmax picks R even though combined
    accept probability P(C)+P(K)=0.65 > P(R)=0.35. Promote cleanly to argmax(C, K).
    """
    sc = scores or {}
    p_c = safe_float(sc.get("C"), 0.0)
    p_k = safe_float(sc.get("K"), 0.0)
    p_r = safe_float(sc.get("R"), 0.0)
    p_accept = p_c + p_k
    if gate_label == "R" and p_accept >= 0.50 and p_accept > p_r:
        return ("K" if p_k >= p_c else "C"), True
    return gate_label, False


def should_retract_barge_confirmed(
    lbl: str,
    scores: dict[str, float],
    *,
    pose: str = "未知",
    lip: str = "未知",
    vision_veto_enabled: bool = False,
    post_guard_reason: str = "",
) -> bool:
    """Retract a false prefix barge-in if full utterance is deterministic post-guard R or overwhelming semantic R.

    In pure-semantic mode (`vision_veto_enabled=False`, default), side-facing or off-camera
    speakers are NEVER retracted by visual pose/lip cues.
    """
    sc = scores or {}
    p_accept = safe_float(sc.get("C"), 0.0) + safe_float(sc.get("K"), 0.0)
    p_r = safe_float(sc.get("R"), 0.0)
    if lbl != "R":
        return False
    if post_guard_reason:
        return True
    if p_r >= 0.75 and p_accept < 0.25:
        return True
    if vision_veto_enabled and (pose == "侧向旁人" or lip == "静止"):
        return True
    return False


def can_silent_pure_stop(
    is_pure_stop: bool,
    *,
    hw_snap: dict[str, Any],
    has_active_tasks: bool,
    has_active_leases: bool,
    has_awaiting_resume_confirm: bool,
    has_pending_proposal: bool = False,
) -> bool:
    """True ONLY when a pure stop utterance should silently stop TTS without touching robot tasks/leases/proposals."""
    if not is_pure_stop:
        return False
    mob = (hw_snap or {}).get("mobility") or {}
    is_physically_moving = str(mob.get("motion_mode") or "IDLE") in ("NAV", "FOLLOW", "MICRO_MOVE")
    if (
        is_physically_moving
        or has_active_tasks
        or has_active_leases
        or has_awaiting_resume_confirm
        or has_pending_proposal
    ):
        return False
    return True


_NARROW_CHASSIS_STOP_RE = re.compile(
    r"^(?:理想同学|小智)?(?:快|赶紧|先|请)?(?:别动|别动了|停下|停住|站住|别走了|全部停下|急停|紧急停止|停下来|别跟着了|别跟了)(?:吧|了|啦|啊)?$"
)


def is_narrow_emergency_stop_utterance(text: str) -> bool:
    """Identify an exact local emergency command, excluding questions and compounds."""
    utterance = str(text or "").strip()
    if not utterance or re.search(r"[？?⁇⁈⁉]|为什么|怎么|为啥|干嘛|干什么|问你|是不是|吗$", utterance):
        return False
    clean = re.sub(r"[\s，,。\.!！~～、]+", "", utterance)
    return bool(clean and len(clean) <= 14 and _NARROW_CHASSIS_STOP_RE.fullmatch(clean))


def is_narrow_emergency_chassis_stop(text: str, hw_snap: dict[str, Any]) -> bool:
    """Narrow local stop usable while the chassis is moving, including while muted."""
    mobility = (hw_snap or {}).get("mobility") or {}
    motion_mode = str(mobility.get("motion_mode") or "IDLE")
    return motion_mode in ("NAV", "FOLLOW", "MICRO_MOVE") and is_narrow_emergency_stop_utterance(text)


def is_proactive_event_stale(ev: ProactiveEvent, current_epoch: int) -> bool:
    """Check whether a queued ProactiveEvent is superseded by a newer epoch.

    Honors `ev.meta['valid_through_epoch']` so a fused AUTO_RESUME FINAL_SUMMARY from epoch N
    remains valid across the immediate epoch N -> N+1 auto-resume launch.
    """
    if ev.kind == "HW_ALERT" or ev.epoch_id is None:
        return False
    valid_through = (ev.meta or {}).get("valid_through_epoch")
    eff_ep = int(ev.epoch_id)
    if valid_through is not None:
        try:
            eff_ep = max(eff_ep, int(valid_through))
        except (TypeError, ValueError):
            pass
    return eff_ep < int(current_epoch)


def enqueue_arbiter_event(
    heap: list[tuple[int, int, ProactiveEvent]],
    seq: int,
    ev: ProactiveEvent,
    max_size: int = 32,
) -> int:
    """Insert event into the priority arbiter heap with ACK/FITNESS_REP coalescing and bounded size."""
    rank = PRIO_RANK.get(ev.priority, 3)
    if ev.kind == "FINAL_SUMMARY" and ev.epoch_id is not None:
        heap[:] = [
            item for item in heap
            if not (item[2].kind in ("ACK", "FITNESS_REP") and item[2].epoch_id == ev.epoch_id)
        ]
        heapq.heapify(heap)
    elif ev.kind == "FITNESS_REP" and ev.epoch_id is not None:
        heap[:] = [
            item for item in heap
            if not (item[2].kind == "FITNESS_REP" and item[2].epoch_id == ev.epoch_id)
        ]
        heapq.heapify(heap)
    seq += 1
    heapq.heappush(heap, (rank, seq, ev))
    if len(heap) > max_size:
        # Keep highest-priority (lowest rank) and newest events
        heap.sort(key=lambda x: (x[0], -x[1]))
        del heap[max_size:]
        heapq.heapify(heap)
    return seq


def should_defer_arbiter_event(
    rank: int,
    *,
    in_speech: bool,
    is_ai_speaking: bool,
    qwen_in_flight: bool,
    active_turn_priority: str = "P3",
) -> bool:
    """Prevent P0/P1 from self-preempting same-or-higher priority TTS turns while P0 immediately preempts P1/P2/P3/speech."""
    if rank == 0:
        return bool((is_ai_speaking or qwen_in_flight) and active_turn_priority == "P0")
    if rank == 1:
        if in_speech:
            return True
        if (is_ai_speaking or qwen_in_flight) and active_turn_priority in ("P0", "P1"):
            return True
        return False
    return bool(in_speech or is_ai_speaking or qwen_in_flight)


# =============================================================================
# V2 Multi-Person & Far-Field Policies:
#   1. AdaptiveNoiseFloor + evaluate_l1_acoustic_gate (replaces static -31.5 dBFS hard kill)
#   2. EngagementHysteresis (PASSIVE_BACKGROUND <-> ACTIVE_ENGAGED + Mutual-Gaze + Gaze-Shift)
#   3. parse_natural_identity_intent (zero-pre-registration natural person memory parsing)
# =============================================================================


class AdaptiveNoiseFloor:
    """Thread-safe rolling 10-second ambient noise floor estimator (20th percentile of non-speech frames)."""

    def __init__(self, *, window_s: float = 10.0, default_dbfs: float = -50.0, max_samples: int = 300) -> None:
        self.window_s = float(window_s)
        self.default_dbfs = float(default_dbfs)
        self._samples: deque[tuple[float, float]] = deque(maxlen=int(max_samples))
        self._lock = threading.Lock()

    def update_ambient(self, rms_dbfs: float, ts_mono: Optional[float] = None) -> float:
        now = time.monotonic() if ts_mono is None else float(ts_mono)
        val = max(-80.0, min(-15.0, float(rms_dbfs)))
        with self._lock:
            self._samples.append((now, val))
            cutoff = now - self.window_s
            while self._samples and self._samples[0][0] < cutoff:
                self._samples.popleft()
            return self._compute_locked()

    def _compute_locked(self) -> float:
        if len(self._samples) < 5:
            return self.default_dbfs
        vals = sorted(v for _, v in self._samples)
        idx = max(0, min(len(vals) - 1, int(0.20 * (len(vals) - 1))))
        return round(max(-65.0, min(-28.0, float(vals[idx]))), 2)

    def get_floor_dbfs(self, ts_mono: Optional[float] = None) -> float:
        now = time.monotonic() if ts_mono is None else float(ts_mono)
        with self._lock:
            cutoff = now - self.window_s
            while self._samples and self._samples[0][0] < cutoff:
                self._samples.popleft()
            return self._compute_locked()


def evaluate_l1_acoustic_gate(
    *,
    active_rms_dbfs: float,
    eff_active_rms_dbfs: float,
    noise_floor_dbfs: float,
    text: str,
    tags: list[str] | tuple[str, ...],
    vis_summary: Optional[dict[str, Any]] = None,
    engage_state: str = "PASSIVE_BACKGROUND",
    min_abs_silent_dbfs: float = -48.0,
    soft_far_field_dbfs: float = -30.0,
    min_snr_db: float = 5.0,
    vision_veto_enabled: bool = False,
) -> tuple[bool, str, float]:
    """Adaptive noise-floor SNR L1 acoustic gate.

    In pure-semantic mode (`vision_veto_enabled=False`, default), NEVER rejects clear speech
    based on visual pose/vis_tier/mutual_chat/off-camera status — only true silence, empty ASR,
    non-speech paralinguistics, and low SNR (< min_snr_db without wakeword) are filtered.
    Returns `(passed, reason, snr_db)`.
    """
    txt = str(text or "").strip()
    has_wake = bool(WAKEWORD_RE.search(txt))
    snr_db = round(float(eff_active_rms_dbfs) - float(noise_floor_dbfs), 2)

    if float(active_rms_dbfs) < float(min_abs_silent_dbfs):
        return False, "R_SILENT", snr_db

    if not txt and any(t in NON_SPEECH_SV_TAGS for t in (tags or [])):
        return False, "R_PARALINGUISTIC", snr_db
    if not txt:
        return False, "R_EMPTY_ASR", snr_db

    if snr_db < float(min_snr_db) and not has_wake:
        return False, "R_LOW_SNR", snr_db

    if not vision_veto_enabled:
        if float(eff_active_rms_dbfs) < float(soft_far_field_dbfs):
            return True, "PASS_L1_EXEMPT" if has_wake else "PASS_L1_SEMANTIC", snr_db
        return True, "PASS_L1", snr_db

    # Legacy visual-coupled far-field buffer zone (only when vision_veto_enabled=True)
    if float(eff_active_rms_dbfs) < float(soft_far_field_dbfs):
        vis = vis_summary or {}
        vis_pose = str(vis.get("pose") or "未知")
        vis_tier = str(vis.get("vis_tier") or "LOW")
        mutual_chat = bool(vis.get("mutual_chat"))
        gaze_shift = bool(vis.get("gaze_shift_to_robot"))
        ac_hint = str(vis.get("acoustic_facing_hint") or "neutral")
        frontal_ok = (vis_pose == "正视") and (vis_tier in ("HIGH", "MEDIUM")) and (not mutual_chat)

        if (
            has_wake
            or frontal_ok
            or gaze_shift
            or (ac_hint == "frontal" and not mutual_chat)
            or engage_state == "ACTIVE_ENGAGED"
            or snr_db >= 12.0
        ):
            return True, "PASS_L1_EXEMPT", snr_db
        return False, "R_FAR_FIELD_ADAPTIVE", snr_db

    return True, "PASS_L1", snr_db


class EngagementHysteresis:
    """Two-state engagement tracker (`PASSIVE_BACKGROUND` <-> `ACTIVE_ENGAGED`).

    In pure-semantic mode (`vision_veto_enabled=False`, default), visual pose, lip-sync,
    off-camera absence, and mutual-gaze NEVER veto or suppress robot commands — decisions
    rely purely on the semantic 5-state 1.5B Gate while still tracking engagement windows.
    """

    def __init__(
        self,
        *,
        active_ttl_s: float = 15.0,
        rejects_to_passive: int = 2,
        passive_strict_thr: float = 0.85,
        passive_frontal_thr: float = 0.52,
        gaze_shift_thr: float = 0.45,
        active_thr: float = 0.50,
        vision_veto_enabled: bool = False,
    ) -> None:
        self.active_ttl_s = float(active_ttl_s)
        self.rejects_to_passive = int(rejects_to_passive)
        self.passive_strict_thr = float(passive_strict_thr)
        self.passive_frontal_thr = float(passive_frontal_thr)
        self.gaze_shift_thr = float(gaze_shift_thr)
        self.active_thr = float(active_thr)
        self.vision_veto_enabled = bool(vision_veto_enabled)
        self._lock = threading.Lock()
        self._state: str = "PASSIVE_BACKGROUND"
        self._last_engaged_mono: float = 0.0
        self._consecutive_rejects: int = 0

    def current_state(self, now_mono: Optional[float] = None) -> str:
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            if self._state == "ACTIVE_ENGAGED" and (now - self._last_engaged_mono) > self.active_ttl_s:
                self._state = "PASSIVE_BACKGROUND"
            return self._state

    def arm_active_window(self, now_mono: Optional[float] = None) -> None:
        """Enter ACTIVE_ENGAGED after robot proactively speaks/asks a question so short replies ('好/开吧') pass."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            self._state = "ACTIVE_ENGAGED"
            self._last_engaged_mono = now
            self._consecutive_rejects = 0

    def force_passive(self) -> str:
        """Immediately drop back to PASSIVE_BACKGROUND (e.g. after pure-stop / mute / rollback)."""
        with self._lock:
            self._state = "PASSIVE_BACKGROUND"
            self._last_engaged_mono = 0.0
            self._consecutive_rejects = self.rejects_to_passive
            return self._state

    def apply_policy(
        self,
        gate_label: str,
        gate_scores: dict[str, float],
        *,
        text: str,
        vis_summary: Optional[dict[str, Any]] = None,
        now_mono: Optional[float] = None,
        ai_speaking: bool = False,
        is_prefix: bool = False,
        task_state: str = "无",
    ) -> tuple[str, str, dict[str, Any]]:
        """Apply engagement hysteresis, mutual-gaze suppression, and gaze-shift first-turn wakeup.

        Returns `(effective_label, override_reason, info_dict)` where `override_reason == ""` means unchanged.
        """
        now = time.monotonic() if now_mono is None else float(now_mono)
        state = self.current_state(now)
        sc = gate_scores or {}
        p_c = safe_float(sc.get("C"), 0.0)
        p_k = safe_float(sc.get("K"), 0.0)
        p_accept = p_c + p_k
        best_ck = "K" if p_k >= p_c else "C"

        vis = vis_summary or {}
        has_wake = bool(WAKEWORD_RE.search(str(text or "")))
        mutual_chat = bool(vis.get("mutual_chat"))
        gaze_shift = bool(vis.get("gaze_shift_to_robot")) and (not mutual_chat)
        vis_pose = str(vis.get("pose") or "未知")
        vis_lip = str(vis.get("lip") or "未知")
        vis_tier = str(vis.get("vis_tier") or "LOW")
        ac_hint = str(vis.get("acoustic_facing_hint") or "neutral")
        speaker_switched = bool(vis.get("speaker_switched"))
        clear_frontal_speaker = (
            vis_pose == "正视"
            and vis_lip == "同步"
            and vis_tier in ("HIGH", "MEDIUM")
        )

        info = {
            "engage_state": state,
            "has_wakeword": has_wake,
            "mutual_chat": mutual_chat,
            "gaze_shift": gaze_shift,
            "acoustic_facing_hint": ac_hint,
            "speaker_switched": speaker_switched,
            "p_accept": round(p_accept, 4),
            "threshold_used": None,
            "vision_veto_enabled": self.vision_veto_enabled,
        }

        if is_prefix or ai_speaking:
            return gate_label, "", info

        # Pure-Semantic Mode (v10 default): NEVER block or suppress commands via visual pose/lip/off-camera/mutual-gaze!
        if not self.vision_veto_enabled:
            info["threshold_used"] = self.active_thr
            return gate_label, "", info

        # 1. Mutual-Gaze Chat Suppression: two people turned toward each other without naming the robot
        if mutual_chat and (not has_wake):
            info["threshold_used"] = 0.96
            if gate_label in ("C", "K") and p_accept < 0.96:
                return "R", "R_MUTUAL_GAZE_SUPPRESS", info
            return gate_label, "", info

        # 2. Gaze-Shift First-Turn Wakeup: speaker just turned from side/peer -> frontal robot with lip-sync!
        if gaze_shift:
            info["threshold_used"] = self.gaze_shift_thr
            if gate_label == "R" and p_accept >= self.gaze_shift_thr:
                return best_ck, f"{best_ck}_GAZE_SHIFT_WAKE", info
            return gate_label, "", info

        # 2.2 Active confirmation slot (`待确认中`): allow short confirmation/rejection cleanly unless bystander/silent-lip!
        if task_state == "待确认中" and vis_pose != "侧向旁人" and vis_lip != "静止":
            info["threshold_used"] = self.active_thr
            return gate_label, "", info

        # 2.5 Personal Δhf_ratio off-axis acoustic cue (voiceprint feeds back into "To Me" when vision is uncertain/far!)
        if ac_hint == "off_axis" and (not has_wake) and (not clear_frontal_speaker):
            info["threshold_used"] = self.passive_strict_thr
            if gate_label in ("C", "K") and p_accept < self.passive_strict_thr:
                return "R", "R_ACOUSTIC_OFF_AXIS_SUPPRESS", info
            return gate_label, "", info

        # 2.8 Speaker-Switch Protection during ACTIVE_ENGAGED:
        # If robot was talking to Person A and Person B speaks without wakeword or clear frontal gaze,
        # do NOT let Person B's background chatter ride on Person A's 15s ACTIVE_ENGAGED window!
        if state == "ACTIVE_ENGAGED" and speaker_switched and (not has_wake) and (not clear_frontal_speaker):
            info["threshold_used"] = self.passive_strict_thr
            if gate_label in ("C", "K") and p_accept < self.passive_strict_thr:
                return "R", "R_SPEAKER_SWITCH_SUPPRESS", info
            return gate_label, "", info

        # 3. PASSIVE_BACKGROUND strict anti-false-wakeup guard (distance-tier aware!)
        vis_scene = str(vis.get("scene") or "未知")
        medium_frontal_speaker = (
            vis_tier == "MEDIUM"
            and vis_pose == "正视"
            and vis_lip != "静止"
            and not mutual_chat
        )
        if state == "PASSIVE_BACKGROUND" and (not has_wake):
            if clear_frontal_speaker:
                eff_thr = self.passive_frontal_thr
            elif medium_frontal_speaker:
                # Medium distance frontal speaker (small mouth -> lip=未知): respond smoothly on 1st turn!
                eff_thr = 0.56
            elif vis_tier == "LOW" and ac_hint == "frontal":
                # Far-field vision degraded to LOW, but speaker's personal Δhf_ratio matches crisp frontal direct sound!
                eff_thr = 0.62
            elif vis_tier == "LOW" and vis_scene == "单人" and ac_hint != "off_axis":
                # Far-field single person (no peer present): allow clear robot-directed speech on 1st turn
                eff_thr = 0.65
            else:
                eff_thr = self.passive_strict_thr
            info["threshold_used"] = eff_thr
            if gate_label in ("C", "K") and p_accept < eff_thr:
                return "R", "R_PASSIVE_BG_SUPPRESS", info
            return gate_label, "", info

        # 4. ACTIVE_ENGAGED (or explicit wakeword): smooth follow-up
        info["threshold_used"] = self.active_thr
        return gate_label, "", info

    def record_outcome(
        self,
        *,
        accepted: bool,
        now_mono: Optional[float] = None,
        mutual_chat: bool = False,
    ) -> str:
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            if accepted:
                self._state = "ACTIVE_ENGAGED"
                self._last_engaged_mono = now
                self._consecutive_rejects = 0
            else:
                self._consecutive_rejects += 1
                if mutual_chat or self._consecutive_rejects >= self.rejects_to_passive:
                    self._state = "PASSIVE_BACKGROUND"
            return self._state

    def touch_engaged(self, now_mono: Optional[float] = None) -> None:
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            self._state = "ACTIVE_ENGAGED"
            self._last_engaged_mono = now
            self._consecutive_rejects = 0

    def reset(self) -> None:
        with self._lock:
            self._state = "PASSIVE_BACKGROUND"
            self._last_engaged_mono = 0.0
            self._consecutive_rejects = 0


_BAD_NAME_TOKENS = frozenset({
    "谁", "什么", "哪个", "哪位", "机器人", "理想同学", "小智", "人类", "男人", "女人",
    "男生", "女生", "朋友", "旁人", "路人", "这里", "那里", "客厅", "卧室", "书房",
    "学生", "老师", "医生", "中国人", "新手", "用户", "客户", "主人",
    "好", "好的", "嗯", "不是", "没有", "不知道", "算了", "不用", "不行", "可以",
    "人脸", "声纹", "名字", "身份", "个人档案", "面部", "记忆", "信息",
    "他", "她", "它", "那个人", "这个人", "别人", "某人", "那位", "这位",
})

_IDENTITY_GREETING = (
    r"(?:(?:嗯|呃|额)[，,\s]*)*(?:(?:你好|您好|嗨|哈喽)[，,\s]*)?"
)
_IDENTITY_POLITE_PREFIX = r"(?:(?:请|麻烦|帮我|你|先|现在)[，,\s]*)*"
_PERSON_NAME_CHAR = r"[\u4e00-\u9fa5A-Za-z0-9]"
_SELF_NAMING_PHRASE = r"(?:我叫|叫我|称呼我(?:为)?)"
_SELF_INTRO_CLOSING = r"(?:[，,\s]+(?:很高兴认识你|请多关照))?"

_REMEMBER_PEER_PAT = re.compile(
    r"(?:(?:请你?|麻烦你?|帮我)?(?:记住|认识一下|介绍一下)[，,\s]*)?"
    r"(?P<side>左|右|中)(?:边|侧|间)(?P<description>[^，。！？,!?；;]{0,10}?)(?:是|叫)(?:我)?"
    rf"(?P<name>{_PERSON_NAME_CHAR}{{1,8}})"
)
_UNCONFIRMED_SIDE_NAMING_PAT = re.compile(
    r"(?:不(?:再|一定|能|会|该|要|用|必|算|像|可以|确定|清楚|准)?|没(?:有)?(?:人|谁)?|未(?:必)?|别(?:再)?|非|"
    r"可能|也许|好像|应该|大概|似乎|估计|难道|看起来)(?:[\s就才也还]|真的?)*$"
)
_REMEMBER_SELF_EXPLICIT_PAT = re.compile(
    rf"{_IDENTITY_GREETING}{_IDENTITY_POLITE_PREFIX}"
    rf"(?:(?:记住|记一下|以后|你可以)[，,\s]*(?:我是|{_SELF_NAMING_PHRASE})|{_SELF_NAMING_PHRASE})"
    rf"(?P<name>{_PERSON_NAME_CHAR}{{1,8}}){_SELF_INTRO_CLOSING}"
)
_REMEMBER_SELF_BARE_IS_PAT = re.compile(
    rf"{_IDENTITY_GREETING}我是(?P<name>{_PERSON_NAME_CHAR}{{1,5}}){_SELF_INTRO_CLOSING}"
)
_ENROLLMENT_NAME_RETRACTION_PAT = re.compile(
    r"不对|(?:说|讲|叫|记|认|弄)错|开玩笑|收回|(?:别|无需|先不)(?:再)?(?:记|登记|录入|注册|叫|称呼)"
)
_LAZY_NAME_REFUSAL_PAT = re.compile(
    rf"^{_IDENTITY_GREETING}"
    r"(?:(?:那|就)?我?(?:先|还|暂时)?(?:不(?:方便|想|愿意|能|说|叫)|没(?:想好|有?叫)|并非)|下次(?:再|吧))"
)
_FORGET_DIRECTIVE_RE = re.compile(
    r"^(?:(?:理想同学|小智)[，,\s]*)?(?:(?:请|帮我|麻烦你?|请你|先|现在)\s*)*"
    r"(?:忘掉|忘记|删除|删掉|清除)(?P<target>[\u4e00-\u9fa5A-Za-z0-9]{1,28})$"
)
_BIOMETRIC_TERM = r"(?:人脸|声纹|身份|姓名|名字|个人档案|面部)"
_FORGET_SUFFIX_RE = re.compile(rf"(?:的?{_BIOMETRIC_TERM}(?:记忆|信息|档案)?|的?(?:记忆|信息)|的)$")
_FORGET_SELF_TARGET_RE = re.compile(rf"我(?:的?{_BIOMETRIC_TERM}(?:记忆|信息|档案)?)?")
_DELETION_VERB = r"(?:忘掉|忘记|删除|删掉|清除)"
_IDENTITY_DELETION_REFERENCE_RE = re.compile(
    rf"{_DELETION_VERB}[^，。！？,!?]{{0,20}}{_BIOMETRIC_TERM}|"
    rf"{_BIOMETRIC_TERM}[^，。！？,!?]{{0,20}}{_DELETION_VERB}"
)
_ASK_WHO_PAT = re.compile(
    r"(?:你知道|猜猜|认得出|能认出|看得出|能分清)?(?:现在|刚才|刚刚|正在)?(?:是)?(?:谁|哪位)在?(?:跟你|和你|对我|跟)?说话|"
    r"(?:说话的是谁|跟你说话的是哪位|和你说话的是谁|刚才谁叫你|刚才谁在叫你|我们俩谁在说话)|"
    r"(?:你知道|认得|认识|记得)(?:我(?:现在)?|左边[^，。！？]{0,4}|右边[^，。！？]{0,4})是谁吗?|"
    r"(?:左边|右边|中间)[^，。！？]{0,6}是谁|"
    r"(?:镜头前|画面里|前面)有几个人|"
    r"我是谁[？?]?$|你认识我吗|认一下我是谁|我叫什么名字"
)
_LAZY_NAME_PAT = re.compile(
    r"^(?:理想同学[，,]?)?(?:那|就)?(?:叫我|我叫|我是|喊我|称呼我)?([\u4e00-\u9fa5A-Za-z0-9]{1,6})(?:就行|就行了|吧|好啦|好了|呀|啊)?$"
)


def _clean_person_name(raw: str) -> str:
    s = re.sub(r"(?:就行|就行了|吧|好啦|好了|呀|啊|哦|呢|啦)$", "", (raw or "").strip())
    s = re.sub(r"[，。！？、,.!?~\s]", "", s)
    if not s or len(s) > 8 or s in _BAD_NAME_TOKENS:
        return ""
    if any(k in s for k in ("什么", "怎么", "为什么", "天气", "开灯", "关灯", "俯卧撑", "电影", "客厅", "卧室", "不是", "不太", "真的", "任务", "取消", "停止", "暂停", "导航", "打开", "关闭", "算了", "不要", "不用", "知道")):
        return ""
    return s


def _clean_enrollment_name(raw: str) -> str:
    name = _clean_person_name(raw)
    if name == "我" or _ENROLLMENT_NAME_RETRACTION_PAT.search(name):
        return ""
    return name


def parse_natural_identity_intent(
    text: str,
    *,
    has_pending_bind: bool = False,
) -> Optional[dict[str, Any]]:
    """Parse zero-pre-registration natural person-memory utterances cleanly.

    Returns one of:
      - {"action": "remember", "name": "...", "side_hint": "" | "左" | "右" | "中"}
      - {"action": "forget", "name": "" | "..."}  (empty name means current active speaker)
      - {"action": "ask_who"}
      - {"action": "lazy_bind", "name": "..."}    (only when has_pending_bind=True)
      - None
    """
    raw_text = (text or "").strip()
    clean = re.sub(r"[，。！？、,.!?~]+$", "", raw_text)
    is_question = (
        bool(re.search(r"[?？][。！!~\s]*$", raw_text))
        or clean.endswith(("吗", "么", "对吧", "是吧", "对不对"))
    )
    if not clean:
        return None

    from .intent_router import has_affirmative_pause as _vp_aff_pause
    _TASK_CTRL_PAT = re.compile(
        r"(?:取消(?:任务|全部|当前)?|全部取消|停止(?:任务|导航|跟|计数|播放)?|暂停(?:任务|播放|计数)?|"
        r"别做|不做|别走|别跟|别放|不数|算了|停下来?|站住|停住|"
        r"开灯|关灯|打开.{0,8}灯|关闭.{0,8}灯|去客厅|去卧室|去书房|放电影|俯卧撑|深蹲|引体向上|提醒|投影|PPT|ppt|音量|静音)"
    )
    if _vp_aff_pause(clean) or _TASK_CTRL_PAT.search(clean):
        return None

    # 1. Forget person identity memory ONLY ("忘掉我", "别记住我了", "删除我的人脸记忆", "忘掉小明")
    #    NEVER hijack preference/diet/habit/pet/object/location memory ("忘掉我不吃辣", "忘掉我的咖啡偏好", "忘记我办公室在十楼")!
    if not is_question and re.match(r"^(?:理想同学[，,]?)?(?:别记(?:住)?我(?:了|吧)?|不要记(?:住)?我(?:了|吧)?|删(?:掉|除)?我(?:的)?(?:人脸|声纹|名字|身份))$", clean):
        return {"action": "forget", "name": ""}
    _NON_ID_MEMORY_GUARD = (
        r"(房间|客厅|卧室|书房|白墙|厨房|阳台|厕所|卫生间|提醒|任务|历史|记录|"
        r"不吃|爱吃|偏好|习惯|过敏|忌口|喜欢|讨厌|咖啡|茶|饮|食物|办公室|公司|上班|起床|睡觉|"
        r"猫|狗|宠物|钥匙|遥控器|药盒|护照|眼镜|手机|充电器|钱包|车|鞋码|体重|生日|禁区|"
        r"默认|音量|亮度|色温|自动|授权|规则|场景|位置|在哪|放哪|抽屉|柜子)"
    )
    if not re.search(_NON_ID_MEMORY_GUARD, clean):
        directive = _FORGET_DIRECTIVE_RE.fullmatch(clean) if not is_question else None
        if directive:
            target_text = re.sub(r"(?:吧|了)$", "", directive.group("target"))
            if _FORGET_SELF_TARGET_RE.fullmatch(target_text):
                return {"action": "forget", "name": ""}
            target_name = _clean_person_name(_FORGET_SUFFIX_RE.sub("", target_text))
            if target_name and "我" not in target_text:
                return {"action": "forget", "name": target_name}
        if _IDENTITY_DELETION_REFERENCE_RE.search(clean):
            return {"action": "forget_error", "error": "unconfirmed_directive", "name": ""}

    # 2. Ask who is speaking / who I am (standalone question only!)
    _clean_no_wake = re.sub(rf"^(?:{WAKEWORD_RE.pattern}|小智)[，,\s]*", "", clean).strip()
    _clean_no_wake_q = re.sub(r"^(?:请问|那)", "", re.sub(r"[吗呢呀啊]+$", "", _clean_no_wake)).strip()
    if _clean_no_wake and (not re.search(r"[，,；;]", _clean_no_wake)) and (
        _ASK_WHO_PAT.fullmatch(_clean_no_wake) or (_clean_no_wake_q and _ASK_WHO_PAT.fullmatch(_clean_no_wake_q))
    ):
        return {"action": "ask_who"}

    if is_question:
        return None

    # 3. Remember peer by side ("右边穿白衣服的是小红", "左边叫张三").
    m_peer = _REMEMBER_PEER_PAT.fullmatch(_clean_no_wake)
    if m_peer:
        # A describing phrase may contain a negation. Check its end, next to the naming verb.
        if _UNCONFIRMED_SIDE_NAMING_PAT.search(m_peer["description"]):
            return None
        nm = _clean_enrollment_name(m_peer["name"])
        return {"action": "remember", "name": nm, "side_hint": m_peer["side"]} if nm else None

    # 4. Require a complete self-introduction or naming request.
    if not re.search(r"我是(?:来|想|要|去|在|觉得|说|问|准备|打算|帮)", clean):
        m_self = (
            _REMEMBER_SELF_EXPLICIT_PAT.fullmatch(_clean_no_wake)
            or _REMEMBER_SELF_BARE_IS_PAT.fullmatch(_clean_no_wake)
        )
        if m_self:
            nm = _clean_enrollment_name(m_self["name"])
            return {"action": "remember", "name": nm, "side_hint": ""} if nm else None

    # 5. Lazy follow-up bind after robot asked "怎么称呼你" (30s pending window).
    if (
        has_pending_bind and len(clean) <= 10
        and not _LAZY_NAME_REFUSAL_PAT.search(_clean_no_wake)
        and not re.search(r"(?:不要|别|不用|取消|停止|暂停|算了|没有|不是|不知道|什么|谁|哪里|为什么|怎么|吗|？|\?)", clean)
    ):
        m_lazy = _LAZY_NAME_PAT.fullmatch(clean)
        if m_lazy:
            nm = _clean_enrollment_name(m_lazy[1])
            if nm:
                return {"action": "lazy_bind", "name": nm, "side_hint": ""}

    return None
