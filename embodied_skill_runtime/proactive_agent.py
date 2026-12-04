"""Agent-Driven Autonomous Proactive Interaction Engine (`ProactiveAgent` + `ThinEtiquetteShell`).

Philosophy (v9):
  - ZERO hardcoded scenario rules ("if dark -> open light", "if person_enter -> greet").
  - Layer 1 (`GenericAttentionWakeup`): domain-agnostic attention pulse whenever the world
    meaningfully changes (visual novelty, presence shift, task/dialogue finish, memory delta,
    due reminder, query result, or calm ambient check governed by the Agent's own hint).
  - Layer 2 (`ProactiveAgent` powered by multimodal `deepseek-flash`): receives live SoM
    camera keyframe + real-time hardware/IoT/task/dialogue context + scoped Memory Working
    Card + past proactive feedback history, and AUTONOMOUSLY decides:
      SILENT | NOTE_ONLY | SPEAK (+ optional PendingProposal) | ACT
  - Layer 3 (`ThinEtiquetteAndSafetyShell`): domain-agnostic turn-taking floor lock
    (never interrupts live speech or mutual_chat), TTL expiry, outcome-aware cooldowns
    (ENGAGED / IGNORED / REJECTED), and `ACT` safety/authorization downgrade to SPEAK+Proposal.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import datetime
import inspect
import json
import threading
import time
import uuid
from typing import Any, Callable, Optional, Sequence

from .deepseek_client import DeepSeekFlashClient
from .embodied_memory_mixin import MemoryInboxAdmissionError
from .plan_compiler import PlanCompiler
from .safety_kernel import CAPABILITY_BOUNDARIES_TEXT
from .tool_registry import render_compact_tool_catalog
from .world_memory import ReminderDispatch, WorldBlackboard, WorldGraphStore


def build_proactive_system_prompt() -> str:
    tools_brief = render_compact_tool_catalog()
    return f"""你是室内家庭具身智能机器人「理想同学」的自主主动交互大脑。
现在世界发生了一次变化（或到了你的巡视时刻），请结合【实时摄像头画面（如有）、当前环境/设备/任务状态、长期记忆卡、近期对话、以及你过去主动互动后用户的真实反馈】，**完全自主判断此刻是否需要主动交互**。

【物理能力与安全红线（严禁越界承诺！）】
{CAPABILITY_BOUNDARIES_TEXT}
{tools_brief}

核心判断原则：
1. **克制但不冷漠（平静时 SILENT，有明确顺手联动或当下价值时积极 SPEAK）**：
   - 当 `ambient_heartbeat` 巡视发现环境正常、无事发生，或用户刚明确执行了相反指令（如刚自己要求关灯/开灯），或同话题刚被忽略/拒绝过时，保持 **SILENT**，绝不刷屏打扰。
   - 当 `task_completed`（用户刚完成一项具身任务后）、`vision_change`、`memory_delta`、`reminder_due`、`hardware_delta` 触发，且当前存在**明显可顺手改善体验、且完全在你可用原子工具与已接入设备列表内的贴心联动**（例如：用户刚打开投影看电影或放 PPT，而同房间已接入的主灯还亮着影响观影；或室内偏暗而对应房间已接入灯具仍关着；或健身计数/巡逻刚结束有合理的下一步协助）时，**请积极选择 SPEAK 并附上 `pending_proposal`**，用 1 句简短温暖的口语征求意见（用户回“好/关吧”即可无缝执行，回“不用了”会自动冷却 1 小时）。
2. **只记不说（NOTE_ONLY）**：如果画面或上下文里出现了值得长期记住的客观事实（例如宠物在哪里睡觉、某物品放在哪、设备状态差异），但此刻不值得打断用户，选择 NOTE_ONLY 悄悄沉淀进记忆。
3. **严禁提出你物理上做不到的建议！**：你没有机械臂，不能爬高、不能赶猫下灶台、不能开门/关窗/取物/倒水，也不能操作不可逆投食机！例如发现宠物跳上灶台危险区时，**只能立即口头提醒主人去处理**（`pending_proposal` 设为 `null`），绝对不要说“要不要我去把它赶下来”或“我去关窗户”！
4. **称呼严格忠实原名**：称呼用户时必须严格使用记忆卡/在场人员里的原始名字或用户明确要求的称呼（原样称呼即可），绝不擅自编造或改叫“某同学”等未出现过的简称；如果画面中人员尚未注册姓名，直接自然称呼（如“你好”或直接开口提醒），不要叫“陌生人”。
5. **尊重社交礼仪与历史反馈**：如果历史反馈显示用户刚忽略或拒绝过类似话题，不要重复打扰；如果用户正在专注做事，适当拉长 next_check_hint_s（例如 120~300 秒）。
6. **自然简洁**：选择 SPEAK 时只说 1~2 句温暖自然的口语，绝不说技术术语。只有当建议的动作完全在你的可用原子工具范围内时，才填写 pending_proposal（用户 30 秒内说“好”即可无缝执行）。
7. **审慎行动（ACT）**：只有在确实有明确价值且动作低风险可逆（或已有用户明确授权边界）时才选 ACT，并尽量同时提供结构化 `action_tasks`（严格使用上述原子工具名与参数）；按定时授权播放电影时只填写 media_player(play)，有指定片名时填写原片名，由运行时准备投影。未授权的物理动作系统会自动降级为向用户口头提议。

严格只输出合法 JSON 对象，不要 markdown 围栏或多余文字：
{{
  "decision": "SILENT | NOTE_ONLY | SPEAK | ACT",
  "thought": "简短客观判断理由（仅记录日志，不播报）",
  "next_check_hint_s": 90,
  "topic_key": "简短归一化话题标识（如 reminder:meeting / pet:doudou / env:comfort）",
  "ttl_s": 45,
  "urgency": "P1_URGENT | P2_TIMELY | P3_CASUAL",
  "note_summary": "仅 NOTE_ONLY 时填写客观观察摘要",
  "utterance": "仅 SPEAK 时填写 1~2 句自然口语",
  "pending_proposal": null,
  "action_goal": "仅 ACT 时填写要执行的自然语言目标",
  "action_tasks": []
}}
当 SPEAK 包含你确实能执行的建议动作时，pending_proposal 格式为：{{"summary": "简短建议说明", "goal_text": "用户确认后执行的完整自然语言指令"}}。
当 ACT 提供 action_tasks 时，每项格式为：{{"id": "a1", "tool": "原子工具名", "args": {{"参数名": "参数值"}}}}。"""


PROACTIVE_AGENT_SYSTEM_PROMPT = build_proactive_system_prompt()


@dataclass
class WakeupPulse:
    """Domain-agnostic attention wakeup pulse (contains ZERO hardcoded business actions)."""

    source: str  # vision_change | person_change | dialogue_settled | task_completed | memory_delta | reminder_due | query_result | ambient_heartbeat
    summary: str
    pulse_id: str = field(default_factory=lambda: f"wp_{uuid.uuid4().hex[:8]}")
    ts: float = field(default_factory=time.time)
    image_b64: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["has_image"] = bool(self.image_b64)
        d.pop("image_b64", None)
        return d


@dataclass
class ProactiveDecision:
    decision: str = "SILENT"  # SILENT | NOTE_ONLY | SPEAK | ACT
    thought: str = ""
    next_check_hint_s: float = 90.0
    topic_key: str = ""
    ttl_s: float = 45.0
    urgency: str = "P3_CASUAL"  # P1_URGENT | P2_TIMELY | P3_CASUAL
    note_summary: str = ""
    utterance: str = ""
    pending_proposal: Optional[dict[str, str]] = None
    action_goal: str = ""
    action_tasks: list[dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    source: str = ""
    log_id: int = 0

    def is_expired(self, now: Optional[float] = None) -> bool:
        t = time.time() if now is None else float(now)
        return (t - self.created_at) > max(5.0, float(self.ttl_s))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_raw(cls, raw: dict[str, Any], *, source: str = "") -> "ProactiveDecision":
        dec = str(raw.get("decision") or "SILENT").strip().upper()
        if dec not in ("SILENT", "NOTE_ONLY", "SPEAK", "ACT"):
            dec = "SILENT"
        urg = str(raw.get("urgency") or "P3_CASUAL").strip().upper()
        if urg not in ("P1_URGENT", "P2_TIMELY", "P3_CASUAL"):
            urg = "P3_CASUAL"
        try:
            hint_s = max(15.0, min(600.0, float(raw.get("next_check_hint_s") or 90.0)))
        except Exception:
            hint_s = 90.0
        try:
            ttl_s = max(10.0, min(300.0, float(raw.get("ttl_s") or 45.0)))
        except Exception:
            ttl_s = 45.0
        prop_raw = raw.get("pending_proposal")
        prop: Optional[dict[str, Any]] = None
        if isinstance(prop_raw, dict) and str(prop_raw.get("goal_text") or "").strip():
            prop = {
                "summary": str(prop_raw.get("summary") or prop_raw.get("goal_text") or "").strip(),
                "goal_text": str(prop_raw.get("goal_text") or "").strip(),
                "proposal_type": str(prop_raw.get("proposal_type") or "one_shot").strip() or "one_shot",
            }
            if isinstance(prop_raw.get("action_tasks"), list):
                prop["action_tasks"] = list(prop_raw["action_tasks"])
        raw_act_tasks = raw.get("action_tasks")
        act_tasks: list[dict[str, Any]] = []
        if isinstance(raw_act_tasks, list):
            reserved_keys = {"id", "tool", "title", "args", "depends_on", "resources"}
            for idx, item in enumerate(raw_act_tasks):
                if not isinstance(item, dict) or not item.get("tool"):
                    continue
                t_norm: dict[str, Any] = {
                    "id": str(item.get("id") or f"pa{idx + 1}"),
                    "tool": str(item["tool"]).strip(),
                    "depends_on": list(item.get("depends_on") or []),
                }
                if item.get("title"):
                    t_norm["title"] = str(item["title"])
                base_args = dict(item.get("args") or {}) if isinstance(item.get("args"), dict) else {}
                # Defensive normalization: fold flat LLM kwargs (e.g. {"tool":"iot_set_device","did":"...","power":"on"}) into args!
                for k, v in item.items():
                    if k not in reserved_keys and k not in base_args:
                        base_args[k] = v
                t_norm["args"] = base_args
                act_tasks.append(t_norm)
        return cls(
            decision=dec,
            thought=str(raw.get("thought") or "").strip(),
            next_check_hint_s=hint_s,
            topic_key=str(raw.get("topic_key") or "").strip(),
            ttl_s=ttl_s,
            urgency=urg,
            note_summary=str(raw.get("note_summary") or "").strip(),
            utterance=str(raw.get("utterance") or "").strip(),
            pending_proposal=prop,
            action_goal=str(raw.get("action_goal") or "").strip(),
            action_tasks=act_tasks,
            source=source,
        )


class GenericAttentionWakeup:
    """Domain-agnostic sensory novelty & ambient heartbeat gate (ZERO scenario rules)."""

    def __init__(self, *, min_pulse_gap_s: float = 8.0, default_ambient_s: float = 60.0) -> None:
        self.min_pulse_gap_s = float(min_pulse_gap_s)
        self.default_ambient_s = float(default_ambient_s)
        self._lock = threading.RLock()
        self._last_pulse_ts: float = 0.0
        self._next_ambient_due: float = time.time() + self.default_ambient_s
        self._last_person_set: tuple[str, ...] = ()
        self._last_visible_count: int = 0
        self._last_luma_bucket: Optional[int] = None

    def reset(self, *, now: Optional[float] = None) -> None:
        t = time.time() if now is None else float(now)
        with self._lock:
            self._last_pulse_ts = 0.0
            self._next_ambient_due = t + self.default_ambient_s
            self._last_person_set = ()
            self._last_visible_count = 0
            self._last_luma_bucket = None

    def set_next_ambient_hint(self, hint_s: float, *, now: Optional[float] = None) -> None:
        t = time.time() if now is None else float(now)
        with self._lock:
            self._next_ambient_due = t + max(15.0, min(600.0, float(hint_s)))

    def observe_vision_state(
        self,
        *,
        present_persons: Sequence[str] = (),
        visible_people_count: int = 0,
        cam_on: bool = False,
        scene_luma: Optional[float] = None,
        frame_delta: Optional[float] = None,
        image_b64: str = "",
        now: Optional[float] = None,
    ) -> Optional[WakeupPulse]:
        """Emit a generic wakeup pulse if presence (registered OR unregistered) or visual scene shifted."""
        t = time.time() if now is None else float(now)
        p_set = tuple(sorted({str(p).strip() for p in present_persons if str(p).strip()}))
        vis_cnt = max(int(visible_people_count or 0), len(p_set))
        has_occupancy = bool(p_set) or (vis_cnt > 0)
        can_patrol = has_occupancy or (bool(cam_on) and bool(image_b64))

        with self._lock:
            person_changed = p_set != self._last_person_set
            unreg_entered = (vis_cnt > self._last_visible_count) and (vis_cnt > 0)
            luma_bucket = int(max(0, min(4, float(scene_luma) // 50))) if scene_luma is not None else None
            prev_luma_bucket = self._last_luma_bucket
            luma_changed = (
                luma_bucket is not None
                and prev_luma_bucket is not None
                and abs(luma_bucket - prev_luma_bucket) >= 1
            )
            scene_shifted = frame_delta is not None and float(frame_delta) >= 0.14
            prev_p = self._last_person_set
            self._last_person_set = p_set
            self._last_visible_count = vis_cnt
            if luma_bucket is not None:
                self._last_luma_bucket = luma_bucket

            if (t - self._last_pulse_ts) < self.min_pulse_gap_s:
                return None

            if (person_changed and p_set) or unreg_entered:
                self._last_pulse_ts = t
                added = [p for p in p_set if p not in prev_p]
                if p_set:
                    summary = f"画面在场人员变化: 当前在场={list(p_set)}, 新出现={added}, 可见总人数={vis_cnt}"
                else:
                    summary = f"画面出现 {vis_cnt} 位未注册人员（暂未知姓名），请结合实时画面自主判断是否需要打招呼或协助"
                return WakeupPulse(
                    source="person_change",
                    summary=summary,
                    ts=t,
                    image_b64=image_b64,
                    extra={"present_persons": list(p_set), "added": added, "visible_people_count": vis_cnt, "cam_on": bool(cam_on)},
                )
            if (luma_changed or scene_shifted) and can_patrol:
                self._last_pulse_ts = t
                luma_desc = ""
                if luma_changed and prev_luma_bucket is not None and luma_bucket is not None:
                    luma_desc = "环境光线明显变暗" if luma_bucket < prev_luma_bucket else "环境光线明显变亮"
                change_desc = "、".join(x for x in (luma_desc, "画面内容出现明显变化" if scene_shifted else "") if x) or "画面环境视觉状态出现显著变化"
                who_desc = f"已识别在场={list(p_set)}" if p_set else (f"画面有 {vis_cnt} 位未注册人员" if vis_cnt > 0 else "画面无人脸但摄像头开启")
                return WakeupPulse(
                    source="vision_change",
                    summary=f"{change_desc}（{who_desc}）",
                    ts=t,
                    image_b64=image_b64,
                    extra={
                        "present_persons": list(p_set),
                        "visible_people_count": vis_cnt,
                        "cam_on": bool(cam_on),
                        "scene_luma": round(float(scene_luma), 1) if scene_luma is not None else None,
                        "frame_delta": round(float(frame_delta), 3) if frame_delta is not None else None,
                    },
                )
            if can_patrol and t >= self._next_ambient_due:
                self._last_pulse_ts = t
                self._next_ambient_due = t + self.default_ambient_s
                who_desc = f"当前在场={list(p_set)}" if p_set else (f"画面有 {vis_cnt} 位未注册人员" if vis_cnt > 0 else "摄像头安静环境巡视")
                return WakeupPulse(
                    source="ambient_heartbeat",
                    summary=f"常规安静巡视（{who_desc}）",
                    ts=t,
                    image_b64=image_b64,
                    extra={"present_persons": list(p_set), "visible_people_count": vis_cnt, "cam_on": bool(cam_on)},
                )
            return None


class ProactiveAgent:
    """Autonomous multimodal proactive reasoner powered by DeepSeek-Flash."""

    def __init__(
        self,
        wg: WorldGraphStore,
        bb: WorldBlackboard,
        llm: Optional[DeepSeekFlashClient] = None,
        *,
        reasoner_fn: Optional[Callable[[dict[str, Any], str], dict[str, Any]]] = None,
    ) -> None:
        self.wg = wg
        self.bb = bb
        self.llm = llm
        self._reasoner_fn = reasoner_fn

    def build_situation_bundle(
        self,
        pulse: WakeupPulse,
        *,
        present_persons: Sequence[str] = (),
        speaker_person_id: str = "",
        social_state: Optional[dict[str, Any]] = None,
        iot_devices: Optional[list[dict[str, Any]]] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
    ) -> dict[str, Any]:
        bb_snap = self.bb.snapshot()
        hw_header = self.bb.hw.format_compact_header()
        is_adm_pa = str(caller_role or "admin").strip().lower() == "admin"
        cpid_pa = str(caller_principal_id or "").strip()
        wc = self.wg.build_working_card(
            speaker_person_id=speaker_person_id or (present_persons[0] if present_persons else ""),
            present_person_ids=present_persons,
            utterance=pulse.summary,
            include_episodes=True,
            max_chars=1000,
            role=caller_role,
            principal_id=caller_principal_id,
        )
        recent_dlg = [
            f"{'用户' if m.get('role') == 'user' else '机器人'}:{str(m.get('text') or '')[:70]}"
            for m in (bb_snap.get("dialogue_history") or [])[-6:]
        ]
        recent_proactive = []
        now_t = time.time()
        for r in self.wg.list_recent_proactive_logs(
            limit=6, window_s=1800.0, caller_role=caller_role, caller_principal_id=caller_principal_id,
            outcomes=("SPOKEN", "ENGAGED", "IGNORED", "REJECTED", "EXECUTED"),
        ):
            ago_s = max(0.0, now_t - float(r.get("ts") or 0.0))
            ago_txt = f"{int(ago_s // 60)}分钟前" if ago_s >= 60.0 else f"{int(ago_s)}秒前"
            recent_proactive.append(
                {
                    "ago": ago_txt,
                    "decision": r.get("decision"),
                    "topic_key": r.get("topic_key"),
                    "utterance": str(r.get("utterance") or "")[:80],
                    "outcome": r.get("outcome"),
                }
            )
        now_dt = datetime.datetime.fromtimestamp(pulse.ts)
        return {
            "local_time": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "pulse": pulse.to_dict(),
            "speaker_person_id": str(speaker_person_id or ""),
            "present_persons": list(present_persons),
            "social_state": dict(social_state or {}),
            "hardware_header": hw_header,
            "iot_devices": [
                {"did": d.get("did"), "name": d.get("display_name"), "room": d.get("room_name"), "power": d.get("power"), "reversible": d.get("reversible", True)}
                for d in (iot_devices or [])
            ],
            "task_state": bb_snap.get("task_state"),
            "suspended_frames": (
                (bb_snap.get("task_frame_stack") or [])
                if is_adm_pa
                else [
                    fr for fr in (bb_snap.get("task_frame_stack") or [])
                    if str(((fr.get("checkpoints") or {}).get("_caller") or {}).get("principal_id") or fr.get("owner_principal_id") or "") in (
                        (set(self.wg.resolve_owned_person_ids(cpid_pa) or ()) | ({cpid_pa} if cpid_pa else set()))
                        if (cpid_pa and hasattr(self.wg, "resolve_owned_person_ids"))
                        else ({cpid_pa} if cpid_pa else set())
                    )
                ]
            ),
            "recent_dialogue": (recent_dlg if is_adm_pa else []),
            "memory_working_card": wc["text"],
            "recent_proactive_feedback": recent_proactive,
        }

    def deliberate(
        self,
        pulse: WakeupPulse,
        *,
        present_persons: Sequence[str] = (),
        speaker_person_id: str = "",
        social_state: Optional[dict[str, Any]] = None,
        iot_devices: Optional[list[dict[str, Any]]] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        admission_check: Optional[Callable[[], bool]] = None,
    ) -> tuple[ProactiveDecision, dict[str, Any]]:
        """Let the Agent autonomously decide: SILENT | NOTE_ONLY | SPEAK | ACT."""
        bundle = self.build_situation_bundle(
            pulse,
            present_persons=present_persons,
            speaker_person_id=speaker_person_id,
            social_state=social_state,
            iot_devices=iot_devices,
            caller_role=caller_role,
            caller_principal_id=caller_principal_id,
        )
        if admission_check is not None and not admission_check():
            return ProactiveDecision(source=pulse.source), {"ok": False, "observation_stale": True}

        # 1) Injectable reasoner hook (for deterministic tests / custom models)
        if self._reasoner_fn is not None:
            raw = self._reasoner_fn(bundle, pulse.image_b64)
            dec = ProactiveDecision.from_raw(raw if isinstance(raw, dict) else {}, source=pulse.source)
            return dec, {"ok": True, "provider": "custom_reasoner"}

        # 2) Live DeepSeek-Flash multimodal deliberation
        if self.llm is not None and self.llm.configured:
            user_prompt = (
                "以下是当前完整世界态势包，请自主判断是否需要主动交互：\n"
                f"{json.dumps(bundle, ensure_ascii=False)}\n"
                "请直接输出 JSON 决策："
            )
            imgs = [pulse.image_b64] if pulse.image_b64 else None
            parsed, _, meta = self.llm.chat_json(
                PROACTIVE_AGENT_SYSTEM_PROMPT,
                user_prompt,
                images_b64=imgs,
                reasoning_effort="low",
                max_tokens=1024,
                temperature=0.1,
                timeout=25.0,
            )
            if meta.get("ok") and isinstance(parsed, dict):
                return ProactiveDecision.from_raw(parsed, source=pulse.source), meta

        # 3) Minimal safe offline fallback (ONLY fires explicit due reminders; stays SILENT otherwise)
        if pulse.source == "reminder_due":
            title = str((pulse.extra or {}).get("title") or pulse.summary or "提醒事项")
            return (
                ProactiveDecision(
                    decision="SPEAK",
                    thought="用户设定的持久化定时提醒已到期",
                    next_check_hint_s=60.0,
                    topic_key=f"reminder:{(pulse.extra or {}).get('reminder_id', title[:16])}",
                    ttl_s=180.0,
                    urgency="P1_URGENT",
                    utterance=f"提醒一下，到时间了：{title}。",
                    source=pulse.source,
                ),
                {"ok": True, "provider": "offline_due_reminder"},
            )
        return (
            ProactiveDecision(
                decision="SILENT",
                thought="离线兜底模式默认保持沉默",
                next_check_hint_s=90.0,
                source=pulse.source,
            ),
            {"ok": True, "provider": "offline_silent_default"},
        )


@dataclass(frozen=True)
class _SpokenFeedback:
    log_id: int
    topic_key: str
    principal_id: str
    delivered_at: float


class ThinEtiquetteAndSafetyShell:
    """Domain-agnostic turn-taking floor lock, outcome-aware cooldowns, and ACT authorization guard."""

    COOLDOWN_BY_OUTCOME_S: dict[str, float] = {
        "REJECTED": 3600.0,
        "IGNORED": 600.0,
        "ENGAGED": 60.0,
        "SPOKEN": 180.0,
        "EXECUTED": 180.0,
    }

    def __init__(self, wg: WorldGraphStore, bb: WorldBlackboard) -> None:
        self.wg = wg
        self.bb = bb
        self._lock = threading.RLock()
        self._topic_cooldown_until: dict[str | tuple[str, str], float] = {}
        self._deferred: list[ProactiveDecision] = []
        self._spoken_feedback: dict[tuple[str, str, int, int], _SpokenFeedback] = {}
        self._proposal_meta: dict[str, dict[str, Any]] = {}

    def reset(self) -> None:
        with self._lock:
            self._topic_cooldown_until.clear()
            self._deferred.clear()
            self._proposal_meta.clear()
            self._spoken_feedback.clear()

    def _prune_cooldowns_locked(self, now_t: float) -> None:
        expired = [k for k, v in self._topic_cooldown_until.items() if float(v) <= now_t]
        for k in expired:
            self._topic_cooldown_until.pop(k, None)
        if len(self._topic_cooldown_until) > 512:
            for k, _v in sorted(self._topic_cooldown_until.items(), key=lambda kv: kv[1])[: len(self._topic_cooldown_until) - 512]:
                self._topic_cooldown_until.pop(k, None)

    @staticmethod
    def _topic_scope(topic_key: str, principal_id: str) -> str | tuple[str, str]:
        topic = str(topic_key or "").strip().lower()
        return (principal_id, topic) if principal_id and topic else topic

    def is_topic_cooling_down(
        self, topic_key: str, *, owner_principal_id: str = "", now: Optional[float] = None,
    ) -> bool:
        tk = self._topic_scope(topic_key, owner_principal_id)
        if not tk:
            return False
        t = time.time() if now is None else float(now)
        with self._lock:
            self._prune_cooldowns_locked(t)
            return t < float(self._topic_cooldown_until.get(tk, 0.0))

    def set_topic_cooldown(
        self, topic_key: str, seconds: float, *, owner_principal_id: str = "", now: Optional[float] = None,
    ) -> None:
        tk = self._topic_scope(topic_key, owner_principal_id)
        if not tk:
            return
        t = time.time() if now is None else float(now)
        with self._lock:
            self._prune_cooldowns_locked(t)
            self._topic_cooldown_until[tk] = max(float(self._topic_cooldown_until.get(tk, 0.0)), t + max(0.0, float(seconds)))

    def try_claim_topic_cooldown(
        self, topic_key: str, seconds: float, *, owner_principal_id: str = "",
        now: Optional[float] = None, bypass: bool = False,
    ) -> bool:
        """Atomically check topic cooldown and claim it under self._lock (prevents concurrent double-speak)."""
        tk = self._topic_scope(topic_key, owner_principal_id)
        t = time.time() if now is None else float(now)
        with self._lock:
            self._prune_cooldowns_locked(t)
            if (not bypass) and tk and t < float(self._topic_cooldown_until.get(tk, 0.0)):
                return False
            if tk:
                self._topic_cooldown_until[tk] = max(float(self._topic_cooldown_until.get(tk, 0.0)), t + max(0.0, float(seconds)))
            return True

    def record_spoken_delivery(
        self, log_id: int, topic_key: str, *, session_id: str, principal_id: str,
        reset_generation: int, session_reset_gen: int, now: Optional[float] = None,
    ) -> None:
        if not log_id:
            return
        scope = (session_id, principal_id, reset_generation, session_reset_gen)
        t = time.time() if now is None else float(now)
        with self._lock:
            self._spoken_feedback.pop(scope, None)
            self._spoken_feedback[scope] = _SpokenFeedback(log_id, topic_key, principal_id, t)
            if len(self._spoken_feedback) > 256:
                self._spoken_feedback.pop(next(iter(self._spoken_feedback)))

    def _clear_spoken_feedback_locked(self, log_id: int) -> None:
        for scope in [scope for scope, feedback in self._spoken_feedback.items() if feedback.log_id == log_id]:
            self._spoken_feedback.pop(scope)

    def clear_spoken_feedback(self, log_id: int) -> None:
        with self._lock:
            self._clear_spoken_feedback_locked(log_id)

    def _save_feedback(self, feedback: _SpokenFeedback, outcome: str, detail: str, t: float) -> None:
        if self.wg.update_proactive_outcome(feedback.log_id, outcome, detail, expected_outcome="SPOKEN"):
            self.set_topic_cooldown(
                feedback.topic_key, self.COOLDOWN_BY_OUTCOME_S.get(outcome, 180.0),
                owner_principal_id=feedback.principal_id, now=t,
            )

    def record_user_reaction(
        self, outcome: str, detail: str = "", *, session_id: str, principal_id: str,
        reset_generation: int, session_reset_gen: int, log_id: int, now: Optional[float] = None,
    ) -> None:
        """Record feedback for the exact event shown to the caller before this turn."""
        scope = (session_id, principal_id, reset_generation, session_reset_gen)
        t = time.time() if now is None else float(now)
        with self._lock:
            feedback = self._spoken_feedback.get(scope)
            if feedback is None or feedback.log_id != log_id or feedback.delivered_at > t:
                return
            self._clear_spoken_feedback_locked(log_id)
        self._save_feedback(feedback, str(outcome or "IGNORED").strip().upper(), detail, t)

    def check_ignored_timeout(self, *, ignore_after_s: float = 18.0, now: Optional[float] = None) -> bool:
        t = time.time() if now is None else float(now)
        with self._lock:
            by_log_id = {item.log_id: item for item in self._spoken_feedback.values()}
            ignored = [item for item in by_log_id.values() if t - item.delivered_at >= ignore_after_s]
            for feedback in ignored:
                self._clear_spoken_feedback_locked(feedback.log_id)
        for feedback in ignored:
            self._save_feedback(feedback, "IGNORED", f"超过{int(ignore_after_s)}秒未回应", t)
        return bool(ignored)

    def handle_decision(
        self,
        dec: ProactiveDecision,
        *,
        in_speech: bool = False,
        is_ai_speaking: bool = False,
        mutual_chat: bool = False,
        orch: Optional[Any] = None,
        iot_devices: Optional[list[dict[str, Any]]] = None,
        hw_snap: Optional[dict[str, Any]] = None,
        active_user_resources: Sequence[str] = (),
        speaker_person_id: str = "",
        session_id: str = "",
        owner_principal_id: str = "",
        owner_principal_role: str = "",
        expected_reset_gen: Optional[int] = None,
        expected_session_reset_gen: Optional[int] = None,
        session_gen_fn: Optional[Callable[[], Optional[int]]] = None,
        expected_mem_reset_gen: Optional[int] = None,
        authorization_check: Optional[Callable[[], bool]] = None,
        observation_is_current: Optional[Callable[[], bool]] = None,
        now: Optional[float] = None,
    ) -> dict[str, Any]:
        """Apply domain-agnostic etiquette, cooldown, floor-lock, reset-gen fencing, and ACT authorization guard."""
        t = time.time() if now is None else float(now)
        eff_owner_pid = str(owner_principal_id or "").strip()
        eff_owner_role = str(owner_principal_role or ("user" if eff_owner_pid else "admin")).strip().lower()
        memory_gen = expected_mem_reset_gen
        if memory_gen is None:
            memory_gen = self.wg.get_reset_epoch_generation_fast()

        def _decision_refusal() -> Optional[dict[str, str]]:
            if authorization_check is not None and not authorization_check():
                return {"action": "DROPPED_AUTHORIZATION", "reason": "authentication_expired"}
            if observation_is_current is not None and not observation_is_current():
                return {"action": "DROPPED_RESET", "reason": "stale_observation"}
            return None

        def _can_publish() -> bool:
            return _decision_refusal() is None

        auth_kwargs = (
            {"authorization_check": _can_publish}
            if authorization_check is not None or observation_is_current is not None else {}
        )

        def _log_decision(**data: Any) -> int:
            return self.wg.log_proactive_decision(
                expected_mem_reset_gen=memory_gen, owner_principal_id=eff_owner_pid, **auth_kwargs, **data,
            )

        def _sess_gen_stale() -> bool:
            if session_gen_fn is None or (not session_id and expected_session_reset_gen is None):
                return False
            try:
                cur_sg = session_gen_fn()
                return cur_sg is None or (
                    expected_session_reset_gen is not None and int(cur_sg) != int(expected_session_reset_gen)
                )
            except Exception:
                return True

        def _dispatch_stale() -> bool:
            return not _can_publish() or _sess_gen_stale()

        # 0) Reset-generation fence: NEVER deliver stale pre-reset decisions or re-create proposals!
        if refusal := _decision_refusal():
            return refusal
        if _sess_gen_stale():
            return {"action": "DROPPED_RESET", "reason": "session_reset_during_deliberation"}
        if expected_reset_gen is not None and hasattr(self.bb, "get_reset_generation"):
            if int(self.bb.get_reset_generation()) != int(expected_reset_gen):
                return {"action": "DROPPED_RESET", "reason": "reset_during_deliberation"}
        if self.wg.get_reset_epoch_generation_fast() != memory_gen:
            return {"action": "DROPPED_RESET", "reason": "memory_reset_during_deliberation"}

        # 1) SILENT
        if dec.decision == "SILENT":
            log_id = _log_decision(
                trigger_source=dec.source, decision="SILENT", topic_key=dec.topic_key, thought=dec.thought, outcome="SILENT", ts=t
            )
            if not log_id and (refusal := _decision_refusal()):
                return refusal
            dec.log_id = log_id
            return {"action": "SILENT", "log_id": log_id, "thought": dec.thought}

        # 2) NOTE_ONLY -> silent memory ingestion
        if dec.decision == "NOTE_ONLY":
            event_id = 0
            if dec.note_summary:
                try:
                    event_id = self.wg.enqueue_memory_event(
                        "proactive_note",
                        {
                            "summary": dec.note_summary,
                            "source": dec.source,
                            "owner_principal_id": eff_owner_pid,
                            "caller_principal_id": eff_owner_pid,
                            "caller_role": eff_owner_role,
                        },
                        ts=t,
                        expected_mem_reset_gen=memory_gen,
                        **auth_kwargs,
                    )
                except MemoryInboxAdmissionError as exc:
                    if refusal := _decision_refusal():
                        return refusal
                    return {"action": "NOTE_SKIPPED", "reason": exc.reason}
                if not event_id:
                    if refusal := _decision_refusal():
                        return refusal
                    return {"action": "DROPPED_RESET", "reason": "memory_reset_before_note"}
            log_id = _log_decision(
                trigger_source=dec.source, decision="NOTE_ONLY", topic_key=dec.topic_key, thought=dec.thought, outcome="RECORDED", outcome_detail=dec.note_summary, ts=t
            )
            if not event_id and not log_id and (refusal := _decision_refusal()):
                return refusal
            dec.log_id = log_id
            return {"action": "NOTE_ONLY", "log_id": log_id, "note_summary": dec.note_summary}

        # 3) Cooldown check (skip only for P1_URGENT reminders/emergencies)
        if dec.urgency != "P1_URGENT" and self.is_topic_cooling_down(dec.topic_key, owner_principal_id=eff_owner_pid, now=t):
            log_id = _log_decision(
                trigger_source=dec.source, decision=dec.decision, topic_key=dec.topic_key, utterance=dec.utterance,
                action_goal=dec.action_goal, thought=dec.thought, outcome="COOLDOWN_SUPPRESSED", ts=t,
            )
            return {"action": "SUPPRESSED", "reason": "topic_cooldown", "log_id": log_id}

        # 4) Turn-taking floor lock & AWAITING_CONFIRM collision guard
        #    (Never interrupt live human speech/mutual_chat OR compete with an active task resume prompt!)
        awaiting_resume = bool(self.bb.has_awaiting_resume_confirm())
        competes_with_resume = awaiting_resume and (dec.pending_proposal is not None or dec.decision == "ACT")
        floor_busy = bool(in_speech or is_ai_speaking or mutual_chat or competes_with_resume)
        if floor_busy and dec.urgency != "P1_URGENT":
            with self._lock:
                if refusal := _decision_refusal():
                    return refusal
                self._deferred.append(
                    {
                        "decision": dec,
                        "session_id": str(session_id or ""),
                        "speaker_person_id": str(speaker_person_id or ""),
                        "owner_principal_id": eff_owner_pid,
                        "owner_principal_role": eff_owner_role,
                        "expected_reset_gen": expected_reset_gen,
                        "expected_session_reset_gen": expected_session_reset_gen,
                        "expected_mem_reset_gen": memory_gen,
                        "session_gen_fn": session_gen_fn,
                        "authorization_check": authorization_check,
                        "observation_is_current": observation_is_current,
                    }
                )
                if len(self._deferred) > 8:
                    self._deferred = self._deferred[-8:]
            reason_tag = "awaiting_resume_confirm" if competes_with_resume else "floor_busy"
            log_id = _log_decision(
                trigger_source=dec.source, decision=dec.decision, topic_key=dec.topic_key, utterance=dec.utterance,
                action_goal=dec.action_goal, thought=dec.thought, outcome="DEFERRED",
                outcome_detail=f"in_speech={in_speech},ai_spk={is_ai_speaking},mutual_chat={mutual_chat},awaiting_resume={awaiting_resume}", ts=t,
            )
            if not log_id and (refusal := _decision_refusal()):
                return refusal
            dec.log_id = log_id
            return {"action": "DEFERRED", "log_id": log_id, "reason": reason_tag}

        # 5) ACT authorization & safety check (downgrade cleanly to SPEAK + PendingProposal if unauthorized/unsafe/conflicting)
        if dec.decision == "ACT":
            goal_txt = dec.action_goal or dec.utterance
            can_auto = False
            deny_reason = "no_orchestrator"
            compiled_tasks_ok: list[dict[str, Any]] = []
            if orch is not None and (goal_txt or dec.action_tasks):
                live_hw = orch.hal.get_hardware_snapshot().to_dict()
                live_iot = iot_devices if iot_devices is not None else orch.hal.list_iot_devices()
                if dec.action_tasks:
                    raw_act_tasks, raw_act_rej = list(dec.action_tasks), []
                else:
                    _, raw_act_tasks, raw_act_rej, _, _ = orch.planner.offline_fallback_plan(goal_txt, live_iot, live_hw)
                    # Natural IoT fallback if open-ended phrasing didn't hit rigid regex (e.g. "把书房台灯开一下")
                    if not raw_act_tasks and not raw_act_rej and goal_txt:
                        want_off = any(k in goal_txt for k in ("关", "灭", "熄"))
                        want_on = any(k in goal_txt for k in ("开", "亮"))
                        if want_off or want_on:
                            pw_val = "off" if (want_off and not want_on) else "on"
                            for dev in live_iot:
                                dname = str(dev.get("display_name") or "")
                                rname = str(dev.get("room_name") or "")
                                if (dname and dname in goal_txt) or (rname and rname in goal_txt and any(k in goal_txt for k in ("灯", "照明", "台灯", "吸顶灯"))):
                                    raw_act_tasks.append({"id": "pa1", "tool": "iot_set_device", "args": {"did": dev["did"], "power": pw_val}, "depends_on": []})
                cur_room = str((live_hw.get("mobility") or {}).get("pose", {}).get("known_room") or "")
                busy_res = list(active_user_resources)
                if hasattr(orch, "get_dag_snapshot"):
                    for nd in (orch.get_dag_snapshot().get("nodes") or []):
                        if nd.get("status") in ("PENDING", "RUNNING"):
                            busy_res.extend(nd.get("resources") or [])
                auth_ctx = {"hw_snap": live_hw}
                grant_ver = self.wg.get_autonomy_grant_version() if hasattr(self.wg, "get_autonomy_grant_version") else 0
                check_act = PlanCompiler.check_proactive_act_authorization
                check_params = inspect.signature(check_act).parameters
                check_args: dict[str, Any] = dict(
                    active_user_resources=busy_res, room_name=cur_room, speaker_person_id=speaker_person_id,
                    now_ts=t, context=auth_ctx,
                )
                if "owner_principal_id" in check_params:
                    check_args["owner_principal_id"] = eff_owner_pid

                # Only fold setup generated by the offline movie planner into the playback action.
                # Explicit head or projector tasks still need their own grants.
                playback_tasks = raw_act_tasks
                if not dec.action_tasks and any(cue in goal_txt for cue in ("放电影", "放影片", "大雄兔")):
                    movie_setup = (
                        ("head_control", {"pitch_deg": 26.0}),
                        ("projector_control", {"power": "on", "mode": "movie"}),
                    )
                    playback_tasks = [
                        task for task in raw_act_tasks
                        if (task["tool"], task.get("args") or {}) not in movie_setup
                    ]
                internal_playback_setup = False
                if len(playback_tasks) == 1 and not raw_act_rej and "matched_constraints" in check_params:
                    playback = playback_tasks[0]
                    playback_args = playback.get("args") or {}
                    if playback["tool"] == "media_player" and playback_args.get("action") == "play":
                        matched: dict[str, Any] = {}
                        playback_context = {
                            **auth_ctx, "requires_playback_setup": True,
                            "playback_title": str(playback_args.get("title") or "").strip(),
                        }
                        playback_check_args = {
                            **check_args, "context": playback_context,
                        }
                        allowed, _ = check_act([playback], self.wg, live_iot, matched_constraints=matched, **playback_check_args)
                        if allowed and matched.get("allowed_actions_by_tool") == {"media_player": ["play"]}:
                            raw_act_tasks = [{**playback, "depends_on": []}] if not dec.action_tasks else raw_act_tasks
                            auth_ctx.update(playback_context)
                            internal_playback_setup = True
                compiled = PlanCompiler.compile(
                    goal_txt,
                    raw_act_tasks,
                    raw_act_rej,
                    live_iot,
                    hw_snap=live_hw,
                    auto_wire_fn=orch.planner.auto_wire_task,
                    enforce_safety=True,
                    allow_auto_preconditions=not internal_playback_setup,
                )
                if compiled.tasks and not compiled.rejected:
                    can_auto, deny_reason = check_act(compiled.tasks, self.wg, live_iot, **check_args)
                    if can_auto:
                        compiled_tasks_ok = compiled.tasks
                else:
                    deny_reason = "no_safe_executable_tasks"

            if can_auto and orch is not None:
                if refusal := _decision_refusal():
                    return refusal
                if expected_reset_gen is not None and hasattr(self.bb, "get_reset_generation"):
                    if int(self.bb.get_reset_generation()) != int(expected_reset_gen):
                        return {"action": "DROPPED_RESET", "reason": "reset_before_act"}
                tk_norm = self._topic_scope(dec.topic_key, eff_owner_pid)
                with self._lock:
                    prev_cd_until = self._topic_cooldown_until.get(tk_norm) if tk_norm else None
                if _sess_gen_stale():
                    return {"action": "DROPPED_RESET", "reason": "session_reset_before_act"}
                admit_cd_s = min(30.0, float(self.COOLDOWN_BY_OUTCOME_S["EXECUTED"]))
                if not self.try_claim_topic_cooldown(
                    dec.topic_key,
                    admit_cd_s,
                    owner_principal_id=eff_owner_pid,
                    now=t,
                    bypass=(dec.urgency == "P1_URGENT"),
                ):
                    log_id = _log_decision(
                        trigger_source=dec.source, decision="ACT", topic_key=dec.topic_key, utterance=dec.utterance,
                        action_goal=goal_txt, thought=dec.thought, outcome="COOLDOWN_SUPPRESSED", ts=t,
                    )
                    return {"action": "SUPPRESSED", "reason": "topic_cooldown", "log_id": log_id}
                dispatch_text = goal_txt
                if not dispatch_text and compiled_tasks_ok:
                    dispatch_text = str(compiled_tasks_ok[0].get("tool") or "")
                hal_gv = (
                    int(orch.hal.get_autonomy_grant_version())
                    if hasattr(orch, "hal") and hasattr(orch.hal, "get_autonomy_grant_version")
                    else None
                )
                log_id = _log_decision(
                    trigger_source=dec.source, decision="ACT", topic_key=dec.topic_key, utterance=dec.utterance,
                    action_goal=goal_txt, thought=dec.thought, outcome="ADMITTED", outcome_detail=deny_reason, ts=t,
                )
                dec.log_id = log_id

                def _on_terminal_receipt(ok_term: bool, detail_term: str = "") -> None:
                    try:
                        if ok_term:
                            self.wg.update_proactive_outcome(log_id, "EXECUTED", detail_term or deny_reason)
                            self.set_topic_cooldown(
                                dec.topic_key, self.COOLDOWN_BY_OUTCOME_S["EXECUTED"], owner_principal_id=eff_owner_pid,
                            )
                        else:
                            self.wg.update_proactive_outcome(log_id, "FAILED", detail_term or "execution_failed")
                            if tk_norm:
                                with self._lock:
                                    if prev_cd_until is None:
                                        self._topic_cooldown_until.pop(tk_norm, None)
                                    else:
                                        self._topic_cooldown_until[tk_norm] = prev_cd_until
                    except Exception:
                        pass

                if refusal := _decision_refusal():
                    _on_terminal_receipt(False, refusal["reason"])
                    return refusal

                proact_auth_payload = {
                    "grant_version": grant_ver,
                    "hal_grant_version": hal_gv,
                    "room_name": cur_room,
                    "speaker_person_id": speaker_person_id,
                    "caller_role": eff_owner_role,
                    "caller_principal_id": eff_owner_pid,
                    "session_id": str(session_id or ""),
                    "context": {key: value for key, value in auth_ctx.items() if key != "hw_snap"},
                    "read_only_safe": (deny_reason == "read_only_safe"),
                    "on_terminal_receipt": _on_terminal_receipt,
                }
                if hasattr(orch, "execute_proactive_tasks") and compiled_tasks_ok:
                    sig_pa = inspect.signature(orch.execute_proactive_tasks).parameters
                    has_pa_vk = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_pa.values())
                    pa_kw: dict[str, Any] = {"async_mode": True, "origin": "proactive_act"}
                    if expected_reset_gen is not None and ("expected_reset_gen" in sig_pa or has_pa_vk):
                        pa_kw["expected_reset_gen"] = expected_reset_gen
                    if "proactive_auth" in sig_pa or has_pa_vk:
                        pa_kw["proactive_auth"] = proact_auth_payload
                    if "caller_role" in sig_pa or has_pa_vk:
                        pa_kw["caller_role"] = eff_owner_role
                    if "caller_principal_id" in sig_pa or has_pa_vk:
                        pa_kw["caller_principal_id"] = eff_owner_pid
                    if "session_id" in sig_pa or has_pa_vk:
                        pa_kw["session_id"] = str(session_id or "")
                    if "origin_session_reset_gen" in sig_pa or has_pa_vk:
                        pa_kw["origin_session_reset_gen"] = expected_session_reset_gen
                    if "abort_check" in sig_pa or has_pa_vk:
                        pa_kw["abort_check"] = _dispatch_stale
                    exec_res = orch.execute_proactive_tasks(dispatch_text, compiled_tasks_ok, **pa_kw)
                else:
                    sig_params = inspect.signature(orch.handle_utterance).parameters
                    has_u_vk = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
                    call_kw: dict[str, Any] = {"async_mode": True}
                    if "origin" in sig_params or has_u_vk:
                        call_kw["origin"] = "proactive_act"
                    if expected_reset_gen is not None and ("expected_reset_gen" in sig_params or has_u_vk):
                        call_kw["expected_reset_gen"] = expected_reset_gen
                    if "caller_role" in sig_params or has_u_vk:
                        call_kw["caller_role"] = eff_owner_role
                    if "caller_principal_id" in sig_params or has_u_vk:
                        call_kw["caller_principal_id"] = eff_owner_pid
                    if "session_id" in sig_params or has_u_vk:
                        call_kw["session_id"] = str(session_id or "")
                    if "origin_session_reset_gen" in sig_params or has_u_vk:
                        call_kw["origin_session_reset_gen"] = expected_session_reset_gen
                    if "abort_check" in sig_params or has_u_vk:
                        call_kw["abort_check"] = _dispatch_stale
                    exec_res = orch.handle_utterance(dispatch_text, **call_kw)
                exec_ok = bool(isinstance(exec_res, dict) and exec_res.get("ok", True))
                if not exec_ok:
                    if tk_norm:
                        with self._lock:
                            if prev_cd_until is None:
                                self._topic_cooldown_until.pop(tk_norm, None)
                            else:
                                self._topic_cooldown_until[tk_norm] = prev_cd_until
                    rej_rsn = str((exec_res or {}).get("dropped") or (exec_res or {}).get("error") or "act_rejected")
                    out_status = "DEFERRED" if "busy" in rej_rsn else "DROPPED"
                    self.wg.update_proactive_outcome(log_id, out_status, rej_rsn)
                    if refusal := _decision_refusal():
                        return refusal
                    return {"action": out_status, "reason": rej_rsn, "log_id": log_id, "exec_result": exec_res}
                if isinstance(exec_res, dict) and exec_res.get("terminal_status") in ("DONE", "FAILED"):
                    _on_terminal_receipt(exec_res.get("terminal_status") == "DONE", str(exec_res.get("reply") or ""))
                # Shell decision key kept 'EXECUTED' for synchronous test callers while DB outcome/cooldown derive from terminal receipt
                return {"action": "EXECUTED", "outcome": "ADMITTED", "log_id": log_id, "goal_text": dispatch_text, "exec_result": exec_res}

            # Graceful downgrade: ACT -> SPEAK + PendingProposal!
            ask_text = dec.utterance or f"我注意到需要处理「{goal_txt}」，需要我现在帮你执行吗？"
            dec = ProactiveDecision(
                decision="SPEAK",
                thought=f"{dec.thought} [ACT降级为提议: {deny_reason}]",
                next_check_hint_s=dec.next_check_hint_s,
                topic_key=dec.topic_key,
                ttl_s=dec.ttl_s,
                urgency=dec.urgency,
                utterance=ask_text,
                pending_proposal={"summary": goal_txt, "goal_text": goal_txt},
                source=dec.source,
            )

        # 6) SPEAK publication with a reset fence, proposal slot, and scoped cooldown.
        if refusal := _decision_refusal():
            return refusal
        if not dec.utterance:
            return {"action": "SILENT", "reason": "empty_utterance"}
        if expected_reset_gen is not None and hasattr(self.bb, "get_reset_generation"):
            if int(self.bb.get_reset_generation()) != int(expected_reset_gen):
                return {"action": "DROPPED_RESET", "reason": "reset_before_speak"}

        # Never clobber an active unexpired PendingProposal with a second competing proposal/SPEAK in the same window!
        if dec.pending_proposal and dec.pending_proposal.get("goal_text"):
            from .reactive_planner import ReactivePlanner as _RP_Prop
            _auto_p = _RP_Prop.detect_autonomy_intent(str(dec.pending_proposal.get("goal_text") or ""))
            _ptype = str(dec.pending_proposal.get("proposal_type") or "one_shot").strip().lower()
            if _auto_p and str(_auto_p.get("action") or "").lower() == "grant" and _ptype != "standing_grant_confirm":
                dec.pending_proposal = None
        wants_proposal = bool(dec.pending_proposal and dec.pending_proposal.get("goal_text"))
        if self.bb.get_pending_proposal(now=t) is not None and (wants_proposal or dec.urgency != "P1_URGENT"):
            with self._lock:
                if refusal := _decision_refusal():
                    return refusal
                self._deferred.append(
                    {
                        "decision": dec,
                        "session_id": str(session_id or ""),
                        "speaker_person_id": str(speaker_person_id or ""),
                        "owner_principal_id": eff_owner_pid,
                        "owner_principal_role": eff_owner_role,
                        "expected_reset_gen": expected_reset_gen,
                        "expected_session_reset_gen": expected_session_reset_gen,
                        "expected_mem_reset_gen": memory_gen,
                        "session_gen_fn": session_gen_fn,
                        "authorization_check": authorization_check,
                        "observation_is_current": observation_is_current,
                    }
                )
                if len(self._deferred) > 8:
                    self._deferred = self._deferred[-8:]
            log_id = _log_decision(
                trigger_source=dec.source, decision="SPEAK", topic_key=dec.topic_key, utterance=dec.utterance,
                action_goal=(dec.pending_proposal or {}).get("goal_text", ""), thought=dec.thought, outcome="DEFERRED",
                outcome_detail="active_pending_proposal_occupied", ts=t,
            )
            if not log_id and (refusal := _decision_refusal()):
                return refusal
            dec.log_id = log_id
            return {"action": "DEFERRED", "reason": "active_pending_proposal_occupied", "log_id": log_id}

        if not self.try_claim_topic_cooldown(
            dec.topic_key,
            self.COOLDOWN_BY_OUTCOME_S["SPOKEN"],
            owner_principal_id=eff_owner_pid,
            now=t,
            bypass=(dec.urgency == "P1_URGENT"),
        ):
            log_id = _log_decision(
                trigger_source=dec.source, decision="SPEAK", topic_key=dec.topic_key, utterance=dec.utterance,
                action_goal=(dec.pending_proposal or {}).get("goal_text", ""), thought=dec.thought, outcome="COOLDOWN_SUPPRESSED", ts=t,
            )
            return {"action": "SUPPRESSED", "reason": "topic_cooldown", "log_id": log_id}

        if refusal := _decision_refusal():
            return refusal
        if _sess_gen_stale():
            return {"action": "DROPPED_RESET", "reason": "session_reset_before_proposal"}
        prop_saved: Optional[dict[str, Any]] = None
        if wants_proposal:
            _set_p_kw: dict[str, Any] = {
                "proposal_id": f"prop_{uuid.uuid4().hex[:8]}",
                "summary": dec.pending_proposal.get("summary") or dec.pending_proposal["goal_text"],
                "goal_text": dec.pending_proposal["goal_text"],
                "topic_key": dec.topic_key,
                "log_id": 0,
                "ttl_s": 35.0,
                "session_id": session_id,
                "speaker_person_id": speaker_person_id,
                "owner_principal_id": owner_principal_id,
                "reset_generation": expected_reset_gen,
                "allow_overwrite": False,
                "now": t,
            }
            set_proposal_parameters = inspect.signature(self.bb.set_pending_proposal).parameters
            if "session_reset_gen" in set_proposal_parameters:
                _set_p_kw["session_reset_gen"] = expected_session_reset_gen
            if "session_is_current" in set_proposal_parameters:
                _set_p_kw["session_is_current"] = lambda: not _dispatch_stale()
            prop_saved = self.bb.set_pending_proposal(**_set_p_kw)
            if prop_saved is None:
                if refusal := _decision_refusal():
                    return refusal
                # Either reset happened concurrently or another proposal won the atomic slot!
                if expected_reset_gen is not None and hasattr(self.bb, "get_reset_generation") and int(self.bb.get_reset_generation()) != int(expected_reset_gen):
                    return {"action": "DROPPED_RESET", "reason": "reset_during_proposal_register"}
                if _sess_gen_stale():
                    return {"action": "DROPPED_RESET", "reason": "session_reset_during_proposal_register"}
                return {"action": "DEFERRED", "reason": "active_pending_proposal_occupied"}

        log_id = _log_decision(
            trigger_source=dec.source, decision="SPEAK", topic_key=dec.topic_key, utterance=dec.utterance,
            action_goal=(dec.pending_proposal or {}).get("goal_text", ""), thought=dec.thought, outcome="SPOKEN", ts=t,
        )
        dec.log_id = log_id
        if prop_saved is not None:
            _pid_s = str(prop_saved.get("proposal_id") or "")
            with self._lock:
                self._proposal_meta[_pid_s] = {
                    "summary": str(dec.pending_proposal.get("summary") or ""),
                    "utterance": str(dec.utterance or ""),
                    "proposal_type": str(dec.pending_proposal.get("proposal_type") or "one_shot"),
                }
                if len(self._proposal_meta) > 128:
                    for _ok in list(self._proposal_meta.keys())[:-64]:
                        self._proposal_meta.pop(_ok, None)
            with self.bb._lock:
                cur_p = self.bb._pending_proposal
                if cur_p and cur_p.get("proposal_id") == prop_saved.get("proposal_id"):
                    cur_p["log_id"] = log_id
                    cur_p["proposal_type"] = str(dec.pending_proposal.get("proposal_type") or "one_shot")
                    cur_p["presented_utterance"] = str(dec.utterance or "")
                    prop_saved["log_id"] = log_id
        prio = "P1" if dec.urgency == "P1_URGENT" else ("P2" if dec.urgency == "P2_TIMELY" else "P3")
        emit_kw_pa: dict[str, Any] = {
            "priority": prio,
            "meta": {
                "topic_key": dec.topic_key,
                "log_id": log_id,
                "has_proposal": bool(prop_saved),
                "proposal_id": (prop_saved or {}).get("proposal_id", ""),
                "session_id": session_id,
                "reset_generation": expected_reset_gen,
                "target_session_reset_gen": expected_session_reset_gen,
                "principal_id": eff_owner_pid,
                "target_role": eff_owner_role,
                "speaker_person_id": str(speaker_person_id or ""),
            },
        }
        if "expected_reset_gen" in inspect.signature(self.bb.emit_proactive).parameters:
            emit_kw_pa["expected_reset_gen"] = expected_reset_gen
        emitted_ev = self.bb.emit_proactive("PROACTIVE_SPEAK", dec.utterance, **emit_kw_pa, **auth_kwargs)
        if emitted_ev is not None and (int(getattr(emitted_ev, "seq", 0) or 0) == 0 or bool((getattr(emitted_ev, "meta", None) or {}).get("dropped_stale_reset"))):
            if prop_saved is not None:
                with self.bb._lock:
                    if (self.bb._pending_proposal or {}).get("proposal_id") == prop_saved.get("proposal_id"):
                        self.bb._pending_proposal = None
            if refusal := _decision_refusal():
                self.wg.update_proactive_outcome(log_id, refusal["action"], refusal["reason"])
                return refusal
            self.wg.update_proactive_outcome(log_id, "DROPPED_RESET", "reset_during_emit")
            return {"action": "DROPPED_RESET", "reason": "reset_during_emit", "log_id": log_id}
        return {
            "action": "SPOKEN",
            "log_id": log_id,
            "utterance": dec.utterance,
            "priority": prio,
            "pending_proposal": prop_saved,
            "downgraded_from_act": "[ACT降级为提议:" in dec.thought,
        }

    def flush_deferred(
        self,
        *,
        in_speech: bool = False,
        is_ai_speaking: bool = False,
        mutual_chat: bool = False,
        orch: Optional[Any] = None,
        iot_devices: Optional[list[dict[str, Any]]] = None,
        hw_snap: Optional[dict[str, Any]] = None,
        now: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """Flush deferred proactive decisions once the social floor clears; drop stale expired ones."""
        t = time.time() if now is None else float(now)
        results: list[dict[str, Any]] = []
        with self._lock:
            if not self._deferred:
                return results
            pending = list(self._deferred)
            self._deferred.clear()

        awaiting_resume = bool(self.bb.has_awaiting_resume_confirm())
        cur_reset_gen = int(self.bb.get_reset_generation()) if hasattr(self.bb, "get_reset_generation") else None
        kept: list[Any] = []
        delivered_one = False
        for item in pending:
            if isinstance(item, dict) and isinstance(item.get("decision"), ProactiveDecision):
                d: ProactiveDecision = item["decision"]
                d_sid = str(item.get("session_id") or "")
                d_spk = str(item.get("speaker_person_id") or "")
                d_rgen = item.get("expected_reset_gen")
                d_sgen = item.get("expected_session_reset_gen")
                d_mgen = item.get("expected_mem_reset_gen")
                d_sgfn = item.get("session_gen_fn")
                d_auth = item.get("authorization_check")
                d_observation = item.get("observation_is_current")
                d_role = str(item.get("owner_principal_role") or "")
            else:
                d = item
                d_sid = ""
                d_spk = ""
                d_rgen = None
                d_sgen = None
                d_mgen = None
                d_sgfn = None
                d_auth = None
                d_observation = None
                d_role = ""
            if d_auth is not None and not d_auth():
                if d.log_id:
                    self.wg.update_proactive_outcome(d.log_id, "DROPPED_AUTHORIZATION", "authentication_expired")
                results.append({"action": "DROPPED_AUTHORIZATION", "topic_key": d.topic_key, "log_id": d.log_id})
                continue
            if d_observation is not None and not d_observation():
                results.append({"action": "DROPPED_RESET", "reason": "stale_observation", "topic_key": d.topic_key, "log_id": d.log_id})
                continue
            if d_rgen is not None and cur_reset_gen is not None and int(d_rgen) != cur_reset_gen:
                results.append({"action": "DROPPED_RESET", "topic_key": d.topic_key, "log_id": d.log_id})
                continue
            if d_sgen is not None and d_sgfn is not None:
                try:
                    _cur_sg_d = d_sgfn()
                except Exception:
                    _cur_sg_d = None
                if _cur_sg_d is None or int(_cur_sg_d) != int(d_sgen):
                    results.append({"action": "DROPPED_RESET", "topic_key": d.topic_key, "log_id": d.log_id})
                    continue
            if d.is_expired(t):
                if d.log_id:
                    self.wg.update_proactive_outcome(d.log_id, "EXPIRED_DROPPED", "等待空窗期超时已过时")
                results.append({"action": "EXPIRED_DROPPED", "topic_key": d.topic_key, "log_id": d.log_id})
                continue
            competes_with_resume = awaiting_resume and (d.pending_proposal is not None or d.decision == "ACT")
            if not delivered_one and not (in_speech or is_ai_speaking or mutual_chat or competes_with_resume):
                res = self.handle_decision(
                    d,
                    in_speech=False,
                    is_ai_speaking=False,
                    mutual_chat=False,
                    orch=orch,
                    iot_devices=iot_devices,
                    hw_snap=hw_snap,
                    speaker_person_id=d_spk,
                    session_id=d_sid,
                    owner_principal_id=str(item.get("owner_principal_id") or "") if isinstance(item, dict) else "",
                    owner_principal_role=d_role,
                    expected_reset_gen=d_rgen,
                    expected_session_reset_gen=d_sgen,
                    expected_mem_reset_gen=d_mgen,
                    session_gen_fn=d_sgfn,
                    authorization_check=d_auth,
                    observation_is_current=d_observation,
                    now=t,
                )
                results.append(res)
                delivered_one = res.get("action") not in ("DROPPED_AUTHORIZATION", "DROPPED_RESET")
            else:
                kept.append(item)
        if kept:
            with self._lock:
                self._deferred = (kept + self._deferred)[-8:]
        return results


class ProactiveController:
    """Facade combining GenericAttentionWakeup + ProactiveAgent + ThinEtiquetteAndSafetyShell + Reminder Polling."""

    def __init__(
        self,
        wg: WorldGraphStore,
        bb: WorldBlackboard,
        orch: Optional[Any] = None,
        llm: Optional[DeepSeekFlashClient] = None,
        *,
        reasoner_fn: Optional[Callable[[dict[str, Any], str], dict[str, Any]]] = None,
        reminder_enqueue: Optional[Callable[..., bool]] = None,
        confirm_reminder_delivery: bool = False,
    ) -> None:
        self.wg = wg
        self.bb = bb
        self.orch = orch
        self._reminder_enqueue = reminder_enqueue
        self._reminder_enqueue_supports_dispatch = reminder_enqueue is not None and any(
            parameter.name == "dispatch" or parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in inspect.signature(reminder_enqueue).parameters.values()
        )
        self._confirm_reminder_delivery = confirm_reminder_delivery and self._reminder_enqueue_supports_dispatch
        self.wakeup = GenericAttentionWakeup()
        self.agent = ProactiveAgent(wg, bb, llm=llm, reasoner_fn=reasoner_fn)
        self.shell = ThinEtiquetteAndSafetyShell(wg, bb)
        self._resolve_lock = threading.Lock()
        self._resolved_proposal_ids: set[str] = set()

    def reset(self) -> None:
        self.wakeup.reset()
        self.shell.reset()
        self.bb.clear_pending_proposal()
        with self._resolve_lock:
            self._resolved_proposal_ids.clear()

    def evaluate_pulse(
        self,
        pulse: WakeupPulse,
        *,
        present_persons: Sequence[str] = (),
        speaker_person_id: str = "",
        session_id: str = "",
        owner_principal_id: str = "",
        owner_principal_role: str = "",
        in_speech: bool = False,
        is_ai_speaking: bool = False,
        mutual_chat: bool = False,
        iot_devices: Optional[list[dict[str, Any]]] = None,
        hw_snap: Optional[dict[str, Any]] = None,
        fresh_social_fn: Optional[Callable[[], dict[str, Any]]] = None,
        expected_reset_gen: Optional[int] = None,
        expected_session_reset_gen: Optional[int] = None,
        session_gen_fn: Optional[Callable[[], Optional[int]]] = None,
        observation_is_current: Optional[Callable[[], bool]] = None,
        authorization_check: Optional[Callable[[], bool]] = None,
        now: Optional[float] = None,
    ) -> dict[str, Any]:
        read_reset_gen = getattr(self.bb, "get_reset_generation_fast", None) or getattr(self.bb, "get_reset_generation", lambda: 0)
        start_reset_gen = int(expected_reset_gen) if expected_reset_gen is not None else read_reset_gen()

        def admit_observation() -> bool:
            if read_reset_gen() != start_reset_gen:
                return False
            if expected_session_reset_gen is not None and session_gen_fn is not None:
                if session_gen_fn() != expected_session_reset_gen:
                    return False
            return observation_is_current is None or observation_is_current()

        def dropped_observation() -> dict[str, Any]:
            return {"result": {"action": "DROPPED_RESET", "reason": "stale_observation"}}

        if not admit_observation():
            return dropped_observation()
        start_mem_reset_gen = self.wg.get_reset_epoch_generation_fast()
        social = {"in_speech": in_speech, "is_ai_speaking": is_ai_speaking, "mutual_chat": mutual_chat}
        live_iot = iot_devices if iot_devices is not None else (self.orch.hal.list_iot_devices() if self.orch else [])
        eff_eval_pid = str(owner_principal_id or "").strip()
        eff_eval_role = str(owner_principal_role or ("user" if eff_eval_pid else "admin")).strip().lower()
        caller_supplied_now = now is not None
        auth_dropped = {"result": {"action": "DROPPED_AUTHORIZATION", "reason": "authentication_expired"}}
        if authorization_check is not None and not authorization_check():
            return auth_dropped
        dec, meta = self.agent.deliberate(
            pulse,
            present_persons=present_persons,
            speaker_person_id=speaker_person_id,
            social_state=social,
            iot_devices=live_iot,
            caller_role=eff_eval_role,
            caller_principal_id=eff_eval_pid,
            admission_check=lambda: admit_observation() and (authorization_check is None or authorization_check()),
        )
        if authorization_check is not None and not authorization_check():
            return auth_dropped
        if meta.get("observation_stale"):
            return dropped_observation()
        # Discard stale deliberation if reset happened during slow LLM call!
        if hasattr(self.bb, "get_reset_generation") and int(self.bb.get_reset_generation()) != start_reset_gen:
            return {
                "decision": dec.to_dict(),
                "meta": meta,
                "result": {"action": "DROPPED_RESET", "reason": "reset_during_deliberation"},
            }
        # Re-check LIVE turn-taking floor after blocking LLM deliberation to eliminate floor-lock TOCTOU!
        eff_in_spk, eff_ai_spk, eff_mutual = in_speech, is_ai_speaking, mutual_chat
        if fresh_social_fn is not None:
            try:
                fs = fresh_social_fn() or {}
                eff_in_spk = bool(eff_in_spk or fs.get("in_speech", False))
                eff_ai_spk = bool(eff_ai_spk or fs.get("is_ai_speaking", False))
                eff_mutual = bool(eff_mutual or fs.get("mutual_chat", False))
            except Exception:
                pass
        if not admit_observation():
            return dropped_observation()
        self.wakeup.set_next_ambient_hint(dec.next_check_hint_s, now=now)
        pub_now = float(now) if caller_supplied_now else time.time()
        res = self.shell.handle_decision(
            dec,
            in_speech=eff_in_spk,
            owner_principal_id=eff_eval_pid,
            owner_principal_role=eff_eval_role,
            is_ai_speaking=eff_ai_spk,
            mutual_chat=eff_mutual,
            orch=self.orch,
            iot_devices=live_iot,
            hw_snap=hw_snap,
            speaker_person_id=speaker_person_id,
            session_id=session_id,
            expected_reset_gen=start_reset_gen,
            expected_session_reset_gen=expected_session_reset_gen,
            expected_mem_reset_gen=start_mem_reset_gen,
            session_gen_fn=session_gen_fn,
            authorization_check=authorization_check,
            observation_is_current=observation_is_current,
            now=pub_now,
        )
        if res.get("action") == "DROPPED_AUTHORIZATION":
            return auth_dropped
        if res.get("reason") == "stale_observation":
            return dropped_observation()
        return {"decision": dec.to_dict(), "meta": meta, "result": res}

    def poll_due_scheduled_playback(
        self,
        session_principals: Sequence[dict[str, Any]],
        *,
        expected_reset_gen: int,
        session_gen_fn: Optional[Callable[[str], Optional[int]]] = None,
        clock_is_current: Optional[Callable[[], bool]] = None,
        now: Optional[float] = None,
    ) -> bool:
        """Admit at most one due movie through the existing proactive task executor."""
        orch = self.orch
        if orch is None or not session_principals or orch.has_active_tasks() or orch.cleanup.has_active_leases():
            return False
        read_hal_grant_version = getattr(orch.hal, "get_autonomy_grant_version", None)
        if not callable(read_hal_grant_version):
            return False
        hw_snap = orch.hal.get_hardware_snapshot().to_dict()
        mobility = hw_snap.get("mobility") or {}
        actuators = hw_snap.get("actuators") or {}
        if (
            mobility.get("motion_mode") != "IDLE" or actuators.get("fitness_state") == "running"
            or actuators.get("projector_power") == "on" or actuators.get("media_state") in ("playing", "paused")
            or actuators.get("presentation_state") == "open"
        ):
            return False
        room = str((mobility.get("pose") or {}).get("known_room") or "")
        sessions_by_owner: dict[str, dict[str, Any]] = {}
        for session in session_principals:
            if not isinstance(session, dict):
                continue
            principal = str(session.get("principal_id") or "").strip()
            if not principal or not session.get("session_id") or session.get("session_reset_gen") is None:
                continue
            for owner in self.wg.resolve_owned_person_ids(principal):
                sessions_by_owner.setdefault(owner, session)
        timestamp = time.time() if now is None else now
        grant_version = self.wg.get_autonomy_grant_version()
        due = self.wg.list_due_scheduled_playbacks(sessions_by_owner, room, timestamp)
        if not due:
            return False
        iot_devices = orch.hal.list_iot_devices()
        hal_grant_version = read_hal_grant_version()
        for rule in due:
            session = sessions_by_owner[rule["owner_id"]]
            session_id = str(session["session_id"])
            session_gen = int(session["session_reset_gen"])
            principal = str(session["principal_id"])
            role = str(session.get("role") or "user")
            session_is_current = session.get("session_is_current")

            def is_stale(
                session_id: str = session_id, session_gen: int = session_gen,
                session_is_current: Optional[Callable[[], bool]] = session_is_current,
            ) -> bool:
                if self.bb.get_reset_generation_fast() != expected_reset_gen:
                    return True
                if clock_is_current is not None and not clock_is_current():
                    return True
                if session_is_current is not None:
                    return not session_is_current()
                return session_gen_fn is None or session_gen_fn(session_id) != session_gen

            if is_stale():
                continue
            title = rule["title"]
            args = {"action": "play", **({"title": title} if title else {})}
            task = {"id": "play", "tool": "media_player", "args": args}
            goal = f"定时播放电影《{title}》" if title else "定时播放电影"
            compiled = PlanCompiler.compile(
                goal, [task], [], iot_devices, hw_snap, allow_auto_preconditions=False,
            )
            if not compiled.tasks or compiled.rejected:
                continue
            context = {
                "requires_playback_setup": True,
                "scheduled_playback_grant_id": rule["grant_id"],
                "scheduled_playback_day": rule["day"],
                "playback_title": title,
            }
            ok, _ = PlanCompiler.check_proactive_act_authorization(
                compiled.tasks, self.wg, iot_devices, room_name=room, owner_principal_id=principal,
                now_ts=timestamp, context={**context, "hw_snap": hw_snap},
            )
            if not ok:
                continue
            result = orch.execute_proactive_tasks(
                goal, compiled.tasks, expected_reset_gen=expected_reset_gen,
                proactive_auth={
                    "grant_version": grant_version, "hal_grant_version": hal_grant_version,
                    "room_name": room, "context": context,
                },
                caller_role=role, caller_principal_id=principal, session_id=session_id,
                origin_session_reset_gen=session_gen, abort_check=is_stale,
            )
            return bool(result.get("ok"))
        return False

    def _retire_reminder(self, reminder_id: str) -> None:
        if self.orch is not None and hasattr(self.orch.hal, "retire_reminder"):
            try:
                self.orch.hal.retire_reminder(reminder_id=reminder_id)
            except Exception:
                pass

    def settle_reminder_deliveries(self, *, now: Optional[float] = None) -> None:
        for reminder_id in self.wg.settle_reminder_deliveries(now=now):
            self._retire_reminder(reminder_id)

    def poll_due_reminders(
        self,
        *,
        present_persons: Sequence[str] = (),
        speaker_person_id: str = "",
        session_id: str = "",
        owner_principal_id: str = "",
        owner_principal_role: str = "admin",
        allowed_owner_ids: Optional[set[str]] = None,
        session_principals: Sequence[dict[str, Any]] = (),
        in_speech: bool = False,
        is_ai_speaking: bool = False,
        mutual_chat: bool = False,
        hw_snap: Optional[dict[str, Any]] = None,
        fresh_social_fn: Optional[Callable[[], dict[str, Any]]] = None,
        expected_reset_gen: Optional[int] = None,
        now: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        del present_persons, speaker_person_id, in_speech, is_ai_speaking, mutual_chat, hw_snap, fresh_social_fn
        t = time.time() if now is None else float(now)
        reset_gen = self.bb.get_reset_generation() if expected_reset_gen is None else int(expected_reset_gen)
        sessions = []
        for session in session_principals:
            if not isinstance(session, dict) or not session.get("session_id"):
                continue
            principal = str(session.get("principal_id") or "").strip()
            owned = set(self.wg.resolve_owned_person_ids(principal) or ()) | {principal} if principal else set()
            if session.get("role") == "admin":
                owned.add("_admin")
            sessions.append((session, owned))

        eff_allowed = set(allowed_owner_ids) if allowed_owner_ids is not None else None
        if eff_allowed is None and sessions:
            eff_allowed = set().union(*(owned for _, owned in sessions))
        elif eff_allowed is None and str(owner_principal_role or "admin").strip().lower() != "admin":
            principal = str(owner_principal_id or "").strip()
            eff_allowed = (set(self.wg.resolve_owned_person_ids(principal) or ()) | {principal}) if principal else set()

        if self._confirm_reminder_delivery:
            self.settle_reminder_deliveries(now=t)
        reminders = self.wg.claim_due_reminders(
            now=t, allowed_owner_ids=eff_allowed, for_delivery=True, limit=8,
            defer_until_publication=self._confirm_reminder_delivery,
        )
        out = []
        for reminder in reminders:
            reminder_id = str(reminder["reminder_id"])
            claim_id = str(reminder["_delivery_claim_id"])
            dispatch: ReminderDispatch = reminder["_dispatch"]
            owner = str(reminder.get("owner_principal_id") or reminder.get("target_person_id") or "").strip()
            target_session = session_id
            target_principal = owner or owner_principal_id
            target_gen = None
            if sessions:
                if owner:
                    matches = [session for session, owned in sessions if owner in owned]
                    matched = next((session for session in matches if session.get("session_id") == session_id), None)
                    matched = matched or (matches[0] if matches else None)
                else:
                    matched = next((session for session, _ in sessions if session.get("session_id") == session_id), sessions[0][0])
                if matched is None:
                    if self._confirm_reminder_delivery:
                        dispatch.release_delivery()
                    else:
                        self.wg.finish_reminder_delivery(reminder_id, claim_id, accepted=False, now=t)
                    continue
                target_session = str(matched.get("session_id") or "")
                target_principal = str(matched.get("principal_id") or "")
                target_gen = matched.get("session_reset_gen")

            occurrence_id = f"{reminder_id}:{float(reminder['due_at']).hex()}"
            title = str(reminder.get("title") or "提醒事项")
            decision = ProactiveDecision(
                decision="SPEAK", topic_key=f"reminder:{reminder_id}",
                urgency="P1_URGENT", utterance=f"提醒一下，到时间了：{title}。", source="reminder_due",
            )
            meta = {
                "source": "reminder_due",
                "topic_key": decision.topic_key,
                "reminder_occurrence": occurrence_id,
                "target_principal_id": target_principal,
                "target_session_id": target_session,
                "target_session_reset_gen": target_gen,
            }
            try:
                if dispatch.cancelled.is_set():
                    accepted = False
                elif self._reminder_enqueue_supports_dispatch:
                    accepted = self._reminder_enqueue(decision.utterance, meta, reset_gen, dispatch=dispatch)
                elif self._reminder_enqueue is not None:
                    accepted = self._reminder_enqueue(decision.utterance, meta, reset_gen)
                else:
                    accepted = self.bb.get_reset_generation() == reset_gen
            except Exception:
                accepted = False
            if self._confirm_reminder_delivery:
                if accepted:
                    out.append({
                        "decision": decision.to_dict(),
                        "meta": {"ok": True, "provider": "scheduled_reminder"},
                        "result": {"action": "QUEUED"},
                    })
                else:
                    dispatch.release_delivery()
                continue
            finished = self.wg.finish_reminder_delivery(reminder_id, claim_id, accepted=accepted, now=t)
            if not (accepted and finished and dispatch.can_deliver()):
                continue
            if self._reminder_enqueue is None:
                if not dispatch.claim_publication():
                    continue
                event = self.bb.emit_proactive(
                    "PROACTIVE_SPEAK", decision.utterance, priority="P1",
                    meta=meta, expected_reset_gen=reset_gen,
                )
                if not event.seq:
                    continue
            self._retire_reminder(reminder_id)
            out.append({
                "decision": decision.to_dict(),
                "meta": {"ok": True, "provider": "scheduled_reminder"},
                "result": {"action": "SPOKEN", "utterance": decision.utterance},
            })
        return out

    def resolve_pending_proposal(
        self,
        accept: bool,
        *,
        proposal_id: str = "",
        session_id: str = "",
        speaker_person_id: str = "",
        present_person_ids: Sequence[str] = (),
        expected_reset_gen: Optional[int] = None,
        expected_session_gen: Optional[int] = None,
        session_gen_fn: Optional[Callable[[], Optional[int]]] = None,
        abort_check: Optional[Callable[[], bool]] = None,
        expected_motion_stop_token: Optional[int] = None,
        require_proposal_id: bool = False,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        reply_text: str = "",
        now: Optional[float] = None,
    ) -> dict[str, Any]:
        """Atomically verify and resolve a pending 35s proactive proposal (session/speaker/reset-gen/TTL/idempotency bound)."""
        def _session_is_current() -> bool:
            if abort_check is not None and abort_check():
                return False
            if session_gen_fn is None:
                return True
            try:
                current_generation = session_gen_fn()
                return current_generation is not None and (
                    expected_session_gen is None or current_generation == expected_session_gen
                )
            except Exception:
                return False

        claim_sig = inspect.signature(self.bb.claim_pending_proposal).parameters
        claim_kw: dict[str, Any] = {
            "proposal_id": proposal_id,
            "session_id": session_id,
            "speaker_person_id": speaker_person_id,
            "now": now,
        }
        has_claim_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in claim_sig.values())
        if expected_reset_gen is not None and ("expected_reset_gen" in claim_sig or has_claim_varkw):
            claim_kw["expected_reset_gen"] = expected_reset_gen
        if expected_session_gen is not None and ("expected_session_gen" in claim_sig or has_claim_varkw):
            claim_kw["expected_session_gen"] = expected_session_gen
        if "session_is_current" in claim_sig or has_claim_varkw:
            claim_kw["session_is_current"] = _session_is_current
        if require_proposal_id and ("require_proposal_id" in claim_sig or has_claim_varkw):
            claim_kw["require_proposal_id"] = True
        if accept and reply_text and ("reply_text" in claim_sig or has_claim_varkw):
            claim_kw["reply_text"] = reply_text
        if "caller_role" in claim_sig or has_claim_varkw:
            claim_kw["caller_role"] = str(caller_role or "admin")
        if "caller_principal_id" in claim_sig or has_claim_varkw:
            claim_kw["caller_principal_id"] = str(caller_principal_id or "")
        prop, claim_err = self.bb.claim_pending_proposal(**claim_kw)
        if not prop:
            return {"ok": False, "error": claim_err}
        pid = str(prop.get("proposal_id") or "")
        with self._resolve_lock:
            if pid and pid in self._resolved_proposal_ids:
                return {"ok": False, "error": "proposal_already_resolved", "proposal_id": pid}
            if pid:
                self._resolved_proposal_ids.add(pid)
                if len(self._resolved_proposal_ids) > 256:
                    self._resolved_proposal_ids = set(list(self._resolved_proposal_ids)[-128:])

        log_id = int(prop.get("log_id") or 0)
        topic = str(prop.get("topic_key") or "")
        owner = str(prop.get("owner_principal_id") or caller_principal_id or "")
        if accept:
            with self.shell._lock:
                pmeta = dict(self.shell._proposal_meta.get(pid, {}) or {})
            goal_text = str(prop.get("goal_text") or "")
            summary_txt = str(pmeta.get("summary") or prop.get("summary") or "")
            presented_utt = str(pmeta.get("utterance") or prop.get("presented_utterance") or "")
            from .reactive_planner import ReactivePlanner as _RP_Res
            _auto_res = _RP_Res.detect_autonomy_intent(goal_text) if goal_text else None
            if _auto_res and str(_auto_res.get("action") or "").lower() == "grant":
                with self.shell._lock:
                    self.shell._proposal_meta.pop(pid, None)
                if log_id:
                    self.wg.update_proactive_outcome(log_id, "REJECTED", "standing_grant_requires_explicit_consent")
                return {"ok": False, "error": "standing_grant_requires_explicit_consent", "proposal_id": pid}
            _pres = f"{presented_utt} {summary_txt}".strip()
            _p_on = any(k in _pres for k in ("打开", "开灯", "开启", "开一下", "播放"))
            _p_off = any(k in _pres for k in ("关闭", "关灯", "关掉", "熄灭", "关一下", "停止"))
            _g_on = any(k in goal_text for k in ("打开", "开灯", "开启", "开一下", "播放"))
            _g_off = any(k in goal_text for k in ("关闭", "关灯", "关掉", "熄灭", "关一下", "停止"))
            if (_p_on and not _p_off and _g_off and not _g_on) or (_p_off and not _p_on and _g_on and not _g_off):
                with self.shell._lock:
                    self.shell._proposal_meta.pop(pid, None)
                if log_id:
                    self.wg.update_proactive_outcome(log_id, "REJECTED", "proposal_presentation_mismatch")
                return {"ok": False, "error": "proposal_presentation_mismatch", "proposal_id": pid}
            admitted = {"ok": True, "accepted": True, "proposal_id": pid, "goal_text": goal_text}
            if self.orch is not None and goal_text:
                # Inspect signature explicitly — NEVER catch internal TypeError and retry with origin="user"!
                sig_params = inspect.signature(self.orch.handle_utterance).parameters
                has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
                call_kw: dict[str, Any] = {"async_mode": True}
                if has_varkw or "origin" in sig_params:
                    call_kw["origin"] = "proposal_resolve"
                if has_varkw or "speaker_person_id" in sig_params:
                    call_kw["speaker_person_id"] = str(speaker_person_id or prop.get("speaker_person_id") or "")
                prop_rgen = int(prop.get("reset_generation") if prop.get("reset_generation") is not None else (self.bb.get_reset_generation() if hasattr(self.bb, "get_reset_generation") else 0))
                if has_varkw or "present_person_ids" in sig_params:
                    call_kw["present_person_ids"] = list(present_person_ids or ())
                if has_varkw or "expected_reset_gen" in sig_params:
                    call_kw["expected_reset_gen"] = prop_rgen
                if has_varkw or "caller_role" in sig_params:
                    call_kw["caller_role"] = str(caller_role or "admin")
                if has_varkw or "caller_principal_id" in sig_params:
                    call_kw["caller_principal_id"] = str(caller_principal_id or "")
                if has_varkw or "session_id" in sig_params:
                    call_kw["session_id"] = str(session_id or prop.get("session_id") or "")
                if has_varkw or "origin_session_reset_gen" in sig_params:
                    call_kw["origin_session_reset_gen"] = (
                        expected_session_gen if expected_session_gen is not None else prop.get("session_reset_gen")
                    )
                if has_varkw or "abort_check" in sig_params:
                    call_kw["abort_check"] = lambda: not _session_is_current()
                if expected_motion_stop_token is not None and (has_varkw or "expected_motion_stop_token" in sig_params):
                    call_kw["expected_motion_stop_token"] = expected_motion_stop_token
                if not _session_is_current():
                    with self.shell._lock:
                        self.shell._proposal_meta.pop(pid, None)
                    return {"ok": False, "error": "proposal_session_gen_mismatch", "proposal_id": pid}
                res = self.orch.handle_utterance(goal_text, **call_kw)
                if res.get("ok") is False or res.get("dropped"):
                    reason = str(res.get("dropped") or res.get("error") or "proposal_dispatch_refused")
                    retryable = False
                    if reason == "planning_busy" and res.get("retryable") is True:
                        with self._resolve_lock:
                            self._resolved_proposal_ids.discard(pid)
                        retryable = self.bb.restore_busy_proposal(prop, session_is_current=_session_is_current, now=now)
                    if not retryable:
                        with self.shell._lock:
                            self.shell._proposal_meta.pop(pid, None)
                        if log_id:
                            self.wg.update_proactive_outcome(log_id, "FAILED", reason)
                        self.shell.clear_spoken_feedback(log_id)
                    return {
                        "ok": False, "accepted": False, "proposal_id": pid, "error": reason,
                        "dropped": res.get("dropped"), "retryable": retryable, "exec_result": res,
                    }
                admitted["exec_result"] = res
            with self.shell._lock:
                self.shell._proposal_meta.pop(pid, None)
            if log_id:
                self.wg.update_proactive_outcome(log_id, "ENGAGED", "用户确认执行提议", expected_outcome="SPOKEN")
            if topic:
                self.shell.set_topic_cooldown(topic, self.shell.COOLDOWN_BY_OUTCOME_S["ENGAGED"], owner_principal_id=owner, now=now)
            self.shell.clear_spoken_feedback(log_id)
            return admitted
        else:
            if log_id:
                self.wg.update_proactive_outcome(log_id, "REJECTED", "用户拒绝主动提议")
            if topic:
                self.shell.set_topic_cooldown(topic, self.shell.COOLDOWN_BY_OUTCOME_S["REJECTED"], owner_principal_id=owner, now=now)
            self.shell.clear_spoken_feedback(log_id)
            reply = "好的，那先不动啦，有需要随时叫我。"
            prop_rgen = int(prop.get("reset_generation") if prop.get("reset_generation") is not None else (self.bb.get_reset_generation() if hasattr(self.bb, "get_reset_generation") else 0))
            emit_sig = inspect.signature(self.bb.emit_proactive).parameters
            if "expected_reset_gen" in emit_sig:
                self.bb.emit_proactive("ACK", reply, priority="P1", meta={"mode": "PROPOSAL_DECLINED", "proposal_id": pid}, expected_reset_gen=prop_rgen)
            else:
                self.bb.emit_proactive("ACK", reply, priority="P1", meta={"mode": "PROPOSAL_DECLINED", "proposal_id": pid})
            return {"ok": True, "accepted": False, "proposal_id": pid, "reply": reply}
