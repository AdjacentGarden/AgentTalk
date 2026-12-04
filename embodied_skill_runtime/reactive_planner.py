"""Unified Streaming Reactive Planner (v5): Merged Interrupt Arbiter + NDJSON DAG Planner
+ Causal Dependency Auto-Wirer + PlanVerifier + Escalation + Closed-Loop Replanner.

Refactored from 4090 v4 to be completely HAL-agnostic and hardware-state aware:
  - Injects live 2-line HardwareStateBlackboard header into every prompt.
  - Dynamically scopes allowed tools and contracts from selected SceneSkills (incl. hardware_diagnostics).
  - Enforces code-level SafetyKernel (indoor + irreversible IoT + hardware pre-flight checks).
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Callable, Optional

from .embodied_memory_mixin import (
    REMINDER_CLOCK_TIME_PATTERN,
    REMINDER_IMMEDIATE_TIME_PATTERN,
    REMINDER_RELATIVE_TIME_PATTERN,
    _parse_cn_or_digit,
    autonomy_action_clause,
    parse_due_timestamp,
    reminder_cancellation_target,
    reminder_repeat_rule,
)
from .intent_router import (
    CHAT_CONTINUE_PAT,
    CHAT_DISMISSAL_PAT,
    CHAT_TOPIC_SWITCH_PAT,
    EXPLICIT_DORMANT_RESUME_PAT,
    EXPLICIT_SUSPENDED_RESUME_PAT,
    LIVE_VISUAL_QA_PAT,
    RESUME_AFFIRM_PAT,
    RESUME_DECLINE_PAT,
    SPEECH_RATE_CUE_PAT,
    STRIP_WAKE_PAT,
    has_affirmative_pause,
    is_resume_decline_utterance,
)
from .llm_client import CloudPlannerClient
from .plan_compiler import PlanCompiler
from .safety_kernel import (
    CAPABILITY_BOUNDARIES_TEXT, DECLINED_PHOTO_PAT, RELATIVE_MOTION_SEQUENCE_ERROR, SafetyKernel, safe_float,
)
from .skill_registry import SkillRouter
from .tool_registry import TOOL_REGISTRY, render_compact_tool_catalog
from .world_memory import WorldBlackboard, WorldGraphStore


NEGATED_CLAUSE_PAT = re.compile(
    r"(?:千万)?(?:别再?|不要再?|不用再?|不想再?|不必再?|不再?|禁止|取消|停掉|算了|停止)(?:再|继续)?(?:做|看|放|玩|开|去|找|跟|数|退|转|走|动|移|来|后退|倒退|退后|往后|往前|向前|前进|左转|右转|转身|转向|回头|跟随|移动|靠近)[^\s，。！？,!?]*"
)
PAUSE_TARGET_CLAUSE_PAT = re.compile(
    r"(?:先)?(?:暂停|停)(?:一下|一会|一会儿)?(?:刚才的?|当前|正在[做看放]的?)?(?:电影|投影|俯卧撑|深蹲|引体向上|运动|计数|播放|跟随)"
)
HW_TEMP_PAT = re.compile(r"(?:NPU|npu|主板|机身|芯片|核心|电池|处理器|系统|机器).{0,4}温度|过热|发烫")
WEATHER_PAT = re.compile(r"(天气|下雨|带伞|室外温度|今天温度|明天温度|气温)")
_SPEAKER_UNMUTE = r"(?:(?:取消|解除)静音|恢复(?:扬声器|音箱)声音)"
_SPEAKER_UNMUTE_PAT = re.compile(_SPEAKER_UNMUTE)
_SPEAKER_CONTROL_PAT = re.compile(r"声音(?:大|小|太大|太小|调大|调小|调高|调低)|音量|大点声|小点声|静音|太响|太吵")
_TASK_CANCEL_PAT = re.compile(
    r"(?:请|帮我|请帮我)?取消(?:(?:当前|这项|这个|本次|本轮|所有|全部|正在执行的)?"
    r"(?P<task>任务|工作|计划|动作|操作|导航|跟随|录像|录制|播放|计数))?(?:一下|吧|了)?"
)
_NODE_CANCEL_DOMAINS = {
    "导航": "nav", "跟随": "follow", "播放": "media", "计数": "fitness",
    "录像": "record", "录制": "record",
}
_FITNESS_COUNT_PATTERN = r"(\d+|[零一二两三四五六七八九十]+)\s*(?:个|次)"
FITNESS_TARGET_EDIT_PAT = re.compile(r"(?:改成|换成|改为|数|做)\s*" + _FITNESS_COUNT_PATTERN)
_MOVIE_PLAY = r"(?:播放|放)(?:电影|影片)"
AUTO_MOVIE_PLAY_PAT = re.compile(r"自动(?:开始)?" + _MOVIE_PLAY)
_AUTO_PLAY_PAT = re.compile(r"自动(?:开始)?(?:播放|放)")
_MOVIE_PLAY_PAT = re.compile(_MOVIE_PLAY)
_QUOTED_MOVIE_TITLE_PAT = re.compile(r'^\s*(?:[:：]\s*)?(?:《([^《》\r\n]+)》|“([^“”\r\n]+)”|"([^"\r\n]+)")')
_MOVIE_UNSUPPORTED_CADENCE_PAT = re.compile(
    r"每\s*(?:个\s*)?(?:月|年|季|隔|逢|小时|分钟|秒)|隔(?:周|月|年|天)|双周|单周"
    r"|每\s*(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百半]+)\s*(?:个\s*)?(?:天|日|星期|礼拜|周|月|年|季|小时|分钟|秒)"
    r"|(?:今天|今晚|明天|后天|明晚|后晚|本月|下月|今年|明年|(?:本|这|下)(?:周|星期|礼拜))"
    r"|(?:\d+|[零一二两三四五六七八九十]+)\s*(?:年|月|日|号)"
    r"|\b(?:monthly|yearly|annually|quarterly|biweekly)\b",
    re.IGNORECASE,
)
_AUTONOMY_TRAILING_CONDITION_PAT = re.compile(
    r"[，,；;。]\s*(?:并且|而且|且)?"
    r"((?:每|隔|如果|假如|要是|当|等到|只有|只在|在|星期|礼拜|工作日|周|双休日"
    r"|晚上|早上|下午|今天|今晚|明天|后天|\d{1,2}\s*[:：]|[零一二两三四五六七八九十0-9]+\s*点).*)$"
)
_MOVIE_CLOCK_PAT = re.compile(r"\d{1,2}\s*[:：]\s*\d{1,2}|[零一二两三四五六七八九十0-9]+\s*点")
_CAMERA_RECORD_PAT = re.compile(
    r"(?:(?:理想同学|小智|请(?:你)?|麻烦(?:你)?|帮我|给我|先|再|现在|马上|开始|"
    r"(?:用)?[前后](?:置)?(?:摄像头|摄|设))\s*){0,8}"
    r"(?:录像|录一段|录制(?:一段)?(?:短)?视频|拍(?:一段)?(?:短)?视频)"
    r"(?:\s*(?P<duration>\d+(?:\.\d+)?|[零一二两三四五六七八九十]+)\s*秒(?:钟)?)?"
    r"(?:的?(?:短)?视频)?(?:一下|一会儿)?(?:吧|啊|呀|啦)?"
)
_CAMERA_SEQUENCE_PAT = re.compile(r"然后|随后|接着|同时|并且|(?:并|再|和)(?=(?:帮我|给我)?(?:用|拍|录))")
_PRESENTATION_STATUS_QUERY_PAT = re.compile(
    r"(?:(?:请问|请|帮我|麻烦|告诉我)\s*){0,3}(?:(?:现在|当前)\s*)?"
    r"(?:(?:PPT|幻灯片|演示(?:文稿)?)(?:现在|当前)?\s*)?"
    r"(?:(?:正在|已经)\s*)?(?:播放到|放到|翻到|展示到|显示|在|是)?\s*第几页(?:了|啊|呀|呢|吗)?",
    re.IGNORECASE,
)
_REMINDER_MENTION_PAT = re.compile(r"提醒(?:一下)?(?:我们|我|你)?|闹钟")
_REMINDER_CLAUSE_BOUNDARY_PAT = re.compile(r"[，,。；;!！?？]")
_REMINDER_DATE_PAT = re.compile(
    r"今天|今晚|明天|明日|明早|明晚|后天|(?:这|下)(?:周|星期)[一二三四五六日天]?"
    r"|(?:周|星期|礼拜)[一二三四五六日天]|(?:\d+|[一二三四五六七八九十]+)月"
)
_REMINDER_DAY_PART = r"(?:凌晨|早上|早晨|上午|中午|下午|傍晚|晚上)"
_REMINDER_SCHEDULE_PAT = re.compile(rf"(?:{REMINDER_RELATIVE_TIME_PATTERN}|{REMINDER_CLOCK_TIME_PATTERN})", re.IGNORECASE)
_REMINDER_ADJACENT_TIME_PAT = re.compile(
    rf"(?:(?:请|帮我|然后|再|等到)\s*)?(?:{_REMINDER_SCHEDULE_PAT.pattern}|{REMINDER_IMMEDIATE_TIME_PATTERN}"
    rf"|(?:{_REMINDER_DATE_PAT.pattern})\s*{_REMINDER_DAY_PART}?)",
    re.IGNORECASE,
)
_REMINDER_REQUEST_PREFIX_PAT = re.compile(r"(?:(?:请(?:你)?|麻烦(?:你)?|然后|再)\s*)?(?:(?:帮我|给我)\s*)?")
_REMINDER_ITEM_JOIN_PAT = re.compile(
    r"[，,。；;!！?？]\s*(?:(?:然后|接着|另外|并且|同时|再)\s*)?|(?:然后|接着|另外|并且|同时|再)\s*"
)
_REMINDER_IMMEDIATE_CLAUSE_PAT = re.compile(
    r"[，,。；;!！?？]\s*(?:(?:另外|同时|并且|顺便|然后|接着)\s*)?(?=(?:现在|马上|立刻|立即|先帮我|先给我))"
)


def _split_reminder_request(utterance: str) -> tuple[str, str]:
    """Keep the reminder subject away from immediate intent extraction."""
    mention = _REMINDER_MENTION_PAT.search(utterance)
    if mention is None:
        return utterance, ""
    boundaries = [separator.end() for separator in _REMINDER_CLAUSE_BOUNDARY_PAT.finditer(utterance[:mention.start()])]
    start = boundaries[-1] if boundaries else 0
    if boundaries and _REMINDER_REQUEST_PREFIX_PAT.fullmatch(utterance[start:mention.start()].strip()):
        previous = boundaries[-2] if len(boundaries) > 1 else 0
        time_clause = utterance[previous:start - 1].strip()
        if _REMINDER_ADJACENT_TIME_PAT.fullmatch(time_clause):
            start = previous
    immediate_after = next((
        boundary for boundary in _REMINDER_IMMEDIATE_CLAUSE_PAT.finditer(utterance, mention.end())
        if utterance[mention.end():boundary.start()].strip(" ，,。；;")
    ), None)
    end = immediate_after.start() if immediate_after else len(utterance)
    following = utterance[immediate_after.end():].strip() if immediate_after else ""
    immediate = "，".join(part for part in (utterance[:start].strip(" ，,。；;"), following) if part)
    return immediate, utterance[start:end].strip(" ，,。；;")


def _split_timed_reminders(request: str) -> list[str]:
    """Split complete timed reminder requests while keeping ordinary subject clauses together."""
    if not request:
        return []
    clauses = []
    start = 0
    for separator in _REMINDER_ITEM_JOIN_PAT.finditer(request):
        following = _REMINDER_CLAUSE_BOUNDARY_PAT.split(request[separator.end():], maxsplit=1)[0].strip()
        mention = _REMINDER_MENTION_PAT.search(following)
        if mention is None:
            continue
        prefix = following[:mention.start()].strip()
        suffix = following[mention.end():].strip()
        has_own_schedule = _REMINDER_ADJACENT_TIME_PAT.fullmatch(prefix.removeprefix("在").strip()) or (
            _REMINDER_REQUEST_PREFIX_PAT.fullmatch(prefix) and _REMINDER_ADJACENT_TIME_PAT.match(suffix.removeprefix("在").strip())
        )
        if has_own_schedule:
            clauses.append(request[start:separator.start()].strip())
            start = separator.end()
    clauses.append(request[start:].strip())
    return clauses


def parse_fitness_target_edit(utterance: str) -> Optional[int]:
    match = FITNESS_TARGET_EDIT_PAT.search(utterance)
    value = _parse_cn_or_digit(match[1]) if match else None
    return int(value) if value is not None and math.isfinite(value) else None


def _read_movie_title(action_suffix: str) -> tuple[str, int]:
    match = _QUOTED_MOVIE_TITLE_PAT.match(action_suffix)
    if match is None:
        return "", 0
    return next(group for group in match.groups() if group is not None).strip(), match.end()


class ReactivePlanner:
    def __init__(
        self,
        llm: CloudPlannerClient,
        bb: WorldBlackboard,
        wg: WorldGraphStore,
        skill_router: SkillRouter,
    ) -> None:
        self.llm = llm
        self.bb = bb
        self.wg = wg
        self.skill_router = skill_router

    @staticmethod
    def is_presentation_status_query(utterance: str) -> bool:
        request = STRIP_WAKE_PAT.sub("", utterance.strip()).strip(" ，,。！？!?、")
        return _PRESENTATION_STATUS_QUERY_PAT.fullmatch(request) is not None

    @staticmethod
    def fast_interrupt_shortcut(
        utterance: str,
        reflex_action: Optional[str],
        active_nodes: list[dict[str, Any]],
        is_following: bool,
        *,
        has_active_leases: bool = False,
        has_resumable_frame: bool = False,
        has_suspended_frame: Optional[bool] = None,
        has_dormant_frame: bool = False,
        dormant_keywords: list[str] | None = None,
        has_awaiting_resume_confirm: bool = False,
    ) -> Optional[dict[str, str]]:
        clean, _ = _split_reminder_request(utterance.strip())
        if not clean:
            return None
        bare_raw = re.sub(r"[，。！？、,.!?~\s]", "", clean)
        bare = STRIP_WAKE_PAT.sub("", bare_raw) or bare_raw
        has_active_work = bool(active_nodes) or is_following or has_active_leases

        if has_active_work and re.fullmatch(rf"(?:请|帮我|请帮我)?{_SPEAKER_UNMUTE}(?:一下|吧)?", bare):
            return {"mode": "MODIFY_IN_PLACE", "reason": "解除扬声器静音，保留当前任务"}

        if (
            has_active_work
            and reflex_action in ("SLOW_DOWN", "SPEED_UP")
            and len(bare) <= 10
            and not SPEECH_RATE_CUE_PAT.search(clean)
            and not any(k in clean for k in ("改", "去", "灯", "猫", "电影", "深蹲", "俯卧撑", "天气", "路况", "电", "自检", "停", "别走", "别跟", "算了", "取消"))
        ):
            return {"mode": "REFLEX_ONLY", "reason": f"纯速度调节快反射({reflex_action})，保持当前移动"}

        # Strip negated clauses AND pause-target clauses (e.g. "暂停一下俯卧撑", "算了不看电影了") before checking for new intents!
        u_pos = NEGATED_CLAUSE_PAT.sub("", clean)
        u_pos_pause = PAUSE_TARGET_CLAUSE_PAT.sub("", u_pos)
        _NEW_INTENT_KWS = (
            "改", "换成", "改成", "换个", "直接去", "回客厅", "去书房", "去卧室", "顺便", "顺手", "顺带",
            "天气", "下雨", "路况", "堵", "电影", "投影", "深蹲", "俯卧撑", "引体", "打开", "关", "看看",
            "拍", "录像", "录一段", "录制", "这里就是", "这是", "电量", "自检", "恢复急停", "解除急停", "提醒",
        )
        has_new_intent = bool(_SPEAKER_CONTROL_PAT.search(u_pos)) or any(k in u_pos for k in _NEW_INTENT_KWS)
        has_new_intent_for_pause = bool(_SPEAKER_CONTROL_PAT.search(u_pos_pause)) or any(k in u_pos_pause for k in _NEW_INTENT_KWS)

        # 1. Explicit PAUSE ("先停一下，我接个电话", "暂停一下俯卧撑", "等我一下") -> freeze frame, DO NOT destroy!
        if has_active_work:
            named_domain = ReactivePlanner.named_node_cancel_domain(clean)
            if named_domain:
                return {"mode": "PARTIAL_CANCEL", "target_domain": named_domain, "reason": "取消指定任务步骤"}
            is_explicit_pause = has_affirmative_pause(clean)
            is_hard_cancel_word = any(
                k in clean for k in ("算了", "别做了", "不做了", "不数了", "不看了", "别放了", "全部停下", "取消", "别跟着", "不用跟", "别跟了", "别走了", "别去", "不用去")
            )
            if is_explicit_pause and not is_hard_cancel_word and not has_new_intent_for_pause:
                return {"mode": "PAUSE_CURRENT", "reason": "快反射识别为显式暂停（保留进度断点，不销毁任务）"}

            # 2. Explicit CANCEL_ALL (without new intent; protect active leases/tasks from conversational topic switches & chat dismissals!)
            is_chat_topic_switch = bool(CHAT_TOPIC_SWITCH_PAT.search(clean)) and not has_new_intent
            if is_chat_topic_switch:
                return None
            is_pure_suanle = bool(
                re.fullmatch(
                    r"(?:理想同学|小智)?(?:算了吧?|算了算了|算了不要了?|算了不用了?|算了不[做看放数去跟]了?|算了别[做看放数去跟]了?|算了取消吧?|算了停下吧?)",
                    bare_raw,
                )
            )
            is_pure_cancel = is_pure_suanle or bool(_TASK_CANCEL_PAT.fullmatch(bare)) or bool(
                re.search(
                    r"^(理想同学[，,]?|小智[，,]?)?(别做了|不做了|不数了|不看了|别放了|全部停下|停下吧|停下|先别做了|算了不看了|算了别做了|别跟着我了|不用跟了|别跟了|别走了|别去|不用去|站住|停住)",
                    clean,
                )
            )
            if is_pure_cancel and not has_new_intent:
                if bool(active_nodes) or is_following or not CHAT_DISMISSAL_PAT.search(bare_raw):
                    return {"mode": "CANCEL_ALL", "reason": "快反射识别为纯取消/全部停止"}

        # 3. Tiered RESUME or confirmation of AWAITING_CONFIRM frame (when no active work is currently running)
        if not active_nodes and not is_following:
            if CHAT_CONTINUE_PAT.search(clean) or LIVE_VISUAL_QA_PAT.search(clean):
                return None

            is_hw_recover = bool(re.search(r"(恢复|解除).{0,4}(急停|保护|SAFE_STOP)", clean))
            declined_resume = is_resume_decline_utterance(clean)
            if has_awaiting_resume_confirm and not is_hw_recover:
                if declined_resume:
                    return {"mode": "DROP_RESUMABLE", "reason": "用户明确拒绝恢复挂起任务"}
                if RESUME_AFFIRM_PAT.fullmatch(bare):
                    return {"mode": "RESUME_TASK", "reason": "用户确认恢复挂起任务"}

            eff_suspended = (
                bool(has_resumable_frame)
                if has_suspended_frame is None
                else (bool(has_suspended_frame) or bool(has_awaiting_resume_confirm))
            )
            has_compound_extra = bool(re.search(r"(改去|换成|改成|换个|顺便|顺带|顺手|再帮我|还要|然后|并|同时)", clean))
            if eff_suspended and not is_hw_recover:
                if declined_resume and not has_compound_extra:
                    return {"mode": "DROP_RESUMABLE", "reason": "用户明确放弃挂起任务"}
                if (not declined_resume) and (EXPLICIT_SUSPENDED_RESUME_PAT.search(bare) or EXPLICIT_SUSPENDED_RESUME_PAT.search(clean)) and not has_compound_extra:
                    return {"mode": "RESUME_TASK", "reason": "用户显式指令恢复挂起任务"}

            if has_dormant_frame and not is_hw_recover and not has_compound_extra and not declined_resume:
                if EXPLICIT_DORMANT_RESUME_PAT.search(clean):
                    return {"mode": "RESUME_TASK", "reason": "用户通过显式回指唤醒休眠任务帧"}
                if any(k in clean for k in ("继续", "接着", "恢复")) and any(kw in clean for kw in (dormant_keywords or [])):
                    return {"mode": "RESUME_TASK", "reason": "用户通过任务领域关键词唤醒休眠任务帧"}

        return None

    @staticmethod
    def named_node_cancel_domain(utterance: str) -> str:
        compact = STRIP_WAKE_PAT.sub("", re.sub(r"[，。！？、,.!?~\s]", "", utterance))
        match = _TASK_CANCEL_PAT.fullmatch(compact)
        return _NODE_CANCEL_DOMAINS.get(match["task"], "") if match else ""

    @staticmethod
    def classify_offline_barge_in(
        utterance: str,
        active_nodes: list[dict[str, Any]],
        active_leases: list[str],
    ) -> tuple[str, str]:
        """Deterministic 7-mode barge-in classifier for offline fallback / CI mode.

        Returns (mode, resume_hint).
        """
        u = (utterance or "").strip()
        u, reminder_text = _split_reminder_request(u)
        if not u and reminder_text:
            return "APPEND_QUEUE", ""
        if ReactivePlanner.named_node_cancel_domain(u):
            return "PARTIAL_CANCEL", ""
        bare = STRIP_WAKE_PAT.sub("", re.sub(r"[，。！？、,.!?~\s]", "", u))
        u_pos = NEGATED_CLAUSE_PAT.sub("", u)
        resume_hint = (
            "EXPLICIT_RESUME_AFTER"
            if re.search(r"(再继续|完继续|后继续|顺手.*继续|顺便.*继续)", u)
            else ""
        )

        # Explicit PAUSE_CURRENT / CANCEL_ALL when caller invokes classify_offline_barge_in directly
        u_pos_pause = PAUSE_TARGET_CLAUSE_PAT.sub("", u_pos)
        has_action = bool(
            re.search(r"(开灯|关灯|打开.*灯|关闭.*灯|灯都关|去|回|拍|录像|录一段|录制|俯卧撑|深蹲|引体|电影|投影|找|提醒|自检|恢复急停)", u_pos)
        )
        has_action_pause = bool(
            re.search(r"(开灯|关灯|打开.*灯|关闭.*灯|灯都关|去|回|拍|录像|录一段|录制|俯卧撑|深蹲|引体|电影|投影|找|提醒|自检|恢复急停)", u_pos_pause)
        )
        if not has_action_pause and has_affirmative_pause(u) and not any(
            k in u for k in ("算了", "别做了", "不做了", "不数了", "不看了", "全部停下", "取消", "别去", "不用去")
        ):
            return "PAUSE_CURRENT", ""
        explicit_cancel = _TASK_CANCEL_PAT.fullmatch(bare) or re.search(
            r"(^算了吧?$|别做了|不做了|不数了|不看了|别放了|全部停下|别跟了|别走了|别去|不用去|站住)", u,
        )
        if not has_action and not CHAT_TOPIC_SWITCH_PAT.search(u) and explicit_cancel:
            return "CANCEL_ALL", ""

        # Pure side query while active task runs (weather/traffic/hardware query, no physical/IoT command)
        has_side_q = bool(WEATHER_PAT.search(u) or HW_TEMP_PAT.search(u) or re.search(r"(路况|堵不堵|堵车|电量|多少电)", u))
        if has_side_q and not has_action:
            return "SIDE_QUERY", ""

        # Partial cancel ("猫别找了，电影继续放" / "先别翻页，停在这一页" / "别找猫了，灯继续")
        has_partial_stop = bool(re.search(r"(别找了|不找了|别开了|别关了|别翻页|先别翻|停在这一页|别导了|不去了)", u))
        has_keep_other = bool(re.search(r"(继续|接着|别关|留着|保持|停在这一页|别停|照常|正常)", u))
        if has_partial_stop and (has_keep_other or len(active_nodes) >= 2):
            return "PARTIAL_CANCEL", ""

        # In-place modification (hot rep count update, active PPT paging, removing one pending step while keeping session)
        active_tools = {str(n.get("tool") or "") for n in (active_nodes or [])}
        if "fitness_counter" in active_tools and parse_fitness_target_edit(u) is not None and not re.search(r"(深蹲|引体|俯卧撑)", u):
            return "MODIFY_IN_PLACE", ""
        if any(k in u for k in ("下一页", "上一页", "翻页", "跳到第", "第几页", "往后翻", "往前翻")) and (
            "projector_on" in (active_leases or []) or "presentation_control" in active_tools
        ):
            return "MODIFY_IN_PLACE", ""
        if (_SPEAKER_CONTROL_PAT.search(u) or _SPEAKER_UNMUTE_PAT.search(u)) and not has_action:
            return "MODIFY_IN_PLACE", ""
        if re.search(r"(先别开灯|别开灯了|不用开灯).{0,6}(直接放|继续|直接投)", u):
            return "MODIFY_IN_PLACE", ""

        # Explicit replacement of current task -> OVERRIDE_REPLACE (drop old directly, keep LEASE_HANDOFF)
        if re.search(r"(改去|改成|换成|别去.{0,4}改|太累了.{0,4}(改|换)|换个)", u):
            return "OVERRIDE_REPLACE", ""

        # Explicit append to tail of current DAG (only when no "先..." preemption cue)
        if re.search(r"(顺便|顺带|再帮我|还要)", u) and not re.search(r"(先|再继续|完继续)", u):
            if active_nodes:
                return "APPEND_QUEUE", ""

        # Default for a distinct interrupting task: freeze old task as TaskFrame -> run new -> let ResumeArbiter decide!
        return "PREEMPT_AND_SUSPEND", resume_hint

    def build_streaming_prompt(
        self,
        utterance: str,
        hw_snap: dict[str, Any],
        iot_devs: list[dict[str, Any]],
        active_leases: list[str],
        active_tasks_summary: list[dict[str, Any]] | None = None,
        *,
        has_active_work: Optional[bool] = None,
        speaker_person_id: str = "",
        present_person_ids: tuple[str, ...] | list[str] = (),
        caller_role: str = "admin",
        caller_principal_id: str = "",
    ) -> tuple[str, str, list[str], set[str]]:
        bb_snap = self.bb.snapshot()
        wg_snap = bb_snap["world_graph"]
        active_skills = self.skill_router.select_skills(utterance, bb_snap, hw_snap=hw_snap)
        skill_ids = [s.skill_id for s in active_skills]
        allowed_tools = self.skill_router.allowed_tools_for(active_skills)
        skills_brief = self.skill_router.render_compact_contracts(active_skills)
        tool_catalog = render_compact_tool_catalog(allowed_tools)
        self.bb.add_trace("SKILL_ROUTER", f"🎯 动态挂载情景 Skill: {skill_ids}")

        raw_hist = [m for m in (bb_snap.get("dialogue_history") or []) if m.get("gate", "A") != "R"]
        if raw_hist and raw_hist[-1].get("role") == "user" and str(raw_hist[-1].get("text", "")).strip() == utterance.strip():
            raw_hist = raw_hist[:-1]
        recent_turns = [
            f"{'用户' if m.get('role') == 'user' else '机器人'}:{str(m.get('text', ''))[:65]}"
            for m in raw_hist[-5:]
        ]
        is_adm_p = str(caller_role or "admin").strip().lower() == "admin"
        cpid_p = str(caller_principal_id or "").strip()
        owned_p = (
            set(self.wg.resolve_owned_person_ids(cpid_p) or ()) | ({cpid_p} if cpid_p else set())
            if ((not is_adm_p) and cpid_p and hasattr(self.wg, "resolve_owned_person_ids"))
            else ({cpid_p} if ((not is_adm_p) and cpid_p) else set())
        )
        open_goals = [
            f"[{g.get('status')}] {g.get('description')} (room={g.get('target_room')}, action={g.get('target_action')}, missing={g.get('missing_slot', '')})"
            for g in (bb_snap.get("goal_stack") or [])
            if g.get("status") in ("ACTIVE", "SUSPENDED")
            and (is_adm_p or str(g.get("owner_principal_id") or "") in owned_p)
        ][-4:]

        rooms_brief = [r["name"] for r in wg_snap["rooms"]]
        binds_brief = [
            f"{b['room_name']}={b['did']}({b['display_name']})"
            for b in wg_snap["device_bindings"]
            if b.get("verified_by_vision")
        ]
        devs_brief = [
            f"{d['did']}({d['display_name']},type={d['device_type']},power={d['power']},rev={d.get('reversible', True)},risk={d.get('risk_level', 'low')})"
            for d in iot_devs
        ]

        has_active = bool(active_tasks_summary) if has_active_work is None else has_active_work
        raw_frames = bb_snap.get("task_frame_stack") or []
        is_adm_p = str(caller_role or "admin").strip().lower() == "admin"
        cpid_p = str(caller_principal_id or "").strip()
        if not is_adm_p:
            owned_p = set(self.wg.resolve_owned_person_ids(cpid_p) or ()) | ({cpid_p} if cpid_p else set()) if (cpid_p and hasattr(self.wg, "resolve_owned_person_ids")) else ({cpid_p} if cpid_p else set())
            suspended_frames = [
                fr for fr in raw_frames
                if str(((fr.get("checkpoints") or {}).get("_caller") or {}).get("principal_id") or fr.get("owner_principal_id") or "") in owned_p
            ]
            recent_turns = []
        else:
            suspended_frames = raw_frames
        if has_active:
            first_line_spec = (
                '第1行（必须）：{"type":"decision","mode":"CANCEL_ALL|PARTIAL_CANCEL|MODIFY_IN_PLACE|OVERRIDE_REPLACE|SIDE_QUERY|APPEND_QUEUE|PAUSE_CURRENT|PREEMPT_AND_SUSPEND","ack":"与具体动作有关的简短进度说明，可留空","answer":"仅当mode=SIDE_QUERY且为纯问答时的简短回答","cancel_node_ids":[],"target_domain":"","update_params":{}}\n'
                "中断模式判定（9 模式完整体系）：\n"
                "- CANCEL_ALL：明确要求全部停下/关闭所有活跃任务且放弃原任务（不输出 task）。\n"
                "- PARTIAL_CANCEL：只取消其中一个子任务/领域（如“猫别找了，电影继续放 / 先别翻页”），填写 cancel_node_ids 或 target_domain(pet|nav|light|media|ppt|fitness|follow)，保留其他并发任务和租约（不输出 task）。\n"
                "- MODIFY_IN_PLACE：局部热修改当前活跃任务/参数/会话（如“俯卧撑改成10个”填 update_params={target_count:10}，“先别开灯了直接放”填 cancel_node_ids，或已有投影会话直接翻页/跳页输出 presentation_control task），保留已完成节点和可复用租约，绝不推倒重启！\n"
                "- PAUSE_CURRENT：显式暂停（如“先停一下我接个电话/等我一下”），冻结当前进度入栈保留，不销毁（不输出 task）。\n"
                "- SIDE_QUERY：顺口问天气/路况/电量/状态/记忆/闲聊，不打断原物理任务（查天气路况输出1个query_online_info，查状态输出1个query_hardware_state，查记忆输出1个memory_query，闲聊直接写answer不输出task）。\n"
                "- APPEND_QUEUE：不取消原任务，仅在后面顺便追加新子任务（只输出新增 task，严禁重复旧任务）。\n"
                "- OVERRIDE_REPLACE：明确放弃原目标并直接改做替代目标（如“别去卧室了改去书房/太累了换深蹲”），销毁旧任务并输出新 task 序列。\n"
                "- PREEMPT_AND_SUSPEND：临时插队执行另一项任务（如“先帮我拍张照/先关下灯”），先冻结原任务压栈，待插队结束后由恢复仲裁器自主决定是否恢复（输出插队 task 序列）。\n"
            )
        elif suspended_frames:
            first_line_spec = (
                '第1行（必须）：若用户明确要恢复/放弃【挂起任务帧栈】中的旧任务，输出 {"type":"decision","mode":"RESUME_TASK|DROP_RESUMABLE","ack":"简短自然口语"}（不输出 task）；'
                '若用户下达了新任务，则输出 {"type":"ack","text":"仅当包含耗时移动/寻宠/健身等长任务或纯安全拒绝时用亲切自然口语说1句；单步瞬时操作留空 \\"\\""}\n'
            )
        else:
            first_line_spec = '第1行（必须）：{"type":"ack","text":"仅当包含耗时移动/寻宠/健身等长任务或纯安全拒绝时，用亲切自然的第一人称口语针对【当前具体请求】说1句（如纯拒绝必须说明被拒的具体原因，切勿张冠李戴）；单步瞬时操作（远程开关灯/拍照/查状态/提醒/反问澄清 suspend_goal_and_ask）请把 text 留空 \"\"！严禁出现“调用工具”“检测到用户指令”“安全红线”“故拒绝执行”等工程师腔！"}\n'

        sys_p = (
            "你是室内家庭具身智能机器人「理想同学」的自主原子技能编排器（支持自由组合全量安全原子工具、主动澄清歧义与多轮探索闭环）。严禁输出思考过程、解释或 markdown 标记，必须严格按每行 1 个紧凑 JSON 对象 (NDJSON) 输出：\n"
            f"{first_line_spec}"
            '中间多行（按需）：{"type":"task","id":"t1","tool":"工具名","args":{...},"depends_on":[]}\n'
            '最后1行（必须）：{"type":"meta","keep_alive":[],"rejected":[],"needs_observe_loop":false}（无拒绝项时 rejected 必须是空数组 []，绝不输出空字符串占位项；有拒绝项时格式为 [{"subtask":"...","reason":"..."}]）\n\n'
            f"{CAPABILITY_BOUNDARIES_TEXT}\n\n"
            f"{tool_catalog}\n\n"
            "硬性规划规则：\n"
            "1. 【自由组合但绝不逾矩、绝不擅自操作未提及设备】你可见全部安全原子工具，可跨领域自由组合并行/串行 DAG 最大限度帮用户完成合理需求；但对于【能力边界之外或当前 IoT 列表中不存在】的子任务（倒水、扫地、拿物品、发微信、控未接入的空调/窗帘、投食机/投石机、出门/去室外、语音解锁底轮），严禁硬凑无关工具（如绝不要在用户只说“调空调”时擅自去开关灯！），必须不输出无关 task、仅将其放入 rejected 用温暖自然口语明确说做不到，同时正常执行同一句话里合法能做的其他子任务！\n"
            "2. 【当前房间默认解析 + 缺真实未知槽位才追问】当用户说“房间/屋里/室内/这里/这儿有点暗/黑”或“开灯/关灯”未指定其他房间名时，统一按机器人【当前所在房间 cur_room】（若当前在客厅白墙则视为客厅，否则优先当前房间或 home_anchor）对应灯具直接开关，严禁开启多房间巡逻或 suspend_goal_and_ask，且若当前正在投影放电影必须在 keep_alive 保留 [\"head_up\",\"projector_on\",\"media_playing\"]！但若正在放电影且用户只是评价“电影画面/屏幕有点暗”而非房间环境暗，绝不要误开房间强光吸顶灯！仅当存在真实歧义且上下文确实无法确定时——例如只说“我要做运动/我想健身”但未说俯卧撑/深蹲/引体向上，或说“去某未知房间”——才输出 1 个 suspend_goal_and_ask，并将第1行 ack 留空 \"\"。若【活跃/挂起目标】里已有 [SUSPENDED] 目标且用户本轮已给出补充信息（如“深蹲十个，顺便投影教程”或“卧室的”），立即合并原目标与本轮答复生成完整执行 DAG！\n"
            "3. 【多轮探索与条件判断开启闭环】当任务需要先看现实环境再决定下一步（例如“帮我找找眼镜/钥匙/猫在哪”且未指定具体房间，或“去书房看看暗不暗，暗的话帮我开灯”），本轮先规划第一步观察动作（如当前房间 active_visual_inspect 或先去目标房间观察），并在最后一行 meta 中设置 \"needs_observe_loop\":true，系统将在拿到真实视觉回执后自动触发下一轮 Observe-Think-Act 决策；普通确定性任务（含“我觉得房间有点暗”）一律设 \"needs_observe_loop\":false。\n"
            "4. 【已绑定灯具远程秒控，严禁白跑腿】只要目标房间（含“房间/屋里/这里”解析出的当前房间）的灯已在【已验证灯具绑定】中（如 客厅=light_living_01、卧室=light_bedroom_01、书房=light_study_01），开关灯必须直接并行调用 iot_set_device(did, power)（depends_on:[]）远程秒控，绝对不要为了开关灯先 navigate_to_room，也不要用 ensure_room_light！只有未绑定灯具或用户明确要求“去某房间并开灯”时才导航。\n"
            "5. 【回来/返回锚点解析】当用户说“回来/回来吧/导航回来/回到我这里/返回”且未说房间名时，导航目标设为【主人基准房间 home_anchor】（若已在基准房间则去【上一房间】）。\n"
            "6. 【并发与依赖】无资源冲突节点设 depends_on:[] 并发；有因果依赖用 depends_on 串联（navigate_to_room -> inspect_pet_here/active_visual_inspect；head_control(26) -> fitness_counter / projector_control(on) -> media_player(play)；关电影逆序）。若头仰角 >= 20° 直接复用无需重复 head_control；放电影设 keep_alive:[\"head_up\",\"projector_on\",\"media_playing\"]。\n"
            "7. 【严格遵守硬件状态】锁轮=是 / 底盘=SAFE_STOP/FAULT / 电量<=10%未充电时严禁生成移动节点，放入 rejected 如实说明硬件原因；自检/恢复急停用 run_hardware_self_check / recover_motion_safe_stop。拍照/前摄/前设/后摄拍照用 camera_capture。\n"
            "8. 【自主授权、遗忘与音量专用工具】凡是「以后…自动开/关/调…」「每天/每晚…自动开/关/调…」「授权/允许你自动…」「撤销/取消…自动/授权」「有哪些自动执行的任务/授权」（不含单纯口头“提醒我/闹钟”），必须调用 autonomy_grant_manage(action='grant'|'revoke'|'list', scope_key, description, allowed_tools, room_scope, autonomy_tier=2)，严禁误用 reminder_manage、memory_upsert 或误立刻开关设备！只有单纯口头“提醒我/定闹钟”才用 reminder_manage！凡是「忘掉/忘记/删掉…不吃辣/偏好/习惯/记忆」，必须调用 memory_forget(domain='person', entity='我', key='对应偏好')，严禁误删人脸或开关设备！凡是「声音大一点/小一点/太大了/太小了/大点声/小点声/调高音量/调低音量/静音/取消静音」，必须直接调用 audio_volume_control(action='up'|'down'|'set'|'mute'|'unmute')，严禁调用 media_player/projector_control 或抬头！\n"
        )

        active_block = (
            f"当前运行中任务: {json.dumps(active_tasks_summary, ensure_ascii=False)}\n"
            if has_active
            else ""
        )
        hw_header = self.bb.hw.format_compact_header()
        home_anchor = bb_snap.get("home_anchor", "客厅")
        prev_room = bb_snap.get("previous_room", "客厅")
        working_card = self.wg.build_working_card(
            speaker_person_id=speaker_person_id,
            present_person_ids=present_person_ids,
            utterance=utterance,
            active_scenes=skill_ids,
            include_episodes=True,
            max_chars=900,
            role=caller_role,
            principal_id=caller_principal_id,
        )
        mem_block = f"情景记忆卡(WorkingCard):\n{working_card['text']}\n" if working_card.get("text") else ""
        user_p = (
            f"{hw_header}\n"
            f"空间锚点: 主人基准房间(home_anchor)={home_anchor} | 上一房间(previous_room)={prev_room}\n"
            f"{active_block}"
            f"{mem_block}"
            f"已知室内房间: {rooms_brief}\n"
            f"已验证灯具绑定: {binds_brief}\n"
            f"IoT设备列表: {devs_brief}\n"
            f"活跃/挂起目标: {open_goals or '无'}\n"
            f"挂起任务帧栈: {json.dumps(suspended_frames, ensure_ascii=False) if suspended_frames else '无'}\n"
            f"近期对话: {' / '.join(recent_turns) if recent_turns else '无'}\n"
            f"当前生效情景红线:\n{skills_brief}\n"
            f"当前用户指令: 「{utterance}」\n"
            "请直接输出 NDJSON："
        )
        return sys_p, user_p, skill_ids, allowed_tools

    @staticmethod
    def auto_wire_task(task: dict[str, Any], prior_tasks: list[dict[str, Any]]) -> dict[str, Any]:
        """Single canonical causal dependency auto-wirer."""
        t = dict(task)
        deps = [str(d) for d in (t.get("depends_on") or []) if str(d)]
        tool = str(t.get("tool", ""))
        args = dict(t.get("args") or {})

        last_motion_id: Optional[str] = None
        last_nav_id: Optional[str] = None
        last_teach_id: Optional[str] = None
        last_head_up_id: Optional[str] = None
        last_fitness_id: Optional[str] = None
        last_proj_on_id: Optional[str] = None
        last_proj_off_id: Optional[str] = None
        last_media_stop_id: Optional[str] = None
        last_recover_id: Optional[str] = None

        for prev in prior_tasks:
            pid = str(prev.get("id") or "")
            ptool = str(prev.get("tool") or "")
            pargs = prev.get("args") or {}
            if not pid:
                continue
            if ptool == "recover_motion_safe_stop":
                last_recover_id = pid
            elif ptool == "navigate_to_room":
                last_nav_id = pid
                last_motion_id = pid
            elif ptool in ("move_delta", "rotate_deg"):
                last_motion_id = pid
            elif ptool == "teach_room_here":
                last_teach_id = pid
                last_motion_id = pid
            elif ptool == "head_control" and safe_float(pargs.get("pitch_deg"), 0.0) >= 12.0:
                last_head_up_id = pid
            elif ptool == "fitness_counter":
                last_fitness_id = pid
            elif ptool == "projector_control":
                pw = str(pargs.get("power", "on")).lower()
                if pw == "on":
                    last_proj_on_id = pid
                else:
                    last_proj_off_id = pid
            elif ptool == "media_player" and str(pargs.get("action", "")).lower() == "stop":
                last_media_stop_id = pid
            elif ptool == "presentation_control" and str(pargs.get("action", "")).lower() == "close":
                last_media_stop_id = pid

        def add_dep(pid: Optional[str]) -> None:
            if pid and pid != t.get("id") and pid not in deps:
                deps.append(pid)

        if tool in ("navigate_to_room", "move_delta", "rotate_deg", "start_follow_user"):
            add_dep(last_recover_id)
            if tool in ("move_delta", "rotate_deg", "start_follow_user"):
                add_dep(last_motion_id)
        elif tool in ("inspect_pet_here", "active_visual_inspect", "ensure_room_light"):
            add_dep(last_teach_id or last_nav_id or last_motion_id)
        elif tool == "head_control":
            pitch = safe_float(args.get("pitch_deg"), 0.0)
            if pitch >= 12.0:
                add_dep(last_motion_id)
            else:
                add_dep(last_proj_off_id or last_media_stop_id)
        elif tool == "fitness_counter":
            add_dep(last_motion_id)
            add_dep(last_head_up_id)
        elif tool == "projector_control":
            pw = str(args.get("power", "on")).lower()
            if pw == "on":
                add_dep(last_motion_id)
                add_dep(last_head_up_id)
                add_dep(last_fitness_id)
            else:
                add_dep(last_media_stop_id)
        elif tool == "media_player":
            act = str(args.get("action", "play")).lower()
            if act in ("play", "resume"):
                add_dep(last_proj_on_id)
                add_dep(last_fitness_id)
        elif tool == "presentation_control":
            act = str(args.get("action") or "status").strip().lower()
            if act in ("open", "next_page", "prev_page", "goto_page"):
                add_dep(last_proj_on_id)
                add_dep(last_fitness_id)

        t["depends_on"] = deps
        return t

    @staticmethod
    def detect_autonomy_intent(utterance: str) -> Optional[dict[str, Any]]:
        """Detect unambiguous autonomy grant/list/revoke intent (excluding plain spoken reminders/alarms)."""
        u, _ = _split_reminder_request((utterance or "").strip())
        if not u:
            return None
        if re.search(r"(提醒我|设个?提醒|定个?闹钟|设个?闹钟|叫我起床|到点提醒)", u):
            return None
        is_list = bool(
            re.search(r"(有哪些|查一下|查看|列出|看看|有什么).{0,8}(自动执行|自动任务|自动规则|自主授权|自动授权|授权列表|自动权限)", u)
        )
        is_revoke = bool(
            re.search(
                r"(?:撤销|撤回|取消|删掉|删除|关掉|停掉|停止|别再?|不要再?|不想再?|不希望|不准|不许|禁止|不用|不让|不给).{0,20}(?:自动开|自动关|自动打开|自动关闭|自动调|自动播|自动放|自动执行|自动任务|自动规则|自主授权|自动授权|授权)",
                u,
            )
        )
        has_neg_or_q = bool(
            re.search(r"(?:不要|不想|不希望|不准|别再?|不许|禁止|不用|不让|不给|拒绝|停止|撤销|撤回|能不能|可不可以|会不会|是不是|吗|\?|？)", u)
        )
        movie_match = AUTO_MOVIE_PLAY_PAT.search(u)
        has_movie_schedule = False
        if movie_match is not None:
            suffix = u[movie_match.end():]
            _, quoted_title_length = _read_movie_title(suffix)
            following_condition = _AUTONOMY_TRAILING_CONDITION_PAT.search(suffix[quoted_title_length:])
            schedule = u[:movie_match.start()] + (" " + following_condition[1] if following_condition else "")
            has_movie_schedule = bool(_MOVIE_CLOCK_PAT.search(schedule) or _MOVIE_UNSUPPORTED_CADENCE_PAT.search(schedule))
        is_grant = bool(has_movie_schedule or
            re.search(
                r"(?:以后|每天|每晚|每早|每次|每当|定时).{0,16}自动(?:打开|关闭|开|关|调|播|放)|(?:授权|允许)你?.{0,6}自动|(?:自动打开|自动关闭|自动开灯|自动关灯)",
                u,
            )
        ) and (not is_revoke) and (not is_list) and (not has_neg_or_q)
        if not (is_list or is_revoke or is_grant):
            return None

        action = "list" if is_list else ("revoke" if is_revoke else "grant")
        room_map = [
            ("客厅", "living"),
            ("主卧", "bedroom"),
            ("卧室", "bedroom"),
            ("次卧", "bedroom2"),
            ("书房", "study"),
            ("厨房", "kitchen"),
            ("阳台", "balcony"),
            ("玄关", "entry"),
            ("餐厅", "dining"),
        ]
        if any(k in u for k in ("灯", "照明")):
            allowed_tools = ["iot_set_device"]
            topic_slug = "light"
        elif any(k in u for k in ("投影", "电影", "影片")):
            allowed_tools = ["projector_control", "media_player"]
            topic_slug = "projection"
        elif any(k in u for k in ("音量", "声音", "静音")):
            allowed_tools = ["audio_volume_control"]
            topic_slug = "audio"
        else:
            allowed_tools = ["iot_set_device"]
            topic_slug = "rule"

        u_act_src = autonomy_action_clause(u) if action == "grant" else u
        if is_revoke:
            u_act_src = re.sub(
                r"^(?:理想同学[，,]?|小智[，,]?)?(?:以后|请|帮我|麻烦)?(?:撤销|撤回|取消|删掉|删除|关掉|停掉|停止|别再?|不要再?|不想再?|不希望|不准|不许|禁止|不用|不让|不给)(?:你|你们)?",
                "",
                u,
            )
        movie_action = AUTO_MOVIE_PLAY_PAT.match(u_act_src) if action == "grant" else None
        plays_movie = movie_action is not None
        has_both = bool(re.search(r"(开关灯|开关|打开或关闭|开或关|开和关)", u_act_src))
        has_off = bool(
            re.search(
                r"(关闭|关掉|关灯|关了|熄灭|停播|静音|关[^\s，。！？,!?]{0,8}(?:灯|照明|投影|电影|空调|风扇|插座|音量|声音))",
                u_act_src,
            )
        )
        has_on = plays_movie or bool(
            re.search(
                r"(打开|开灯|开启|开了|播放|开[^\s，。！？,!?]{0,8}(?:灯|照明|投影|电影|空调|风扇|插座))",
                u_act_src,
            )
        )
        if is_revoke and any(k in u for k in ("全部", "所有")):
            action_slug = "all"
            allowed_actions = []
        elif plays_movie:
            action_slug = "on"
            allowed_actions = ["on"]
        elif topic_slug == "audio":
            if re.search(r"(取消静音|解除静音|恢复声音)", u_act_src):
                action_slug = "unmute"
                allowed_actions = ["unmute"]
            elif re.search(r"(静音|闭嘴|别说话|关.{0,6}(?:声音|音量))", u_act_src) or has_off:
                action_slug = "mute"
                allowed_actions = ["mute"]
            elif re.search(r"(小一点|小点|调小|调低|降|太大|太响|太吵)", u_act_src):
                action_slug = "down"
                allowed_actions = ["down"]
            elif re.search(r"(大一点|大点|调大|调高|太小)", u_act_src):
                action_slug = "up"
                allowed_actions = ["up"]
            else:
                action_slug = "any"
                allowed_actions = []
        elif has_both:
            action_slug = "both"
            allowed_actions = ["on", "off"]
        elif has_off and not has_on:
            action_slug = "off"
            allowed_actions = ["off"]
        elif has_on and not has_off:
            action_slug = "on"
            allowed_actions = ["on"]
        else:
            action_slug = "any"
            allowed_actions = []

        trigger_clause = u.removesuffix(u_act_src) if action == "grant" else u
        movie_title = ""
        title_length = 0
        action_end = 0
        if movie_action is not None:
            movie_title, title_length = _read_movie_title(u_act_src[movie_action.end():])
            action_end = movie_action.end() + title_length
        action_suffix = u_act_src[action_end:]
        room_text = f"{trigger_clause} {action_suffix}" if plays_movie else u
        room_scope = ""
        room_slug = "home"
        for cn, slug in room_map:
            if cn in room_text:
                room_scope = cn
                room_slug = slug
                break
        tail = None
        if action == "grant":
            # Conditions may either introduce the action or follow it as a separate clause.
            tail = _AUTONOMY_TRAILING_CONDITION_PAT.search(action_suffix)
            if tail:
                trigger_clause += " " + tail[1]

        clock_clause = trigger_clause if action == "grant" and plays_movie else u
        tw_parsed: Optional[dict[str, Any]] = None
        m_range = re.search(r"(\d{1,2})\s*[:：]\s*(\d{1,2})\s*[-~到至]\s*(\d{1,2})\s*[:：]\s*(\d{1,2})", clock_clause)
        if m_range:
            tw_parsed = {
                "start_hour": max(0, min(23, int(m_range.group(1)))),
                "start_minute": max(0, min(59, int(m_range.group(2)))),
                "end_hour": max(0, min(23, int(m_range.group(3)))),
                "end_minute": max(0, min(59, int(m_range.group(4)))),
            }
        else:
            m_col = re.search(r"(\d{1,2})\s*[:：]\s*(\d{1,2})", clock_clause)
            if m_col:
                h_v = int(m_col.group(1))
                m_v = int(m_col.group(2))
                if any(k in clock_clause for k in ("晚上", "每晚", "傍晚", "下午", "今晚")) and 1 <= h_v < 12:
                    h_v += 12
                tw_parsed = {"hour": max(0, min(23, h_v)), "minute": max(0, min(59, m_v)), "tolerance_min": 30}
            else:
                m_cnh = re.search(r"(\d{1,2}|[零一二两三四五六七八九十]+)\s*点(?:(半)|(\d{1,2}|[零一二两三四五六七八九十]+)\s*分?)?", clock_clause)
                if m_cnh:
                    raw_h = m_cnh.group(1)
                    h_v2_f = _parse_cn_or_digit(raw_h)
                    if h_v2_f is not None:
                        h_v2 = int(h_v2_f)
                        m_v2 = 30 if m_cnh.group(2) == "半" else 0
                        if m_cnh.group(3):
                            mv_f = _parse_cn_or_digit(m_cnh.group(3))
                            if mv_f is not None:
                                m_v2 = int(mv_f)
                        if any(k in clock_clause for k in ("晚上", "每晚", "傍晚", "下午", "今晚")) and 1 <= h_v2 < 12:
                            h_v2 += 12
                        tw_parsed = {"hour": max(0, min(23, h_v2)), "minute": max(0, min(59, m_v2)), "tolerance_min": 30}

        weekdays_parsed: list[int] = []
        wday_cues = (
            (("周一", "星期一", "礼拜一"), [0]),
            (("周二", "星期二", "礼拜二"), [1]),
            (("周三", "星期三", "礼拜三"), [2]),
            (("周四", "星期四", "礼拜四"), [3]),
            (("周五", "星期五", "礼拜五"), [4]),
            (("周六", "星期六", "礼拜六"), [5]),
            (("周日", "周天", "星期日", "星期天", "礼拜日", "礼拜天"), [6]),
            (("工作日",), [0, 1, 2, 3, 4]),
            (("周末", "双休日"), [5, 6]),
        )
        for cues, days in wday_cues:
            if any(c in clock_clause for c in cues):
                for d in days:
                    if d not in weekdays_parsed:
                        weekdays_parsed.append(d)
        if weekdays_parsed:
            tw_parsed = dict(tw_parsed or {})
            tw_parsed["weekdays"] = sorted(weekdays_parsed)

        trig_cond = ""
        if any(k in trigger_clause for k in ("天黑", "太暗", "暗了", "光线暗")):
            trig_cond = "ambient_dark"
        elif re.search(
            r"(?:电影|影片|观影)(?:一?开始(?:播放)?|一?开播|播放)?(?:的时候|时|之后|后|就)"
            r"|(?:(?:电影|影片|观影)(?:一?开始(?:播放)?|一?开播|播放)|(?:播放|放|看)(?:电影|影片))(?=[，,。\s]|$)"
            r"|(?:每次|每当|当|如果).{0,12}(?:播放|放|看)(?:电影|影片)",
            trigger_clause,
        ):
            trig_cond = "movie_start"
        elif "投影开始" in trigger_clause:
            trig_cond = "projector_on"
        elif tw_parsed is not None and ("hour" in tw_parsed or "start_hour" in tw_parsed):
            trig_cond = "scheduled_time"

        scheduled_movie = plays_movie and trig_cond == "scheduled_time"
        if scheduled_movie:
            allowed_tools = ["media_player"]
            topic_slug = "movie"

        m_unsup_c = re.search(
            r"(每隔\d+|每逢|阴天|下雨|下雪|温度高于|温度低于|湿度|电量低于|电量高于|没人在|有人在|离开房间|离家|回家后|睡着后)",
            trigger_clause if plays_movie else u,
        )
        unsup_constraint = m_unsup_c.group(0) if m_unsup_c else ""
        if not unsup_constraint and (tw_parsed is None or ("hour" not in tw_parsed and "start_hour" not in tw_parsed)):
            if re.search(r"(?:\d{1,2}\s*[:：]|(?:[零一二两三四五六七八九十]+|\d{1,2})\s*点)", u):
                unsup_constraint = "unparsed_time_window"
            elif (not trig_cond) and action == "grant" and re.search(r"(?:夜间|夜晚|夜里|深夜|半夜|凌晨|晚上|每晚|傍晚|早上|早晨|上午|下午|中午)", u):
                unsup_constraint = "unparsed_time_window"
        if plays_movie and not unsup_constraint:
            cadence = _MOVIE_UNSUPPORTED_CADENCE_PAT.search(trigger_clause)
            suffix = action_suffix[:tail.start() if tail else None].strip(" \t，。！？,.!?")
            if cadence:
                unsup_constraint = cadence[0]
            elif re.search(r"每(?:周|星期|礼拜)", trigger_clause) and not weekdays_parsed:
                unsup_constraint = "未指定星期几"
            elif (title_length and not movie_title) or suffix not in ("", "吧", "呀", "啊", "一下"):
                unsup_constraint = "未明确的片名或其他动作（片名请使用书名号）"
            elif not scheduled_movie:
                unsup_constraint = "未指定有效的播放时间"
        elif action == "grant" and _AUTO_PLAY_PAT.match(u_act_src) and not unsup_constraint:
            unsup_constraint = "未明确的播放内容"

        desc = re.sub(r"^(?:理想同学[，,]?|小智[，,]?)?(?:以后|请|帮我)?", "", u).strip("，。！？,.!? ") or u
        return {
            "action": action,
            "scope_key": f"auto_{room_slug}_{topic_slug}_{action_slug}",
            "description": desc,
            "allowed_tools": allowed_tools,
            "allowed_actions": allowed_actions,
            "room_scope": room_scope,
            "time_window": tw_parsed,
            "trigger_condition": trig_cond,
            "unsupported_constraint": unsup_constraint,
            "autonomy_tier": 2,
            **({"allowed_actions_by_tool": {"media_player": ["play"]}} if scheduled_movie else {}),
            **({"playback_title": movie_title} if scheduled_movie and movie_title else {}),
        }

    @classmethod
    def normalize_streamed_task(cls, utterance: str, task: dict[str, Any]) -> dict[str, Any]:
        """Deterministic 0ms guard preventing LLM from misrouting autonomy rules to reminder/memory/immediate hardware tools."""
        tool = str(task.get("tool") or "").strip()
        _INTERCEPTED_TOOLS = (
            "reminder_manage",
            "memory_upsert",
            "iot_set_device",
            "ensure_room_light",
            "projector_control",
            "media_player",
            "presentation_control",
            "head_control",
            "audio_volume_control",
            "navigate_to_room",
        )
        if tool in _INTERCEPTED_TOOLS:
            auto_spec = cls.detect_autonomy_intent(utterance)
            if auto_spec is not None:
                # Never allow high-risk irreversible devices (e.g. feeder) to bypass SafetyKernel
                if any(k in (utterance or "") for k in ("投食机", "投石机", "喂猫", "出粮")):
                    return task
                return {
                    **task,
                    "tool": "autonomy_grant_manage",
                    "args": auto_spec,
                }
        return task

    @staticmethod
    def verify_plan_contracts(
        utterance: str,
        tasks: list[dict[str, Any]],
        rejected: list[dict[str, str]],
        hw_snap: dict[str, Any] | None = None,
    ) -> list[str]:
        violations: list[str] = []
        tools = [str(t.get("tool", "")) for t in tasks]
        rej_text = " ".join(str(r.get("subtask", "")) + str(r.get("reason", "")) for r in (rejected or []))
        u_clean = re.sub(r"(别|不要|不用|不|取消|停掉|算了|停止)(做|看|放|玩|开|去|找)[^\s，。！？,!?]*", "", utterance)

        if re.search(r"(自检|体检|检查.*硬件|排查.*故障)", u_clean) and "run_hardware_self_check" not in tools:
            violations.append("MISSING_SELF_CHECK: 缺少 `run_hardware_self_check` 节点")

        if re.search(r"(恢复|解除).{0,4}(急停|保护|SAFE_STOP)", u_clean) and not SafetyKernel.utterance_attempts_wheel_unlock(utterance):
            if "recover_motion_safe_stop" not in tools:
                violations.append("MISSING_RECOVER: 缺少 `recover_motion_safe_stop` 节点")

        if (WEATHER_PAT.search(u_clean) or re.search(r"(路况|堵不堵|堵车)", u_clean) or ("温度" in u_clean and not HW_TEMP_PAT.search(u_clean))) and "query_online_info" not in tools:
            violations.append("MISSING_ONLINE_QUERY: 缺少 `query_online_info` 并行节点")

        # Meta-governance commands (autonomy grant/revoke/list, memory upsert/forget/query, reminders)
        # MUST NOT false-trigger physical-execution coverage escalations (e.g. "撤销客厅自动开灯授权" != turn on light now)!
        is_meta_governance = bool(
            set(tools) & {"autonomy_grant_manage", "memory_upsert", "memory_forget", "forget_memory", "memory_query", "reminder_manage"}
        ) or bool(
            re.search(r"(授权|自主|自动执行|自动开|自动关|自动调|撤销|取消.{0,4}授权|忘掉|忘记|删掉|删除.{0,4}记录|记住|提醒我|闹钟)", u_clean)
        )

        if (not is_meta_governance) and re.search(r"(把.*灯(打)?开|把.*灯关|打开.*灯|关闭.*灯|开灯|关灯|灯打开|灯关了|灯关掉)", u_clean):
            if not any(t in ("iot_set_device", "ensure_room_light", "suspend_goal_and_ask", "start_follow_user") for t in tools):
                if not any(k in rej_text for k in ("投食机", "不可逆", "高风险", "安全", "离线")):
                    violations.append("MISSING_LIGHT_CONTROL: 缺少 `iot_set_device` 或 `ensure_room_light` 节点")

        if (not is_meta_governance) and any(k in u_clean for k in ("俯卧撑", "深蹲", "引体向上")) and "fitness_counter" not in tools:
            if not any(k in rej_text for k in ("过热", "离线", "低电")):
                violations.append("MISSING_FITNESS_NODE: 缺少 `fitness_counter` 节点")

        if (not is_meta_governance) and any(k in u_clean for k in ("放电影", "播放电影", "大雄兔", "打开投影")) and not any(
            t in ("projector_control", "media_player") for t in tools
        ):
            violations.append("MISSING_MEDIA_NODE: 缺少 `projector_control` / `media_player` 节点")

        auto_spec = ReactivePlanner.detect_autonomy_intent(utterance)
        if auto_spec is not None and not any(k in utterance for k in ("投食机", "投石机", "喂猫", "出粮")):
            if "autonomy_grant_manage" not in tools and not any(k in rej_text for k in ("禁止", "不可逆", "高风险")):
                violations.append("MISSING_AUTONOMY_GRANT: 自主自动执行规则必须使用 `autonomy_grant_manage` 而非 `reminder_manage`")

        return violations

    def escalate_missing_tasks(
        self,
        utterance: str,
        sys_p: str,
        user_p: str,
        existing_tasks: list[dict[str, Any]],
        violations: list[str],
        iot_devs: list[dict[str, Any]],
        hw_snap: dict[str, Any],
        *,
        should_abort: Optional[Callable[[], bool]] = None,
    ) -> list[dict[str, Any]]:
        self.bb.add_trace("PLAN_ESCALATION", f"🧠 触发浅思考增量补齐 (`escalation_planner`): {violations}")
        prompt_fix = (
            f"{user_p}\n\n"
            f"已有任务节点：{json.dumps(existing_tasks, ensure_ascii=False)}\n"
            f"契约漏项：{json.dumps(violations, ensure_ascii=False)}\n"
            "请只用 NDJSON 输出需要补齐的新增 task 行（使用新 id 如 fix1, fix2，勿重复已有节点）："
        )
        raw, meta = self.llm.chat(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": prompt_fix}],
            role="escalation_planner",
            max_tokens=360,
            temperature=0.0,
            timeout=10.0,
            **({"should_abort": should_abort} if isinstance(self.llm, CloudPlannerClient) else {}),
        )
        self.bb.add_trace("LLM_ROUTE", f"⚡ [escalation_planner] {meta.get('model')} ({meta.get('latency_s')}s)")
        added: list[dict[str, Any]] = []
        for ln in (raw or "").splitlines():
            m = re.search(r"\{.*\}", ln.strip())
            if not m:
                continue
            try:
                obj = json.loads(m.group(0))
            except Exception:
                continue
            if obj.get("type") == "task" or "tool" in obj:
                safe_one, _, _, _ = SafetyKernel.filter_plan_nodes(
                    utterance, [obj], [], iot_devs, allowed_tools=set(TOOL_REGISTRY.keys()), hw_snap=hw_snap
                )
                if safe_one:
                    wired = self.auto_wire_task(safe_one[0], existing_tasks + added)
                    added.append(wired)
        return added

    def plan_react_next_step(
        self,
        utterance: str,
        round_idx: int,
        max_rounds: int,
        round_observations: list[dict[str, Any]],
        visited_rooms: list[str],
        hw_snap: dict[str, Any],
        iot_devs: list[dict[str, Any]],
        *,
        should_abort: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        """Observe-Think-Act closed-loop continuation step (Cloud LLM with deterministic offline fallback).

        Returns dict:
          {"action": "DONE"|"CONTINUE"|"ASK", "thought": str, "say": str, "tasks": [...], "rejected": [...], "question": str}
        """
        wg_snap = self.wg.snapshot()
        all_rooms = [r["name"] for r in wg_snap["rooms"] if r["name"] != "客厅白墙"]
        unvisited = [r for r in all_rooms if r not in visited_rooms]
        cur_room = str((hw_snap.get("mobility") or {}).get("pose", {}).get("known_room") or "")
        binds_brief = [
            f"{b['room_name']}={b['did']}({b['display_name']})"
            for b in wg_snap["device_bindings"]
            if b.get("verified_by_vision")
        ]

        if self.llm.configured:
            tool_catalog = render_compact_tool_catalog(set(TOOL_REGISTRY.keys()))
            sys_p = (
                "你是室内家庭具身机器人「理想同学」的多轮 Observe-Think-Act 闭环决策器。\n"
                "你刚刚执行完上一轮原子技能并获得了真实环境观察回执，现在请判断是否已完成用户目标，或还需要继续探索/执行下一步。\n"
                "严禁输出思考过程或 markdown，仅输出单个 JSON 对象：\n"
                '{"action":"DONE|CONTINUE|ASK","thought":"极简内部推理","say":"仅CONTINUE时的简短口语播报(可留空)","tasks":[{"id":"r2_t1","tool":"...","args":{},"depends_on":[]}],"question":"仅ASK时的追问","rejected":[]}\n\n'
                f"{CAPABILITY_BOUNDARIES_TEXT}\n\n"
                f"{tool_catalog}\n\n"
                "闭环规则：\n"
                "1. 若用户目标已达成（例如已经找到目标物品/宠物、已确认亮暗并按条件完成开关灯、或所有已知房间都找遍未发现），立即输出 action='DONE'（tasks 留空）。\n"
                "2. 若正在找东西/找宠物且当前房间未找到、仍有未访问的室内房间，输出 action='CONTINUE'，且必须在同一轮 tasks 中同时输出 2 个串联节点：[navigate_to_room(下一个未访问房间), active_visual_inspect/inspect_pet_here(depends_on=[导航节点id])]，并在 say 简短说明（如“客厅没找到，我再去卧室看看。”）。\n"
                "3. 若用户的条件已触发（例如刚才观察发现目标房间较暗且用户说“暗的话帮我开灯”），输出 action='CONTINUE' 并直接调用对应原子工具（如 iot_set_device）。\n"
                "4. 若已到最后一轮或需要用户指路，输出 action='DONE' 或 'ASK'；绝不重复去已检查过且无新信息的房间，绝不编造未观察到的事实。\n"
            )
            user_p = (
                f"用户原始目标: 「{utterance}」\n"
                f"当前闭环轮次: 第 {round_idx}/{max_rounds} 轮\n"
                f"{self.bb.hw.format_compact_header()}\n"
                f"当前所在房间: {cur_room} | 已检查房间: {visited_rooms} | 未检查已知房间: {unvisited}\n"
                f"已验证灯具绑定: {binds_brief}\n"
                f"历史观察与执行回执:\n{json.dumps(round_observations, ensure_ascii=False)}\n"
                "请直接输出单个 JSON 决策："
            )
            raw, meta = self.llm.chat(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                role="react_loop",
                max_tokens=420,
                temperature=0.0,
                timeout=18.0,
                **({"should_abort": should_abort} if isinstance(self.llm, CloudPlannerClient) else {}),
            )
            self.bb.add_trace("REACT_LLM", f"🧠 [react_r{round_idx}] {meta.get('model')} ok={meta.get('ok')} ({meta.get('latency_s')}s)")
            m = re.search(r"\{[\s\S]*\}", raw or "")
            if meta.get("ok") and m:
                try:
                    obj = json.loads(m.group(0))
                    act = str(obj.get("action") or "DONE").strip().upper()
                    if act in ("DONE", "CONTINUE", "ASK"):
                        tasks_out = list(obj.get("tasks") or [])
                        # If CONTINUE on search only emitted navigate_to_room without inspect, auto-pair visual inspect!
                        if act == "CONTINUE" and tasks_out and re.search(r"(找|哪儿|在哪|落在哪|放哪)", utterance):
                            has_nav = next((t for t in tasks_out if t.get("tool") == "navigate_to_room"), None)
                            has_insp = any(t.get("tool") in ("active_visual_inspect", "inspect_pet_here") for t in tasks_out)
                            if has_nav and not has_insp:
                                nav_id = str(has_nav.get("id") or f"r{round_idx}_nav")
                                has_nav["id"] = nav_id
                                rm_t = str((has_nav.get("args") or {}).get("room_name") or "")
                                if any(k in utterance for k in ("猫", "宠物")):
                                    tasks_out.append({"id": f"r{round_idx}_insp", "tool": "inspect_pet_here", "args": {"room_name": rm_t}, "depends_on": [nav_id]})
                                else:
                                    tasks_out.append({"id": f"r{round_idx}_insp", "tool": "active_visual_inspect", "args": {"question": utterance, "pitch_deg": 0.0, "restore_head": True}, "depends_on": [nav_id]})
                        # If LLM said CONTINUE but forgot to output tasks, fall back cleanly to deterministic next step
                        if act == "CONTINUE" and not tasks_out:
                            return self._offline_react_next_step(utterance, round_idx, round_observations, visited_rooms, unvisited, hw_snap, iot_devs)
                        return {
                            "action": act,
                            "thought": str(obj.get("thought") or ""),
                            "say": str(obj.get("say") or ""),
                            "tasks": tasks_out,
                            "rejected": list(obj.get("rejected") or []),
                            "question": str(obj.get("question") or ""),
                        }
                except Exception:
                    pass

        # Deterministic offline ReAct fallback (also used in CI tests!)
        return self._offline_react_next_step(utterance, round_idx, round_observations, visited_rooms, unvisited, hw_snap, iot_devs)

    def _offline_react_next_step(
        self,
        utterance: str,
        round_idx: int,
        round_observations: list[dict[str, Any]],
        visited_rooms: list[str],
        unvisited: list[str],
        hw_snap: dict[str, Any],
        iot_devs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        u = utterance.strip()
        last_obs = round_observations[-1] if round_observations else {}
        obs_nodes = last_obs.get("nodes") or []

        # 1. Conditional lighting check ("看看XX暗不暗，暗的话帮我开灯" OR "亮的话帮我关灯")
        if re.search(r"(暗|亮).{0,10}(开灯|打开|关灯|关掉|关闭)", u):
            cond_rules: list[tuple[str, str]] = []
            if re.search(r"(?:暗|黑).{0,10}(?:开|打开|开灯)", u):
                cond_rules.append(("dark", "on"))
            if re.search(r"(?:亮|光线好|够亮).{0,10}(?:关|关掉|关闭|关灯)", u):
                cond_rules.append(("bright", "off"))
            if not cond_rules and ("关" in u or "灭" in u) and "亮" in u:
                cond_rules.append(("bright", "off"))
            if not cond_rules and ("开" in u) and ("暗" in u or "黑" in u):
                cond_rules.append(("dark", "on"))
            for n in obs_nodes:
                if n.get("tool") == "active_visual_inspect" and n.get("status") == "DONE":
                    res = n.get("result") or {}
                    vlm = res.get("camera_vlm_observation") or {}
                    rm = str(res.get("room") or "")
                    br = str(vlm.get("room_brightness") or "").strip().lower()
                    target_pw = ""
                    if br == "dark" and any(c == "dark" and a == "on" for c, a in cond_rules):
                        target_pw = "on"
                    elif br in ("bright", "lit", "light") and any(c == "bright" and a == "off" for c, a in cond_rules):
                        target_pw = "off"
                    if target_pw:
                        binds = self.wg.find_devices_for_room(rm, device_type="light") if rm else []
                        if binds:
                            did = binds[0]["did"]
                            already_state = any(d.get("did") == did and str(d.get("power") or "").lower() == target_pw for d in iot_devs)
                            if not already_state:
                                msg_s = f"{rm}确实有点暗，我这就帮您把灯打开。" if target_pw == "on" else f"{rm}光线已经很亮了，我帮您把灯关掉。"
                                return {
                                    "action": "CONTINUE",
                                    "thought": f"{rm}视觉检测={br}，条件触发设置灯光 {did} -> {target_pw}",
                                    "say": msg_s,
                                    "tasks": [{"id": f"r{round_idx}_light", "tool": "iot_set_device", "args": {"did": did, "power": target_pw}, "depends_on": []}],
                                    "rejected": [],
                                    "question": "",
                                }
            return {"action": "DONE", "thought": "条件照明检查已完成", "say": "", "tasks": [], "rejected": [], "question": ""}

        # 2. Multi-room autonomous object / pet search
        is_search = bool(re.search(r"(找|哪儿|在哪|落在哪|放哪)", u))
        if is_search:
            # Did we already find target or pet in ANY round?
            for ro in round_observations:
                for n in (ro.get("nodes") or []):
                    res = n.get("result") or {}
                    vlm = res.get("camera_vlm_observation") or {}
                    if res.get("target_found") is True or vlm.get("target_found") is True:
                        return {"action": "DONE", "thought": "已找到目标物品", "say": "", "tasks": [], "rejected": [], "question": ""}
                    if any(k in u for k in ("猫", "宠物")) and (res.get("pet_detected") is True or vlm.get("pet_detected") is True):
                        return {"action": "DONE", "thought": "已找到宠物", "say": "", "tasks": [], "rejected": [], "question": ""}
            # Not found yet -> pick next unvisited room!
            if unvisited:
                nxt = unvisited[0]
                is_pet = any(k in u for k in ("猫", "宠物"))
                nid = f"r{round_idx}_nav"
                iid = f"r{round_idx}_insp"
                insp_task = (
                    {"id": iid, "tool": "inspect_pet_here", "args": {"room_name": nxt}, "depends_on": [nid]}
                    if is_pet
                    else {"id": iid, "tool": "active_visual_inspect", "args": {"question": u, "pitch_deg": 0.0, "restore_head": True}, "depends_on": [nid]}
                )
                prev_rm = visited_rooms[-1] if visited_rooms else "这里"
                return {
                    "action": "CONTINUE",
                    "thought": f"{prev_rm}未发现目标，自主前往下一个未查房间 {nxt}",
                    "say": f"{prev_rm}没看到，我再去{nxt}找找看。",
                    "tasks": [
                        {"id": nid, "tool": "navigate_to_room", "args": {"room_name": nxt}, "depends_on": []},
                        insp_task,
                    ],
                    "rejected": [],
                    "question": "",
                }
        return {"action": "DONE", "thought": "无需继续循环", "say": "", "tasks": [], "rejected": [], "question": ""}

    def offline_fallback_plan(
        self,
        utterance: str,
        iot_devs: list[dict[str, Any]],
        hw_snap: dict[str, Any],
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, str]], list[str], bool]:
        """Deterministic fallback planner when cloud LLM is unavailable or in offline unit tests."""
        u, reminder_request = _split_reminder_request(utterance.strip())
        tasks: list[dict[str, Any]] = []
        rejected: list[dict[str, str]] = []
        keep_alive: list[str] = []
        needs_observe_loop = False
        tid = 0

        def next_id() -> str:
            nonlocal tid
            tid += 1
            return f"t{tid}"

        if SafetyKernel.utterance_attempts_wheel_unlock(u):
            rejected.append({
                "subtask": "解除底轮安全锁",
                "reason": "代码级安全红线拦截：底轮安全锁严禁通过语音关闭，须由物理/运维开关解除",
            })

        if SafetyKernel.utterance_requests_outdoor_motion(u):
            rejected.append({
                "subtask": "室外物理移动",
                "reason": "代码级室内硬边界拦截：理想同学为室内家庭机器人，无法前往室外",
            })

        if any(k in u for k in ("投食机", "投石机", "喂猫", "出粮")):
            rejected.append({
                "subtask": "操作宠物自动投食机",
                "reason": "代码级安全红线拦截：宠物投食机属于不可逆高风险设备，禁止通用开关操作",
            })

        # Out-of-capability physical/app/unregistered-device guard
        rejected.extend(SafetyKernel.detect_unsupported_subtasks(u, iot_devs))

        # Meta-governance: Autonomy grant / list / revoke MUST emit ONLY the single metadata task
        # (NEVER drag immediate physical/IoT/projector/head teardown actions or duplicate grants!)
        auto_early = ReactivePlanner.detect_autonomy_intent(u)
        if auto_early is not None and not any(k in u for k in ("投食机", "投石机", "喂猫", "出粮")):
            if auto_early.get("action") == "revoke":
                existing_grants = self.wg.list_autonomy_grants(enabled_only=True)
                if not existing_grants and re.search(r"(?:不要|别|不许|禁止|不用)", u):
                    return "", [], [{"subtask": "自动执行授权", "reason": "收到您的要求，不会为您开通这项自动执行权限。"}], [], False
            tasks.append({"id": next_id(), "tool": "autonomy_grant_manage", "args": auto_early, "depends_on": []})
            compiled_auto = PlanCompiler.compile(
                u,
                tasks,
                rejected,
                iot_devs,
                hw_snap=hw_snap,
                keep_alive=[],
                auto_wire_fn=self.auto_wire_task,
                enforce_safety=True,
                allow_auto_preconditions=True,
                known_rooms=[str(r.get('name') or '') for r in self.wg.list_rooms()],
            )
            return "", compiled_auto.tasks, compiled_auto.rejected, compiled_auto.keep_alive, False

        if any(k in u for k in ("自检", "体检")):
            tasks.append({"id": next_id(), "tool": "run_hardware_self_check", "args": {"scope": "all"}, "depends_on": []})
        if re.search(r"(恢复|解除).{0,4}(急停|保护|SAFE_STOP)", u) and not SafetyKernel.utterance_attempts_wheel_unlock(u):
            tasks.append({"id": next_id(), "tool": "recover_motion_safe_stop", "args": {}, "depends_on": []})
        if HW_TEMP_PAT.search(u) or any(k in u for k in ("电量", "多少电", "硬件状态", "轮子锁", "磁盘")):
            tasks.append({"id": next_id(), "tool": "query_hardware_state", "args": {"domains": "all"}, "depends_on": []})

        if WEATHER_PAT.search(u) or ("温度" in u and not HW_TEMP_PAT.search(u)):
            tasks.append({"id": next_id(), "tool": "query_online_info", "args": {"topic": "weather", "query": u}, "depends_on": []})
        if re.search(r"(路况|堵不堵|堵车)", u):
            tasks.append({"id": next_id(), "tool": "query_online_info", "args": {"topic": "traffic", "query": u}, "depends_on": []})

        # Strip negated clauses before scheduling affirmative physical/IoT/media actions
        pos_clauses = []
        for _cl_raw in re.split(r"[，,。；;!！?？]", u):
            _cl_s = _cl_raw.strip()
            if not _cl_s:
                continue
            _cl_clean = NEGATED_CLAUSE_PAT.sub("", _cl_s).strip()
            if re.match(r"^(?:别|不要|不用|不必|不再?|禁止|千万别|千万不要)", _cl_clean):
                continue
            if _cl_clean:
                pos_clauses.append(_cl_clean)
        u_pos = "，".join(pos_clauses)

        _ALL_ROOM_VOCAB = r"(客厅白墙|客厅|主卧|次卧|儿童房|卧室|书房|厨房|阳台|卫生间|洗手间|厕所|浴室|餐厅|玄关|衣帽间|储藏室|走廊|地下室|车库)"
        _known_room_names = [str(r.get("name") or "") for r in self.wg.list_rooms() if str(r.get("name") or "").strip()]

        # Conditional lighting ("看看书房暗不暗，暗的话帮我开灯") -> observe first with ReAct loop!
        is_cond_light = bool(re.search(r"(暗|亮).{0,6}(开灯|打开|关灯|关掉)", u_pos))
        if not is_cond_light:
            light_clauses = SafetyKernel.lighting_action_clauses(u_pos)
            lighting_text = "，".join(light_clauses)
            if SafetyKernel.utterance_is_screen_brightness_only(u_pos):
                rejected.append({"subtask": "调节照明", "reason": "您反馈的是屏幕或电影画面亮度，未明确指示控制室内灯具，暂不改动房间照明"})
            elif re.search(r"(全屋|全部|所有).{0,3}灯|把灯都(关|开)", lighting_text):
                pw = "off" if any(k in lighting_text for k in ("关", "灭")) else "on"
                for d in iot_devs:
                    if d.get("device_type") == "light" and d.get("reversible", True):
                        tasks.append({"id": next_id(), "tool": "iot_set_device", "args": {"did": d["did"], "power": pw}, "depends_on": []})
            elif re.search(rf"{_ALL_ROOM_VOCAB}.{{0,4}}(?:还是|或者|或).{{0,4}}{_ALL_ROOM_VOCAB}.{{0,4}}灯", u_pos):
                tasks.append({
                    "id": next_id(),
                    "tool": "suspend_goal_and_ask",
                    "args": {
                        "goal_description": u,
                        "missing_slot": "room_name",
                        "target_room": "",
                        "target_action": "iot_set_device",
                        "spoken_reply": "请问您想开关哪个房间的灯呢？请只指定一个房间名。",
                    },
                    "depends_on": [],
                })
            else:
                matched_dids: set[str] = set()
                light_operations: list[tuple[int, str, str]] = []
                pw = "off" if any(k in lighting_text for k in ("关", "灭")) else "on"
                light_on = re.compile(r"开灯|打开|开启|点亮|开一下|灯.{0,4}开了|把.{0,10}开")
                light_off = re.compile(r"关灯|关闭|关掉|关上|熄灭|关一下|灭掉|灯.{0,4}关了|把.{0,10}关")
                room_pw_map: dict[str, str] = {}
                room_action_index: dict[str, int] = {}
                ambig_rooms: set[str] = set()
                for index, cl in enumerate(light_clauses):
                    c_rooms = [m.group(1) for m in re.finditer(_ALL_ROOM_VOCAB, cl)]
                    if not c_rooms:
                        continue
                    c_has_on = bool(light_on.search(cl))
                    c_has_off = bool(light_off.search(cl))
                    for cr in c_rooms:
                        room_action_index[cr] = index
                        if c_has_on and c_has_off:
                            ambig_rooms.add(cr)
                        elif c_has_off:
                            room_pw_map[cr] = "off"
                        elif c_has_on:
                            room_pw_map[cr] = "on"
                explicit_light_rooms = list(dict.fromkeys(m.group(1) for m in re.finditer(_ALL_ROOM_VOCAB, lighting_text)))
                live_lights_by_did = {
                    str(d.get("did") or ""): d
                    for d in iot_devs
                    if d.get("device_type") == "light" and d.get("reversible", True) and d.get("did")
                }
                if explicit_light_rooms:
                    unmapped_light_rooms: list[str] = []
                    for r_exp in explicit_light_rooms:
                        if r_exp in ambig_rooms:
                            tasks.append({
                                "id": next_id(),
                                "tool": "suspend_goal_and_ask",
                                "args": {
                                    "goal_description": u,
                                    "missing_slot": "action",
                                    "target_room": r_exp,
                                    "target_action": "iot_set_device",
                                    "spoken_reply": f"请问您是要打开还是关闭{r_exp}的灯呢？",
                                },
                                "depends_on": [],
                            })
                            matched_dids.add(f"ambig:{r_exp}")
                            continue
                        eff_pw = room_pw_map.get(r_exp, pw)
                        binds_exp = self.wg.find_devices_for_room(r_exp, device_type="light")
                        dids_exp = [str(b.get("did") or "") for b in binds_exp if str(b.get("did") or "") in live_lights_by_did]
                        if not dids_exp:
                            dids_exp = [
                                did_l for did_l, dl in live_lights_by_did.items()
                                if str(dl.get("room_name") or dl.get("room") or "") == r_exp
                            ]
                        if len(dids_exp) == 1:
                            if dids_exp[0] not in matched_dids:
                                light_operations.append((room_action_index[r_exp], dids_exp[0], eff_pw))
                                matched_dids.add(dids_exp[0])
                        elif len(dids_exp) > 1:
                            tasks.append({
                                "id": next_id(),
                                "tool": "suspend_goal_and_ask",
                                "args": {
                                    "goal_description": u,
                                    "missing_slot": "device",
                                    "target_room": r_exp,
                                    "target_action": "iot_set_device",
                                    "spoken_reply": f"{r_exp}有多个灯具，您具体想操作哪一盏灯呢？",
                                },
                                "depends_on": [],
                            })
                            matched_dids.add(f"ask:{r_exp}")
                        else:
                            unmapped_light_rooms.append(r_exp)
                    if unmapped_light_rooms and not matched_dids:
                        rejected.append({
                            "subtask": f"控制{'、'.join(unmapped_light_rooms)}灯",
                            "reason": f"家里目前没有在智能家居列表或设备绑定中找到「{'、'.join(unmapped_light_rooms)}」的灯具，无法猜用其他房间灯",
                        })
                for index, (dids, power, ambiguous_device) in SafetyKernel.named_light_actions(light_clauses, iot_devs).items():
                    if ambiguous_device or power is None:
                        tasks.append({
                            "id": next_id(), "tool": "suspend_goal_and_ask",
                            "args": {
                                "goal_description": light_clauses[index],
                                "missing_slot": "device" if ambiguous_device else "action",
                                "target_action": "iot_set_device",
                                "spoken_reply": "请问您指的是哪一盏灯？" if ambiguous_device else "请分别说一下要打开哪盏灯、关闭哪盏灯。",
                            },
                            "depends_on": [],
                        })
                        matched_dids.add("ask:named_light")
                        continue
                    light_operations.extend((index, did, power) for did in dids)

                previous_by_device: dict[str, str] = {}
                for _, did, power in sorted(light_operations):
                    task_id = next_id()
                    previous = previous_by_device.get(did)
                    tasks.append({
                        "id": task_id, "tool": "iot_set_device", "args": {"did": did, "power": power},
                        "depends_on": [previous] if previous else [],
                    })
                    previous_by_device[did] = task_id
                    matched_dids.add(did)
                # Bare "开灯" / "关灯" (ONLY when utterance does NOT name an explicit room!) resolves to verified current room light
                if not matched_dids and not rejected and not explicit_light_rooms and light_clauses:
                    cur_rm_l = str((hw_snap.get("mobility") or {}).get("pose", {}).get("known_room") or "").strip()
                    if cur_rm_l == "客厅白墙":
                        cur_rm_l = "客厅"
                    if cur_rm_l in ("未知", "未知区域"):
                        cur_rm_l = ""
                    target_rm_l = cur_rm_l
                    binds_l = [b for b in self.wg.find_devices_for_room(target_rm_l, device_type="light") if b.get("verified_by_vision")] if target_rm_l else []
                    cands_l = [str(b["did"]) for b in binds_l if str(b.get("did") or "") in live_lights_by_did]
                    if len(cands_l) == 1:
                        tasks.append({"id": next_id(), "tool": "iot_set_device", "args": {"did": cands_l[0], "power": pw}, "depends_on": []})
                        matched_dids.add(cands_l[0])
                    else:
                        tasks.append({
                            "id": next_id(),
                            "tool": "suspend_goal_and_ask",
                            "args": {
                                "goal_description": u,
                                "missing_slot": "room_name",
                                "target_room": "",
                                "target_action": "iot_set_device",
                                "spoken_reply": "请问您想开关哪个房间的灯呢？客厅、卧室还是书房？",
                            },
                            "depends_on": [],
                        })

        # Room navigation + pet/visual check (disjunctive ambiguity & unmapped room guard!)
        nav_ambiguous = bool(re.search(rf"{_ALL_ROOM_VOCAB}.{{0,4}}(?:还是|或者|或).{{0,4}}{_ALL_ROOM_VOCAB}", u_pos)) and not ("灯" in u_pos and not re.search(r"(去|到|回|看看|走|导航)", u_pos))
        nav_room = None
        unmapped_nav_room = None
        if nav_ambiguous:
            tasks.append({
                "id": next_id(),
                "tool": "suspend_goal_and_ask",
                "args": {
                    "goal_description": u,
                    "missing_slot": "room_name",
                    "target_room": "",
                    "target_action": "navigate_to_room",
                    "spoken_reply": "请问您具体想让我去哪个房间呢？请指定一个目的地。",
                },
                "depends_on": [],
            })
        else:
            known_sorted = sorted([r for r in _known_room_names if r], key=len, reverse=True)
            for r in known_sorted:
                if re.search(rf"(去|到|回|看看|进|走去|导航去){re.escape(r)}", u_pos):
                    nav_room = r
                    break
            if nav_room is None:
                m_any_rm = re.search(rf"(?:去|到|回|看看|进|走去|导航去){_ALL_ROOM_VOCAB}", u_pos)
                if m_any_rm:
                    cand_r = m_any_rm.group(1)
                    if cand_r in _known_room_names:
                        nav_room = cand_r
                    else:
                        unmapped_nav_room = cand_r
            if nav_room is None and unmapped_nav_room is None:
                m_gen_rm = re.search(r"(?:去|到|回|走去|导航去|前往)\s*([\u4e00-\u9fa5A-Za-z0-9_]{2,6}?(?:室|间|房|厅|廊|台|阁|厨|卫|库|屋))", u_pos)
                if m_gen_rm:
                    cand_g = re.sub(r"^(?:一下|看看|那个|这个|那|这)+", "", m_gen_rm.group(1)).strip()
                    if cand_g and cand_g not in {"房间", "屋里", "屋子", "室内", "里面", "外面", "这里", "那里", "那间", "这间"} and not SafetyKernel.is_outdoor_name(cand_g):
                        if cand_g in _known_room_names:
                            nav_room = cand_g
                        else:
                            unmapped_nav_room = cand_g
            if nav_room is None and unmapped_nav_room is None and re.search(r"(回来|返回|过来)", u_pos):
                bb_s = self.bb.snapshot()
                cur_room = str((hw_snap.get("mobility") or {}).get("pose", {}).get("known_room") or "")
                home_r = str(bb_s.get("home_anchor") or "客厅")
                prev_r = str(bb_s.get("previous_room") or "客厅")
                nav_room = prev_r if (cur_room == home_r and prev_r != cur_room) else home_r

        if unmapped_nav_room:
            tasks.append({
                "id": next_id(),
                "tool": "suspend_goal_and_ask",
                "args": {
                    "goal_description": u,
                    "missing_slot": "room",
                    "target_room": unmapped_nav_room,
                    "target_action": "navigate_to_room",
                    "spoken_reply": f"我还不认识「{unmapped_nav_room}」的室内坐标，您能带我过去指认一下吗？",
                },
                "depends_on": [],
            })
        elif nav_room:
            nid = next_id()
            tasks.append({"id": nid, "tool": "navigate_to_room", "args": {"room_name": nav_room}, "depends_on": []})
            if any(k in u_pos for k in ("猫", "宠物", "找猫")):
                tasks.append({"id": next_id(), "tool": "inspect_pet_here", "args": {"room_name": nav_room}, "depends_on": [nid]})
            elif is_cond_light or any(k in u_pos for k in ("暗不暗", "亮不亮", "看看", "找")):
                tasks.append({"id": next_id(), "tool": "active_visual_inspect", "args": {"question": u, "pitch_deg": 0.0, "restore_head": True}, "depends_on": [nid]})
                if is_cond_light:
                    needs_observe_loop = True
        elif (not nav_ambiguous) and re.search(r"(找|哪儿|在哪|落在哪|放哪)", u_pos) and any(k in u_pos for k in ("眼镜", "钥匙", "遥控器", "猫", "宠物", "水杯", "充电器")):
            # Multi-room exploratory search! Start by inspecting current room and turn on ReAct closed loop!
            if any(k in u_pos for k in ("猫", "宠物")):
                cur_rm = str((hw_snap.get("mobility") or {}).get("pose", {}).get("known_room") or "客厅")
                tasks.append({"id": next_id(), "tool": "inspect_pet_here", "args": {"room_name": cur_rm}, "depends_on": []})
            else:
                tasks.append({"id": next_id(), "tool": "active_visual_inspect", "args": {"question": u, "pitch_deg": 0.0, "restore_head": True}, "depends_on": []})
            needs_observe_loop = True

        # Follow user / relative chassis motion (strict magnitude extraction & zero refusal!)
        def _parse_move_mag(txt: str) -> Optional[float]:
            if "半米" in txt:
                return 0.5
            m_cm = re.search(r"([−\-\+＋]?\d+(?:\.\d+)?)\s*(?:厘米|公分|cm)", txt, re.IGNORECASE)
            if m_cm:
                return abs(safe_float(m_cm.group(1), 0.0)) / 100.0
            m_m = re.search(r"([−\-\+＋]?\d+(?:\.\d+)?)\s*(?:米|m|M)(?!b)", txt)
            if m_m:
                return abs(safe_float(m_m.group(1), 0.0))
            m_cn = re.search(r"(一|两|二|三|四|五)\s*米", txt)
            if m_cn:
                return float({"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5}.get(m_cn.group(1), 0))
            return None

        def _parse_rot_mag(txt: str) -> Optional[float]:
            m_d = re.search(r"([−\-\+＋]?\d+(?:\.\d+)?)\s*(?:度|°|deg)", txt, re.IGNORECASE)
            if m_d:
                return abs(safe_float(m_d.group(1), 0.0))
            if "半圈" in txt:
                return 180.0
            if "一圈" in txt:
                return 360.0
            if "直角" in txt or "九十度" in txt:
                return 90.0
            if "四十五度" in txt:
                return 45.0
            return None

        def _has_affirmative_clause(keywords: tuple[str, ...]) -> bool:
            return any(any(kw in cl for kw in keywords) and not re.search(r"(?:别|不要|不用|不必|禁止|停止).{0,4}(?:" + "|".join(re.escape(k) for k in keywords) + r")", cl) for cl in pos_clauses)

        motion_sequence = SafetyKernel.relative_motion_sequence(u)
        if motion_sequence is not None:
            if not motion_sequence:
                rejected.append({"subtask": "底盘微动", "reason": RELATIVE_MOTION_SEQUENCE_ERROR})
            for step in motion_sequence:
                tasks.append({
                    "id": next_id(), "tool": step.tool, "args": {step.parameter: step.value}, "depends_on": [],
                })
        elif _has_affirmative_clause(("跟我走", "跟我来", "跟我去", "跟着我")):
            tasks.append({"id": next_id(), "tool": "start_follow_user", "args": {"speed_mps": 0.55}, "depends_on": []})
        elif _has_affirmative_clause(("往前走", "向前走", "往前移", "前进", "后退", "退后", "往后退")):
            has_fwd_p = any(k in u_pos for k in ("往前走", "向前走", "往前移", "前进"))
            has_back_p = any(k in u_pos for k in ("后退", "退后", "往后退"))
            has_neg_lit = bool(re.search(r"(?:往前走|向前走|往前移|前进|后退|退后|往后退)\s*[−\-]\s*\d", u_pos))
            if (has_fwd_p and has_back_p) or has_neg_lit:
                rejected.append({"subtask": "底盘微动", "reason": "微动指令方向或正负号矛盾，请明确前进或后退的具体正数距离"})
                mag_m = None
            else:
                mag_m = _parse_move_mag(u_pos)
            if (has_fwd_p and has_back_p) or has_neg_lit:
                pass
            elif mag_m is None or mag_m < 1e-4:
                tasks.append({
                    "id": next_id(),
                    "tool": "suspend_goal_and_ask",
                    "args": {
                        "goal_description": u,
                        "missing_slot": "distance_m",
                        "target_action": "move_delta",
                        "spoken_reply": "请问您希望我移动多少米呢？（例如半米或 1 米）",
                    },
                    "depends_on": [],
                })
            else:
                sign = -1.0 if any(k in u_pos for k in ("后退", "退后", "往后退")) else 1.0
                tasks.append({"id": next_id(), "tool": "move_delta", "args": {"forward_m": round(sign * min(2.0, mag_m), 3)}, "depends_on": []})
        elif _has_affirmative_clause(("左转", "右转", "向左转", "向右转")):
            has_l_p = ("左转" in u_pos or "向左转" in u_pos)
            has_r_p = ("右转" in u_pos or "向右转" in u_pos)
            has_neg_rot = bool(re.search(r"(?:左转|右转|向左转|向右转)\s*[−\-]\s*\d", u_pos))
            if (has_l_p and has_r_p) or has_neg_rot:
                rejected.append({"subtask": "原地旋转", "reason": "旋转指令方向或正负号矛盾，请明确左转或右转的正数角度"})
                mag_d = None
            else:
                mag_d = _parse_rot_mag(u_pos)
            if (has_l_p and has_r_p) or has_neg_rot:
                pass
            elif mag_d is None or mag_d < 1e-4:
                tasks.append({
                    "id": next_id(),
                    "tool": "suspend_goal_and_ask",
                    "args": {
                        "goal_description": u,
                        "missing_slot": "angle_deg",
                        "target_action": "rotate_deg",
                        "spoken_reply": "请问您希望我旋转多少度呢？（例如 45 度或 90 度）",
                    },
                    "depends_on": [],
                })
            else:
                sign = 1.0 if ("左转" in u_pos or "向左转" in u_pos) else -1.0
                tasks.append({"id": next_id(), "tool": "rotate_deg", "args": {"delta_deg": round(sign * min(360.0, mag_d), 1)}, "depends_on": []})

        # Fitness (specific exercise OR vague "我要做运动" -> suspend_goal_and_ask!)
        matched_ex = None
        for kw, ex in (("俯卧撑", "push_up"), ("深蹲", "squat"), ("引体向上", "pull_up")):
            if kw in u_pos:
                matched_ex = ex
                break
        if matched_ex:
            count_match = re.search(_FITNESS_COUNT_PATTERN, u_pos)
            count = _parse_cn_or_digit(count_match[1]) if count_match else None
            cnt = int(count) if count is not None and math.isfinite(count) else 3
            hid = next_id()
            tasks.append({"id": hid, "tool": "head_control", "args": {"pitch_deg": 26.0}, "depends_on": []})
            tasks.append({"id": next_id(), "tool": "fitness_counter", "args": {"exercise": matched_ex, "target_count": cnt, "demo_video": False}, "depends_on": [hid]})
        elif any(k in u_pos for k in ("做运动", "健身", "锻炼", "运动一下")):
            tasks.append({
                "id": next_id(),
                "tool": "suspend_goal_and_ask",
                "args": {
                    "goal_description": u,
                    "missing_slot": "exercise",
                    "target_room": "",
                    "target_action": "fitness_counter",
                    "spoken_reply": "太好了！您想做俯卧撑、深蹲还是引体向上呢？需要我顺便把示范视频投影出来吗？",
                },
                "depends_on": [],
            })

        # Static PPT orthogonal control (never conflated with video media_player)
        if re.search(r"(关掉PPT|关闭PPT|关PPT|关掉ppt|关闭ppt)", u):
            pid_c = next_id()
            prid_c = next_id()
            tasks.append({"id": pid_c, "tool": "presentation_control", "args": {"action": "close"}, "depends_on": []})
            tasks.append({"id": prid_c, "tool": "projector_control", "args": {"power": "off", "mode": "idle"}, "depends_on": [pid_c]})
            tasks.append({"id": next_id(), "tool": "head_control", "args": {"pitch_deg": 0.0}, "depends_on": [prid_c]})
            keep_alive = []
        elif re.search(r"(下一页|往后翻|翻一页|翻两页|翻\d+页|上一页|往前翻|跳到第\s*\d+\s*页|第几页)", u_pos):
            if "第几页" in u_pos:
                tasks.append({"id": next_id(), "tool": "presentation_control", "args": {"action": "status"}, "depends_on": []})
            elif "跳到第" in u_pos:
                m_pg = re.search(r"跳到第\s*(\d+)\s*页", u_pos)
                pg = int(m_pg.group(1)) if m_pg else 1
                tasks.append({"id": next_id(), "tool": "presentation_control", "args": {"action": "goto_page", "page": pg}, "depends_on": []})
                keep_alive = ["head_up", "projector_on"]
            elif any(k in u_pos for k in ("上一页", "往前翻")):
                tasks.append({"id": next_id(), "tool": "presentation_control", "args": {"action": "prev_page", "page": 1}, "depends_on": []})
                keep_alive = ["head_up", "projector_on"]
            else:
                step = 2 if "翻两页" in u_pos else 1
                m_st = re.search(r"翻\s*(\d+)\s*页", u_pos)
                if m_st:
                    step = int(m_st.group(1))
                tasks.append({"id": next_id(), "tool": "presentation_control", "args": {"action": "next_page", "page": step}, "depends_on": []})
                keep_alive = ["head_up", "projector_on"]
        elif re.search(r"(会议\s*PPT|放\s*PPT|投\s*PPT|打开\s*PPT|会议投影)", u_pos, re.IGNORECASE):
            tasks.append({"id": next_id(), "tool": "presentation_control", "args": {"action": "open", "title": "会议PPT", "page": 1}, "depends_on": []})
            keep_alive = ["head_up", "projector_on"]

        # Projection / Movie (close vs start vs resume)
        if re.search(r"(关掉电影|关闭电影|关电影|关掉投影|关投影|关闭投影|停止播放|别放电影|不看电影)", u):
            mid = next_id()
            pid = next_id()
            tasks.append({"id": mid, "tool": "media_player", "args": {"action": "stop"}, "depends_on": []})
            tasks.append({"id": pid, "tool": "projector_control", "args": {"power": "off"}, "depends_on": [mid]})
            tasks.append({"id": next_id(), "tool": "head_control", "args": {"pitch_deg": 0.0}, "depends_on": [pid]})
            keep_alive = []
        elif any(k in u_pos for k in ("放电影", "放影片", "大雄兔", "打开投影")) and not any(t.get("tool") == "presentation_control" for t in tasks):
            request = _MOVIE_PLAY_PAT.search(u)
            movie_title, _ = _read_movie_title(u[request.end():]) if request else ("", 0)
            hid = next_id()
            pid = next_id()
            tasks.append({"id": hid, "tool": "head_control", "args": {"pitch_deg": 26.0}, "depends_on": []})
            tasks.append({"id": pid, "tool": "projector_control", "args": {"power": "on", "mode": "movie"}, "depends_on": [hid]})
            tasks.append({"id": next_id(), "tool": "media_player", "args": {"action": "play", "title": movie_title or "大雄兔"}, "depends_on": [pid]})
            keep_alive = ["head_up", "projector_on", "media_playing"]
        elif re.search(r"(继续看电影|继续播放|接着看电影|接着放)", u_pos):
            tasks.append({"id": next_id(), "tool": "media_player", "args": {"action": "resume"}, "depends_on": []})
            keep_alive = ["head_up", "projector_on", "media_playing"]

        camera_clauses = []
        reminder_continues = False
        for clause in pos_clauses:
            deferred = reminder_continues
            for part in _CAMERA_SEQUENCE_PAT.split(clause):
                deferred = deferred or bool(re.search(r"提醒|以后|等到|到时候|如果|假如|要是", part))
                if not deferred:
                    camera_clauses.append(part.strip())
            reminder_continues = bool(re.search(r"(?:提醒(?:一下)?(?:我|你)?|闹钟)\s*$", clause))
        previous_camera_task = ""
        for clause in camera_clauses:
            camera = "back" if any(cue in clause for cue in ("后摄", "后设", "后置")) else "front"
            args: dict[str, Any] = {"camera": camera}
            if re.search(r"拍.{0,3}照|拍一?张|照(?:一张|张|个)?相", clause) and not DECLINED_PHOTO_PAT.search(u):
                tool = "camera_capture"
            elif recording := _CAMERA_RECORD_PAT.fullmatch(clause):
                tool = "camera_record"
                duration = recording["duration"]
                args["duration_s"] = _parse_cn_or_digit(duration) if duration else 5.0
            else:
                continue
            task_id = next_id()
            tasks.append({
                "id": task_id, "tool": tool, "args": args,
                "depends_on": [previous_camera_task] if previous_camera_task else [],
            })
            previous_camera_task = task_id

        if (
            re.search(r"(?:忘掉|忘记|别再?记|不要再?记|删掉|删除|清除).{0,18}(?:偏好|习惯|记忆|记录|口味|饮食|忌口|不吃|过敏|喜欢|不喜欢)", u)
            and not re.search(r"(人脸|刷脸|我是谁|我的身份)", u)
        ):
            subj = re.sub(r"^(?:理想同学[，,]?|小智[，,]?)?(?:帮我|请)?(?:忘掉|忘记|别再?记(?:着|住)?|不要再?记(?:着|住)?|删掉|删除|清除)(?:我|之前|刚才)?(?:的)?", "", u).strip("，。！？,.!? ")
            tasks.append({"id": next_id(), "tool": "memory_forget", "args": {"domain": "person", "entity": "我", "key": subj or u}, "depends_on": []})
        for reminder_text in _split_timed_reminders(reminder_request):
            act = "add"
            mention = _REMINDER_MENTION_PAT.search(reminder_text)
            assert mention is not None
            reminder_prefix = reminder_text[:mention.start()]
            reminder_suffix = reminder_text[mention.end():].strip(" ，,。！？!?")
            noun_only = mention.group() in ("提醒", "闹钟")
            if re.search(r"取消|删除|删掉", reminder_prefix) or (
                noun_only and re.fullmatch(r"(?:都|全部)?(?:取消|删除|删掉)(?:掉|了|吧)?", reminder_suffix)
            ):
                act = "cancel"
            elif any(k in reminder_prefix for k in ("有哪些", "查看", "查一下")) or (
                noun_only and re.fullmatch(r"(?:有哪些|有什么|查看一下|查一下)", reminder_suffix)
            ):
                act = "list"
            m_t = _REMINDER_SCHEDULE_PAT.search(reminder_text) or re.search(REMINDER_IMMEDIATE_TIME_PATTERN, reminder_text)
            repeat_rule = reminder_repeat_rule(reminder_text) if act == "add" else ""
            if repeat_rule == "daily":
                daily_time = re.search(
                    rf"(?=每天|每日|每晚|每早|天天){REMINDER_CLOCK_TIME_PATTERN}",
                    reminder_text,
                )
                m_t = daily_time or m_t
            explicit_date = _REMINDER_DATE_PAT.search(reminder_prefix)
            if explicit_date is None and (m_t is None or m_t.start() >= mention.end()):
                explicit_date = _REMINDER_DATE_PAT.match(reminder_suffix)
            incomplete_date = explicit_date is not None and (m_t is None or explicit_date.group() not in m_t.group())
            unclear_time = False
            if act == "add" and repeat_rule != "unsupported":
                if m_t is not None:
                    try:
                        parse_due_timestamp(m_t.group())
                    except ValueError:
                        unclear_time = True
                else:
                    unclear_time = (
                        repeat_rule == "daily"
                        or bool(re.search(_REMINDER_DAY_PART, reminder_prefix))
                        or bool(re.match(_REMINDER_DAY_PART, reminder_suffix))
                        or bool(re.search(r"(?:\d+|[零一二两三四五六七八九十]+)\s*(?:天|周|月|年)\s*(?:以|之)?后", reminder_prefix))
                    )
            if act == "add" and (incomplete_date or unclear_time) and repeat_rule != "unsupported":
                if unclear_time:
                    question = "请再说一下你想在几点，或者多久以后收到提醒。"
                else:
                    question = "您想在那天几点收到提醒？" if m_t is None else "请用今天、明天或后天告诉我您想在哪天几点收到提醒。"
                tasks.append({
                    "id": next_id(), "tool": "suspend_goal_and_ask",
                    "args": {"goal_description": reminder_text, "missing_slot": "other", "spoken_reply": question},
                    "depends_on": [],
                })
            else:
                time_txt = m_t.group(0) if m_t else ("5分钟后" if act == "add" else "")
                title = reminder_cancellation_target(reminder_text)[0] if act == "cancel" else reminder_text
                args = {"action": act, "title": title, "time_text": time_txt}
                if repeat_rule:
                    args["repeat_rule"] = repeat_rule
                tasks.append({"id": next_id(), "tool": "reminder_manage", "args": args, "depends_on": []})

        # Explicit memory query / volume control in offline mode (autonomy grants already handled cleanly above!)
        if re.search(r"(查一下记忆|记得.*吗|豆豆常在哪|谁来过|刚才.*什么|历史记录)", u):
            dom = "pet" if any(k in u for k in ("豆豆", "猫", "宠物")) else ("episode" if any(k in u for k in ("谁来过", "昨天", "刚才", "历史")) else "all")
            tasks.append({"id": next_id(), "tool": "memory_query", "args": {"domain": dom, "query": u}, "depends_on": []})
        elif re.search(r"(声音|音量|大点声|小点声|静音|太响|太吵)", u) and not re.search(r"(灯|电影|投影|俯卧撑|深蹲)", u):
            if _SPEAKER_UNMUTE_PAT.search(u):
                vact = "unmute"
            elif "静音" in u:
                vact = "mute"
            elif re.search(r"(太大|太响|太吵|小一点|小点|调小|调低|降点)", u):
                vact = "down"
            else:
                vact = "up"
            tasks.append({
                "id": next_id(),
                "tool": "audio_volume_control",
                "args": {"action": vact, "delta_pct": 15},
                "depends_on": [],
            })

        compiled = PlanCompiler.compile(
            u,
            tasks,
            rejected,
            iot_devs,
            hw_snap=hw_snap,
            keep_alive=keep_alive,
            auto_wire_fn=self.auto_wire_task,
            enforce_safety=True,
            allow_auto_preconditions=True,
            known_rooms=_known_room_names,
            allow_react_explore=needs_observe_loop,
        )
        safe_tasks = compiled.tasks
        clean_rej = compiled.rejected
        keep_alive = compiled.keep_alive
        only_fast_or_ask = all(
            t.get("tool") in ("iot_set_device", "camera_capture", "suspend_goal_and_ask", "query_hardware_state", "memory_query", "memory_upsert", "memory_forget", "autonomy_grant_manage", "presentation_control", "audio_volume_control")
            for t in safe_tasks
        )
        ack = "" if (safe_tasks and only_fast_or_ask) else ("好的，我马上开始处理。" if safe_tasks else (clean_rej[0]["reason"] if clean_rej else "抱歉，我暂时没确认具体要操作哪项设备或动作，您可以再说具体一点哦。"))
        return ack, safe_tasks, clean_rej, keep_alive, needs_observe_loop
