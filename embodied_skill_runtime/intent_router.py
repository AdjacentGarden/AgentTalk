"""Sub-1ms Dual-Path Intent Router + Embodied Gate Rescue for Smart Duplex Vision (:18026).

Routes every accepted user utterance to one of 4 paths with zero extra LLM overhead:
  1. S_MOTION_REFLEX      -> <5ms local stop/slow/fast when robot is actively moving
  2. HW_STATE_FAST_QUERY  -> <15ms read HardwareStateBlackboard + inject exact facts into Qwen-Omni
  3. EMBODIED_SKILL_DAG   -> AsyncPreemptibleOrchestrator (concurrent DAG + leases + SafetyKernel)
  4. CHAT_OR_LIVE_VISION  -> Zero-overhead direct :18016 Qwen3.8-Omni audio+keyframe fast path!
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Optional

from .safety_kernel import SafetyKernel


@dataclass(frozen=True)
class RouteDecision:
    route: str  # "S_MOTION_REFLEX" | "PROPOSAL_RESOLVE" | "HW_STATE_FAST_QUERY" | "EMBODIED_SKILL_DAG" | "CHAT_OR_LIVE_VISION"
    reason: str
    reflex_action: Optional[str] = None
    hw_domains: str = "all"


STRIP_WAKE_PAT = re.compile(r"^(?:理想同学|小智)+")

PAUSE_REFLEX_PAT = re.compile(
    r"(先停一下|暂停一下|暂停|等一下|等我一下|等我一会儿|接个电话|先等等|先停一会|先歇会儿|稍等一下)"
)
STOP_REFLEX_PAT = re.compile(
    r"(?:你|机器人)?(?:(?:能不能|可不可以|能|可以|麻烦|帮我|请|快(?:一?点)?|赶紧|先|马上|立刻)){0,3}"
    r"(?:你|把(?:底盘|轮子))?"
    r"(?:快(?:一?点)?|赶紧|先|马上|立刻){0,2}"
    r"(?:停下来|停一下|停一停|停下|别走了|先停|站住|停住|停(?:在)?这(?:儿|里)|"
    r"全部停下|别动了?|别跟着了|别跟了|急停|紧急停止|刹车|刹停)"
    r"(?:吧|了|啦|啊|吗|好吗|行吗|可以吗|呢)?"
    r"(?=\s*(?:$|[，。！？、,.!?；;\n]|然后|再|并(?:且)?|帮我|给我))"
)
NEGATED_STOP_PAT = re.compile(
    r"(?:不要|别|不用|不必|千万别|千万不要|可别|先别|勿)(?:再)?(?:停|停下|停住|停下来|刹车|停止|站住)"
)
NEGATED_PAUSE_PAT = re.compile(
    r"(?:不要|别|不用|不必|千万别|千万不要|可别|先别|勿)(?:再)?(?:先)?(?:停一下|停一会|暂停一下|暂停|等一下|等我一下|等我一会儿|先等等|先歇会儿|稍等一下)"
)


def has_affirmative_pause(text: str) -> bool:
    """Return True iff text affirmatively asks to pause after stripping negated pause/stop clauses."""
    clean = (text or "").strip()
    if not clean:
        return False
    stripped = NEGATED_PAUSE_PAT.sub("", NEGATED_STOP_PAT.sub("", clean))
    return bool(PAUSE_REFLEX_PAT.search(stripped))
SLOW_REFLEX_PAT = re.compile(r"(慢点|慢一点|别走太快|减速)")
FAST_REFLEX_PAT = re.compile(r"(快点|快一点|跟紧|走快点)")
SPEECH_RATE_CUE_PAT = re.compile(r"(说慢|讲慢|说话慢|回答慢|读慢|播慢|慢点说|慢点讲|慢点回答|语速|说快|讲快|说话快|回答快|读快|快点说|快点讲|声音|音量)")
NEGATED_SPEED_CUE_PAT = re.compile(r"(?:别|不要|不用|不必|先别)(?:再)?(?:走|跟)?(?:太)?(?:慢|快)")
POLITE_STOP_CMD_PAT = re.compile(r"(?:能|可以|能不能|可不可以|麻烦|请|帮我).{0,6}(?:停一下|停一停|停下来|停下|停住|站住|别走了|别跟了|别动|暂停一下|暂停|等一下|等我一下)(?:吗|好吗|行吗|可以吗|呢)?[？?！!。]*$")
REFLEX_QUESTION_PAT = re.compile(r"(为什么|怎么|为啥|干嘛|干什么|问你|是不是|吗[？?]?$)")


def has_leading_chassis_stop(text: str) -> bool:
    """Match a direct motion-stop clause before any follow-up action."""
    utterance = STRIP_WAKE_PAT.sub("", str(text or "").strip()).lstrip("，,、：: \t")
    stop = STOP_REFLEX_PAT.match(utterance)
    if stop is None:
        return False
    clause = stop.group().removeprefix("你").removeprefix("机器人")
    return not clause.endswith(("吗", "呢")) or clause.startswith(("能", "可", "麻烦", "帮我", "请"))


# Pure read-only hardware state queries (fast path: read blackboard -> Tina speaks exact numbers!)
HW_FAST_QUERY_PAT = re.compile(
    r"(多少电|还有电|电量|充电了吗|在充电吗|电压|续航|锁轮|轮子锁|底轮锁|锁着没|"
    r"头抬着吗|仰角|摄像头(正常|好着|离线|坏)|雷达(正常|好着|离线)|"
    r"(?:NPU|npu|主板|机身|芯片|核心|电池|处理器|系统|机器).{0,4}温度|过热|发烫|磁盘|剩余空间|存储空间|"
    r"硬件状态|机身状态|系统状态|什么状态|为什么停|怎么不动|不动了|卡住了吗|你在哪|现在在哪个房间)"
)

# Actions that require Skill Orchestrator (even if they mention hardware, e.g., self-check / recover / unlock refusal)
HW_ACTION_PAT = re.compile(
    r"(自检|体检|排查.*故障"
    r"|(恢复|解除|关闭|取消|解开|关掉).{0,6}(急停|保护|SAFE_STOP|锁轮|底轮锁|轮子锁|底轮安全锁|安全锁)"
    r"|(急停|保护|SAFE_STOP|锁轮|底轮锁|轮子锁|底轮安全锁).{0,4}(恢复|解除|关闭|取消|解开|关掉|打开))"
)

# Embodied physical/IoT/memory/fitness/projection/pet/nav/reminder skill triggers
EMBODIED_ACTION_PAT = re.compile(
    r"("
    r"开灯|关灯|打开.*灯|关闭.*灯|把.*灯|灯打开|灯关|"
    r"去客厅|去卧室|去书房|回客厅|回卧室|回书房|去白墙|去走廊|导航到|导航去|带我去|送我去|"
    r"跟我来|跟我去|跟我走|跟着我|带路|这里就是|记住这里|忘掉|忘记.*房间|删除.*记忆|"
    r"往前走|向前走|后退|退后|左转|右转|转个身|转一下|转身|抬头|低头|头回平|回正|"
    r"找猫|找宠物|看看猫|猫在不在|投食机|投石机|喂猫|出粮|"
    r"俯卧撑|深蹲|引体向上|运动计数|数几个|"
    r"放电影|播放电影|大雄兔|打开投影|关闭投影|关投影|开投影|投影仪|暂停播放|继续播放|关闭电影|关电影|关掉电影|会议投影|"
    r"PPT|ppt|上一页|下一页|翻页|跳到第|第几页|关PPT|关闭PPT|"
    r"拍张照|拍照|录像|录一段|认一下我是谁|人脸识别|"
    r"设个提醒|定个提醒|提醒我|查一下提醒|有哪些提醒|取消提醒|"
    r"记住我|记住以后|以后投影|以后都|忘掉偏好|忘记偏好|删掉记忆|查一下记忆|豆豆在哪|常放|钥匙在哪|授权自动|允许自动|取消自动|"
    r"出门|下楼|上楼|拿快递|取快递|取外卖|遛狗|去机场|去公园|去超市|去商场"
    r")"
)

# Live visual QA (belongs to Qwen-Omni direct fast path using real-time camera keyframes!)
LIVE_VISUAL_QA_PAT = re.compile(
    r"(手里拿|拿的是|我拿着|我举着|比了几个|几个手指|什么颜色|什么牌子|屏幕上的|这件衣服|我穿的|我长得|你看到了什么|看到什么|看看这个|再看看)"
)

# Mid-task interrupt / pause / resume / cancel verbs
MID_TASK_INTENT_PAT = re.compile(
    r"(算了|别做了|不做了|不数了|不看了|别放了|别走了|别跟了|全部停下|停下|停一下|先停|站住|停住|"
    r"暂停|等一下|等我一下|等我一会儿|接个电话|先等等|先歇会儿|稍等一下|取消|改去|换成|改成|换个|"
    r"顺便|顺带|顺手|再帮我|还要(?:去|开|关|看|做|找|拍|查|放|听|测)|别去了|继续|接着|别找了|别开了|别关了|别翻页|停在这一页|下一页|上一页|跳到第)"
)

PROPOSAL_AFFIRM_PAT = re.compile(
    r"^(?:好|好的|好呀|好啊|好吧|好嘞|好滴|是的|是的呀|是的啊|是|对|对的|对呀|对啊|嗯|嗯嗯|嗯好|嗯是的|恩|"
    r"可以|可以呀|可以的|行|行啊|行吧|行的|开吧|打开吧|开了吧|关吧|关掉吧|关了吧|"
    r"帮我开|帮我关|帮我关掉|帮我打开|帮我关了吧|帮我开了吧|顺手关了吧|顺手开了吧|就关了吧|就开了吧|"
    r"麻烦了|麻烦你了|麻烦关一下|麻烦开一下|麻烦帮我关|麻烦帮我开|关掉|打开|来吧|没问题|要|要的|需要|当然)$"
)
PROPOSAL_DECLINE_PAT = re.compile(
    r"^(?:不|否|不用|不用了|不用啦|不用谢|不用了谢谢|不需要|不要|不要了|算了|算了吧|先不用|先不用了|"
    r"先别|先别关|先别开|别开|别关|别关了|别开了|不用管|不了|没事|没必要|不必了|先留着|留着吧)$"
)
_PROPOSAL_DEVICE_STATE_PAT = re.compile(r"(?:开|关|亮|熄)着|(?:打开|关闭|开启|关掉)状态")
_PROPOSAL_ON_PAT = re.compile(
    r"打开|开启|点亮|播放|开(?:吧|了吧|一下)|(?:帮我|顺手|就)开|开[^，。！？,!?]{0,8}(?:灯|投影)|灯开|\b(?:on|play)\b",
    re.IGNORECASE,
)
_PROPOSAL_OFF_PAT = re.compile(
    r"关闭|关掉|关上|熄灭|停播|关(?:吧|了吧|一下)|(?:帮我|顺手|就)关|关[^，。！？,!?]{0,8}(?:灯|投影)|灯关|\b(?:off|stop)\b",
    re.IGNORECASE,
)
CHAT_DISMISSAL_PAT = re.compile(r"^(?:理想同学|小智)?(?:算了不聊|算了不提|算了没事|算了算了|没事算了)")
CHAT_TOPIC_SWITCH_PAT = re.compile(
    r"^(?:理想同学[，,]?|小智[，,]?)?(?:算了|不用了?|别讲了?|别说了?|别聊了?|先别说了?|换个话题|换一个)[，,、\s]*"
    r"(?:要不|还是|那|改)?(?:你|帮我|给我|请)?(?:先)?(?:介绍|讲讲?|说说?|聊聊?|科普|解释|回答|告诉我|问你|唱|背|念|推荐|换个话题)"
)

# SSOT chat-continuation detector (shared with ReactivePlanner — NEVER hijack pure chat continuation!)
CHAT_CONTINUE_PAT = re.compile(
    r"(继续(?:讲|说|聊|回答|解释|念|背|唱|读|介绍)|"
    r"接着(?:讲|说|聊|回答|解释|念|背|唱|读|介绍|往下说|往下讲)|"
    r"(?:继续|接着)刚才的?(?:话题|故事|问题|笑话|聊天|歌|诗)|"
    r"往下(?:讲|说|念|唱))"
)
RESUME_AFFIRM_PAT = re.compile(
    r"^(?:好|好的|好吧|好呀|好啊|嗯|嗯嗯|嗯好|要|可以|可以呀|行的|行|行啊|来吧|"
    r"(?:好|好的|好吧|嗯|行|可以|要|那)?(?:继续|继续吧|接着|接着吧|接着来|接着做|接着数|接着找|接着放|接着看|继续播|继续播放|继续看|继续刚才的?))$"
)
RESUME_DECLINE_PAT = re.compile(
    r"^(?:不用了|不用|不用啦|算了|算了吧|算了啦|算了不用了|不要了|不要继续|不了|取消吧|取消|"
    r"不做了|不数了|不看了|别放了|不用继续|不用继续了|别继续了|先不用|先不用了|不恢复了|不用了谢谢)$"
)
_NEGATED_RESUME_PAT = re.compile(
    r"(?:^|[，,\s])(?:不用|不要|不想|不必|别再?|不再?|算了|取消|停止|放弃)(?:再)?(?:继续|接着|恢复|做了|数了|看了|放了|跟了|导航)"
)


def is_resume_decline_utterance(text: str) -> bool:
    clean = (text or "").strip()
    if not clean:
        return False
    bare_raw = re.sub(r"[，。！？、,.!?~\s]", "", clean)
    bare = STRIP_WAKE_PAT.sub("", bare_raw) or bare_raw
    if RESUME_DECLINE_PAT.fullmatch(bare):
        return True
    if _NEGATED_RESUME_PAT.search(clean) and not re.search(r"(?:改去|换成|改成|换个|顺便|还要|再帮我)", clean):
        return True
    return False
EXPLICIT_SUSPENDED_RESUME_PAT = re.compile(
    r"(继续刚才|接着刚才|恢复刚才|继续做|接着做|接着数|继续数|接着找|继续找|接着放|继续放|继续播放|继续看|接着看|继续跟|接着跟|"
    r"(?:继续|接着|恢复)(?:刚才的?|之前的?)?(?:任务|俯卧撑|深蹲|引体向上|运动|计数|电影|投影|播放|跟随|导航)|"
    r"继续吧|^继续$|^接着吧?$|^接着来$)"
)
EXPLICIT_DORMANT_RESUME_PAT = re.compile(
    r"(继续刚才|接着刚才|恢复刚才|继续做刚才|接着数|继续数|接着找|继续找|接着放|继续放|继续播放|继续看电影|接着看电影|"
    r"(?:继续|接着|恢复)(?:刚才的?|之前的?)?(?:任务|俯卧撑|深蹲|引体向上|电影|投影|跟随|导航))"
)
EXPLICIT_RESUME_PAT = EXPLICIT_SUSPENDED_RESUME_PAT

# Wake / robot address cues (for embodied gate rescue when Vision Open v2 still has old 小智 cat8_physical_only bias)
EMBODIED_WAKE_OR_CMD_PAT = re.compile(
    r"(理想同学|小智|"
    r"开灯|关灯|打开.*灯|关闭.*灯|把.*灯|"
    r"去客厅|去卧室|去书房|回客厅|回卧室|回书房|导航|跟我来|跟我去|跟着我|这里就是|"
    r"往前走|后退|左转|右转|抬头|低头|停下|别走了|站住|慢点|快点|"
    r"找猫|猫在不在|投食机|俯卧撑|深蹲|引体向上|放电影|投影|拍照|录像|提醒我|"
    r"多少电|电量|锁轮|底轮|硬件状态|自检|恢复急停|解除急停|为什么停|温度|磁盘)"
)


class IntentRouter:
    """Fast deterministic router decoupling Chat/LiveVision from Hardware & Skill DAG."""

    @staticmethod
    def _proposal_action_directions(text: str) -> set[str]:
        action = _PROPOSAL_DEVICE_STATE_PAT.sub("", str(text or ""))
        return {direction for direction, pattern in (
            ("on", _PROPOSAL_ON_PAT), ("off", _PROPOSAL_OFF_PAT),
        ) if pattern.search(action)}

    @classmethod
    def proposal_action_direction(cls, text: str) -> str:
        directions = cls._proposal_action_directions(text)
        return next(iter(directions)) if len(directions) == 1 else ""

    @classmethod
    def proposal_reply_direction_matches(cls, text: str, proposal: dict[str, Any] | None) -> bool:
        if not isinstance(proposal, dict) or not proposal:
            return True
        reply_directions = cls._proposal_action_directions(text)
        if not reply_directions:
            return True
        goal_direction = proposal.get("action_direction")
        if goal_direction is None:
            goal_direction = cls.proposal_action_direction(proposal.get("goal_text") or proposal.get("action_goal") or "")
        return reply_directions == {goal_direction}

    @staticmethod
    def infer_hw_domains(text: str) -> str:
        if any(k in text for k in ("电", "充电", "电压", "续航")):
            return "power"
        if any(k in text for k in ("锁轮", "轮子", "底盘", "为什么停", "不动", "在哪", "房间", "急停")):
            return "mobility"
        if any(k in text for k in ("抬头", "仰角", "投影", "播放")):
            return "actuators"
        if any(k in text for k in ("温度", "过热", "NPU", "磁盘", "空间", "摄像头", "雷达", "传感器")):
            return "sensors"
        return "all"

    NON_ROBOT_ADMIN_PAT = re.compile(
        r"(?:门禁权限|门禁卡|刷门禁|录入?门禁|门禁.{0,4}重新录|报销流程|报销审批|审批权限|管理员权限|打卡权限|工牌权限|考勤权限|系统权限)"
    )
    SELFTALK_LOST_OBJ_PAT = re.compile(
        r"^(?:哎|唉|诶|咦|哎呀|哎哟|卧槽|奇了怪了)[，,\s]*(?:我|我的)?(?:刚才)?(?:那个)?(?:钥匙|手机|眼镜|遥控器|水杯|充电器|耳机|钱包|卡)?(?:怎么)?(?:放哪|放哪儿|放哪里|搁哪|搁哪儿|丢哪|跑哪)(?:去了|了|去了呀|了呀|了呢)?[？?。！!~～]*$"
    )
    ROBOT_ADDR_OR_SEARCH_PAT = re.compile(r"(?:理想同学|小智|机器人|帮我|请你|你帮|你去|找一下|找找|去看看)")

    @classmethod
    def is_selftalk_lost_object(cls, utterance: str) -> bool:
        u = (utterance or "").strip()
        if not u or cls.ROBOT_ADDR_OR_SEARCH_PAT.search(u):
            return False
        return bool(cls.SELFTALK_LOST_OBJ_PAT.match(u))

    @classmethod
    def apply_gate_5state_post_guard(
        cls,
        gate_label: str,
        gate_scores: dict[str, float] | None = None,
        *,
        text: str,
        task_state: str = "无",
        ai_speaking: bool = False,
        is_prefix: bool = False,
        has_active_tasks: bool = False,
        has_active_leases: bool = False,
        has_resumable_frames: bool = False,
    ) -> tuple[str, str]:
        """SSOT deterministic post-guard for known v4.3 semantic gate edge misses."""
        _ = gate_scores
        u = (text or "").strip()
        if is_prefix or not u:
            return gate_label, ""

        # Rule A: Non-robot door-access / OA permission statements mistakenly scored K -> R
        # Allow explicit robot-directed search/requests like "帮我找一下门禁卡".
        if (
            gate_label == "K"
            and cls.NON_ROBOT_ADMIN_PAT.search(u)
            and not cls.ROBOT_ADDR_OR_SEARCH_PAT.search(u)
            and not has_affirmative_pause(u)
            and not has_leading_chassis_stop(u)
            and not re.search(r"(?:停下|暂停|停一[下会]|等一下|等我一下|别走|别跟|慢点|快点|停止)", u)
            and not re.search(r"(?:理想同学|小智|机器人)", u)
            and not re.search(r"(?:灯|投影|电影|音乐|音量|导航|提醒|记住|忘掉|拍照|跟拍|健身|深蹲)", u)
        ):
            return "R", "R_NON_ROBOT_ADMIN_GUARD"

        # Rule B: Muttered self-talk lost-object ("哎我钥匙放哪了") -> R
        if gate_label in ("K", "C") and (not ai_speaking) and cls.is_selftalk_lost_object(u):
            return "R", "R_SELFTALK_LOST_OBJ_GUARD"

        # Rule C: Idle isolated bare "暂停" when nothing is running/paused -> R
        if (
            gate_label == "K"
            and (not ai_speaking)
            and task_state == "无"
            and (not has_active_tasks)
            and (not has_active_leases)
            and (not has_resumable_frames)
        ):
            clean = re.sub(r"[\s，,。\.！？!?~～、]+", "", u)
            if clean in ("暂停", "暂停一下", "先暂停"):
                return "R", "R_IDLE_BARE_PAUSE_GUARD"

        return gate_label, ""

    @classmethod
    def route(
        cls,
        text: str,
        hw_snap: dict[str, Any],
        has_active_tasks: bool,
        *,
        gate_label: str = "",
        has_pending_proposal: bool = False,
        has_awaiting_resume_confirm: bool = False,
        pending_proposal: dict[str, Any] | None = None,
    ) -> RouteDecision:
        clean = (text or "").strip()
        bare_raw = re.sub(r"[，。！？、,.!?~\s]", "", clean)
        bare = STRIP_WAKE_PAT.sub("", bare_raw) or bare_raw
        mob = (hw_snap or {}).get("mobility") or {}
        motion_mode = str(mob.get("motion_mode") or "IDLE")
        is_moving = motion_mode in ("NAV", "FOLLOW", "MICRO_MOVE")
        is_question = bool(REFLEX_QUESTION_PAT.search(clean)) and not bool(POLITE_STOP_CMD_PAT.search(clean))

        # 0. Pending proactive proposal quick confirm/decline ("好/开吧" or "不用了")
        #    Yields to an active task's AWAITING_CONFIRM resume prompt to prevent confirm-slot hijacking!
        if has_pending_proposal and not has_active_tasks and not has_awaiting_resume_confirm:
            if PROPOSAL_AFFIRM_PAT.fullmatch(bare):
                if cls.proposal_reply_direction_matches(clean, pending_proposal):
                    return RouteDecision("PROPOSAL_RESOLVE", "确认执行主动提议的 PendingProposal", reflex_action="ACCEPT_PROPOSAL")
            if PROPOSAL_DECLINE_PAT.fullmatch(bare):
                return RouteDecision("PROPOSAL_RESOLVE", "拒绝主动提议的 PendingProposal", reflex_action="DECLINE_PROPOSAL")

        # 1. Pre-cloud S-level local motion reflex (<5ms)
        chassis_stop = has_leading_chassis_stop(clean)
        if is_moving and (not is_question or chassis_stop):
            has_new_target = any(
                k in clean
                for k in (
                    "改去", "换成", "改成", "换个", "去卧室", "去书房", "去客厅", "回客厅", "回卧室", "回书房", "回来", "返回",
                    "开灯", "关灯", "打开", "关", "灯", "放电影", "电影", "投影", "深蹲", "俯卧撑", "引体",
                    "找", "看看", "拍", "这里就是", "记住", "天气", "路况", "电量", "自检", "恢复急停", "解除急停", "提醒", "闹钟",
                )
            )
            is_hard_cancel = any(k in clean for k in ("算了", "全部停下", "别走了", "取消", "不做了", "不看了", "不数了", "别跟了", "别跟着"))
            if has_affirmative_pause(clean) and not is_hard_cancel and not has_new_target:
                return RouteDecision("S_MOTION_REFLEX", "底盘运动中命中暂停快反射（保留断点）", reflex_action="PAUSE_CHASSIS")
            if chassis_stop:
                # Check if user ALSO gave a new destination/action (e.g. "停一下，改去书房")
                if not has_new_target:
                    return RouteDecision("S_MOTION_REFLEX", "底盘运动中命中硬实时急停快反射", reflex_action="STOP_CHASSIS")
                return RouteDecision("EMBODIED_SKILL_DAG", "底盘运动中急停并切换新目标", reflex_action="STOP_CHASSIS")
            if (
                motion_mode == "FOLLOW"
                and (not is_hard_cancel)
                and "提醒" not in clean and "闹钟" not in clean
                and not re.search(r"停|刹车|刹停|站住|别动|别走了|别跟着?了", NEGATED_STOP_PAT.sub("", clean))
                and (not SPEECH_RATE_CUE_PAT.search(clean))
                and (not NEGATED_SPEED_CUE_PAT.search(clean))
            ):
                if SLOW_REFLEX_PAT.search(clean) and len(clean) <= 12:
                    return RouteDecision("S_MOTION_REFLEX", "跟随模式中命中减速快反射", reflex_action="SLOW_DOWN")
                if FAST_REFLEX_PAT.search(clean) and len(clean) <= 12:
                    return RouteDecision("S_MOTION_REFLEX", "跟随模式中命中加速快反射", reflex_action="SPEED_UP")

        # 2. Explicit hardware action (self-check / recover / wheel-unlock refusal) -> Orchestrator
        if HW_ACTION_PAT.search(clean):
            return RouteDecision("EMBODIED_SKILL_DAG", "命中硬件自检/恢复/安全锁管控动作")

        # 3. Pure read-only hardware state query (even while navigating -> zero nav interruption!)
        _clean_for_ctrl = re.sub(r"(?:为什么|为啥|怎么).{0,4}停(?:下来?)?(?:了)?", "", clean)
        _has_cancel_ctrl = bool(
            re.search(r"(?:算了|取消|别做|不做|别看|不看|别放|不放|别跟|不跟|别走|不走|别去|不去|停下来?|暂停|停止)", NEGATED_PAUSE_PAT.sub("", _clean_for_ctrl))
            or has_affirmative_pause(_clean_for_ctrl)
        )
        if HW_FAST_QUERY_PAT.search(clean) and not EMBODIED_ACTION_PAT.search(clean) and not _has_cancel_ctrl and not (has_active_tasks and MID_TASK_INTENT_PAT.search(_clean_for_ctrl)):
            return RouteDecision(
                "HW_STATE_FAST_QUERY",
                "只读硬件状态直查（内存黑板 <15ms，不中断后台任务）",
                hw_domains=cls.infer_hw_domains(clean),
            )

        # 4. Embodied physical / IoT / pet / fitness / projection / memory / outdoor-guard tasks
        if EMBODIED_ACTION_PAT.search(clean):
            return RouteDecision("EMBODIED_SKILL_DAG", "命中具身机器人技能或安全边界任务")

        # 5. Active task mid-flight modification/cancel ("算了别做了", "顺便查下天气")
        #    NEVER hijack conversational topic switches ("算了，要不你介绍一下英伟达吧") into task cancellation!
        is_chat_topic_switch = bool(CHAT_TOPIC_SWITCH_PAT.search(clean)) and not EMBODIED_ACTION_PAT.search(clean)
        if has_active_tasks and MID_TASK_INTENT_PAT.search(clean) and not is_chat_topic_switch:
            return RouteDecision("EMBODIED_SKILL_DAG", "运行中任务插话打断/追加/取消")

        # 6. Live visual QA -> Direct Qwen3.8-Omni fast path (zero extra RTT!)
        if LIVE_VISUAL_QA_PAT.search(clean):
            return RouteDecision("CHAT_OR_LIVE_VISION", "实时摄像头画面问答（直通 Qwen3.8-Omni + 清晰关键帧）")

        if is_chat_topic_switch:
            return RouteDecision("CHAT_OR_LIVE_VISION", "对话话题切换保护（保持闲聊且不取消后台电影/任务）")

        # 7. Semantic 5-State Gate K-state bypasses brittle keyword regexes!
        if str(gate_label or "").strip().upper() == "K":
            return RouteDecision("EMBODIED_SKILL_DAG", "5-State Gate K态语义直通后台规划器（去脆正则）")

        return RouteDecision("CHAT_OR_LIVE_VISION", "常规语音对话（直通 Qwen3.8-Omni 原生语音流）")

    @staticmethod
    def should_rescue_embodied_gate(
        text: str,
        vis: dict[str, Any],
        has_active_tasks: bool,
    ) -> tuple[bool, str]:
        """Bridge rule for Vision Open v2 until cat8_physical_only is retrained for 理想同学.

        Never rescues if user is facing a bystander (`侧向旁人`) or silent-lip playback (`静止`).
        """
        clean = (text or "").strip()
        if not clean:
            return False, ""
        pose = str((vis or {}).get("pose") or "未知")
        lip = str((vis or {}).get("lip") or "未知")
        if pose == "侧向旁人" or lip == "静止":
            return False, ""
        if EMBODIED_WAKE_OR_CMD_PAT.search(clean):
            return True, "A_EMBODIED_CMD"
        if has_active_tasks and MID_TASK_INTENT_PAT.search(clean):
            return True, "A_EMBODIED_ACTIVE_CMD"
        return False, ""

    @staticmethod
    def should_promote_c_to_k(
        text: str,
        *,
        has_active_tasks: bool = False,
        has_active_leases: bool = False,
        has_suspended_goal: bool = False,
        has_resumable_frame: bool = False,
        has_suspended_frame: Optional[bool] = None,
        has_dormant_frame: bool = False,
        dormant_keywords: list[str] | None = None,
        has_awaiting_resume_confirm: bool = False,
        iot_devs: list[dict[str, Any]] | None = None,
    ) -> tuple[bool, str]:
        """SSOT policy promoting accepted `C` to `K` (Skill Orchestrator) without dropping active task controls."""
        u = (text or "").strip()
        if not u:
            return False, ""
        bare_raw = re.sub(r"[，。！？、,.!?~\s]", "", u)
        bare = STRIP_WAKE_PAT.sub("", bare_raw) or bare_raw

        # 0. Never hijack pure chat continuation ("继续讲/继续说/接着聊/接着唱") or chat topic switches ("算了，要不你介绍一下英伟达吧")!
        is_chat_continue = bool(CHAT_CONTINUE_PAT.search(u))
        is_chat_topic_switch = bool(CHAT_TOPIC_SWITCH_PAT.search(u)) and not EMBODIED_ACTION_PAT.search(u)
        if is_chat_topic_switch:
            return False, ""

        # 0b. Always promote hard safety redlines & hardware action commands if Gate classified them as C
        if (
            SafetyKernel.utterance_attempts_wheel_unlock(u)
            or SafetyKernel.utterance_requests_outdoor_motion(u)
            or any(k in u for k in ("投食机", "投石机", "喂猫", "出粮"))
            or HW_ACTION_PAT.search(u)
        ):
            return True, "命中硬件管控/物理安全红线，强制提权交由安全内核与编排器裁决"

        # 1. Active task / persistent lease mid-task control MUST NOT leak to chat!
        if (has_active_tasks or has_active_leases) and MID_TASK_INTENT_PAT.search(u) and not is_chat_continue:
            # Do not cancel a playing movie over pure conversational dismissals ("算了不聊了/算了没事")
            # or a bare leading "算了..." followed by a non-embodied conversational sentence
            m_mid = MID_TASK_INTENT_PAT.findall(u)
            only_suanle = bool(m_mid) and all(tok == "算了" for tok in m_mid)
            has_task_target = bool(
                re.search(r"(电影|投影|灯|播放|运动|俯卧撑|深蹲|引体|跟随|导航|任务|PPT|ppt|音量|声音|别做了|不做了|不看了|不数了|停下|取消|关掉)", u)
            )
            if only_suanle and not has_task_target and len(bare) > 6 and not has_active_tasks:
                pass
            elif has_active_tasks or not CHAT_DISMISSAL_PAT.search(bare_raw):
                return True, "任务/租约运行中触发中断/暂停/取消/追加控制词，强提权至编排器"

        # Never hijack obvious live-camera visual QA or identity chit-chat BEFORE generic resume promotion!
        if is_chat_continue or LIVE_VISUAL_QA_PAT.search(u) or any(
            k in u for k in ("手里拿", "手里的", "我现在穿", "能看到我吗", "现在能看到什么", "介绍一下你自己", "你是谁", "讲个笑话")
        ):
            return False, ""

        # 2. Answering an active ResumeArbiter confirmation question ("继续"/"好"/"不用了"/"算了")
        declined_resume = is_resume_decline_utterance(u)
        if has_awaiting_resume_confirm and (declined_resume or RESUME_AFFIRM_PAT.fullmatch(bare)):
            return True, "响应恢复确认追问，提权交由编排器执行恢复或清理"

        # 3. Tiered explicit resume request while a SUSPENDED/AWAITING_CONFIRM vs DORMANT TaskFrame is on stack
        if not is_chat_continue:
            eff_suspended = (
                bool(has_resumable_frame)
                if has_suspended_frame is None
                else (bool(has_suspended_frame) or bool(has_awaiting_resume_confirm))
            )
            if eff_suspended and declined_resume:
                if RESUME_DECLINE_PAT.fullmatch(bare) and not any(
                    k in bare for k in ("继续", "恢复", "不做了", "不数了", "不看了", "取消")
                ):
                    pass
                else:
                    return True, "存在挂起任务帧且命中显式放弃/拒绝恢复指令，提权清理挂起任务"
            if eff_suspended and (not declined_resume) and (
                EXPLICIT_SUSPENDED_RESUME_PAT.search(bare) or EXPLICIT_SUSPENDED_RESUME_PAT.search(u)
            ):
                return True, "存在挂起任务帧且命中显式恢复指令，提权交由编排器续跑"
            if has_dormant_frame and not declined_resume:
                if EXPLICIT_DORMANT_RESUME_PAT.search(u):
                    return True, "命中休眠任务帧的显式回指恢复指令，提权交由编排器续跑"
                if any(k in u for k in ("继续", "接着", "恢复")) and any(kw in u for kw in (dormant_keywords or [])):
                    return True, "命中休眠任务帧对应的任务关键词恢复指令，提权交由编排器续跑"

        # Never promote muttered self-talk ("哎我钥匙放哪了") even when a suspended goal exists!
        if IntentRouter.is_selftalk_lost_object(u):
            return False, "selftalk_lost_obj"

        # 4. Suspended slot-clarification goal awaiting follow-up (guard against unrelated chat!)
        if has_suspended_goal:
            unrelated_chat = bool(re.search(r"(晚安|你好|谢谢|吃什么|几点了|星期几|讲个笑话|唱首歌|你是谁)", u))
            slot_answer_cue = (
                any(
                    k in u
                    for k in ("俯卧撑", "深蹲", "引体", "客厅", "卧室", "书房", "白墙", "灯", "投影", "电影", "继续", "算了", "不用", "个")
                )
                or len(bare) <= 10
            )
            if slot_answer_cue and not unrelated_chat:
                return True, "存在挂起澄清目标，自动衔接技能编排续做"

        # 5. Capability boundaries / unregistered devices / multi-room search / vague fitness
        if SafetyKernel.detect_unsupported_subtasks(u, iot_devs or []):
            return True, "触发能力边界/未接入设备校验，交由安全内核与编排器明确回应"
        if any(k in u for k in ("找一下", "找找", "落在哪", "放哪了", "在哪儿", "在哪里")) and any(
            obj in u for obj in ("眼镜", "钥匙", "遥控器", "充电器", "猫", "宠物", "水杯")
        ):
            return True, "室内多房间探索寻物，交由 ReAct 闭环编排器执行"
        if any(k in u for k in ("我要做运动", "想做运动", "我想健身", "锻炼一下", "运动一下")):
            return True, "运动陪伴意图，交由编排器澄清或启动计数"
        if re.search(r"(有哪些|查一下|查看|列出|看看).{0,8}(自动执行|自动任务|自动规则|自主授权|自动授权|授权列表|自动权限)", u) or re.search(
            r"(撤销|取消).{0,10}(自动|授权)", u
        ):
            return True, "自主授权查询/撤销需读取或更新 SQLite 授权库，提权交由编排器执行"
        if (
            re.search(
                r"(?:忘掉|忘记|别再?记(?:着|住)?|不要再?记(?:着|住)?|删掉|删除|清除).{0,18}(?:偏好|习惯|记忆|记录|口味|饮食|忌口|不吃|过敏|喜欢|不喜欢|爱吃|不爱吃)",
                u,
            )
            or re.search(
                r"^(?:理想同学[，,]?|小智[，,]?)?(?:帮我|请)?(?:忘掉|忘记|删掉|清除)(?:我|之前|刚才)?(?:的)?(?:不吃|忌口|过敏|喜欢|不喜欢|爱吃|不爱吃)",
                u,
            )
        ) and not re.search(r"(人脸|刷脸|相貌|长相|我是谁|我的身份|认出我|认识我|记住我叫)", u):
            return True, "偏好/记忆遗忘需更新 SQLite 记忆库并清理旧情景记录，提权交由编排器执行"
        return False, ""
