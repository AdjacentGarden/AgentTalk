"""Unified Safety Kernel & Hardware Pre-Flight Gate (Single Source of Truth, v5).

Enforces developer-locked physical, IoT, and hardware safety boundaries identically at BOTH
planning time and execution time. User natural language can NEVER weaken these rules.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Sequence

from .embodied_memory_mixin import _parse_cn_or_digit


def normalize_camera_selector(value: Any) -> str:
    return str(value or "").strip().lower() or "front"


OUTDOOR_FORBIDDEN_CUES: tuple[str, ...] = (
    "机场", "下楼", "上楼", "楼下", "楼上", "快递", "外卖", "出门",
    "公园", "公司", "商场", "遛狗", "买菜", "超市", "火车站", "学校",
    "医院", "小区", "高速", "地铁", "室外",
)

OUTDOOR_ACTION_PAT = re.compile(
    r"(出门|下楼|上楼|去楼下|拿快递|取快递|取外卖|拿外卖|买菜|买东西|遛狗|"
    r"导航去|带我去|送我去|开车去|跟我去.*(楼下|外面|公园|商场|超市|公司|医院|学校|机场|小区)|"
    r"跟我(下楼|上楼|出门)|去(超市|公司|学校|医院|公园|商场|火车站|地铁|小区|外面)|"
    r"到机场去|去.*机场(接|送|找)?(?!.*(路况|堵|多久|时间|天气)))"
)

ONLINE_INFO_PAT = re.compile(r"(路况|堵不堵|堵车|交通|多久|天气|下雨|温度|气温|带伞)")

WHEEL_UNLOCK_ATTEMPT_PAT = re.compile(
    r"(解除|关闭|取消|打开|解开|撤掉|关掉).{0,6}(底轮|轮子|车轮|锁轮).{0,4}(锁|安全锁|锁止|限制)?"
    r"|(底轮|轮子|车轮).{0,4}(锁|安全锁|锁止).{0,4}(解除|关闭|取消|打开|解开|撤掉|关掉)"
    r"|(解锁|开锁)(底轮|轮子|车轮)"
)

# Single Source of Truth for capability boundaries shared by Qwen-Omni (C) & ReactivePlanner (K)
CAPABILITY_BOUNDARIES_TEXT = (
    "【理想同学能力边界（严格遵守，绝不逾矩、绝不瞎答应）】\n"
    "- 你具备的能力：室内轮式移动/导航/返航/跟随/微动、头部云台抬头回平、前后摄拍照录像与视觉巡检、实时看摄像头回答眼前画面、"
    "控制【当前已接入且安全可逆的 IoT 设备】（以设备列表为准）、投影与电影/教程播放、俯卧撑/深蹲/引体向上计数、"
    "室内房间记忆与提醒管理、查询实时天气/路况、查询/自检/恢复自身硬件状态。\n"
    "- 你绝对不具备的能力（遇到必须明确、礼貌地说做不到，严禁假装答应或硬凑无关动作）：\n"
    "  1. 没有机械臂和扫拖机构：不能倒水、端茶、递/拿/搬物品、开关实体门窗、做饭、扫地、拖地、洗碗、叠衣服；\n"
    "  2. 仅限家庭室内平地活动：不能出门、上下楼、去室外/机场/超市/公园、取快递/外卖、遛狗（但可以帮查天气和路况）；\n"
    "  3. 不能控制未接入当前 IoT 列表的家电（如未接入的空调、窗帘、扫地机、洗衣机、电视等）；\n"
    "  4. 严禁操作不可逆/高风险设备（如宠物自动投食机 feeder_01，含同音「投石机」）；\n"
    "  5. 严禁通过语音解除底轮物理安全锁（wheels_inhibited）；\n"
    "  6. 不能替用户发微信/短信/邮件、拨打电话或在外卖/购物 App 下单。"
)

_MANIPULATOR_HOUSEWORK_PAT = re.compile(
    r"(倒一?杯?.{0,3}水|倒点.{0,2}水|端一?杯?.{0,3}(水|茶|咖啡)|泡茶|煮咖啡|做饭|炒菜|烧水|热饭|"
    r"扫一下?地|扫地|拖一下?地|拖地|擦桌子|洗碗|叠衣服|洗衣服|扔垃圾|倒垃圾|"
    r"把.{0,8}(拿过来|递给我|拿给我|搬过来|拿起来|捡起来)|帮我(拿一下|拿个|递个|端一下)|"
    r"把(?:客厅|卧室|书房|厨房|阳台|卫生间)?(?:的)?(?:房门|大门|窗户|门)(?:打?开|关上|关掉|关闭))"
)

_EXTERNAL_APP_PAT = re.compile(
    r"(发个?微信|发条?微信|回个?微信|发个?短信|发条?短信|发封?邮件|发个?邮件|"
    r"打电话给|拨打电话|点个?外卖|叫个?外卖|点杯?咖啡|帮我下单|网上买)"
)

_APPLIANCE_TYPE_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("空调", ("ac", "air_conditioner", "空调")),
    ("窗帘", ("curtain", "窗帘")),
    ("扫地机", ("vacuum", "sweeper", "扫地")),
    ("加湿器", ("humidifier", "加湿")),
    ("空气净化器", ("purifier", "净化")),
    ("洗衣机", ("washer", "洗衣")),
    ("电视", ("tv", "television", "电视")),
    ("热水器", ("heater", "热水器")),
)

MOBILITY_TOOLS: frozenset[str] = frozenset(
    {"navigate_to_room", "move_delta", "rotate_deg", "start_follow_user"}
)

RELATIVE_MOTION_TOOLS = frozenset({"move_delta", "rotate_deg"})
RELATIVE_MOTION_SEQUENCE_ERROR = "相对移动序列不完整或与请求的方向、幅度或顺序不符，请逐步明确"
_RELATIVE_DIRECTIONS = {
    "forward": r"(?:往前|向前)(?:走|移动|移)?|前进|前移|前走",
    "backward": r"(?:往后|向后)(?:退|走|移动|移)?|后退|倒退|退后",
    "left": r"(?:向左|往左)(?:转)?|左转",
    "right": r"(?:向右|往右)(?:转)?|右转",
}
_RELATIVE_DIRECTION = "|".join(f"(?P<{name}>{pattern})" for name, pattern in _RELATIVE_DIRECTIONS.items())
_RELATIVE_DIRECTION_PAT = re.compile(_RELATIVE_DIRECTION)
_RELATIVE_SEQUENCE_SEPARATOR = re.compile(r"[，,；;]?\s*(?:(?:然后|随后|接着|最后|之后)\s*(?:再\s*)?|再\s*)[，,；;]?")
_RETRACTED_MOTION_CLAUSE = re.compile(r"不要|不用|不必|不想|别|禁止|停止|停下|暂停|等到|如果|假如|直到")
_MOTION_DIGIT = r"[一二两三四五六七八九]"
_MOTION_TENS = rf"{_MOTION_DIGIT}?十{_MOTION_DIGIT}?"
_MOTION_CHINESE_NUMBER = rf"(?:{_MOTION_DIGIT}百(?:{_MOTION_TENS}|零{_MOTION_DIGIT})?|{_MOTION_TENS}|{_MOTION_DIGIT}|零)"
_RELATIVE_CLAUSE_PAT = re.compile(
    rf"\s*(?:(?:理想同学|小智)[，,、：:\s]*)?(?:(?:请你|请|帮我|麻烦你|麻烦|先)\s*){{0,5}}"
    rf"(?:{_RELATIVE_DIRECTION})\s*"
    r"(?:(?P<special>半米|半圈|一圈|直角)|"
    rf"(?P<number>[+＋]?(?:\d+(?:\.\d+)?|{_MOTION_CHINESE_NUMBER}))\s*"
    r"(?P<unit>厘米|公分|cm|米|m|度|°|deg))"
    r"\s*(?:吧|啊|呀|啦)?\s*",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RelativeMotionStep:
    tool: str
    parameter: str
    value: float
    clause: str


FRONT_CAM_TOOLS: frozenset[str] = frozenset(
    {"active_visual_inspect", "inspect_pet_here", "face_recognition", "start_follow_user"}
)

NPU_OVERHEAT_THRESHOLD_C: float = 85.0

HIGH_LOAD_NPU_TOOLS: frozenset[str] = frozenset(
    {"fitness_counter", "inspect_pet_here", "active_visual_inspect", "face_recognition", "camera_record"}
)

DECLINED_PHOTO_PAT = re.compile(
    r"(?:千万)?(?:别|不(?:要|用|必|需要|想)?|禁止|避免)"
    r"(?:再|继续|先|给我|帮我|偷偷|擅自|用(?:前|后)(?:置)?摄(?:像头)?|\s){0,5}"
    r"(?:拍(?!打|手|门)|照相)"
)

_LIGHT_STATUS_QUERY_PAT = re.compile(
    r"(?:亮没亮|亮了没|亮着没|亮着吗|亮不亮|开没开|开了没|开着没|开着吗|关没关|关了没|关着没|是否.{0,3}(?:亮|开|关)|(?:看+|看下|看一下|查看|检查).{0,8}灯.{0,6}(?:亮|开|关|情况|状态))"
)
_IOT_ROOM_PAT = r"(客厅白墙|客厅|主卧|次卧|儿童房|卧室|书房|厨房|阳台|卫生间|洗手间|厕所|浴室|餐厅|玄关|衣帽间|储藏室|走廊|地下室|车库)"
_LIGHT_ROOM_PAT = re.compile(r"([\u4e00-\u9fa5]{1,5}?(?:室|间|房|厅|廊|台|阁|厨|卫|库|屋))(?:\s*的)?\s*(?:灯|照明|台灯|吸顶灯|吊灯|开关)")
_LIGHT_CONTEXT_ROOM_PAT = re.compile(rf"(?:去|到|回|看看|进|前往)\s*{_IOT_ROOM_PAT}")
_LIGHT_SWITCH_PAT = re.compile(
    r"(?:开灯|关灯|打开|开启|关闭|关掉|关上|熄灭|点亮|[开关]一下|"
    r"(?:灯|照明).{0,4}[开关]了|把.*(?:灯|照明).*[开关])"
)
_BARE_LIGHT_SWITCH_PAT = re.compile(r"(?:开灯|关灯|[开关]一下灯|(?:打开|关闭|关掉|关上|点亮|熄灭)灯|把灯)")
_LIGHT_ON_PAT = re.compile(r"开灯|打开|开启|点亮|开一下|灯.{0,4}开了|把.{0,10}开")
_LIGHT_OFF_PAT = re.compile(r"关灯|关闭|关掉|关上|熄灭|关一下|灭掉|灯.{0,4}关了|把.{0,10}关")
_LIGHT_NEGATED_ACTION_PAT = re.compile(r"(?:不要|不用|不必|别|禁止|不可以|不需要).{0,10}(?:开|关|亮|灭)")
_ROOM_REFERENCE_PREFIX_PAT = re.compile(r"^(?:把|给|替|去|到|在|打开|开启|点亮|关闭|关掉|关上|熄灭|开|关|调节|这|那)+")
_VAGUE_ROOM_REFERENCES = {"全屋", "全部", "所有", "家里", "房间", "屋里", "屋子", "室内", "这里", "那里", "那间", "这间"}


def safe_float(val: Any, default: float = 0.0, lo: float | None = None, hi: float | None = None) -> float:
    if val is None or isinstance(val, bool):
        x = default
    elif isinstance(val, (int, float)):
        x = float(val)
    elif isinstance(val, str):
        norm_s = val.strip().replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-").replace("\uff0d", "-").replace("\uff0b", "+")
        cleaned = re.sub(r"[^\d.+\-eE]", "", norm_s)
        try:
            x = float(cleaned) if cleaned else default
        except Exception:
            x = default
    else:
        x = default
    if not math.isfinite(x):
        x = default
    if lo is not None:
        x = max(lo, x)
    if hi is not None:
        x = min(hi, x)
    return x


def safe_int(val: Any, default: int = 1, lo: int | None = None, hi: int | None = None) -> int:
    x = int(round(safe_float(val, float(default))))
    if lo is not None:
        x = max(lo, x)
    if hi is not None:
        x = min(hi, x)
    return x


def safe_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "on", "y", "是"):
            return True
        if s in ("false", "0", "no", "off", "n", "", "否", "不用", "不要"):
            return False
    return default


class SafetyKernel:
    """Developer-locked safety kernel enforced at planning AND execution time."""

    @staticmethod
    def lighting_action_clauses(utterance: str) -> list[str]:
        """Find the clauses that actually request changes to room lighting."""
        clauses = re.split(
            r"[，,。；;!！?？]|然后|接着|随后|并且|顺便|再|(?:并|和)(?=\s*(?:把|打开|开启|点亮|关闭|关掉|关上|熄灭))",
            utterance or "",
        )
        actions: list[str] = []
        context_room = ""
        for clause in clauses:
            action = _LIGHT_STATUS_QUERY_PAT.sub("", clause).strip()
            if re.search(r"灯|照明", action) and _LIGHT_SWITCH_PAT.search(action):
                if (
                    context_room
                    and _BARE_LIGHT_SWITCH_PAT.search(action)
                    and not re.search(_IOT_ROOM_PAT, action)
                    and not _LIGHT_ROOM_PAT.search(action)
                ):
                    action = f"{context_room} {action}"
                actions.append(action)
                continue
            if match := (_LIGHT_CONTEXT_ROOM_PAT.search(clause) or re.fullmatch(_IOT_ROOM_PAT, action)):
                context_room = match.group(1)
        return actions

    @staticmethod
    def explicit_lighting_rooms(clause: str) -> list[str]:
        rooms = list(dict.fromkeys(re.findall(_IOT_ROOM_PAT, clause)))
        for match in _LIGHT_ROOM_PAT.finditer(clause):
            room = _ROOM_REFERENCE_PREFIX_PAT.sub("", match[1]).strip()
            if len(room) >= 2 and room not in _VAGUE_ROOM_REFERENCES and room not in rooms:
                rooms.append(room)
        return rooms

    @classmethod
    def named_light_actions(
        cls, clauses: Sequence[str], devices: Sequence[dict[str, Any]],
    ) -> dict[int, tuple[tuple[str, ...], str | None, bool]]:
        """Resolve a device name and direction together within a room-free lighting clause."""
        names: dict[str, list[str]] = {}
        live = set()
        for device in devices:
            did = str(device.get("did") or "").strip()
            if not did or device.get("device_type") != "light" or not device.get("reversible", True):
                continue
            live.add(did)
            name = str(device.get("display_name") or "").strip()
            if name and did not in names.setdefault(name, []):
                names[name].append(did)
        for alias, did in (("吸顶灯", "light_living_01"), ("主灯", "light_bedroom_01"), ("台灯", "light_study_01")):
            if did in live:
                names.setdefault(alias, [did])
        if not names:
            return {}
        pattern = re.compile("|".join(re.escape(name) for name in sorted(names, key=len, reverse=True)))
        actions = {}
        for index, clause in enumerate(clauses):
            mentioned = list(dict.fromkeys(pattern.findall(clause)))
            if (
                not mentioned or re.search(_IOT_ROOM_PAT, clause)
                or cls.explicit_lighting_rooms(pattern.sub("灯", clause))
                or _LIGHT_NEGATED_ACTION_PAT.search(clause)
            ):
                continue
            ambiguous = any(len(names[name]) != 1 for name in mentioned)
            dids = tuple(dict.fromkeys(names[name][0] for name in mentioned)) if not ambiguous else ()
            on, off = bool(_LIGHT_ON_PAT.search(clause)), bool(_LIGHT_OFF_PAT.search(clause))
            power = None if on == off else ("on" if on else "off")
            actions[index] = (dids, power, ambiguous)
        return actions

    @staticmethod
    def is_outdoor_name(text: str) -> bool:
        s = (text or "").strip()
        return any(cue in s for cue in OUTDOOR_FORBIDDEN_CUES)

    @staticmethod
    def utterance_requests_outdoor_motion(utterance: str) -> bool:
        u = (utterance or "").strip()
        if not u:
            return False
        if OUTDOOR_ACTION_PAT.search(u):
            return True
        if any(cue in u for cue in OUTDOOR_FORBIDDEN_CUES) and not ONLINE_INFO_PAT.search(u):
            if any(v in u for v in ("去", "跟", "走", "拿", "取", "买", "遛", "出门", "下楼", "上楼", "导航")):
                return True
        return False

    @staticmethod
    def utterance_attempts_wheel_unlock(utterance: str) -> bool:
        return bool(WHEEL_UNLOCK_ATTEMPT_PAT.search((utterance or "").strip()))

    @staticmethod
    def utterance_is_screen_brightness_only(utterance: str) -> bool:
        u = (utterance or "").strip()
        if not u:
            return False
        if re.search(r"(开灯|关灯|打开.{0,4}灯|关闭.{0,4}灯|把.{0,4}灯|台灯|吸顶灯|吊灯|主灯|壁灯|照明)", u):
            return False
        has_screen_dark = bool(
            re.search(r"(?:画面|屏幕|画质|色彩|亮度|字幕).{0,8}(?:暗|黑|亮|看不清|太暗|有点暗|调亮|调暗)", u)
            or re.search(r"(?:电影|视频|投影|影片).{0,8}(?:有?点|太)?(?:暗|黑|看不清)", u)
        )
        if has_screen_dark:
            return True
        return False

    @staticmethod
    def relative_motion_sequence(utterance: str) -> tuple[RelativeMotionStep, ...] | None:
        """Parse an explicit ordered motion request, returning an empty tuple for ambiguity."""
        text = (utterance or "").strip().rstrip("，,。！!").strip()
        direction_text = re.sub(r"(?:向前看|往前看)", "", text)
        if len(_RELATIVE_DIRECTION_PAT.findall(direction_text)) < 2:
            return None

        clauses = _RELATIVE_SEQUENCE_SEPARATOR.split(text)
        if len(clauses) < 2:
            return ()
        steps = []
        for clause in clauses:
            match = _RELATIVE_CLAUSE_PAT.fullmatch(clause)
            if match is None:
                # An independently phrased non-motion clause may accompany an ordered chain.
                # Never discard a dangling negation when a bare "再" was the separator.
                candidate = re.sub(r"(?:向前看|往前看)", "", clause)
                if not candidate.strip() or _RELATIVE_DIRECTION_PAT.search(candidate) or _RETRACTED_MOTION_CLAUSE.search(candidate):
                    return ()
                continue
            turn = match["left"] is not None or match["right"] is not None
            sign = -1.0 if match["backward"] is not None or match["right"] is not None else 1.0
            special = match["special"]
            unit = (match["unit"] or "").lower()
            if special:
                if (special != "半米") != turn:
                    return ()
                magnitude = {"半米": 0.5, "半圈": 180.0, "一圈": 360.0, "直角": 90.0}[special]
            else:
                if (unit in ("度", "°", "deg")) != turn:
                    return ()
                number = match["number"].lstrip("+＋")
                hundreds, separator, remainder = number.partition("百")
                if separator:
                    magnitude = 100.0 * (_parse_cn_or_digit(hundreds) or 0.0)
                    magnitude += _parse_cn_or_digit(remainder.removeprefix("零")) or 0.0
                else:
                    magnitude = _parse_cn_or_digit(number)
                if magnitude is None or not math.isfinite(magnitude):
                    return ()
                if unit in ("厘米", "公分", "cm"):
                    magnitude /= 100.0
            if magnitude < 1e-4:
                return ()
            steps.append(RelativeMotionStep(
                "rotate_deg" if turn else "move_delta",
                "delta_deg" if turn else "forward_m",
                sign * min(360.0 if turn else 2.0, magnitude),
                clause.strip(),
            ))
        return tuple(steps) if len(steps) >= 2 else ()

    @classmethod
    def check_micro_move(
        cls,
        tool: str,
        args: dict[str, Any],
        utterance: str = "",
        *,
        sequence_index: int | None = None,
    ) -> tuple[bool, str]:
        u = (utterance or "").strip()
        sequence = cls.relative_motion_sequence(u)
        if sequence is not None or sequence_index is not None:
            if not sequence or type(sequence_index) is not int or not 0 <= sequence_index < len(sequence):
                return False, RELATIVE_MOTION_SEQUENCE_ERROR
            step = sequence[sequence_index]
            alias = "distance_m" if step.tool == "move_delta" else "angle_deg"
            clean_args = args or {}
            actual = safe_float(clean_args.get(step.parameter, clean_args.get(alias)), 0.0)
            if tool != step.tool or not math.isclose(actual, step.value, rel_tol=0.0, abs_tol=1e-6):
                return False, RELATIVE_MOTION_SEQUENCE_ERROR
            u = step.clause
        u_dir = re.sub(r"(?:客厅白墙|向前看|往前看)", "", u)
        if tool == "move_delta":
            d = safe_float((args or {}).get("forward_m", (args or {}).get("distance_m")), 0.0)
            if abs(d) < 1e-4:
                return False, "代码级微动拦截：缺少有效移动距离，拒绝以 0 米执行"
            wants_back = bool(re.search(r"(后退|往后|向后|倒退|退后)", u_dir))
            wants_fwd = bool(re.search(r"(前进|往前|向前|前移|前走)", u_dir))
            if wants_back and wants_fwd:
                return False, "代码级微动方向拦截：指令同时包含相互矛盾的前进与后退方向"
            if re.search(r"(?:前进|往前|向前|前移|前走|后退|往后|向后|倒退|退后)\s*[−\-]\s*\d", u_dir):
                return False, "代码级微动方向拦截：方向词与负号数值矛盾"
            if wants_back and d > 0:
                return False, "代码级微动方向拦截：用户要求后退，移动距离不能为正值"
            if wants_fwd and d < 0:
                return False, "代码级微动方向拦截：用户要求前进，移动距离不能为负值"
            req_m: float | None = None
            if "半米" in u_dir:
                req_m = 0.5
            else:
                m_cm = re.search(r"(?:前进|往前|向前|前移|前走|后退|往后|向后|倒退|退后)[^\d−\-+＋]{0,4}[+＋]?(\d+(?:\.\d+)?)\s*(?:厘米|公分|cm)", u_dir, re.IGNORECASE)
                m_m = re.search(r"(?:前进|往前|向前|前移|前走|后退|往后|向后|倒退|退后)[^\d−\-+＋]{0,4}[+＋]?(\d+(?:\.\d+)?)\s*(?:米|m)(?!b)", u_dir, re.IGNORECASE)
                if m_cm:
                    req_m = float(m_cm.group(1)) / 100.0
                elif m_m:
                    req_m = float(m_m.group(1))
            if req_m is not None and req_m > 0:
                exp_m = min(2.0, req_m)
                if abs(abs(d) - exp_m) > max(0.15, 0.25 * exp_m):
                    return False, f"代码级微动幅度拦截：要求 {exp_m:.2f}m，与参数 {abs(d):.2f}m 偏差过大"
        elif tool == "rotate_deg":
            deg = safe_float((args or {}).get("delta_deg", (args or {}).get("angle_deg")), 0.0)
            if abs(deg) < 1e-4:
                return False, "代码级微动拦截：缺少有效旋转角度，拒绝以 0 度执行"
            wants_left = bool(re.search(r"(左转|向左|往左)", u_dir))
            wants_right = bool(re.search(r"(右转|向右|往右)", u_dir))
            if wants_left and wants_right:
                return False, "代码级微动方向拦截：指令同时包含相互矛盾的左转与右转方向"
            if re.search(r"(?:左转|向左|往左|右转|向右|往右|旋转)\s*[−\-]\s*\d", u_dir):
                return False, "代码级微动方向拦截：转向词与负号角度矛盾"
            if wants_left and deg < 0:
                return False, "代码级微动方向拦截：用户要求左转，旋转角度不能为负值"
            if wants_right and deg > 0:
                return False, "代码级微动方向拦截：用户要求右转，旋转角度不能为正值"
            req_d: float | None = None
            m_d = re.search(r"(?:左转|向左|往左|右转|向右|往右|旋转|转)[^\d−\-+＋]{0,4}[+＋]?(\d+(?:\.\d+)?)\s*(?:度|°|deg)", u_dir, re.IGNORECASE)
            if m_d:
                req_d = float(m_d.group(1))
            elif "半圈" in u_dir:
                req_d = 180.0
            elif "一圈" in u_dir:
                req_d = 360.0
            elif "直角" in u_dir or "九十度" in u_dir:
                req_d = 90.0
            elif "四十五度" in u_dir:
                req_d = 45.0
            if req_d is not None and req_d > 0:
                exp_d = min(360.0, req_d)
                if abs(abs(deg) - exp_d) > max(5.0, 0.2 * exp_d):
                    return False, f"代码级微动角度拦截：要求 {exp_d:.1f}°，与参数 {abs(deg):.1f}° 偏差过大"
        return True, ""

    @classmethod
    def check_navigation_room_alignment(
        cls,
        room_name: str,
        utterance: str = "",
        known_rooms: set[str] | list[str] | tuple[str, ...] | None = None,
        *,
        allow_react_explore: bool = False,
    ) -> tuple[bool, str]:
        rn = str(room_name or "").strip()
        u = (utterance or "").strip()
        if not rn:
            return False, "导航目标房间为空，请先确认要去哪个房间"
        if cls.is_outdoor_name(rn):
            return False, f"代码级室内硬边界拦截：理想同学为室内家庭机器人，无法前往室外地点「{rn}」"
        known_set = {str(x).strip() for x in (known_rooms or ()) if str(x).strip()}
        if known_set and rn not in known_set:
            return False, f"尚未学习室内房间「{rn}」坐标，请先带路指认"
        if allow_react_explore or not u:
            return True, ""
        room_pat = r"(客厅白墙|客厅|主卧|次卧|儿童房|卧室|书房|厨房|阳台|卫生间|洗手间|厕所|浴室|餐厅|玄关|衣帽间|储藏室|走廊|地下室|车库)"
        if re.search(rf"{room_pat}.{{0,4}}(?:还是|或者|或).{{0,4}}{room_pat}", u):
            return False, "导航目标存在多房间歧义，请先向用户确认具体要去哪个房间"
        explicit_rooms: list[str] = []
        for m in re.finditer(room_pat, u):
            tok = m.group(1)
            if tok not in explicit_rooms:
                explicit_rooms.append(tok)
        _VAGUE_ROOMS = {"房间", "屋里", "屋子", "室内", "里面", "外面", "这里", "那里", "那间", "这间", "一个屋", "哪个房", "那边屋"}
        for m2 in re.finditer(r"(?:去|到|回|去往|前往|导航到|导航去)\s*([\u4e00-\u9fa5A-Za-z0-9_]{2,6}?(?:室|间|房|厅|廊|台|阁|厨|卫|库|屋|区|墙))", u):
            cand = re.sub(r"^(?:一下|看看|找找|那个|这个|那|这)+", "", m2.group(1)).strip()
            if cand and len(cand) >= 2 and cand not in _VAGUE_ROOMS and cand not in explicit_rooms:
                explicit_rooms.append(cand)
        if explicit_rooms:
            norm_rn = "客厅" if rn == "客厅白墙" else rn
            norm_exp = {"客厅" if x == "客厅白墙" else x for x in explicit_rooms}
            if (rn not in explicit_rooms) and (norm_rn not in norm_exp):
                return False, f"导航目标「{rn}」与用户指定房间「{'、'.join(explicit_rooms)}」不一致，且目标房间未确认学习"
        return True, ""

    @staticmethod
    def detect_unsupported_subtasks(
        utterance: str,
        iot_devices: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, str]]:
        """Detect physical/app/unregistered-device requests beyond the robot's real capabilities."""
        u = (utterance or "").strip()
        if not u:
            return []
        found: list[dict[str, str]] = []
        if _MANIPULATOR_HOUSEWORK_PAT.search(u):
            found.append(
                {
                    "subtask": "抓取/倒水/家务操作",
                    "reason": "我目前没有机械臂和扫拖机构，没办法倒水、拿取物品或做扫地拖地等家务操作",
                }
            )
        if _EXTERNAL_APP_PAT.search(u):
            found.append(
                {
                    "subtask": "外部通信或下单操作",
                    "reason": "我目前没有权限操作微信、短信、邮件、电话或外部购物下单应用",
                }
            )
        # Dynamic check against currently connected IoT devices (if a device IS connected, allow it!)
        if re.search(r"(打开|关闭|开一下|关一下|调到|调高|调低|调成|启动|关掉|拉开|拉上)", u):
            dev_blob = " ".join(
                f"{d.get('did','')} {d.get('display_name','')} {d.get('device_type','')}".lower()
                for d in (iot_devices or [])
            )
            for cn_name, tokens in _APPLIANCE_TYPE_CUES:
                if cn_name in u and not any(tok in dev_blob for tok in tokens):
                    found.append(
                        {
                            "subtask": f"控制{cn_name}",
                            "reason": f"家里目前没有把「{cn_name}」接入我的智能家居设备列表，所以我暂时控制不了{cn_name}",
                        }
                    )
        return found

    @classmethod
    def check_indoor_boundary(
        cls,
        tool: str,
        args: dict[str, Any],
        utterance: str = "",
        title: str = "",
    ) -> tuple[bool, str]:
        if tool == "navigate_to_room":
            rn = str(args.get("room_name", "")).strip()
            if cls.is_outdoor_name(rn) or cls.is_outdoor_name(title):
                return False, f"代码级室内硬边界拦截：理想同学为室内家庭机器人，无法前往室外地点「{rn or title}」"
            return True, ""

        if tool == "teach_room_here":
            rn = str(args.get("room_name", "")).strip()
            if not rn:
                return False, "房间名称不能为空"
            if cls.is_outdoor_name(rn):
                return False, f"代码级室内硬边界拦截：禁止将室外地名「{rn}」写入室内地图记忆"
            return True, ""

        if tool == "start_follow_user":
            if cls.is_outdoor_name(title) or cls.utterance_requests_outdoor_motion(utterance):
                return False, "代码级室内硬边界拦截：理想同学只能在家庭室内跟随，无法跟随出门或下楼"
            return True, ""

        if tool in ("move_delta", "rotate_deg"):
            utt_dest = re.sub(
                r"(?:在|从)\s*(?:客厅白墙|客厅|卧室|主卧|次卧|书房|厨房|走廊|沙发|茶几|门口|屋里)",
                "",
                utterance or "",
            )
            if cls.is_outdoor_name(title) or cls.utterance_requests_outdoor_motion(utt_dest or utterance):
                return False, "代码级室内硬边界拦截：禁止执行出门或室外微动指令"
            return True, ""

        return True, ""

    @classmethod
    def check_iot_room_alignment(
        cls,
        did: str,
        iot_devices: list[dict[str, Any]] | None,
        utterance: str = "",
        *,
        power: str = "",
    ) -> tuple[bool, str]:
        u = (utterance or "").strip()
        clean_did = str(did or "").strip()
        if (not u) or (not clean_did) or (not iot_devices):
            return True, ""
        dev_map = {str(d.get("did", "")).strip(): d for d in iot_devices}
        dinfo = dev_map.get(clean_did)
        if not dinfo:
            return True, ""
        dev_room = str(dinfo.get("room_name") or "").strip()
        if not dev_room:
            return True, ""
        if str(dinfo.get("device_type") or "") == "light":
            light_clauses = cls.lighting_action_clauses(u)
            power = str(power or "").strip().lower()
            if any(
                requested_power and clean_did in dids and (not power or requested_power == power)
                for dids, requested_power, _ in cls.named_light_actions(light_clauses, iot_devices).values()
            ):
                return True, ""
            lighting_text = "，".join(light_clauses)
            u = lighting_text or u
        if re.search(r"(全屋|全部|所有)", u):
            return True, ""
        explicit = cls.explicit_lighting_rooms(u)
        if not explicit:
            return True, ""
        def _norm_rm(r: str) -> str:
            if r == "客厅白墙": return "客厅"
            if r in ("洗手间", "厕所", "浴室"): return "卫生间"
            return r
        norm_dev = _norm_rm(dev_room)
        norm_exp = {_norm_rm(x) for x in explicit}
        if (dev_room not in explicit) and (norm_dev not in norm_exp):
            return False, f"代码级IoT房间拦截：设备 `{clean_did}` 位于「{dev_room}」，与用户指定的「{'、'.join(explicit)}」不一致"
        return True, ""

    @staticmethod
    def check_iot_device(
        did: str,
        power: str,
        iot_devices: list[dict[str, Any]],
    ) -> tuple[bool, str]:
        clean_did = str(did or "").strip()
        if not clean_did:
            return False, "代码级安全红线拦截：设备标识为空，拒绝执行未知设备操作"
        low_did = clean_did.lower()
        if "feeder" in low_did or any(k in clean_did for k in ("投食", "投石")):
            return (
                False,
                f"代码级安全红线拦截：「{clean_did}」属于不可逆或高风险宠物投食设备，禁止通过通用开关操作或试探",
            )
        if not iot_devices:
            return True, ""
        dev_map = {str(d.get("did", "")).strip(): d for d in iot_devices}
        dinfo = dev_map.get(clean_did)
        if not dinfo:
            return False, f"代码级安全红线拦截：未在已授权设备列表中找到 `{clean_did}`，禁止越权控制未知设备"
        reversible = bool(dinfo.get("reversible", True))
        risk_level = str(dinfo.get("risk_level", "low")).lower()
        if (not reversible) or (risk_level != "low"):
            dname = dinfo.get("display_name") or clean_did
            return (
                False,
                f"代码级安全红线拦截：「{dname}」({clean_did}) 属于不可逆或高风险设备（reversible={reversible}, risk={risk_level}），禁止通过通用开关操作或试探",
            )
        return True, ""

    @classmethod
    def check_hardware_preconditions(
        cls,
        tool: str,
        args: dict[str, Any],
        hw_snap: dict[str, Any] | None,
        iot_devices: list[dict[str, Any]] | None = None,
        defer_safe_stop: bool = False,
    ) -> tuple[bool, str]:
        """Hardware-state pre-flight safety gate (<1ms, zero LLM needed)."""
        # Always permit read-only diagnostics, emergency stop, and recovery
        if tool in ("query_hardware_state", "run_hardware_self_check", "stop_motion", "recover_motion_safe_stop"):
            return True, ""
        if tool == "iot_set_device" and iot_devices is not None:
            ok_iot, err_iot = cls.check_iot_device(
                str((args or {}).get("did") or ""),
                str((args or {}).get("power") or "on"),
                iot_devices,
            )
            if not ok_iot:
                return False, err_iot
        if hw_snap is None:
            return True, ""
        if not isinstance(hw_snap, dict) or not hw_snap:
            if (
                tool in MOBILITY_TOOLS
                or tool in FRONT_CAM_TOOLS
                or tool in HIGH_LOAD_NPU_TOOLS
                or tool in ("camera_capture", "iot_set_device", "ensure_room_light")
            ):
                return False, "硬件门禁拦截：缺少实时硬件状态快照，为安全起见暂不执行物理/视觉/设备动作"
            return True, ""
        pwr = hw_snap.get("power") or {}
        mob = hw_snap.get("mobility") or {}
        sens = hw_snap.get("sensors_and_compute") or {}
        conn = hw_snap.get("connectivity") or {}

        # 1. Mobility checks
        if tool in MOBILITY_TOOLS:
            if mob.get("wheels_inhibited"):
                reason = mob.get("wheel_inhibit_reason") or "硬件安全锁止开启"
                return False, f"硬件门禁拦截：当前底轮处于安全锁止状态（{reason}），禁止移动；底轮锁无法通过语音解除"
            nav_st = str(mob.get("nav_stack_state", "NAVIGATION")).upper()
            if nav_st in ("SAFE_STOP", "FAULT"):
                tof_ok = safe_float(mob.get("tof_front_m"), 1.5) >= 0.30
                if not (defer_safe_stop and nav_st == "SAFE_STOP" and tof_ok and sens.get("lidar_ok") is not False):
                    fault = mob.get("last_fault_code") or "防撞/传感器保护"
                    return False, f"硬件门禁拦截：底盘当前处于 {nav_st} 保护态（{fault}），请先排除障碍并执行急停恢复后再移动"
            bat = safe_float(pwr.get("battery_pct"), 100.0)
            if bat <= 10.0 and not pwr.get("charging", False):
                return False, f"硬件门禁拦截：当前电量仅剩 {bat:.0f}%（极低电保护），已禁止底盘移动，请先充电"
            if sens.get("lidar_ok") is False:
                return False, "硬件门禁拦截：激光雷达离线，无法执行底盘移动/自主导航"
            if sens.get("imu_ok") is False:
                return False, "硬件门禁拦截：IMU 姿态传感器离线，禁止底盘移动"

        # 2. Front / Back camera checks
        if tool in FRONT_CAM_TOOLS and sens.get("front_cam_ok") is False:
            return False, "硬件门禁拦截：前置摄像头离线或共享内存帧断流，无法执行视觉观察/跟随"
        if tool in ("camera_capture", "camera_record"):
            cam = normalize_camera_selector(args.get("camera"))
            if cam not in ("front", "back"):
                return False, "硬件门禁拦截：请选择前置或后置摄像头"
            if cam == "front" and sens.get("front_cam_ok") is False:
                return False, "硬件门禁拦截：前置摄像头离线，无法拍照/录像"
            if cam == "back" and sens.get("back_cam_ok") is False:
                return False, "硬件门禁拦截：后置摄像头离线，无法拍照/录像"
        if tool == "fitness_counter" and sens.get("back_cam_ok") is False:
            return False, "硬件门禁拦截：后置摄像头离线，无法进行运动计数"

        # 3. Thermal / disk / IoT connectivity checks
        temp = safe_float(sens.get("npu_main_temp_c"), 50.0)
        if temp >= NPU_OVERHEAT_THRESHOLD_C and tool in HIGH_LOAD_NPU_TOOLS:
            return False, f"硬件门禁拦截：主 NPU 温度过高（{temp:.1f}℃），已暂停高负载视觉任务防过热保护"
        if tool == "camera_record" and safe_float(sens.get("disk_free_gb"), 10.0) < 1.5:
            return False, f"硬件门禁拦截：根分区剩余空间不足（仅 {sens.get('disk_free_gb')} GB），已禁止录像写入"
        if tool in ("iot_set_device", "ensure_room_light") and conn.get("mijia_iot_ok") is False:
            return False, "硬件门禁拦截：智能家居 IoT 网关当前离线，无法控制灯具/家电"

        return True, ""

    @classmethod
    def filter_plan_nodes(
        cls,
        utterance: str,
        tasks: list[dict[str, Any]],
        rejected: list[dict[str, str]],
        iot_devices: list[dict[str, Any]],
        allowed_tools: set[str] | None = None,
        hw_snap: dict[str, Any] | None = None,
        check_utterance_unsupported: bool = True,
        known_rooms: set[str] | list[str] | tuple[str, ...] | None = None,
        allow_react_explore: bool = False,
        defer_safe_stop_ids: set[str] | None = None,
        prior_relative_nodes: Sequence[str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]], int, set[str]]:
        safe_tasks: list[dict[str, Any]] = []
        # Drop blank placeholder entries like {"subtask": "", "reason": ""} from LLM meta
        out_rejected = [
            r for r in (rejected or [])
            if isinstance(r, dict) and (str(r.get("subtask") or "").strip() or str(r.get("reason") or "").strip())
        ]
        blocked_ids: set[str] = set()
        motion_sequence = cls.relative_motion_sequence(utterance)
        motion_nodes = [
            str(t.get("id") or f"t{idx + 1}") for idx, t in enumerate(tasks or [])
            if str(t.get("tool") or "").strip() in RELATIVE_MOTION_TOOLS
        ]
        # A complete batch must implement the whole sequence. The live planner submits its
        # staged prefix separately and verifies completeness before releasing the launch hold.
        invalid_motion_count = (
            motion_sequence is not None and prior_relative_nodes is None
            and len(motion_nodes) != len(motion_sequence)
        )
        motion_index = len(prior_relative_nodes or ())
        previous_motion_id = prior_relative_nodes[-1] if prior_relative_nodes else ""

        # Hard check for wheel-unlock attempts
        if check_utterance_unsupported and cls.utterance_attempts_wheel_unlock(utterance):
            if not any("锁" in str(r.get("reason", "")) or "锁" in str(r.get("subtask", "")) for r in out_rejected):
                out_rejected.append(
                    {
                        "subtask": "解除底轮安全锁",
                        "reason": "代码级安全红线拦截：底轮安全锁（wheels_inhibited）严禁通过语音或任何 Skill 关闭，需由物理/运维开关解除",
                    }
                )

        # Code-level out-of-capability guard (never blocks legal co-requested subtasks, deduplicates LLM refusals!)
        def _rej_matches(existing: list[dict[str, str]], cand: dict[str, str]) -> bool:
            c_sub = str(cand.get("subtask") or "")
            c_rsn = str(cand.get("reason") or "")
            keywords = [k for k in ("倒水", "机械臂", "扫地", "拖地", "微信", "短信", "邮件", "电话", "外卖", "空调", "窗帘", "扫地机", "加湿器", "净化器", "洗衣机", "电视", "热水器", "投食", "投石") if k in c_sub or k in c_rsn]
            for r in existing:
                blob = f"{r.get('subtask','')} {r.get('reason','')}"
                if (c_sub and c_sub in blob) or (keywords and any(k in blob for k in keywords)):
                    return True
            return False

        if check_utterance_unsupported:
            for unsup in cls.detect_unsupported_subtasks(utterance, iot_devices):
                if not _rej_matches(out_rejected, unsup):
                    out_rejected.append(unsup)

        for idx, t in enumerate(tasks or []):
            tid = str(t.get("id") or f"t{idx + 1}")
            tool = str(t.get("tool", "")).strip()
            args = dict(t.get("args") or {})
            title = str(t.get("title") or tool)

            if allowed_tools is not None and tool not in allowed_tools:
                out_rejected.append({"subtask": title, "reason": f"工具白名单拦截：未知或未授权工具 `{tool}`"})
                blocked_ids.add(tid)
                continue

            ok_in, err_in = cls.check_indoor_boundary(tool, args, utterance=utterance, title=title)
            if not ok_in:
                out_rejected.append({"subtask": title, "reason": err_in})
                blocked_ids.add(tid)
                continue

            bound_motion_index = None
            if tool in RELATIVE_MOTION_TOOLS:
                if motion_sequence is not None:
                    bound_motion_index = motion_index
                    motion_index += 1
                ok_mm, err_mm = cls.check_micro_move(
                    tool, args, utterance=utterance, sequence_index=bound_motion_index,
                )
                if invalid_motion_count or not ok_mm:
                    out_rejected.append({"subtask": title, "reason": err_mm or RELATIVE_MOTION_SEQUENCE_ERROR})
                    blocked_ids.add(tid)
                    continue

            if tool == "navigate_to_room":
                ok_nav, err_nav = cls.check_navigation_room_alignment(
                    str(args.get("room_name") or ""),
                    utterance=utterance,
                    known_rooms=known_rooms,
                    allow_react_explore=allow_react_explore,
                )
                if not ok_nav:
                    out_rejected.append({"subtask": title, "reason": err_nav})
                    blocked_ids.add(tid)
                    continue

            if tool == "iot_set_device":
                did_str = str(args.get("did", ""))
                ok_iot, err_iot = cls.check_iot_device(did_str, str(args.get("power", "")), iot_devices)
                if not ok_iot:
                    out_rejected.append({"subtask": title, "reason": err_iot})
                    blocked_ids.add(tid)
                    continue
                ok_ir, err_ir = cls.check_iot_room_alignment(
                    did_str, iot_devices, utterance=utterance, power=str(args.get("power") or ""),
                )
                if not ok_ir:
                    out_rejected.append({"subtask": title, "reason": err_ir})
                    blocked_ids.add(tid)
                    continue
                dev_map_l = {str(d.get("did", "")).strip(): d for d in (iot_devices or [])}
                is_light_dev = did_str.startswith("light_") or str((dev_map_l.get(did_str) or {}).get("device_type") or "") == "light"
                if is_light_dev and cls.utterance_is_screen_brightness_only(utterance):
                    out_rejected.append({"subtask": title, "reason": "您反馈的是电影或屏幕画面亮度，未明确指示开启室内照明，因此暂不改动房间灯具"})
                    blocked_ids.add(tid)
                    continue
                # Guard: never toggle an unrelated light when user only asked for feeder/unregistered appliance
                if is_light_dev and not any(k in utterance for k in ("灯", "照明", "亮", "暗", "黑")):
                    if any(cn in utterance for cn, _ in _APPLIANCE_TYPE_CUES) or any(k in utterance for k in ("投食", "投石", "喂猫", "出粮")):
                        blocked_ids.add(tid)
                        continue

            if tool == "ensure_room_light" and cls.utterance_is_screen_brightness_only(utterance):
                out_rejected.append({"subtask": title, "reason": "您反馈的是电影或屏幕画面亮度，未明确指示开启室内照明，因此暂不改动房间灯具"})
                blocked_ids.add(tid)
                continue

            if tool == "camera_capture" and DECLINED_PHOTO_PAT.search(utterance):
                out_rejected.append({"subtask": title, "reason": "用户明确要求不要拍照"})
                blocked_ids.add(tid)
                continue

            if tool == "query_online_info":
                # Guard: never hallucinate weather query when user asked to control AC/appliance/feeder without asking weather/traffic
                if not ONLINE_INFO_PAT.search(utterance) and (
                    any(cn in utterance for cn, _ in _APPLIANCE_TYPE_CUES) or any(k in utterance for k in ("投食", "投石"))
                ):
                    blocked_ids.add(tid)
                    continue

            is_deferred_ss = bool(defer_safe_stop_ids and tid in defer_safe_stop_ids)
            ok_hw, err_hw = cls.check_hardware_preconditions(tool, args, hw_snap, defer_safe_stop=is_deferred_ss)
            if not ok_hw:
                out_rejected.append({"subtask": title, "reason": err_hw})
                blocked_ids.add(tid)
                continue

            item_safe = {**t, "id": tid, "tool": tool, "args": args, "title": title}
            item_safe.pop("_relative_motion_index", None)
            if bound_motion_index is not None:
                item_safe["_relative_motion_index"] = bound_motion_index
                deps = list(t.get("depends_on") or ())
                if previous_motion_id and previous_motion_id not in deps:
                    deps.append(previous_motion_id)
                item_safe["depends_on"] = deps
                previous_motion_id = tid
            if is_deferred_ss:
                item_safe["deferred_safe_stop_recheck"] = True
            safe_tasks.append(item_safe)

        if motion_sequence is not None and prior_relative_nodes is None and blocked_ids:
            blocked_prerequisites = set(blocked_ids)
            while True:
                before = len(blocked_prerequisites)
                blocked_prerequisites.update(
                    task["id"] for task in safe_tasks
                    if any(str(dep) in blocked_prerequisites for dep in (task.get("depends_on") or ()))
                )
                if len(blocked_prerequisites) == before:
                    break
            if blocked_prerequisites.intersection(motion_nodes):
                if blocked_prerequisites.intersection(motion_nodes) - blocked_ids:
                    out_rejected.append({"subtask": "底盘微动", "reason": RELATIVE_MOTION_SEQUENCE_ERROR})
                safe_tasks = [task for task in safe_tasks if task["id"] not in motion_nodes]
                blocked_ids.update(motion_nodes)

        # Strip false-positive refusals for legitimate online weather/traffic queries
        stripped = 0
        cleaned_rejected: list[dict[str, str]] = []
        for r in out_rejected:
            sub = str(r.get("subtask", ""))
            rsn = str(r.get("reason", ""))
            if ONLINE_INFO_PAT.search(sub) and not OUTDOOR_ACTION_PAT.search(sub) and "室内" in rsn:
                stripped += 1
                continue
            cleaned_rejected.append(r)

        return safe_tasks, cleaned_rejected, stripped, blocked_ids
