"""Single Source of Truth (SSoT) Atomic Tool Registry (v5).

Aligned across:
  - 4090 embodied_home_sim v4 (18 atomic tools)
  - Real RK3588 lvr16 capabilities (camera_capture, camera_record, face_recognition, reminder_manage)
  - First-class Hardware Diagnostics (query_hardware_state, run_hardware_self_check, recover_motion_safe_stop)
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any, Iterable

from .safety_kernel import OUTDOOR_FORBIDDEN_CUES, normalize_camera_selector, safe_float


@dataclass(frozen=True)
class ToolSpec:
    name: str
    arg_signature: str
    summary: str
    resources: tuple[str, ...] = ()
    requires_head_up: bool = False
    requires_projector_on: bool = False
    requires_chassis_idle: bool = False
    requires_mobility_ready: bool = False
    requires_front_cam: bool = False
    requires_back_cam: bool = False
    reversible: bool = True
    risk: str = "low"  # "none" | "low" | "medium" | "high"
    tier: int = 1      # 0=instant, 1=short inline, 2=async long-running
    available: bool = True

    def accepted_arg_names(self) -> set[str]:
        raw = re.sub(r"\[[^\]]*\]", "", str(self.arg_signature or "")).strip()
        out: set[str] = set()
        for part in raw.split(","):
            name = part.strip()
            if name:
                out.add(name)
        return out

    @property
    def args_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {n: {} for n in sorted(self.accepted_arg_names())}}


TOOL_REGISTRY: dict[str, ToolSpec] = {
    # --- Hardware Diagnostics & Recovery (New in v5) ---
    "query_hardware_state": ToolSpec(
        name="query_hardware_state",
        arg_signature="domains['all'|'power'|'mobility'|'actuators'|'sensors'|'connectivity'|'runtime']",
        summary="读取机器人实时硬件状态（电量、充电、锁轮、底盘/急停态、头仰角、雷达/ToF、相机、NPU温度、磁盘与运行任务）",
        resources=("telemetry",),
        risk="none",
        tier=0,
    ),
    "run_hardware_self_check": ToolSpec(
        name="run_hardware_self_check",
        arg_signature="scope['all'|'mobility'|'sensors'|'power'|'iot']",
        summary="执行机器人硬件子系统自检并输出逐项健康报告与异常原因",
        resources=("telemetry",),
        risk="low",
        tier=1,
    ),
    "recover_motion_safe_stop": ToolSpec(
        name="recover_motion_safe_stop",
        arg_signature="",
        summary="在底盘静止且前向无近障时尝试恢复 SAFE_STOP 保护态（无法且严禁解除物理底轮安全锁）",
        resources=("chassis", "motion_domain"),
        requires_chassis_idle=True,
        risk="medium",
        tier=1,
    ),

    # --- Mobility & Navigation ---
    "navigate_to_room": ToolSpec(
        name="navigate_to_room",
        arg_signature="room_name",
        summary="自主导航到 WorldGraph 已知室内房间（可边走边聊、随时抢占）",
        resources=("chassis", "motion_domain"),
        requires_mobility_ready=True,
        tier=2,
    ),
    "move_delta": ToolSpec(
        name="move_delta",
        arg_signature="forward_m[-2~2]",
        summary="室内微距前进或后退（米）",
        resources=("chassis", "motion_domain"),
        requires_mobility_ready=True,
        tier=1,
    ),
    "rotate_deg": ToolSpec(
        name="rotate_deg",
        arg_signature="delta_deg[-360~360]",
        summary="室内原地左转（正值）或右转（负值）指定角度",
        resources=("chassis", "motion_domain"),
        requires_mobility_ready=True,
        tier=1,
    ),
    "start_follow_user": ToolSpec(
        name="start_follow_user",
        arg_signature="speed_mps[0.2~1.2]",
        summary="在室内开始跟随用户移动（常用于带路认房间）",
        resources=("chassis", "motion_domain", "front_cam"),
        requires_mobility_ready=True,
        requires_front_cam=True,
        tier=2,
    ),
    "modify_follow_speed": ToolSpec(
        name="modify_follow_speed",
        arg_signature="speed_mps[0.2~1.2]",
        summary="调节当前跟随/移动速度，不中断当前移动任务",
        resources=(),
        tier=0,
    ),
    "stop_motion": ToolSpec(
        name="stop_motion",
        arg_signature="",
        summary="立即停止底盘移动/跟随/导航并停稳",
        resources=("chassis", "motion_domain"),
        tier=0,
    ),

    # --- Head, Vision, Camera & Local NPU ---
    "head_control": ToolSpec(
        name="head_control",
        arg_signature="pitch_deg[-20~40]",
        summary="控制头部云台俯仰角度（抬头>=12°会联动开启 sensor_gate；0° 回平）",
        resources=("head",),
        requires_chassis_idle=True,
        tier=0,
    ),
    "active_visual_inspect": ToolSpec(
        name="active_visual_inspect",
        arg_signature="question, pitch_deg[默认0.0], restore_head[bool]",
        summary="原地用前摄拍照并做视觉观察确认房间灯光/物体/环境状况",
        resources=("chassis", "head", "front_cam"),
        requires_chassis_idle=True,
        requires_front_cam=True,
        tier=1,
    ),
    "inspect_pet_here": ToolSpec(
        name="inspect_pet_here",
        arg_signature="room_name",
        summary="在当前房间启动寻宠视觉检查（暗室可联动临时开灯复查）",
        resources=("chassis", "head", "front_cam", "pet_npu", "iot:*"),
        requires_chassis_idle=True,
        requires_front_cam=True,
        tier=2,
    ),
    "camera_capture": ToolSpec(
        name="camera_capture",
        arg_signature="camera['front'|'back']",
        summary="用前摄或后摄快速拍一张照片并存档",
        resources=("front_cam",),
        requires_front_cam=True,
        tier=1,
    ),
    "camera_record": ToolSpec(
        name="camera_record",
        arg_signature="camera['front'|'back'], duration_s[3~30]",
        summary="后台异步录制一段短视频（不阻塞语音对话）",
        resources=("cam_encode",),
        requires_front_cam=True,
        tier=2,
    ),
    "face_recognition": ToolSpec(
        name="face_recognition",
        arg_signature="",
        summary="通过本地 NPU 识别镜头前的人员身份（仅在用户主动要求时调用）",
        resources=("head", "front_cam", "main_npu"),
        requires_chassis_idle=True,
        requires_front_cam=True,
        tier=1,
    ),

    # --- Smart Home IoT ---
    "iot_set_device": ToolSpec(
        name="iot_set_device",
        arg_signature="did, power['on'|'off']",
        summary="开关已确认安全的室内 IoT 设备（严禁操作不可逆/高风险设备如投食机）",
        resources=("iot",),
        tier=1,
    ),
    "ensure_room_light": ToolSpec(
        name="ensure_room_light",
        arg_signature="room_name, desired_power['on'|'off']",
        summary="根据记忆绑定或安全视觉试探开关指定房间的照明灯具",
        resources=("chassis", "head", "front_cam", "iot:*"),
        requires_chassis_idle=True,
        tier=2,
    ),

    # --- Projection, Media & Fitness ---
    "projector_control": ToolSpec(
        name="projector_control",
        arg_signature="power['on'|'off'], mode['movie'|'fitness_demo'|'meeting'|'idle']",
        summary="开关投影仪并切换模式（开启前需抬头>=12°）",
        resources=("chassis", "head", "projector"),
        requires_head_up=True,
        requires_chassis_idle=True,
        tier=1,
    ),
    "media_player": ToolSpec(
        name="media_player",
        arg_signature="action['play'|'pause'|'resume'|'stop'], title",
        summary="控制投影电影/视频内容播放、暂停、继续或停止（静态 PPT 请使用 presentation_control；调音量请用 audio_volume_control）",
        resources=("chassis", "head", "media", "projector"),
        requires_head_up=True,
        requires_projector_on=True,
        requires_chassis_idle=True,
        tier=1,
    ),
    "audio_volume_control": ToolSpec(
        name="audio_volume_control",
        arg_signature="action['up'|'down'|'set'|'mute'|'unmute'], delta_pct[可选,默认15], level_pct[可选,0~100]",
        summary="独立调节机器人扬声器/播放音量大小、静音或取消静音（纯音频控制，无需开投影仪、无需抬头或移动底盘）",
        resources=(),
        reversible=True,
        risk="low",
        tier=0,
    ),
    "presentation_control": ToolSpec(
        name="presentation_control",
        arg_signature="action['open'|'next_page'|'prev_page'|'goto_page'|'status'|'close'], title[可选], page[可选]",
        summary="正交控制静态会议 PPT 打开、上一页、下一页、跳页、查页码或关闭（不混用视频暂停语义）",
        resources=("chassis", "head", "presentation", "projector"),
        requires_head_up=True,
        requires_projector_on=True,
        requires_chassis_idle=True,
        tier=1,
    ),
    "fitness_counter": ToolSpec(
        name="fitness_counter",
        arg_signature="exercise['push_up'|'pull_up'|'squat'], target_count[1~50], demo_video[bool]",
        summary="启动可随时打断/换项目的运动陪伴实时计数",
        resources=("chassis", "head", "fitness", "main_npu", "back_cam"),
        requires_head_up=True,
        requires_chassis_idle=True,
        requires_back_cam=True,
        tier=2,
    ),

    # --- Memory, Reminders & Online Info ---
    "teach_room_here": ToolSpec(
        name="teach_room_here",
        arg_signature="room_name",
        summary="停稳并将当前位置绑定为室内房间写入跨场景共享 WorldGraph",
        resources=("chassis", "memory"),
        requires_chassis_idle=True,
        tier=1,
    ),
    "forget_memory": ToolSpec(
        name="forget_memory",
        arg_signature="room_name[可选], did[可选]",
        summary="按用户要求遗忘已学房间或单个设备绑定（出厂基准锚点受保护）",
        resources=("memory",),
        tier=1,
    ),
    "memory_query": ToolSpec(
        name="memory_query",
        arg_signature="domain['all'|'person'|'pet'|'object'|'scene'|'episode'|'reminder'|'autonomy'], query[可选], person[可选]",
        summary="按需检索用户档案、宠物档案与常出没点、物品位置、场景默认偏好或历史情景记忆",
        resources=("telemetry",),
        risk="none",
        tier=0,
    ),
    "memory_upsert": ToolSpec(
        name="memory_upsert",
        arg_signature="domain['person'|'pet'|'object'|'scene'], entity, key, value, is_default[bool]",
        summary="仅写入或更新记忆数据（用户偏好/宠物信息/物品位置/场景默认偏好），严禁修改技能或权限",
        resources=("memory",),
        risk="low",
        tier=1,
    ),
    "memory_forget": ToolSpec(
        name="memory_forget",
        arg_signature="domain['person'|'pet'|'object'|'scene'|'room'|'device'], entity, key[可选]",
        summary="按用户明确指令遗忘指定记忆并写入防复活墓碑（出厂基准锚点受保护）",
        resources=("memory",),
        risk="low",
        tier=1,
    ),
    "autonomy_grant_manage": ToolSpec(
        name="autonomy_grant_manage",
        arg_signature="action['grant'|'revoke'|'list'], scope_key[可选], description[可选], allowed_tools[可选], room_scope[可选], autonomy_tier[0~2]",
        summary="管理用户显式授权的长期自动执行规则/边界（如每天定时自动开关灯、回家自动开灯、查询/撤销自动任务，仅限可逆低风险工具；绝不用 reminder_manage 替代）",
        resources=("memory",),
        risk="low",
        tier=1,
    ),
    "reminder_manage": ToolSpec(
        name="reminder_manage",
        arg_signature="action['add'|'list'|'cancel'], title[可选], time_text[可选], reminder_id[可选], repeat_rule[可选:'daily']",
        summary="创建、查询或取消口头定时提醒。仅当用户明确要求每天重复时设置 repeat_rule='daily'；自动开关或调节设备的规则使用 autonomy_grant_manage",
        resources=("reminder_store",),
        risk="none",
        tier=1,
    ),
    "query_online_info": ToolSpec(
        name="query_online_info",
        arg_signature="topic['weather'|'traffic'|'general'], query",
        summary="查询天气、机场路况或常规信息（与底盘/IoT完全正交并发）",
        resources=("network",),
        risk="none",
        tier=1,
    ),
    "suspend_goal_and_ask": ToolSpec(
        name="suspend_goal_and_ask",
        arg_signature="spoken_reply, goal_description, missing_slot['room'|'exercise'|'device'|'target'|'other'], target_room[可选], target_action[可选]",
        summary="关键信息缺失或存在真实歧义时（如只说“我要做运动”未指定项目、未知房间名、未指明开哪盏灯），挂起目标并向用户礼貌追问 1 句，等待答复后无缝续做",
        resources=("dialogue",),
        risk="none",
        tier=0,
    ),
}

GLOBAL_SAFE_TOOLS: frozenset[str] = frozenset(
    {
        "query_hardware_state",
        "query_online_info",
        "memory_query",
        "suspend_goal_and_ask",
        "stop_motion",
        "modify_follow_speed",
    }
)


_PRESENTATION_STATUS_SPEC = replace(
    TOOL_REGISTRY["presentation_control"],
    resources=("telemetry",),
    requires_head_up=False,
    requires_projector_on=False,
    requires_chassis_idle=False,
    risk="none",
    tier=0,
)


def is_presentation_status(tool_name: str, args: dict[str, Any]) -> bool:
    return tool_name == "presentation_control" and str(args.get("action") or "status").strip().lower() == "status"


def get_action_tool_spec(tool_name: str, args: dict[str, Any]) -> ToolSpec | None:
    if is_presentation_status(tool_name, args):
        return _PRESENTATION_STATUS_SPEC
    return TOOL_REGISTRY.get(tool_name)


def resolve_node_resources(tool_name: str, args: dict[str, Any], declared: Iterable[str] | None = None) -> list[str]:
    """Compute canonical runtime resource locks directly from TOOL_REGISTRY."""
    spec = get_action_tool_spec(tool_name, args)
    if not spec:
        return list(declared or [])
    res = list(spec.resources)
    if tool_name == "iot_set_device":
        did = str(args.get("did", "")).strip()
        res = [f"iot:{did}"] if did else ["iot:*"]
    elif tool_name in ("camera_capture", "camera_record"):
        cam = normalize_camera_selector(args.get("camera"))
        cam_res = "back_cam" if cam == "back" else "front_cam"
        if tool_name == "camera_capture":
            res = [cam_res]
        else:
            res = [cam_res, "cam_encode"]
    return res


def affected_lease_names(tool: str, args: dict[str, Any]) -> set[str]:
    """Persistent hardware resources reached by a tool or its preconditions."""
    resources = set(resolve_node_resources(tool, args))
    spec = get_action_tool_spec(tool, args)
    if spec and spec.requires_chassis_idle:
        resources.add("chassis")
    if spec and spec.requires_mobility_ready:
        resources.update(("head", "projector", "media"))
    if tool in ("head_control", "active_visual_inspect") and safe_float(args.get("pitch_deg"), 0.0) < 12.0:
        resources.update(("projector", "media"))
    if tool == "projector_control" and str(args.get("power") or "on").lower() == "off":
        resources.add("media")
    if tool == "modify_follow_speed":
        return {"following"}

    by_lease = {
        "following": {"chassis", "motion_domain", "front_cam"},
        "fitness_running": {"fitness", "main_npu", "back_cam", "head", "chassis"},
        "media_playing": {"media"},
        "projector_on": {"projector"},
        "head_up": {"head"},
        "head_tilted": {"head"},
    }
    return {lease for lease, occupied in by_lease.items() if occupied & resources}


def resources_conflict(res_a: Iterable[str], res_b: Iterable[str]) -> bool:
    """Hierarchical resource conflict check (exact + prefix wildcard `iot:*`).
    Read-only `telemetry` never conflicts with anything.
    """
    set_a = [str(r).strip() for r in res_a if str(r).strip() and str(r).strip() != "telemetry"]
    set_b = [str(r).strip() for r in res_b if str(r).strip() and str(r).strip() != "telemetry"]
    for a in set_a:
        for b in set_b:
            if a == b:
                return True
            if a.endswith(":*") and (b == a[:-2] or b.startswith(a[:-1])):
                return True
            if b.endswith(":*") and (a == b[:-2] or a.startswith(b[:-1])):
                return True
            if a == "iot" and b.startswith("iot:"):
                return True
            if b == "iot" and a.startswith("iot:"):
                return True
    return False


def render_compact_tool_catalog(allowed_tools: Iterable[str] | None = None) -> str:
    """Auto-generate compact planner tool catalog from TOOL_REGISTRY (zero drift)."""
    allow = set(allowed_tools) if allowed_tools is not None else None
    lines = ["可用原子工具（严格使用下列工具名与参数）："]
    for name, spec in TOOL_REGISTRY.items():
        if not spec.available:
            continue
        if allow is not None and name not in allow:
            continue
        sig = f"({spec.arg_signature})" if spec.arg_signature else "()"
        lines.append(f"- {spec.name}{sig}: {spec.summary}")
    return "\n".join(lines)


def get_capability_manifest() -> dict[str, Any]:
    return {
        "product": "理想同学（室内家庭具身智能机器人）",
        "operating_zone": "indoor_only",
        "forbidden_outdoor_cues": list(OUTDOOR_FORBIDDEN_CUES),
        "actuators": {
            "chassis_wheels": True,
            "head_pan_tilt": True,
            "projector": True,
            "front_camera": True,
            "back_camera": True,
            "robotic_arm": False,
            "can_open_door_or_carry_objects": False,
        },
        "atomic_tools": {
            name: {
                "resources": list(spec.resources),
                "requires_head_up": spec.requires_head_up,
                "requires_projector_on": spec.requires_projector_on,
                "requires_chassis_idle": spec.requires_chassis_idle,
                "requires_mobility_ready": spec.requires_mobility_ready,
                "reversible": spec.reversible,
                "risk": spec.risk,
                "tier": spec.tier,
            }
            for name, spec in TOOL_REGISTRY.items()
        },
    }


def validate_skill_catalog(skill_catalog: dict[str, Any]) -> None:
    """Startup assertion: fail fast if ANY SceneSkill references an unknown tool."""
    unknown: list[str] = []
    for sid, sk in skill_catalog.items():
        for t in getattr(sk, "allowed_tools", ()):
            if t not in TOOL_REGISTRY:
                unknown.append(f"{sid}.{t}")
    if unknown:
        raise ValueError(f"SkillCatalog references unknown tools not in TOOL_REGISTRY: {unknown}")
