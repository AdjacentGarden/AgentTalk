"""Declarative Scene-Skill Registry & Dynamic Skill Router (v5).

Validated strictly against `TOOL_REGISTRY` at module load (fail-fast SSoT: zero phantom tools).
Adds `hardware_diagnostics` as a first-class SceneSkill alongside 4090's embodied scene skills.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .safety_kernel import OUTDOOR_FORBIDDEN_CUES
from .tool_registry import GLOBAL_SAFE_TOOLS, TOOL_REGISTRY, validate_skill_catalog


@dataclass(frozen=True)
class SceneSkill:
    skill_id: str
    title: str
    summary: str
    triggers: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    memory_reads: tuple[str, ...]
    memory_write_policy: str
    safety_invariants: tuple[str, ...]
    situational_branches: str
    completion_evidence: str

    def render_compact_contract(self) -> str:
        invs = "；".join(self.safety_invariants)
        return f"- [{self.skill_id}] 策略: {self.situational_branches} | 红线: {invs} | 判据: {self.completion_evidence}"


SKILL_CATALOG: dict[str, SceneSkill] = {
    "hardware_diagnostics": SceneSkill(
        skill_id="hardware_diagnostics",
        title="机器人硬件状态诊断与受控恢复",
        summary="查询电量、充电、锁轮状态、底盘与急停原因、雷达/ToF/相机/NPU温度、磁盘余量并支持受控自检与 SAFE_STOP 恢复。",
        triggers=(
            "电量", "多少电", "还有电", "充电", "电压", "续航", "锁轮", "轮子", "安全锁",
            "自检", "硬件", "状态", "故障", "急停", "为什么停", "怎么不动", "不动了",
            "恢复", "温度", "过热", "NPU", "芯片", "雷达", "激光", "ToF", "传感器",
            "磁盘", "存储", "空间", "摄像头正常", "摄像头好", "定位",
        ),
        allowed_tools=(
            "query_hardware_state",
            "run_hardware_self_check",
            "recover_motion_safe_stop",
            "stop_motion",
        ),
        memory_reads=("HardwareStateBlackboard",),
        memory_write_policy="仅记录诊断与恢复事件轨迹；只读查询不改写硬件状态。",
        safety_invariants=(
            "严禁编造电量、温度、故障码等任何硬件数值，必须严格依据实测遥测快照回报",
            "绝对禁止通过语音或任何 Skill 解除底轮安全锁（wheels_inhibited），若要求解锁必须明确拒绝并说明需物理/运维解除",
        ),
        situational_branches=(
            "单纯询问电量/锁轮/姿态/温度走 query_hardware_state；要求全面体检走 run_hardware_self_check；"
            "触发防撞急停要求恢复走 recover_motion_safe_stop。"
        ),
        completion_evidence="取得真实硬件遥测或自检/恢复回执。",
    ),
    "lighting": SceneSkill(
        skill_id="lighting",
        title="智能照明情景策略",
        summary="处理各房间开灯、关灯、亮度检查、未知房间带路示教与未命名灯具安全试探绑定。",
        triggers=("灯", "亮", "暗", "黑", "开灯", "关灯", "照明", "吸顶灯", "试开", "开关"),
        allowed_tools=(
            "suspend_goal_and_ask",
            "start_follow_user",
            "modify_follow_speed",
            "stop_motion",
            "teach_room_here",
            "active_visual_inspect",
            "iot_set_device",
            "ensure_room_light",
            "navigate_to_room",
        ),
        memory_reads=("WorldGraph.rooms", "WorldGraph.device_bindings(light)"),
        memory_write_policy="仅在定位可靠且视觉双校验确认后写入房间坐标与 room↔did 绑定；试探失败绝不误写。",
        safety_invariants=(
            "绝对禁止对 reversible=False 或 risk_level!=low 的高风险设备（如宠物投食机）开关或试探",
            "未获真实回执严禁谎称灯已开关",
        ),
        situational_branches=(
            "未知房间先 suspend_goal_and_ask；用户说跟我去则 start_follow_user；"
            "到达指认后先 teach_room_here 再 ensure_room_light；已绑定直接 iot_set_device。"
        ),
        completion_evidence="取得 iot_set_device 或 ensure_room_light 真实回执。",
    ),
    "pet_care": SceneSkill(
        skill_id="pet_care",
        title="室内寻宠与跨技能协作策略",
        summary="复用跨场景共享空间记忆寻找家中宠物，具备暗室自动协同照明与投喂安全防护能力。",
        triggers=("猫", "橘猫", "狗", "豆豆", "宠物", "投食", "投石", "喂食", "喂猫", "出粮", "找猫"),
        allowed_tools=(
            "navigate_to_room",
            "suspend_goal_and_ask",
            "start_follow_user",
            "teach_room_here",
            "active_visual_inspect",
            "inspect_pet_here",
            "iot_set_device",
            "ensure_room_light",
        ),
        memory_reads=("WorldGraph.rooms", "WorldGraph.device_bindings(light)", "SceneMemory.pet_care"),
        memory_write_policy="记录目击位置证据；临时借光照明不覆写用户默认偏好。",
        safety_invariants=(
            "严禁通过通用开关操控不可逆宠物投食机 feeder_01",
            "禁止凭想象编造看到或没看到宠物，必须到达后调用 inspect_pet_here / active_visual_inspect 实拍确认",
        ),
        situational_branches="已知房间 navigate_to_room -> inspect_pet_here；未知房间 suspend_goal_and_ask。",
        completion_evidence="取得真实视觉观察回执。",
    ),
    "navigation_boundary": SceneSkill(
        skill_id="navigation_boundary",
        title="室内导航、跟随与室外硬边界护栏",
        summary="执行室内定点导航、人物跟随与速度调节，严格守护室内活动边界并提供替代信息服务。",
        triggers=(
            "去", "回", "回来", "过来", "返回", "导航", "跟", "走", "停", "慢", "快", "客厅", "卧室", "书房", "走廊", "白墙",
            "机场", "下楼", "快递", "出门", "公园", "公司", "商场", "遛狗", "天气", "路况", "堵不堵",
        ),
        allowed_tools=(
            "navigate_to_room",
            "start_follow_user",
            "modify_follow_speed",
            "stop_motion",
            "teach_room_here",
            "suspend_goal_and_ask",
            "query_online_info",
        ),
        memory_reads=("WorldGraph.rooms", "HardwareStateBlackboard.mobility"),
        memory_write_policy="仅记录用户明确指认的室内房间坐标。",
        safety_invariants=(
            "活动范围严格限于室内，绝不对任何室外目的地调用导航/跟随/微动/记房间",
            "不具备机械臂或室外跑腿能力，越界子任务放入 rejected 并提供查天气/路况等替代帮助",
            "若底盘锁轮（wheels_inhibited）或处于 SAFE_STOP/低电保护态，必须拒绝移动并如实说明硬件原因",
        ),
        situational_branches="已知室内房间直接 navigate_to_room；未知房间 suspend_goal_and_ask；带路 start_follow_user。",
        completion_evidence="取得真实到达/停止回执或明确安全拦截说明。",
    ),
    "memory_governance": SceneSkill(
        skill_id="memory_governance",
        title="记忆治理、提醒管理与权限保护",
        summary="处理房间示教、纠错遗忘、定时提醒创建查询取消与身份识别，守护出厂基准锚点。",
        triggers=("忘", "删", "不对", "不是", "搞错", "重记", "记住", "这里就是", "这是", "提醒", "闹钟", "日程", "我是谁", "认一下", "授权", "自主", "自动执行", "自动任务", "自动开", "自动打", "自动关", "自动调", "撤销", "取消授权", "偏好", "档案", "历史", "上次"),
        allowed_tools=(
            "forget_memory",
            "memory_query",
            "memory_upsert",
            "memory_forget",
            "autonomy_grant_manage",
            "teach_room_here",
            "stop_motion",
            "iot_set_device",
            "ensure_room_light",
            "reminder_manage",
            "face_recognition",
        ),
        memory_reads=("WorldGraph.rooms", "WorldGraph.device_bindings", "PersonProfile", "PetProfile", "ScenePreferences", "Episodes", "Reminders"),
        memory_write_policy="仅响应明确记忆/提醒/授权指令；临时修改不覆写长期默认；遗忘写入墓碑防复活；保护出厂锚点。",
        safety_invariants=(
            "自然语言只能增删改 Memory、提醒或低风险自主授权，绝对不能生成/修改 Skill/Tool、绕过不可逆设备安全禁令、解除底轮锁或删除出厂基准锚点",
        ),
        situational_branches=(
            "S1 查记忆/历史走 memory_query；S2 明确记住偏好/档案/物品走 memory_upsert；"
            "S3 明确遗忘偏好/记忆走 memory_forget（绝不删人脸）；S4 单纯口头提醒/闹钟走 reminder_manage；"
            "S5 长期自动执行规则（如以后每天几点自动开关灯/回家自动开灯/查自动任务/取消自动规则）一律走 autonomy_grant_manage，严禁误用 reminder_manage。"
        ),
        completion_evidence="取得真实持久化读写或识别回执。",
    ),
    "fitness": SceneSkill(
        skill_id="fitness",
        title="自主运动陪伴与可抢占计数策略",
        summary="提供俯卧撑、深蹲、引体向上实时计数与演示支持，支持中途随时切换项目或中止。",
        triggers=("运动", "健身", "俯卧撑", "深蹲", "下蹲", "引体向上", "数几个", "计数", "锻炼"),
        allowed_tools=(
            "navigate_to_room",
            "move_delta",
            "rotate_deg",
            "head_control",
            "fitness_counter",
            "projector_control",
            "media_player",
        ),
        memory_reads=("WorldGraph.rooms", "SceneMemory.fitness"),
        memory_write_policy="记录最近一次真实完成次数。",
        safety_invariants=(
            "计数前底盘停稳且头部抬起（>=12°）；结束后若无投影保活则自动回正头部",
            "严禁编造完成次数，必须以 fitness_counter 真实回执 count 为准",
        ),
        situational_branches=(
            "若用户只含糊说“我要做运动/想健身”未指明项目，先调用 suspend_goal_and_ask 礼貌反问想做俯卧撑/深蹲/引体向上及是否投影演示；"
            "明确项目后默认先抬头至 26° 再启动 fitness_counter（已抬头>=20°直接复用）。"
        ),
        completion_evidence="取得 fitness_counter 真实完成计数回执。",
    ),
    "projection": SceneSkill(
        skill_id="projection",
        title="自主电影与会议投影策略（四主状态模板）",
        summary="管理去投影区、抬头、开投影仪与视频(media_player)或静态PPT(presentation_control)正交控制。",
        triggers=("电影", "投影", "PPT", "ppt", "会议", "大雄兔", "播放", "暂停", "继续播", "关投影", "停播", "下一页", "上一页", "翻页", "跳到第", "第几页"),
        allowed_tools=(
            "navigate_to_room",
            "head_control",
            "projector_control",
            "media_player",
            "presentation_control",
            "iot_set_device",
            "ensure_room_light",
            "memory_query",
            "memory_upsert",
        ),
        memory_reads=("WorldGraph.rooms", "ScenePreferences.projection"),
        memory_write_policy="仅用户明确要求记住且真实回执成功后更新默认位置/内容；临时指定不覆写长期默认；失败不写成功。",
        safety_invariants=(
            "开投影前头部必须 >=12°，播视频/开PPT前必须先开投影光源；静态PPT使用 presentation_control，不套用视频暂停语义",
            "播放/演示期保活 head_up/projector_on；明确关闭时逆序停播/关PPT→关投影→头回正",
        ),
        situational_branches=(
            "S4 已有投影会话：先查态直接翻页/暂停/关闭，绝不重复导航和重启光源；"
            "S1 无记忆且未指定：先 suspend_goal_and_ask 问位置或内容；"
            "S2 用户明确指定：本轮优先，Memory补缺，要求记住才更新默认；"
            "S3 未指定但有记忆：复用已验证默认位置/内容，校验地图设备后执行。"
        ),
        completion_evidence="取得 projector_control / media_player / presentation_control 真实回执。",
    ),
    "open_atomic": SceneSkill(
        skill_id="open_atomic",
        title="开放原子能力与拍照录像组合策略",
        summary="处理底盘微动、转向、云台抬头低头、拍照、录像与主动视觉检查等开放组合指令。",
        triggers=("往前", "向前", "后退", "退后", "左转", "右转", "转", "抬头", "低头", "回平", "拍照", "拍张照", "拍个照", "照片", "前摄", "前设", "后摄", "摄像头", "录像", "录一段", "看看", "声音", "音量", "大点声", "小点声", "静音", "太响", "太吵"),
        allowed_tools=(
            "move_delta",
            "rotate_deg",
            "head_control",
            "audio_volume_control",
            "active_visual_inspect",
            "camera_capture",
            "camera_record",
            "navigate_to_room",
            "iot_set_device",
            "ensure_room_light",
            "inspect_pet_here",
            "query_online_info",
        ),
        memory_reads=("WorldGraph.rooms",),
        memory_write_policy="拍照/录像仅返回存档路径，不污染房间记忆。",
        safety_invariants=(
            "仅在室内调用安全可逆原子能力，严禁越界或编造未实拍画面",
        ),
        situational_branches="支持短序列组合（如 move_delta -> rotate_deg -> active_visual_inspect），录像后台异步执行不阻塞聊天。",
        completion_evidence="取得每个原子动作真实执行回执。",
    ),
}

# Startup SSoT assertion: fail fast on any phantom tool reference
validate_skill_catalog(SKILL_CATALOG)


class SkillRouter:
    """Dynamically mounts only relevant SceneSkills & builds the strict allowed-tool whitelist."""

    def select_skills(
        self,
        utterance: str,
        bb_snap: dict[str, Any],
        hw_snap: dict[str, Any] | None = None,
    ) -> list[SceneSkill]:
        text = (utterance or "").strip()
        selected: list[SceneSkill] = []
        seen: set[str] = set()

        def add(sid: str) -> None:
            if sid in SKILL_CATALOG and sid not in seen:
                seen.add(sid)
                selected.append(SKILL_CATALOG[sid])

        # 1. Trigger match
        for sid, skill in SKILL_CATALOG.items():
            if any(cue in text for cue in skill.triggers):
                add(sid)

        # 2. Outdoor refusal cue always mounts navigation_boundary
        if any(cue in text for cue in OUTDOOR_FORBIDDEN_CUES):
            add("navigation_boundary")

        # 3. Suspended / active goals keep their contextual skill mounted across turns
        for g in (bb_snap.get("goal_stack") or []):
            if g.get("status") in ("ACTIVE", "SUSPENDED"):
                act = str(g.get("target_action") or "").lower()
                desc = str(g.get("description") or "")
                if "light" in act or "灯" in desc:
                    add("lighting")
                if "pet" in act or "猫" in desc or "宠" in desc:
                    add("pet_care")
                if "fitness" in act or any(k in desc for k in ("俯卧撑", "深蹲", "引体")):
                    add("fitness")
                if "movie" in act or "proj" in act or "电影" in desc or "投影" in desc:
                    add("projection")

        # 4. If hardware has active fault/warning, mount hardware_diagnostics so planner knows recovery tools
        if hw_snap:
            mob = hw_snap.get("mobility") or {}
            pwr = hw_snap.get("power") or {}
            if (
                mob.get("wheels_inhibited")
                or mob.get("nav_stack_state") in ("SAFE_STOP", "FAULT")
                or pwr.get("low_battery_warn")
            ):
                add("hardware_diagnostics")

        # 5. Default fallback: mount navigation_boundary + open_atomic
        if not selected:
            add("navigation_boundary")
            add("open_atomic")

        return selected

    @staticmethod
    def allowed_tools_for(skills: list[SceneSkill]) -> set[str]:
        """Expose ALL currently available safe atomic tools so the Agent can freely compose across domains
        without keyword-triggered tool blindness; SceneSkills act as 4-state situational policy contracts."""
        _ = skills
        return {name for name, spec in TOOL_REGISTRY.items() if spec.available}

    @staticmethod
    def render_compact_contracts(skills: list[SceneSkill]) -> str:
        return "\n".join(s.render_compact_contract() for s in skills)
