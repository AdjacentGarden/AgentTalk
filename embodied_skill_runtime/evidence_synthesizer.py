"""Evidence-Grounded Summarizer & Visual/Hardware Anti-Hallucination Post-Guard (v5).

Ensures:
  - Zero fabricated visual sightings when no camera vision tool executed.
  - Zero fabricated hardware numbers: hardware diagnostics & recovery use exact HAL receipts.
  - Deterministic zero-LLM fast path for single-tool & hardware confirmation turns.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import re
import time
from typing import Any, Callable, Optional

from .llm_client import CloudPlannerClient
from .safety_kernel import MOBILITY_TOOLS, NPU_OVERHEAT_THRESHOLD_C, SafetyKernel, safe_float
from .world_memory import TaskFrame


_RELATIVE_RESUME_POSITION_TOLERANCE_M = 0.05
_RELATIVE_RESUME_HEADING_TOLERANCE_RAD = math.radians(5)


@dataclass
class ResumeDecision:
    """Result of two-layer (Hard Guard + Agent Semantic) post-interrupt resume arbitration."""

    decision: str = "NONE"  # AUTO_RESUME | ASK_TO_RESUME | HOLD | DROP | NONE
    reason: str = ""
    hard_capped: bool = False
    frame_id: str = ""
    source: str = "none"  # hard_guard | fast_contradiction | user_pause_hold | llm_fused | offline_arbiter | none

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvidenceSynthesizer:
    def __init__(self, llm: CloudPlannerClient | None = None) -> None:
        self.llm = llm

    def build_evidence(self, nodes: list[Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        evidence: list[dict[str, Any]] = []
        camera_vision_executed = False
        pet_vision_executed = False
        executed_tools: list[str] = []
        failed_tools: list[str] = []

        for n in nodes:
            r = dict(n.result or {})
            if n.status == "DONE":
                executed_tools.append(n.tool)
            elif n.status in ("FAILED", "SKIPPED"):
                failed_tools.append(n.tool)

            if n.tool in ("inspect_pet_here", "active_visual_inspect"):
                if n.status == "DONE" and r.get("ok"):
                    camera_vision_executed = True
                    if n.tool == "inspect_pet_here":
                        pet_vision_executed = True
                obs = r.get("camera_vlm_observation") or {}
                evidence.append(
                    {
                        "tool": n.tool,
                        "status": n.status,
                        "room": r.get("room") or (n.args.get("room_name", "") if (n.status == "DONE" and r.get("ok")) else ""),
                        "auto_lit_room": bool(r.get("auto_lit_room")),
                        "camera_vlm_observation": obs,
                        "error": n.error or r.get("error", ""),
                    }
                )
            elif n.tool == "fitness_counter":
                evidence.append(
                    {
                        "tool": "fitness_counter",
                        "status": n.status,
                        "exercise": r.get("exercise", n.args.get("exercise")),
                        "completed_count": r.get("count", 0),
                        "target_count": r.get("target_count", n.args.get("target_count")),
                        "error": n.error or r.get("error", ""),
                    }
                )
            elif n.tool == "iot_set_device":
                evidence.append(
                    {
                        "tool": "iot_set_device",
                        "status": n.status,
                        "did": r.get("did", n.args.get("did")),
                        "display_name": r.get("display_name", n.args.get("did")),
                        "power": r.get("power", n.args.get("power")),
                        "error": n.error or r.get("error", ""),
                    }
                )
            elif n.tool == "navigate_to_room":
                evidence.append(
                    {
                        "tool": "navigate_to_room",
                        "status": n.status,
                        "room": r.get("room") or n.args.get("room_name", ""),
                        "error": n.error or r.get("error", ""),
                    }
                )
            elif n.tool == "query_online_info":
                evidence.append(
                    {
                        "tool": "query_online_info",
                        "status": n.status,
                        "verified_data": r.get("verified_data", ""),
                        "error": n.error or r.get("error", ""),
                    }
                )
            else:
                evidence.append(
                    {
                        "tool": n.tool,
                        "status": n.status,
                        "args": n.args,
                        "receipt": r,
                        "error": n.error or r.get("error", ""),
                    }
                )

        meta = {
            "camera_vision_executed": camera_vision_executed,
            "pet_vision_executed": pet_vision_executed,
            "executed_tools": executed_tools,
            "failed_tools": failed_tools,
        }
        return evidence, meta

    @staticmethod
    def _format_self_check(rcpt: dict[str, Any]) -> str:
        scope = str(rcpt.get("scope") or "all").strip().lower()
        checks = rcpt.get("checks") or {}
        if rcpt.get("overall_healthy"):
            snap = rcpt.get("snapshot") or {}
            pwr = snap.get("power") or {}
            sens = snap.get("sensors_and_compute") or {}
            if scope == "all" and {"power", "wheels", "nav_stack", "front_cam_ok", "back_cam_ok", "lidar_ok", "iot"}.issubset(set(checks.keys())):
                return (
                    f"硬件自检全部正常：电量 {pwr.get('battery_pct', 0):.0f}%，底盘、雷达、前后摄像头、"
                    f"主 NPU（{sens.get('npu_main_temp_c', 50)}℃）和 IoT 网关均在线，磁盘剩余 {sens.get('disk_free_gb', 0)} GB"
                )
            parts_sc: list[str] = []
            if "power" in checks:
                parts_sc.append(f"电源正常（电量 {pwr.get('battery_pct', 0):.0f}%）")
            if "wheels" in checks or "nav_stack" in checks:
                parts_sc.append("底盘与导航栈正常")
            if any(k in checks for k in ("front_cam_ok", "back_cam_ok", "lidar_ok", "thermal", "disk")):
                parts_sc.append(f"已检传感器正常（NPU {sens.get('npu_main_temp_c', 50)}℃，磁盘 {sens.get('disk_free_gb', 0)} GB）")
            if "iot" in checks:
                parts_sc.append("IoT 网关在线")
            return f"硬件自检（范围={scope}）通过：" + ("，".join(parts_sc) if parts_sc else f"检查项 {sorted(checks.keys())} 正常")
        issues = rcpt.get("issues") or []
        details = "；".join(str(i.get("detail", "")) for i in issues[:4])
        return f"硬件自检（范围={scope}）发现 {len(issues)} 项异常：{details}"

    def deterministic_summary(
        self,
        evidence: list[dict[str, Any]],
        rejected: list[dict[str, str]],
        cleaned: list[str] | None = None,
    ) -> str:
        has_proj_off = any(
            e.get("status") == "DONE"
            and e.get("tool") == "projector_control"
            and ((e.get("receipt") or {}).get("projector") or {}).get("power") == "off"
            for e in evidence
        )
        parts: list[str] = []
        for e in evidence:
            st = e.get("status")
            t = e.get("tool")
            rcpt = e.get("receipt") or {}
            if st == "CANCELLED":
                # Deliberately cancelled nodes (e.g. PARTIAL_CANCEL / preemption) must NEVER be spoken as errors!
                continue
            if st != "DONE":
                err = e.get("error") or "未完成"
                parts.append(f"「{t}」执行未完成（{err}）")
                continue
            if t == "query_hardware_state":
                parts.append(str(rcpt.get("summary_text") or "已完成硬件状态查询").rstrip("。"))
            elif t == "run_hardware_self_check":
                parts.append(self._format_self_check(rcpt))
            elif t == "recover_motion_safe_stop":
                if rcpt.get("recovered"):
                    parts.append("安全急停保护已解除，底盘已恢复就绪状态")
                else:
                    parts.append(str(rcpt.get("message") or "底盘当前正常，无需恢复").rstrip("。"))
            elif t == "iot_set_device":
                pw = "打开" if e.get("power") == "on" else "关闭"
                dname = str(e.get("display_name") or e.get("did") or "设备")
                parts.append(f"已经帮您{pw}了{dname}")
            elif t == "ensure_room_light":
                pw = "打开" if rcpt.get("power") == "on" else "关闭"
                rm = str(rcpt.get("room") or "")
                dname = str(rcpt.get("display_name") or "灯")
                label = dname if (rm and dname.startswith(rm)) else (f"{rm}的{dname}" if rm else dname)
                parts.append(f"已经帮您{pw}了{label}")
            elif t == "query_online_info" and e.get("verified_data"):
                parts.append(str(e["verified_data"]).rstrip("。"))
            elif t == "navigate_to_room":
                parts.append(f"已到达{e.get('room', '')}")
            elif t in ("move_delta", "rotate_deg"):
                parts.append("已完成底盘微调")
            elif t == "head_control":
                deg = rcpt.get("head_pitch_deg", 0)
                if has_proj_off and float(deg or 0.0) == 0.0:
                    parts.append("头部已回正")
                else:
                    parts.append(f"已将头部调整到 {deg} 度")
            elif t == "stop_motion":
                parts.append("我已经停稳了")
            elif t == "start_follow_user":
                parts.append("好的，我开始跟着您移动")
            elif t == "modify_follow_speed":
                parts.append(f"已将跟随速度调整为每秒 {rcpt.get('speed_mps', 0.5)} 米")
            elif t in ("inspect_pet_here", "active_visual_inspect"):
                obs = e.get("camera_vlm_observation") or {}
                txt = obs.get("answer_to_question") or obs.get("scene_description") or "已完成视觉拍照观察"
                prefix = "因房间偏暗我先临时开了灯复查：" if e.get("auto_lit_room") else ""
                parts.append(f"{prefix}{txt}".rstrip("。"))
            elif t == "camera_capture":
                cam_cn = "后置" if rcpt.get("camera") == "back" else "前置"
                parts.append(f"已用{cam_cn}摄像头拍好照片")
            elif t == "camera_record":
                parts.append(f"已完成 {rcpt.get('duration_s', 5):.0f} 秒短视频录制")
            elif t == "face_recognition":
                parts.append(f"识别到镜头前是{rcpt.get('person_name', '用户')}")
            elif t == "fitness_counter":
                ex_cn = {"push_up": "俯卧撑", "squat": "深蹲", "pull_up": "引体向上"}.get(str(e.get("exercise")), str(e.get("exercise")))
                parts.append(f"已完成 {e.get('completed_count', 0)}/{e.get('target_count', 0)} 个{ex_cn}计数")
            elif t == "projector_control":
                pw = (rcpt.get("projector") or {}).get("power")
                parts.append("投影仪已打开" if pw == "on" else "投影仪已关闭")
            elif t == "audio_volume_control":
                vact = str(rcpt.get("action") or "")
                vpct = rcpt.get("volume_pct")
                if vact == "mute" or rcpt.get("muted") is True:
                    parts.append("已为您静音")
                elif vact == "unmute":
                    parts.append(f"已取消静音，当前音量 {vpct}%" if vpct is not None else "已取消静音")
                elif vact == "down":
                    parts.append(f"已将音量调小到 {vpct}%" if vpct is not None else "已将音量调小")
                elif vact == "up":
                    parts.append(f"已将音量调大到 {vpct}%" if vpct is not None else "已将音量调大")
                else:
                    parts.append(f"已将音量调整到 {vpct}%" if vpct is not None else "已调整音量")
            elif t == "media_player":
                st_m = (rcpt.get("media") or {}).get("state")
                title = (rcpt.get("media") or {}).get("title") or "影片"
                if st_m == "playing":
                    parts.append(f"正在投影播放《{title}》")
                elif st_m == "paused":
                    parts.append("投影播放已暂停")
                elif has_proj_off:
                    continue
                else:
                    parts.append("投影播放已停止")
            elif t == "presentation_control":
                pr = rcpt.get("presentation") or {}
                st_p = pr.get("state")
                title = pr.get("title") or "会议PPT"
                page = int(pr.get("page") or 0)
                total = int(pr.get("total_pages") or 0)
                if st_p == "open":
                    pg_s = f"第 {page}/{total} 页" if total else f"第 {page} 页"
                    parts.append(f"《{title}》当前展示在{pg_s}")
                elif str((e.get("args") or {}).get("action") or "status").strip().lower() == "status":
                    parts.append("当前没有正在展示的PPT")
                else:
                    parts.append(f"已关闭《{title}》演示")
            elif t == "memory_query":
                summary_txt = str(rcpt.get("summary_text") or "").strip()
                parts.append(summary_txt.rstrip("。") if summary_txt else "已查询相关记忆")
            elif t == "memory_upsert":
                if rcpt.get("skipped"):
                    parts.append("已按本轮临时要求处理，不会覆盖您的长期默认偏好")
                elif rcpt.get("conflict"):
                    parts.append("检测到与之前明确记录的偏好有差异，暂未自动覆盖")
                else:
                    parts.append(str(rcpt.get("summary_text") or "已经帮您记下来了").rstrip("。"))
            elif t == "memory_forget":
                if rcpt.get("protected"):
                    parts.append("该记录属于受保护的出厂基准锚点，无法删除")
                else:
                    parts.append(str(rcpt.get("summary_text") or "已经按您的要求遗忘这条记忆了").rstrip("。"))
            elif t == "autonomy_grant_manage":
                parts.append(str(rcpt.get("summary_text") or "已更新主动执行授权设置").rstrip("。"))
            elif t == "teach_room_here":
                parts.append(f"已记住当前位置为「{e.get('args', {}).get('room_name', '')}」")
            elif t == "forget_memory":
                deleted = rcpt.get("deleted") or {}
                if deleted.get("protected"):
                    parts.append("该位置是出厂基准锚点，受保护无法删除")
                else:
                    parts.append("已按要求更新记忆")
            elif t == "reminder_manage":
                act = rcpt.get("action")
                if act == "add":
                    rem = rcpt.get("reminder") or {}
                    parts.append(f"已记下提醒：{rem.get('title', '提醒事项')}")
                elif act == "cancel":
                    parts.append(f"已取消 {rcpt.get('removed', 0)} 条提醒")
                else:
                    rems = rcpt.get("reminders") or []
                    parts.append(f"当前共有 {len(rems)} 条提醒" if rems else "当前没有待办提醒")
            elif t == "suspend_goal_and_ask":
                parts.append(str(rcpt.get("spoken_reply") or "请问能再确认一下您的具体需求吗？").rstrip("。"))

        for r in rejected or []:
            if not isinstance(r, dict):
                continue
            sub = str(r.get("subtask") or "").strip()
            rsn = str(r.get("reason") or "").strip()
            if not sub and not rsn:
                continue
            rsn = rsn or "受安全或硬件限制，暂时做不到"
            # Polish internal log prefixes into warm spoken Chinese
            rsn = re.sub(r"^(代码级安全红线拦截|代码级室内硬边界拦截|硬件门禁拦截)[：:]\s*", "", rsn)
            if sub and sub not in rsn:
                parts.append(f"抱歉，{sub}我暂时做不到（{rsn.rstrip('。')}）")
            else:
                parts.append(f"抱歉，{rsn.rstrip('。')}")

        if cleaned:
            if "head_level_0deg" in cleaned and "projector_off" in cleaned:
                parts.append("并已顺带关闭投影且回正头部")
            elif "head_level_0deg" in cleaned and not any("头部" in p for p in parts):
                parts.append("头部已自动回正")

        if not parts:
            return "好的，已处理完成。"
        if len(parts) == 1 and parts[0].endswith(("？", "?")):
            return parts[0]
        return "；".join(p for p in parts if p).rstrip("；。") + "。"

    def guard_summary(
        self,
        summary_text: str,
        evidence: list[dict[str, Any]],
        rejected: list[dict[str, str]],
        ev_meta: dict[str, Any],
    ) -> tuple[str, bool]:
        """Post-guard preventing fabricated visual sightings when no camera ran."""
        if not ev_meta.get("camera_vision_executed"):
            cleaned = re.sub(r"(暂未|尚未|还没有|没法|无法)(看到|看见|确认|拍照|查看)", "", summary_text)
            if re.search(r"(看到|看见|确认过了|画面里.*(猫|宠物|沙发))", cleaned):
                return self.deterministic_summary(evidence, rejected), True
        return summary_text, False

    def synthesize(
        self,
        nodes: list[Any],
        rejected: list[dict[str, str]],
        cleaned: list[str] | None = None,
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        evidence, meta = self.build_evidence(nodes)
        summary = self.deterministic_summary(evidence, rejected, cleaned=cleaned)
        summary, blocked = self.guard_summary(summary, evidence, rejected, meta)
        meta["hallucination_blocked"] = blocked
        return summary, evidence, meta

    # --- Two-Layer Agent-Driven Resume Arbitration (Hard Guard + Single-Call Semantic Arbiter) ---
    @staticmethod
    def _extract_visual_target(text: str) -> str:
        u = (text or "").strip()
        for tok in ("猫", "豆豆", "狗", "宠物", "眼镜", "钥匙", "水杯", "杯子", "充电器", "遥控器", "手机", "包"):
            if tok in u:
                if tok in ("猫", "豆豆"):
                    return "cat"
                if tok == "狗":
                    return "dog"
                if tok == "宠物":
                    return "pet"
                if tok in ("水杯", "杯子"):
                    return "cup"
                return tok
        return ""

    @staticmethod
    def _room_matches_did(room: str, did: str, display_name: str = "") -> bool:
        if not room:
            return False
        if room in (display_name or ""):
            return True
        mapping = {"客厅": "living", "卧室": "bedroom", "书房": "study"}
        key = mapping.get(room, "")
        return bool(key and key in (did or "").lower())

    @staticmethod
    def relative_motion_pose(pose: Any) -> dict[str, float] | None:
        """Return the finite position and heading needed to resume a relative movement."""
        if not isinstance(pose, dict):
            return None
        result: dict[str, float] = {}
        for axis in ("x", "y", "yaw"):
            value = pose.get(axis)
            if type(value) not in (int, float):
                return None
            try:
                coordinate = float(value)
            except OverflowError:
                return None
            if not math.isfinite(coordinate):
                return None
            result[axis] = coordinate
        return result

    @classmethod
    def relative_motion_resume_error(cls, frame: TaskFrame, current_pose: dict[str, Any]) -> str:
        """Keep a pending relative action tied to the position and heading where it was paused."""
        if not any(node.get("tool") in ("move_delta", "rotate_deg") for node in frame.remaining_nodes()):
            return ""
        origin_room = str(frame.origin_room or "").strip()
        current_room = str(current_pose.get("known_room") or "").strip() if isinstance(current_pose, dict) else ""
        if not origin_room or origin_room in ("未知", "未知区域"):
            return "原相对移动的位置无法确认，请重新指定移动指令"
        if current_room != origin_room:
            return f"机器人已离开原位置({origin_room}->{current_room or '未知'})，相对微调指令不再适用"
        origin = cls.relative_motion_pose((frame.checkpoints or {}).get("relative_motion_pose"))
        current = cls.relative_motion_pose(current_pose)
        if origin is None or current is None:
            return "原相对移动的位置或朝向无法确认，请重新指定移动指令"
        distance = math.hypot(current["x"] - origin["x"], current["y"] - origin["y"])
        current_heading = math.remainder(current["yaw"], math.tau)
        origin_heading = math.remainder(origin["yaw"], math.tau)
        heading_change = abs(math.remainder(current_heading - origin_heading, math.tau))
        if distance > _RELATIVE_RESUME_POSITION_TOLERANCE_M or heading_change > _RELATIVE_RESUME_HEADING_TOLERANCE_RAD:
            return "机器人在房间内的位置或朝向已经变化，请重新指定移动指令"
        return ""

    @classmethod
    def evaluate_resume_hard_guard(
        cls,
        frame: TaskFrame,
        hw_snap: dict[str, Any],
        iot_devs: list[dict[str, Any]],
        interrupt_nodes: list[Any],
        now: Optional[float] = None,
    ) -> tuple[Optional[str], str, str]:
        """Layer 1 (<1ms) deterministic safety, freshness & live-hardware guard.

        Returns (forced_decision_or_None, max_allowed_decision, guard_reason).
        - forced_decision == "DROP": permanently obsolete / expired / contradicted; drop immediately.
        - forced_decision == "HOLD": blocked by recoverable live hardware fault; preserve frame silently.
        - max_allowed_decision in ("AUTO_RESUME", "ASK_TO_RESUME", "HOLD", "DROP").
        """
        t_now = time.time() if now is None else float(now)
        elapsed_s = max(0.0, t_now - frame.paused_at)

        # 1. TTL expiry -> force DROP
        if frame.is_expired(t_now):
            return "DROP", "DROP", f"挂起已超过时效({elapsed_s:.0f}s > {frame.ttl_s:.0f}s)"

        rem = frame.remaining_nodes()
        pending_react = bool((frame.checkpoints or {}).get("pending_react"))
        if not rem and not pending_react:
            return "DROP", "DROP", "原任务无剩余未完成节点"

        # 1b. Completed fitness target -> force DROP
        rem_tools = {str(n.get("tool") or "") for n in rem}
        fit_cp = (frame.checkpoints or {}).get("fitness")
        if len(rem) == 1 and not pending_react and frame.fitness_checkpoint_node(rem) is not None:
            done_c = int(safe_float(fit_cp.get("done_count"), 0.0))
            target_c = int(safe_float(fit_cp.get("target_count"), 0.0))
            if target_c > 0 and done_c >= target_c:
                return "DROP", "DROP", f"原运动计数已完成({done_c}/{target_c})"

        # 2. Prevent nagging: never proactively ask again once already asked
        if frame.asked_count >= 1:
            return "DROP", "DROP", "已主动询问过恢复，避免重复追问"

        # 3. Postcondition already satisfied in current world state -> force DROP
        iot_map = {str(d.get("did")): str(d.get("power", "")).lower() for d in (iot_devs or [])}
        if rem and not pending_react and all(n.get("tool") in ("iot_set_device", "ensure_room_light") for n in rem):
            all_sat = True
            for n in rem:
                args = n.get("args") or {}
                if n.get("tool") == "iot_set_device":
                    did = str(args.get("did") or "")
                    want = str(args.get("power") or "").lower()
                    if not did or iot_map.get(did) != want:
                        all_sat = False
                        break
                else:
                    rm = str(args.get("room_name") or "")
                    want = str(args.get("desired_power") or "on").lower()
                    matched_devs = [
                        d for d in (iot_devs or [])
                        if str(d.get("device_type") or d.get("type") or "") == "light"
                        and (
                            str(d.get("room_name") or "") == rm
                            or cls._room_matches_did(rm, str(d.get("did") or ""), str(d.get("display_name") or ""))
                        )
                    ]
                    if not matched_devs or not all(str(d.get("power") or "").lower() == want for d in matched_devs):
                        all_sat = False
                        break
            if all_sat:
                return "DROP", "DROP", "原设备目标状态已由当前世界状态满足"

        # 3b. Check if interrupting visual search already found the SAME target
        if pending_react or (rem_tools & {"active_visual_inspect", "inspect_pet_here"}):
            frame_target = cls._extract_visual_target(frame.original_utterance)
            if not frame_target and "inspect_pet_here" in rem_tools:
                frame_target = "pet"
            for in_n in interrupt_nodes or []:
                st = getattr(in_n, "status", None) if not isinstance(in_n, dict) else in_n.get("status")
                if st != "DONE":
                    continue
                tl = getattr(in_n, "tool", None) if not isinstance(in_n, dict) else in_n.get("tool")
                in_args = getattr(in_n, "args", None) if not isinstance(in_n, dict) else in_n.get("args")
                res = getattr(in_n, "result", None) if not isinstance(in_n, dict) else in_n.get("result")
                if not isinstance(res, dict) or not res.get("ok"):
                    continue
                if frame_target in ("cat", "dog", "pet"):
                    in_hint = cls._extract_visual_target(
                        f"{res.get('searched_target', '')} {(in_args or {}).get('question', '')} {(in_args or {}).get('target', '')} {((res.get('camera_vlm_observation') or {}).get('scene_description') or '')}"
                    )
                    if frame_target == "dog":
                        if res.get("target_found") is True and in_hint == "dog":
                            return "DROP", "DROP", "插队过程已确认小狗位置"
                    elif frame_target == "cat":
                        if (res.get("pet_detected") is True and in_hint != "dog") or (res.get("target_found") is True and in_hint in ("cat", "pet")):
                            return "DROP", "DROP", "插队过程已确认猫咪位置"
                    else:
                        if res.get("pet_detected") is True or (tl == "inspect_pet_here" and res.get("target_found") is True):
                            return "DROP", "DROP", "插队过程已确认宠物位置"
                elif frame_target:
                    in_hint = cls._extract_visual_target(
                        f"{res.get('searched_target', '')} {(in_args or {}).get('question', '')} {(in_args or {}).get('target', '')}"
                    )
                    if res.get("target_found") is True and in_hint == frame_target:
                        return "DROP", "DROP", f"插队过程已找到目标「{frame_target}」"
                else:
                    if tl in ("active_visual_inspect", "inspect_pet_here") and res.get("target_found") is True:
                        return "DROP", "DROP", "插队过程已完成目标视觉发现"

        # 4. Current live hardware constraints blocking resumption -> HOLD (preserve frame until fault clears!)
        mob = (hw_snap or {}).get("mobility") or {}
        current_pose = mob.get("pose") or {}
        cur_room = str(current_pose.get("known_room") or "")
        projection_work = bool(rem_tools & {"media_player", "projector_control"}) or any(
            n.get("tool") == "presentation_control"
            and str((n.get("args") or {}).get("action", "")).lower() == "open"
            for n in rem
        )
        room_drifted = bool(
            frame.origin_room and (not cur_room or cur_room == "未知区域" or cur_room != frame.origin_room)
        )

        if origin_error := cls.relative_motion_resume_error(frame, current_pose):
            return "DROP", "DROP", origin_error

        # Delegate live hardware checks to SafetyKernel (single source of truth!)
        check_pairs: list[tuple[str, dict[str, Any]]] = [
            (str(n.get("tool") or ""), dict(n.get("args") or {})) for n in rem
        ]
        if pending_react:
            check_pairs.append(("navigate_to_room", {}))
            check_pairs.append(("active_visual_inspect", {}))
        if room_drifted and (
            projection_work
            or bool(rem_tools & {"active_visual_inspect", "inspect_pet_here", "fitness_counter", "ensure_room_light"})
        ):
            check_pairs.append(("navigate_to_room", {"room_name": frame.origin_room}))

        seen_checks: set[tuple[str, str]] = set()
        for tname, targs in check_pairs:
            if not tname:
                continue
            sig = (tname, json.dumps(targs, sort_keys=True, ensure_ascii=False))
            if sig in seen_checks:
                continue
            seen_checks.add(sig)
            ok_hw, hw_err = SafetyKernel.check_hardware_preconditions(tname, targs, hw_snap or {}, iot_devs or [])
            if not ok_hw:
                return "HOLD", "HOLD", hw_err

        # 5. Physical safety ceiling: when silent AUTO_RESUME is strictly forbidden (cap at ASK_TO_RESUME)
        if frame.pause_reason == "HW_FAULT":
            return None, "ASK_TO_RESUME", "原任务因硬件安全故障中断，排障后须经用户确认方可恢复"
        if frame.pause_reason == "USER_PAUSE":
            return None, "ASK_TO_RESUME", "原任务由用户显式暂停，须等待确认再恢复"
        if "fitness_counter" in rem_tools:
            return None, "ASK_TO_RESUME", "运动计数涉及人体节奏，须经用户确认后再接着数"
        if room_drifted and (
            projection_work
            or bool(rem_tools & {"active_visual_inspect", "inspect_pet_here", "ensure_room_light", "start_follow_user"})
        ):
            return None, "ASK_TO_RESUME", f"机器人已离开原执行位置({frame.origin_room}->{cur_room or '未知'})，须确认后再返回恢复"
        if elapsed_s > 45.0:
            return None, "ASK_TO_RESUME", f"挂起时间已超过 {elapsed_s:.0f}s，须先询问确认"

        return None, "AUTO_RESUME", "安全与时效预筛通过，允许 Agent 自主选择 AUTO_RESUME / ASK_TO_RESUME / DROP"

    @staticmethod
    def _describe_suspended_frame_brief(frame: TaskFrame) -> str:
        rem = frame.remaining_nodes()
        rem_tools = {str(n.get("tool") or "") for n in rem}
        fit_cp = (frame.checkpoints or {}).get("fitness")
        if frame.fitness_checkpoint_node(rem) is not None:
            ex_cn = {"push_up": "俯卧撑", "squat": "深蹲", "pull_up": "引体向上"}.get(
                str(fit_cp.get("exercise") or ""), str(fit_cp.get("exercise") or "运动")
            )
            done = int(safe_float(fit_cp.get("done_count"), 0.0))
            target = int(safe_float(fit_cp.get("target_count"), 0.0))
            left = max(0, target - done)
            if left == 0:
                return f"刚才{ex_cn}已做到 {done}/{target} 个，还要再多练一组吗？"
            return f"刚才{ex_cn}做到第 {done}/{target} 个暂停了，还要接着数剩下的 {left} 个吗？"
        media_cp = (frame.checkpoints or {}).get("media")
        if ("media_player" in rem_tools or "projector_control" in rem_tools) and isinstance(media_cp, dict):
            title = str(media_cp.get("title") or "影片")
            origin = str(media_cp.get("origin_room") or frame.origin_room or "客厅")
            return f"刚才在{origin}播放的《{title}》暂停了，还要回去继续播放吗？"
        if "start_follow_user" in rem_tools:
            return "刚才正在跟着您移动暂停了，还要我继续跟着您吗？"
        utt = frame.original_utterance.strip("。！？!? ")
        if frame.pause_reason == "HW_FAULT":
            return f"刚才「{utt}」因急停暂停了，现在还要继续吗？"
        return f"刚才「{utt}」暂停了，还要继续完成吗？"

    @classmethod
    def _is_semantically_contradicted(
        cls,
        frame: TaskFrame,
        interrupt_utterance: str,
        interrupt_nodes: list[Any],
        iot_devs: list[dict[str, Any]],
    ) -> tuple[bool, str]:
        u = (interrupt_utterance or "").strip()
        orig = (frame.original_utterance or "").strip()
        rem = frame.remaining_nodes()
        rem_tools = {str(n.get("tool") or "") for n in rem}
        pending_react = bool((frame.checkpoints or {}).get("pending_react"))

        wants_light_on = any(
            n.get("tool") in ("iot_set_device", "ensure_room_light")
            and str((n.get("args") or {}).get("power") or (n.get("args") or {}).get("desired_power") or "on").lower() == "on"
            for n in rem
        ) or bool(re.search(r"(开灯|打开.*灯|灯打开)", orig))

        # 1a. Explicit sleep / bedtime contradicts light-on, movie, fitness, navigation, search, follow
        is_sleep = bool(re.search(r"(睡觉|要睡了|去睡了|休息了|晚安)", u))
        if is_sleep:
            if wants_light_on or pending_react or (
                rem_tools & {"media_player", "projector_control", "fitness_counter", "navigate_to_room", "start_follow_user", "active_visual_inspect", "inspect_pet_here"}
            ):
                return True, "新指令表示准备睡觉休息，与原挂起目标语义矛盾"

        # 1b. All-lights-off contradicts light-on ONLY (does NOT contradict watching a movie in the dark!)
        is_all_lights_off = bool(re.search(r"(全屋.*关灯|全部.*关灯|把灯都关|所有灯.*关|灯全关)", u))
        if is_all_lights_off and wants_light_on:
            return True, "新指令要求全屋关灯，与原开灯目标语义矛盾"

        # 1c. Explicit projector/media/PPT close/stop contradicts suspended media/projector/PPT frame!
        is_media_stop = bool(re.search(r"(关掉?投影|关闭投影|关投影|关掉?电影|关闭电影|关电影|不看了|停止播放|停播|关闭?PPT|关掉?PPT)", u, re.IGNORECASE))
        if not is_media_stop:
            for in_n in interrupt_nodes or []:
                tl = getattr(in_n, "tool", None) if not isinstance(in_n, dict) else in_n.get("tool")
                st = getattr(in_n, "status", None) if not isinstance(in_n, dict) else in_n.get("status")
                iargs = getattr(in_n, "args", None) if not isinstance(in_n, dict) else in_n.get("args")
                if st != "DONE" or not isinstance(iargs, dict):
                    continue
                if tl == "projector_control" and str(iargs.get("power") or "").lower() == "off":
                    is_media_stop = True
                elif tl == "media_player" and str(iargs.get("action") or "").lower() == "stop":
                    is_media_stop = True
                elif tl == "presentation_control" and str(iargs.get("action") or "").lower() == "close":
                    is_media_stop = True
        if is_media_stop and (
            (rem_tools & {"media_player", "projector_control", "presentation_control"})
            or bool(re.search(r"(电影|投影|播放|PPT|幻灯片)", orig, re.IGNORECASE))
        ):
            return True, "新指令已明确关闭投影或停止播放，与原挂起放映任务矛盾"

        # 1d. Explicit fitness stop contradicts suspended fitness frame
        if re.search(r"(不数了|不练了|结束运动|结束健身|停止计数)", u) and (
            "fitness_counter" in rem_tools or bool(re.search(r"(俯卧撑|深蹲|引体|健身|运动)", orig))
        ):
            return True, "新指令已明确结束运动计数，与原挂起运动任务矛盾"

        # 2. Direct device / room light power reversal (covers BOTH iot_set_device and ensure_room_light)
        inter_iot: dict[str, str] = {}
        inter_room_light: dict[str, str] = {}
        did_to_room: dict[str, str] = {}
        for d in iot_devs or []:
            did = str(d.get("did") or "")
            dname = str(d.get("display_name") or "")
            for rm in ("客厅", "卧室", "书房"):
                if cls._room_matches_did(rm, did, dname):
                    did_to_room[did] = rm
                    break

        for in_n in interrupt_nodes or []:
            tl = getattr(in_n, "tool", None) if not isinstance(in_n, dict) else in_n.get("tool")
            st = getattr(in_n, "status", None) if not isinstance(in_n, dict) else in_n.get("status")
            args = getattr(in_n, "args", None) if not isinstance(in_n, dict) else in_n.get("args")
            rcpt = getattr(in_n, "result", None) if not isinstance(in_n, dict) else in_n.get("result")
            if st != "DONE" or not isinstance(args, dict):
                continue
            if tl == "iot_set_device":
                did = str(args.get("did") or "")
                pw = str(args.get("power") or "").lower()
                if did and pw:
                    inter_iot[did] = pw
                    rm = did_to_room.get(did, "")
                    if rm:
                        inter_room_light[rm] = pw
            elif tl == "ensure_room_light":
                rm = str(args.get("room_name") or (rcpt or {}).get("room") or "")
                pw = str(args.get("desired_power") or (rcpt or {}).get("power") or "on").lower()
                did = str((rcpt or {}).get("did") or "")
                if rm and pw:
                    inter_room_light[rm] = pw
                if did and pw:
                    inter_iot[did] = pw

        if inter_iot or inter_room_light:
            for rn in rem:
                rtool = str(rn.get("tool") or "")
                rargs = rn.get("args") or {}
                if rtool == "iot_set_device":
                    rdid = str(rargs.get("did") or "")
                    rpw = str(rargs.get("power") or "").lower()
                    if rdid in inter_iot and inter_iot[rdid] != rpw:
                        return True, f"插队操作已反向控制同一设备({rdid}={inter_iot[rdid]})，原操作已失效"
                    rroom = did_to_room.get(rdid, "")
                    if rroom and rroom in inter_room_light and inter_room_light[rroom] != rpw:
                        return True, f"插队操作已反向控制{rroom}灯光({inter_room_light[rroom]})，原操作已失效"
                elif rtool == "ensure_room_light":
                    rroom = str(rargs.get("room_name") or "")
                    rpw = str(rargs.get("desired_power") or "on").lower()
                    if rroom and rroom in inter_room_light and inter_room_light[rroom] != rpw:
                        return True, f"插队操作已反向控制{rroom}灯光({inter_room_light[rroom]})，原操作已失效"

        # 3. Domain-scoped explicit user exhaustion / task abandonment (never cross-drop unrelated domains!)
        is_media_frame = bool(rem_tools & {"media_player", "projector_control"})
        is_fit_frame = "fitness_counter" in rem_tools
        is_follow_frame = "start_follow_user" in rem_tools
        is_search_frame = pending_react or bool(rem_tools & {"active_visual_inspect", "inspect_pet_here"})

        if re.search(r"(太累了|歇会儿不练|练不动)", u) and (is_fit_frame or is_follow_frame):
            return True, "用户表达疲劳意图，原运动/跟随目标不再需要恢复"
        if re.search(r"(不数了|不用再数|别再数|不练了|不做(俯卧撑|深蹲|引体|运动))", u) and is_fit_frame:
            return True, "用户明确放弃运动计数，原目标不再需要恢复"
        if re.search(r"(不看了|别放了|不用再放|别再放|不看电影|不放了)", u) and is_media_frame:
            return True, "用户明确放弃观影/投影，原目标不再需要恢复"
        if re.search(r"(不找了|不用再找|别再找)", u) and is_search_frame:
            return True, "用户明确放弃寻物/寻宠，原目标不再需要恢复"
        if re.search(r"(别跟了|不用再跟|别再跟)", u) and is_follow_frame:
            return True, "用户明确停止跟随，原目标不再需要恢复"
        if re.search(r"(算了.*不要|不用再(做|去)|别再(做|去)|不做了)", u) and not is_media_frame:
            return True, "用户明确表达放弃意图，原目标不再需要恢复"

        return False, ""

    def _offline_resume_arbitrate(
        self,
        base_summary: str,
        frame: TaskFrame,
        max_allowed: str,
        interrupt_utterance: str,
        interrupt_nodes: list[Any],
        iot_devs: list[dict[str, Any]],
    ) -> tuple[str, ResumeDecision]:
        contradicted, contra_rsn = self._is_semantically_contradicted(frame, interrupt_utterance, interrupt_nodes, iot_devs)
        if contradicted:
            return base_summary, ResumeDecision(
                decision="DROP",
                reason=contra_rsn,
                hard_capped=False,
                frame_id=frame.frame_id,
                source="offline_arbiter",
            )

        # Auto-resume when allowed by Layer 1 AND continuity is clear (explicit hint or brief successful non-moving side task)
        explicit_continue = (
            frame.resume_hint == "EXPLICIT_RESUME_AFTER"
            or bool(re.search(r"(再继续|完继续|后继续|顺手|顺便)", interrupt_utterance or ""))
        )
        side_tools = {"iot_set_device", "query_online_info", "query_hardware_state", "camera_capture", "reminder_manage"}
        done_nodes = [
            n for n in (interrupt_nodes or [])
            if (getattr(n, "status", None) if not isinstance(n, dict) else n.get("status")) == "DONE"
        ]
        non_moving_side = bool(done_nodes) and all(
            (getattr(n, "tool", None) if not isinstance(n, dict) else n.get("tool")) in side_tools
            for n in (interrupt_nodes or [])
        )
        if max_allowed == "AUTO_RESUME" and (explicit_continue or non_moving_side):
            utt = frame.original_utterance.strip("。！？!? ")
            merged = f"{base_summary.rstrip('。！？!? ')}，我现在接着继续「{utt}」。"
            return merged, ResumeDecision(
                decision="AUTO_RESUME",
                reason="插队任务短暂无冲突且目标上下文连续，自主恢复执行",
                hard_capped=False,
                frame_id=frame.frame_id,
                source="offline_arbiter",
            )

        # Default safe choice: ASK_TO_RESUME fused in one natural sentence
        ask_q = self._describe_suspended_frame_brief(frame)
        merged = f"{base_summary.rstrip('。！？!? ')}；{ask_q}"
        return merged, ResumeDecision(
            decision="ASK_TO_RESUME",
            reason="经安全与语境评估，融合主动询问用户是否恢复原任务",
            hard_capped=(max_allowed == "ASK_TO_RESUME"),
            frame_id=frame.frame_id,
            source="offline_arbiter",
        )

    def synthesize_with_resume(
        self,
        nodes: list[Any],
        rejected: list[dict[str, str]],
        cleaned: list[str] | None = None,
        suspended_frame: Optional[TaskFrame] = None,
        hw_snap: dict[str, Any] | None = None,
        iot_devs: list[dict[str, Any]] | None = None,
        interrupt_utterance: str = "",
        now: Optional[float] = None,
        *,
        should_abort: Optional[Callable[[], bool]] = None,
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any], ResumeDecision]:
        """Single-pass evidence synthesis + two-layer Agent-driven resume arbitration (zero extra RTT)."""
        base_summary, evidence, meta = self.synthesize(nodes, rejected, cleaned=cleaned)
        if suspended_frame is None:
            return base_summary, evidence, meta, ResumeDecision(decision="NONE")

        # Layer 1A: <1ms deterministic safety, TTL, postcondition & live-hardware guard
        forced, max_allowed, guard_rsn = self.evaluate_resume_hard_guard(
            suspended_frame, hw_snap or {}, iot_devs or [], nodes, now=now
        )
        if forced in ("DROP", "HOLD"):
            return base_summary, evidence, meta, ResumeDecision(
                decision=forced,
                reason=guard_rsn,
                hard_capped=True,
                frame_id=suspended_frame.frame_id,
                source="hard_guard",
            )

        # Layer 1B: <1ms high-confidence semantic contradiction fast-path (avoids unnecessary LLM RTT!)
        contradicted, contra_rsn = self._is_semantically_contradicted(
            suspended_frame, interrupt_utterance, nodes, iot_devs or []
        )
        if contradicted:
            return base_summary, evidence, meta, ResumeDecision(
                decision="DROP",
                reason=contra_rsn,
                hard_capped=False,
                frame_id=suspended_frame.frame_id,
                source="fast_contradiction",
            )

        # Layer 1C: Non-intrusive HOLD when user explicitly paused (e.g. taking a phone call)
        # and only issued a lightweight remote/query/diagnostic side command (do NOT nag prematurely!)
        light_side_tools = {
            "iot_set_device", "query_online_info", "query_hardware_state",
            "run_hardware_self_check", "camera_capture", "reminder_manage",
        }
        executed_tools = {
            str(getattr(n, "tool", None) if not isinstance(n, dict) else n.get("tool"))
            for n in (nodes or [])
        }
        if (
            suspended_frame.pause_reason == "USER_PAUSE"
            and executed_tools
            and executed_tools.issubset(light_side_tools)
        ):
            return base_summary, evidence, meta, ResumeDecision(
                decision="HOLD",
                reason="用户显式暂停期间执行轻操作，静默保持挂起不打扰，等待用户主动说「继续」",
                hard_capped=False,
                frame_id=suspended_frame.frame_id,
                source="user_pause_hold",
            )

        # Layer 2: Single fused LLM call when cloud LLM is configured (zero extra RTT!)
        if self.llm is not None and self.llm.configured:
            t_now = time.time() if now is None else float(now)
            cur_room = str(((hw_snap or {}).get("mobility") or {}).get("pose", {}).get("known_room") or "")
            sys_p = (
                "你是家庭具身机器人「理想同学」的任务收尾与恢复仲裁器。\n"
                "你刚完成了一项插队/恢复任务，同时任务栈里有一个此前被暂停/中断的旧任务。\n"
                "请结合真实执行回执与挂起任务上下文，在单次输出中同时决定是否需要恢复旧任务，并生成一句自然连贯的口语回复。\n"
                "严禁输出思考过程或 markdown，仅输出单个 JSON：\n"
                '{"spoken_reply":"自然口语回复","resume_decision":"AUTO_RESUME|ASK_TO_RESUME|DROP","resume_reason":"一句话判断理由"}\n'
                "规则：\n"
                "1. 若新指令与旧任务语义矛盾/已替代/已满足（如准备睡觉全屋关灯 vs 原去开灯），必须输出 DROP，且 spoken_reply 只汇报当前任务，不要提旧任务。\n"
                "2. 若硬护栏上限为 ASK_TO_RESUME，绝不可输出 AUTO_RESUME，只能在 ASK_TO_RESUME 与 DROP 中选择。\n"
                "3. 选 ASK_TO_RESUME 时，必须把当前任务回执与温和追问自然合成一句话。\n"
                "4. 绝不可编造未执行的视觉观察或硬件数字。"
            )
            user_p = (
                f"当前插队指令: 「{interrupt_utterance}」\n"
                f"当前任务真实回执摘要: {base_summary}\n"
                f"当前所在房间: {cur_room}\n"
                f"硬护栏最高允许裁决: {max_allowed} ({guard_rsn})\n"
                f"挂起旧任务帧: {json.dumps(suspended_frame.compact_summary(now=t_now), ensure_ascii=False)}\n"
                "请输出单个 JSON："
            )
            try:
                raw, lmeta = self.llm.chat(
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                    role="resume_arbiter",
                    max_tokens=220,
                    temperature=0.0,
                    timeout=4.0,
                    **({"should_abort": should_abort} if isinstance(self.llm, CloudPlannerClient) else {}),
                )
                m = re.search(r"\{[\s\S]*\}", raw or "")
                if lmeta.get("ok") and m:
                    obj = json.loads(m.group(0))
                    dec = str(obj.get("resume_decision") or "ASK_TO_RESUME").strip().upper()
                    if dec not in ("AUTO_RESUME", "ASK_TO_RESUME", "DROP"):
                        dec = "ASK_TO_RESUME"
                    hard_capped = False
                    # Enforce Layer 1 cap in code — never trust LLM to override physical safety!
                    if max_allowed == "ASK_TO_RESUME" and dec == "AUTO_RESUME":
                        dec = "ASK_TO_RESUME"
                        hard_capped = True
                    spoken = str(obj.get("spoken_reply") or "").strip() or base_summary
                    if hard_capped:
                        # Always rewrite spoken reply when hard-capped so affirmative AUTO_RESUME prose never leaks!
                        spoken = f"{base_summary.rstrip('。！？!? ')}；{self._describe_suspended_frame_brief(suspended_frame)}"
                    elif dec == "ASK_TO_RESUME" and "？" not in spoken and "?" not in spoken:
                        spoken = f"{spoken.rstrip('。！？!? ')}；{self._describe_suspended_frame_brief(suspended_frame)}"
                    elif dec == "DROP" and any(k in spoken for k in ("还要继续", "接着继续", "恢复刚才")):
                        spoken = base_summary
                    spoken, blocked = self.guard_summary(spoken, evidence, rejected, meta)
                    meta["hallucination_blocked"] = bool(meta.get("hallucination_blocked") or blocked)
                    return spoken, evidence, meta, ResumeDecision(
                        decision=dec,
                        reason=str(obj.get("resume_reason") or guard_rsn),
                        hard_capped=hard_capped,
                        frame_id=suspended_frame.frame_id,
                        source="llm_fused",
                    )
            except Exception:
                pass

        # Deterministic offline semantic arbiter fallback
        spoken, rdec = self._offline_resume_arbitrate(
            base_summary, suspended_frame, max_allowed, interrupt_utterance, nodes, iot_devs or []
        )
        return spoken, evidence, meta, rdec
