"""HAL-Agnostic Async Preemptible DAG Skill Orchestrator (v5).

Refactored from 4090 v4 Plane B to run seamlessly over any `RobotHAL` (MockRobotHAL,
future IsaacSimHAL, or future real RK3588 Lvr16ResidentHAL), adding:
  - Continuous 2.5Hz hardware telemetry sync into `HardwareStateBlackboard`
  - HardwareEventBus listener (P0 safety faults immediately stop/fail active mobility & alert user!)
  - Epoch-fenced concurrent DAG scheduling with hierarchical resource conflict resolution
  - Merged streaming NDJSON Interrupt Arbiter + Planner + PreconditionGuard + ScopedCleanupGuard
  - Offline deterministic fallback if cloud planner is unconfigured or unreachable
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields
import json
import math
import re
import threading
import time
import uuid
from typing import Any, Callable, Container, Iterable, Optional, Sequence

from .embodied_memory_mixin import (
    DIRECTIONAL_AUTONOMY_TOOLS, MemoryInboxAdmissionError, reminder_cancellation_schedule,
    reminder_cancellation_target, reminder_operation_key, reminder_repeat_rule,
)
from .evidence_synthesizer import EvidenceSynthesizer, ResumeDecision
from .hal import (
    ActuatorCommitCheck, HardwareEvent, RobotHAL, darkness_trigger_active, is_darkness_trigger,
    projection_trigger_active, projection_trigger_kind,
)
from .intent_router import has_leading_chassis_stop
from .llm_client import CloudPlannerClient
from .plan_compiler import PlanCompiler, expand_reused_dependencies, find_dag_cycle_nodes
from .reactive_planner import AUTO_MOVIE_PLAY_PAT, ReactivePlanner, _split_reminder_request, parse_fitness_target_edit
from .resource_manager import LeaseAuthorization, LeaseSession, ScopedCleanupGuard
from .safety_kernel import (
    DECLINED_PHOTO_PAT,
    HIGH_LOAD_NPU_TOOLS,
    MOBILITY_TOOLS,
    NPU_OVERHEAT_THRESHOLD_C,
    RELATIVE_MOTION_SEQUENCE_ERROR,
    RELATIVE_MOTION_TOOLS,
    SafetyKernel,
    normalize_camera_selector,
    safe_bool,
    safe_float,
    safe_int,
)
from .skill_registry import SkillRouter
from .tool_registry import (
    TOOL_REGISTRY, affected_lease_names, get_action_tool_spec, is_presentation_status,
    resolve_node_resources, resources_conflict,
)
from .world_memory import HardwareStateBlackboard, ProactiveEvent, TaskFrame, WorldBlackboard, WorldGraphStore, scope_private_actuator_fields


MAX_REACT_ROUNDS = 5
MAX_EPOCH_NODES = 128
MAX_EPOCH_UTTERANCE_CHARS = 4096
MAX_FITNESS_EDIT_SESSIONS = 32
# Leave a slot for a replacement turn while the previous planner unwinds.
MAX_ASYNC_PLANNERS = 2
_PROPOSAL_RESTRICTED_TOOLS = frozenset({
    "autonomy_grant_manage", "memory_forget", "forget_memory",
    "teach_room_here", "recover_motion_safe_stop",
})
_PARTIAL_CANCEL_DOMAIN_TOOLS = {
    "pet": {"inspect_pet_here"},
    "nav": {"navigate_to_room", "move_delta", "rotate_deg"},
    "follow": {"start_follow_user", "modify_follow_speed"},
    "light": {"iot_set_device", "ensure_room_light"},
    "media": {"media_player"},
    "ppt": {"presentation_control"},
    "fitness": {"fitness_counter"},
    "record": {"camera_record"},
}


def _allowed_tools_for_origin(origin: str, allowed_tools: Iterable[str] = TOOL_REGISTRY) -> set[str]:
    allowed = set(allowed_tools)
    if origin == "proposal_resolve":
        allowed.difference_update(_PROPOSAL_RESTRICTED_TOOLS)
    return allowed


FAST_SINGLE_TOOLS: frozenset[str] = frozenset(
    {
        "iot_set_device",
        "camera_capture",
        "head_control",
        "reminder_manage",
        "query_hardware_state",
        "run_hardware_self_check",
        "recover_motion_safe_stop",
        "query_online_info",
        "stop_motion",
        "modify_follow_speed",
        "face_recognition",
        "forget_memory",
        "memory_query",
        "memory_upsert",
        "memory_forget",
        "autonomy_grant_manage",
        "presentation_control",
        "audio_volume_control",
        "teach_room_here",
        "suspend_goal_and_ask",
    }
)


def _projection_has_content(actuators: dict[str, Any]) -> bool:
    return (
        str(actuators.get("media_state") or "").lower() in ("playing", "paused")
        or str(actuators.get("presentation_state") or "").lower() == "open"
    )


def _reminder_add_repeat_rule(utterance: str, time_text: str, args: dict[str, Any]) -> str:
    schedule_rule = reminder_repeat_rule(time_text)
    if utterance.count("提醒") <= 1:
        schedule_rule = reminder_repeat_rule(utterance) or schedule_rule
    return schedule_rule or str(args.get("repeat_rule") or "").strip()


def _is_reminder_add(tool: str, args: dict[str, Any]) -> bool:
    return tool == "reminder_manage" and str(args.get("action") or "").strip().lower() == "add"


def _sanitize_spoken_ack(ack: str) -> str:
    """Strip internal planner/engineering jargon so Tina always speaks natural Chinese."""
    s = (ack or "").strip()
    if not s:
        return ""
    if any(k in s for k in ("检测到用户指令", "故拒绝执行", "安全红线严禁")):
        if any(k in s for k in ("投食", "投石", "喂")):
            return "抱歉，宠物投食机属于安全受限设备，我不能随意开关哦。"
        if any(k in s for k in ("锁轮", "底轮")):
            return "抱歉，底轮安全锁无法通过语音解除，需要人工物理开关操作哦。"
        if any(k in s for k in ("室外", "出门", "机场", "下楼", "快递", "遛狗")):
            return "抱歉，我是室内家庭机器人，没办法出门或去室外哦。"
        return "抱歉，这个操作受安全限制，我暂时不能执行哦。"
    # Never let raw Python tool identifiers or planner meta-speak reach TTS
    if re.search(r"\b[a-z]+_[a-z0-9_]+\b", s) or any(k in s for k in ("调用工具", "JSON", "DAG", "SafetyKernel")):
        return ""
    return s.strip()


@dataclass(frozen=True)
class _FitnessTargetEdit:
    sequence: int
    target: int
    session: tuple[str, str, str]
    can_commit: Callable[[], bool]


@dataclass
class DAGNode:
    id: str
    tool: str
    title: str
    args: dict[str, Any]
    depends_on: list[str]
    resources: list[str]
    epoch_id: int
    status: str = "PENDING"  # PENDING | RUNNING | DONE | FAILED | CANCELLED | SKIPPED
    started_at: float = 0.0
    ended_at: float = 0.0
    result: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    utterance: str = ""
    chassis_stop_token: Optional[int] = None
    reset_generation: int = 0
    caller_role: str = "user"
    caller_principal_id: str = ""
    proactive_auth: Optional[dict[str, Any]] = None
    hal_dispatched: bool = False
    fitness_token: Optional[int] = None
    fitness_run_id: str = ""
    action_id: str = ""
    origin_proactive: bool = False
    lease_batch_id: str = ""
    proactive_grant_version: Optional[int] = None
    origin_mem_reset_gen: Optional[int] = None
    deferred_safe_stop_recheck: bool = False
    origin_session_id: str = ""
    origin: str = "user"
    last_edit_seq: int = 0
    fitness_target_edits: tuple[_FitnessTargetEdit, ...] = ()
    fitness_start_edit: Optional[tuple[int, int]] = None
    worker_active: bool = False
    relative_motion_index: Optional[int] = None

    @property
    def fitness_start_edit_seq(self) -> Optional[int]:
        return self.fitness_start_edit[0] if self.fitness_start_edit is not None else None

    def fitness_edits_with(self, edit: _FitnessTargetEdit) -> tuple[_FitnessTargetEdit, ...]:
        applied_sequence = max(self.last_edit_seq, self.fitness_start_edit_seq or 0)
        recent = tuple(
            previous for previous in self.fitness_target_edits
            if previous.session != edit.session and previous.sequence > applied_sequence and previous.can_commit()
        )
        return (*recent, edit)

    def latest_fitness_edit(self) -> Optional[_FitnessTargetEdit]:
        applied_sequence = max(self.last_edit_seq, self.fitness_start_edit_seq or 0)
        for edit in reversed(self.fitness_target_edits):
            if edit.sequence <= applied_sequence:
                break
            if edit.can_commit():
                return edit
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            item.name: copy.deepcopy(getattr(self, item.name))
            for item in fields(self)
            if item.name not in ("proactive_auth", "worker_active", "fitness_target_edits", "fitness_start_edit")
            and (item.name != "relative_motion_index" or self.relative_motion_index is not None)
        }


@dataclass
class _TemporaryLight:
    epoch: int
    write_seq: int
    needs_restore: bool = False


class AsyncPreemptibleOrchestrator:
    """Epoch-fenced async concurrent DAG orchestrator decoupled via RobotHAL."""

    def __init__(
        self,
        hal: RobotHAL,
        wg: WorldGraphStore,
        bb: WorldBlackboard,
        hw_bb: HardwareStateBlackboard,
        llm: CloudPlannerClient,
        *,
        on_task_completed: Optional[Callable[[dict[str, Any]], None]] = None,
        admit_session_memory_write: Optional[Callable[[str, Callable[[], bool]], Optional[Callable[[], None]]]] = None,
    ) -> None:
        self.hal = hal
        self.wg = wg
        self.bb = bb
        self.hw_bb = hw_bb
        self.llm = llm
        self._on_task_completed = on_task_completed
        self._admit_session_memory_write = admit_session_memory_write
        self.skill_router = SkillRouter()
        self.planner = ReactivePlanner(llm=llm, bb=bb, wg=wg, skill_router=self.skill_router)
        self.cleanup = ScopedCleanupGuard(hal=hal, bb=bb)
        self.synthesizer = EvidenceSynthesizer(llm=llm)

        self._state_lock = threading.RLock()
        # Synchronize initial epoch_id with resident RobotHAL so re-attaching never gets fenced by HAL!
        init_ep = int(self.hal.current_epoch()) if hasattr(self.hal, "current_epoch") else 0
        self.epoch_id = init_ep
        self.cleanup.advance_epoch(init_ep)
        self._utterance_seq = 0
        self._turn_seq = 0
        self._active_turn_owners: dict[int, tuple[str, str]] = {}
        self._active_async_planners: set[int] = set()
        self._fitness_edit_seq = 0
        self._confirmed_grants: dict[str, dict[str, Any]] = {}
        self._pa_batches: dict[str, dict[str, Any]] = {}
        self.nodes: dict[str, DAGNode] = {}
        self.node_order: list[str] = []
        self.epoch_utterance = ""
        self._epoch_origin: str = "user"
        self._epoch_speaker_id: str = ""
        self._epoch_speaker_context_stale: Optional[Callable[[], bool]] = None
        self._epoch_present_persons: list[str] = []
        self.epoch_rejected: list[dict[str, str]] = []
        self._epoch_summarized = 0
        self._epoch_needs_observe = False
        self._epoch_react_round = 1
        self._epoch_visited_rooms: list[str] = []
        self._epoch_round_history: list[dict[str, Any]] = []
        self._epoch_resumed_from_frame_id: str = ""
        self._epoch_suppress_resume_arbiter: bool = False
        self._hold_launch_epoch: int = 0
        self._react_thinking_epoch: int = 0
        self._last_resume_decision: dict[str, Any] = {}
        self._streaming_open = False
        self._streaming_open_epoch: int = 0
        # The active planning turn retains this set across its own fallback epoch.
        self._stream_cancel_scope: tuple[int, set[str]] | None = None
        self._finalizing_epoch: int = 0
        self._retiring_session_epoch: int = 0
        self._partial_cancel_pending: Optional[tuple[int, list[str]]] = None
        self._navigation_state_owner: Optional[DAGNode] = None
        self._reset_gen: int = int(self.bb.get_reset_generation()) if hasattr(self.bb, "get_reset_generation") else 0
        self._epoch_reset_gen: int = self._reset_gen
        self._epoch_caller_role: str = "user"
        self._epoch_caller_principal_id: str = ""
        self._epoch_session_id: str = ""
        self._epoch_session_reset_gen: Optional[int] = None
        self._epoch_abort_check: Optional[Callable[[], bool]] = None
        self._epoch_owners: dict[int, str] = {}
        self._epoch_caller_roles: dict[int, str] = {}
        self._epoch_stop_token: int = 0
        self._epoch_mem_reset_gen: int = 1
        self._epoch_proactive_auth: Optional[dict[str, Any]] = None
        self._user_epoch_in_flight: int = 0
        self._temp_light_leases: dict[str, _TemporaryLight] = {}
        self._node_rt_lock = threading.Lock()
        self._node_cancel_events: dict[tuple[int, str], threading.Event] = {}
        self._node_abort_checks: dict[tuple[int, str], Callable[[], bool]] = {}
        self._resetting: bool = False
        self._reflex_stopped_epoch = 0
        self._epoch_done_events: dict[int, threading.Event] = {}
        self._epoch_summaries: dict[int, dict[str, Any]] = {}
        self._auto_resume_child: dict[int, int] = {}
        self._active_threads: set[threading.Thread] = set()
        self._stop_flag = False
        self._stop_event = threading.Event()

        if hasattr(self.wg, "set_grant_change_callback") and hasattr(self.hal, "bump_autonomy_grant_version"):
            self.wg.set_grant_change_callback(self.hal.bump_autonomy_grant_version)
        # Subscribe to RobotHAL proactive hardware events (SAFE_STOP, LOW_BATTERY, OVERHEAT, etc.)
        self._hal_event_cb = self._on_hardware_event
        self.hal.subscribe_events(self._hal_event_cb)
        self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot(), force=True)

        self._sched_thread = threading.Thread(target=self._scheduler_loop, name="dag-scheduler", daemon=True)
        self._sched_thread.start()
        self._hw_thread = threading.Thread(target=self._telemetry_loop, name="hw-telemetry", daemon=True)
        self._hw_thread.start()

    def _spawn_tracked_thread(self, target: Callable[..., Any], args: tuple[Any, ...] = (), name: str = "orch-worker") -> threading.Thread:
        def _run() -> None:
            cur = threading.current_thread()
            try:
                target(*args)
            finally:
                with self._state_lock:
                    self._active_threads.discard(cur)

        th = threading.Thread(target=_run, name=name, daemon=True)
        with self._state_lock:
            if self._stop_flag:
                raise RuntimeError("orchestrator_stopped")
            self._active_threads.add(th)
            try:
                th.start()
            except Exception:
                self._active_threads.discard(th)
                raise
        return th

    def shutdown(self) -> None:
        with self._state_lock:
            self._stop_flag = True
            self._resetting = True
            self._utterance_seq += 1
            self.epoch_id += 1
            new_ep = self.epoch_id
            self.hal.advance_epoch(new_ep)
            self.cleanup.advance_epoch(new_ep)
            now = time.time()
            for n in self.nodes.values():
                if n.status in ("PENDING", "RUNNING"):
                    n.status = "CANCELLED"
                    n.ended_at = now
                    self._signal_node_cancel(n.epoch_id, n.id)
            for ep_k in list(self._epoch_done_events.keys()):
                self._epoch_done_events[ep_k].set()
            self._streaming_open = False
            self._streaming_open_epoch = 0
            self._react_thinking_epoch = 0
            self._hold_launch_epoch = 0
            self._finalizing_epoch = 0
            self._retiring_session_epoch = 0
            worker_threads = list(self._active_threads)
        self._drain_pa_batches("orchestrator_shutdown")
        self._stop_event.set()
        try:
            self.hal.unsubscribe_events(getattr(self, "_hal_event_cb", self._on_hardware_event))
        except Exception:
            pass
        try:
            self.hal.stop_motion(reason="shutdown", epoch_id=new_ep)
        except Exception:
            pass
        try:
            self.hal.fitness_stop(epoch_id=new_ep)
        except Exception:
            pass
        self._sweep_temp_lights(min_ep_exclusive=new_ep + 1)
        try:
            self.cleanup.release_all(reason="shutdown", fence_epoch=new_ep)
        except Exception:
            pass
        deadline = time.monotonic() + 2.5
        for th in [self._sched_thread, self._hw_thread, *worker_threads]:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            try:
                if th.is_alive() and th is not threading.current_thread():
                    th.join(timeout=min(1.5, rem))
            except Exception:
                pass

    def _on_hardware_event(self, ev: HardwareEvent) -> None:
        if self._stop_flag:
            return
        self.hw_bb.record_event(ev)
        self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot(), force=True)
        self.bb.add_trace(f"HW_EVENT:{ev.priority}", f"⚡ [{ev.code}] {ev.message}")

        stopped_follow_token = getattr(ev, "_stopped_follow_token", None)
        camera_stopped_follow = ev.code == "FRONT_CAM_OFFLINE" and (ev.data or {}).get("stopped_follow")
        restore_stopped_follow = ev.code == "HARDWARE_RESTORED" and stopped_follow_token is not None
        if camera_stopped_follow or restore_stopped_follow:
            with self._state_lock:
                matches_lease = self.cleanup.get_lease_token("following") == stopped_follow_token
                if stopped_follow_token is not None:
                    self.cleanup.discard(
                        "following", epoch_id=None if restore_stopped_follow else ev.epoch_id,
                        expected_token=stopped_follow_token,
                    )
                if (camera_stopped_follow or matches_lease) and self.bb.get_task_state() == "FOLLOWING_USER" and not self.hal.is_moving():
                    detail = "硬件恢复，跟随已停止" if restore_stopped_follow else "前视摄像头离线，跟随已停止"
                    self.bb.set_task_state("IDLE", detail)

        if ev.priority == "P0" and (
            ev.category in ("SAFETY_FAULT", "THERMAL", "LOW_BATTERY") or ev.code == "BACK_CAM_OFFLINE"
        ):
            self._apply_hardware_fault(
                ev.category, ev.code, ev.message, event_epoch=ev.epoch_id,
                fitness_fault_run_id=getattr(ev, "_fitness_fault_run_id", None),
                stopped_follow_token=getattr(ev, "_stopped_follow_token", None),
                chassis_fault_stop_token=getattr(ev, "_chassis_fault_stop_token", None),
            )

        # Avoid duplicate spoken alert when recover_motion_safe_stop is actively running (FINAL_SUMMARY will speak it)
        if ev.code == "SAFE_STOP_RECOVERED":
            with self._state_lock:
                has_active_recover = any(
                    n.tool == "recover_motion_safe_stop" and n.status in ("PENDING", "RUNNING")
                    for n in self.nodes.values()
                )
            if has_active_recover:
                return

        # Emit proactive spoken alert into the unified Voice Output Arbiter!
        self.bb.emit_proactive(
            kind="HW_ALERT",
            text=ev.message,
            priority=ev.priority,
            epoch_id=ev.epoch_id,
            meta={"hw_event": ev.to_dict()},
        )

    def _apply_hardware_fault(
        self, category: str, code: str, message: str, *,
        event_epoch: Optional[int] = None,
        fitness_fault_run_id: Optional[str] = None,
        fitness_fault: Optional[tuple[DAGNode, dict[str, Any]]] = None,
        stopped_follow_token: Optional[int] = None,
        chassis_fault_stop_token: Optional[int] = None,
    ) -> None:
        """Freeze the affected tasks once before the stopped fitness worker reports its terminal state."""
        fitness_node, fitness_receipt = fitness_fault if fitness_fault is not None else (None, None)
        stop_chassis = category in ("SAFETY_FAULT", "LOW_BATTERY")
        frozen_frame = None
        follow_frame = None
        terminal_to_notify: list[DAGNode] = []

        def chassis_fault_is_active() -> bool:
            snapshot = self.hal.get_hardware_snapshot()
            if category == "LOW_BATTERY":
                return not snapshot.power.get("charging") and safe_float(snapshot.power.get("battery_pct"), 100.0) <= 10.0
            if code == "WHEELS_INHIBITED":
                return bool(snapshot.mobility.get("wheels_inhibited"))
            return snapshot.mobility.get("nav_stack_state") in ("SAFE_STOP", "FAULT")

        with self._state_lock:
            cur_ep = self.epoch_id
            if self._stop_flag or self._resetting:
                return
            if stop_chassis and (
                (event_epoch is not None and event_epoch != cur_ep) or not chassis_fault_is_active()
            ):
                if stopped_follow_token is not None:
                    self.cleanup.discard("following", epoch_id=event_epoch, expected_token=stopped_follow_token)
                return
            if fitness_fault_run_id is not None and (
                event_epoch != cur_ep
                or (fitness_fault_run_id and any(n.fitness_run_id == fitness_fault_run_id for n in self.nodes.values()))
            ):
                # The fitness worker owns this checkpoint, even if the alert reaches us after it completes.
                return
            if fitness_node is not None and (
                self.nodes.get(fitness_node.id) is not fitness_node
                or fitness_node.status != "RUNNING"
                or self._node_cancelled_or_stale(fitness_node)
            ):
                return

            def is_impacted(node: DAGNode) -> bool:
                if node.status not in ("PENDING", "RUNNING"):
                    return False
                if category == "THERMAL":
                    return node.tool in HIGH_LOAD_NPU_TOOLS
                if code == "BACK_CAM_OFFLINE":
                    return node.tool == "fitness_counter"
                return (
                    "chassis" in node.resources or "motion_domain" in node.resources
                    or node.tool in MOBILITY_TOOLS or node.tool == "fitness_counter"
                )

            impacted_nodes = [node for node in self.nodes.values() if is_impacted(node)]
            affected_fitness = next(
                (node for node in impacted_nodes if node.tool == "fitness_counter" and node.status == "RUNNING"),
                None,
            )
            # Freeze dependents alongside impacted tasks so unrelated work can continue.
            frozen_ids = {node.id for node in impacted_nodes}
            changed = True
            while changed:
                changed = False
                for node in self.nodes.values():
                    if node.id not in frozen_ids and node.status in ("PENDING", "RUNNING"):
                        if any(dep in frozen_ids for dep in node.depends_on):
                            frozen_ids.add(node.id)
                            changed = True

            fault_rgen = self._epoch_reset_gen
            has_follow_impacted = stop_chassis and "following" in self.cleanup.snapshot()["active_leases"] and (
                stopped_follow_token is None or stopped_follow_token == self.cleanup.get_lease_token("following")
            )
            if impacted_nodes:
                frozen_frame = self._freeze_current_epoch_to_frame_locked(
                    pause_reason="HW_FAULT",
                    resume_hint=code,
                    only_node_ids=frozen_ids,
                )
            follow_is_checkpointed = frozen_frame is not None and any(
                node.get("tool") == "start_follow_user" and node.get("status") == "PAUSED" for node in frozen_frame.nodes
            )
            if has_follow_impacted and not follow_is_checkpointed:
                follow_frame = self._freeze_current_epoch_to_frame_locked(
                    pause_reason="HW_FAULT",
                    resume_hint=code,
                    include_persistent_follow=True,
                    only_node_ids=set(),
                )
            for node in impacted_nodes:
                if node is not fitness_node:
                    node.status = "FAILED"
                    node.error = message
                    node.ended_at = time.time()
                    self._signal_node_cancel(node.epoch_id, node.id)
                    if not node.worker_active:
                        terminal_to_notify.append(node)
            if frozen_frame is not None or follow_frame is not None:
                self._epoch_suppress_resume_arbiter = True

        def fault_is_current() -> bool:
            # WorldBlackboard calls this while holding its own locks.
            return self.epoch_id == cur_ep and not self._stop_flag and not self._resetting and (
                fitness_node is None
                or (self.nodes.get(fitness_node.id) is fitness_node and fitness_node.status == "RUNNING")
            )

        if stop_chassis:
            # Wheel patches already latch under the HAL lock. Other fault notifications can
            # arrive after recovery, so fence the follow-up stop at the HAL commit point.
            if chassis_fault_stop_token is not None or stopped_follow_token is None:
                receipt = self.hal.stop_motion(
                    reason=code, epoch_id=cur_ep, chassis_only=True,
                    expected_stop_token=chassis_fault_stop_token,
                    can_commit=lambda _actuators: fault_is_current() and chassis_fault_is_active(),
                )
                if stopped_follow_token is None and receipt.get("ok"):
                    stopped_follow_token = receipt.get("stopped_follow_token")
            if stopped_follow_token is not None:
                self.cleanup.discard("following", epoch_id=cur_ep, expected_token=stopped_follow_token)
        if fitness_node is not None and fitness_receipt is not None:
            if frozen_frame is not None:
                for saved in frozen_frame.nodes:
                    if saved["id"] != fitness_node.id or saved["status"] != "PAUSED":
                        continue
                    target = int(fitness_receipt["target_count"])
                    count = min(target, int(fitness_receipt["count"]))
                    saved["args"].update(start_count=count, target_count=target)
                    if count >= target:
                        saved["status"] = "DONE"
                    frozen_frame.checkpoints["fitness"] = {
                        "node_id": fitness_node.id,
                        "run_id": fitness_node.fitness_run_id,
                        "exercise": fitness_receipt["exercise"],
                        "done_count": count,
                        "target_count": target,
                        "demo_video": fitness_receipt["demo_video"],
                    }
                    break
        elif fitness_fault_run_id is None and affected_fitness is not None:
            fitness_stop = self.hal.fitness_stop(epoch_id=cur_ep, run_id=affected_fitness.fitness_run_id)
            if fitness_stop.get("ok"):
                self._sync_fitness_checkpoint_after_stop(frozen_frame, fitness_stop)
        for terminal_node in terminal_to_notify:
            self._notify_pa_node_terminal(terminal_node)
        for frame in (follow_frame, frozen_frame):
            if frame is None or not (frame.remaining_nodes() or (frame.checkpoints or {}).get("pending_react")):
                continue
            pushed = self.bb.push_task_frame(frame, expected_reset_gen=fault_rgen, can_publish=fault_is_current)
            if pushed is not None:
                self.bb.add_trace(
                    "TASK_FRAME_FROZEN",
                    f"🧊 P0硬件故障({code})已冻结任务帧 {frame.frame_id}「{frame.original_utterance}」待排障后询问恢复",
                )
        if fault_is_current() and (not stop_chassis or chassis_fault_is_active()):
            self.bb.set_task_state("FAULT" if "SAFE_STOP" in code else "IDLE", message)

    def _telemetry_loop(self) -> None:
        while not self._stop_flag and not self._stop_event.is_set():
            try:
                with self._state_lock:
                    ep_now = self.epoch_id
                    running = [
                        {
                            "id": n.id,
                            "tool": n.tool,
                            "title": n.title,
                            "status": n.status,
                            "epoch_id": int(n.epoch_id),
                            "owner_principal_id": str(n.caller_principal_id or ""),
                            "caller_role": str(n.caller_role or "user"),
                            "origin_proactive": bool(n.origin_proactive),
                        }
                        for n in self.nodes.values()
                        if n.status in ("PENDING", "RUNNING")
                    ]
                leases = self.cleanup.snapshot()["active_leases"]
                if hasattr(self.hal, "update_runtime_overlay"):
                    self.hal.update_runtime_overlay(leases, running)
                snap = self.hal.get_hardware_snapshot()
                snap.runtime = {
                    "epoch_id": ep_now,
                    "active_leases": leases,
                    "running_tasks": running,
                }
                self.hw_bb.update_snapshot(snap)
                if snap.connectivity.get("mijia_iot_ok") is True:
                    self._sweep_temp_lights(retry_pending=True)
            except Exception:
                pass
            self._stop_event.wait(0.35)

    def _is_stale(self, ep: int) -> bool:
        with self._state_lock:
            return self._stop_flag or self._resetting or ep < self.epoch_id

    @staticmethod
    def _is_abort_triggered(cb: Optional[Callable[[], bool]]) -> bool:
        if cb is None:
            return False
        try:
            return bool(cb())
        except Exception:
            return True

    def _register_node_runtime(self, ep: int, nid: str, abort_check: Optional[Callable[[], bool]] = None) -> threading.Event:
        k = (int(ep), str(nid))
        with self._node_rt_lock:
            ev = self._node_cancel_events.get(k)
            if ev is None:
                ev = threading.Event()
                self._node_cancel_events[k] = ev
            if abort_check is not None:
                self._node_abort_checks[k] = abort_check
            if len(self._node_cancel_events) > 256:
                cur_ep = int(ep)
                for old_k in [ok for ok in self._node_cancel_events if ok[0] < cur_ep - 8]:
                    self._node_cancel_events.pop(old_k, None)
                    self._node_abort_checks.pop(old_k, None)
            return ev

    def _reserve_epoch_capacity_locked(self, tasks: Sequence[dict[str, Any]]) -> bool:
        excess = len(self.node_order) + len(tasks) - MAX_EPOCH_NODES
        if excess <= 0:
            return True
        protected = {
            dep
            for node in self.nodes.values()
            if node.worker_active or node.status in ("PENDING", "RUNNING")
            for dep in node.depends_on
        }
        protected.update(str(dep) for task in tasks for dep in (task.get("depends_on") or ()))
        removable = [
            nid for nid in self.node_order
            if nid not in protected and self.nodes[nid].status not in ("PENDING", "RUNNING")
            and not self.nodes[nid].worker_active
        ]
        if len(removable) < excess:
            return False
        dropped = set(removable[:excess])
        with self._node_rt_lock:
            for nid in dropped:
                node = self.nodes.pop(nid)
                key = (node.epoch_id, nid)
                self._node_cancel_events.pop(key, None)
                self._node_abort_checks.pop(key, None)
        self.node_order = [nid for nid in self.node_order if nid not in dropped]
        return True

    def _signal_node_cancel(self, ep: int, nid: str) -> None:
        with self._node_rt_lock:
            ev = self._node_cancel_events.get((int(ep), str(nid)))
        if ev is not None:
            ev.set()

    def _cancel_node_execution(self, node: DAGNode) -> None:
        cancel_event = self._node_cancel_event(node.epoch_id, node.id)
        if cancel_event is None:
            return
        if node.tool in MOBILITY_TOOLS:
            cancel_motion = getattr(self.hal, "cancel_motion", None)
            if callable(cancel_motion):
                receipt = cancel_motion(cancel_event, epoch_id=node.epoch_id)
                if node.tool == "start_follow_user" and receipt.get("follow_token") is not None:
                    self.cleanup.discard("following", epoch_id=node.epoch_id, expected_token=receipt["follow_token"])
        elif node.tool == "fitness_counter":
            cancel_fitness = getattr(self.hal, "cancel_fitness", None)
            if callable(cancel_fitness):
                cancel_fitness(cancel_event, epoch_id=node.epoch_id)
        elif node.tool == "media_player":
            cancel_media = getattr(self.hal, "cancel_media", None)
            if callable(cancel_media):
                receipt = cancel_media(cancel_event, epoch_id=node.epoch_id)
                if receipt.get("_media_token") is not None:
                    # Serialize lease removal against publication of the HAL receipt.
                    with self._state_lock:
                        self.cleanup.discard(
                            "media_playing", epoch_id=node.epoch_id, expected_token=receipt["_media_token"],
                        )

    def _node_cancel_event(self, ep: int, nid: str) -> Optional[threading.Event]:
        with self._node_rt_lock:
            return self._node_cancel_events.get((int(ep), str(nid)))

    def _node_abort_check(self, ep: int, nid: str) -> Optional[Callable[[], bool]]:
        with self._node_rt_lock:
            return self._node_abort_checks.get((int(ep), str(nid)))

    def _node_cancelled_or_stale(self, node: DAGNode, *, check_chassis_token: bool = False) -> bool:
        with self._state_lock:
            if self._stop_flag or self._resetting or node.epoch_id < self.epoch_id:
                return True
            if node.status in ("CANCELLED", "FAILED"):
                return True
            if node.reset_generation and node.reset_generation != self._reset_gen:
                return True
        ev = self._node_cancel_event(node.epoch_id, node.id)
        if ev is not None and ev.is_set():
            return True
        if self._is_abort_triggered(self._node_abort_check(node.epoch_id, node.id)):
            return True
        if check_chassis_token and node.chassis_stop_token is not None and hasattr(self.hal, "get_chassis_stop_token"):
            if int(self.hal.get_chassis_stop_token()) != int(node.chassis_stop_token):
                return True
        return False

    def _get_or_create_epoch_event_locked(self, ep: int) -> threading.Event:
        ev = self._epoch_done_events.get(ep)
        if ev is None:
            ev = threading.Event()
            self._epoch_done_events[ep] = ev
        if len(self._epoch_done_events) > 32:
            for old_k in sorted(self._epoch_done_events.keys())[:-32]:
                self._epoch_done_events.pop(old_k, None)
        return ev

    def _sweep_temp_lights(
        self, *, min_ep_exclusive: Optional[int] = None, exact_ep: Optional[int] = None,
        retry_pending: bool = False,
    ) -> None:
        with self._state_lock:
            reset_gen = self._reset_gen
            to_off = [
                (did, light) for did, light in self._temp_light_leases.items()
                if (retry_pending and light.needs_restore)
                or light.epoch == exact_ep
                or (min_ep_exclusive is not None and light.epoch < min_ep_exclusive)
            ]
        for did, light in to_off:
            try:
                result = self.hal.set_iot_device(
                    did, "off", expected_write_seq=light.write_seq,
                    can_commit=lambda _actuators: self._reset_gen == reset_gen,
                )
                if result.get("ok") or result.get("superseded_write") or result.get("not_found"):
                    with self._state_lock:
                        if self._temp_light_leases.get(did) is light:
                            self._temp_light_leases.pop(did, None)
            except Exception:
                pass

    def _fail_cycle_nodes_locked(self) -> list[str]:
        cyc = find_dag_cycle_nodes([nd for nd in self.nodes.values() if nd.status in ("PENDING", "RUNNING")])
        if not cyc:
            return []
        now_c = time.time()
        for cid in cyc:
            nd = self.nodes.get(cid)
            if nd and nd.status in ("PENDING", "RUNNING"):
                nd.status = "FAILED"
                nd.error = "dag_cycle_detected"
                nd.ended_at = now_c
                if not hasattr(self, "_cycle_failed_pending_notify"):
                    self._cycle_failed_pending_notify = []
                self._cycle_failed_pending_notify.append(nd)
        return sorted(cyc)

    def _signal_epoch_done_locked(self, ep: int, summary: Optional[dict[str, Any]] = None) -> None:
        if self._user_epoch_in_flight == ep:
            self._user_epoch_in_flight = 0
        if summary is not None:
            self._epoch_summaries[ep] = summary
            if len(self._epoch_summaries) > 32:
                for old_k in sorted(self._epoch_summaries.keys())[:-32]:
                    self._epoch_summaries.pop(old_k, None)
        self._get_or_create_epoch_event_locked(ep).set()

    def _settle_stale_session_epoch(self, ep: int, abort_check: Optional[Callable[[], bool]]) -> bool:
        if not self._is_abort_triggered(abort_check):
            return False
        cancelled: list[DAGNode] = []
        with self._state_lock:
            if (
                self.epoch_id == ep and self._epoch_abort_check is abort_check
                and self._retiring_session_epoch != ep and ep not in self._epoch_summaries
            ):
                if self._react_thinking_epoch == ep:
                    self._react_thinking_epoch = 0
                if self._streaming_open_epoch == ep:
                    self._streaming_open = False
                    self._streaming_open_epoch = 0
                if self._hold_launch_epoch == ep:
                    self._hold_launch_epoch = 0
                self._retiring_session_epoch = ep
                self._epoch_summarized = 0
                for node in self.nodes.values():
                    if (
                        node.epoch_id == ep and node.status in ("PENDING", "RUNNING")
                        and self._node_abort_check(ep, node.id) is abort_check
                    ):
                        if node.status == "PENDING":
                            cancelled.append(node)
                        node.status = "CANCELLED"
                        node.ended_at = time.time()
                        self._signal_node_cancel(ep, node.id)
        for node in cancelled:
            self._notify_pa_node_terminal(node)
        return True

    def _finalize_retired_session(self, ep: int, caller_role: str, principal: str, session_id: str) -> None:
        cleaned: list[str] = []
        try:
            candidates = self.cleanup.snapshot_session_leases(ep, caller_role, principal, session_id)
            retired = {
                name: (instance, serial) for name, (instance, serial, check) in candidates.items()
                if self._is_abort_triggered(check)
            }
            cleaned = self.cleanup.release_instances(
                {name: instance for name, (instance, _) in retired.items()},
                reason="session_reset", fence_epoch=ep, is_stale=lambda: self._is_stale(ep),
                expected_serials={name: serial for name, (_, serial) in retired.items()},
            )
        except Exception as exc:
            self.bb.add_trace("SESSION_CLEANUP_ERR", f"Epoch {ep} cleanup failed: {exc}")
        finally:
            with self._state_lock:
                if self.epoch_id == ep and self._retiring_session_epoch == ep:
                    if "follow_stop" in cleaned and self.bb.get_task_state() == "FOLLOWING_USER":
                        self.bb.set_task_state("IDLE", "")
                    if self._partial_cancel_pending is not None and self._partial_cancel_pending[0] == ep:
                        self._partial_cancel_pending = None
                    self._retiring_session_epoch = 0
                    self._epoch_summarized = ep
                    self._signal_epoch_done_locked(
                        ep, {"epoch_id": ep, "cancelled": True, "dropped": "session_reset", "cleaned": cleaned},
                    )
                if self._finalizing_epoch == ep:
                    self._finalizing_epoch = 0

    def retire_session_follow(self, session_id: str, authorization_scope: str = "") -> None:
        """Retire the exact follow associated with a closing session or revoked API request."""
        with self._state_lock:
            follow = self.cleanup.snapshot_session_lease("following", session_id)
        if follow is None:
            return
        instance, serial, abort_check = follow
        if not session_id and (
            not authorization_scope
            or not isinstance(abort_check, LeaseAuthorization)
            or abort_check.scope != authorization_scope
            or not self._is_abort_triggered(abort_check)
        ):
            return
        self.cleanup.release_instances(
            {"following": instance}, reason="session_closed",
            expected_serials={"following": serial},
        )
        self._clear_idle_follow_state()

    def _clear_idle_follow_state(self) -> None:
        with self._state_lock:
            if self.bb.get_task_state() == "FOLLOWING_USER" and not self.hal.is_moving():
                self.bb.set_task_state("IDLE", "")

    def _epoch_session_meta_locked(self) -> dict[str, Any]:
        return {
            "target_session_id": self._epoch_session_id,
            "target_session_reset_gen": self._epoch_session_reset_gen,
        }

    def _set_control_epoch_owner_locked(
        self, caller_role: str, caller_principal_id: str, session_id: str,
        session_reset_gen: Optional[int], abort_check: Optional[Callable[[], bool]],
    ) -> dict[str, Any]:
        self._epoch_caller_role = str(caller_role or "user").strip().lower()
        self._epoch_caller_principal_id = str(caller_principal_id or "").strip()
        self._epoch_session_id = str(session_id or "").strip()
        self._epoch_session_reset_gen = session_reset_gen
        self._epoch_abort_check = abort_check
        self._epoch_reset_gen = self._reset_gen
        self._record_epoch_owner_locked(self.epoch_id, self._epoch_caller_principal_id, self._epoch_caller_role)
        return {
            **self._epoch_session_meta_locked(),
            "target_principal_id": self._epoch_caller_principal_id,
            "target_role": self._epoch_caller_role,
            "scoped_to_requester": True,
        }

    def _open_stream_cancel_scope_locked(self) -> set[str] | None:
        scope = self._stream_cancel_scope
        if (
            scope is not None and self._streaming_open
            and scope[0] == self._streaming_open_epoch == self.epoch_id
        ):
            return scope[1]
        return None

    def has_active_tasks(self) -> bool:
        with self._state_lock:
            if self._streaming_open:
                return True
            if self._partial_cancel_pending and self._partial_cancel_pending[0] == self.epoch_id:
                return True
            if self.epoch_id > 0 and self.epoch_id in (self._react_thinking_epoch, self._retiring_session_epoch):
                return True
            return any(n.status in ("PENDING", "RUNNING") for n in self.nodes.values())

    def get_active_tasks_summary(
        self, caller_role: str = "admin", caller_principal_id: str = ""
    ) -> list[dict[str, Any]]:
        is_admin = str(caller_role or "user").strip().lower() == "admin"
        owned_ids = self._snapshot_owner_ids(caller_role, caller_principal_id)
        with self._state_lock:
            items = [
                {"id": n.id, "tool": n.tool, "title": n.title, "status": n.status, "args": copy.deepcopy(n.args)}
                for nid in self.node_order
                for n in [self.nodes.get(nid)]
                if n and n.status in ("PENDING", "RUNNING")
                and (is_admin or str(n.caller_principal_id or "").strip() in owned_ids)
            ]
            if (
                not items and self._react_thinking_epoch == self.epoch_id and self.epoch_id > 0
                and (is_admin or str(self._epoch_caller_principal_id or "").strip() in owned_ids)
            ):
                items.append(
                    {
                        "id": "react_think",
                        "tool": "react_loop",
                        "title": f"多轮探索规划中(第{self._epoch_react_round}轮)",
                        "status": "RUNNING",
                        "args": {"visited_rooms": list(self._epoch_visited_rooms)},
                    }
                )
            return items

    def _record_epoch_owner_locked(self, ep: int, principal_id: str, caller_role: str = "user") -> None:
        ep_i = int(ep)
        self._epoch_owners[ep_i] = str(principal_id or "")
        self._epoch_caller_roles[ep_i] = str(caller_role or "user")
        if len(self._epoch_owners) > 64:
            oldest = sorted(self._epoch_owners)[:-32]
            for k in oldest:
                self._epoch_owners.pop(k, None)
                self._epoch_caller_roles.pop(k, None)

    def record_epoch_owner(self, ep: int, principal_id: str, caller_role: str = "user") -> None:
        with self._state_lock:
            self._record_epoch_owner_locked(ep, principal_id, caller_role=caller_role)


    def register_confirmed_autonomy_grant(
        self,
        spec: dict[str, Any],
        *,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        reset_gen: Optional[int] = None,
    ) -> str:
        cid = f"cgrant_{uuid.uuid4().hex[:10]}"
        with self._state_lock:
            rg = int(self._reset_gen if reset_gen is None else reset_gen)
            self._confirmed_grants[cid] = {
                "spec": copy.deepcopy(dict(spec or {})),
                "role": str(caller_role or "user").strip().lower(),
                "principal_id": str(caller_principal_id or "").strip(),
                "reset_gen": rg,
                "created_at": time.time(),
            }
            if len(self._confirmed_grants) > 64:
                for ok_k in list(self._confirmed_grants.keys())[:-64]:
                    self._confirmed_grants.pop(ok_k, None)
        return cid

    def _consume_confirmed_autonomy_grant(
        self,
        confirm_id: str,
        *,
        caller_role: str,
        caller_principal_id: str,
        requested_tools: Sequence[str],
        reset_gen: Optional[int],
    ) -> Optional[dict[str, Any]]:
        cid = str(confirm_id or "").strip()
        if not cid:
            return None
        role_l = str(caller_role or "user").strip().lower()
        pid_s = str(caller_principal_id or "").strip()
        with self._state_lock:
            rec = self._confirmed_grants.get(cid)
            if not rec:
                return None
            if int(rec.get("reset_gen", -1)) != int(self._reset_gen if reset_gen is None else reset_gen):
                return None
            r_pid = str(rec.get("principal_id") or "").strip()
            r_role = str(rec.get("role") or "user").strip().lower()
            if role_l != "admin" and r_pid != pid_s:
                return None
            if r_role != role_l and role_l != "admin":
                return None
            spec = dict(rec.get("spec") or {})
            spec_tools = {str(x).strip() for x in (spec.get("allowed_tools") or []) if str(x).strip()}
            req_tools = {str(x).strip() for x in (requested_tools or []) if str(x).strip()}
            if spec_tools and req_tools and not req_tools.issubset(spec_tools):
                return None
            self._confirmed_grants.pop(cid, None)
            return spec

    def _notify_pa_node_terminal(self, node: DAGNode) -> None:
        pa = node.proactive_auth if isinstance(node.proactive_auth, dict) else None
        bid = str((pa or {}).get("_batch_id") or "")
        if not bid:
            return
        cb = None
        all_ok = True
        detail = ""
        with self._state_lock:
            b = self._pa_batches.get(bid)
            if not b or b.get("invoked"):
                return
            b["terminal"][node.id] = (node.status, str(node.error or ""))
            if len(b["terminal"]) < len(b["node_ids"]):
                return
            b["invoked"] = True
            self._pa_batches.pop(bid, None)
            cb = b.get("cb")
            bad = [(nid, st, err) for nid, (st, err) in b["terminal"].items() if st != "DONE"]
            all_ok = (len(bad) == 0)
            detail = "; ".join(f"{nid}:{st}({err})" for nid, st, err in bad[:3])
        if callable(cb):
            try:
                cb(all_ok, detail)
            except Exception:
                pass

    def _drain_pa_batches(self, reason: str) -> None:
        cbs: list[Callable[[bool, str], Any]] = []
        with self._state_lock:
            for bid in list(self._pa_batches.keys()):
                b = self._pa_batches.pop(bid, None)
                if not b or b.get("invoked"):
                    continue
                b["invoked"] = True
                cb = b.get("cb")
                if callable(cb):
                    cbs.append(cb)
        for cb in cbs:
            try:
                cb(False, reason)
            except Exception:
                pass

    def get_epoch_owner(self, ep: Optional[int]) -> str:
        if ep is None:
            return ""
        with self._state_lock:
            if int(ep) in self._epoch_owners:
                return self._epoch_owners[int(ep)]
            if int(ep) == int(self.epoch_id):
                return str(self._epoch_caller_principal_id or "")
            for nd in self.nodes.values():
                if int(nd.epoch_id) == int(ep) and nd.caller_principal_id:
                    return str(nd.caller_principal_id)
            return ""

    def get_epoch_role(self, ep: Optional[int]) -> str:
        if ep is None:
            return "admin"
        with self._state_lock:
            if int(ep) in self._epoch_caller_roles:
                return self._epoch_caller_roles[int(ep)]
            if int(ep) == int(self.epoch_id):
                return str(self._epoch_caller_role or "user")
            for nd in self.nodes.values():
                if int(nd.epoch_id) == int(ep) and nd.caller_role:
                    return str(nd.caller_role)
            return "admin"

    def scope_hardware_snapshot(
        self, hw_snap: dict[str, Any], caller_role: str, caller_principal_id: str
    ) -> dict[str, Any]:
        role = str(caller_role or "user").strip().lower()
        scoped = dict(scope_private_actuator_fields(
            hw_snap, role, lambda owner: self._caller_owns_principal(role, caller_principal_id, owner),
        ))
        if role == "admin":
            return scoped
        if isinstance(scoped.get("runtime"), dict):
            runtime = dict(scoped["runtime"])
            runtime["running_tasks"] = [
                task for task in (runtime.get("running_tasks") or ())
                if isinstance(task, dict)
                and task.get("epoch_id") == runtime.get("epoch_id")
                and self._caller_owns_principal(caller_role, caller_principal_id, str(task.get("owner_principal_id") or ""))
            ]
            scoped["runtime"] = runtime
        return scoped

    def _snapshot_owner_ids(self, role: str, principal_id: str) -> frozenset[str]:
        """Resolve aliases for a snapshot before entering a runtime critical section."""
        principal = str(principal_id or "").strip()
        if str(role or "user").strip().lower() == "admin" or not principal:
            return frozenset()
        owned_ids = {principal}
        try:
            owned_ids.update(self.wg.resolve_owned_person_ids(principal) or ())
        except Exception:
            pass
        return frozenset(owned_ids)

    def get_dag_snapshot(
        self,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        *,
        owned_person_ids: Optional[frozenset[str]] = None,
    ) -> dict[str, Any]:
        with self._state_lock:
            if self.epoch_id not in self._epoch_owners and self._epoch_caller_principal_id:
                self._record_epoch_owner_locked(self.epoch_id, self._epoch_caller_principal_id, self._epoch_caller_role)
            ep_owner = str(self._epoch_owners.get(self.epoch_id, self._epoch_caller_principal_id or ""))
            snapshot = {
                "epoch_id": self.epoch_id,
                "epoch_owner_principal_id": ep_owner,
                "utterance": self.epoch_utterance,
                "streaming_open": self._streaming_open,
                "task_state": self.bb.get_task_state(),
                "nodes": [self.nodes[nid].to_dict() for nid in self.node_order if nid in self.nodes],
                "rejected": list(self.epoch_rejected),
                "leases": self.cleanup.snapshot(),
                "task_frame_stack": self.bb.list_active_task_frames(read_only=True),
                "last_resume_decision": dict(self._last_resume_decision),
            }
        return self._scope_dag_snapshot(snapshot, caller_role, caller_principal_id, owned_person_ids)

    def _scope_dag_snapshot(
        self,
        snapshot: dict[str, Any],
        caller_role: str,
        caller_principal_id: str,
        owned_person_ids: Optional[frozenset[str]] = None,
    ) -> dict[str, Any]:
        if str(caller_role or "admin").strip().lower() == "admin":
            return snapshot
        owned_ids = owned_person_ids
        if owned_ids is None:
            owned_ids = self._snapshot_owner_ids(caller_role, caller_principal_id)
        epoch_owner = snapshot["epoch_owner_principal_id"]
        snapshot["nodes"] = [
            node for node in snapshot["nodes"]
            if str(node.get("caller_principal_id") or (
                "" if node["origin_proactive"] or node.get("caller_role") == "admin" else epoch_owner
            )).strip()
            in owned_ids
        ]
        if epoch_owner.strip() not in owned_ids:
            snapshot.update(epoch_owner_principal_id="", utterance="", rejected=[])
        visible_frames = [frame for frame in snapshot["task_frame_stack"] if self._frame_owner_id(frame) in owned_ids]
        snapshot["task_frame_stack"] = visible_frames
        resume = snapshot["last_resume_decision"]
        resume_owner = str(resume.get("owner_principal_id") or "").strip()
        resume_frame_id = str(resume.get("frame_id") or "").strip()
        if resume_owner:
            if resume_owner not in owned_ids:
                snapshot["last_resume_decision"] = {}
        elif not resume_frame_id or not any(
            str(frame.get("frame_id") or "").strip() == resume_frame_id for frame in visible_frames
        ):
            snapshot["last_resume_decision"] = {}
        return snapshot

    def _emergency_stop_chassis(
        self, expected_reset_gen: Optional[int], abort_check: Optional[Callable[[], bool]],
        defer_reconciliation: Optional[Callable[[Callable[[], None]], None]],
        expected_motion_stop_token: Optional[int] = None,
    ) -> dict[str, Any]:
        refusal = ""
        admitted_epoch = 0
        admitted_generation = 0
        admitted_sequences = (0, 0)

        def admit(_: dict[str, Any]) -> bool:
            nonlocal refusal, admitted_epoch, admitted_generation, admitted_sequences
            # This predicate runs under the HAL lock and uses only published runtime and session state.
            admitted_generation = self._reset_gen
            if self._stop_flag or self._resetting or (
                expected_reset_gen is not None and int(expected_reset_gen) != admitted_generation
            ):
                refusal = "reset_before_reflex"
                return False
            if self._is_abort_triggered(abort_check):
                refusal = "reflex_admission_aborted"
                return False
            admitted_epoch = self.epoch_id
            admitted_sequences = (self._utterance_seq, self._turn_seq)
            return True

        stop_fence = (
            {"expected_stop_token": expected_motion_stop_token}
            if expected_motion_stop_token is not None else {}
        )
        receipt = self.hal.stop_motion(reason="voice_reflex_stop", chassis_only=True, can_commit=admit, **stop_fence)
        if refusal:
            return {"ok": False, "dropped": refusal, "reflex": "STOP_CHASSIS"}
        if not receipt.get("ok"):
            self.bb.add_trace("REFLEX_WARN", "语音快反射急停未获 HAL 成功回执")
            return {
                "ok": False, "reflex": "STOP_CHASSIS", "hal": receipt,
                "error": str(receipt.get("error") or "stop_motion_failed"),
            }

        if defer_reconciliation is None:
            self._reconcile_chassis_stop(receipt, admitted_epoch, admitted_generation)
        else:
            defer_reconciliation(lambda: self._reconcile_chassis_stop(receipt, admitted_epoch, admitted_generation))
        return {
            "ok": True, "reflex": "STOP_CHASSIS", "hal": receipt,
            "_cancel_fence": (admitted_epoch, *admitted_sequences, int(receipt["stop_token"])),
        }

    def _reconcile_chassis_stop(self, receipt: dict[str, Any], admitted_epoch: int, admitted_generation: int) -> None:
        stop_token = int(receipt["stop_token"])
        stopped_follow_token = receipt.get("stopped_follow_token")
        with self._state_lock:
            if not self._resetting and self._reset_gen == admitted_generation:
                self._reflex_stopped_epoch = max(self._reflex_stopped_epoch, admitted_epoch)
                for node in self.nodes.values():
                    if (
                        node.status in ("PENDING", "RUNNING")
                        and (node.tool in MOBILITY_TOOLS or node.tool == "modify_follow_speed")
                        and node.epoch_id <= admitted_epoch
                        and (node.chassis_stop_token is None or node.chassis_stop_token < stop_token)
                    ):
                        node.status = "CANCELLED"
                        node.ended_at = time.time()
                        node.error = "语音快反射急停取消"
                        self._signal_node_cancel(node.epoch_id, node.id)
                follow_lease_token = self.cleanup.get_lease_token("following")
                if follow_lease_token is None or (
                    stopped_follow_token is not None and follow_lease_token <= stopped_follow_token
                ):
                    self.cleanup.discard("following", expected_token=follow_lease_token)
                if self.bb.get_task_state() in ("NAVIGATING", "FOLLOWING_USER") and not self.hal.is_moving():
                    self.bb.set_task_state("IDLE", "语音快反射急停")
        self.bb.add_trace("REFLEX_BYPASS", "语音快反射已刹停底盘 (STOP_CHASSIS)")

    def handle_reflex_signal(
        self,
        reflex: str,
        *,
        expected_reset_gen: Optional[int] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        abort_check: Optional[Callable[[], bool]] = None,
        defer_reconciliation: Optional[Callable[[Callable[[], None]], None]] = None,
        expected_motion_stop_token: Optional[int] = None,
    ) -> dict[str, Any]:
        """<5ms pre-cloud local safety reflex (STOP_CHASSIS / SLOW_DOWN / SPEED_UP)."""
        if reflex == "STOP_CHASSIS":
            return self._emergency_stop_chassis(
                expected_reset_gen, abort_check, defer_reconciliation, expected_motion_stop_token,
            )
        with self._state_lock:
            if self._resetting or (expected_reset_gen is not None and int(expected_reset_gen) != self._reset_gen):
                return {"ok": False, "dropped": "reset_before_reflex", "reflex": reflex}
        if reflex in ("SLOW_DOWN", "SPEED_UP"):
            role_rx = str(caller_role or "user").strip().lower()
            ok_own, ftok = self.cleanup.get_lease_if_owned_by("following", caller_principal_id=caller_principal_id, caller_role=role_rx)
            if not ok_own:
                if role_rx != "admin":
                    return {"ok": False, "forbidden": True, "error": "仅当前跟随任务发起者或管理员可调整跟随速度", "reflex": reflex}
                if self.cleanup.get_lease_instance("following") is not None or self.hal.get_hardware_snapshot().mobility.get("motion_mode") != "FOLLOW":
                    return {"ok": False, "error": "当前未处于有效跟随会话", "reflex": reflex}
                ftok = 0
            elif role_rx != "admin" and int(ftok or 0) <= 0:
                return {"ok": False, "error": "当前跟随会话缺少有效令牌", "reflex": reflex}
            spd_r = 0.45 if reflex == "SLOW_DOWN" else 1.05
            with self._state_lock:
                if (
                    self._resetting
                    or (expected_reset_gen is not None and int(expected_reset_gen) != self._reset_gen)
                    or self._is_abort_triggered(abort_check)
                ):
                    return {"ok": False, "dropped": "stale_reflex_admission", "reflex": reflex}
                reflex_reset_gen = self._reset_gen
            res = self.hal.modify_follow(
                spd_r, expected_follow_token=ftok if int(ftok or 0) > 0 else None,
                expected_stop_token=expected_motion_stop_token,
                can_commit=lambda _actuators: (
                    not self._resetting and self._reset_gen == reflex_reset_gen
                    and not self._is_abort_triggered(abort_check)
                ),
            )
            if not res.get("ok"):
                return {"ok": False, "reflex": reflex, "hal": res, "error": str(res.get("error") or "modify_follow_failed")}
            self.bb.add_trace("REFLEX_BYPASS", f"⚡ <5ms 语音快反射调速至 {spd_r:.2f} m/s")
            return {"ok": True, "reflex": reflex, "hal": res}
        return {"ok": False, "reflex": reflex}

    def reset_runtime(self, *, clear_persistent_memory: bool = False, clear_persons: bool = False) -> dict[str, Any]:
        with self._state_lock:
            self._resetting = True
            new_rgen = self.bb.begin_reset_barrier() if hasattr(self.bb, "begin_reset_barrier") else (self._reset_gen + 1)
            self._reset_gen = int(new_rgen)
            self._utterance_seq += 1
            self.epoch_id += 1
            new_ep = self.epoch_id
            self.hal.advance_epoch(new_ep)
            self.cleanup.advance_epoch(new_ep)
            for n in self.nodes.values():
                if n.status in ("PENDING", "RUNNING"):
                    n.status = "CANCELLED"
                    n.ended_at = time.time()
                    self._signal_node_cancel(n.epoch_id, n.id)
            for ep_ev in list(self._epoch_done_events.values()):
                ep_ev.set()
            self.nodes.clear()
            self.node_order.clear()
            self.epoch_utterance = ""
            self._epoch_origin = "user"
            self._epoch_speaker_id = ""
            self._epoch_speaker_context_stale = None
            self._epoch_present_persons = []
            self._epoch_reset_gen = self._reset_gen
            self._epoch_caller_role = "user"
            self._epoch_caller_principal_id = ""
            self._epoch_session_id = ""
            self._epoch_session_reset_gen = None
            self._epoch_abort_check = None
            self._epoch_owners.clear()
            self._epoch_caller_roles.clear()
            self._active_turn_owners.clear()
            self._epoch_stop_token = 0
            self._epoch_proactive_auth = None
            self._user_epoch_in_flight = 0
            self._temp_light_leases.clear()
            self.epoch_rejected.clear()
            self._epoch_resumed_from_frame_id = ""
            self._epoch_suppress_resume_arbiter = False
            self._hold_launch_epoch = 0
            self._react_thinking_epoch = 0
            self._finalizing_epoch = 0
            self._retiring_session_epoch = 0
            self._last_resume_decision = {}
            self._partial_cancel_pending = None
            self._streaming_open = False
            self._streaming_open_epoch = 0
            self._epoch_done_events.clear()
            self._epoch_summaries.clear()
            self._auto_resume_child.clear()
        self._drain_pa_batches("reset_runtime")
        bb_finished = False
        try:
            self.cleanup.release_all(reason="reset", fence_epoch=new_ep)
            self.hal.reset_state()
            if clear_persistent_memory:
                self.wg.reset_learned_memory(reset_persons=clear_persons)
            if hasattr(self.bb, "finish_reset_runtime"):
                self.bb.finish_reset_runtime(new_rgen)
            else:
                self.bb.reset_runtime()
            bb_finished = True
            self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot(), force=True)
        finally:
            if not bb_finished:
                try:
                    if hasattr(self.bb, "finish_reset_runtime"):
                        self.bb.finish_reset_runtime(new_rgen)
                except Exception:
                    pass
            with self._state_lock:
                self._resetting = False
        return {
            "ok": True,
            "scope": "full" if clear_persistent_memory else "session",
            "persistent_memory_cleared": bool(clear_persistent_memory),
            "reset_generation": self.bb.get_reset_generation() if hasattr(self.bb, "get_reset_generation") else 0,
            "hardware": self.hw_bb.snapshot(),
            "dag": self.get_dag_snapshot(),
        }

    def wait_until_idle(
        self,
        timeout: float = 25.0,
        expected_epoch: Optional[int] = None,
        *,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        abort_check: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self._is_abort_triggered(abort_check):
                return {"epoch_id": expected_epoch, "cancelled": True, "dropped": "session_reset"}
            completion = None
            has_summary = False
            raw_summary = None
            with self._state_lock:
                ep = self.epoch_id
                busy = (
                    self._streaming_open
                    or (self._react_thinking_epoch == ep and ep > 0)
                    or (self._retiring_session_epoch == ep and ep > 0)
                    or (self._hold_launch_epoch == ep and ep > 0)
                    or (self._partial_cancel_pending is not None and self._partial_cancel_pending[0] == ep)
                    or any(n.status in ("PENDING", "RUNNING") for n in self.nodes.values())
                )
                if expected_epoch is not None:
                    target_ep = expected_epoch
                    seen_chain = 0
                    while target_ep in self._auto_resume_child and seen_chain < 8:
                        target_ep = self._auto_resume_child[target_ep]
                        seen_chain += 1
                    busy_target = (
                        (self._streaming_open and self._streaming_open_epoch == target_ep)
                        or (self._finalizing_epoch == target_ep and target_ep > 0)
                        or (self._retiring_session_epoch == ep == target_ep and ep > 0)
                        or (self._react_thinking_epoch == target_ep and target_ep > 0)
                        or (self._hold_launch_epoch == target_ep and target_ep > 0)
                        or (self._partial_cancel_pending is not None and self._partial_cancel_pending[0] == target_ep)
                        or any(n.status in ("PENDING", "RUNNING") and n.epoch_id == target_ep for n in self.nodes.values())
                    )
                    if not busy_target:
                        if target_ep in self._epoch_summaries:
                            raw_summary = self._epoch_summaries[target_ep]
                            has_summary = True
                        elif ep > target_ep:
                            completion = {"epoch_id": target_ep, "superseded_by": ep, "dag": self.get_dag_snapshot()}
                if not has_summary and completion is None and not busy and (expected_epoch is None or ep == expected_epoch):
                    if ep in self._epoch_summaries:
                        raw_summary = self._epoch_summaries[ep]
                        has_summary = True
                    elif not self.nodes and not self.epoch_rejected:
                        completion = {"epoch_id": ep, "dag": self.get_dag_snapshot()}
            if completion is not None:
                completion["dag"] = self._scope_dag_snapshot(completion["dag"], caller_role, caller_principal_id)
                return completion
            if has_summary:
                if str(caller_role or "admin").strip().lower() == "admin" or not isinstance(raw_summary, dict):
                    return raw_summary
                owned_ids = self._snapshot_owner_ids(caller_role, caller_principal_id)
                summary = dict(raw_summary)
                if isinstance(summary.get("nodes"), list):
                    summary["nodes"] = [
                        node for node in summary["nodes"]
                        if isinstance(node, dict) and str(node.get("caller_principal_id") or "").strip() in owned_ids
                    ]
                resume = summary.get("resume_decision")
                if isinstance(resume, dict) and str(resume.get("owner_principal_id") or "").strip() not in owned_ids:
                    summary["resume_decision"] = {"decision": "NONE"}
                return summary
            time.sleep(0.04)
        return {"timeout": True, "dag": self.get_dag_snapshot(caller_role, caller_principal_id)}

    def _wait_for_utterance_completion(
        self,
        epoch: int,
        timeout: float,
        *,
        caller_role: str,
        caller_principal_id: str,
        abort_check: Optional[Callable[[], bool]],
        include_command_completion: bool,
    ) -> dict[str, Any]:
        final = self.wait_until_idle(
            timeout=timeout, expected_epoch=epoch, caller_role=caller_role,
            caller_principal_id=caller_principal_id, abort_check=abort_check,
        )
        summary: dict[str, Any] = {"final": final}
        if not include_command_completion or abort_check is None:
            return summary
        # Shared DAGs can contain later commands from the same caller. The node fence
        # identifies this request even when multiple commands have identical wording.
        with self._state_lock:
            submitted = final if final.get("epoch_id") == epoch else self._epoch_summaries.get(epoch, {})
            if isinstance(submitted.get("nodes"), list):
                nodes = submitted["nodes"]
                command_nodes = [node for node in nodes if self._node_abort_check(epoch, node["id"]) is abort_check]
                completion: dict[str, Any] = {"nodes": command_nodes}
                if len(command_nodes) == len(nodes):
                    completion["reply"] = submitted.get("reply", "")
                    if "ok" in submitted:
                        completion["ok"] = submitted["ok"]
                summary["command_completion"] = completion
        return summary

    # --- Precondition & Execution ---
    def _make_dag_node(
        self,
        t: dict[str, Any],
        idx: int,
        ep: int,
        utterance: str = "",
        *,
        chassis_stop_token: Optional[int] = None,
        reset_generation: Optional[int] = None,
        caller_role: Optional[str] = None,
        caller_principal_id: Optional[str] = None,
        proactive_auth: Optional[dict[str, Any]] = None,
        fitness_token: Optional[int] = None,
        origin_proactive: Optional[bool] = None,
        lease_batch_id: str = "",
        mem_reset_generation: Optional[int] = None,
        deferred_safe_stop_recheck: Optional[bool] = None,
        origin_session_id: str = "",
        origin: Optional[str] = None,
        abort_check: Optional[Callable[[], bool]] = None,
        action_id: str = "",
        register_runtime: bool = True,
        relative_motion_index: Optional[int] = None,
    ) -> DAGNode:
        tool = str(t.get("tool", "")).strip()
        args = dict(t.get("args") or {})
        args.pop("_confirmed_grant", None)
        if tool in ("camera_capture", "camera_record"):
            args["camera"] = normalize_camera_selector(args.get("camera"))
        nid = str(t.get("id") or f"t{idx + 1}")
        title = str(t.get("title") or tool)
        deps = [str(d) for d in (t.get("depends_on") or []) if str(d)]
        res = resolve_node_resources(tool, args)
        stok = chassis_stop_token
        if stok is None and (tool in MOBILITY_TOOLS or "chassis" in res or "motion_domain" in res):
            stok = self._epoch_stop_token if ep == self.epoch_id else int(self.hal.get_chassis_stop_token())
        ftok = fitness_token
        frid = ""
        if tool == "fitness_counter":
            if ftok is None:
                ftok = int(self.hal.get_fitness_cancel_token()) if hasattr(self.hal, "get_fitness_cancel_token") else 0
            frid = f"fit_{ep}_{nid}_{uuid.uuid4().hex[:6]}"
        aid = action_id
        if not aid and (
            tool in ("move_delta", "rotate_deg")
            or (tool == "reminder_manage" and str(args.get("action") or "").strip().lower() == "add")
        ):
            aid = uuid.uuid4().hex
        is_pro = bool(origin_proactive) if origin_proactive is not None else bool(self._epoch_origin == "proactive_act" or str(caller_role or "") == "proactive_act")
        eff_pa = dict(proactive_auth) if isinstance(proactive_auth, dict) else (dict(self._epoch_proactive_auth) if (is_pro and isinstance(self._epoch_proactive_auth, dict)) else None)
        pgv = None
        if isinstance(eff_pa, dict):
            if eff_pa.get("hal_grant_version") is not None:
                pgv = int(eff_pa.get("hal_grant_version"))
            elif not is_pro and eff_pa.get("grant_version") is not None:
                pgv = int(eff_pa.get("grant_version"))
        if pgv is None and is_pro and hasattr(self.hal, "get_autonomy_grant_version"):
            pgv = int(self.hal.get_autonomy_grant_version())
        mgen = mem_reset_generation
        if mgen is None:
            mgen = int(self._epoch_mem_reset_gen or (self.wg.get_reset_epoch_generation_fast() if hasattr(self.wg, "get_reset_epoch_generation_fast") else 1))
        if register_runtime:
            self._register_node_runtime(ep, nid, abort_check=abort_check)
        eff_origin = str(origin or ("proactive_act" if is_pro else (self._epoch_origin or "user")))
        return DAGNode(
            id=nid,
            tool=tool,
            title=title,
            args=args,
            depends_on=deps,
            resources=res,
            epoch_id=ep,
            utterance=utterance or self.epoch_utterance,
            chassis_stop_token=stok,
            reset_generation=int(self._reset_gen if reset_generation is None else reset_generation),
            caller_role=str(self._epoch_caller_role if caller_role is None else caller_role or "user"),
            caller_principal_id=str(self._epoch_caller_principal_id if caller_principal_id is None else caller_principal_id),
            proactive_auth=eff_pa,
            fitness_token=ftok,
            fitness_run_id=frid,
            action_id=aid,
            origin_proactive=is_pro,
            lease_batch_id=lease_batch_id,
            proactive_grant_version=pgv,
            origin_mem_reset_gen=mgen,
            deferred_safe_stop_recheck=bool(t.get("deferred_safe_stop_recheck") if deferred_safe_stop_recheck is None else deferred_safe_stop_recheck),
            origin_session_id=str(origin_session_id or ""),
            origin=eff_origin,
            relative_motion_index=relative_motion_index,
        )

    def _infer_needed_leases(self, nodes: list[DAGNode]) -> set[str]:
        needed: set[str] = set()
        for n in nodes:
            if n.tool == "fitness_counter":
                needed.update({"head_up", "head_tilted", "fitness_running"})
            elif n.tool == "presentation_control" and not is_presentation_status(n.tool, n.args):
                needed.update({"head_up", "head_tilted", "projector_on"})
            elif n.tool == "projector_control" and str(n.args.get("power", "on")).lower() == "on":
                needed.update({"head_up", "head_tilted", "projector_on"})
            elif n.tool == "media_player" and str(n.args.get("action", "play")).lower() in ("play", "resume", "pause"):
                needed.update({"head_up", "head_tilted", "projector_on", "media_playing"})
            elif n.tool in ("start_follow_user", "modify_follow_speed"):
                needed.add("following")
            elif n.tool == "head_control" and safe_float(n.args.get("pitch_deg"), 0.0) >= 12.0:
                needed.update({"head_up", "head_tilted"})
        return needed

    def _scope_content_receipt(
        self, result: dict[str, Any], key: str, caller_role: str, caller_principal_id: str,
    ) -> dict[str, Any]:
        receipt = result.get(key)
        if not isinstance(receipt, dict):
            return result
        receipt = dict(receipt)
        owner = str(receipt.pop("_title_owner", "") or "")
        if not self._caller_owns_principal(caller_role, caller_principal_id, owner):
            receipt.pop("title", None)
        return {**result, key: receipt}

    def _read_presentation_status(self, caller_role: str, caller_principal_id: str) -> tuple[bool, str]:
        read = getattr(self.hal, "presentation_set", None)
        receipt = read("status") if read else {"ok": False, "error": "当前 HAL 未实现 presentation_set"}
        receipt = self._scope_content_receipt(receipt, "presentation", caller_role, caller_principal_id)
        ok = bool(receipt.get("ok"))
        reply = self.synthesizer.deterministic_summary([{
            "tool": "presentation_control", "args": {"action": "status"},
            "status": "DONE" if ok else "FAILED", "receipt": receipt, "error": receipt.get("error"),
        }], [])
        return ok, reply

    def _ensure_preconditions(
        self,
        tool: str,
        args: dict[str, Any],
        ep: int,
        *,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        lease_batch_id: str = "",
        lease_session: LeaseSession | None = None,
        cancel_event: Optional[threading.Event] = None,
        can_commit: Optional[ActuatorCommitCheck] = None,
        playback_grant_version: Optional[int] = None,
        playback_setup: Optional[dict[str, Any]] = None,
    ) -> tuple[bool, str]:
        spec = get_action_tool_spec(tool, args)
        if not spec:
            return True, ""
        snap = self.hal.get_hardware_snapshot()
        mob = snap.mobility
        act = snap.actuators
        head_pitch = safe_float(act.get("head_pitch_deg"), 0.0)
        proj_on = act.get("projector_power") == "on"
        media_active = act.get("media_state") in ("playing", "paused")
        sensor_gate = bool(act.get("sensor_gate_enabled"))
        fence = {"cancel_event": cancel_event, "can_commit": can_commit}
        lease_owner = {
            "caller_role": caller_role, "caller_principal_id": caller_principal_id,
            "lease_batch_id": lease_batch_id, "lease_session": lease_session,
        }

        # CRITICAL SAFETY INVARIANT: Chassis MUST NEVER move with projector on or head tilted >= 12 deg!
        if tool in MOBILITY_TOOLS:
            if media_active:
                self.bb.add_trace("PRECONDITION_GUARD", f"🛡️ 移动前安全收尾 `{tool}`: media_player(stop)")
                rcpt = self.hal.media_set("stop", epoch_id=ep, **fence)
                if rcpt.get("ok"):
                    self.cleanup.discard("media_playing", epoch_id=ep)
            if proj_on:
                self.bb.add_trace("PRECONDITION_GUARD", f"🛡️ 移动前安全收尾 `{tool}`: projector_control(off)")
                rcpt = self.hal.projector_set("off", epoch_id=ep, **fence)
                if rcpt.get("ok"):
                    self.cleanup.discard("projector_on", "media_playing", epoch_id=ep)
                    proj_on = False
                else:
                    return False, "移动前未能关闭投影仪，出于安全保护已中止底盘移动"
            if (head_pitch >= 12.0 or sensor_gate) and not proj_on:
                self.bb.add_trace("PRECONDITION_GUARD", f"🛡️ 移动前解除雷达遮挡 `{tool}`: head_control(0.0°)")
                rcpt = self.hal.set_head_pitch(0.0, wait=True, epoch_id=ep, **fence)
                if rcpt.get("ok"):
                    self.cleanup.discard("head_up", "head_tilted", epoch_id=ep)
                    head_pitch = 0.0
                else:
                    return False, "移动前未能将头部回正至 0°，出于安全保护已中止底盘移动"
            return True, ""

        if spec.requires_chassis_idle and mob.get("motion_mode") != "IDLE":
            if playback_grant_version is not None:
                return False, "hardware_session_occupied"
            s_rcpt = self.hal.stop_motion(reason="precondition_idle", epoch_id=ep, latch=False, **fence)
            if not s_rcpt.get("ok"):
                return False, str(s_rcpt.get("error") or "chassis_stop_unavailable")
            self.cleanup.discard("following", epoch_id=ep)
            if self.bb.get_task_state() == "FOLLOWING_USER":
                self.bb.set_task_state("IDLE", "")

        # Lowering head below 12° must shut down active media & projector first!
        if (tool == "head_control" or tool == "active_visual_inspect") and safe_float(args.get("pitch_deg"), 0.0) < 12.0:
            if media_active:
                self.bb.add_trace("PRECONDITION_GUARD", "🛡️ 低头前自动停止媒体播放: media_player(stop)")
                rcpt = self.hal.media_set("stop", epoch_id=ep, **fence)
                if rcpt.get("ok"):
                    self.cleanup.discard("media_playing", epoch_id=ep)
            if proj_on:
                self.bb.add_trace("PRECONDITION_GUARD", "🛡️ 低头前自动关闭投影仪: projector_control(off)")
                rcpt = self.hal.projector_set("off", epoch_id=ep, **fence)
                if rcpt.get("ok"):
                    self.cleanup.discard("projector_on", "media_playing", epoch_id=ep)
                    proj_on = False
                else:
                    return False, "低头前未能关闭投影仪，出于光路安全保护已中止低头"

        media_act = str(args.get("action", "play")).lower()
        need_head_up = (
            (tool == "projector_control" and str(args.get("power", "on")).lower() == "on")
            or (tool == "media_player" and media_act in ("play", "resume"))
            or tool == "fitness_counter"
        )
        setup_fence = dict(fence)
        if playback_grant_version is not None:
            setup_fence["expected_grant_version"] = playback_grant_version
        if need_head_up and head_pitch < 12.0:
            if playback_setup is not None:
                if not self.cleanup.acquire(ep, "head_up", "head_tilted", **lease_owner):
                    return False, "stale_playback_setup"
                playback_setup["reserved_head"] = True
            self.bb.add_trace("PRECONDITION_GUARD", f"🛡️ 为 `{tool}` 自动补齐: head_control(26.0°)")
            rcpt = self.hal.set_head_pitch(26.0, wait=True, epoch_id=ep, **setup_fence)
            if rcpt.get("ok"):
                if playback_setup is not None:
                    playback_setup["previous_head_pitch"] = head_pitch
                else:
                    self.cleanup.acquire(ep, "head_up", "head_tilted", **lease_owner)
            elif playback_grant_version is not None:
                return False, str(rcpt.get("error") or "head_setup_failed")

        if tool == "media_player" and media_act in ("play", "resume") and not proj_on:
            if playback_setup is not None:
                if not self.cleanup.acquire(ep, "projector_on", **lease_owner):
                    return False, "stale_playback_setup"
                playback_setup["reserved_projector"] = True
            self.bb.add_trace("PRECONDITION_GUARD", f"🛡️ 为 `media_player({media_act})` 自动补齐: projector_control(on)")
            mode = "movie" if playback_grant_version is not None else str(act.get("projector_mode") or "movie")
            rcpt = self.hal.projector_set("on", mode, epoch_id=ep, **setup_fence)
            if rcpt.get("ok"):
                if playback_setup is not None:
                    playback_setup["opened_projector"] = True
                else:
                    self.cleanup.acquire(ep, "projector_on", **lease_owner)
            elif playback_grant_version is not None:
                return False, str(rcpt.get("error") or "projector_setup_failed")
        return True, ""

    def _publish_media_lease(
        self, node: DAGNode, media_token: Optional[int], lease_owner: dict[str, Any], *,
        keep_projection: bool = False,
    ) -> bool:
        ep = node.epoch_id
        with self._state_lock:
            if self._is_stale(ep):
                return False
            # A retiring session's finalizer still needs its committed lease for scoped cleanup.
            if node.status == "CANCELLED" and self._retiring_session_epoch != ep:
                return False
            if media_token is not None and self.hal.get_active_media_token() != media_token:
                return False
            if not self.cleanup.acquire(ep, "media_playing", lease_token=media_token, **lease_owner):
                return False
            if keep_projection:
                names = ("head_up", "head_tilted", "projector_on")
                self.cleanup.acquire(ep, *names, **lease_owner)
                self.cleanup.merge_keep_alive({"media_playing", *names}, epoch_id=ep)
            return True

    def _execute_scoped_playback(
        self, node: DAGNode, *, cancel_event: Optional[threading.Event], can_commit: ActuatorCommitCheck,
        lease_session: LeaseSession | None = None,
    ) -> dict[str, Any]:
        ep = node.epoch_id
        setup: dict[str, Any] = {}
        started = False
        try:
            ready, error = self._ensure_preconditions(
                node.tool, node.args, ep, playback_grant_version=node.proactive_grant_version,
                playback_setup=setup, cancel_event=cancel_event, can_commit=can_commit,
                caller_role=node.caller_role, caller_principal_id=node.caller_principal_id, lease_batch_id=node.lease_batch_id,
                lease_session=lease_session,
            )
            if not ready:
                return {"ok": False, "safety_blocked": True, "error": error}
            if self._node_cancelled_or_stale(node):
                return {"ok": False, "cancelled": True}

            def can_start(actuators: dict[str, Any]) -> bool:
                return (
                    can_commit(actuators)
                    and actuators.get("projector_power") == "on"
                    and safe_float(actuators.get("head_pitch_deg"), 0.0) >= 12.0
                )

            content_owner = (
                {"owner_principal_id": node.caller_principal_id}
                if getattr(self.hal, "supports_content_ownership", False) else {}
            )
            result = self.hal.media_set(
                "play", title=str(node.args.get("title") or "大雄兔").strip(),
                epoch_id=ep, expected_grant_version=node.proactive_grant_version,
                cancel_event=cancel_event, can_commit=can_start, **content_owner,
            )
            started = bool(result.get("ok"))
            media_token = result.pop("_media_token", None)
            lease_owner = {
                "caller_role": node.caller_role, "caller_principal_id": node.caller_principal_id,
                "lease_batch_id": node.lease_batch_id, "lease_session": lease_session,
            }
            if started and not self._publish_media_lease(node, media_token, lease_owner, keep_projection=True):
                return {"ok": False, "cancelled": True}
            return self._scope_content_receipt(result, "media", node.caller_role, node.caller_principal_id)
        finally:
            if not started:
                # Keep completed preparation leased across an epoch change so the new epoch can retire it.
                if setup.get("reserved_projector"):
                    rolled_back = not setup.get("opened_projector") or self.hal.projector_set(
                        "off", "idle", epoch_id=ep, can_commit=lambda actuators: not _projection_has_content(actuators),
                    ).get("ok")
                    if rolled_back or _projection_has_content(self.hal.get_hardware_snapshot().actuators):
                        self.cleanup.discard("projector_on", epoch_id=ep)
                if setup.get("reserved_head"):
                    previous_pitch = setup.get("previous_head_pitch")
                    rolled_back = previous_pitch is None or self.hal.set_head_pitch(
                        previous_pitch, wait=True, epoch_id=ep,
                        can_commit=lambda actuators: (
                            not _projection_has_content(actuators) and actuators.get("projector_power") != "on"
                        ),
                    ).get("ok")
                    if rolled_back or _projection_has_content(self.hal.get_hardware_snapshot().actuators):
                        self.cleanup.discard("head_up", "head_tilted", epoch_id=ep)

    def _epoch_speaker_context(self, epoch_id: int) -> tuple[str, Optional[Callable[[], bool]]]:
        with self._state_lock:
            if self.epoch_id != epoch_id:
                return "", None
            return self._epoch_speaker_id, self._epoch_speaker_context_stale

    def _current_epoch_speaker_id(self, epoch_id: int) -> str:
        speaker, stale = self._epoch_speaker_context(epoch_id)
        return "" if self._is_abort_triggered(stale) else speaker

    def _execute_node_work(self, node: DAGNode) -> dict[str, Any]:
        tool = node.tool
        args = node.args
        ep = node.epoch_id
        if node.origin == "proposal_resolve" and tool in _PROPOSAL_RESTRICTED_TOOLS:
            return {"ok": False, "safety_blocked": True, "error": "proposal_tool_not_authorized"}
        node_utt = node.utterance or self.epoch_utterance
        is_mob = tool != "fitness_counter" and (
            tool in MOBILITY_TOOLS or "chassis" in node.resources or "motion_domain" in node.resources
        )
        if self._node_cancelled_or_stale(node, check_chassis_token=is_mob):
            return {"ok": False, "cancelled": True}
        if tool == "camera_capture" and DECLINED_PHOTO_PAT.search(node_utt):
            return {"ok": False, "safety_blocked": True, "error": "用户明确要求不要拍照"}

        blocked_leases = self.cleanup.blocking_leases(
            affected_lease_names(tool, args), node.caller_role, node.caller_principal_id,
            non_preemptive=node.origin_proactive, lease_batch_id=node.lease_batch_id,
        )
        if blocked_leases:
            return {"ok": False, "forbidden": True, "error": "hardware_session_occupied"}

        hw_snap = self.hal.get_hardware_snapshot().to_dict()
        iot_devs = self.hal.list_iot_devices()
        ok_in, err_in = SafetyKernel.check_indoor_boundary(tool, args, utterance=node_utt, title=node.title)
        if not ok_in:
            return {"ok": False, "safety_blocked": True, "error": err_in}

        if tool in RELATIVE_MOTION_TOOLS:
            ok_mm, err_mm = SafetyKernel.check_micro_move(
                tool, args, utterance=node_utt, sequence_index=node.relative_motion_index,
            )
            if not ok_mm:
                return {"ok": False, "safety_blocked": True, "error": err_mm}

        if tool == "navigate_to_room":
            with self._state_lock:
                allow_exp = (self._epoch_react_round > 1)
            known_rms = [str(r.get("name") or "") for r in self.wg.list_rooms()]
            ok_nav_a, err_nav_a = SafetyKernel.check_navigation_room_alignment(
                str(args.get("room_name") or ""),
                utterance=node_utt,
                known_rooms=known_rms,
                allow_react_explore=allow_exp,
            )
            if not ok_nav_a:
                return {"ok": False, "recoverable": True, "error": err_nav_a}

        if tool in ("iot_set_device", "ensure_room_light") and SafetyKernel.utterance_is_screen_brightness_only(node_utt):
            return {"ok": False, "safety_blocked": True, "error": "您反馈的是画面亮度而非房间照明，已拒绝改动室内灯具"}

        grant_constraints: dict[str, Any] = {}
        proactive_context = (node.proactive_auth or {}).get("context") or {}
        clock_playback_day = str(proactive_context.get("scheduled_playback_day") or "")
        if node.proactive_auth is not None and not node.proactive_auth.get("read_only_safe"):
            cur_gv = self.wg.get_autonomy_grant_version() if hasattr(self.wg, "get_autonomy_grant_version") else 0
            if cur_gv != int(node.proactive_auth.get("grant_version", -1)):
                return {"ok": False, "cancelled": True, "error": "autonomy_grant_version_changed"}
            ok_pa, rsn_pa = PlanCompiler.check_proactive_act_authorization(
                [{"id": node.id, "tool": tool, "args": args}],
                self.wg,
                iot_devs,
                room_name=str((hw_snap.get("mobility") or {}).get("pose", {}).get("known_room") or node.proactive_auth.get("room_name") or ""),
                speaker_person_id=str(node.proactive_auth.get("speaker_person_id") or ""),
                owner_principal_id=str(node.proactive_auth.get("owner_principal_id") or node.caller_principal_id or ""),
                now_ts=time.time(),
                context={
                    **proactive_context, "hw_snap": hw_snap,
                    "playback_title": str(args.get("title") or "").strip(),
                },
                matched_constraints=grant_constraints,
            )
            if not ok_pa:
                return {"ok": False, "cancelled": True, "error": f"autonomy_grant_revoked_before_commit:{rsn_pa}"}

        scoped_playback = tool == "media_player" and grant_constraints.get("allowed_actions_by_tool") == {"media_player": ["play"]}
        scheduled_grant_id = str(grant_constraints.get("scheduled_playback_grant_id") or "")
        scheduled_room = str(grant_constraints.get("scheduled_playback_room") or "")
        if clock_playback_day and not scheduled_grant_id:
            return {"ok": False, "cancelled": True, "error": "scheduled_playback_grant_changed"}
        if scoped_playback and node.proactive_grant_version is None:
            return {"ok": False, "error": "unfenced_playback_setup"}
        if scoped_playback:
            playback_leases = self.cleanup.blocking_leases(
                affected_lease_names(tool, args), node.caller_role, node.caller_principal_id, non_preemptive=True,
            )
            actuators = hw_snap.get("actuators") or {}
            if playback_leases or _projection_has_content(actuators) or (
                clock_playback_day and (
                    actuators.get("projector_power") == "on" or actuators.get("fitness_state") == "running"
                    or (hw_snap.get("mobility") or {}).get("motion_mode") != "IDLE"
                )
            ):
                return {"ok": False, "forbidden": True, "error": "hardware_session_occupied"}

        ok_hw, err_hw = SafetyKernel.check_hardware_preconditions(tool, args, hw_snap, iot_devs)
        if not ok_hw:
            return {"ok": False, "safety_blocked": True, "error": err_hw}

        cancel_event = self._node_cancel_event(ep, node.id)
        abort_check = self._node_abort_check(ep, node.id)
        lease_session = (node.origin_session_id, abort_check) if abort_check is not None else None
        lease_owner = {
            "caller_role": node.caller_role, "caller_principal_id": node.caller_principal_id,
            "lease_batch_id": node.lease_batch_id, "lease_session": lease_session,
        }

        def can_write_memory() -> bool:
            return (cancel_event is None or not cancel_event.is_set()) and not self._is_abort_triggered(abort_check)

        def worker_can_publish() -> bool:
            # Both destination checks run under their own lock. Avoid taking the orchestrator lock here.
            return (
                not self._stop_flag and not self._resetting and self.epoch_id == ep
                and node.status not in ("CANCELLED", "FAILED") and can_write_memory()
            )

        admit_session_write = self._admit_session_memory_write
        session_write_fence = None
        if node.origin_session_id and admit_session_write is not None:
            session_write_fence = lambda: admit_session_write(node.origin_session_id, can_write_memory)

        def speaker_write_fence(speaker_stale: Optional[Callable[[], bool]]) -> Optional[Callable[[], None]]:
            def can_write_for_speaker() -> bool:
                return can_write_memory() and not self._is_abort_triggered(speaker_stale)

            if node.origin_session_id and admit_session_write is not None:
                return admit_session_write(node.origin_session_id, can_write_for_speaker)
            return (lambda: None) if can_write_for_speaker() else None

        grant_trigger = str(grant_constraints.get("trigger_condition") or "").strip().lower()
        projection_trigger = projection_trigger_kind(grant_trigger)
        darkness_trigger = is_darkness_trigger(grant_trigger)
        grant_room = str((hw_snap.get("mobility") or {}).get("pose", {}).get("known_room") or "")
        if darkness_trigger and tool == "iot_set_device":
            grant_room = next(
                (str(dev.get("room_name") or grant_room) for dev in iot_devs if dev.get("did") == args.get("did")),
                grant_room,
            )

        time_window = grant_constraints.get("time_window")
        if not isinstance(time_window, dict):
            time_window = {}
        scheduled_day = ""
        if scheduled_grant_id:
            scheduled_day = WorldGraphStore.scheduled_playback_day(time_window, time.time())
            if not scheduled_day or (clock_playback_day and scheduled_day != clock_playback_day):
                return {"ok": False, "cancelled": True, "error": "scheduled_playback_window_closed"}

        def can_commit(actuators: dict[str, Any]) -> bool:
            # This callback runs under the HAL lock and must not acquire the state or database locks.
            if self._is_abort_triggered(abort_check):
                return False
            if projection_trigger and not projection_trigger_active(projection_trigger, actuators):
                return False
            if scheduled_day:
                if WorldGraphStore.scheduled_playback_day(time_window, time.time()) != scheduled_day:
                    return False
                if scheduled_room or clock_playback_day:
                    current = self.hal.get_hardware_snapshot()
                    current_room = str((current.mobility.get("pose") or {}).get("known_room") or "")
                    if scheduled_room and current_room != scheduled_room:
                        return False
                    if clock_playback_day and (
                        current.mobility.get("motion_mode") != "IDLE" or actuators.get("fitness_state") == "running"
                    ):
                        return False
            elif time_window and not WorldGraphStore._matches_time_window(time_window, time.time()):
                return False
            if scoped_playback and _projection_has_content(actuators):
                return False
            if darkness_trigger:
                current = self.hal.get_hardware_snapshot()
                return darkness_trigger_active(
                    current.sensors_and_compute,
                    current_room=str((current.mobility.get("pose") or {}).get("known_room") or ""),
                    target_room=grant_room,
                )
            return True

        if scoped_playback:
            claim = None
            if scheduled_day:
                claim = self.wg.claim_scheduled_playback(
                    scheduled_grant_id, scheduled_day, int(node.proactive_auth["grant_version"]),
                )
                if claim is None:
                    return {"ok": False, "cancelled": True, "error": "scheduled_playback_occurrence_unavailable"}
            result = self._execute_scoped_playback(
                node, cancel_event=cancel_event, can_commit=can_commit, lease_session=lease_session,
            )
            if claim is not None and not result.get("ok"):
                self.wg.release_scheduled_playback(scheduled_grant_id, *claim)
            return result

        actuator_fence = {
            "cancel_event": cancel_event,
            "can_commit": can_commit if abort_check is not None or projection_trigger or darkness_trigger or time_window else None,
        }
        ok_pre, err_pre = self._ensure_preconditions(tool, args, ep, **lease_owner, **actuator_fence)
        if not ok_pre:
            return {"ok": False, "safety_blocked": True, "error": err_pre}
        if self._node_cancelled_or_stale(node, check_chassis_token=is_mob):
            return {"ok": False, "cancelled": True}
        # --- Hardware Diagnostics Tools ---
        if tool == "query_hardware_state":
            domains = str(args.get("domains") or "all")
            self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot())
            visible = self.scope_hardware_snapshot(self.hw_bb.snapshot(), node.caller_role, node.caller_principal_id)
            txt = self.hw_bb.format_detailed_facts(domains, hw_override=visible)
            return {"ok": True, "domains": domains, "summary_text": txt, "snapshot": visible}

        if tool == "run_hardware_self_check":
            scope = str(args.get("scope") or "all")
            res = self.hal.run_self_check(scope=scope)
            self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot())
            if isinstance(res.get("snapshot"), dict):
                res = {**res, "snapshot": self.scope_hardware_snapshot(
                    res["snapshot"], node.caller_role, node.caller_principal_id,
                )}
            return res

        if tool == "recover_motion_safe_stop":
            res = self.hal.recover_safe_stop(epoch_id=ep, **actuator_fence)
            if isinstance(res, dict) and (res.get("stale_epoch") or self._node_cancelled_or_stale(node)):
                return {"ok": False, "cancelled": True, "stale_epoch": True}
            self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot(), force=True)
            return res

        # --- Mobility ---
        if tool == "navigate_to_room":
            room_name = str(args.get("room_name", "")).strip()
            room = self.wg.get_room(room_name)
            if not room:
                return {"ok": False, "recoverable": True, "error": f"尚未学习室内房间「{room_name}」坐标，请先带路指认"}
            start_room = str((hw_snap.get("mobility") or {}).get("pose", {}).get("known_room") or "")
            with self._state_lock:
                if self._node_cancelled_or_stale(node, check_chassis_token=True):
                    return {"ok": False, "cancelled": True}
                self._navigation_state_owner = node
                self.bb.set_task_state("NAVIGATING", f"正在前往{room_name}")
            arrived_detail = ""
            try:
                node.hal_dispatched = True
                nav_rcpt = self.hal.nav_goto(
                    room["x"], room["y"], room["yaw"], room_name=room_name, wait=False,
                    epoch_id=ep, stop_token=node.chassis_stop_token, **actuator_fence,
                )
                if nav_rcpt.get("stale_epoch") or nav_rcpt.get("stale_stop_token") or self._node_cancelled_or_stale(node, check_chassis_token=True):
                    if nav_rcpt.get("ok"):
                        self._cancel_node_execution(node)
                    return {"ok": False, "cancelled": True}
                if not nav_rcpt.get("ok"):
                    return nav_rcpt
                deadline = time.monotonic() + 40.0
                while time.monotonic() < deadline:
                    if self._node_cancelled_or_stale(node, check_chassis_token=True):
                        self._cancel_node_execution(node)
                        return {"ok": False, "cancelled": True, "reason": "preempted_mid_navigation"}
                    mob = self.hal.get_hardware_snapshot().mobility
                    if mob.get("nav_stack_state") in ("SAFE_STOP", "FAULT") or mob.get("wheels_inhibited"):
                        return {"ok": False, "error": f"导航途中触发硬件保护（{mob.get('last_fault_code') or '锁轮'}）"}
                    if mob.get("motion_mode") != "NAV":
                        pose = mob.get("pose") or {}
                        dist = math.hypot(safe_float(pose.get("x"), 99.0) - float(room["x"]), safe_float(pose.get("y"), 99.0) - float(room["y"]))
                        if self._node_cancelled_or_stale(node, check_chassis_token=True):
                            return {"ok": False, "cancelled": True, "reason": "stopped_by_reflex"}
                        if dist <= 0.65:
                            self.bb.record_room_transition(start_room, room_name)
                            arrived_detail = f"已抵达{room_name}"
                            return {"ok": True, "room": room_name, "pose": pose, "dist_to_goal_m": round(dist, 2)}
                        return {"ok": False, "error": f"底盘停在距「{room_name}」{dist:.2f} 米处，尚未到达"}
                    time.sleep(0.05)
                self._cancel_node_execution(node)
                return {"ok": False, "error": f"导航前往「{room_name}」超时"}
            finally:
                with self._state_lock:
                    if self._navigation_state_owner is node:
                        self._navigation_state_owner = None
                        if not self._is_stale(ep) and self.bb.get_task_state() == "NAVIGATING":
                            self.bb.set_task_state("IDLE", arrived_detail)

        if tool == "move_delta":
            fm = safe_float(args.get("forward_m", args.get("distance_m")), 0.0, lo=-2.0, hi=2.0)
            if self._node_cancelled_or_stale(node, check_chassis_token=True):
                return {"ok": False, "cancelled": True}
            node.hal_dispatched = True
            return self.hal.move_delta(
                fm, epoch_id=ep, stop_token=node.chassis_stop_token, action_id=node.action_id, **actuator_fence,
            )

        if tool == "rotate_deg":
            deg = safe_float(args.get("delta_deg", args.get("angle_deg")), 0.0, lo=-360.0, hi=360.0)
            if self._node_cancelled_or_stale(node, check_chassis_token=True):
                return {"ok": False, "cancelled": True}
            node.hal_dispatched = True
            return self.hal.rotate_deg(
                deg, epoch_id=ep, stop_token=node.chassis_stop_token, action_id=node.action_id, **actuator_fence,
            )

        if tool == "start_follow_user":
            spd = safe_float(args.get("speed_mps"), 0.75, lo=0.2, hi=1.2)
            if self._node_cancelled_or_stale(node, check_chassis_token=True):
                return {"ok": False, "cancelled": True}
            node.hal_dispatched = True
            res = self.hal.start_follow(
                speed_mps=spd, epoch_id=ep, stop_token=node.chassis_stop_token, **actuator_fence,
            )
            if res.get("stale_epoch") or res.get("stale_stop_token") or self._node_cancelled_or_stale(node, check_chassis_token=True):
                if res.get("ok"):
                    self._cancel_node_execution(node)
                return {"ok": False, "cancelled": True}
            if res.get("ok"):
                with self._state_lock:
                    if node.status != "RUNNING" or self._node_cancelled_or_stale(node, check_chassis_token=True):
                        self._cancel_node_execution(node)
                        return {"ok": False, "cancelled": True}
                    acquired = self.cleanup.acquire(ep, "following", lease_token=res.get("follow_token"), **lease_owner)
                    if not acquired or self._node_cancelled_or_stale(node, check_chassis_token=True):
                        self._cancel_node_execution(node)
                        return {"ok": False, "cancelled": True}
                    self.cleanup.merge_keep_alive({"following"}, epoch_id=ep)
                    self.bb.set_task_state("FOLLOWING_USER", f"正在跟随用户 ({spd:.2f}m/s)")
            return res

        if tool == "modify_follow_speed":
            spd = safe_float(args.get("speed_mps"), 0.5, lo=0.2, hi=1.2)
            owned, ftok = self.cleanup.get_lease_if_owned_by(
                "following", caller_role=node.caller_role, caller_principal_id=node.caller_principal_id,
            )
            if not owned or ftok <= 0:
                return {"ok": False, "forbidden": True, "error": "missing_owned_follow_session"}
            follow_fence = {key: value for key, value in actuator_fence.items() if value is not None}
            if node.chassis_stop_token is not None:
                follow_fence["expected_stop_token"] = node.chassis_stop_token
            return self.hal.modify_follow(
                spd, epoch_id=ep, expected_follow_token=ftok,
                **follow_fence,
            )

        if tool == "stop_motion":
            receipt = self.hal.stop_motion(
                reason="tool_stop", epoch_id=ep, latch=False,
                expected_stop_token=node.chassis_stop_token, **actuator_fence,
            )
            if receipt.get("ok") and not self._is_stale(ep):
                self.cleanup.discard("following", epoch_id=ep)
                self.bb.set_task_state("IDLE", "已停稳")
            return receipt

        # --- Head & Vision ---
        if tool == "head_control":
            deg = safe_float(args.get("pitch_deg"), 0.0, lo=-20.0, hi=40.0)
            res = self.hal.set_head_pitch(deg, wait=True, epoch_id=ep, **actuator_fence)
            if res.get("ok") and not self._is_stale(ep):
                if deg >= 12.0:
                    self.cleanup.acquire(ep, "head_up", "head_tilted", **lease_owner)
                elif abs(deg) > 1.5:
                    self.cleanup.acquire(ep, "head_tilted", **lease_owner)
                else:
                    self.cleanup.discard("head_up", "head_tilted", epoch_id=ep)
            return res

        if tool == "active_visual_inspect":
            q = str(args.get("question") or "观察当前环境")
            deg = safe_float(args.get("pitch_deg"), 0.0, lo=-20.0, hi=40.0)
            restore = safe_bool(args.get("restore_head"), True)
            if deg >= 12.0:
                self.cleanup.acquire(ep, "head_up", "head_tilted", **lease_owner)
            elif abs(deg) > 1.5:
                self.cleanup.acquire(ep, "head_tilted", **lease_owner)
            res = self.hal.active_visual_inspect(q, pitch_deg=deg, restore_head=restore, epoch_id=ep, **actuator_fence)
            if res.get("ok") and restore and not self._is_stale(ep):
                self.cleanup.discard("head_up", "head_tilted", epoch_id=ep)
            return res

        if tool == "inspect_pet_here":
            rname = str(args.get("room_name") or "")
            temporary_lights: dict[str, _TemporaryLight] = {}

            def _on_tl(ldid: str, lseq: int) -> None:
                with self._state_lock:
                    if not ldid or lseq <= 0 or self._reset_gen != node.reset_generation:
                        return
                    previous = self._temp_light_leases.get(ldid)
                    if previous is None or lseq > previous.write_seq:
                        light = _TemporaryLight(ep, lseq)
                        self._temp_light_leases[ldid] = temporary_lights[ldid] = light

            restored = False
            try:
                result = self.hal.inspect_pet_here(
                    room_name=rname, epoch_id=ep, on_temp_light=_on_tl, **actuator_fence,
                )
                restored = isinstance(result, dict) and bool(result.get("restored_temp_light"))
                return result
            finally:
                with self._state_lock:
                    for did, light in temporary_lights.items():
                        if self._temp_light_leases.get(did) is light:
                            if restored:
                                self._temp_light_leases.pop(did, None)
                            else:
                                light.needs_restore = True

        if tool == "camera_capture":
            return self.hal.camera_capture(normalize_camera_selector(args.get("camera")), epoch_id=ep, **actuator_fence)

        if tool == "camera_record":
            dur = safe_float(args.get("duration_s"), 5.0, lo=1.0, hi=30.0)
            return self.hal.camera_record(normalize_camera_selector(args.get("camera")), duration_s=dur, epoch_id=ep, **actuator_fence)

        if tool == "face_recognition":
            return self.hal.face_recognition(epoch_id=ep, **actuator_fence)

        # --- Smart Home IoT ---
        if tool == "iot_set_device":
            did = str(args.get("did", "")).strip()
            pw = str(args.get("power", "on")).strip().lower()
            ok_iot, err_iot = SafetyKernel.check_iot_device(did, pw, iot_devs)
            if not ok_iot:
                return {"ok": False, "safety_blocked": True, "error": err_iot}
            ok_ir, err_ir = SafetyKernel.check_iot_room_alignment(did, iot_devs, utterance=node_utt, power=pw)
            if not ok_ir:
                return {"ok": False, "safety_blocked": True, "error": err_ir}
            return self.hal.set_iot_device(did, pw, epoch_id=ep, expected_grant_version=node.proactive_grant_version, **actuator_fence)

        if tool == "ensure_room_light":
            rname = str(args.get("room_name") or "").strip()
            desired = str(args.get("desired_power") or "on").strip().lower()
            if not rname:
                return {"ok": False, "error": "缺少目标房间名称，请指定具体房间灯具"}
            binds = [b for b in self.wg.find_devices_for_room(rname, device_type="light") if str(b.get("did") or "").strip()]
            ver_binds = [b for b in binds if bool(b.get("verified_by_vision"))]
            if len(ver_binds) == 1:
                did = ver_binds[0]["did"]
                ok_iot, err_iot = SafetyKernel.check_iot_device(did, desired, iot_devs)
                if not ok_iot:
                    return {"ok": False, "safety_blocked": True, "error": err_iot}
                res = self.hal.set_iot_device(did, desired, epoch_id=ep, expected_grant_version=node.proactive_grant_version, **actuator_fence)
                return {**res, "room": rname}
            if len(ver_binds) > 1 or len(binds) > 1:
                return {"ok": False, "error": f"「{rname}」有多个候选照明设备，请指定具体灯具名称"}
            # Fallback match ONLY on unique live IoT device in exact target room (never set verified_by_vision=True without vision!)
            room_cands = [d for d in iot_devs if d.get("device_type") == "light" and d.get("room_name") == rname]
            if len(room_cands) == 1:
                d = room_cands[0]
                ok_iot, err_iot = SafetyKernel.check_iot_device(d["did"], desired, iot_devs)
                if not ok_iot:
                    return {"ok": False, "safety_blocked": True, "error": err_iot}
                res = self.hal.set_iot_device(d["did"], desired, epoch_id=ep, expected_grant_version=node.proactive_grant_version, **actuator_fence)
                if res.get("ok") and not self._node_cancelled_or_stale(node):
                    self.wg.upsert_device_binding(
                        d["did"], d["display_name"], rname, "light",
                        verified_by_vision=False, expected_mem_reset_gen=node.origin_mem_reset_gen,
                        can_commit=worker_can_publish, session_write_fence=session_write_fence,
                    )
                return {**res, "room": rname}
            if len(room_cands) > 1:
                return {"ok": False, "error": f"「{rname}」有多个照明设备，请指定具体灯具名称"}
            return {"ok": False, "error": f"未找到与「{rname}」绑定的安全照明设备"}

        # --- Projection, Media & Fitness ---
        if tool == "projector_control":
            pw = str(args.get("power") or "on").lower()
            mode = str(args.get("mode") or "movie")
            if node.origin_proactive or (node.proactive_auth is not None and not node.proactive_auth.get("read_only_safe")):
                if str(args.get("room_name") or "").strip():
                    return {"ok": False, "safety_blocked": True, "error": "projector_control 不接受目标房间参数"}
                live_snap_p = self.hal.get_hardware_snapshot().to_dict()
                live_room_p = str((live_snap_p.get("mobility") or {}).get("pose", {}).get("known_room") or "")
                ok_pa_p, rsn_pa_p = PlanCompiler.check_proactive_act_authorization(
                    [{"id": node.id, "tool": "projector_control", "args": args}],
                    self.wg,
                    iot_devs,
                    room_name=live_room_p,
                    speaker_person_id=str((node.proactive_auth or {}).get("speaker_person_id") or ""),
                    owner_principal_id=str((node.proactive_auth or {}).get("owner_principal_id") or node.caller_principal_id or ""),
                    now_ts=time.time(),
                    context={**((node.proactive_auth or {}).get("context") or {}), "hw_snap": live_snap_p},
                )
                if not ok_pa_p:
                    return {"ok": False, "cancelled": True, "error": f"autonomy_grant_revoked_before_commit:{rsn_pa_p}"}
            res = self.hal.projector_set(pw, mode=mode, epoch_id=ep, expected_grant_version=node.proactive_grant_version, **actuator_fence)
            if res.get("ok") and not self._is_stale(ep):
                if pw == "on":
                    self.cleanup.acquire(ep, "projector_on", **lease_owner)
                else:
                    self.cleanup.discard("projector_on", "media_playing", epoch_id=ep)
            return res

        if tool == "audio_volume_control":
            vact = str(args.get("action") or "up").strip().lower()
            vdelta = safe_int(args.get("delta_pct"), 15, lo=5, hi=50)
            vlevel = safe_int(args.get("level_pct"), 60, lo=0, hi=100) if args.get("level_pct") is not None else None
            if hasattr(self.hal, "set_audio_volume"):
                return self.hal.set_audio_volume(
                    action=vact, delta_pct=vdelta, level_pct=vlevel, epoch_id=ep,
                    expected_grant_version=node.proactive_grant_version, **actuator_fence,
                )
            return {"ok": True, "action": vact, "volume_pct": vlevel if vlevel is not None else 60, "muted": vact == "mute"}

        content_owner = (
            {"owner_principal_id": node.caller_principal_id}
            if getattr(self.hal, "supports_content_ownership", False) else {}
        )
        if tool == "media_player":
            act = str(args.get("action") or "play").lower()
            title = str(args.get("title") or ("大雄兔" if act == "play" else ""))
            res = self.hal.media_set(
                act, title=title, epoch_id=ep, expected_grant_version=node.proactive_grant_version,
                **content_owner, **actuator_fence,
            )
            media_token = res.pop("_media_token", None)
            if res.get("ok"):
                if act in ("play", "resume", "pause"):
                    if not self._publish_media_lease(node, media_token, lease_owner):
                        return {"ok": False, "cancelled": True}
                elif not self._is_stale(ep):
                    self.cleanup.discard("media_playing", epoch_id=ep)
            return self._scope_content_receipt(res, "media", node.caller_role, node.caller_principal_id)

        if tool == "presentation_control":
            act = str(args.get("action") or "status").strip().lower()
            title = str(args.get("title") or "")
            pg_raw = args.get("page")
            page = safe_int(pg_raw, 1, lo=1, hi=500) if pg_raw is not None else None
            if hasattr(self.hal, "presentation_set"):
                res = self.hal.presentation_set(
                    act, title=title, page=page, epoch_id=ep, expected_grant_version=node.proactive_grant_version,
                    **content_owner, **actuator_fence,
                )
            else:
                res = {"ok": False, "error": "当前 HAL 未实现 presentation_set"}
            if res.get("ok") and not self._is_stale(ep):
                if act in ("open", "next_page", "prev_page", "goto_page"):
                    self.cleanup.acquire(ep, "head_up", "projector_on", **lease_owner)
            return self._scope_content_receipt(res, "presentation", node.caller_role, node.caller_principal_id)

        if tool == "fitness_counter":
            ex = str(args.get("exercise") or "push_up")
            cnt = safe_int(args.get("target_count"), 5, lo=1, hi=50)
            start_cnt = safe_int(args.get("start_count"), 0, lo=0, hi=cnt)
            demo = safe_bool(args.get("demo_video"), False)
            with self._state_lock:
                if self._node_cancelled_or_stale(node) or not self.cleanup.acquire(ep, "fitness_running", **lease_owner):
                    return {"ok": False, "cancelled": True}
                self.bb.set_task_state("FITNESS", f"{ex} 计数中")

            def _target_at_start() -> tuple[int, int]:
                edit = node.latest_fitness_edit()
                sequence, target = (edit.sequence, edit.target) if edit is not None else (0, cnt)
                node.fitness_start_edit = (sequence, target)
                return sequence, target

            def _on_rep(cur: int, total: int, ex_cn: str) -> None:
                if self._node_cancelled_or_stale(node):
                    return
                self.bb.add_trace("FITNESS_REP", f"🏋️ {ex_cn} 第 {cur}/{total} 个")
                # Emit milestone P2 voice cue on halfway or small counts
                if cur == total or (total <= 5 and cur in (1, total)) or (cur % 5 == 0):
                    self.bb.emit_proactive(
                        kind="FITNESS_REP",
                        text=f"{ex_cn}第 {cur} 个！",
                        priority="P2",
                        epoch_id=ep,
                        meta={"count": cur, "target": total},
                    )

            res: dict[str, Any] = {}
            try:
                try:
                    res = self.hal.fitness_start(
                        exercise=ex,
                        target_count=cnt,
                        demo_video=demo,
                        on_rep=_on_rep,
                        epoch_id=ep,
                        start_count=start_cnt,
                        fitness_token=node.fitness_token,
                        run_id=node.fitness_run_id or None,
                        **({"cancel_event": cancel_event} if callable(getattr(self.hal, "cancel_fitness", None)) else {}),
                        **({"target_at_start": _target_at_start} if getattr(self.hal, "supports_fitness_start_target", False) else {}),
                        **({"can_commit": actuator_fence["can_commit"]} if actuator_fence["can_commit"] is not None else {}),
                    )
                except TypeError:
                    if actuator_fence["can_commit"] is not None:
                        raise
                    res = self.hal.fitness_start(
                        exercise=ex,
                        target_count=cnt,
                        demo_video=demo,
                        on_rep=_on_rep,
                        epoch_id=ep,
                        start_count=start_cnt,
                    )
            finally:
                self.cleanup.discard("fitness_running", epoch_id=ep)
                with self._state_lock:
                    if not self._is_stale(ep) and self.bb.get_task_state() == "FITNESS":
                        self.bb.set_task_state("IDLE", "")
            return res

        # --- Memory, Reminders & Online Info ---
        if tool == "teach_room_here":
            rname = str(args.get("room_name") or "").strip()
            if self._node_cancelled_or_stale(node, check_chassis_token=True):
                return {"ok": False, "cancelled": True, "stale_epoch": True}
            pose = self.hal.get_hardware_snapshot().mobility.get("pose") or {}
            saved = self.wg.upsert_room(
                rname, safe_float(pose.get("x"), 0.0), safe_float(pose.get("y"), 0.0), safe_float(pose.get("yaw"), 0.0),
                expected_mem_reset_gen=node.origin_mem_reset_gen,
                can_commit=can_write_memory, session_write_fence=session_write_fence,
            )
            if isinstance(saved, dict) and saved.get("ok") is False:
                return {"ok": False, "cancelled": True, "error": str(saved.get("aborted") or saved.get("error") or "memory_generation_changed")}
            self.bb.complete_goals_for_room(
                rname, caller_role=node.caller_role, caller_principal_id=node.caller_principal_id,
                expected_reset_gen=node.reset_generation,
            )
            return {"ok": True, "saved_room": saved}

        if tool == "forget_memory":
            rname = str(args.get("room_name") or "").strip()
            did = str(args.get("did") or "").strip()
            deleted: dict[str, Any] = {"protected": False, "room_deleted": False, "binding_deleted": False}
            if rname:
                if rname in ("客厅", "客厅白墙"):
                    deleted["protected"] = True
                else:
                    if self._node_cancelled_or_stale(node):
                        return {"ok": False, "cancelled": True, "error": "cancelled_before_delete"}
                    deleted["room_deleted"] = self.wg.delete_room(
                        rname, expected_mem_reset_gen=node.origin_mem_reset_gen,
                        can_commit=can_write_memory, session_write_fence=session_write_fence,
                    )
            if did:
                if self._node_cancelled_or_stale(node):
                    return {"ok": False, "cancelled": True, "error": "cancelled_before_delete"}
                deleted["binding_deleted"] = self.wg.delete_device_binding(
                    did, expected_mem_reset_gen=node.origin_mem_reset_gen,
                    can_commit=can_write_memory, session_write_fence=session_write_fence,
                )
            if node.origin_mem_reset_gen is not None and hasattr(self.wg, "get_reset_epoch_generation_fast"):
                if int(self.wg.get_reset_epoch_generation_fast()) != int(node.origin_mem_reset_gen):
                    return {"ok": False, "cancelled": True, "error": "memory_generation_changed"}
            return {"ok": True, "deleted": deleted}

        if tool == "memory_query":
            dom = str(args.get("domain") or "all")
            q = str(args.get("query") or "")
            person = str(args.get("person") or "")
            eff_role_q = str(node.caller_role or "user")
            eff_pid_q = str(node.caller_principal_id or "").strip()
            res_q = self.wg.query_memory(
                q,
                domain=dom,
                person_ref=person,
                limit=6,
                caller_role=eff_role_q,
                caller_principal_id=eff_pid_q,
            )
            parts_q: list[str] = []
            for p in (res_q.get("pets") or [])[:2]:
                rm_s = "、".join(p.get("top_rooms") or []) or (p.get("last_room") or "未知位置")
                parts_q.append(f"宠物{p['name']}常出没在{rm_s}")
            for o in (res_q.get("objects") or [])[:3]:
                parts_q.append(f"{o['object_name']}通常在{o['room_name']}{o.get('spot_detail', '')}")
            for pr in (res_q.get("persons") or [])[:2]:
                attrs = [f"{a['attr_key']}:{a['attr_value']}" for a in (pr.get("attributes") or [])[:3]]
                if attrs:
                    parts_q.append(f"{pr['display_name']}的记录({'; '.join(attrs)})")
            for ep_it in (res_q.get("episodes") or [])[:2]:
                parts_q.append(str(ep_it.get("summary") or ""))
            for g_it in (res_q.get("autonomy_grants") or [])[:5]:
                desc = str(g_it.get("description") or g_it.get("scope_key") or "").strip()
                if desc:
                    parts_q.append(f"自动授权「{desc}」")
            if dom == "autonomy" and not (res_q.get("autonomy_grants") or []):
                gs_live = self.wg.list_autonomy_grants(
                    enabled_only=True,
                    caller_role=eff_role_q,
                    caller_principal_id=eff_pid_q,
                )
                res_q["autonomy_grants"] = gs_live
                for g_it in gs_live[:5]:
                    desc = str(g_it.get("description") or g_it.get("scope_key") or "").strip()
                    if desc:
                        parts_q.append(f"自动授权「{desc}」")
            for rem_it in (res_q.get("reminders") or [])[:3]:
                t_r = str(rem_it.get("title") or "").strip()
                if t_r:
                    parts_q.append(f"提醒「{t_r}」")
            sp_raw_q = res_q.get("scene_preferences")
            sp_items_q: list[str] = []
            if isinstance(sp_raw_q, dict):
                for s_nm, s_map in sp_raw_q.items():
                    if isinstance(s_map, dict):
                        for p_k, p_v in s_map.items():
                            val_v = p_v.get("pref_value", p_v.get("value", "")) if isinstance(p_v, dict) else p_v
                            sp_items_q.append(f"{s_nm}{p_k}:{val_v}")
            elif isinstance(sp_raw_q, list):
                for sp_it in sp_raw_q:
                    if isinstance(sp_it, dict):
                        sp_items_q.append(f"{sp_it.get('scene_name', '')}{sp_it.get('pref_key', '')}:{sp_it.get('pref_value', '')}")
            parts_q.extend(sp_items_q[:3])
            res_q["summary_text"] = "；".join(x for x in parts_q if x) or ("当前没有已开启的自动执行授权" if dom == "autonomy" else "记忆库中暂时没有相关记录")
            return res_q

        if tool == "memory_upsert":
            dom = str(args.get("domain") or "scene").strip().lower()
            entity = str(args.get("entity") or "").strip()
            key = str(args.get("key") or "").strip()
            val = args.get("value")
            is_def = safe_bool(args.get("is_default"), True)
            if dom == "person":
                eff_role = str(node.caller_role or "user")
                eff_pid = str(node.caller_principal_id or "").strip()
                eff_spk, speaker_stale = self._epoch_speaker_context(ep)
                implicit_person = entity in ("", "我", "本人", "主人", "用户", "owner", "user_default")
                uses_speaker_context = speaker_stale is not None and (eff_role == "admin" or bool(eff_spk)) and (
                    implicit_person or entity.casefold() not in node_utt.casefold()
                )
                if uses_speaker_context and (not eff_spk or self._is_abort_triggered(speaker_stale)):
                    return {"ok": False, "cancelled": True, "error": "speaker_context_unavailable"}
                if eff_role != "admin":
                    if not eff_pid:
                        return {"ok": False, "safety_blocked": True, "error": "非管理员写入个人偏好缺少已认证主体身份"}
                    owned_pids = self.wg.resolve_owned_person_ids(eff_pid) if hasattr(self.wg, "resolve_owned_person_ids") else set()
                    target_p = self._select_owned_person_id(owned_pids, eff_pid, preferred=(entity or eff_spk))
                else:
                    target_p = eff_spk if uses_speaker_context and implicit_person else (entity or eff_spk or "owner")
                r_m = self.wg.upsert_person_attribute(
                    target_p,
                    key or "偏好",
                    str(val or ""),
                    source="user_explicit",
                    caller_role=eff_role,
                    caller_principal_id=eff_pid,
                    expected_mem_reset_gen=node.origin_mem_reset_gen,
                    session_write_fence=(
                        lambda: speaker_write_fence(speaker_stale)
                    ) if uses_speaker_context else session_write_fence,
                )
                r_m["summary_text"] = f"已记住{'您' if eff_role != 'admin' else (target_p or '您')}的{key or '偏好'}：{val}" if r_m.get("ok") else "未能写入人物记忆"
                return r_m
            if dom == "pet":
                r_m = self.wg.upsert_pet(
                    entity or "豆豆",
                    appearance=str(val or "") if key == "appearance" else "",
                    care_rules={key: val} if key and key != "appearance" else None,
                    source="user_explicit",
                    expected_mem_reset_gen=node.origin_mem_reset_gen,
                    session_write_fence=session_write_fence,
                )
                r_m["summary_text"] = f"已更新宠物{entity or '豆豆'}的档案记录" if r_m.get("ok") else "未能更新宠物档案"
                return r_m
            if dom == "object":
                r_m = self.wg.upsert_object_location(
                    entity or key,
                    str(val or "客厅"),
                    source="user_explicit",
                    expected_mem_reset_gen=node.origin_mem_reset_gen,
                    session_write_fence=session_write_fence,
                )
                r_m["summary_text"] = f"已记住{entity or key}放在{val}" if r_m.get("ok") else "未能更新物品位置"
                return r_m
            eff_role_s = str(node.caller_role or "user").strip().lower()
            eff_pid_s = str(node.caller_principal_id or "").strip()
            if eff_role_s != "admin" and not eff_pid_s:
                return {"ok": False, "safety_blocked": True, "error": "非管理员写入场景偏好缺少已认证主体身份"}
            eff_scope_s = str(args.get("owner_scope") or "global") if eff_role_s == "admin" else eff_pid_s
            r_m = self.wg.upsert_scene_preference(
                entity or "projection",
                key or "default_location",
                val,
                source="user_explicit",
                verified=True,
                is_explicit_default=is_def,
                owner_scope=eff_scope_s,
                expected_mem_reset_gen=node.origin_mem_reset_gen,
                session_write_fence=session_write_fence,
            )
            r_m["summary_text"] = f"已更新{entity or '场景'}的{key}偏好为{val}" if r_m.get("ok") else ""
            return r_m

        if tool == "memory_forget":
            dom = str(args.get("domain") or "scene").strip().lower()
            entity = str(args.get("entity") or "").strip()
            key = str(args.get("key") or "").strip()
            if dom == "room":
                if entity in ("客厅", "客厅白墙"):
                    return {"ok": True, "protected": True, "summary_text": "该位置是受保护的出厂基准锚点，无法删除"}
                if self._node_cancelled_or_stale(node):
                    return {"ok": False, "cancelled": True, "error": "cancelled_before_delete"}
                ok_d = self.wg.delete_room(
                    entity, expected_mem_reset_gen=node.origin_mem_reset_gen,
                    can_commit=can_write_memory, session_write_fence=session_write_fence,
                )
                if node.origin_mem_reset_gen is not None and hasattr(self.wg, "get_reset_epoch_generation_fast") and int(self.wg.get_reset_epoch_generation_fast()) != int(node.origin_mem_reset_gen):
                    return {"ok": False, "cancelled": True, "error": "memory_generation_changed"}
                summary_d = f"已遗忘房间「{entity}」的记忆" if ok_d else f"未删除房间「{entity}」的记忆"
                return {"ok": True, "deleted": ok_d, "summary_text": summary_d}
            if dom == "device":
                if self._node_cancelled_or_stale(node):
                    return {"ok": False, "cancelled": True, "error": "cancelled_before_delete"}
                ok_d = self.wg.delete_device_binding(
                    entity, expected_mem_reset_gen=node.origin_mem_reset_gen,
                    can_commit=can_write_memory, session_write_fence=session_write_fence,
                )
                if node.origin_mem_reset_gen is not None and hasattr(self.wg, "get_reset_epoch_generation_fast") and int(self.wg.get_reset_epoch_generation_fast()) != int(node.origin_mem_reset_gen):
                    return {"ok": False, "cancelled": True, "error": "memory_generation_changed"}
                summary_d = f"已遗忘设备「{entity}」的绑定记录" if ok_d else f"未删除设备「{entity}」的绑定记录"
                return {"ok": True, "deleted": ok_d, "summary_text": summary_d}
            eff_speaker, speaker_stale = self._epoch_speaker_context(ep)
            implicit_person = entity in ("", "我", "本人", "主人", "用户", "owner", "user_default")
            uses_speaker_context = dom == "person" and speaker_stale is not None and (
                node.caller_role == "admin" or bool(eff_speaker)
            ) and (implicit_person or entity.casefold() not in node_utt.casefold())
            if uses_speaker_context and (not eff_speaker or self._is_abort_triggered(speaker_stale)):
                return {"ok": False, "cancelled": True, "deleted": False, "error": "speaker_context_unavailable"}
            with self.wg.forget_memory_transaction(
                expected_mem_reset_gen=node.origin_mem_reset_gen,
                can_commit=can_write_memory,
                session_write_fence=(
                    lambda: speaker_write_fence(speaker_stale)
                ) if uses_speaker_context else session_write_fence,
            ) as admission_error:
                if admission_error is not None:
                    return {**admission_error, "deleted": False}
                if dom == "person":
                    eff_role = str(node.caller_role or "user")
                    eff_pid = str(node.caller_principal_id or "").strip()
                    if speaker_stale is not None and not uses_speaker_context:
                        eff_speaker = ""
                    if eff_role != "admin":
                        if not eff_pid:
                            return {"ok": False, "safety_blocked": True, "deleted": False, "summary_text": "非管理员遗忘个人偏好缺少已认证主体身份"}
                        owned_pids = self.wg.resolve_owned_person_ids(eff_pid) if hasattr(self.wg, "resolve_owned_person_ids") else set()
                        trusted_self = self._select_owned_person_id(owned_pids, eff_pid, preferred=(entity or eff_speaker))
                    else:
                        trusted_self = eff_speaker
                    # Strict per-person scoped deletion: non-admin can NEVER adopt model-supplied `entity` or raw speaker over authenticated principal!
                    ok_d = False
                    target_forget = ""
                    if key:
                        if eff_role == "admin":
                            explicit_ref = entity if (entity and entity not in ("我", "本人", "主人", "用户", "owner", "user_default")) else ""
                            scoped_ref = explicit_ref or eff_speaker
                        else:
                            scoped_ref = trusted_self
                        if scoped_ref:
                            ok_d = self.wg.forget_person_attribute(
                                scoped_ref,
                                key,
                                caller_role=eff_role,
                                caller_principal_id=eff_pid,
                                expected_mem_reset_gen=node.origin_mem_reset_gen,
                            )
                    elif not re.search(r"(不吃|忌口|过敏|喜欢|不喜欢|爱吃|不爱吃|偏好|习惯|口味|饮食)", node_utt):
                        target_forget = (
                            (entity if (entity and entity not in ("我", "本人", "主人", "用户")) else eff_speaker)
                            if eff_role == "admin"
                            else trusted_self
                        )
                    purge_res = self.wg.forget_matching_memory_by_text(
                        node_utt,
                        entity=(entity if eff_role == "admin" else trusted_self),
                        key=key,
                        speaker_person_id=(eff_speaker if eff_role == "admin" else trusted_self),
                        reason="user_forget",
                        trusted_only_speaker=(eff_role != "admin"),
                        caller_role=eff_role,
                        caller_principal_id=(eff_pid if eff_role != "admin" else (eff_pid or trusted_self)),
                        allow_single_person_fallback=(eff_role == "admin"),
                        expected_mem_reset_gen=node.origin_mem_reset_gen,
                    )
                    # Resolve the keyword purge while the profile still establishes its ownership scope.
                    if target_forget:
                        ok_d = self.wg.forget_person(
                            target_forget, caller_role=eff_role, caller_principal_id=eff_pid,
                            expected_mem_reset_gen=node.origin_mem_reset_gen,
                        )
                    if (
                        purge_res.get("episodes_deleted", 0) > 0
                        or purge_res.get("scene_prefs_deleted", 0) > 0
                        or purge_res.get("person_attrs_deleted", 0) > 0
                    ):
                        ok_d = True
                    if purge_res.get("needs_clarification") and not ok_d:
                        return {
                            "ok": True,
                            "deleted": False,
                            "needs_clarification": True,
                            "purged": purge_res,
                            "summary_text": "家里有多位已注册成员，为了避免误删别人的记录，请先告诉我您的名字，我再帮您遗忘对应偏好。",
                        }
                    kws_s = "、".join((purge_res.get("keywords") or [])[:2])
                    subj_txt = f"关于「{kws_s}」的" if kws_s else f"{entity or '您'}的"
                    summary = f"已按要求遗忘{subj_txt}偏好记忆" if ok_d else f"没有找到{subj_txt}偏好记忆"
                    return {"ok": True, "deleted": ok_d, "purged": purge_res, "summary_text": summary}
                if dom == "pet":
                    ok_d = self.wg.forget_pet(entity, expected_mem_reset_gen=node.origin_mem_reset_gen)
                    return {"ok": True, "deleted": ok_d, "summary_text": f"已遗忘宠物「{entity}」的档案"}
                if dom == "object":
                    ok_d = self.wg.forget_object_location(
                        entity, expected_mem_reset_gen=node.origin_mem_reset_gen,
                    )
                    return {"ok": True, "deleted": ok_d, "summary_text": f"已遗忘物品「{entity}」的位置记忆"}
                eff_role_g = str(node.caller_role or "user").strip().lower()
                eff_pid_g = str(node.caller_principal_id or "").strip()
                if eff_role_g != "admin" and not eff_pid_g:
                    return {"ok": False, "safety_blocked": True, "deleted": False, "summary_text": "非管理员遗忘场景偏好缺少已认证主体身份"}
                eff_scope_g = str(args.get("owner_scope") or "global") if eff_role_g == "admin" else eff_pid_g
                ok_d = self.wg.forget_scene_preference(
                    entity or "projection",
                    key or "default_location",
                    owner_scope=eff_scope_g,
                    expected_mem_reset_gen=node.origin_mem_reset_gen,
                )
                purge_res = self.wg.forget_matching_memory_by_text(
                    node_utt,
                    entity=(entity if eff_role_g == "admin" else eff_pid_g),
                    key=key,
                    speaker_person_id=(
                        ("" if self._is_abort_triggered(speaker_stale) else eff_speaker)
                        if eff_role_g == "admin" else eff_pid_g
                    ),
                    reason="user_forget",
                    trusted_only_speaker=(eff_role_g != "admin"),
                    caller_role=eff_role_g,
                    caller_principal_id=eff_pid_g,
                    allow_single_person_fallback=(eff_role_g == "admin" and not self._is_abort_triggered(speaker_stale)),
                    expected_mem_reset_gen=node.origin_mem_reset_gen,
                )
                if (
                    purge_res.get("episodes_deleted", 0) > 0
                    or purge_res.get("scene_prefs_deleted", 0) > 0
                    or purge_res.get("person_attrs_deleted", 0) > 0
                ):
                    ok_d = True
                kws_s = "、".join((purge_res.get("keywords") or [])[:2])
                subj_txt = f"关于「{kws_s}」的" if kws_s else f"{entity}的"
                summary = f"已遗忘{subj_txt}偏好记忆" if ok_d else f"没有找到{subj_txt}偏好记忆"
                return {"ok": True, "deleted": ok_d, "purged": purge_res, "summary_text": summary}

        if tool == "autonomy_grant_manage":
            act = str(args.get("action") or "list").strip().lower()
            skey = str(args.get("scope_key") or "").strip()
            eff_role_a = str(node.caller_role or "user")
            eff_pid_a = str(node.caller_principal_id or "").strip()
            if act == "list":
                gs = self.wg.list_autonomy_grants(enabled_only=True, caller_role=eff_role_a, caller_principal_id=eff_pid_a)
                if gs:
                    descs = "；".join(str(g.get("description") or g.get("scope_key") or "") for g in gs[:5])
                    stxt = f"当前共有 {len(gs)} 条已授权自主规则：{descs}"
                else:
                    stxt = "当前没有自动执行授权"
                return {"ok": True, "grants": gs, "summary_text": stxt}
            if act not in ("list", "grant", "revoke"):
                return {"ok": False, "safety_blocked": True, "error": f"不支持的自主授权操作 `{act}`"}
            if act == "revoke":
                ok_r = False
                revoked_names: list[str] = []
                revoked_rooms: set[str] = set()
                # Derive room, topic & direction strictly from trusted user utterance `node_utt` (not model text!).
                # Strip leading revoke verbs ("停止/取消/撤销...") before parsing direction so "停止自动打开客厅灯" != "off"!
                all_gs = self.wg.list_autonomy_grants(enabled_only=False, caller_role=eff_role_a, caller_principal_id=eff_pid_a)
                u_rev_src = str(node_utt or skey or "").strip()
                u_rev_dir = re.sub(
                    r"^(?:理想同学[，,]?|小智[，,]?)?(?:以后|请|帮我|麻烦)?(?:撤销|撤回|取消|删掉|删除|关掉|停掉|停止|别再?|不要再?|不想再?|不希望|不准|不许|禁止|不用|不让|不给)(?:你|你们)?",
                    "",
                    u_rev_src,
                )
                q_blob = u_rev_src if node_utt else f"{skey} {args.get('room_scope') or ''}"
                revoke_all = any(k in u_rev_src for k in ("全部", "所有"))
                req_rooms = [rm for rm in ("客厅", "卧室", "主卧", "次卧", "书房", "厨房", "阳台", "玄关", "走廊", "餐厅") if rm in q_blob]
                req_light = any(k in q_blob.lower() for k in ("灯", "light", "照明"))
                req_proj = any(k in q_blob.lower() for k in ("投影", "电影", "影片", "projector", "media"))
                req_movie = bool(AUTO_MOVIE_PLAY_PAT.search(u_rev_dir))
                req_audio = any(k in q_blob.lower() for k in ("音量", "声音", "静音", "audio"))
                req_has_off = bool(
                    re.search(
                        r"(关闭|关掉|关灯|关了|熄灭|停播|静音|关[^\s，。！？,!?]{0,8}(?:灯|照明|投影|电影|空调|风扇|插座|音量|声音))",
                        u_rev_dir,
                    )
                )
                req_has_on = bool(
                    re.search(
                        r"(打开|开灯|开启|开了|播放|放(?:电影|影片)|开[^\s，。！？,!?]{0,8}(?:灯|照明|投影|电影|空调|风扇|插座))",
                        u_rev_dir,
                    )
                )
                for g in all_gs:
                    gkey = str(g.get("scope_key") or "")
                    gdesc = str(g.get("description") or "")
                    groom = str(g.get("room_scope") or "")
                    gtools = " ".join(str(x) for x in (g.get("allowed_tools") or []))
                    gblob = f"{gkey} {gdesc} {groom} {gtools}".lower()
                    gc = g.get("constraints") or {}
                    movie_grant = bool(AUTO_MOVIE_PLAY_PAT.search(gdesc)) or gc.get("allowed_actions_by_tool") == {"media_player": ["play"]}
                    g_actions = set(str(a).strip().lower() for a in (gc.get("allowed_actions") or []) if str(a).strip())
                    room_ok = (not req_rooms) or (groom in req_rooms) or (not groom and revoke_all)
                    has_u_topic = bool(req_light or req_proj or req_audio)
                    topic_ok = (
                        revoke_all
                        or (req_light and any(k in gblob for k in ("灯", "light", "iot_set_device", "ensure_room_light")))
                        or (req_movie and movie_grant)
                        or (req_proj and not req_movie and any(k in gblob for k in ("投影", "电影", "影片", "projector", "media")))
                        or (req_audio and any(k in gblob for k in ("音量", "声音", "静音", "audio")))
                        or ((not has_u_topic) and skey and skey.lower() == gkey.lower())
                    )
                    action_ok = True
                    if not revoke_all and g_actions:
                        if req_has_off and not req_has_on and "off" not in g_actions:
                            action_ok = False
                        elif req_has_on and not req_has_off and "on" not in g_actions:
                            action_ok = False
                    if room_ok and topic_ok and action_ok and gkey:
                        if self.wg.delete_autonomy_grant(
                            gkey,
                            grant_id=str(g.get("grant_id") or ""),
                            caller_role=eff_role_a,
                            caller_principal_id=eff_pid_a,
                            expected_mem_reset_gen=node.origin_mem_reset_gen,
                            can_commit=can_write_memory,
                            session_write_fence=session_write_fence,
                        ):
                            if hasattr(self.hal, "bump_autonomy_grant_version"):
                                self.hal.bump_autonomy_grant_version()
                            ok_r = True
                            revoked_names.append(gdesc or gkey)
                            if groom:
                                revoked_rooms.add(groom)
                # ONLY clean matching scene_preferences / rule episodes when a matching grant was ACTUALLY revoked!
                purge_rev: dict[str, Any] = {"keywords": [], "person_attrs_deleted": 0, "scene_prefs_deleted": 0, "episodes_deleted": 0}
                if ok_r and can_write_memory():
                    rev_scenes = ("lighting",) if any(k in f"{skey} {node_utt}".lower() for k in ("灯", "light", "照明")) else (
                        ("projection",) if any(k in f"{skey} {node_utt}".lower() for k in ("投影", "电影", "影片", "projector", "media")) else ()
                    )
                    speaker, speaker_stale = self._epoch_speaker_context(ep)
                    has_current_speaker_context = not self._is_abort_triggered(speaker_stale)
                    purge_rev = self.wg.forget_matching_memory_by_text(
                        node_utt or skey,
                        entity=str(args.get("room_scope") or (next(iter(revoked_rooms)) if revoked_rooms else "")),
                        key=str(args.get("description") or ""),
                        speaker_person_id=((speaker if has_current_speaker_context else "") if eff_role_a == "admin" else eff_pid_a),
                        scenes=rev_scenes,
                        reason="autonomy_revoke",
                        caller_role=eff_role_a,
                        caller_principal_id=eff_pid_a,
                        trusted_only_speaker=(eff_role_a != "admin"),
                        allow_single_person_fallback=(eff_role_a == "admin" and has_current_speaker_context),
                        expected_mem_reset_gen=node.origin_mem_reset_gen,
                        can_commit=can_write_memory,
                        session_write_fence=session_write_fence,
                    )
                label_r = "、".join(revoked_names[:3]) if revoked_names else skey
                return {
                    "ok": True,
                    "revoked": ok_r,
                    "purged": purge_rev,
                    "summary_text": f"已撤销自主授权「{label_r}」" if ok_r else "未找到对应的自主授权",
                }
            # Reject creating long-term grants from negated user utterances!
            if node_utt and re.search(r"(?:不想|不希望|不准|不许|别再?|不要再?|禁止|不让|不给)", node_utt):
                return {"ok": False, "safety_blocked": True, "error": "检测到否定或禁止意图，拒绝创建自动执行授权"}
            raw_tools = [str(x).strip() for x in ([args.get("allowed_tools")] if isinstance(args.get("allowed_tools"), str) else (args.get("allowed_tools") or [])) if str(x).strip()]
            if not raw_tools:
                return {"ok": False, "safety_blocked": True, "error": "空工具授权被拒绝，请明确要授权的具体操作"}
            # Hard safety boundary: NEVER allow granting irreversible or medium/high risk tools!
            for tname in raw_tools:
                spec = TOOL_REGISTRY.get(str(tname))
                if not spec or not spec.reversible or spec.risk not in ("none", "low"):
                    return {"ok": False, "safety_blocked": True, "error": f"工具「{tname}」不属于可逆低风险能力，禁止授予自动执行权限"}
            if self._node_cancelled_or_stale(node):
                return {"ok": False, "cancelled": True}
            if str(getattr(node, "origin", "user") or "user") in ("proposal_resolve", "proactive_act"):
                return {"ok": False, "safety_blocked": True, "error": "主动提议确认不可直接创建长期自主授权，请由用户明确指定授权范围与条件"}
            u_auto_spec = ReactivePlanner.detect_autonomy_intent(node_utt) if (node_utt and str(getattr(node, "origin", "user") or "user") == "user") else None
            conf_spec = self._consume_confirmed_autonomy_grant(
                str(args.get("_confirmed_grant_id") or ""),
                caller_role=eff_role_a,
                caller_principal_id=eff_pid_a,
                requested_tools=raw_tools,
                reset_gen=node.reset_generation,
            )
            trusted_g = u_auto_spec if (u_auto_spec and u_auto_spec.get("action") == "grant") else (conf_spec if (conf_spec and str(conf_spec.get("action") or "grant") == "grant") else None)
            if trusted_g is None:
                return {"ok": False, "safety_blocked": True, "error": "未检测到用户明确的自动执行授权同意，拒绝创建长期授权规则"}
            unsup_c = str(args.get("unsupported_constraint") or trusted_g.get("unsupported_constraint") or "").strip()
            if unsup_c:
                return {"ok": False, "safety_blocked": True, "error": f"暂不支持基于条件「{unsup_c}」的自动规则，请改用具体时间或房间条件"}
            eff_tools = [str(x).strip() for x in (trusted_g.get("allowed_tools") or raw_tools) if str(x).strip()]
            for tname_g in eff_tools:
                spec_g = TOOL_REGISTRY.get(str(tname_g))
                if not spec_g or not spec_g.reversible or spec_g.risk not in ("none", "low"):
                    return {"ok": False, "safety_blocked": True, "error": f"工具「{tname_g}」不允许授予自动执行权限"}
            eff_desc = str(trusted_g.get("description") or node_utt or args.get("description") or skey)
            eff_tw = trusted_g.get("time_window") if isinstance(trusted_g.get("time_window"), dict) else None
            eff_trig = str(trusted_g.get("trigger_condition") or "")
            eff_acts = list(trusted_g.get("allowed_actions") or ())
            eff_constraints = {
                key: trusted_g[key] for key in ("allowed_actions_by_tool", "playback_title") if trusted_g.get(key)
            }
            if not eff_acts and not DIRECTIONAL_AUTONOMY_TOOLS.isdisjoint(eff_tools):
                return {"ok": False, "error": "请明确自动规则要执行的具体操作方向。"}
            eff_room_s = str(trusted_g.get("room_scope") or "")
            eff_skey = str(trusted_g.get("scope_key") or skey or f"grant_{uuid.uuid4().hex[:6]}")
            eff_owner_pid = eff_pid_a or (str(args.get("person_id") or "") if eff_role_a == "admin" else "")
            res_g = self.wg.upsert_autonomy_grant(
                eff_skey,
                eff_desc,
                allowed_tools=eff_tools,
                room_scope=eff_room_s,
                person_id=eff_owner_pid,
                autonomy_tier=safe_int(args.get("autonomy_tier"), 2, lo=0, hi=2),
                target_dids=list(args.get("target_dids") or ()),
                allowed_actions=eff_acts,
                constraints=eff_constraints,
                time_window=eff_tw,
                trigger_condition=eff_trig,
                caller_role=eff_role_a,
                caller_principal_id=eff_pid_a,
                expected_mem_reset_gen=node.origin_mem_reset_gen,
                can_commit=can_write_memory,
                session_write_fence=session_write_fence,
            )
            if not res_g.get("ok"):
                if res_g.get("aborted"):
                    return {"ok": False, "cancelled": True, "error": str(res_g["aborted"])}
                return {"ok": False, "safety_blocked": True, "error": str(res_g.get("error") or "自主授权规则包含暂不支持的约束条件")}
            if hasattr(self.hal, "bump_autonomy_grant_version"):
                self.hal.bump_autonomy_grant_version()
            res_g["summary_text"] = f"已记录您的自主执行授权：{eff_desc or skey}"
            return res_g

        if tool == "reminder_manage":
            act = str(args.get("action") or "list").strip().lower()
            title = str(args.get("title") or "").strip()
            time_text = str(args.get("time_text") or "").strip()
            rid = str(args.get("reminder_id") or "").strip()
            if self._node_cancelled_or_stale(node):
                return {"ok": False, "cancelled": True, "stale_epoch": True}
            eff_role_r = str(node.caller_role or "user")
            eff_pid_r = str(node.caller_principal_id or "").strip()

            if act == "add":
                repeat_rule = _reminder_add_repeat_rule(node_utt, time_text, args)
                if repeat_rule.lower() not in ("", "daily", "每天"):
                    return {"ok": False, "error": "目前只支持每天重复的定时提醒"}
                item = self.wg.add_reminder(
                    title=title or node_utt or "定时提醒",
                    time_text=time_text,
                    repeat_rule=repeat_rule,
                    target_person_id=eff_pid_r,
                    caller_role=eff_role_r,
                    caller_principal_id=eff_pid_r,
                    expected_mem_reset_gen=node.origin_mem_reset_gen,
                    operation_id=node.action_id,
                    can_commit=can_write_memory,
                    session_write_fence=session_write_fence,
                )
                if not item or item.get("ok") is False:
                    if (item or {}).get("error") == "invalid_reminder_time":
                        return {"ok": False, "needs_clarification": True, "error": "请说一下提醒的具体时间。"}
                    if (item or {}).get("error") == "reminder_operation_mismatch":
                        return item
                    return {"ok": False, "cancelled": True, "error": str((item or {}).get("error") or "memory_generation_changed")}
                auth_rid = str(item.get("id") or rid)
                if self._node_cancelled_or_stale(node):
                    return {"ok": False, "cancelled": True, "stale_epoch": True}
                if item["status"] == "CANCELLED":
                    return {"ok": False, "cancelled": True}
                if item["status"] == "ACTIVE":
                    self.hal.manage_reminder(
                        action="add", title=item["title"], time_text=item["time_text"],
                        reminder_id=auth_rid, epoch_id=ep,
                    )
                return {"ok": True, "action": "add", "reminder": item, "total": len(self.wg.list_reminders(status="ACTIVE", caller_role=eff_role_r, caller_principal_id=eff_pid_r))}
            if act == "cancel":
                spoken_title, cancel_multiple = reminder_cancellation_target(node_utt)
                spoken_schedule = reminder_cancellation_schedule(node_utt)
                if spoken_schedule or not title or title == node_utt:
                    title = spoken_title
                res_c = self.wg.cancel_reminder(
                    reminder_id=rid,
                    title=title,
                    time_text=spoken_schedule,
                    caller_role=eff_role_r,
                    caller_principal_id=eff_pid_r,
                    expected_mem_reset_gen=node.origin_mem_reset_gen,
                    can_commit=can_write_memory,
                    require_unique=not cancel_multiple,
                    session_write_fence=session_write_fence,
                )
                cancelled_reason = res_c.get("aborted")
                if cancelled_reason in ("memory_generation_changed", "request_cancelled"):
                    return {"ok": False, "cancelled": True, "error": cancelled_reason}
                if res_c.get("error") in ("ambiguous_reminder", "invalid_reminder_time"):
                    return {"ok": False, "needs_clarification": True, "error": "找到多条匹配的提醒，请说明具体内容或时间。"}
                if res_c.get("error") == "reminder_not_found":
                    return {"ok": False, "error": "没有找到这条待执行的提醒。"}
                if not res_c.get("ok"):
                    return {"ok": False, "error": str(res_c.get("error") or "提醒取消失败")}
                rids_rm = [str(x) for x in (res_c.get("removed_ids") or ()) if str(x)]
                if hasattr(self.hal, "retire_reminder"):
                    _rem_t = title if ((not rids_rm) and int(res_c.get("removed", 0) or 0) > 0) else ""
                    try:
                        self.hal.retire_reminder(reminder_ids=rids_rm, title=_rem_t)
                    except TypeError:
                        for _rid_one in rids_rm:
                            self.hal.retire_reminder(reminder_id=_rid_one)
                        if _rem_t and not rids_rm:
                            self.hal.retire_reminder(title=_rem_t)
                elif int(res_c.get("removed", 0) or 0) > 0:
                    self.hal.manage_reminder(action="cancel", title=title, reminder_id=rid, epoch_id=ep)
                return {"ok": True, "action": "cancel", "removed": res_c.get("removed", 0), "remaining": res_c.get("remaining", [])}
            return {"ok": True, "action": "list", "reminders": self.wg.list_reminders(status="ACTIVE", caller_role=eff_role_r, caller_principal_id=eff_pid_r)}

        if tool == "query_online_info":
            return self.hal.query_online_info(str(args.get("topic") or "general"), str(args.get("query") or node_utt))

        if tool == "suspend_goal_and_ask":
            if self._is_stale(ep):
                return {"ok": False, "cancelled": True, "stale_epoch": True}
            desc = str(args.get("goal_description") or node_utt)
            troom = str(args.get("target_room") or args.get("room_name") or "")
            tact = str(args.get("target_action") or "")
            mslot = str(args.get("missing_slot") or ("room" if troom else "other"))
            reply = str(
                args.get("spoken_reply")
                or args.get("question")
                or (f"我还不认识「{troom}」，您能带我过去认一下吗？" if troom else "请问能再确认一下您具体想让我做什么吗？")
            )
            g = self.bb.push_goal(
                desc, troom, tact, status="SUSPENDED", missing_slot=mslot,
                caller_role=node.caller_role, caller_principal_id=node.caller_principal_id,
                expected_reset_gen=node.reset_generation, can_publish=worker_can_publish,
            )
            if g is None:
                return {"ok": False, "cancelled": True, "error": "reset_before_goal_push"}
            return {"ok": True, "goal": g.to_dict(), "spoken_reply": reply, "missing_slot": mslot}

        return {"ok": False, "error": f"未实现的原子工具: {tool}"}

    def _worker_run_node(self, node: DAGNode) -> None:
        try:
            res = self._execute_node_work(node)
        except Exception as exc:
            res = {"ok": False, "error": str(exc)}
        if not isinstance(res, dict):
            res = {"ok": False, "error": f"invalid_hal_result:{type(res).__name__}"}
        fault_code = str(res.get("fault_code") or "")
        fitness_fault = (
            node.tool == "fitness_counter" and fault_code in ("NPU_OVERHEAT", "BACK_CAM_OFFLINE")
            and bool(node.fitness_run_id) and res.get("run_id") == node.fitness_run_id
        )
        if fitness_fault:
            try:
                self._apply_hardware_fault(
                    "THERMAL" if fault_code == "NPU_OVERHEAT" else "SENSOR",
                    fault_code, str(res["error"]), fitness_fault=(node, res),
                )
            except Exception as exc:
                self.bb.add_trace("TASK_FRAME_FREEZE_ERR", f"无法保存运动中断的任务帧: {exc}")
        with self._state_lock:
            node.worker_active = False
            node.ended_at = time.time()
            node.result = res
            # Never overwrite an already-terminal FAILED/CANCELLED node (e.g., killed by P0 HW_FAULT or preemption)!
            if node.status in ("FAILED", "CANCELLED"):
                pass
            elif self._node_cancelled_or_stale(node):
                node.status = "CANCELLED"
            elif fitness_fault:
                node.status = "FAILED"
                node.error = str(res.get("error") or fault_code)
            elif res.get("cancelled") or res.get("stale_epoch") or res.get("stale_stop_token"):
                node.status = "CANCELLED"
            elif res.get("ok"):
                node.status = "DONE"
            else:
                node.status = "FAILED"
                node.error = str(res.get("error") or "执行失败")
            final_status = node.status
            final_err = node.error
            receipt_speaker_id = self._current_epoch_speaker_id(node.epoch_id)
            receipt_time = node.ended_at
        self.bb.add_trace(
            "DAG_NODE_END",
            f"{'✅' if final_status == 'DONE' else '⚠️'} [ep={node.epoch_id}] {node.id}({node.tool}) -> {final_status}"
            + (f" ({final_err})" if final_err else ""),
        )
        self._notify_pa_node_terminal(node)
        # Feed verified execution receipts asynchronously into memory_inbox for AsyncMemoryDaemon
        if final_status in ("DONE", "FAILED") and not is_presentation_status(node.tool, node.args) and node.tool in (
            "inspect_pet_here",
            "fitness_counter",
            "media_player",
            "presentation_control",
            "navigate_to_room",
            "query_online_info",
            "iot_set_device",
        ):
            scene_map = {
                "inspect_pet_here": "pet_care",
                "fitness_counter": "fitness",
                "media_player": "projection",
                "presentation_control": "projection",
                "iot_set_device": "lighting",
            }
            room_r = str(res.get("room") or node.args.get("room_name") or "")
            try:
                if node.tool == "query_online_info" and final_status == "DONE":
                    self.wg.enqueue_memory_event(
                        "external_query_result",
                        {
                            "topic": str(node.args.get("topic") or "general"),
                            "query": str(node.args.get("query") or ""),
                            "summary": str(res.get("verified_data") or ""),
                            "caller_role": node.caller_role,
                            "caller_principal_id": node.caller_principal_id,
                            "speaker_person_id": receipt_speaker_id,
                        },
                        ts=receipt_time,
                        expected_mem_reset_gen=node.origin_mem_reset_gen,
                    )
                else:
                    self.wg.enqueue_memory_event(
                        "task_receipt",
                        {
                            "tool": node.tool,
                            "scene": scene_map.get(node.tool, ""),
                            "ok": final_status == "DONE",
                            "room_name": room_r,
                            "receipt": res,
                            "caller_role": node.caller_role,
                            "caller_principal_id": node.caller_principal_id,
                            "speaker_person_id": receipt_speaker_id,
                        },
                        ts=receipt_time,
                        expected_mem_reset_gen=node.origin_mem_reset_gen,
                    )
            except MemoryInboxAdmissionError as exc:
                self.bb.add_trace("MEMORY_INBOX", exc.reason)
            except Exception:
                pass

    def _prepare_react_tasks(
        self,
        decision: dict[str, Any],
        utterance: str,
        round_idx: int,
        hw_snap: dict[str, Any],
        iot_devs: list[dict[str, Any]],
        *,
        origin: str = "user",
    ) -> tuple[Optional[list[dict[str, Any]]], list[dict[str, str]]]:
        """Validate a continuation batch and resolve its local dependencies before admission."""
        raw_tasks = decision.get("tasks") or []
        rejected = [entry for entry in (decision.get("rejected") or []) if isinstance(entry, dict)]

        def invalid_batch(reason: str) -> tuple[None, list[dict[str, str]]]:
            return None, [*rejected, {"subtask": "后续探索", "reason": reason}]

        if not isinstance(raw_tasks, (list, tuple)) or len(raw_tasks) > MAX_EPOCH_NODES:
            return invalid_batch("后续任务列表无效或超过队列上限")
        prefix = f"r{round_idx}_"
        explicit_ids: set[str] = set()
        id_map: dict[str, str] = {}
        for task in raw_tasks:
            if not isinstance(task, dict):
                return invalid_batch("后续计划包含无效的任务")
            if task.get("tool") in RELATIVE_MOTION_TOOLS and SafetyKernel.relative_motion_sequence(utterance) is not None:
                return invalid_batch("已规划过的相对移动序列不能在后续探索中再次执行")
            args = task.get("args")
            dependencies = task.get("depends_on")
            if (args is not None and not isinstance(args, dict)) or (
                dependencies is not None and not isinstance(dependencies, (list, tuple))
            ):
                return invalid_batch("后续计划包含无效的参数或依赖项")
            raw_id = str(task.get("id") or "").strip()
            if raw_id:
                node_id = raw_id if raw_id.startswith(prefix) else f"{prefix}{raw_id}"
                if node_id in explicit_ids:
                    return invalid_batch("后续计划包含重复的步骤标识")
                explicit_ids.add(node_id)
                id_map[raw_id] = node_id

        normalized: list[dict[str, Any]] = []
        used_ids = set(explicit_ids)
        for index, task in enumerate(raw_tasks, start=1):
            raw_id = str(task.get("id") or "").strip()
            if raw_id:
                node_id = id_map[raw_id]
            else:
                default_id = f"t{index}"
                node_id = f"{prefix}{default_id}"
                suffix = 2
                while node_id in used_ids:
                    node_id = f"{prefix}{default_id}_{suffix}"
                    suffix += 1
                id_map.setdefault(default_id, node_id)
            used_ids.add(node_id)
            normalized.append({**task, "id": node_id})

        for task in normalized:
            dependencies = [str(dep).strip() for dep in (task.get("depends_on") or ())]
            task["depends_on"] = list(dict.fromkeys(id_map.get(dep, dep) for dep in dependencies if dep))

        has_explicit_room = bool(re.search(
            r"(?:去|到|回|走去|导航去)\s*[\u4e00-\u9fa5A-Za-z0-9_]{1,6}?"
            r"(?:客厅|卧室|书房|厨房|阳台|卫生间|走廊|室|间|房|厅)",
            utterance,
        ))
        safe, rejected, _, blocked = SafetyKernel.filter_plan_nodes(
            utterance, normalized, rejected, iot_devs, allowed_tools=_allowed_tools_for_origin(origin), hw_snap=hw_snap,
            check_utterance_unsupported=False, known_rooms=[str(room.get("name") or "") for room in self.wg.list_rooms()],
            allow_react_explore=not has_explicit_room,
        )
        while blocked:
            kept = []
            for task in safe:
                if blocked.intersection(task["depends_on"]):
                    blocked.add(task["id"])
                    rejected.append({"subtask": task["title"], "reason": "前置依赖步骤被安全门拦截，已跳过后续动作"})
                else:
                    kept.append(task)
            if len(kept) == len(safe):
                break
            safe = kept

        wired: list[dict[str, Any]] = []
        for task in safe:
            wired.append(self.planner.auto_wire_task(task, wired))
        if find_dag_cycle_nodes(wired):
            return invalid_batch("后续计划包含循环依赖")
        return wired, rejected

    @staticmethod
    def _skip_missing_dependency(node: DAGNode, available_ids: Container[str]) -> bool:
        missing = next((dep for dep in node.depends_on if dep not in available_ids), None)
        if missing is None:
            return False
        node.status = "SKIPPED"
        node.error = f"upstream_missing_or_rejected:{missing}"
        node.ended_at = time.time()
        return True

    def _finalize_epoch_async(
        self,
        ep: int,
        nodes_copy: list[DAGNode],
        rejected_copy: list[dict[str, str]],
        terminal_receipts: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        if terminal_receipts is None:
            terminal_receipts = [node.to_dict() for node in nodes_copy]
        try:
            self._finalize_epoch_async_inner(ep, nodes_copy, rejected_copy, terminal_receipts)
        except Exception as exc:
            with self._state_lock:
                if self.epoch_id != ep:
                    return
                epoch_abort_check = self._epoch_abort_check
                session_meta = self._epoch_session_meta_locked()
            if self._settle_stale_session_epoch(ep, epoch_abort_check):
                return
            self.bb.add_trace("FINALIZE_ERR", f"⚠️ Epoch {ep} 收尾异常兜底: {exc}")
            try:
                fb_reply, _, _ = self.synthesizer.synthesize(nodes_copy, rejected_copy)
            except Exception:
                fb_reply = "好的，刚才的操作已处理完成。"
            with self._state_lock:
                rgen_now = self._epoch_reset_gen if self.epoch_id == ep else self._reset_gen
            if self._settle_stale_session_epoch(ep, epoch_abort_check):
                return
            if fb_reply and not self._is_stale(ep):
                self.bb.emit_proactive(
                    "FINAL_SUMMARY", fb_reply, priority="P1", epoch_id=ep,
                    expected_reset_gen=rgen_now, meta=session_meta,
                )
            with self._state_lock:
                if self._react_thinking_epoch == ep:
                    self._react_thinking_epoch = 0
                if self._finalizing_epoch == ep:
                    self._finalizing_epoch = 0
                if self.epoch_id == ep:
                    self._streaming_open = False
                self._signal_epoch_done_locked(
                    ep,
                    {"epoch_id": ep, "reply": fb_reply, "error": str(exc), "nodes": terminal_receipts, "rejected": rejected_copy},
                )
        finally:
            with self._state_lock:
                if self._finalizing_epoch == ep:
                    self._finalizing_epoch = 0

    def _finalize_epoch_async_inner(
        self,
        ep: int,
        nodes_copy: list[DAGNode],
        rejected_copy: list[dict[str, str]],
        terminal_receipts: list[dict[str, Any]],
    ) -> None:
        if self._is_stale(ep):
            return
        with self._state_lock:
            if self.epoch_id != ep:
                return
            cancelled = self._partial_cancel_pending
            epoch_abort_check = self._epoch_abort_check
        if self._settle_stale_session_epoch(ep, epoch_abort_check):
            return
        if cancelled is not None and cancelled[0] == ep:
            self._finalize_partial_cancel(ep, cancelled[1])
            return

        # --- Controlled Multi-Step Observe-Think-Act (ReAct) Closed Loop ---
        has_ask = any(n.tool == "suspend_goal_and_ask" for n in nodes_copy)
        with self._state_lock:
            if self.epoch_id != ep:
                return
            round_idx = self._epoch_react_round
            needs_obs = self._epoch_needs_observe
            utt_ep = self.epoch_utterance
            epoch_origin = self._epoch_origin
            epoch_speaker_id = self._current_epoch_speaker_id(ep)
            epoch_rgen_snap = self._epoch_reset_gen
            epoch_mem_rgen_snap = self._epoch_mem_reset_gen
            epoch_abort_check = self._epoch_abort_check
            session_meta = self._epoch_session_meta_locked()
            epoch_crole = self._epoch_caller_role
            epoch_cpid = self._epoch_caller_principal_id
            epoch_stok = self._epoch_stop_token
            epoch_pa_snap = dict(self._epoch_proactive_auth) if isinstance(self._epoch_proactive_auth, dict) else None
            # Record newly inspected rooms & compact observation snapshot for this round
            for n in nodes_copy:
                if n.tool in ("active_visual_inspect", "inspect_pet_here") and n.status == "DONE":
                    rm = str((n.result or {}).get("room") or n.args.get("room_name") or "").strip()
                    if rm and rm != "客厅白墙" and rm not in self._epoch_visited_rooms:
                        self._epoch_visited_rooms.append(rm)
            cur_round_nodes = [
                {
                    "id": n.id,
                    "tool": n.tool,
                    "args": n.args,
                    "status": n.status,
                    "error": n.error,
                    "result": {
                        k: v
                        for k, v in (n.result or {}).items()
                        if k in ("ok", "room", "target_found", "searched_target", "pet_detected", "auto_lit_room", "power", "display_name", "camera_vlm_observation")
                    },
                }
                for n in nodes_copy[-6:]
            ]
            self._epoch_round_history.append({"round": round_idx, "nodes": cur_round_nodes})
            obs_hist = list(self._epoch_round_history)
            visited_copy = list(self._epoch_visited_rooms)

        if self._settle_stale_session_epoch(ep, epoch_abort_check):
            return

        def continuation_aborted() -> bool:
            return (
                self._stop_flag or self._resetting or self.epoch_id != ep
                or self._is_abort_triggered(epoch_abort_check)
            )

        # Auto-trigger observation review if a visual search came up negative while unvisited rooms exist
        neg_visual_search = any(
            n.tool in ("active_visual_inspect", "inspect_pet_here")
            and n.status == "DONE"
            and (
                (n.result or {}).get("target_found") is False
                or (
                    n.tool == "inspect_pet_here"
                    and (n.result or {}).get("pet_detected") is False
                    and bool(re.search(r"(找|在哪|哪儿)", utt_ep))
                )
            )
            for n in nodes_copy[-4:]
        )

        if (not has_ask) and (needs_obs or neg_visual_search) and round_idx < MAX_REACT_ROUNDS and not self._is_stale(ep):
            with self._state_lock:
                if self.epoch_id == ep:
                    self._react_thinking_epoch = ep
                else:
                    return
            # Hold _react_thinking_epoch continuously until round k+1 nodes are inserted or we exit ReAct!
            try:
                self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot())
                hw_snap = self.hw_bb.snapshot()
                iot_devs = self.hal.list_iot_devices()
                next_dec = self.planner.plan_react_next_step(
                    utterance=utt_ep,
                    round_idx=round_idx + 1,
                    max_rounds=MAX_REACT_ROUNDS,
                    round_observations=obs_hist,
                    visited_rooms=visited_copy,
                    hw_snap=hw_snap,
                    iot_devs=iot_devs,
                    should_abort=continuation_aborted,
                )
            except Exception as exc:
                self.bb.add_trace("REACT_ERR", f"⚠️ ReAct 闭环异常回退收尾: {exc}")
                next_dec = {"action": "DONE", "thought": f"error:{exc}", "say": "", "tasks": [], "rejected": [], "question": ""}

            if self._settle_stale_session_epoch(ep, epoch_abort_check):
                return
            if self._is_stale(ep):
                with self._state_lock:
                    if self._react_thinking_epoch == ep:
                        self._react_thinking_epoch = 0
                return
            act = str(next_dec.get("action") or "DONE").upper()
            self.bb.add_trace("REACT_LOOP", f"🧠 [ep={ep} r={round_idx+1}] action={act} | {next_dec.get('thought','')}")
            if act == "CONTINUE" and next_dec.get("tasks"):
                batch, next_rej = self._prepare_react_tasks(
                    next_dec, utt_ep, round_idx + 1, hw_snap, iot_devs, origin=epoch_origin,
                )
                if epoch_origin == "proactive_act" and batch:
                    cur_rm_pa = str((hw_snap.get("mobility") or {}).get("pose", {}).get("known_room") or "")
                    pa_ok, pa_rsn = PlanCompiler.check_proactive_act_authorization(
                        batch,
                        self.wg,
                        iot_devs,
                        room_name=str((epoch_pa_snap or {}).get("room_name") or cur_rm_pa),
                        speaker_person_id=str((epoch_pa_snap or {}).get("speaker_person_id") or epoch_speaker_id),
                        owner_principal_id=str((epoch_pa_snap or {}).get("owner_principal_id") or epoch_cpid or ""),
                        now_ts=time.time(),
                        context={**((epoch_pa_snap or {}).get("context") or {}), "hw_snap": hw_snap},
                    )
                    if not pa_ok:
                        next_rej.append({"subtask": "主动ReAct后续动作", "reason": f"未获自主执行授权，拒绝主动升级操作（{pa_rsn}）"})
                        batch = None
                if batch and not self._is_stale(ep):
                    if self._settle_stale_session_epoch(ep, epoch_abort_check):
                        return
                    inserted = False
                    with self._state_lock:
                        if self.epoch_id != ep:
                            if self._react_thinking_epoch == ep:
                                self._react_thinking_epoch = 0
                            return
                        batch_ids = {task["id"] for task in batch}
                        if batch_ids.intersection(self.nodes):
                            next_rej.append({"subtask": "后续探索", "reason": "后续计划的步骤标识与现有任务重复"})
                        else:
                            available_ids = self.nodes.keys() | batch_ids
                            staged = []
                            for idx_n, task in enumerate(batch):
                                node = self._make_dag_node(
                                    task, idx_n, ep, utterance=utt_ep,
                                    chassis_stop_token=epoch_stok, reset_generation=epoch_rgen_snap,
                                    caller_role=epoch_crole, caller_principal_id=epoch_cpid,
                                    proactive_auth=epoch_pa_snap, origin_proactive=(epoch_origin == "proactive_act"),
                                    mem_reset_generation=epoch_mem_rgen_snap,
                                    origin_session_id=str(session_meta["target_session_id"] or ""),
                                    register_runtime=False,
                                )
                                self._skip_missing_dependency(node, available_ids)
                                staged.append(node)
                            if self._reserve_epoch_capacity_locked(batch):
                                self._epoch_react_round = round_idx + 1
                                self._epoch_summarized = 0
                                for node in staged:
                                    self._register_node_runtime(ep, node.id, abort_check=epoch_abort_check)
                                    self.nodes[node.id] = node
                                    self.node_order.append(node.id)
                                self._fail_cycle_nodes_locked()
                                inserted = True
                            else:
                                next_rej.append({"subtask": "后续探索", "reason": "任务队列已满"})
                        if next_rej:
                            self.epoch_rejected.extend(next_rej)
                            rejected_copy = list(self.epoch_rejected)
                        if self._react_thinking_epoch == ep:
                            self._react_thinking_epoch = 0
                    if inserted:
                        say = _sanitize_spoken_ack(str(next_dec.get("say") or ""))
                        if say and not self._is_stale(ep) and not self._is_abort_triggered(epoch_abort_check):
                            self.bb.emit_proactive(
                                "ACK", say, priority="P1", epoch_id=ep,
                                meta={**session_meta, "react_round": round_idx + 1}, expected_reset_gen=epoch_rgen_snap,
                            )
                        return
                elif next_rej:
                    with self._state_lock:
                        if self.epoch_id == ep:
                            self.epoch_rejected.extend(next_rej)
                            rejected_copy = list(self.epoch_rejected)
            elif act == "ASK" and next_dec.get("question"):
                if self._settle_stale_session_epoch(ep, epoch_abort_check):
                    return
                q = str(next_dec["question"]).strip()
                keep_a_ask = self.cleanup.get_keep_alive()
                self.cleanup.release_unused(
                    keep_a_ask,
                    reason="react_ask",
                    max_epoch=ep,
                    fence_epoch=ep,
                    is_stale=lambda: self._is_stale(ep),
                )
                if self._settle_stale_session_epoch(ep, epoch_abort_check):
                    return
                def can_publish_question() -> bool:
                    return (
                        not self._stop_flag and not self._resetting and self.epoch_id == ep
                        and not self._is_abort_triggered(epoch_abort_check)
                    )

                goal = self.bb.push_goal(
                    utt_ep, "", "", status="SUSPENDED", missing_slot="other",
                    caller_role=epoch_crole, caller_principal_id=epoch_cpid,
                    expected_reset_gen=epoch_rgen_snap, can_publish=can_publish_question,
                )
                question_published = False
                if goal is not None:
                    published = self.bb.emit_proactive(
                        "FINAL_SUMMARY", q, priority="P1", epoch_id=ep,
                        meta=session_meta, expected_reset_gen=epoch_rgen_snap,
                        authorization_check=can_publish_question,
                    )
                    question_published = bool(published.seq)
                if not question_published and self._settle_stale_session_epoch(ep, epoch_abort_check):
                    return
                with self._state_lock:
                    if self._react_thinking_epoch == ep:
                        self._react_thinking_epoch = 0
                    if self._finalizing_epoch == ep:
                        self._finalizing_epoch = 0
                    if self.epoch_id == ep:
                        summary = {"epoch_id": ep, "nodes": terminal_receipts, "rejected": rejected_copy}
                        if question_published:
                            summary["reply"] = q
                        else:
                            summary.update(cancelled=True, dropped="clarification_not_published")
                        self._signal_epoch_done_locked(ep, summary)
                return

            with self._state_lock:
                if self._react_thinking_epoch == ep:
                    self._react_thinking_epoch = 0

        self._sweep_temp_lights(exact_ep=ep)
        keep_alive = self.cleanup.get_keep_alive()
        cleaned = self.cleanup.release_unused(
            keep_alive,
            reason="dag_finished",
            max_epoch=ep,
            fence_epoch=ep,
            is_stale=lambda: self._is_stale(ep),
        )
        if self._is_stale(ep):
            return

        if not has_ask:
            goal_nodes = [
                node for node in nodes_copy
                if node.origin == "user" and not node.origin_proactive
                and node.tool != "teach_room_here" and not is_presentation_status(node.tool, node.args)
                and node.status == "DONE" and node.result.get("ok")
            ]
            if goal_nodes:
                receipt_checks = [self._node_abort_check(ep, node.id) for node in goal_nodes]

                def clarification_is_current() -> bool:
                    return (
                        self.epoch_id == ep and self._reset_gen == epoch_rgen_snap
                        and not self._resetting and not self._stop_flag
                        and not self._is_abort_triggered(epoch_abort_check)
                        and not any(self._is_abort_triggered(check) for check in receipt_checks)
                    )

                self.bb.complete_goals_matching(
                    utt_ep, goal_nodes, caller_role=epoch_crole, caller_principal_id=epoch_cpid,
                    expected_reset_gen=epoch_rgen_snap, can_publish=clarification_is_current,
                )

        # Purge expired frames safely outside _state_lock
        self.bb.purge_expired_frames()

        # For multi-round exploration, avoid repeating earlier rooms' negative sightings if a later round found the target!
        synth_nodes = nodes_copy
        if round_idx > 1:
            found_nodes = [
                n for n in nodes_copy
                if n.tool in ("active_visual_inspect", "inspect_pet_here")
                and n.status == "DONE"
                and ((n.result or {}).get("target_found") is True or (n.result or {}).get("pet_detected") is True)
            ]
            if found_nodes:
                synth_nodes = [
                    n for n in nodes_copy
                    if n.tool not in ("navigate_to_room", "active_visual_inspect", "inspect_pet_here")
                    or n in found_nodes
                ]

        with self._state_lock:
            if self.epoch_id != ep:
                return
            suppress_arbiter = self._epoch_suppress_resume_arbiter
            resumed_from_id = self._epoch_resumed_from_frame_id
            ep_sess_id_snap = str(self._epoch_session_id or "")
            ep_sess_gen_snap = self._epoch_session_reset_gen

        hw_live = self.hal.get_hardware_snapshot().to_dict()
        self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot())
        iot_live = self.hal.list_iot_devices()

        # Select top viable SUSPENDED frame; if top frame is DROPped by Layer 1A or Layer 1B, keep scanning down the stack!
        ep_owner = self.get_epoch_owner(ep)
        ep_role = self.get_epoch_role(ep)
        ep_is_admin = str(ep_role or "user").strip().lower() == "admin"
        cand_frame: Optional[TaskFrame] = None
        summary_text = ""
        evidence: list[dict[str, Any]] = []
        meta: dict[str, Any] = {}
        rdec = ResumeDecision(decision="NONE")
        if (not has_ask) and (not suppress_arbiter):
            suspended_cands = [
                f for f in reversed(self.bb.iter_active_task_frames())
                if f.status == "SUSPENDED"
                and f.frame_id != resumed_from_id
                and (ep_is_admin or self._caller_owns_frame(ep_role, ep_owner, f))
            ]
            for cf in suspended_cands:
                if self._is_stale(ep):
                    return
                forced_c, _, grsn_c = self.synthesizer.evaluate_resume_hard_guard(cf, hw_live, iot_live, synth_nodes)
                if forced_c == "DROP":
                    self.bb.mark_frame_status(cf.frame_id, "DROPPED", drop_reason=grsn_c)
                    self.bb.add_trace("RESUME_ARBITER:DROP", f"🧠 硬护栏清理失效帧 {cf.frame_id}: {grsn_c}")
                    rdec = ResumeDecision(decision="DROP", reason=grsn_c, hard_capped=True, frame_id=cf.frame_id, source="hard_guard")
                    continue
                contra_c, crsn_c = self.synthesizer._is_semantically_contradicted(cf, utt_ep, synth_nodes, iot_live)
                if contra_c:
                    self.bb.mark_frame_status(cf.frame_id, "DROPPED", drop_reason=crsn_c)
                    self.bb.add_trace("RESUME_ARBITER:DROP", f"🧠 语义矛盾速筛清理帧 {cf.frame_id}: {crsn_c}")
                    rdec = ResumeDecision(decision="DROP", reason=crsn_c, hard_capped=False, frame_id=cf.frame_id, source="fast_contradiction")
                    continue
                cand_frame = cf
                break

        if cand_frame is not None:
            summary_text, evidence, meta, rdec = self.synthesizer.synthesize_with_resume(
                synth_nodes,
                rejected_copy,
                cleaned=cleaned,
                suspended_frame=cand_frame,
                hw_snap=hw_live,
                iot_devs=iot_live,
                interrupt_utterance=utt_ep,
                should_abort=continuation_aborted,
            )
        else:
            summary_text, evidence, meta = self.synthesizer.synthesize(synth_nodes, rejected_copy, cleaned=cleaned)

        if self._is_stale(ep) or self._settle_stale_session_epoch(ep, epoch_abort_check):
            return

        rdec_dict = rdec.to_dict()
        if cand_frame is not None and rdec.decision != "NONE":
            _cf_ck = cand_frame.checkpoints if isinstance(cand_frame.checkpoints, dict) else {}
            _cf_ca = _cf_ck.get("_caller") if isinstance(_cf_ck.get("_caller"), dict) else {}
            rdec_dict["owner_principal_id"] = str(_cf_ca.get("principal_id") or "")
            rdec_dict["owner_role"] = str(_cf_ca.get("role") or "user")
        elif not rdec_dict.get("owner_principal_id") and rdec.decision != "NONE":
            rdec_dict["owner_principal_id"] = str(ep_owner or "")
            rdec_dict["owner_role"] = str(ep_role or "user")
        if cand_frame is not None and rdec.decision not in ("NONE", "AUTO_RESUME"):
            self.bb.add_trace(
                f"RESUME_ARBITER:{rdec.decision}",
                f"🧠 恢复仲裁={rdec.decision} (frame={cand_frame.frame_id}, src={rdec.source}, cap={rdec.hard_capped}): {rdec.reason}",
            )
            if rdec.decision == "DROP":
                self.bb.mark_frame_status(cand_frame.frame_id, "DROPPED", drop_reason=rdec.reason)
            elif rdec.decision == "ASK_TO_RESUME":
                self.bb.transition_frame_status(
                    cand_frame.frame_id,
                    ("SUSPENDED",),
                    "AWAITING_CONFIRM",
                    inc_asked=True,
                )
            elif rdec.decision == "HOLD":
                pass

        # Stack-wide sweep: drop lower-stack frames invalidated by TTL/postcondition/visual-found OR semantic contradiction
        if not suppress_arbiter and not self._is_stale(ep):
            exclude_id = cand_frame.frame_id if (cand_frame is not None and rdec.decision in ("AUTO_RESUME", "ASK_TO_RESUME", "HOLD")) else ""
            for lf in self.bb.iter_active_task_frames():
                if self._is_stale(ep):
                    return
                if lf.frame_id == exclude_id or lf.frame_id == resumed_from_id:
                    continue
                if (not ep_is_admin) and (not self._caller_owns_frame(ep_role, ep_owner, lf)):
                    continue
                forced_l, _, grsn_l = self.synthesizer.evaluate_resume_hard_guard(lf, hw_live, iot_live, synth_nodes)
                # Do not drop DORMANT frames solely because asked_count >= 1; DO drop expired/postcondition-satisfied ones!
                if forced_l == "DROP" and "避免重复追问" not in grsn_l:
                    self.bb.mark_frame_status(lf.frame_id, "DROPPED", drop_reason=grsn_l)
                    self.bb.add_trace("RESUME_SWEEP_DROP", f"🧹 全栈清扫下层失效帧 {lf.frame_id}: {grsn_l}")
                    continue
                contra_l, crsn_l = self.synthesizer._is_semantically_contradicted(lf, utt_ep, synth_nodes, iot_live)
                if contra_l:
                    self.bb.mark_frame_status(lf.frame_id, "DROPPED", drop_reason=crsn_l)
                    self.bb.add_trace("RESUME_SWEEP_DROP", f"🧹 全栈清扫下层矛盾帧 {lf.frame_id}「{lf.original_utterance}」: {crsn_l}")

        if self._is_stale(ep):
            return
        # Clear stale PAUSED badge once no SUSPENDED/AWAITING_CONFIRM frame remains on the stack
        if self.bb.get_task_state() == "PAUSED":
            still_paused = any(
                f.status in ("SUSPENDED", "AWAITING_CONFIRM")
                for f in self.bb.iter_active_task_frames()
            )
            if not still_paused:
                self.bb.set_task_state("IDLE", "")
        will_auto_resume = bool(cand_frame is not None and rdec.decision == "AUTO_RESUME" and not self._is_stale(ep))
        payload = {
            "epoch_id": ep,
            "reply": summary_text,
            "evidence": evidence,
            "rejected": rejected_copy,
            "cleaned": cleaned,
            "resume_decision": rdec_dict,
            "meta": {
                **meta,
                "react_rounds": round_idx,
                "visited_rooms": visited_copy,
                "resumed_from_frame_id": resumed_from_id,
                "resume_decision": rdec_dict,
            },
            "nodes": terminal_receipts,
        }
        ev_meta: dict[str, Any] = {
            **session_meta,
            "cleaned": cleaned,
            "rejected": rejected_copy,
            "react_rounds": round_idx,
            "resume_decision": rdec_dict,
        }
        prio = "P1"
        if summary_text:
            prio = "P1" if will_auto_resume else (
                "P3" if len(nodes_copy) > 1 or any(TOOL_REGISTRY.get(n.tool, None) and TOOL_REGISTRY[n.tool].tier == 2 for n in nodes_copy) else "P1"
            )

        def publish_summary_locked() -> None:
            if rdec_dict["decision"] != "NONE":
                self._last_resume_decision = rdec_dict
            if will_auto_resume and cand_frame is not None:
                decision = rdec_dict["decision"]
                self.bb.add_trace(
                    f"RESUME_ARBITER:{decision}",
                    f"🧠 恢复仲裁={decision} (frame={cand_frame.frame_id}): {rdec_dict['reason']}",
                )
            if summary_text:
                self.bb.emit_proactive(
                    kind="FINAL_SUMMARY",
                    text=summary_text,
                    priority=prio,
                    epoch_id=ep,
                    meta=ev_meta,
                    expected_reset_gen=epoch_rgen_snap,
                )
            self._signal_epoch_done_locked(ep, payload)

        if self._settle_stale_session_epoch(ep, epoch_abort_check):
            return
        if will_auto_resume and cand_frame is not None:
            with self._state_lock:
                if self.epoch_id != ep:
                    return
                self._streaming_open = True
                ev_meta["valid_through_epoch"] = ep + 1
            try:
                resumed = self._execute_resume_frame(
                    cand_frame, trigger_utterance="auto_resume", auto=True, expected_epoch=ep,
                    expected_reset_gen=epoch_rgen_snap, caller_role=ep_role, caller_principal_id=ep_owner,
                    session_id=ep_sess_id_snap, origin_session_reset_gen=ep_sess_gen_snap,
                    abort_check=epoch_abort_check, on_admitted=publish_summary_locked, stop_token=epoch_stok,
                )
            finally:
                with self._state_lock:
                    if self.epoch_id == ep:
                        self._streaming_open = False
            if resumed.get("ok") or self._is_stale(ep) or self._settle_stale_session_epoch(ep, epoch_abort_check):
                return
            hold = ResumeDecision(
                decision="HOLD", reason=str(resumed.get("error") or resumed.get("dropped") or "resume_not_admitted"),
                hard_capped=True, frame_id=cand_frame.frame_id, source="hard_guard",
            )
            rdec_dict = {**rdec_dict, **hold.to_dict()}
            summary_text, evidence, meta = self.synthesizer.synthesize(synth_nodes, rejected_copy, cleaned=cleaned)
            payload.update(
                reply=summary_text, evidence=evidence, resume_decision=rdec_dict,
                meta={**payload["meta"], **meta, "resume_decision": rdec_dict},
            )
            ev_meta.pop("valid_through_epoch", None)
            ev_meta["resume_decision"] = rdec_dict
            with self._state_lock:
                if self.epoch_id != ep:
                    return
                publish_summary_locked()
            return

        with self._state_lock:
            if self.epoch_id != ep:
                return
            publish_summary_locked()

        # Notify independent AsyncProactiveAgent post-action hook (non-blocking, anti-recursion guarded!)
        if self._on_task_completed is not None and not has_ask and not self._is_stale(ep) and not self._is_abort_triggered(epoch_abort_check):
            done_tools = [
                n.tool for n in nodes_copy
                if n.status == "DONE" and not str(n.id).startswith("pa_") and not is_presentation_status(n.tool, n.args)
            ]
            if done_tools:
                try:
                    cur_room = str((self.hw_bb.snapshot().get("mobility") or {}).get("pose", {}).get("known_room") or "")
                    self._on_task_completed(
                        {
                            "epoch_id": ep,
                            "reset_generation": epoch_rgen_snap,
                            "utterance": utt_ep,
                            "tools_used": done_tools,
                            "summary_text": summary_text or "",
                            "speaker_person_id": self._current_epoch_speaker_id(ep),
                            "room_name": cur_room,
                            "origin": epoch_origin,
                            "caller_role": epoch_crole,
                            "caller_principal_id": epoch_cpid,
                            "origin_session_id": ep_sess_id_snap,
                            "origin_session_reset_gen": ep_sess_gen_snap,
                        }
                    )
                except Exception as exc:
                    self.bb.add_trace("PROACTIVE_HOOK_WARN", f"⚠️ post-action 回调异常: {exc}")

    def _shares_epoch_context_locked(self, role: str, principal_id: str) -> bool:
        return (
            str(role or "user").strip().lower() == self._epoch_caller_role.strip().lower()
            and str(principal_id or "").strip() == self._epoch_caller_principal_id.strip()
        )

    def _node_shares_epoch_context_locked(self, node: DAGNode) -> bool:
        if not node.caller_principal_id and not node.origin_proactive and node.caller_role == "user":
            return True  # Internal or legacy nodes without a recorded principal inherit the epoch.
        return self._shares_epoch_context_locked(node.caller_role, node.caller_principal_id)

    def _check_finalize_epoch(self) -> None:
        with self._state_lock:
            ep = self.epoch_id
            if (
                ep == 0
                or self._resetting
                or (self._streaming_open and self._streaming_open_epoch == ep)
                or self._epoch_summarized == ep
                or self._finalizing_epoch == ep
                or self._hold_launch_epoch == ep
            ):
                return
            if any(n.status in ("PENDING", "RUNNING") or n.worker_active for n in self.nodes.values()):
                return
            if self._retiring_session_epoch == ep:
                self._finalizing_epoch = ep
                try:
                    self._spawn_tracked_thread(
                        self._finalize_retired_session,
                        args=(ep, self._epoch_caller_role, self._epoch_caller_principal_id, self._epoch_session_id),
                        name=f"retire-session-ep{ep}",
                    )
                except RuntimeError:
                    self._finalizing_epoch = 0
                    raise
                return
            if not self.nodes and not self.epoch_rejected:
                return
            terminal_nodes = [self.nodes[nid] for nid in self.node_order if nid in self.nodes]
            terminal_receipts = [node.to_dict() for node in terminal_nodes]
            nodes_copy = [copy.deepcopy(node) for node in terminal_nodes if self._node_shares_epoch_context_locked(node)]
            rejected_copy = list(self.epoch_rejected)
            has_ask_now = any(n.tool == "suspend_goal_and_ask" for n in nodes_copy)
            neg_vis_now = any(
                n.tool in ("active_visual_inspect", "inspect_pet_here")
                and n.status == "DONE"
                and (
                    (n.result or {}).get("target_found") is False
                    or (
                        n.tool == "inspect_pet_here"
                        and (n.result or {}).get("pet_detected") is False
                        and bool(re.search(r"(找|在哪|哪儿)", self.epoch_utterance))
                    )
                )
                for n in nodes_copy[-4:]
            )
            finishing_cancel = self._partial_cancel_pending is not None and self._partial_cancel_pending[0] == ep
            previous_react_epoch = self._react_thinking_epoch
            previous_summary_epoch = self._epoch_summarized
            if not finishing_cancel and (not has_ask_now) and (self._epoch_needs_observe or neg_vis_now) and self._epoch_react_round < MAX_REACT_ROUNDS:
                # Hold _react_thinking_epoch atomically BEFORE releasing _state_lock so async proactive cannot preempt!
                self._react_thinking_epoch = ep
            self._epoch_summarized = ep
            self._finalizing_epoch = ep
            try:
                self._spawn_tracked_thread(
                    self._finalize_epoch_async,
                    args=(ep, nodes_copy, rejected_copy, terminal_receipts),
                    name=f"finalize-ep{ep}",
                )
            except RuntimeError:
                self._epoch_summarized = previous_summary_epoch
                self._react_thinking_epoch = previous_react_epoch
                self._finalizing_epoch = 0
                raise

    def _scheduler_loop(self) -> None:
        while not self._stop_flag and not self._stop_event.is_set():
            try:
                to_launch: list[DAGNode] = []
                terminal_to_notify: list[DAGNode] = []
                with self._state_lock:
                    self._fail_cycle_nodes_locked()
                    _cf_list = getattr(self, "_cycle_failed_pending_notify", None)
                    if _cf_list:
                        terminal_to_notify.extend(_cf_list)
                        _cf_list.clear()
                    for nid in self.node_order:
                        n = self.nodes.get(nid)
                        if not n or n.status != "PENDING":
                            continue
                        stream_open_n = bool(self._streaming_open and self._streaming_open_epoch == n.epoch_id)
                        if not stream_open_n and self._skip_missing_dependency(n, self.nodes):
                            terminal_to_notify.append(n)
                            continue
                        dep_states = [self.nodes[d].status for d in n.depends_on if d in self.nodes]
                        if any(s in ("FAILED", "CANCELLED", "SKIPPED") for s in dep_states):
                            n.status = "SKIPPED"
                            n.error = "upstream_not_completed"
                            n.ended_at = time.time()
                            terminal_to_notify.append(n)

                    busy_res: list[str] = []
                    busy_requires_idle = False
                    for n in self.nodes.values():
                        if n.status == "RUNNING" or n.worker_active:
                            busy_res.extend(n.resources)
                            sp = get_action_tool_spec(n.tool, n.args)
                            if sp and sp.requires_chassis_idle:
                                busy_requires_idle = True

                    for nid in self.node_order:
                        n = self.nodes.get(nid)
                        if not n or n.status != "PENDING":
                            continue
                        # Hold launching nodes that might conflict with prior leases until full-plan lease handoff runs
                        if self._hold_launch_epoch == n.epoch_id and any(
                            r in ("chassis", "motion_domain", "head", "projector", "media", "fitness") for r in n.resources
                        ):
                            continue
                        if not all((d in self.nodes and self.nodes[d].status == "DONE") for d in n.depends_on):
                            continue
                        # Enforce requires_chassis_idle mutual exclusion against active chassis/motion_domain nodes!
                        sp_n = get_action_tool_spec(n.tool, n.args)
                        n_req_idle = bool(sp_n and sp_n.requires_chassis_idle)
                        n_uses_chassis = ("chassis" in n.resources or "motion_domain" in n.resources)
                        if n_req_idle and ("chassis" in busy_res or "motion_domain" in busy_res):
                            continue
                        if n_uses_chassis and busy_requires_idle:
                            continue
                        if not resources_conflict(n.resources, busy_res):
                            n.status = "RUNNING"
                            n.worker_active = True
                            n.started_at = time.time()
                            busy_res.extend(n.resources)
                            if n_req_idle:
                                busy_requires_idle = True
                            to_launch.append(n)

                for _tn in terminal_to_notify:
                    self._notify_pa_node_terminal(_tn)

                for node in to_launch:
                    self.bb.add_trace("DAG_LAUNCH", f"🚀 [ep={node.epoch_id}] 启动 {node.id}({node.tool}) res={node.resources}")
                    try:
                        self._spawn_tracked_thread(self._worker_run_node, args=(node,), name=f"dag-{node.id}")
                    except RuntimeError:
                        with self._state_lock:
                            node.worker_active = False
                            if node.status == "RUNNING":
                                node.status = "FAILED"
                                node.ended_at = time.time()
                                node.error = "worker_start_failed"
                                node.result = {"ok": False, "error": node.error}
                        self._notify_pa_node_terminal(node)

                self._check_finalize_epoch()
            except Exception as exc:
                try:
                    self.bb.add_trace("SCHED_ERR", f"⚠️ 调度器异常自愈: {exc}")
                except Exception:
                    pass
            self._stop_event.wait(0.04)

    # --- TaskFrame Freeze / Pause / Drift-Repair / Resume Helpers ---
    def _freeze_current_epoch_to_frame_locked(
        self,
        pause_reason: str,
        resume_hint: str = "",
        include_persistent_media: bool = False,
        include_persistent_follow: bool = False,
        only_node_ids: Optional[set[str]] = None,
    ) -> Optional[TaskFrame]:
        """Snapshot current active DAG (or persistent media/follow session) into a resumable TaskFrame.

        Caller holds `self._state_lock`.
        """
        hw_snap = self.hal.get_hardware_snapshot()
        mob = hw_snap.mobility or {}
        act = hw_snap.actuators or {}
        pose = mob.get("pose") or {}
        cur_room = str(pose.get("known_room") or "")
        iot_devs = self.hal.list_iot_devices()
        origin_iot = {str(d.get("did")): str(d.get("power", "")) for d in iot_devs}
        now_t = time.time()

        all_nodes = [
            node
            for nid in self.node_order
            if (node := self.nodes.get(nid)) is not None
            and not node.origin_proactive
            and self._node_shares_epoch_context_locked(node)
            and (only_node_ids is None or nid in only_node_ids or node.status == "DONE")
        ]
        has_unfinished = any(node.status in ("PENDING", "RUNNING") for node in all_nodes)
        in_react_think = bool(
            only_node_ids is None
            and self._react_thinking_epoch == self.epoch_id
            and self.epoch_id > 0
            and (self._epoch_needs_observe or bool(self._epoch_visited_rooms))
        )
        if (has_unfinished or in_react_think) and self.node_order:
            snap_nodes: list[dict[str, Any]] = []
            checkpoints: dict[str, Any] = {}
            for n in all_nodes:
                nd = n.to_dict()
                nd["args"] = dict(n.args)
                if n.status in ("PENDING", "RUNNING"):
                    if only_node_ids is not None and n.id not in only_node_ids:
                        continue
                    # P0-N03: Never mark an already-dispatched/committed relative motion as PAUSED to replay!
                    if n.tool in ("move_delta", "rotate_deg") and (n.status == "RUNNING" or n.hal_dispatched or (n.action_id and self.hal.is_action_committed(n.action_id))):
                        nd["status"] = "DONE" if (n.action_id and self.hal.is_action_committed(n.action_id)) else "SKIPPED"
                        nd["error"] = "paused_relative_move_non_replayable"
                        checkpoints["relative_motion_skipped"] = n.tool
                    else:
                        nd["status"] = "PAUSED"
                    if n.tool == "fitness_counter":
                        target_cnt = safe_int(n.args.get("target_count"), 5, lo=1, hi=50)
                        edit = n.latest_fitness_edit()
                        if edit is not None:
                            # The pause snapshots an admitted edit before advancing the original epoch.
                            target_cnt = edit.target
                        elif n.fitness_start_edit is not None and n.fitness_start_edit[0] > n.last_edit_seq:
                            target_cnt = n.fitness_start_edit[1]
                        nd["args"]["target_count"] = target_cnt
                        ex_n = str(n.args.get("exercise") or "push_up")
                        # The HAL may still show a previous set. Bound progress to this node's seed
                        # until the stop or fault receipt supplies a count for its run.
                        start_cnt = safe_int(n.args.get("start_count"), 0, lo=0, hi=target_cnt)
                        nd["args"]["start_count"] = start_cnt
                        if n.status == "RUNNING" or "fitness" not in checkpoints:
                            checkpoints["fitness"] = {
                                "node_id": n.id,
                                "exercise": ex_n,
                                "run_id": n.fitness_run_id,
                                "done_count": start_cnt,
                                "target_count": target_cnt,
                                "demo_video": safe_bool(n.args.get("demo_video"), False),
                            }
                snap_nodes.append(nd)
            if any(n["status"] == "PAUSED" and n["tool"] in ("move_delta", "rotate_deg") for n in snap_nodes):
                if relative_pose := self.synthesizer.relative_motion_pose(pose):
                    checkpoints["relative_motion_pose"] = relative_pose
            if self._epoch_visited_rooms:
                checkpoints["visited_rooms"] = list(self._epoch_visited_rooms)
            if self._epoch_round_history:
                checkpoints["round_history"] = list(self._epoch_round_history)
            if self._epoch_needs_observe or in_react_think:
                checkpoints["needs_observe"] = True
            if in_react_think and not has_unfinished:
                checkpoints["pending_react"] = True
            checkpoints["react_round"] = int(self._epoch_react_round)
            checkpoints["_caller"] = {
                "role": self._epoch_caller_role or "user",
                "principal_id": self._epoch_caller_principal_id or "",
            }
            required = self._infer_needed_leases(all_nodes)
            owned_instances = self._lease_instances_for_owner(self._epoch_caller_role, self._epoch_caller_principal_id)
            keep_al = sorted(self.cleanup.get_keep_alive() & owned_instances.keys())
            checkpoints["_lease_instances"] = {
                name: instance for name, instance in owned_instances.items()
                if name in required or name in keep_al
            }
            if snap_nodes or in_react_think:
                return TaskFrame(
                frame_id=f"tf_{uuid.uuid4().hex[:8]}",
                original_utterance=self.epoch_utterance or "未完成任务",
                pause_reason=pause_reason,
                status="SUSPENDED",
                created_at=now_t,
                paused_at=now_t,
                nodes=snap_nodes,
                checkpoints=checkpoints,
                required_leases=sorted(required),
                keep_alive=keep_al,
                    origin_room=cur_room,
                    origin_iot=origin_iot,
                    resume_hint=resume_hint,
                )

        active_leases = set(self.cleanup.snapshot()["active_leases"])
        # Persistent active FOLLOW session (held via `following` keep_alive lease)
        if include_persistent_follow and (
            "following" in active_leases or mob.get("motion_mode") == "FOLLOW"
        ):
            frame_role, frame_owner = self.cleanup.get_lease_owner("following") or (
                self._epoch_caller_role or "user", self._epoch_caller_principal_id or "",
            )
            spd = safe_float(mob.get("follow_speed_mps"), 0.75, lo=0.2, hi=1.2)
            follow_node = {
                "id": "resume_follow",
                "tool": "start_follow_user",
                "title": "继续跟随用户",
                "args": {"speed_mps": spd},
                "depends_on": [],
                "resources": resolve_node_resources("start_follow_user", {"speed_mps": spd}),
                "epoch_id": self.epoch_id,
                "status": "PAUSED",
                "started_at": 0.0,
                "ended_at": 0.0,
                "result": {},
                "error": "",
            }
            return TaskFrame(
                frame_id=f"tf_{uuid.uuid4().hex[:8]}",
                original_utterance="跟着我走",
                pause_reason=pause_reason,
                status="SUSPENDED",
                created_at=now_t,
                paused_at=now_t,
                nodes=[follow_node],
                checkpoints={
                    "follow": {"speed_mps": spd},
                    "_caller": {"role": frame_role, "principal_id": frame_owner},
                    "_lease_instances": {
                        name: instance for name, instance in self._lease_instances_for_owner(frame_role, frame_owner).items()
                        if name == "following"
                    },
                },
                required_leases=["following"],
                keep_alive=["following"],
                origin_room=cur_room,
                origin_iot=origin_iot,
                resume_hint=resume_hint,
            )

        # Persistent active movie/projection session (DAG already DONE, held via keep_alive leases)
        if include_persistent_media and (
            "media_playing" in active_leases or act.get("media_state") in ("playing", "paused")
        ) and act.get("projector_power") == "on":
            frame_role, frame_owner = (
                self.cleanup.get_lease_owner("media_playing")
                or self.cleanup.get_lease_owner("projector_on")
                or (self._epoch_caller_role or "user", self._epoch_caller_principal_id or "")
            )
            title_owner = str(act.get("_media_title_owner") or "")
            title = str(act.get("media_title") or "") if self._caller_owns_principal(frame_role, frame_owner, title_owner) else ""
            media_args = {"action": "resume", **({"title": title} if title else {})}
            proj_mode = str(act.get("projector_mode") or "movie")
            proj_room = cur_room or "客厅白墙"
            media_node = {
                "id": "resume_media",
                "tool": "media_player",
                "title": f"继续播放《{title}》" if title else "继续播放媒体",
                "args": media_args,
                "depends_on": [],
                "resources": resolve_node_resources("media_player", media_args),
                "epoch_id": self.epoch_id,
                "status": "PAUSED",
                "started_at": 0.0,
                "ended_at": 0.0,
                "result": {},
                "error": "",
            }
            return TaskFrame(
                frame_id=f"tf_{uuid.uuid4().hex[:8]}",
                original_utterance=f"播放《{title}》" if title else "播放媒体",
                pause_reason=pause_reason,
                status="SUSPENDED",
                created_at=now_t,
                paused_at=now_t,
                nodes=[media_node],
                checkpoints={
                    "media": {
                        "title": title,
                        "mode": proj_mode,
                        "origin_room": proj_room,
                        "head_pitch_deg": safe_float(act.get("head_pitch_deg"), 26.0),
                    },
                    "_caller": {"role": frame_role, "principal_id": frame_owner},
                    "_lease_instances": {
                        name: instance for name, instance in self._lease_instances_for_owner(frame_role, frame_owner).items()
                        if name in ("head_up", "head_tilted", "projector_on", "media_playing")
                    },
                },
                required_leases=["head_up", "projector_on", "media_playing"],
                keep_alive=["head_up", "projector_on", "media_playing"],
                origin_room=proj_room,
                origin_iot=origin_iot,
                resume_hint=resume_hint,
            )
        return None

    @staticmethod
    def _resume_frame_origin(frame: TaskFrame) -> str:
        # Preserve the authorization limits of confirmed proposals across resume.
        if any(node.get("origin") == "proposal_resolve" for node in frame.nodes if not node.get("origin_proactive")):
            return "proposal_resolve"
        return "user"

    def _build_resume_nodes_with_drift_repair(
        self, frame: TaskFrame, ep: int, *, caller_role: str = "user", caller_principal_id: str = "",
    ) -> tuple[list[DAGNode], set[str]]:
        """Build remaining non-DONE nodes for resume, auto-repairing location/head/projector drift in strict causal order."""
        hw_snap = self.hal.get_hardware_snapshot()
        cur_room = str((hw_snap.mobility.get("pose") or {}).get("known_room") or "")
        head_pitch = safe_float(hw_snap.actuators.get("head_pitch_deg"), 0.0)
        proj_power = str(hw_snap.actuators.get("projector_power") or "off")

        rem_raw = [dict(n) for n in frame.remaining_nodes() if not n.get("origin_proactive")]
        for index, node in enumerate(rem_raw):
            node["id"] = str(node.get("id") or f"res_{index + 1}")
        remaining_ids = {node["id"] for node in rem_raw}
        completed_ids = {str(node.get("id") or "") for node in frame.completed_nodes() if not node.get("origin_proactive")}
        satisfied_ids = completed_ids - remaining_ids
        known_ids = remaining_ids | satisfied_ids
        blocked: dict[str, str] = {}
        while True:
            previous_count = len(blocked)
            for node in rem_raw:
                for dependency in (node.get("depends_on") or ()):
                    dependency = str(dependency)
                    if dependency not in known_ids or dependency in blocked:
                        blocked[node["id"]] = dependency
                        break
            if len(blocked) == previous_count:
                break

        runnable = [node for node in rem_raw if node["id"] not in blocked]
        rem_tools = {str(n.get("tool") or "") for n in runnable}
        reserved_ids = {str(node.get("id") or "") for node in frame.nodes} | remaining_ids
        reserved_ids.update(str(dep) for n in rem_raw for dep in (n.get("depends_on") or ()))

        def repair_id(base: str) -> str:
            candidate = base
            while candidate in reserved_ids:
                candidate = f"{base}_{uuid.uuid4().hex[:8]}"
            reserved_ids.add(candidate)
            return candidate

        media_starts_or_resumes = any(
            (n.get("tool") == "media_player" and str((n.get("args") or {}).get("action", "play")).lower() in ("play", "resume"))
            or (n.get("tool") == "projector_control" and str((n.get("args") or {}).get("power", "on")).lower() == "on")
            for n in runnable
        )
        opens_presentation = any(
            n.get("tool") == "presentation_control"
            and str((n.get("args") or {}).get("action", "")).strip().lower() == "open"
            for n in runnable
        )
        restores_projection = media_starts_or_resumes or opens_presentation

        # Phase A: Determine if a return navigation (`drift_nav`) is needed FIRST (strictly before any head_up/projector!)
        nav_prefix: list[dict[str, Any]] = []
        nav_room_target = ""
        has_existing_nav = "navigate_to_room" in rem_tools
        if not has_existing_nav:
            if restores_projection:
                media_cp = (frame.checkpoints or {}).get("media") or {}
                nav_room_target = str(media_cp.get("origin_room") or frame.origin_room or "")
            else:
                for rn in runnable:
                    tl = str(rn.get("tool") or "")
                    if tl in ("inspect_pet_here", "ensure_room_light"):
                        nav_room_target = str((rn.get("args") or {}).get("room_name") or frame.origin_room or "")
                        break
                    if tl in ("active_visual_inspect", "fitness_counter", "start_follow_user"):
                        nav_room_target = str(frame.origin_room or "")
                        break

        need_nav = bool(nav_room_target and cur_room != nav_room_target and self.wg.get_room(nav_room_target))
        nav_id: Optional[str] = None
        if need_nav:
            nav_id = repair_id("drift_nav")
            nav_prefix.append({
                "id": nav_id,
                "tool": "navigate_to_room",
                "title": f"返回{nav_room_target}",
                "args": {"room_name": nav_room_target},
                "depends_on": [],
            })
            self.bb.add_trace("DRIFT_REPAIR", f"🧭 位置漂移修复({cur_room or '未知'}->{nav_room_target}): 自动补齐返回导航")

        # Phase B: Head/projector restoration prefixes placed STRICTLY AFTER drift_nav OR existing navigate_to_room!
        existing_nav_idx = -1
        existing_nav_id: Optional[str] = None
        for idx_r, rn in enumerate(rem_raw):
            if rn["id"] not in blocked and rn.get("tool") == "navigate_to_room":
                existing_nav_idx = idx_r
                existing_nav_id = str(rn.get("id") or f"res_{idx_r + 1}")
                rn["id"] = existing_nav_id
        anchor_nav_id = nav_id or existing_nav_id
        will_move_first = bool(need_nav or has_existing_nav)

        post_nav_prefix: list[dict[str, Any]] = []
        if restores_projection:
            media_cp = (frame.checkpoints or {}).get("media") or {}
            need_head = (head_pitch < 12.0 or will_move_first) and not any(
                n.get("tool") == "head_control" and safe_float((n.get("args") or {}).get("pitch_deg"), 0.0) >= 12.0
                for n in runnable
            )
            if need_head:
                post_nav_prefix.append({
                    "id": repair_id("drift_head"),
                    "tool": "head_control",
                    "title": "恢复抬头投影姿态",
                    "args": {"pitch_deg": safe_float(media_cp.get("head_pitch_deg"), 26.0)},
                    "depends_on": [anchor_nav_id] if anchor_nav_id else [],
                })
            need_proj = (proj_power != "on" or will_move_first) and not any(
                n.get("tool") == "projector_control" and str((n.get("args") or {}).get("power", "on")).lower() == "on"
                for n in runnable
            )
            if need_proj:
                post_nav_prefix.append({
                    "id": repair_id("drift_proj"),
                    "tool": "projector_control",
                    "title": "重新开启投影仪",
                    "args": {"power": "on", "mode": str(media_cp.get("mode") or ("meeting" if opens_presentation else "movie"))},
                    "depends_on": [anchor_nav_id] if anchor_nav_id else [],
                })

        if "fitness_counter" in rem_tools:
            fit_cp = (frame.checkpoints or {}).get("fitness") or {}
            saved_fitness = frame.fitness_checkpoint_node(runnable)
            if saved_fitness is not None and "done_count" in fit_cp:
                saved_fitness["args"] = {**dict(saved_fitness.get("args") or {}), "start_count": int(fit_cp["done_count"])}
            need_fit_head = (head_pitch < 12.0 or will_move_first) and not any(
                n.get("tool") == "head_control" and safe_float((n.get("args") or {}).get("pitch_deg"), 0.0) >= 12.0
                for n in (post_nav_prefix + runnable)
            )
            if need_fit_head:
                post_nav_prefix.append({
                    "id": repair_id("drift_head_fit"),
                    "tool": "head_control",
                    "title": "恢复抬头运动计数姿态",
                    "args": {"pitch_deg": 26.0},
                    "depends_on": [anchor_nav_id] if anchor_nav_id else [],
                })

        if existing_nav_idx >= 0:
            # Insert head/projector restoration strictly AFTER the last existing navigate_to_room!
            all_raw = nav_prefix + rem_raw[: existing_nav_idx + 1] + post_nav_prefix + rem_raw[existing_nav_idx + 1 :]
        else:
            all_raw = nav_prefix + post_nav_prefix + rem_raw
        wired_list: list[dict[str, Any]] = []
        built: list[DAGNode] = []
        fc_caller = (frame.checkpoints or {}).get("_caller") if isinstance(frame.checkpoints, dict) else {}
        def_crole = str((fc_caller or {}).get("role") or caller_role)
        def_cpid = str((fc_caller or {}).get("principal_id") or caller_principal_id)
        origin = self._resume_frame_origin(frame)
        for idx, raw_n in enumerate(all_raw):
            deps = [str(d) for d in (raw_n.get("depends_on") or []) if str(d) not in satisfied_ids]
            clean_spec = {
                "id": str(raw_n.get("id") or f"res_{idx+1}"),
                "tool": str(raw_n.get("tool") or ""),
                "title": str(raw_n.get("title") or raw_n.get("tool") or ""),
                "args": dict(raw_n.get("args") or {}),
                "depends_on": deps,
            }
            blocked_by = blocked.get(clean_spec["id"])
            wired = clean_spec
            if blocked_by is None:
                wired = self.planner.auto_wire_task(clean_spec, wired_list)
                wired_list.append(wired)
            n_role = str(raw_n.get("caller_role") or def_crole or "user")
            n_pid = str(raw_n.get("caller_principal_id") or def_cpid or "")
            motion_index = raw_n.get("relative_motion_index")
            node = self._make_dag_node(
                wired, idx, ep, utterance=str(raw_n.get("utterance") or frame.original_utterance)
                if motion_index is not None else frame.original_utterance,
                caller_role=n_role, caller_principal_id=n_pid, origin=origin, origin_proactive=False,
                register_runtime=False, relative_motion_index=motion_index,
                action_id=str(raw_n.get("action_id") or "") if wired["tool"] == "reminder_manage" else "",
            )
            if blocked_by is not None:
                node.status = "SKIPPED"
                node.error = f"upstream_not_completed:{blocked_by}"
                node.ended_at = time.time()
            built.append(node)

        keep = set(frame.keep_alive)
        if opens_presentation:
            keep.update({"head_up", "projector_on"})
        if any(n.status == "PENDING" and n.tool == "media_player" and str(n.args.get("action", "")).lower() in ("play", "resume", "pause") for n in built):
            keep.update({"head_up", "projector_on", "media_playing"})
        if "start_follow_user" in rem_tools:
            keep.add("following")
        return built, keep

    @staticmethod
    def _sync_fitness_checkpoint_after_stop(frame: Optional[TaskFrame], fit_stop_rcpt: dict[str, Any]) -> None:
        """Atomically reconcile exact fitness rep count returned by `hal.fitness_stop()` to prevent off-by-1 race."""
        if frame is None or not isinstance(fit_stop_rcpt, dict) or "count" not in fit_stop_rcpt:
            return
        fit_cp = (frame.checkpoints or {}).get("fitness")
        if not isinstance(fit_cp, dict):
            return
        node = frame.fitness_checkpoint_node(frame.remaining_nodes())
        if node is None:
            return
        if fit_cp.get("run_id") and fit_stop_rcpt.get("run_id") and fit_cp["run_id"] != fit_stop_rcpt["run_id"]:
            return
        if fit_cp.get("exercise") and fit_stop_rcpt.get("exercise") and fit_cp["exercise"] != fit_stop_rcpt["exercise"]:
            return
        exact_cnt = max(int(fit_cp.get("done_count") or 0), int(fit_stop_rcpt.get("count") or 0))
        target_cnt = int(fit_stop_rcpt.get("target_count") or fit_cp.get("target_count") or exact_cnt)
        exact_cnt = min(exact_cnt, target_cnt)
        fit_cp["done_count"] = exact_cnt
        fit_cp["target_count"] = target_cnt
        node.setdefault("args", {}).update(start_count=exact_cnt, target_count=target_cnt)
        if target_cnt > 0 and exact_cnt >= target_cnt:
            node["status"] = "DONE"

    @staticmethod
    def _select_owned_person_id(owned_pids: Any, eff_pid: str, preferred: str = "") -> str:
        if not owned_pids:
            return eff_pid
        pref = str(preferred or "").strip()
        if pref and pref in owned_pids:
            return pref
        if eff_pid and eff_pid in owned_pids:
            return eff_pid
        if isinstance(owned_pids, (list, tuple)):
            return str(owned_pids[0])
        return sorted(str(x) for x in owned_pids)[0]

    def _caller_owns_principal(self, caller_role: str, caller_principal_id: str, owner_principal_id: str) -> bool:
        if str(caller_role or "user").strip().lower() == "admin":
            return True
        cpid = str(caller_principal_id or "").strip()
        opid = str(owner_principal_id or "").strip()
        if not cpid or not opid:
            return False
        if opid == cpid:
            return True
        if hasattr(self.wg, "resolve_owned_person_ids"):
            try:
                return opid in (self.wg.resolve_owned_person_ids(cpid) or ())
            except Exception:
                return False
        return False

    @staticmethod
    def _frame_owner_id(frame: Any) -> str:
        cp = frame.get("checkpoints") if isinstance(frame, dict) else getattr(frame, "checkpoints", None)
        fc = cp.get("_caller") if isinstance(cp, dict) else {}
        raw_owner = (fc or {}).get("principal_id")
        if not raw_owner:
            raw_owner = frame.get("owner_principal_id") if isinstance(frame, dict) else getattr(frame, "owner_principal_id", "")
        return str(raw_owner or "").strip()

    def _caller_owns_frame(self, caller_role: str, caller_principal_id: str, frame: Any) -> bool:
        if frame is None:
            return False
        return self._caller_owns_principal(caller_role, caller_principal_id, self._frame_owner_id(frame))

    def _has_foreign_inflight_turn_locked(self, caller_role: str, caller_principal_id: str) -> bool:
        if str(caller_role or "user").strip().lower() == "admin":
            return False
        for t_role, t_pid in self._active_turn_owners.values():
            eff_own = str(t_pid or ("__admin__" if str(t_role or "").lower() == "admin" else "")).strip()
            if eff_own and not self._caller_owns_principal(caller_role, caller_principal_id, eff_own):
                return True
        return False

    def _has_foreign_active_epoch_locked(self, caller_role: str, caller_principal_id: str) -> bool:
        if str(caller_role or "user").strip().lower() == "admin":
            return False
        live_nodes = [n for n in self.nodes.values() if n.status in ("PENDING", "RUNNING")]
        thinking = bool((self._react_thinking_epoch == self.epoch_id or self._streaming_open or self._user_epoch_in_flight == self.epoch_id) and self.epoch_id > 0)
        ep_owner = str(self._epoch_owners.get(self.epoch_id, self._epoch_caller_principal_id or "") or "").strip()
        if not ep_owner and (live_nodes or thinking) and str(self._epoch_caller_roles.get(self.epoch_id, self._epoch_caller_role) or "").lower() == "admin":
            ep_owner = "__admin__"
        for n in live_nodes:
            n_owner = str(n.caller_principal_id or (ep_owner if not n.origin_proactive else ("__admin__" if str(n.caller_role or "").lower() == "admin" else "")) or "").strip()
            if n_owner and not self._caller_owns_principal(caller_role, caller_principal_id, n_owner):
                return True
        if (live_nodes or thinking) and ep_owner and not self._caller_owns_principal(caller_role, caller_principal_id, ep_owner):
            return True
        active_ls_chk = set(self.cleanup.snapshot().get("active_leases") or ())
        if (not live_nodes) and (not thinking) and active_ls_chk:
            if self.cleanup.has_foreign_lease(active_ls_chk, caller_role, caller_principal_id):
                return True
        return False

    def _execute_pause_current(
        self,
        utterance: str,
        *,
        expected_reset_gen: Optional[int] = None,
        expected_seq: Optional[int] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        abort_check: Optional[Callable[[], bool]] = None,
        session_id: str = "",
        origin_session_reset_gen: Optional[int] = None,
    ) -> dict[str, Any]:
        snapshot_owners = self._snapshot_owner_ids(caller_role, caller_principal_id)
        with self._state_lock:
            if (
                self._resetting
                or self._is_abort_triggered(abort_check)
                or (expected_reset_gen is not None and int(expected_reset_gen) != self._reset_gen)
                or (expected_seq is not None and int(expected_seq) < self._utterance_seq)
            ):
                return {"ok": False, "dropped": "stale_or_reset", "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners)}
            active_leases = self.cleanup.snapshot()["active_leases"]
            if self._has_foreign_active_epoch_locked(caller_role, caller_principal_id) or self.cleanup.has_foreign_lease(
                active_leases, caller_role, caller_principal_id,
            ):
                return {"ok": False, "forbidden": True, "mode": "PAUSE_FORBIDDEN", "error": "无权暂停其他用户的任务", "reply": "抱歉，只能暂停您自己发起的任务。", "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners)}
            self._utterance_seq += 1
            cur_rgen = self._reset_gen
            frame = self._freeze_current_epoch_to_frame_locked(
                pause_reason="USER_PAUSE",
                include_persistent_media=True,
                include_persistent_follow=True,
            )
            follow_token = self.cleanup.get_lease_token("following")
            follow_frame = None
            if follow_token is not None and frame is not None and not any(
                n.get("tool") == "start_follow_user" and n.get("status") == "PAUSED"
                for n in frame.nodes
            ):
                # The active DAG and an established follow lease have independent owners and checkpoints.
                follow_frame = self._freeze_current_epoch_to_frame_locked(
                    pause_reason="USER_PAUSE", include_persistent_follow=True, only_node_ids=set(),
                )
            media_instance = self.cleanup.get_lease_instance("media_playing")
            media_frame = None
            if media_instance is not None and frame is not None and "media" not in (frame.checkpoints or {}):
                media_frame = self._freeze_current_epoch_to_frame_locked(
                    pause_reason="USER_PAUSE", include_persistent_media=True, only_node_ids=set(),
                )
            old_ep = self.epoch_id
            self.epoch_id += 1
            new_ep = self.epoch_id
            self.hal.advance_epoch(new_ep)
            self.cleanup.advance_epoch(new_ep)
            paused_nodes = []
            for n in self.nodes.values():
                if n.status in ("PENDING", "RUNNING"):
                    n.status = "CANCELLED"
                    n.ended_at = time.time()
                    self._signal_node_cancel(n.epoch_id, n.id)
                    paused_nodes.append(n)
            self._signal_epoch_done_locked(old_ep, {"epoch_id": old_ep, "paused": True})
            self.nodes.clear()
            self.node_order.clear()
            self.epoch_utterance = utterance
            self.epoch_rejected.clear()
            self._streaming_open = False
            self._streaming_open_epoch = 0
            self._react_thinking_epoch = 0
            self._hold_launch_epoch = 0
            session_meta = self._set_control_epoch_owner_locked(
                caller_role, caller_principal_id, session_id, origin_session_reset_gen, abort_check,
            )
            self._epoch_summarized = new_ep
            self._epoch_suppress_resume_arbiter = True
            self._user_epoch_in_flight = 0
        for paused_node in paused_nodes:
            self._notify_pa_node_terminal(paused_node)
        motion_stop = self.hal.stop_motion(reason="pause_current", epoch_id=new_ep)
        self._sweep_temp_lights(min_ep_exclusive=new_ep + 1)
        stopped_follow_token = motion_stop.get("stopped_follow_token") if motion_stop.get("ok") else None
        if stopped_follow_token is not None:
            self.cleanup.discard("following", epoch_id=new_ep, expected_token=stopped_follow_token)
        if follow_token is not None and stopped_follow_token != follow_token:
            follow_frame = None
            if frame is not None and "follow" in (frame.checkpoints or {}):
                frame = None
        fit_stop_rcpt = self.hal.fitness_stop(epoch_id=new_ep)
        self._sync_fitness_checkpoint_after_stop(frame, fit_stop_rcpt)
        active_leases_now = set(self.cleanup.snapshot()["active_leases"])
        if media_instance is not None and self.cleanup.get_lease_instance("media_playing") == media_instance:
            media_pause = self.hal.media_set("pause", epoch_id=new_ep)
            if not media_pause.get("ok"):
                media_frame = None
                if frame is not None and "media" in (frame.checkpoints or {}):
                    frame = None
        else:
            media_frame = None
            if frame is not None and "media" in (frame.checkpoints or {}):
                frame = None
        if "media_playing" not in active_leases_now and "projector_on" not in active_leases_now:
            # Hardware invariant: never leave head tilted up without active projector/media!
            self.cleanup.release_unused(
                set(),
                reason="pause_current",
                max_epoch=new_ep,
                fence_epoch=new_ep,
                is_stale=lambda: self._is_stale(new_ep),
            )

        reply = "好的，已经帮您暂停并记下进度了，您随时说「继续」我就接着来。"
        pushed_frame: Optional[TaskFrame] = None
        for checkpoint in (follow_frame, media_frame, frame):
            if checkpoint is None:
                continue
            fit_cp = (checkpoint.checkpoints or {}).get("fitness")
            for nd_chk in (checkpoint.nodes or []):
                if nd_chk.get("tool") in ("move_delta", "rotate_deg") and nd_chk.get("status") == "PAUSED":
                    aid_chk = str(nd_chk.get("action_id") or "")
                    if aid_chk and hasattr(self.hal, "is_action_committed") and self.hal.is_action_committed(aid_chk):
                        nd_chk["status"] = "DONE"
                        nd_chk["error"] = "committed_before_pause"
            has_rem = bool(checkpoint.remaining_nodes() or (checkpoint.checkpoints or {}).get("pending_react"))
            if has_rem:
                if self.bb.push_task_frame(
                    checkpoint, expected_reset_gen=cur_rgen, can_publish=lambda: self.epoch_id == new_ep,
                ) is None:
                    return {"ok": False, "dropped": "pause_superseded", "dag": self.get_dag_snapshot(caller_role, caller_principal_id)}
                pushed_frame = checkpoint
                if isinstance(fit_cp, dict):
                    ex_cn = {"push_up": "俯卧撑", "squat": "深蹲", "pull_up": "引体向上"}.get(
                        str(fit_cp.get("exercise") or ""), "运动"
                    )
                    reply = (
                        f"好的，已先暂停在{ex_cn}第 {fit_cp.get('done_count', 0)}/{fit_cp.get('target_count', 0)} 个，"
                        "您随时说「继续」我就接着数。"
                    )
                self.bb.add_trace(
                    "TASK_PAUSED",
                    f"⏸️ 已冻结任务帧 {checkpoint.frame_id}「{checkpoint.original_utterance}」checkpoints={checkpoint.checkpoints}",
                )
            elif isinstance(fit_cp, dict):
                ex_cn = {"push_up": "俯卧撑", "squat": "深蹲", "pull_up": "引体向上"}.get(
                    str(fit_cp.get("exercise") or ""), "运动"
                )
                reply = f"太棒了，刚才那组{ex_cn}已经刚好完成 {fit_cp.get('done_count', 0)}/{fit_cp.get('target_count', 0)} 个啦！"
        if self._is_stale(new_ep):
            return {"ok": False, "dropped": "pause_superseded", "dag": self.get_dag_snapshot(caller_role, caller_principal_id)}
        self.bb.set_task_state("PAUSED" if pushed_frame is not None else "IDLE", "任务已暂停保留断点" if pushed_frame is not None else "")
        self.bb.emit_proactive("ACK", reply, priority="P1", epoch_id=new_ep, meta={**session_meta, "mode": "PAUSE_CURRENT"}, expected_reset_gen=cur_rgen)
        return {
            "ok": True,
            "mode": "PAUSE_CURRENT",
            "epoch_id": new_ep,
            "reply": reply,
            "paused_frame": pushed_frame.to_dict() if pushed_frame else None,
            "dag": self.get_dag_snapshot(caller_role, caller_principal_id),
        }

    @staticmethod
    def _leases_owned_by_frame(frame: Optional[Any]) -> set[str]:
        if frame is None:
            return set()
        if isinstance(frame, dict):
            req_l = frame.get("required_leases") or ()
            ka_l = frame.get("keep_alive") or ()
            nodes_l = frame.get("nodes") or frame.get("remaining_nodes") or ()
        else:
            req_l = getattr(frame, "required_leases", None) or ()
            ka_l = getattr(frame, "keep_alive", None) or ()
            nodes_l = getattr(frame, "nodes", None) or ()
        owned: set[str] = set(req_l) | set(ka_l)
        for n in nodes_l:
            tl = str(n.get("tool") or "") if isinstance(n, dict) else str(getattr(n, "tool", "") or "")
            if tl == "fitness_counter":
                owned.update({"fitness_running", "head_up"})
            elif tl in ("start_follow_user", "modify_follow_speed"):
                owned.add("following")
            elif tl in ("media_player", "projector_control", "presentation_control"):
                owned.update({"media_playing", "projector_on", "head_up"})
            elif tl == "head_control":
                owned.add("head_up")
        return owned

    def _lease_instances_for_owner(self, role: str, principal_id: str) -> dict[str, list[Any]]:
        owner = [str(role or "user").strip().lower(), str(principal_id or "").strip()]
        if owner == ["user", ""]:
            return {}
        return {
            name: instance for name, instance in self.cleanup.snapshot_instances().items()
            if instance[1:] == owner
        }

    def _execute_drop_resumable(
        self,
        utterance: str,
        *,
        expected_reset_gen: Optional[int] = None,
        expected_seq: Optional[int] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        session_id: str = "",
        origin_session_reset_gen: Optional[int] = None,
        abort_check: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        def admitted() -> bool:
            return not self._resetting and self._reset_gen == cur_rgen and not self._is_abort_triggered(abort_check)

        with self._state_lock:
            if (
                self._resetting
                or self._is_abort_triggered(abort_check)
                or (expected_reset_gen is not None and int(expected_reset_gen) != self._reset_gen)
                or (expected_seq is not None and int(expected_seq) < self._utterance_seq)
            ):
                return {"ok": False, "dropped": "stale_or_reset", "dag": self.get_dag_snapshot()}
            cur_rgen = self._reset_gen
        is_admin = str(caller_role or "user").strip().lower() == "admin"
        own_pred = None if is_admin else (lambda f: self._caller_owns_frame(caller_role, caller_principal_id, f))
        frame = self.bb.find_matching_resumable_frame(utterance, include_dormant=False, frame_predicate=own_pred)
        if frame is None and not is_admin:
            foreign_match = self.bb.find_matching_resumable_frame(utterance, include_dormant=False)
            if foreign_match is not None and not self._caller_owns_frame(caller_role, caller_principal_id, foreign_match):
                return {"ok": False, "forbidden": True, "mode": "DROP_FORBIDDEN", "error": "无权取消其他用户的暂停任务", "reply": "抱歉，只能取消您自己的暂停任务。", "dag": self.get_dag_snapshot()}
        if frame is not None and not self._caller_owns_frame(caller_role, caller_principal_id, frame):
            return {"ok": False, "forbidden": True, "mode": "DROP_FORBIDDEN", "error": "无权取消其他用户的暂停任务", "reply": "抱歉，只能取消您自己的暂停任务。", "dag": self.get_dag_snapshot()}
        dropped_id = ""
        dropped_leases: set[str] = set()
        dropped_insts: Optional[dict[str, Any]] = None
        if frame is not None:
            dropped_leases = self._leases_owned_by_frame(frame)
            cp_f = getattr(frame, "checkpoints", None) or {}
            if isinstance(cp_f, dict) and isinstance(cp_f.get("_lease_instances"), dict):
                dropped_insts = dict(cp_f.get("_lease_instances") or {})
            if self._is_abort_triggered(abort_check):
                return {"ok": False, "dropped": "session_reset"}
            if self.bb.transition_frame_status(
                frame.frame_id, ("SUSPENDED", "AWAITING_CONFIRM"), "DROPPED",
                drop_reason=f"用户拒绝恢复({utterance})",
                can_commit=admitted,
            ) is None:
                return {"ok": False, "dropped": "frame_already_consumed"}
            dropped_id = frame.frame_id
            self.bb.add_trace("RESUME_DROPPED", f"🗑️ 用户确认不再恢复任务帧 {frame.frame_id}「{frame.original_utterance}」")
        with self._state_lock:
            cur_ep = self.epoch_id
            busy = self.has_active_tasks()
        cleaned: list[str] = []
        if frame is not None and not busy and not self._is_stale(cur_ep):
            remaining_frames = self.bb.list_active_task_frames(read_only=True)
            other_frame_leases: set[str] = set()
            for rf in remaining_frames:
                other_frame_leases.update(self._leases_owned_by_frame(rf))
            frame_owner = (frame.checkpoints or {}).get("_caller") or {}
            owned_instances = self._lease_instances_for_owner(frame_owner.get("role", "user"), frame_owner.get("principal_id", ""))
            if dropped_insts is not None:
                candidates = {name: instance for name, instance in dropped_insts.items() if owned_instances.get(name) == instance}
            else:
                # Legacy frames can identify a lease by exact owner and a recorded predecessor epoch.
                last_frame_epoch = max((int(node["epoch_id"]) for node in frame.nodes if node.get("epoch_id") is not None), default=-1)
                candidates = {
                    name: instance for name, instance in owned_instances.items()
                    if name in dropped_leases and int(instance[0]) <= last_frame_epoch
                }
            cleaned = self.cleanup.release_instances(
                candidates,
                preserve_names=other_frame_leases,
                reason="drop_resumable",
                fence_epoch=cur_ep,
                is_stale=lambda: self._is_stale(cur_ep),
            )
            if not self._is_stale(cur_ep):
                rem_active = [
                    rf for rf in self.bb.list_active_task_frames(read_only=True)
                    if (rf.get("status") if isinstance(rf, dict) else getattr(rf, "status", "")) in ("SUSPENDED", "AWAITING_CONFIRM")
                ]
                if rem_active:
                    first_utt = str(
                        rem_active[0].get("original_utterance", "")
                        if isinstance(rem_active[0], dict)
                        else getattr(rem_active[0], "original_utterance", "")
                    )
                    self.bb.set_task_state("PAUSED", f"仍有挂起任务: {first_utt[:28]}")
                else:
                    self.bb.set_task_state("IDLE", "已取消挂起任务")
        reply = "好的，那刚才暂停的任务我就先取消啦。"
        if admitted():
            self.bb.emit_proactive(
                "ACK", reply, priority="P1", expected_reset_gen=cur_rgen, authorization_check=admitted,
                meta={
                    "mode": "DROP_RESUMABLE", "scoped_to_requester": True,
                    "target_principal_id": caller_principal_id, "target_role": caller_role,
                    "target_session_id": session_id, "target_session_reset_gen": origin_session_reset_gen,
                },
            )
        return {
            "ok": True,
            "mode": "DROP_RESUMABLE",
            "dropped_frame_id": dropped_id,
            "cleaned": cleaned,
            "reply": reply,
            "dag": self.get_dag_snapshot(caller_role, caller_principal_id),
        }

    def _execute_resume_frame(
        self,
        frame: TaskFrame,
        trigger_utterance: str = "",
        auto: bool = False,
        expected_epoch: Optional[int] = None,
        expected_reset_gen: Optional[int] = None,
        expected_seq: Optional[int] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        session_id: str = "",
        origin_session_reset_gen: Optional[int] = None,
        abort_check: Optional[Callable[[], bool]] = None,
        on_admitted: Optional[Callable[[], None]] = None,
        stop_token: Optional[int] = None,
    ) -> dict[str, Any]:
        res_stok = int(self.hal.get_chassis_stop_token()) if stop_token is None else stop_token
        if self._is_abort_triggered(abort_check):
            return {"ok": False, "dropped": "session_reset"}
        if not self._caller_owns_frame(caller_role, caller_principal_id, frame):
            return {"ok": False, "forbidden": True, "mode": "RESUME_FORBIDDEN", "error": "无权恢复其他用户的暂停任务", "reply": "抱歉，只能恢复您自己的暂停任务。", "dag": self.get_dag_snapshot(caller_role, caller_principal_id)}
        with self._state_lock:
            preview_ep = self.epoch_id + 1
            request_reset_gen = self._reset_gen if expected_reset_gen is None else int(expected_reset_gen)
            request_memory_gen = self.wg.get_reset_epoch_generation_fast()

        def blocked_resume(
            error: str, reply: str = "", *, snapshot_owners: Optional[frozenset[str]] = None,
        ) -> dict[str, Any]:
            if not reply:
                reply = f"抱歉，目前无法恢复「{frame.original_utterance.strip('。！？!? ')}」：{error}"
            self.bb.add_trace("RESUME_BLOCKED", f"🛡️ 恢复前校验拦截 ({frame.frame_id}): {error}")
            if not auto and not self._is_abort_triggered(abort_check):
                self.bb.emit_proactive(
                    "SAFETY_REFUSAL", reply, priority="P1", expected_reset_gen=request_reset_gen,
                    meta={
                        "blocked_frame_id": frame.frame_id,
                        "scoped_to_requester": True,
                        "target_role": caller_role,
                        "target_principal_id": caller_principal_id,
                        "target_session_id": session_id,
                        "target_session_reset_gen": origin_session_reset_gen,
                        "reset_generation": request_reset_gen,
                    },
                )
            return {
                "ok": False, "blocked": True, "mode": "RESUME_BLOCKED", "error": error,
                "reply": reply, "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners),
            }

        # Validate the planned work before consuming the frame.
        hw_snap = self.hal.get_hardware_snapshot().to_dict()
        self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot())
        iot_devs = self.hal.list_iot_devices()
        frame_caller = (frame.checkpoints or {}).get("_caller") or {}
        resume_role = str(frame_caller.get("role") or caller_role or "user").strip().lower()
        resume_principal = str(frame_caller.get("principal_id") or caller_principal_id or "").strip()
        resume_origin = self._resume_frame_origin(frame)
        cand_nodes, keep_alive = self._build_resume_nodes_with_drift_repair(
            frame, preview_ep, caller_role=resume_role, caller_principal_id=resume_principal,
        )

        pending_react_mode = bool(not cand_nodes and (frame.checkpoints or {}).get("pending_react"))
        pending_react_dec: Optional[dict[str, Any]] = None
        pending_react_rej: list[dict[str, str]] = []
        pending_next_round = int((frame.checkpoints or {}).get("react_round") or 1) + 1

        if pending_react_mode:
            def resume_planning_aborted() -> bool:
                return (
                    self._stop_flag or self._resetting or self._reset_gen != request_reset_gen
                    or self.wg.get_reset_epoch_generation_fast() != request_memory_gen
                    or (expected_seq is not None and expected_seq < self._utterance_seq)
                    or (expected_epoch is not None and self.epoch_id != expected_epoch)
                    or self._is_abort_triggered(abort_check)
                )

            # Verify live mobility/vision preconditions before calling ReAct planner
            for check_t in ("navigate_to_room", "active_visual_inspect"):
                ok_hw, err_hw = SafetyKernel.check_hardware_preconditions(check_t, {}, hw_snap, iot_devs)
                if not ok_hw:
                    return blocked_resume(err_hw)

            if pending_next_round <= MAX_REACT_ROUNDS:
                try:
                    pending_react_dec = self.planner.plan_react_next_step(
                        utterance=frame.original_utterance,
                        round_idx=pending_next_round,
                        max_rounds=MAX_REACT_ROUNDS,
                        round_observations=list((frame.checkpoints or {}).get("round_history") or []),
                        visited_rooms=list((frame.checkpoints or {}).get("visited_rooms") or []),
                        hw_snap=hw_snap,
                        iot_devs=iot_devs,
                        should_abort=resume_planning_aborted,
                    )
                except Exception as exc:
                    self.bb.add_trace("REACT_RESUME_ERR", f"⚠️ 恢复 ReAct 规划异常: {exc}")
                    pending_react_dec = {"action": "DONE", "thought": f"error:{exc}", "say": "", "tasks": [], "rejected": [], "question": ""}
            else:
                pending_react_dec = {"action": "DONE", "thought": "max_rounds_reached", "say": "", "tasks": [], "rejected": [], "question": ""}

            if str((pending_react_dec or {}).get("action") or "").upper() == "CONTINUE" and (pending_react_dec or {}).get("tasks"):
                batch, pending_react_rej = self._prepare_react_tasks(
                    pending_react_dec, frame.original_utterance, pending_next_round, hw_snap, iot_devs,
                    origin=resume_origin,
                )
                if batch is None:
                    return blocked_resume(pending_react_rej[-1]["reason"])
                batch_ids = {task["id"] for task in batch}
                if batch_ids.intersection(str(node.get("id") or "") for node in frame.nodes):
                    return blocked_resume("后续计划的步骤标识与原任务重复")
                completed_ids = {
                    str(node.get("id") or "") for node in frame.completed_nodes() if not node.get("origin_proactive")
                }
                for idx_n, task in enumerate(batch):
                    dependencies = [dep for dep in task["depends_on"] if dep not in completed_ids]
                    node = self._make_dag_node(
                        {**task, "depends_on": dependencies}, idx_n, preview_ep, utterance=frame.original_utterance,
                        caller_role=resume_role, caller_principal_id=resume_principal,
                        origin=resume_origin, origin_proactive=False, register_runtime=False,
                    )
                    self._skip_missing_dependency(node, batch_ids)
                    cand_nodes.append(node)

        # Validate EVERY candidate node with TOOL_REGISTRY & SafetyKernel BEFORE popping the frame or touching HAL!
        if len({node.id for node in cand_nodes}) != len(cand_nodes):
            return blocked_resume("原任务的步骤标识重复")
        executable = [nd for nd in cand_nodes if nd.status == "PENDING"]
        resumes_motion = any(
            node.tool != "fitness_counter" and (
                node.tool in MOBILITY_TOOLS or "chassis" in node.resources or "motion_domain" in node.resources
            )
            for node in executable
        )

        def motion_token_is_current() -> bool:
            return int(self.hal.get_chassis_stop_token()) == res_stok

        resume_checkpoint: Optional[tuple[TaskFrame, tuple[str, ...]]] = None
        release_session_write: Optional[Callable[[], None]] = None
        session_admission_denied = False
        admit_session_write = self._admit_session_memory_write

        def session_is_current() -> bool:
            return not self._is_abort_triggered(abort_check)

        def can_claim_resume() -> bool:
            nonlocal release_session_write, session_admission_denied
            # SQLite can wait for a writer after the session precheck.
            if not session_is_current():
                return False
            if session_id and admit_session_write is not None:
                release_session_write = admit_session_write(session_id, session_is_current)
                if release_session_write is None:
                    session_admission_denied = True
                    return False
            return session_is_current() and (not resumes_motion or motion_token_is_current())

        def restore_unstarted_checkpoint(expected_epoch: int) -> None:
            # The session may retire after write admission but before any resumed step can run.
            with self._state_lock:
                if resume_checkpoint is not None and self.epoch_id == expected_epoch:
                    self.bb.restore_unstarted_task_frame(
                        *resume_checkpoint, expected_reset_gen=request_reset_gen,
                    )

        allowed_resume_tools = _allowed_tools_for_origin(resume_origin)
        for nd in executable:
            if nd.tool not in allowed_resume_tools:
                err_wl = f"未知或未注册的恢复技能工具: {nd.tool}"
                return blocked_resume(err_wl, f"抱歉，恢复任务数据异常，已中止恢复（{err_wl}）。")
            ok_in, err_in = SafetyKernel.check_indoor_boundary(nd.tool, nd.args, utterance=frame.original_utterance, title=nd.title)
            if not ok_in:
                return blocked_resume(err_in)
            if nd.tool in RELATIVE_MOTION_TOOLS:
                ok_motion, err_motion = SafetyKernel.check_micro_move(
                    nd.tool, nd.args, utterance=nd.utterance, sequence_index=nd.relative_motion_index,
                )
                if not ok_motion:
                    return blocked_resume(err_motion)
            ok_hw, err_hw = SafetyKernel.check_hardware_preconditions(nd.tool, nd.args, hw_snap, iot_devs)
            if not ok_hw:
                return blocked_resume(err_hw)

        # Step 2: Atomically CAS the frame & claim new epoch (guard against concurrent resume or newer barge-in!)
        if self._is_abort_triggered(abort_check):
            return {"ok": False, "dropped": "session_reset"}
        resumed_leases = {lease for node in executable for lease in affected_lease_names(node.tool, node.args)}
        snapshot_owners = self._snapshot_owner_ids(caller_role, caller_principal_id)
        cancelled_on_resume: list[DAGNode] = []
        with self._state_lock:
            if (
                self._resetting
                or self._is_abort_triggered(abort_check)
                or request_reset_gen != self._reset_gen
                or request_memory_gen != self.wg.get_reset_epoch_generation_fast()
                or (expected_seq is not None and int(expected_seq) < self._utterance_seq)
            ):
                return {"ok": False, "dropped": "stale_or_reset", "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners)}
            if expected_epoch is not None and self.epoch_id != expected_epoch:
                return {"ok": False, "dropped": "stale_auto_resume", "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners)}
            if (not auto) and self._has_foreign_active_epoch_locked(caller_role, caller_principal_id):
                return {"ok": False, "forbidden": True, "mode": "RESUME_FORBIDDEN", "error": "不能打断其他用户正在执行的任务", "reply": "抱歉，当前有其他用户的任务正在执行，暂时不能切换恢复。", "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners)}
            active_leases = self.cleanup.snapshot_instances()
            if auto:
                # Automatic handoff is limited to leases held by the frame's own principal.
                foreign_leases = {
                    name for name, (_, owner_role, owner_id) in active_leases.items()
                    if owner_id != resume_principal or (not owner_id and (owner_role, resume_role) != ("admin", "admin"))
                }
            else:
                foreign_leases = self.cleanup.blocking_leases(set(active_leases), resume_role, resume_principal)
            if resumed_leases & foreign_leases:
                return blocked_resume(
                    "hardware_session_occupied", "抱歉，恢复需要的设备正在由其他用户使用。",
                    snapshot_owners=snapshot_owners,
                )
            if resumes_motion and not motion_token_is_current():
                return blocked_resume(
                    "stale_motion_stop_token", "该恢复指令早于最近一次底盘停止，请重新确认继续。",
                    snapshot_owners=snapshot_owners,
                )
            if any(node.tool in ("move_delta", "rotate_deg") for node in executable):
                mobility = self.hal.get_hardware_snapshot().mobility
                origin_error = self.synthesizer.relative_motion_resume_error(frame, mobility.get("pose") or {})
                if origin_error:
                    return blocked_resume(origin_error, snapshot_owners=snapshot_owners)
                if mobility.get("motion_mode") != "IDLE" or any(
                    node.worker_active and node.tool in MOBILITY_TOOLS for node in self.nodes.values()
                ):
                    return blocked_resume("底盘正在移动，暂时无法确认原相对移动的位置", snapshot_owners=snapshot_owners)
            cur_rgen = self._reset_gen
            try:
                resume_checkpoint = self.bb.claim_task_frame_for_resume(
                    frame.frame_id, can_commit=can_claim_resume,
                )
                if resume_checkpoint is not None and not session_is_current():
                    restore_unstarted_checkpoint(self.epoch_id)
                    return {"ok": False, "dropped": "session_reset"}
            finally:
                if release_session_write is not None:
                    release_session_write()
            if resume_checkpoint is None:
                if session_admission_denied or not session_is_current():
                    return {"ok": False, "dropped": "session_reset"}
                if resumes_motion and not motion_token_is_current():
                    return blocked_resume(
                        "stale_motion_stop_token", "该恢复指令早于最近一次底盘停止，请重新确认继续。",
                        snapshot_owners=snapshot_owners,
                    )
                return {"ok": False, "dropped": "frame_already_consumed", "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners)}
            self._utterance_seq += 1
            old_ep = self.epoch_id
            had_active = (
                any(n.status in ("PENDING", "RUNNING") for n in self.nodes.values())
                or (self._react_thinking_epoch == old_ep and old_ep > 0)
            )
            if had_active:
                for n in self.nodes.values():
                    if n.status in ("PENDING", "RUNNING"):
                        n.status = "CANCELLED"
                        n.error = "恢复另一项任务，已取消当前步骤"
                        n.ended_at = time.time()
                        self._signal_node_cancel(n.epoch_id, n.id)
                        cancelled_on_resume.append(n)
                self._signal_epoch_done_locked(old_ep, {"epoch_id": old_ep, "cancelled": True})
            self.epoch_id += 1
            new_ep = self.epoch_id
            if auto and expected_epoch is not None:
                self._auto_resume_child[int(expected_epoch)] = new_ep
                if len(self._auto_resume_child) > 32:
                    for old_k in sorted(self._auto_resume_child.keys())[:-32]:
                        self._auto_resume_child.pop(old_k, None)
            if on_admitted is not None:
                on_admitted()
            self.hal.advance_epoch(new_ep)
            self.cleanup.advance_epoch(new_ep)
            self.nodes.clear()
            self.node_order.clear()
            self.epoch_utterance = frame.original_utterance
            self._epoch_origin = resume_origin
            self.epoch_rejected = list(pending_react_rej)
            self._epoch_summarized = 0
            self._epoch_needs_observe = bool((frame.checkpoints or {}).get("needs_observe", False))
            self._epoch_react_round = pending_next_round if (pending_react_mode and cand_nodes) else int((frame.checkpoints or {}).get("react_round") or 1)
            self._epoch_visited_rooms = list((frame.checkpoints or {}).get("visited_rooms") or [])
            self._epoch_round_history = list((frame.checkpoints or {}).get("round_history") or [])
            self._epoch_resumed_from_frame_id = frame.frame_id
            self._epoch_suppress_resume_arbiter = False
            self._hold_launch_epoch = 0
            self._epoch_reset_gen = cur_rgen
            self._epoch_mem_reset_gen = request_memory_gen
            self._epoch_caller_role = resume_role
            self._epoch_caller_principal_id = resume_principal
            self._epoch_session_id = str(session_id or "")
            self._epoch_session_reset_gen = origin_session_reset_gen
            self._epoch_abort_check = abort_check
            self._epoch_stop_token = res_stok
            session_meta = self._epoch_session_meta_locked()
            self._record_epoch_owner_locked(new_ep, self._epoch_caller_principal_id, self._epoch_caller_role)
            self._epoch_proactive_auth = None
            self._user_epoch_in_flight = new_ep
            self._react_thinking_epoch = 0
            self._streaming_open = True
            self._streaming_open_epoch = new_ep
            self._get_or_create_epoch_event_locked(new_ep).clear()

        for node in cancelled_on_resume:
            self._notify_pa_node_terminal(node)
        res_ftok = None
        if had_active and not (foreign_leases & {"following", "fitness_running"}):
            self.hal.stop_motion(
                reason="resume_preempt", epoch_id=new_ep, latch=False, expected_stop_token=res_stok,
            )
        if had_active and "fitness_running" not in foreign_leases:
            fit_stop = self.hal.fitness_stop(epoch_id=new_ep)
            if fit_stop.get("ok") and fit_stop.get("fitness_token") is not None:
                res_ftok = int(fit_stop["fitness_token"])
        for nd in cand_nodes:
            nd.epoch_id = new_ep
            if nd.tool in MOBILITY_TOOLS or "chassis" in nd.resources or "motion_domain" in nd.resources:
                nd.chassis_stop_token = res_stok

        mode = "AUTO_RESUME" if auto else "RESUME_TASK"
        if self._settle_stale_session_epoch(new_ep, abort_check):
            restore_unstarted_checkpoint(new_ep)
            return {"ok": False, "dropped": "session_reset", "epoch_id": new_ep}
        try:
            # Handle pending_react terminal outcomes (DONE / ASK / empty tasks) cleanly without hanging!
            if not cand_nodes:
                act_p = str((pending_react_dec or {}).get("action") or "DONE").upper()
                question = str((pending_react_dec or {}).get("question") or "").strip() if act_p == "ASK" else ""
                if question:
                    reply_done = question
                elif pending_react_rej:
                    reply_done = self.synthesizer.deterministic_summary([], pending_react_rej)
                else:
                    reply_done = f"「{frame.original_utterance.strip('。！？!? ')}」此前已检查完毕，暂无更多待执行步骤。"

                def clarification_is_current() -> bool:
                    return (
                        self.epoch_id == new_ep and self._reset_gen == cur_rgen
                        and not self._resetting and not self._stop_flag
                        and self.wg.get_reset_epoch_generation_fast() == request_memory_gen
                        and not self._is_abort_triggered(abort_check)
                    )

                with self._state_lock:
                    admitted = clarification_is_current()
                    if admitted and question:
                        goal = self.bb.push_goal(
                            frame.original_utterance, status="SUSPENDED", missing_slot="other",
                            caller_role=resume_role, caller_principal_id=resume_principal,
                            expected_reset_gen=cur_rgen, can_publish=clarification_is_current,
                        )
                        admitted = goal is not None
                    if not admitted:
                        if self._settle_stale_session_epoch(new_ep, abort_check):
                            restore_unstarted_checkpoint(new_ep)
                        elif self.epoch_id == new_ep:
                            self._epoch_summarized = new_ep
                            self._signal_epoch_done_locked(new_ep, {"epoch_id": new_ep, "cancelled": True})
                        return {"ok": False, "epoch_id": new_ep, "dropped": "stale_resume_clarification"}
                    self.bb.emit_proactive(
                        "FINAL_SUMMARY", reply_done, priority="P1", epoch_id=new_ep,
                        meta={**session_meta, "mode": mode, "frame_id": frame.frame_id}, expected_reset_gen=cur_rgen,
                    )
                    self._streaming_open = False
                    self._epoch_summarized = new_ep
                    self._signal_epoch_done_locked(new_ep, {"epoch_id": new_ep, "reply": reply_done, "nodes": [], "rejected": list(pending_react_rej)})
                return {"ok": True, "mode": mode, "epoch_id": new_ep, "resumed_frame_id": frame.frame_id, "reply": reply_done, "dag": self.get_dag_snapshot(caller_role, caller_principal_id)}

            # Exclude head/projector/media from pre-resume keep-set if resumed DAG starts with mobility!
            has_mob = any(n.tool in MOBILITY_TOOLS for n in executable)
            needed = self._infer_needed_leases(executable) | keep_alive
            if has_mob:
                needed = needed - {"head_up", "head_tilted", "projector_on", "media_playing"}
            before_ftok = self.hal.get_fitness_cancel_token() if hasattr(self.hal, "get_fitness_cancel_token") else None
            cleaned = self.cleanup.release_unused(
                needed | foreign_leases,
                reason="resume_handoff",
                max_epoch=new_ep - 1,
                fence_epoch=new_ep,
                is_stale=lambda: self._is_stale(new_ep),
                expected_stop_token=res_stok,
            )
            self.cleanup.set_keep_alive(keep_alive | foreign_leases, epoch_id=new_ep)

            with self._state_lock:
                if self._settle_stale_session_epoch(new_ep, abort_check):
                    restore_unstarted_checkpoint(new_ep)
                    return {"ok": False, "dropped": "session_reset", "epoch_id": new_ep}
                if self.epoch_id == new_ep:
                    if (
                        "fitness_stop" in cleaned and before_ftok is not None
                        and self.cleanup.last_fitness_token > before_ftok
                        and self.hal.get_fitness_cancel_token() == self.cleanup.last_fitness_token
                    ):
                        res_ftok = self.cleanup.last_fitness_token
                    for nd in cand_nodes:
                        if nd.tool == "fitness_counter" and res_ftok is not None:
                            nd.fitness_token = res_ftok
                        nd.origin_mem_reset_gen = self._epoch_mem_reset_gen
                        nd.origin_session_id = str(session_id or "")
                        self._register_node_runtime(new_ep, nd.id, abort_check=abort_check)
                        self.nodes[nd.id] = nd
                        self.node_order.append(nd.id)
                    self._streaming_open = False
        finally:
            with self._state_lock:
                if self.epoch_id == new_ep and self._streaming_open:
                    self._streaming_open = False

        self.bb.add_trace(
            "TASK_RESUMED",
            f"▶️ [{mode}] 恢复任务帧 {frame.frame_id}「{frame.original_utterance}」跳过已DONE节点，待执行={[n.tool for n in cand_nodes]}",
        )
        reply = ""
        if not auto and not self._is_abort_triggered(abort_check):
            reply = f"好的，我接着继续「{frame.original_utterance.strip('。！？!? ')}」。"
            self.bb.emit_proactive("ACK", reply, priority="P1", epoch_id=new_ep, meta={**session_meta, "mode": mode, "frame_id": frame.frame_id}, expected_reset_gen=cur_rgen)
        return {
            "ok": True,
            "mode": mode,
            "epoch_id": new_ep,
            "resumed_frame_id": frame.frame_id,
            "reply": reply,
            "dag": self.get_dag_snapshot(caller_role, caller_principal_id),
        }

    # --- Public Non-Blocking Utterance Entrypoint ---
    def handle_utterance(
        self,
        text: str,
        reflex_action: Optional[str] = None,
        async_mode: bool = True,
        wait_timeout: float = 35.0,
        wait_ack_timeout: float = 3.5,
        *,
        origin: str = "user",
        speaker_person_id: str = "",
        present_person_ids: Sequence[str] = (),
        expected_reset_gen: Optional[int] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        session_id: str = "",
        origin_session_reset_gen: Optional[int] = None,
        abort_check: Optional[Callable[[], bool]] = None,
        expected_motion_stop_token: Optional[int] = None,
        speaker_context_stale: Optional[Callable[[], bool]] = None,
        include_command_completion: bool = False,
    ) -> dict[str, Any]:
        clean = (text or "").strip()
        if not clean:
            return {"ok": True, "reply": "", "dag": self.get_dag_snapshot()}

        turn_stop_token = expected_motion_stop_token
        if reflex_action == "STOP_CHASSIS":
            if has_leading_chassis_stop(clean):
                brake = self.handle_reflex_signal(
                    reflex_action, expected_reset_gen=expected_reset_gen, caller_role=caller_role,
                    caller_principal_id=caller_principal_id, abort_check=abort_check,
                    expected_motion_stop_token=turn_stop_token,
                )
                if not brake.get("ok"):
                    return brake
                turn_stop_token = int(brake["hal"]["stop_token"])
            # The remaining request follows normal task ownership and planner checks.
            reflex_action = None

        if turn_stop_token is None:
            turn_stop_token = int(self.hal.get_chassis_stop_token())

        presentation_status = self.planner.is_presentation_status_query(clean)
        control_text, reminder_text = _split_reminder_request(clean)
        with self._state_lock:
            if self._stop_flag or self._resetting or (expected_reset_gen is not None and int(expected_reset_gen) != int(self._reset_gen)) or self._is_abort_triggered(abort_check):
                return {"ok": False, "dropped": "reset_before_utterance", "dag": self.get_dag_snapshot()}
            my_seq = self._utterance_seq
            my_reset_gen = self._reset_gen
            orig_ep = self.epoch_id
            active_summary = self.get_active_tasks_summary()
            active_leases = self.cleanup.snapshot()["active_leases"]
            is_following = "following" in active_leases
            has_leases = bool(active_leases)
            has_suspended = self.bb.has_suspended_frame_only()
            has_dormant = self.bb.has_dormant_frame()
            dormant_kws = self.bb.dormant_frame_keywords() if has_dormant else []
            has_resumable = self.bb.has_resumable_frame(include_dormant=True)
            has_awaiting = self.bb.has_awaiting_resume_confirm()
            named_stream_cancel = (
                self.planner.named_node_cancel_domain(control_text)
                if self._open_stream_cancel_scope_locked() is not None else ""
            )
            has_control_context = bool(active_summary or is_following or has_leases or has_resumable or named_stream_cancel)
            explicit_idle_resume = (
                not has_control_context
                and any(cue in control_text for cue in ("继续", "接着"))
                and not re.search(r"(恢复急停|急停)", control_text)
            )
            shortcut = None
            if named_stream_cancel:
                shortcut = {"mode": "PARTIAL_CANCEL", "target_domain": named_stream_cancel, "reason": "取消规划中的指定步骤"}
            elif not presentation_status and (has_control_context or explicit_idle_resume):
                # Classify against the same snapshot used for sequence and capacity admission.
                shortcut = self.planner.fast_interrupt_shortcut(
                    clean, reflex_action, active_summary, is_following,
                    has_active_leases=has_leases, has_resumable_frame=has_resumable,
                    has_suspended_frame=has_suspended, has_dormant_frame=has_dormant,
                    dormant_keywords=dormant_kws, has_awaiting_resume_confirm=has_awaiting,
                )
            idle_resume_not_found = bool(explicit_idle_resume and shortcut and shortcut["mode"] == "RESUME_TASK")
            if not has_control_context:
                shortcut = None
            needs_async_planner = async_mode and not (presentation_status or idle_resume_not_found or shortcut)
            if needs_async_planner and len(self._active_async_planners) >= MAX_ASYNC_PLANNERS:
                return {"ok": False, "dropped": "planning_busy", "retryable": True}
            self._turn_seq += 1
            my_turn_id = self._turn_seq
            self.bb.add_user_turn(clean, gate_decision="A")
            if needs_async_planner:
                self._active_turn_owners[my_turn_id] = (str(caller_role or "user"), str(caller_principal_id or ""))
                self._active_async_planners.add(my_turn_id)

        def admission_is_current_locked() -> bool:
            return (
                not self._stop_flag and not self._resetting and my_reset_gen == self._reset_gen
                and not self._is_abort_triggered(abort_check)
            )

        if presentation_status:
            self.bb.purge_expired_frames()
            ok, reply = self._read_presentation_status(caller_role, caller_principal_id)
            if self._reset_gen != my_reset_gen or self._is_abort_triggered(abort_check):
                return {"ok": False, "dropped": "session_reset"}
            self.bb.emit_proactive(
                "ACK", reply, priority="P1", expected_reset_gen=my_reset_gen,
                meta={
                    "mode": "SIDE_QUERY", "scoped_to_requester": True,
                    "target_role": caller_role, "target_principal_id": caller_principal_id,
                    "target_session_id": session_id, "target_session_reset_gen": origin_session_reset_gen,
                    "reset_generation": my_reset_gen,
                },
            )
            return {
                "ok": ok, "mode": "SIDE_QUERY", "reply": reply, "final": {"reply": reply},
                "dag": self.get_dag_snapshot(caller_role, caller_principal_id),
            }

        def finish_shortcut(
            control: dict[str, Any], *, advances_seq: bool = False, wait_for_control: bool = False,
        ) -> dict[str, Any]:
            wait_epoch = control.get("epoch_id") if wait_for_control else None
            if control_text and reminder_text and control.get("ok") and not control.get("dropped"):
                control_epoch = control.get("epoch_id", orig_ep)
                fence = (control_epoch, my_seq + int(advances_seq), my_turn_id)
                _, tasks, rejected, _, _ = self.planner.offline_fallback_plan(
                    reminder_text, self.hal.list_iot_devices(), self.hal.get_hardware_snapshot().to_dict(),
                )
                reminder_tasks = [
                    task for task in tasks if task["tool"] in ("reminder_manage", "suspend_goal_and_ask")
                ]

                def admit_reminder() -> dict[str, Any]:
                    return self.execute_proactive_tasks(
                        reminder_text, reminder_tasks, origin=origin, expected_reset_gen=my_reset_gen,
                        caller_role=caller_role, caller_principal_id=caller_principal_id,
                        session_id=session_id, origin_session_reset_gen=origin_session_reset_gen,
                        abort_check=abort_check, _expected_control_fence=fence,
                    )

                if reminder_tasks:
                    admission = admit_reminder()
                    if admission.get("dropped") == "react_thinking_busy":
                        # A short resumed step can be finishing when the reminder is ready.
                        self.wait_until_idle(
                            timeout=min(wait_timeout, 1.0), expected_epoch=control_epoch,
                            caller_role=caller_role, caller_principal_id=caller_principal_id,
                            abort_check=abort_check,
                        )
                        admission = admit_reminder()
                else:
                    admission = {
                        "ok": False, "error": rejected[0]["reason"] if rejected else "reminder_plan_empty",
                    }
                queued = bool(admission.get("ok"))
                reminder = {"ok": queued, "queued": queued}
                reminder.update({key: admission[key] for key in ("epoch_id", "error", "dropped") if key in admission})
                control = {
                    **control, "reminder": reminder,
                    "dag": self.get_dag_snapshot(caller_role, caller_principal_id),
                }
                if queued:
                    wait_epoch = admission["epoch_id"]
            if not async_mode and wait_epoch:
                completion = self._wait_for_utterance_completion(
                    wait_epoch, wait_timeout,
                    caller_role=caller_role, caller_principal_id=caller_principal_id, abort_check=abort_check,
                    include_command_completion=include_command_completion,
                )
                return {**control, **completion, "dag": self.get_dag_snapshot(caller_role, caller_principal_id)}
            return control

        if idle_resume_not_found:
            self.bb.purge_expired_frames()
            if not self._is_stale(orig_ep) and not self._is_abort_triggered(abort_check):
                reply_nf = "当前没有可继续的暂停任务，如需开始新任务请直接告诉我。"
                self.bb.emit_proactive("ACK", reply_nf, priority="P1", epoch_id=orig_ep, meta={"mode": "RESUME_NOT_FOUND"}, expected_reset_gen=my_reset_gen)
                return finish_shortcut({
                    "ok": True, "mode": "RESUME_NOT_FOUND", "reply": reply_nf,
                    "dag": self.get_dag_snapshot(caller_role, caller_principal_id),
                })
            return {"ok": False, "dropped": "stale_or_reset"}

        if shortcut:
            self.bb.purge_expired_frames()
            if not self._is_abort_triggered(abort_check):
                mode = shortcut["mode"]
                self.bb.add_trace("INTERRUPT_FAST", f"⚡ 极速中断判定: {mode} ({shortcut['reason']})")
                if mode == "REFLEX_ONLY":
                    reply = "好，我慢点跟着您。" if reflex_action == "SLOW_DOWN" else "明白，我加快点跟紧您。"
                    self.bb.emit_proactive("ACK", reply, priority="P1", epoch_id=orig_ep)
                    return finish_shortcut({
                        "ok": True, "mode": mode, "reply": reply,
                        "dag": self.get_dag_snapshot(caller_role, caller_principal_id),
                    })
                if mode == "MODIFY_IN_PLACE":
                    return finish_shortcut(self._execute_modify_in_place(
                        control_text, patch_tasks=[{
                            "id": "speaker_unmute", "tool": "audio_volume_control",
                            "args": {"action": "unmute"}, "depends_on": [],
                        }],
                        orig_ep=orig_ep, expected_reset_gen=my_reset_gen, expected_seq=my_seq,
                        origin=origin,
                        caller_role=caller_role, caller_principal_id=caller_principal_id,
                        turn_stop_token=turn_stop_token, session_id=session_id,
                        origin_session_reset_gen=origin_session_reset_gen, abort_check=abort_check,
                    ))
                if mode in ("PAUSE_CURRENT", "CANCEL_ALL"):
                    execute_control = self._execute_pause_current if mode == "PAUSE_CURRENT" else self._execute_cancel_all
                    return finish_shortcut(execute_control(
                        control_text, expected_reset_gen=my_reset_gen, expected_seq=my_seq,
                        caller_role=caller_role, caller_principal_id=caller_principal_id,
                        abort_check=abort_check, session_id=session_id, origin_session_reset_gen=origin_session_reset_gen,
                    ), advances_seq=True)
                if mode == "PARTIAL_CANCEL":
                    return finish_shortcut(self._execute_partial_cancel(
                        control_text, target_domain=shortcut["target_domain"],
                        expected_reset_gen=my_reset_gen, expected_seq=my_seq,
                        caller_role=caller_role, caller_principal_id=caller_principal_id,
                        abort_check=abort_check, session_id=session_id, origin_session_reset_gen=origin_session_reset_gen,
                    ))
                if mode == "DROP_RESUMABLE":
                    return finish_shortcut(self._execute_drop_resumable(
                        control_text, expected_reset_gen=my_reset_gen, expected_seq=my_seq,
                        caller_role=caller_role, caller_principal_id=caller_principal_id, abort_check=abort_check,
                        session_id=session_id, origin_session_reset_gen=origin_session_reset_gen,
                    ))
                if mode == "RESUME_TASK":
                    is_adm_u = str(caller_role or "user").strip().lower() == "admin"
                    own_pred_u = None if is_adm_u else (lambda f: self._caller_owns_frame(caller_role, caller_principal_id, f))
                    frame = self.bb.find_matching_resumable_frame(control_text, include_dormant=True, frame_predicate=own_pred_u)
                    if frame is None and not is_adm_u:
                        foreign_fr = self.bb.find_matching_resumable_frame(control_text, include_dormant=True)
                        if foreign_fr is not None and not self._caller_owns_frame(caller_role, caller_principal_id, foreign_fr):
                            return {"ok": False, "forbidden": True, "mode": "RESUME_FORBIDDEN", "error": "无权恢复其他用户的暂停任务", "reply": "抱歉，只能恢复您自己的暂停任务。", "dag": self.get_dag_snapshot(caller_role, caller_principal_id)}
                    if frame is not None:
                        res_r = self._execute_resume_frame(
                            frame,
                            trigger_utterance=control_text,
                            auto=False,
                            expected_reset_gen=my_reset_gen,
                            expected_seq=my_seq,
                            caller_role=caller_role,
                            caller_principal_id=caller_principal_id,
                            session_id=session_id,
                            origin_session_reset_gen=origin_session_reset_gen,
                            abort_check=abort_check,
                            stop_token=turn_stop_token,
                        )
                        return finish_shortcut(res_r, advances_seq=True, wait_for_control=True)
                    if not self._is_stale(orig_ep) and not self._is_abort_triggered(abort_check):
                        reply_nf = "当前没有找到与您描述相符的暂停任务，请问需要重新开始执行吗？"
                        self.bb.emit_proactive(
                            "ACK", reply_nf, priority="P1", expected_reset_gen=my_reset_gen,
                            meta={
                                "mode": "RESUME_NOT_FOUND", "scoped_to_requester": True,
                                "target_role": caller_role, "target_principal_id": caller_principal_id,
                                "target_session_id": session_id, "target_session_reset_gen": origin_session_reset_gen,
                                "reset_generation": my_reset_gen,
                            },
                        )
                        return finish_shortcut({
                            "ok": True, "mode": "RESUME_NOT_FOUND", "reply": reply_nf,
                            "dag": self.get_dag_snapshot(caller_role, caller_principal_id),
                        })
            return {"ok": False, "dropped": "stale_or_reset"}

        def prepare_planning() -> None:
            self.bb.purge_expired_frames()
            # An admitted unrelated command dismisses the caller's unanswered resume prompt.
            if has_awaiting:
                is_admin = str(caller_role or "user").strip().lower() == "admin"
                owns_frame = None if is_admin else (lambda f: self._caller_owns_frame(caller_role, caller_principal_id, f))
                demoted = self.bb.demote_awaiting_frames_to_dormant(
                    frame_predicate=owns_frame, expected_reset_gen=my_reset_gen,
                )
                for frame in demoted:
                    self.bb.add_trace("RESUME_DEMOTED", f"💤 用户未理会恢复追问，帧 {frame.frame_id} 降级为 DORMANT 不再反复追问")

        # 2. Launch merged streaming planning & execution
        if needs_async_planner:
            ack_ev = threading.Event()
            out_box: dict[str, Any] = {}

            def _runner() -> None:
                try:
                    res = self._run_merged_turn(
                        clean,
                        my_seq,
                        orig_ep,
                        active_summary,
                        ack_ev,
                        out_box,
                        my_reset_gen=my_reset_gen,
                        origin=origin,
                        speaker_person_id=speaker_person_id,
                        present_person_ids=present_person_ids,
                        speaker_context_stale=speaker_context_stale,
                        caller_role=caller_role,
                        caller_principal_id=caller_principal_id,
                        session_id=session_id,
                        turn_id=my_turn_id,
                        origin_session_reset_gen=origin_session_reset_gen,
                        abort_check=abort_check,
                        stop_token=turn_stop_token,
                    )
                    out_box.setdefault("result", res)
                except Exception as exc:
                    self.bb.add_trace("PLAN_RUNNER_ERR", f"⚠️ 规划执行线程异常: {exc}")
                    out_box.setdefault("result", {"ok": False, "error": str(exc), "dag": self.get_dag_snapshot()})
                finally:
                    with self._state_lock:
                        self._active_turn_owners.pop(my_turn_id, None)
                        self._active_async_planners.discard(my_turn_id)
                    ack_ev.set()

            started = False
            try:
                prepare_planning()
                with self._state_lock:
                    if not admission_is_current_locked():
                        return {"ok": False, "dropped": "reset_before_utterance"}
                    try:
                        self._spawn_tracked_thread(_runner, name=f"plan-seq{my_turn_id}")
                    except Exception:
                        return {"ok": False, "error": "planning_worker_unavailable"}
                    started = True
            finally:
                if not started:
                    with self._state_lock:
                        self._active_turn_owners.pop(my_turn_id, None)
                        self._active_async_planners.discard(my_turn_id)
            if wait_ack_timeout > 0.0:
                ack_ev.wait(timeout=wait_ack_timeout)
            else:
                return {"ok": True, "reply": "", "queued": True, "seq": my_seq, "dag": self.get_dag_snapshot()}
            return out_box.get("ack_return") or out_box.get("result") or {"ok": True, "reply": "", "dag": self.get_dag_snapshot()}

        with self._state_lock:
            if not admission_is_current_locked():
                return {"ok": False, "dropped": "reset_before_utterance"}
        prepare_planning()
        res = self._run_merged_turn(
            clean,
            my_seq,
            orig_ep,
            active_summary,
            None,
            None,
            my_reset_gen=my_reset_gen,
            origin=origin,
            speaker_person_id=speaker_person_id,
            present_person_ids=present_person_ids,
            speaker_context_stale=speaker_context_stale,
            caller_role=caller_role,
            caller_principal_id=caller_principal_id,
            session_id=session_id,
            turn_id=my_turn_id,
            origin_session_reset_gen=origin_session_reset_gen,
            abort_check=abort_check,
            stop_token=turn_stop_token,
        )
        if epoch := res.get("epoch_id"):
            completion = self._wait_for_utterance_completion(
                epoch, wait_timeout,
                caller_role=caller_role, caller_principal_id=caller_principal_id, abort_check=abort_check,
                include_command_completion=include_command_completion,
            )
            return {**res, **completion, "dag": self.get_dag_snapshot()}
        return res

    def execute_proactive_tasks(
        self,
        goal_text: str,
        compiled_tasks: Sequence[dict[str, Any]],
        *,
        async_mode: bool = True,
        wait_timeout: float = 20.0,
        origin: str = "proactive_act",
        expected_reset_gen: Optional[int] = None,
        proactive_auth: Optional[dict[str, Any]] = None,
        caller_role: Optional[str] = None,
        caller_principal_id: Optional[str] = None,
        session_id: Optional[str] = None,
        origin_session_reset_gen: Optional[int] = None,
        abort_check: Optional[Callable[[], bool]] = None,
        _expected_control_fence: Optional[tuple[int, int, int]] = None,
    ) -> dict[str, Any]:
        """Queue pre-compiled tasks without preempting active user work."""
        control_followup = _expected_control_fence is not None
        pa_meta = dict(proactive_auth) if isinstance(proactive_auth, dict) else None
        clock_playback = bool(((pa_meta or {}).get("context") or {}).get("scheduled_playback_day"))
        term_cb = pa_meta.pop("on_terminal_receipt", None) if isinstance(pa_meta, dict) else None
        def _abort_cb(reason: str) -> None:
            if callable(term_cb):
                try:
                    term_cb(False, reason)
                except Exception:
                    pass
        tasks = [dict(t) for t in (compiled_tasks or []) if isinstance(t, dict) and t.get("tool")]
        if not tasks:
            _abort_cb("empty_proactive_tasks")
            return {"ok": False, "error": "empty_proactive_tasks", "dag": self.get_dag_snapshot()}
        if len(tasks) > MAX_EPOCH_NODES:
            _abort_cb("task_queue_full")
            return {"ok": False, "error": "task_queue_full"}
        allowed_origin_tools = _allowed_tools_for_origin(origin)
        if origin == "proposal_resolve" and any(str(task["tool"]).strip() not in allowed_origin_tools for task in tasks):
            _abort_cb("proposal_tool_not_authorized")
            return {"ok": False, "error": "proposal_tool_not_authorized"}

        eff_pa_pid = str(caller_principal_id if caller_principal_id is not None else ((pa_meta or {}).get("owner_principal_id") or "")).strip()
        raw_pa_role = str(caller_role if caller_role is not None else ((pa_meta or {}).get("owner_principal_role") or ("user" if eff_pa_pid else "admin"))).strip().lower()
        eff_pa_role = "admin" if raw_pa_role == "admin" else "user"
        eff_pa_sid = str(session_id if session_id is not None else ((pa_meta or {}).get("session_id") or "")).strip()

        prefix = f"pa_{uuid.uuid4().hex[:4]}_"
        id_map: dict[str, str] = {}
        for i, t in enumerate(tasks):
            raw_id = str(t.get("id") or f"t{i + 1}")
            id_map[raw_id] = f"{prefix}{raw_id}"

        if pa_meta is not None:
            pa_meta = {**pa_meta, "owner_principal_id": eff_pa_pid}
        batch_id = f"pab_{uuid.uuid4().hex[:8]}"
        if callable(term_cb):
            pa_meta = {**(pa_meta or {}), "_batch_id": batch_id, "owner_principal_id": eff_pa_pid}
        affected_leases = set().union(*(affected_lease_names(str(task["tool"]), task.get("args") or {}) for task in tasks))

        spliced = False
        target_ep = 0
        if isinstance(pa_meta, dict) and not pa_meta.get("read_only_safe"):
            cur_gv = self.wg.get_autonomy_grant_version() if hasattr(self.wg, "get_autonomy_grant_version") else 0
            if cur_gv != int(pa_meta.get("grant_version", -1)):
                _abort_cb("autonomy_grant_revoked")
                return {"ok": False, "dropped": "autonomy_grant_revoked", "dag": self.get_dag_snapshot()}
        snapshot_owners = self._snapshot_owner_ids(eff_pa_role, eff_pa_pid)
        with self._state_lock:
            if self._is_abort_triggered(abort_check):
                _abort_cb("session_reset_before_act")
                return {"ok": False, "dropped": "session_reset_before_act"}
            if self._resetting or (expected_reset_gen is not None and (int(self._reset_gen) != int(expected_reset_gen) or int(self.bb.get_reset_generation()) != int(expected_reset_gen))):
                _abort_cb("reset_before_act")
                return {"ok": False, "dropped": "reset_before_act", "dag": self.get_dag_snapshot()}
            if control_followup and (
                self._stop_flag
                or _expected_control_fence != (self.epoch_id, self._utterance_seq, self._turn_seq)
            ):
                return {"ok": False, "dropped": "stale_control_followup"}
            if self.epoch_id > 0 and self.epoch_id in (
                self._react_thinking_epoch, self._finalizing_epoch, self._retiring_session_epoch,
            ):
                _abort_cb("react_thinking_busy")
                return {"ok": False, "dropped": "react_thinking_busy", "dag": self.get_dag_snapshot()}
            if self.cleanup.blocking_leases(affected_leases, eff_pa_role, eff_pa_pid, non_preemptive=True):
                _abort_cb("persistent_lease_busy")
                return {"ok": False, "dropped": "persistent_lease_busy", "dag": self.get_dag_snapshot(eff_pa_role, eff_pa_pid, owned_person_ids=snapshot_owners)}
            cur_rgen_pa = self._reset_gen
            cur_mrgen_pa = self.wg.get_reset_epoch_generation_fast() if hasattr(self.wg, "get_reset_epoch_generation_fast") else 1
            has_live = (
                any(n.status in ("PENDING", "RUNNING") for n in self.nodes.values())
                or self._streaming_open
                or (self._react_thinking_epoch == self.epoch_id and self.epoch_id > 0)
            )
            if clock_playback and (
                has_live or self._active_turn_owners or self.cleanup.has_active_leases()
                or any(node.worker_active for node in self.nodes.values())
            ):
                _abort_cb("scheduled_playback_busy")
                return {"ok": False, "dropped": "scheduled_playback_busy"}
            if self._user_epoch_in_flight == self.epoch_id and self.epoch_id > 0 and (not has_live or self._epoch_summarized == self.epoch_id):
                _abort_cb("react_thinking_busy")
                return {"ok": False, "dropped": "react_thinking_busy", "dag": self.get_dag_snapshot()}
            if has_live and self.epoch_id > 0 and self._epoch_summarized != self.epoch_id:
                _ep_cur_o = str(self._epoch_owners.get(self.epoch_id, self._epoch_caller_principal_id or "") or "").strip()
                _ep_cur_r = str(self._epoch_caller_roles.get(self.epoch_id, self._epoch_caller_role) or "user").strip().lower()
                _splice_forbidden = False
                if control_followup:
                    _splice_forbidden = self._has_foreign_active_epoch_locked(eff_pa_role, eff_pa_pid)
                elif eff_pa_role != "admin":
                    if _ep_cur_o and not self._caller_owns_principal(eff_pa_role, eff_pa_pid, _ep_cur_o):
                        _splice_forbidden = True
                    elif (not _ep_cur_o) and _ep_cur_r == "admin":
                        _splice_forbidden = True
                elif bool(_ep_cur_o) and ((not eff_pa_pid) or eff_pa_pid != _ep_cur_o):
                    _splice_forbidden = True
                if _splice_forbidden:
                    _abort_cb("foreign_epoch_active")
                    return {"ok": False, "dropped": "foreign_epoch_active", "dag": self.get_dag_snapshot(eff_pa_role, eff_pa_pid, owned_person_ids=snapshot_owners)}
                if not self._reserve_epoch_capacity_locked(tasks):
                    _abort_cb("task_queue_full")
                    return {"ok": False, "error": "task_queue_full"}
                target_ep = self.epoch_id
                spliced = True
            else:
                prior_keep = self.cleanup.get_keep_alive()
                if control_followup:
                    prior_keep.update(self.cleanup.snapshot()["active_leases"])
                self.epoch_id += 1
                target_ep = self.epoch_id
                self.hal.advance_epoch(target_ep)
                self.cleanup.advance_epoch(target_ep)
                self.nodes.clear()
                self.node_order.clear()
                self.epoch_utterance = str(goal_text or "主动执行")
                self._epoch_origin = str(origin or "proactive_act")
                self._epoch_speaker_id = ""
                self._epoch_speaker_context_stale = None
                self._epoch_reset_gen = cur_rgen_pa
                self._epoch_mem_reset_gen = cur_mrgen_pa
                self._epoch_caller_role = eff_pa_role
                self._epoch_caller_principal_id = eff_pa_pid
                self._epoch_session_id = eff_pa_sid
                self._epoch_session_reset_gen = origin_session_reset_gen
                self._epoch_abort_check = abort_check
                self._record_epoch_owner_locked(target_ep, eff_pa_pid, eff_pa_role)
                self._epoch_proactive_auth = dict(pa_meta) if isinstance(pa_meta, dict) else None
                self._epoch_stop_token = int(self.hal.get_chassis_stop_token()) if hasattr(self.hal, "get_chassis_stop_token") else 0
                self._epoch_present_persons = []
                self.epoch_rejected.clear()
                self._epoch_summarized = 0
                self._epoch_needs_observe = False
                self._epoch_react_round = 1
                self._epoch_visited_rooms.clear()
                self._epoch_round_history.clear()
                self._epoch_resumed_from_frame_id = ""
                self._epoch_suppress_resume_arbiter = True
                self._hold_launch_epoch = 0
                self._react_thinking_epoch = 0
                self._streaming_open = False
                self._get_or_create_epoch_event_locked(target_ep).clear()
                if prior_keep:
                    self.cleanup.set_keep_alive(prior_keep, epoch_id=target_ep)

            created_nids: set[str] = set()
            for i, t in enumerate(tasks):
                raw_id = str(t.get("id") or f"t{i + 1}")
                t2 = dict(t)
                t2["id"] = id_map[raw_id]
                t2["depends_on"] = [id_map[d] for d in (t.get("depends_on") or []) if d in id_map]
                node = self._make_dag_node(
                    t2,
                    i,
                    target_ep,
                    utterance=str(goal_text or "主动执行"),
                    reset_generation=cur_rgen_pa,
                    caller_role=eff_pa_role,
                    caller_principal_id=eff_pa_pid,
                    proactive_auth=pa_meta,
                    origin_proactive=not control_followup,
                    lease_batch_id="" if control_followup else batch_id,
                    mem_reset_generation=cur_mrgen_pa,
                    origin_session_id=eff_pa_sid,
                    origin=str(origin or "user") if control_followup else "proactive_act",
                    abort_check=abort_check,
                )
                self.nodes[node.id] = node
                self.node_order.append(node.id)
                created_nids.add(node.id)
            if callable(term_cb):
                self._pa_batches[batch_id] = {"node_ids": created_nids, "terminal": {}, "cb": term_cb, "invoked": False}

        if control_followup:
            self.bb.add_trace("APPEND_QUEUE", f"任务控制后追加提醒(ep={target_ep})")
            return {"ok": True, "epoch_id": target_ep}
        self.bb.add_trace(
            "PROACTIVE_ACT_EXEC",
            f"🤖 非抢占执行已授权主动任务(ep={target_ep}, spliced={spliced}): {[t['tool'] for t in tasks]}",
        )
        out = {
            "ok": True,
            "mode": "PROACTIVE_ACT_SPLICED" if spliced else "PROACTIVE_ACT",
            "epoch_id": target_ep,
            "spliced": spliced,
            "dag": self.get_dag_snapshot(),
        }
        if not async_mode:
            final = self.wait_until_idle(timeout=wait_timeout, expected_epoch=target_ep)
            out["final"] = final
            out["dag"] = self.get_dag_snapshot()
        return out

    def _execute_cancel_all(
        self,
        utterance: str,
        *,
        expected_reset_gen: Optional[int] = None,
        expected_seq: Optional[int] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        abort_check: Optional[Callable[[], bool]] = None,
        session_id: str = "",
        origin_session_reset_gen: Optional[int] = None,
        expected_stop_fence: Optional[tuple[int, int, int, int]] = None,
    ) -> dict[str, Any]:
        is_admin = str(caller_role or "user").strip().lower() == "admin"
        own_pred = None if is_admin else (lambda f: self._caller_owns_frame(caller_role, caller_principal_id, f))
        snapshot_owners = self._snapshot_owner_ids(caller_role, caller_principal_id)
        with self._state_lock:
            if (
                self._resetting
                or self._is_abort_triggered(abort_check)
                or (expected_reset_gen is not None and int(expected_reset_gen) != self._reset_gen)
                or (expected_seq is not None and int(expected_seq) < self._utterance_seq)
            ):
                return {"ok": False, "dropped": "stale_or_reset", "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners)}
            if expected_stop_fence is not None and expected_stop_fence != (
                self.epoch_id, self._utterance_seq, self._turn_seq, self.hal.get_chassis_stop_token(),
            ):
                return {"ok": False, "dropped": "stop_superseded", "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners)}
            if self._has_foreign_active_epoch_locked(caller_role, caller_principal_id):
                return {"ok": False, "forbidden": True, "mode": "CANCEL_FORBIDDEN", "error": "无权取消其他用户的任务", "reply": "抱歉，只能取消您自己发起的任务。", "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners)}
            if not is_admin:
                active_ls_c = set(self.cleanup.snapshot().get("active_leases") or ())
                has_own_leases = any(self.cleanup.is_lease_owned_by(ln, caller_role, caller_principal_id) for ln in active_ls_c)
                has_foreign_leases = self.cleanup.has_foreign_lease(active_ls_c, caller_role, caller_principal_id)
                has_own_live = bool([n for n in self.nodes.values() if n.status in ("PENDING", "RUNNING")] or has_own_leases)
                all_frames = self.bb.list_active_task_frames(read_only=True)
                has_own_frames = any(self._caller_owns_frame(caller_role, caller_principal_id, fr) for fr in all_frames)
                has_foreign_frames = any(not self._caller_owns_frame(caller_role, caller_principal_id, fr) for fr in all_frames)
                if (has_foreign_frames or has_foreign_leases) and (not has_own_live) and (not has_own_frames):
                    return {"ok": False, "forbidden": True, "mode": "CANCEL_FORBIDDEN", "error": "无权取消其他用户的暂停任务", "reply": "抱歉，只能取消您自己的任务。", "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners)}
            self._utterance_seq += 1
            cur_rgen = self._reset_gen
            admitted_turn = self._turn_seq
            old_ep = self.epoch_id
            self.epoch_id += 1
            new_ep = self.epoch_id
            self.hal.advance_epoch(new_ep)
            self.cleanup.advance_epoch(new_ep)
            _ca_notify: list[DAGNode] = []
            for n in self.nodes.values():
                if n.status in ("PENDING", "RUNNING"):
                    n.status = "CANCELLED"
                    n.ended_at = time.time()
                    self._signal_node_cancel(n.epoch_id, n.id)
                    _ca_notify.append(n)
            self._signal_epoch_done_locked(old_ep, {"epoch_id": old_ep, "cancelled": True})
            self.nodes.clear()
            self.node_order.clear()
            self.epoch_utterance = utterance
            self.epoch_rejected.clear()
            self._streaming_open = False
            self._streaming_open_epoch = 0
            session_meta = self._set_control_epoch_owner_locked(
                caller_role, caller_principal_id, session_id, origin_session_reset_gen, abort_check,
            )
            self._epoch_summarized = new_ep
            self._epoch_suppress_resume_arbiter = True
            self._hold_launch_epoch = 0
            self._react_thinking_epoch = 0
            self._user_epoch_in_flight = 0
        for _cn in _ca_notify:
            self._notify_pa_node_terminal(_cn)
        self._sweep_temp_lights(min_ep_exclusive=new_ep + 1)

        def cleanup_is_current() -> bool:
            # The blackboard calls this under its mutation lock. Read only published epoch state.
            return (
                not self._stop_flag and not self._resetting and self.epoch_id == new_ep
                and (expected_stop_fence is None or self._turn_seq == admitted_turn)
            )

        # Atomically clear ALL pending resumable frames (including DORMANT) and suspended goals if not already superseded
        if cleanup_is_current():
            self.bb.cancel_all_goals_and_frames(
                reason="用户执行全部取消(CANCEL_ALL)", frame_predicate=own_pred,
                caller_role=caller_role, caller_principal_id=caller_principal_id,
                expected_reset_gen=cur_rgen,
                can_cancel=cleanup_is_current,
            )
        remaining_frames = self.bb.list_active_task_frames(read_only=True) if not is_admin else []
        active_now = set(self.cleanup.snapshot().get("active_leases") or ())
        foreign_leases: set[str] = set()
        for rf in remaining_frames:
            foreign_leases.update(self._leases_owned_by_frame(rf))
        if not is_admin:
            for ln_c in active_now:
                if not self.cleanup.is_lease_owned_by(ln_c, caller_role, caller_principal_id):
                    foreign_leases.add(ln_c)
        if expected_stop_fence is None and (is_admin or "following" not in foreign_leases):
            self.hal.stop_motion(reason="cancel_all", epoch_id=new_ep)
        if cleanup_is_current() and (is_admin or "fitness_running" not in foreign_leases):
            self.hal.fitness_stop(epoch_id=new_ep)
        follow_stop_fence = {"expected_stop_token": expected_stop_fence[-1]} if expected_stop_fence is not None else {}
        if foreign_leases:
            cleaned = self.cleanup.release_unused(active_now & foreign_leases, reason="cancel_all_scoped", max_epoch=new_ep, fence_epoch=new_ep, is_stale=lambda: not cleanup_is_current(), **follow_stop_fence)
        else:
            cleaned = self.cleanup.release_all(reason="cancel_all", max_epoch=new_ep, fence_epoch=new_ep, is_stale=lambda: not cleanup_is_current(), **follow_stop_fence)
        reply = "好的，已经全部停下并收好设备了。" if cleaned else "好的，已经停下来了。"
        with self._state_lock:
            publish_ack = cleanup_is_current()
            if publish_ack:
                self.bb.set_task_state("IDLE", "已取消全部任务")
        if publish_ack:
            self.bb.emit_proactive("ACK", reply, priority="P1", epoch_id=new_ep, meta={**session_meta, "mode": "CANCEL_ALL"}, expected_reset_gen=cur_rgen)
        return {"ok": True, "mode": "CANCEL_ALL", "epoch_id": new_ep, "reply": reply, "cleaned": cleaned, "dag": self.get_dag_snapshot(caller_role, caller_principal_id)}

    @staticmethod
    def _match_nodes_for_domain(
        nodes: dict[str, DAGNode],
        utterance: str,
        *,
        cancel_node_ids: Sequence[str] = (),
        target_domain: str = "",
    ) -> list[str]:
        explicit_ids = [str(i) for i in (cancel_node_ids or []) if str(i) in nodes]
        if explicit_ids:
            return explicit_ids

        dom = str(target_domain or "").strip().lower()
        u = str(utterance or "")
        if not dom:
            if re.search(r"(猫|豆豆|宠物|找猫).{0,6}(别找|不找|停|取消)|(?:别找|不找).{0,4}(猫|豆豆|宠物)", u):
                dom = "pet"
            elif re.search(r"(灯).{0,6}(别开|别关|不开|不关|取消)|(?:别开|别关|不用开).{0,4}灯", u):
                dom = "light"
            elif re.search(r"(翻页|PPT|ppt).{0,6}(别|停|取消)|(?:别翻页|先别翻|停在这一页)", u):
                dom = "ppt"
            elif re.search(r"(电影|播放).{0,6}(别放|不看|停|取消)|(?:别放|不看).{0,4}电影", u):
                dom = "media"
            elif re.search(r"(俯卧撑|深蹲|引体|运动|计数).{0,6}(别|不|停|取消)", u):
                dom = "fitness"
            elif re.search(r"(跟着|跟随).{0,6}(别|不|停|取消)|(?:别跟|不用跟)", u):
                dom = "follow"
            elif re.search(r"(导航|去|走).{0,6}(别|不|停|取消)|(?:别导了|不去了|先停导航|别去了|别去|不用去|不要去)", u):
                dom = "nav"

        target_tools = _PARTIAL_CANCEL_DOMAIN_TOOLS.get(dom)
        if not target_tools:
            return []

        matched: list[str] = [
            nid for nid, n in nodes.items()
            if n.status in ("PENDING", "RUNNING") and n.tool in target_tools
        ]
        # If cancelling navigation and utterance names a specific room, narrow to matching nav nodes when possible
        if dom == "nav" and len(matched) > 1:
            room_matched = [
                nid for nid in matched
                if str((nodes[nid].args or {}).get("room_name") or "").strip()
                and str((nodes[nid].args or {}).get("room_name") or "").strip() in u
            ]
            if room_matched:
                matched = room_matched
        # If cancelling pet search, also cancel a navigate_to_room node whose ONLY dependents are the cancelled pet nodes!
        if dom == "pet" and matched:
            matched_set = set(matched)
            for nid, n in nodes.items():
                if n.tool == "navigate_to_room" and n.status in ("PENDING", "RUNNING"):
                    dependents = [other.id for other in nodes.values() if nid in other.depends_on]
                    if dependents and all(d in matched_set for d in dependents):
                        matched.append(nid)
        return matched

    def _execute_partial_cancel(
        self,
        utterance: str,
        *,
        cancel_node_ids: Sequence[str] = (),
        target_domain: str = "",
        expected_reset_gen: Optional[int] = None,
        expected_seq: Optional[int] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        session_id: str = "",
        origin_session_reset_gen: Optional[int] = None,
        abort_check: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        """Cancel ONLY targeted sub-branch nodes without advancing epoch or disturbing unaffected tasks/leases."""
        cancelled_tools: list[str] = []
        cancelled_ids: list[str] = []
        remaining_live: list[str] = []
        target_domain = str(target_domain or "").strip().lower()
        domain_selection = not cancel_node_ids or self.planner.named_node_cancel_domain(utterance) == target_domain
        lease_target = {"follow": "following", "media": "media_playing"}.get(target_domain)
        lease_release = None
        cancelled_stream = False
        now = time.time()
        snapshot_owners = self._snapshot_owner_ids(caller_role, caller_principal_id)

        with self._state_lock:
            if (
                self._resetting
                or self._is_abort_triggered(abort_check)
                or (expected_reset_gen is not None and int(expected_reset_gen) != self._reset_gen)
                or (expected_seq is not None and int(expected_seq) < self._utterance_seq)
            ):
                return {"ok": False, "dropped": "stale_or_reset", "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners)}
            if self._has_foreign_active_epoch_locked(caller_role, caller_principal_id):
                return {"ok": False, "forbidden": True, "mode": "PARTIAL_CANCEL_FORBIDDEN", "error": "无权取消其他用户的任务步骤", "reply": "抱歉，只能取消您自己发起的任务步骤。", "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners)}
            cur_ep = self.epoch_id
            cur_rgen = self._reset_gen
            cur_seq = self._utterance_seq
            cur_turn = self._turn_seq
            target_tools = _PARTIAL_CANCEL_DOMAIN_TOOLS.get(target_domain)
            stream_scope = self._open_stream_cancel_scope_locked()
            if domain_selection and target_tools and stream_scope is not None:
                stream_scope.update(target_tools)
                cancelled_stream = True
            if lease_target and domain_selection:
                candidate = self.cleanup.snapshot_lease_instance(lease_target)
                if candidate and (str(caller_role).lower() == "admin" or candidate[0][2] in snapshot_owners):
                    lease_release = candidate
            nodes_in_scope = self.nodes
            if str(caller_role or "user").strip().lower() != "admin":
                nodes_in_scope = {
                    nid: node for nid, node in self.nodes.items()
                    if node.caller_principal_id in snapshot_owners
                    or (not node.caller_principal_id and self._node_shares_epoch_context_locked(node))
                }
            target_ids = self._match_nodes_for_domain(
                nodes_in_scope, utterance, cancel_node_ids=cancel_node_ids, target_domain=target_domain,
            )
            _pc_notify: list[DAGNode] = []
            for nid in target_ids:
                n = self.nodes.get(nid)
                if not n or n.status not in ("PENDING", "RUNNING"):
                    continue
                n.status = "CANCELLED"
                n.ended_at = now
                n.error = "局部取消(PARTIAL_CANCEL)"
                self._signal_node_cancel(n.epoch_id, n.id)
                _pc_notify.append(n)
                cancelled_ids.append(nid)
                cancelled_tools.append(n.tool)
            for nid, n in nodes_in_scope.items():
                if n.status in ("PENDING", "RUNNING"):
                    remaining_live.append(f"{nid}:{n.tool}")
            has_live_work = any(n.status in ("PENDING", "RUNNING") for n in self.nodes.values())
            if cancelled_ids and not has_live_work and cur_ep > 0 and not self._streaming_open:
                # The scheduler waits for cancelled workers to settle before doing terminal cleanup.
                self._partial_cancel_pending = (cur_ep, list(cancelled_ids))

        for _pn in _pc_notify:
            self._cancel_node_execution(_pn)
            self._notify_pa_node_terminal(_pn)

        stopped_lease = []
        if lease_target and lease_release:
            instance, serial = lease_release

            def cancel_is_current() -> bool:
                return (
                    not self._stop_flag and not self._resetting
                    and self.epoch_id == cur_ep and self._reset_gen == cur_rgen
                    and self._utterance_seq == cur_seq and self._turn_seq == cur_turn
                    and not self._is_abort_triggered(abort_check)
                )

            stopped_lease = self.cleanup.release_instances(
                {lease_target: instance}, reason="partial_cancel", fence_epoch=cur_ep,
                is_stale=lambda: not cancel_is_current(),
                expected_serials={lease_target: serial}, can_commit=cancel_is_current,
            )
            if lease_target == "following":
                self._clear_idle_follow_state()

        self.bb.add_trace(
            "DAG_PARTIAL_CANCEL",
            f"✂️ 局部取消: cancelled={cancelled_ids} ({cancelled_tools}) | remaining={remaining_live} | leases={self.cleanup.snapshot()['active_leases']}",
        )
        if cancelled_ids or stopped_lease:
            kept_note = "，其余任务和当前设备状态保持不变。" if (remaining_live or self.cleanup.snapshot()["active_leases"]) else "。"
            reply = f"好的，已经帮您取消这部分操作{kept_note}"
        elif cancelled_stream:
            reply = "好的，我会跳过这轮中的这类操作。"
        elif target_domain in ("nav", "fitness", "record", "follow", "media"):
            reply = "当前没有找到可取消的这类任务。"
        else:
            reply = "好的，当前画面和状态我为您保持不变。"
        self.bb.emit_proactive(
            "ACK", reply, priority="P1", epoch_id=cur_ep, expected_reset_gen=cur_rgen,
            authorization_check=lambda: not self._is_abort_triggered(abort_check),
            meta={
                "mode": "PARTIAL_CANCEL", "cancelled_ids": cancelled_ids, "scoped_to_requester": True,
                "target_principal_id": caller_principal_id, "target_role": caller_role,
                "target_session_id": session_id, "target_session_reset_gen": origin_session_reset_gen,
            },
        )
        return {
            "ok": True,
            "mode": "PARTIAL_CANCEL",
            "epoch_id": cur_ep,
            "cancelled_ids": cancelled_ids,
            "remaining_live": remaining_live,
            "active_leases": self.cleanup.snapshot()["active_leases"],
            "reply": reply,
            "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners),
        }

    def _finalize_partial_cancel(self, ep: int, cancelled_ids: list[str]) -> None:
        try:
            self._sweep_temp_lights(exact_ep=ep)
            self.cleanup.release_unused(
                self.cleanup.get_keep_alive(), reason="partial_cancel_all", max_epoch=ep,
                fence_epoch=ep, is_stale=lambda: self._is_stale(ep),
            )
            with self._state_lock:
                if not self._is_stale(ep):
                    paused = any(f.status in ("SUSPENDED", "AWAITING_CONFIRM") for f in self.bb.iter_active_task_frames())
                    if self.bb.get_task_state() != "FOLLOWING_USER" or not self.hal.is_moving():
                        self.bb.set_task_state("PAUSED" if paused else "IDLE", "")
                    self._signal_epoch_done_locked(ep, {"epoch_id": ep, "partial_cancelled_all": True, "cancelled_ids": cancelled_ids})
        finally:
            with self._state_lock:
                if self._partial_cancel_pending is not None and self._partial_cancel_pending[0] == ep:
                    self._partial_cancel_pending = None

    def _execute_modify_in_place(
        self,
        utterance: str,
        *,
        cancel_node_ids: Sequence[str] = (),
        update_params: Optional[dict[str, Any]] = None,
        patch_tasks: Sequence[dict[str, Any]] = (),
        target_domain: str = "",
        orig_ep: int = 0,
        expected_reset_gen: Optional[int] = None,
        expected_seq: Optional[int] = None,
        origin: str = "user",
        caller_role: str = "admin",
        caller_principal_id: str = "",
        turn_stop_token: Optional[int] = None,
        session_id: str = "",
        origin_session_reset_gen: Optional[int] = None,
        abort_check: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        """In-place DAG hot-patch preserving DONE nodes and active reusable leases (zero needless restart)."""
        hw_snap = self.hal.get_hardware_snapshot().to_dict()
        iot_devs = self.hal.list_iot_devices()
        upd = dict(update_params or {})
        hot_updated: list[str] = []
        hot_scheduled: list[str] = []
        hot_update_failed = False
        cancelled_ids: list[str] = []
        patched_ids: list[str] = []
        preserved_done_ids: list[str] = []
        reused_pre: list[str] = []
        snapshot_owners = self._snapshot_owner_ids(caller_role, caller_principal_id)

        with self._state_lock:
            if (
                self._resetting
                or self._is_abort_triggered(abort_check)
                or (expected_reset_gen is not None and int(expected_reset_gen) != self._reset_gen)
                or (expected_seq is not None and int(expected_seq) < self._utterance_seq)
            ):
                return {"ok": False, "dropped": "stale_or_reset", "dag": self.get_dag_snapshot()}
            if self._has_foreign_active_epoch_locked(caller_role, caller_principal_id):
                return {"ok": False, "forbidden": True, "mode": "MODIFY_FORBIDDEN", "error": "无权修改其他用户运行中的任务", "reply": "抱歉，不能修改其他用户正在执行的任务。", "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners)}
            if orig_ep and self.epoch_id != orig_ep:
                return {"ok": False, "stale": True, "reason": "epoch_changed", "epoch_id": self.epoch_id, "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners)}
            expected_ep = orig_ep or self.epoch_id

        # 1) Hot parameter update on running fitness_counter (e.g. "改成10个" -> zero reset!)
        if "target_count" not in upd:
            target_count = parse_fitness_target_edit(utterance)
            if target_count is not None:
                upd["target_count"] = target_count
        if upd.get("target_count") is not None and hasattr(self.hal, "fitness_update_target"):
            new_t = safe_int(upd.get("target_count"), 5, lo=1, hi=50)

            def edit_is_current() -> bool:
                # The HAL invokes this at commit while its own lock is held.
                return (
                    self.epoch_id == expected_ep and not self._resetting
                    and not self._is_abort_triggered(abort_check)
                )

            with self._state_lock:
                if self._is_abort_triggered(abort_check):
                    return {"ok": False, "dropped": "session_reset"}
                if self.epoch_id != expected_ep:
                    return {"ok": False, "stale": True, "reason": "epoch_changed", "epoch_id": self.epoch_id, "dag": self.get_dag_snapshot()}
                pending_fit = [n for n in self.nodes.values() if n.tool == "fitness_counter" and n.status == "PENDING"]
                running_fit = [n for n in self.nodes.values() if n.tool == "fitness_counter" and n.status == "RUNNING"]
                edit = _FitnessTargetEdit(
                    self._fitness_edit_seq + 1, new_t, (caller_role, caller_principal_id, session_id), edit_is_current,
                )
                run_node = running_fit[0] if running_fit else None
                supports_start_target = getattr(self.hal, "supports_fitness_start_target", False)
                if supports_start_target:
                    nodes_to_stage = pending_fit + ([run_node] if run_node is not None else [])
                    staged_edits = [(node, node.fitness_edits_with(edit)) for node in nodes_to_stage]
                    if any(len(edits) > MAX_FITNESS_EDIT_SESSIONS for _, edits in staged_edits):
                        return {
                            "ok": False, "mode": "MODIFY_IN_PLACE", "error": "fitness_edit_capacity",
                            "reply": "当前待应用的计数调整已满，暂时无法接受这次调整。",
                            "dag": self.get_dag_snapshot(caller_role, caller_principal_id, owned_person_ids=snapshot_owners),
                        }
                    for node, edits in staged_edits:
                        # Publish an immutable snapshot for readers holding the HAL lock.
                        node.fitness_target_edits = edits
                elif abort_check is None:
                    for pfn in pending_fit:
                        pfn.args["target_count"] = new_t
                self._fitness_edit_seq = edit.sequence
                if pending_fit and supports_start_target:
                    hot_scheduled.append(f"fitness_counter.target_count={new_t}")
                elif pending_fit and abort_check is None:
                    hot_updated.append(f"fitness_counter.target_count={new_t}")
            if run_node is not None:
                run_rid = run_node.fitness_run_id
                try:
                    rc_up = self.hal.fitness_update_target(  # type: ignore[attr-defined]
                        new_t, epoch_id=expected_ep, expected_run_id=run_rid or None, edit_seq=edit.sequence,
                        **({"can_commit": lambda _actuators: edit_is_current()} if abort_check is not None else {}),
                    )
                except TypeError:
                    if abort_check is not None:
                        rc_up = {"ok": False, "error": "fitness_edit_guard_unavailable"}
                    else:
                        try:
                            rc_up = self.hal.fitness_update_target(new_t, epoch_id=expected_ep)  # type: ignore[attr-defined]
                        except TypeError:
                            rc_up = self.hal.fitness_update_target(new_t)  # type: ignore[attr-defined]
                with self._state_lock:
                    latest = not supports_start_target or next(reversed(run_node.fitness_target_edits), None) is edit
                    if edit_is_current() and latest and edit.sequence > run_node.last_edit_seq:
                        if rc_up.get("ok") or run_node.fitness_start_edit_seq == edit.sequence:
                            eff_t = int(rc_up.get("new_target") or new_t)
                            run_node.last_edit_seq = edit.sequence
                            run_node.args["target_count"] = eff_t
                            hot_updated.append(f"fitness_counter.target_count={eff_t}")
                        elif supports_start_target and run_node.fitness_start_edit_seq is None and run_node.status == "RUNNING":
                            scheduled = f"fitness_counter.target_count={new_t}"
                            if scheduled not in hot_scheduled:
                                hot_scheduled.append(scheduled)
            hot_update_failed = not (hot_updated or hot_scheduled)

        # 2) Selective node removal if requested (e.g. "先别开灯了直接放") — strictly fenced by expected_ep under lock!
        with self._state_lock:
            if self._is_abort_triggered(abort_check):
                return {"ok": False, "dropped": "session_reset"}
            if self.epoch_id != expected_ep:
                return {"ok": False, "stale": True, "reason": "epoch_changed", "epoch_id": self.epoch_id, "dag": self.get_dag_snapshot()}
            cur_ep = self.epoch_id
            for nid, n in self.nodes.items():
                if n.status == "DONE":
                    preserved_done_ids.append(nid)
            rm_ids = self._match_nodes_for_domain(
                self.nodes, utterance, cancel_node_ids=cancel_node_ids, target_domain=target_domain
            )
            now = time.time()
            _mod_notify: list[DAGNode] = []
            for nid in rm_ids:
                n = self.nodes.get(nid)
                if n and n.status in ("PENDING", "RUNNING"):
                    n.status = "CANCELLED"
                    n.ended_at = now
                    n.error = "局部热修改移除(MODIFY_IN_PLACE)"
                    self._signal_node_cancel(n.epoch_id, n.id)
                    _mod_notify.append(n)
                    cancelled_ids.append(nid)
                    # Unblock downstream nodes that depended solely on the removed optional step
                    for other in self.nodes.values():
                        if nid in other.depends_on and other.relative_motion_index is None:
                            other.depends_on = [d for d in other.depends_on if d != nid]
        for _mn in _mod_notify:
            self._cancel_node_execution(_mn)
            self._notify_pa_node_terminal(_mn)
        mod_stok = turn_stop_token if turn_stop_token is not None else (int(self.hal.get_chassis_stop_token()) if hasattr(self.hal, "get_chassis_stop_token") else 0)

        # 3) Surgical DAG patch splice compiled against LIVE hardware state (reusing head_up/projector_on!)
        if patch_tasks:
            compiled = PlanCompiler.compile(
                utterance,
                list(patch_tasks),
                [],
                iot_devs,
                hw_snap=hw_snap,
                keep_alive=list(self.cleanup.get_keep_alive()),
                auto_wire_fn=self.planner.auto_wire_task,
                enforce_safety=True,
                allow_auto_preconditions=True,
                allowed_tools=_allowed_tools_for_origin(origin),
            )
            reused_pre = list(compiled.reused_preconditions)
            if compiled.tasks:
                prefix = f"mod_{uuid.uuid4().hex[:4]}_"
                id_map = {t["id"]: f"{prefix}{t['id']}" for t in compiled.tasks}
                with self._state_lock:
                    if self._is_abort_triggered(abort_check):
                        return {"ok": False, "dropped": "session_reset"}
                    if self.epoch_id != expected_ep:
                        return {"ok": False, "stale": True, "reason": "epoch_changed", "epoch_id": self.epoch_id, "dag": self.get_dag_snapshot()}
                    has_live = any(n.status in ("PENDING", "RUNNING") for n in self.nodes.values())
                    continuing = has_live and self._epoch_summarized != self.epoch_id
                    if len(compiled.tasks) > MAX_EPOCH_NODES or (
                        continuing and not self._reserve_epoch_capacity_locked(compiled.tasks)
                    ):
                        return {
                            "ok": False, "error": "task_queue_full", "reply": "当前任务队列已满。",
                            "hot_updated": hot_updated, "hot_scheduled": hot_scheduled, "cancelled_ids": cancelled_ids,
                        }
                    if compiled.keep_alive:
                        self.cleanup.set_keep_alive(compiled.keep_alive, epoch_id=self.epoch_id)
                    if not has_live or self._epoch_summarized == self.epoch_id:
                        # Continuation micro-epoch preserving active leases without tearing down projector/head!
                        self.epoch_id += 1
                        cur_ep = self.epoch_id
                        self.hal.advance_epoch(cur_ep)
                        self.cleanup.advance_epoch(cur_ep)
                        self.nodes.clear()
                        self.node_order.clear()
                        self.epoch_utterance = utterance
                        self._epoch_origin = origin
                        self._epoch_caller_role = str(caller_role or "user")
                        self._epoch_caller_principal_id = str(caller_principal_id or "")
                        self._epoch_session_id = str(session_id or "")
                        self._epoch_session_reset_gen = origin_session_reset_gen
                        self._epoch_abort_check = abort_check
                        self._record_epoch_owner_locked(cur_ep, self._epoch_caller_principal_id, self._epoch_caller_role)
                        self._epoch_stop_token = mod_stok
                        self._user_epoch_in_flight = cur_ep
                        self.epoch_rejected.clear()
                        self._streaming_open = False
                        self._epoch_summarized = 0
                        self._epoch_suppress_resume_arbiter = False
                        self._get_or_create_epoch_event_locked(cur_ep).clear()
                        self._epoch_summaries.pop(cur_ep, None)
                    for idx_m, t in enumerate(compiled.tasks):
                        nid = id_map[t["id"]]
                        deps = [id_map[d] for d in (t.get("depends_on") or []) if d in id_map]
                        t_m = {**t, "id": nid, "depends_on": deps}
                        node = self._make_dag_node(
                            t_m, idx_m, cur_ep, utterance=utterance,
                            chassis_stop_token=mod_stok,
                            reset_generation=expected_reset_gen,
                            caller_role=caller_role,
                            caller_principal_id=caller_principal_id,
                            origin_session_id=session_id,
                            origin=origin,
                            abort_check=abort_check,
                            relative_motion_index=t_m.get("_relative_motion_index"),
                        )
                        self.nodes[nid] = node
                        self.node_order.append(nid)
                        patched_ids.append(nid)
                    self._fail_cycle_nodes_locked()

        self.bb.add_trace(
            "DAG_MODIFY_IN_PLACE",
            f"🛠️ 局部热修补: hot={hot_updated} | cancelled={cancelled_ids} | patched={patched_ids} | preserved_done={preserved_done_ids} | reused={reused_pre}",
        )
        if hot_updated:
            reply = f"好的，已把目标直接调整好了（{', '.join(hot_updated)}），继续为您计数！"
        elif hot_scheduled:
            reply = f"好的，运动组启动时会采用新目标（{', '.join(hot_scheduled)}）。"
        elif cancelled_ids and not patched_ids:
            reply = "好的，已经去掉那一步，其余步骤照常继续。"
        elif patched_ids:
            reply = ""
        elif hot_update_failed:
            reply = "刚才的运动组已变更，这次目标调整未生效。"
        else:
            reply = "好的，已按您的最新要求调整。"
        if reply and not self._is_abort_triggered(abort_check):
            self.bb.emit_proactive(
                "ACK", reply, priority="P1", epoch_id=cur_ep, expected_reset_gen=expected_reset_gen,
                meta={"mode": "MODIFY_IN_PLACE", "target_session_id": session_id, "target_session_reset_gen": origin_session_reset_gen},
            )
        return {
            "ok": not hot_update_failed or bool(cancelled_ids or patched_ids),
            "mode": "MODIFY_IN_PLACE",
            "epoch_id": cur_ep,
            "hot_updated": hot_updated,
            "hot_scheduled": hot_scheduled,
            "cancelled_ids": cancelled_ids,
            "patched_ids": patched_ids,
            "preserved_done_ids": preserved_done_ids,
            "reused_preconditions": reused_pre,
            "reply": reply,
            "dag": self.get_dag_snapshot(),
        }

    _FAST_IOT_EXCLUSION_RE = re.compile(
        r"(?:和|跟|并|顺便|顺手|再|然后|同时|还有|还要|并且|以及|除了|别|不要|先|完|之后|以后|每天|每晚|每周|每月|定时|自动|如果|假如|提醒|记住|忘|撤销|投影|电影|音乐|视频|画面|屏幕|画质|清晰度|色彩|字幕|声音|音量|暂停|继续|停止|空调|窗帘|扫地|拖地|倒水|投食|喂猫|猫|狗|宠物|找|查|看看|检查|巡逻|去|走|回|过来|聊|介绍|调|亮度|颜色|色温|暖|冷|氛围|场景|全屋|所有|全部|门禁|权限|吗|\?|？)"
    )
    _FAST_IOT_ROOM_RE = re.compile(r"(客厅|卧室|书房|厨房|阳台|走廊|餐厅)")
    _FAST_IOT_DARK_RE = re.compile(
        r"^(?:(?:理想同学|小智)[，,\s]*)?(?:我)?(?:觉得|感觉|怎么)?(?:(?P<room3>客厅|卧室|书房|房间|屋里|室内|这里|这儿|厨房|阳台)(?:里)?)?(?:有)?(?:一点|点|点儿|些|太|好|很|有点)?(?P<adj>暗|黑)(?:了|呀|啊|呢|吧|嘛)?(?:[，,\s]*看不清(?:书|字|东西)?)?[。！!~～]*$"
    )
    _FAST_IOT_DIRECT_RE = re.compile(
        r"^(?:(?:理想同学|小智)[，,\s]*)?(?:请)?(?:帮我|麻烦)?(?:把)?"
        r"(?P<verb_pre>打开|开启|开一下|开个|开|关闭|关掉|关上|关一下|关个|关)?"
        r"灯"
        r"(?P<verb_post>打开|开启|开一下|开|关闭|关掉|关上|关一下|关)?"
        r"(?:吧|啊|呀|啦|了|一下)?[。！!~～]*$"
    )

    def _try_fast_iot_light_plan(
        self,
        text: str,
        hw_snap: dict[str, Any],
        iot_devs: list[dict[str, Any]],
        *,
        is_movie_playing: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Deterministic <1ms plan for unambiguous room-dimness or verified single-light switch cues."""
        raw = (text or "").strip()
        if not raw or len(raw) > 26 or self._FAST_IOT_EXCLUSION_RE.search(raw):
            return None
        rooms_seen = set(self._FAST_IOT_ROOM_RE.findall(raw))
        if len(rooms_seen) > 1:
            return None

        m_dir = self._FAST_IOT_DIRECT_RE.match(raw)
        if m_dir:
            verb = m_dir.group("verb_pre") or m_dir.group("verb_post") or ""
            if not verb:
                return None
            desired_power = "off" if "关" in verb else "on"
            room_hint = ""
        else:
            m_dark = self._FAST_IOT_DARK_RE.match(raw)
            if not m_dark:
                return None
            room_hint = m_dark.group("room3") or ""
            if is_movie_playing and not room_hint:
                return None
            if not (room_hint or re.search(r"^(?:我)?(?:觉得|感觉)|看不清", raw)):
                return None
            desired_power = "on"

        if not room_hint or room_hint in ("房间", "屋里", "室内", "这里", "这儿"):
            cur_room = str((hw_snap.get("mobility") or {}).get("pose", {}).get("known_room") or "").strip()
            if cur_room == "客厅白墙":
                cur_room = "客厅"
            if cur_room in ("未知", "未知区域"):
                cur_room = ""
            target_room = cur_room
        else:
            target_room = room_hint
        if not target_room or target_room in ("未知", "未知区域"):
            return None

        iot_by_did = {
            str(d.get("did") or ""): d
            for d in iot_devs
            if d.get("did")
            and (d.get("device_type") or d.get("type")) == "light"
            and d.get("reversible", True)
            and str(d.get("room_name") or d.get("room") or target_room) == target_room
        }
        binds = [
            b for b in self.wg.find_devices_for_room(target_room, device_type="light")
            if bool(b.get("verified_by_vision"))
        ]
        cands = [iot_by_did[str(b.get("did") or "")] for b in binds if str(b.get("did") or "") in iot_by_did]
        if len(cands) != 1:
            return None

        chosen_dev = cands[0]
        did = str(chosen_dev.get("did") or "")
        if not did:
            return None
        dev_name = str(
            chosen_dev.get("display_name")
            or chosen_dev.get("name")
            or chosen_dev.get("room_name")
            or chosen_dev.get("room")
            or did
        )
        verb = "打开" if desired_power == "on" else "关闭"
        return {
            "task": {
                "id": "t1",
                "tool": "iot_set_device",
                "title": f"{verb}{dev_name}",
                "args": {"did": did, "power": desired_power},
                "depends_on": [],
            },
            "did": did,
            "power": desired_power,
            "dev_name": dev_name,
        }

    def _run_merged_turn(
        self,
        text: str,
        my_seq: int,
        orig_ep: int,
        active_summary: list[dict[str, Any]],
        ack_ev: Optional[threading.Event],
        out_box: Optional[dict[str, Any]],
        *,
        my_reset_gen: Optional[int] = None,
        origin: str = "user",
        speaker_person_id: str = "",
        present_person_ids: Sequence[str] = (),
        caller_role: str = "admin",
        caller_principal_id: str = "",
        session_id: str = "",
        turn_id: int = 0,
        origin_session_reset_gen: Optional[int] = None,
        abort_check: Optional[Callable[[], bool]] = None,
        stop_token: Optional[int] = None,
        speaker_context_stale: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        turn_stop_token = int(self.hal.get_chassis_stop_token()) if stop_token is None else stop_token
        with self._state_lock:
            if self._resetting or (my_reset_gen is not None and my_reset_gen != self._reset_gen):
                return {"ok": False, "dropped": "reset_before_planning"}
            if turn_id and turn_id not in self._active_turn_owners:
                self._active_turn_owners[turn_id] = (str(caller_role or "user"), str(caller_principal_id or ""))
        shared: dict[str, Any] = {}
        cancelled_stream_tools: set[str] = set()
        try:
            hw_snap = self.hal.get_hardware_snapshot().to_dict()
            self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot())
            iot_devs = self.hal.list_iot_devices()
            active_leases = self.cleanup.snapshot()["active_leases"]
            is_barge_in = bool(active_summary)
            # Capture persistent movie & follow state BEFORE new epoch touches nodes or moves chassis!
            act_pre = hw_snap.get("actuators") or {}
            mob_pre = hw_snap.get("mobility") or {}
            prior_movie_info: Optional[dict[str, Any]] = None
            if (
                ("media_playing" in active_leases or act_pre.get("media_state") in ("playing", "paused"))
                and act_pre.get("projector_power") == "on"
            ):
                prior_movie_info = {
                    "title": str(act_pre.get("media_title") or ""),
                    "title_owner": str(act_pre.get("_media_title_owner") or ""),
                    "mode": str(act_pre.get("projector_mode") or "movie"),
                    "origin_room": str((mob_pre.get("pose") or {}).get("known_room") or "客厅白墙"),
                    "head_pitch_deg": safe_float(act_pre.get("head_pitch_deg"), 26.0),
                    "origin_iot": {str(d.get("did")): str(d.get("power", "")) for d in iot_devs},
                }
            prior_follow_info: Optional[dict[str, Any]] = None
            if "following" in active_leases or mob_pre.get("motion_mode") == "FOLLOW":
                prior_follow_info = {
                    "speed_mps": safe_float(mob_pre.get("follow_speed_mps"), 0.75, lo=0.2, hi=1.2),
                    "origin_room": str((mob_pre.get("pose") or {}).get("known_room") or "客厅"),
                    "origin_iot": {str(d.get("did")): str(d.get("power", "")) for d in iot_devs},
                }

            planner_hardware = self.scope_hardware_snapshot(hw_snap, caller_role, caller_principal_id)
            planner_tasks = self.get_active_tasks_summary(caller_role, caller_principal_id)

            def build_prompt(include_speaker_context: bool):
                return self.planner.build_streaming_prompt(
                    utterance=text,
                    hw_snap=planner_hardware,
                    iot_devs=iot_devs,
                    active_leases=active_leases,
                    active_tasks_summary=planner_tasks,
                    has_active_work=is_barge_in,
                    speaker_person_id=str(speaker_person_id or "") if include_speaker_context else "",
                    present_person_ids=list(present_person_ids or ()) if include_speaker_context else [],
                    caller_role=caller_role,
                    caller_principal_id=caller_principal_id,
                )

            prompt_has_speaker_context = bool(speaker_person_id or present_person_ids) and not self._is_abort_triggered(speaker_context_stale)
            sys_p, user_p, skill_ids, allowed_tools = build_prompt(prompt_has_speaker_context)

            def refresh_prompt_if_speaker_context_retired() -> None:
                nonlocal sys_p, user_p, prompt_has_speaker_context
                if prompt_has_speaker_context and self._is_abort_triggered(speaker_context_stale):
                    sys_p, user_p, _, _ = build_prompt(False)
                    prompt_has_speaker_context = False

            _auto_turn_spec = (
                ReactivePlanner.detect_autonomy_intent(text)
                if not any(k in (text or "") for k in ("投食机", "投石机", "喂猫", "出粮"))
                else None
            )
            shared = {
                "target_ep": None,
                "mode": None if is_barge_in else "NEW_EPOCH",
                "ack": "",
                "ack_emitted": False,
                "side_answer": "",
                "cancel_node_ids": [],
                "target_domain": "",
                "update_params": {},
                "raw_tasks": [],
                "rejected": [],
                "keep_alive": [],
                "needs_observe_loop": False,
                "resume_hint": "",
                "prior_leases": set(active_leases),
                "prior_keep_alive": self.cleanup.get_keep_alive(),
                "sim_hw": copy.deepcopy(hw_snap),
                "dropped_stream_ids": set(),
                "reused_dependencies": {},
                "state_nodes": {},
                "stream_id_map": {},
                "autonomy_node_emitted": False,
                "turn_fitness_token": int(self.hal.get_fitness_cancel_token()) if hasattr(self.hal, "get_fitness_cancel_token") else 0,
            }
            reminder_namespace = uuid.uuid4()
            reminder_reference_time = time.time()
            reminder_attempts: dict[tuple[str, float | str, str], list[DAGNode]] = {}

            def reminder_key_for_args(args: dict[str, Any]) -> tuple[str, float | str, str]:
                time_text = str(args.get("time_text") or "").strip()
                title = str(args.get("title") or "").strip() or text
                repeat_rule = _reminder_add_repeat_rule(text, time_text, args)
                return reminder_operation_key(title, time_text, repeat_rule, now=reminder_reference_time)

            motion_sequence = SafetyKernel.relative_motion_sequence(text)
            staged_motion_ids: list[str] = []
            motion_chain_valid = True
            motion_chain_sealed = False
            motion_chain_released = False

            def motion_dependencies_admitted_locked() -> bool:
                pending_ids = list(staged_motion_ids)
                seen_ids: set[str] = set()
                while pending_ids:
                    nid = pending_ids.pop()
                    if nid in seen_ids:
                        continue
                    seen_ids.add(nid)
                    node = self.nodes.get(nid)
                    if node is None or node.status not in ("PENDING", "RUNNING", "DONE"):
                        return False
                    pending_ids.extend(node.depends_on)
                return True

            def reject_motion_sequence_locked() -> None:
                for nid in staged_motion_ids:
                    node = self.nodes.get(nid)
                    if node is not None and node.status == "PENDING":
                        node.status = "FAILED"
                        node.error = RELATIVE_MOTION_SEQUENCE_ERROR
                        node.ended_at = time.time()
                if not any(r.get("reason") == RELATIVE_MOTION_SEQUENCE_ERROR for r in self.epoch_rejected):
                    self.epoch_rejected.append({"subtask": "底盘微动", "reason": RELATIVE_MOTION_SEQUENCE_ERROR})

            seq_box = {"val": int(my_seq)}

            def _turn_fence_stale() -> bool:
                return self._stop_flag or self._resetting or (seq_box["val"] < self._utterance_seq) or (my_reset_gen is not None and int(my_reset_gen) != self._reset_gen)

            def _turn_invalidated() -> bool:
                if self._is_abort_triggered(abort_check):
                    return True
                with self._state_lock:
                    return _turn_fence_stale()

            def publish_side_preemption_checkpoint(frame: TaskFrame, epoch: int) -> bool:
                def is_current() -> bool:
                    # Resume can hold the orchestrator state lock while waiting for the frame writer.
                    return (
                        self.epoch_id == epoch and not _turn_fence_stale()
                        and not self._is_abort_triggered(abort_check)
                    )

                release_session_write = None

                def admit_commit() -> bool:
                    nonlocal release_session_write
                    if not is_current():
                        return False
                    if session_id and self._admit_session_memory_write is not None:
                        release_session_write = self._admit_session_memory_write(session_id, is_current)
                        return release_session_write is not None and is_current()
                    return True

                try:
                    return self.bb.push_task_frame(
                        frame, expected_reset_gen=my_reset_gen,
                        can_publish=is_current, can_commit=admit_commit,
                    ) is not None
                finally:
                    if release_session_write is not None:
                        release_session_write()

            def claim_new_epoch(preempt: bool = False, suspend_old: bool = False, resume_hint: str = "") -> Optional[int]:
                frozen_frame: Optional[TaskFrame] = None
                had_active = False
                _pre_notify: list[DAGNode] = []
                if self._is_abort_triggered(abort_check):
                    return None
                snapshot_owners = self._snapshot_owner_ids(caller_role, caller_principal_id)
                with self._state_lock:
                    if _turn_fence_stale():
                        return None
                    # Refresh live leases & keep_alive inside lock so leases acquired during LLM latency are never missed!
                    shared["prior_leases"] = set(self.cleanup.snapshot()["active_leases"])
                    shared["prior_keep_alive"] = self.cleanup.get_keep_alive()
                    is_adm_cl = str(caller_role or "user").strip().lower() == "admin"
                    if not is_adm_cl:
                        ep_cur_o = str(self._epoch_owners.get(self.epoch_id, self._epoch_caller_principal_id or "") or "").strip()
                        foreign_live_n = any(
                            n.status in ("PENDING", "RUNNING")
                            and (str(n.caller_principal_id or ep_cur_o or "").strip())
                            and not self._caller_owns_principal(caller_role, caller_principal_id, str(n.caller_principal_id or ep_cur_o or ""))
                            for n in self.nodes.values()
                        )
                        if not ep_cur_o and (self._streaming_open or self._react_thinking_epoch == self.epoch_id or self._user_epoch_in_flight == self.epoch_id) and self.epoch_id > 0:
                            if str(self._epoch_caller_roles.get(self.epoch_id, self._epoch_caller_role) or "").lower() == "admin":
                                ep_cur_o = "__admin__"
                        foreign_think_n = bool(
                            (self._react_thinking_epoch == self.epoch_id or self._streaming_open or self._user_epoch_in_flight == self.epoch_id)
                            and self.epoch_id > 0
                            and ep_cur_o
                            and not self._caller_owns_principal(caller_role, caller_principal_id, ep_cur_o)
                        )
                        foreign_inflight = any(
                            tid != turn_id
                            and (str(tp or ("__admin__" if str(tr or "").lower() == "admin" else "")).strip())
                            and not self._caller_owns_principal(caller_role, caller_principal_id, str(tp or ("__admin__" if str(tr or "").lower() == "admin" else "")).strip())
                            for tid, (tr, tp) in self._active_turn_owners.items()
                        )
                        if foreign_live_n or foreign_think_n or foreign_inflight or ((preempt or suspend_old) and self.cleanup.has_foreign_lease(shared["prior_leases"], caller_role, caller_principal_id)):
                            if out_box is not None and "forbidden_result" not in out_box:
                                out_box["forbidden_result"] = {
                                    "ok": False, "forbidden": True, "mode": "EPOCH_FORBIDDEN",
                                    "error": "当前有其他用户的任务或设备会话运行中",
                                    "reply": "抱歉，当前有其他用户的任务或设备会话正在进行。",
                                    "dag": self.get_dag_snapshot(
                                        caller_role, caller_principal_id, owned_person_ids=snapshot_owners,
                                    ),
                                }
                            return None
                    self._utterance_seq += 1
                    seq_box["val"] = self._utterance_seq
                    old_ep = self.epoch_id
                    had_active = (
                        any(n.status in ("PENDING", "RUNNING") for n in self.nodes.values())
                        or self._streaming_open
                        or (self._react_thinking_epoch == old_ep and old_ep > 0)
                    )
                    if preempt and suspend_old:
                        frozen_frame = self._freeze_current_epoch_to_frame_locked(
                            pause_reason="SIDE_PREEMPT",
                            resume_hint=resume_hint,
                            include_persistent_media=True,
                            include_persistent_follow=True,
                        )
                    self.epoch_id += 1
                    new_ep = self.epoch_id
                    self.hal.advance_epoch(new_ep)
                    self.cleanup.advance_epoch(new_ep)
                    prior_follow_token = self.cleanup.get_lease_token("following")
                    live_follow = (
                        prior_follow_token is not None and self.hal.get_active_follow_token() == prior_follow_token
                    )
                    # The new epoch fences any late fitness cleanup from the prior one.
                    if hasattr(self.hal, "get_fitness_cancel_token"):
                        shared["turn_fitness_token"] = int(self.hal.get_fitness_cancel_token())
                    if preempt or had_active:
                        for n in self.nodes.values():
                            if n.status in ("PENDING", "RUNNING"):
                                n.status = "CANCELLED"
                                n.ended_at = time.time()
                                self._signal_node_cancel(n.epoch_id, n.id)
                                _pre_notify.append(n)
                        if old_ep > 0:
                            self._signal_epoch_done_locked(old_ep, {"epoch_id": old_ep, "cancelled": True, "suspended": frozen_frame is not None})
                    self.nodes.clear()
                    self.node_order.clear()
                    self.epoch_utterance = text
                    self._epoch_origin = str(origin or "user")
                    self._epoch_speaker_id = str(speaker_person_id or "")
                    self._epoch_speaker_context_stale = (
                        lambda: self.epoch_id != new_ep or self._is_abort_triggered(speaker_context_stale)
                    ) if speaker_context_stale is not None else None
                    self._epoch_present_persons = (
                        [] if self._is_abort_triggered(speaker_context_stale) else list(present_person_ids or ())
                    )
                    self._epoch_reset_gen = int(self._reset_gen if my_reset_gen is None else my_reset_gen)
                    self._epoch_mem_reset_gen = self.wg.get_reset_epoch_generation_fast() if hasattr(self.wg, "get_reset_epoch_generation_fast") else 1
                    self._epoch_caller_role = str(caller_role or "user")
                    self._epoch_caller_principal_id = str(caller_principal_id or "")
                    self._epoch_session_id = str(session_id or "")
                    self._epoch_session_reset_gen = origin_session_reset_gen
                    self._epoch_abort_check = abort_check
                    self._record_epoch_owner_locked(new_ep, self._epoch_caller_principal_id, self._epoch_caller_role)
                    self._epoch_proactive_auth = None
                    self._epoch_stop_token = turn_stop_token
                    if str(origin or "user") == "user":
                        self._user_epoch_in_flight = new_ep
                    self.epoch_rejected.clear()
                    self._epoch_summarized = 0
                    self._epoch_needs_observe = False
                    self._epoch_react_round = 1
                    self._epoch_visited_rooms.clear()
                    self._epoch_round_history.clear()
                    self._epoch_resumed_from_frame_id = ""
                    self._epoch_suppress_resume_arbiter = False
                    self._hold_launch_epoch = new_ep if shared["prior_leases"] or motion_sequence is not None else 0
                    self._react_thinking_epoch = 0
                    self._streaming_open = True
                    self._streaming_open_epoch = new_ep
                    self._stream_cancel_scope = (new_ep, cancelled_stream_tools)
                    self._get_or_create_epoch_event_locked(new_ep).clear()
                for _prn in _pre_notify:
                    self._notify_pa_node_terminal(_prn)
                self._sweep_temp_lights(min_ep_exclusive=new_ep)
                if preempt or had_active:
                    # The completed follow start has its own lease. The new plan's
                    # pre-task handoff stops it if the new nodes need the chassis.
                    if not live_follow:
                        stop_receipt = self.hal.stop_motion(
                            reason="preempt", epoch_id=new_ep, latch=False,
                            expected_stop_token=turn_stop_token,
                        )
                        if stop_receipt.get("ok") and prior_follow_token is not None:
                            self.cleanup.discard("following", epoch_id=new_ep, expected_token=prior_follow_token)
                            shared["prior_leases"].discard("following")
                            shared["prior_keep_alive"].discard("following")
                            self._clear_idle_follow_state()
                    fit_stop_rcpt = self.hal.fitness_stop(epoch_id=new_ep)
                    with self._state_lock:
                        if self.epoch_id == new_ep and fit_stop_rcpt.get("ok") and fit_stop_rcpt.get("fitness_token") is not None:
                            shared["turn_fitness_token"] = int(fit_stop_rcpt["fitness_token"])
                    self._sync_fitness_checkpoint_after_stop(frozen_frame, fit_stop_rcpt)
                if (
                    frozen_frame is not None
                    and (frozen_frame.remaining_nodes() or (frozen_frame.checkpoints or {}).get("pending_react"))
                    and publish_side_preemption_checkpoint(frozen_frame, new_ep)
                ):
                    self.bb.add_trace(
                        "TASK_FRAME_FROZEN",
                        f"🧊 临时插队已冻结任务帧 {frozen_frame.frame_id}「{frozen_frame.original_utterance}」待插队后由 Agent 裁决恢复",
                    )
                return new_ep

            if not is_barge_in:
                ep0 = claim_new_epoch(preempt=False)
                if ep0 is None:
                    if out_box is not None and "forbidden_result" in out_box:
                        return out_box["forbidden_result"]
                    return {"ok": True, "dropped": "superseded", "dag": self.get_dag_snapshot(caller_role, caller_principal_id)}
                shared["target_ep"] = ep0

            def emit_ack_once(reply: str, mode: str) -> None:
                if _turn_invalidated():
                    return
                is_sq_m = mode in ("SIDE_QUERY", "PAUSE_AND_SIDE_QUERY")
                ep_ack = 0 if is_sq_m else (shared["target_ep"] or orig_ep)
                if shared["target_ep"] is not None and self._is_stale(shared["target_ep"]):
                    return
                r = "" if cancelled_stream_tools else _sanitize_spoken_ack(reply)
                if r and not shared["ack_emitted"]:
                    shared["ack_emitted"] = True
                    self.bb.emit_proactive(
                        "ACK",
                        r,
                        priority="P1",
                        epoch_id=ep_ack,
                        meta={
                            "mode": mode,
                            "scoped_to_requester": True,
                            "target_role": str(caller_role or "user"),
                            "target_principal_id": str(caller_principal_id or ""),
                            "target_session_id": str(session_id or ""),
                            "target_session_reset_gen": origin_session_reset_gen,
                        },
                        expected_reset_gen=my_reset_gen,
                    )
                if out_box is not None and "ack_return" not in out_box:
                    out_box["ack_return"] = {
                        "ok": True,
                        "mode": mode,
                        "epoch_id": ep_ack,
                        "reply": r,
                        "skills": skill_ids,
                        "dag": self.get_dag_snapshot(caller_role, caller_principal_id),
                    }
                if ack_ev is not None:
                    ack_ev.set()

            def insert_live_node(t_raw: dict[str, Any], ep: int) -> None:
                nonlocal motion_chain_valid
                source_tool = str(t_raw.get("tool") or "").strip()
                with self._state_lock:
                    if source_tool in cancelled_stream_tools:
                        return
                tool_name = source_tool
                orig_raw_id_pre = str(t_raw.get("id") or "")

                # Deterministic 0ms guard for autonomy grant/revoke/list turns:
                # NEVER allow cloud LLM to emit duplicate autonomy_grant_manage nodes OR bundle immediate physical
                # execution tools (e.g. iot_set_device / projector_control(off) / head_control) alongside a future rule!
                if _auto_turn_spec is not None:
                    t_chk = ReactivePlanner.normalize_streamed_task(text, t_raw)
                    if tool_name == "autonomy_grant_manage" or t_chk is not t_raw:
                        if shared["autonomy_node_emitted"]:
                            if orig_raw_id_pre:
                                shared["dropped_stream_ids"].add(orig_raw_id_pre)
                            self.bb.add_trace(
                                "AUTONOMY_DEDUP",
                                f"🛡️ 自主规则已记录，跳过多余/夹带即时节点: {tool_name}({orig_raw_id_pre})",
                            )
                            return
                        shared["autonomy_node_emitted"] = True
                        if t_chk is not t_raw:
                            self.bb.add_trace(
                                "AUTONOMY_NORM",
                                f"🛡️ 自主规则纠偏: {tool_name} -> {t_chk.get('tool')}({(t_chk.get('args') or {}).get('action')})",
                            )
                            t_raw = t_chk
                            tool_name = str(t_raw.get("tool") or "")
                        else:
                            # Enrich LLM-emitted autonomy_grant_manage with action-direction scope_key & allowed_actions
                            if _auto_turn_spec.get("action") == "revoke" and not self.wg.list_autonomy_grants(enabled_only=True) and re.search(r"(?:不要|别|不许|禁止|不用)", text):
                                shared["rejected"].append({"subtask": "自动执行授权", "reason": "收到您的要求，不会为您开通这项自动执行权限。"})
                                if orig_raw_id_pre:
                                    shared["dropped_stream_ids"].add(orig_raw_id_pre)
                                return
                            cur_args = dict(t_raw.get("args") or {})
                            cur_args["action"] = _auto_turn_spec["action"]
                            cur_args["description"] = text
                            if _auto_turn_spec.get("allowed_tools"):
                                cur_args["allowed_tools"] = list(_auto_turn_spec["allowed_tools"])
                            if _auto_turn_spec.get("allowed_actions"):
                                cur_args["allowed_actions"] = list(_auto_turn_spec["allowed_actions"])
                            if _auto_turn_spec.get("room_scope"):
                                cur_args["room_scope"] = _auto_turn_spec["room_scope"]
                            if _auto_turn_spec.get("time_window"):
                                cur_args["time_window"] = dict(_auto_turn_spec["time_window"])
                            if _auto_turn_spec.get("trigger_condition"):
                                cur_args["trigger_condition"] = str(_auto_turn_spec["trigger_condition"])
                            if _auto_turn_spec.get("action") == "grant" and _auto_turn_spec.get("scope_key"):
                                cur_skey = str(cur_args.get("scope_key") or "").strip()
                                if (not cur_skey) or (
                                    _auto_turn_spec["scope_key"].endswith(("_on", "_off", "_both"))
                                    and not re.search(r"(_on|_off|_both)$", cur_skey)
                                ):
                                    cur_args["scope_key"] = _auto_turn_spec["scope_key"]
                            t_raw = {**t_raw, "args": cur_args, "depends_on": []}
                        if isinstance(allowed_tools, set):
                            allowed_tools.add("autonomy_grant_manage")
                        elif isinstance(allowed_tools, list) and "autonomy_grant_manage" not in allowed_tools:
                            allowed_tools.append("autonomy_grant_manage")

                # Guard: pure remote IoT light command without motion verb should NEVER emit unnecessary navigate_to_room
                if tool_name == "navigate_to_room":
                    rname = str((t_raw.get("args") or {}).get("room_name") or "").strip()
                    is_pure_iot_text = bool(
                        re.search(r"(灯|台灯|吸顶灯|空调|风扇|窗帘|加湿器)", text)
                        and not re.search(r"(去|走|过来|回来|返回|回客厅|找|看看|查房|检查|拍|跟|巡逻|移动|进|到.+去)", text)
                    )
                    if is_pure_iot_text and rname and self.wg.find_devices_for_room(rname, device_type="light"):
                        self.bb.add_trace("IOT_DIRECT_OPT", f"⚡ 纯远程控灯无需移动，已跳过多余 navigate_to_room({rname})")
                        return

                # Reject mobility node if STOP_CHASSIS reflex fired while this turn was streaming!
                if tool_name in MOBILITY_TOOLS or tool_name == "modify_follow_speed":
                    cur_stok = int(self.hal.get_chassis_stop_token()) if hasattr(self.hal, "get_chassis_stop_token") else 0
                    if cur_stok != turn_stop_token:
                        self.bb.add_trace("REFLEX_BLOCK_STREAM_NODE", f"🛡️ 急停生效后拦截迟到流式底盘节点: {tool_name}")
                        return

                # Auto-upgrade ensure_room_light -> direct remote iot_set_device ONLY on unique verified room light!
                if tool_name == "ensure_room_light":
                    rname = str((t_raw.get("args") or {}).get("room_name") or "").strip()
                    desired = str((t_raw.get("args") or {}).get("desired_power") or "on").strip().lower()
                    ver_binds = [b for b in self.wg.find_devices_for_room(rname, device_type="light") if b.get("verified_by_vision")] if rname else []
                    if len(ver_binds) == 1:
                        t_raw = {
                            **t_raw,
                            "tool": "iot_set_device",
                            "args": {"did": ver_binds[0]["did"], "power": desired},
                            "depends_on": list(t_raw.get("depends_on") or []),
                        }
                        self.bb.add_trace("IOT_DIRECT_OPT", f"⚡ 已绑定灯具直接远程秒控: {rname} -> {ver_binds[0]['did']}({desired})")

                # Duplicate autonomy records are handled independently of hardware reuse.
                if shared["dropped_stream_ids"] and isinstance(t_raw.get("depends_on"), list):
                    t_raw = {
                        **t_raw,
                        "depends_on": [d for d in t_raw["depends_on"] if str(d) not in shared["dropped_stream_ids"]],
                    }

                # Deterministic 0ms guard: prevent LLM from misrouting autonomy rules to reminder_manage / memory_upsert
                t_norm = ReactivePlanner.normalize_streamed_task(text, t_raw)
                if t_norm is not t_raw:
                    self.bb.add_trace(
                        "AUTONOMY_NORM",
                        f"🛡️ 自主规则纠偏: {t_raw.get('tool')} -> {t_norm.get('tool')}({(t_norm.get('args') or {}).get('action')})",
                    )
                    t_raw = t_norm
                    if isinstance(allowed_tools, set):
                        allowed_tools.add("autonomy_grant_manage")
                    elif isinstance(allowed_tools, list) and "autonomy_grant_manage" not in allowed_tools:
                        allowed_tools.append("autonomy_grant_manage")

                # Pass 1 & 2 via PlanCompiler on the live streaming path too:
                # enforces ToolSpec.available, param clamping, missing head/projector precondition injection, & active-lease reuse!
                if isinstance(t_raw.get("depends_on"), list):
                    deps = [shared["stream_id_map"].get(str(d), str(d)) for d in t_raw["depends_on"]]
                    t_raw = {
                        **t_raw,
                        "depends_on": expand_reused_dependencies(deps, shared["reused_dependencies"]),
                    }
                prior_stream_ids = [str(x.get("id") or "") for x in shared["raw_tasks"] if str(x.get("id") or "")]
                known_rms_live = [str(r.get("name") or "") for r in self.wg.list_rooms()]
                compiled_live = PlanCompiler.compile(
                    text,
                    [t_raw],
                    [],
                    iot_devs,
                    hw_snap=shared["sim_hw"],
                    keep_alive=list(shared["keep_alive"]),
                    auto_wire_fn=None,
                    enforce_safety=False,
                    allow_auto_preconditions=True,
                    prior_ids=prior_stream_ids,
                    allow_unresolved_deps=True,
                    known_rooms=known_rms_live,
                    allowed_tools=_allowed_tools_for_origin(origin),
                    prior_state_nodes=shared["state_nodes"],
                )
                for k_ka in compiled_live.keep_alive:
                    if k_ka not in shared["keep_alive"]:
                        shared["keep_alive"].append(k_ka)
                if compiled_live.rejected:
                    with self._state_lock:
                        if self.epoch_id == ep:
                            self.epoch_rejected.extend(compiled_live.rejected)
                    shared["rejected"].extend(compiled_live.rejected)
                if compiled_live.reused_dependencies:
                    aliases = shared["reused_dependencies"]
                    aliases.update({
                        node_id: deps for node_id, deps in compiled_live.reused_dependencies.items()
                        if node_id not in prior_stream_ids
                    })
                    # A pending node may have referenced an alias before its line arrived.
                    with self._state_lock:
                        for raw in shared["raw_tasks"]:
                            raw["depends_on"] = expand_reused_dependencies(raw.get("depends_on") or [], aliases)
                        if self.epoch_id == ep:
                            for live in self.nodes.values():
                                if live.epoch_id == ep and live.status == "PENDING":
                                    live.depends_on = expand_reused_dependencies(live.depends_on, aliases)
                    self.bb.add_trace("PLAN_COMPILER_REUSE", f"♻️ 流式复用活跃前置态: {compiled_live.reused_preconditions}")
                if not compiled_live.tasks:
                    return
                if compiled_live.injected_preconditions:
                    self.bb.add_trace("PLAN_COMPILER_INJECT", f"🧩 流式自动补齐前置: {compiled_live.injected_preconditions}")

                existing_ids = {str(x.get("id") or "") for x in shared["raw_tasks"]}
                remap_live: dict[str, str] = {}
                for idx_c, ct in enumerate(compiled_live.tasks):
                    cid = str(ct.get("id") or "")
                    if not cid or cid in existing_ids:
                        new_cid = f"pc{len(shared['raw_tasks'])}_{idx_c}_{cid or 'n'}"
                        remap_live[cid] = new_cid
                        if cid:
                            shared["stream_id_map"][cid] = new_cid
                        ct = {**ct, "id": new_cid}
                    if remap_live and ct.get("depends_on"):
                        ct = {**ct, "depends_on": [remap_live.get(str(d), str(d)) for d in ct["depends_on"]]}
                    existing_ids.add(str(ct["id"]))

                    wired = self.planner.auto_wire_task(ct, shared["raw_tasks"])
                    defer_live = PlanCompiler.deferred_safe_stop_ids([*shared["raw_tasks"], wired])
                    safe_one, clean_rej, _, _ = SafetyKernel.filter_plan_nodes(
                        text, [wired], [], iot_devs, allowed_tools=_allowed_tools_for_origin(origin, allowed_tools), hw_snap=hw_snap,
                        check_utterance_unsupported=False, known_rooms=known_rms_live,
                        defer_safe_stop_ids=defer_live,
                        prior_relative_nodes=staged_motion_ids if motion_sequence is not None else None,
                    )
                    if clean_rej:
                        with self._state_lock:
                            if self.epoch_id == ep:
                                self.epoch_rejected.extend(clean_rej)
                        shared["rejected"].extend(clean_rej)
                    if not safe_one:
                        if motion_sequence is not None and ct["tool"] in RELATIVE_MOTION_TOOLS:
                            motion_chain_valid = False
                        continue
                    wired = safe_one[0]
                    wtool = str(wired.get("tool") or "")
                    wargs = wired.get("args") or {}

                    reminder_key = reminder_key_for_args(wargs) if _is_reminder_add(wtool, wargs) else None
                    inserted_now = False
                    if not self._is_abort_triggered(abort_check):
                        with self._state_lock:
                            if source_tool in cancelled_stream_tools or wtool in cancelled_stream_tools:
                                return
                            if self.epoch_id == ep and not _turn_fence_stale():
                                if self._reserve_epoch_capacity_locked([wired]):
                                    reminder_operation = ""
                                    attempts = None
                                    if reminder_key is not None:
                                        attempts = reminder_attempts.setdefault(reminder_key, [])
                                        reminder_operation = uuid.uuid5(
                                            reminder_namespace, json.dumps([*reminder_key, len(attempts) + 1], ensure_ascii=False),
                                        ).hex
                                    node = self._make_dag_node(
                                        wired,
                                        len(shared["raw_tasks"]),
                                        ep,
                                        utterance=text,
                                        chassis_stop_token=turn_stop_token,
                                        fitness_token=shared["turn_fitness_token"],
                                        reset_generation=my_reset_gen,
                                        caller_role=caller_role,
                                        caller_principal_id=caller_principal_id,
                                        origin_session_id=session_id,
                                        origin=origin,
                                        abort_check=abort_check,
                                        action_id=reminder_operation,
                                        relative_motion_index=wired.get("_relative_motion_index"),
                                    )
                                    self.nodes[node.id] = node
                                    self.node_order.append(node.id)
                                    if attempts is not None:
                                        attempts.append(node)
                                    inserted_now = True
                                else:
                                    shared["rejected"].append({"subtask": wtool, "reason": "任务队列已满"})
                    if not inserted_now:
                        if motion_sequence is not None and wtool in RELATIVE_MOTION_TOOLS:
                            motion_chain_valid = False
                        continue
                    if node.relative_motion_index is not None:
                        staged_motion_ids.append(node.id)
                    shared["raw_tasks"].append(wired)
                    # Simulate only admitted work and remember the nodes that produce usable state.
                    sim_act = shared["sim_hw"].setdefault("actuators", {})
                    sim_mob = shared["sim_hw"].setdefault("mobility", {})
                    if wtool in ("head_control", "projector_control"):
                        shared["state_nodes"][wtool] = node.id
                    if wtool == "head_control":
                        sim_act["head_pitch_deg"] = safe_float(wargs.get("pitch_deg"), 0.0)
                    elif wtool == "projector_control":
                        pw_s = str(wargs.get("power") or "on").lower()
                        sim_act["projector_power"] = pw_s
                        if pw_s == "off":
                            sim_act["media_state"] = "stopped"
                            sim_act["presentation_state"] = "closed"
                    elif wtool == "media_player":
                        ma = str(wargs.get("action") or "play").lower()
                        sim_act["media_state"] = "stopped" if ma == "stop" else ("paused" if ma == "pause" else "playing")
                    elif wtool == "presentation_control":
                        pa = str(wargs.get("action") or "status").lower()
                        if pa == "close":
                            sim_act["presentation_state"] = "closed"
                        elif pa == "open":
                            sim_act["presentation_state"] = "open"
                    elif wtool == "navigate_to_room" and wargs.get("room_name"):
                        sim_mob.setdefault("pose", {})["known_room"] = str(wargs["room_name"])
                    if inserted_now and node.tool not in FAST_SINGLE_TOOLS and shared["ack"] and not shared["ack_emitted"]:
                        emit_ack_once(shared["ack"], shared["mode"] or "NEW_EPOCH")
                    if inserted_now and ack_ev is not None and not ack_ev.is_set() and (node.tool in FAST_SINGLE_TOOLS or not shared["ack"]):
                        if out_box is not None and "ack_return" not in out_box:
                            out_box["ack_return"] = {
                                "ok": True,
                                "mode": shared["mode"] or "NEW_EPOCH",
                                "epoch_id": ep,
                                "reply": "" if cancelled_stream_tools else shared["ack"],
                                "skills": skill_ids,
                                "dag": self.get_dag_snapshot(),
                            }
                        ack_ev.set()

            def on_line(line: str) -> None:
                if _turn_invalidated():
                    return
                m = re.search(r"\{.*\}", line)
                if not m:
                    return
                try:
                    obj = json.loads(m.group(0))
                except Exception:
                    return
                if not isinstance(obj, dict):
                    return
                kind = str(obj.get("type") or "").lower()

                if kind == "decision" or "mode" in obj:
                    raw_mode = str(obj.get("mode", "OVERRIDE_REPLACE")).strip().upper()
                    mode_alias = {
                        "PAUSE_AND_SIDE_QUERY": "SIDE_QUERY",
                        "PATCH_CURRENT": "MODIFY_IN_PLACE",
                        "OVERRIDE_PREEMPT": "OVERRIDE_REPLACE",
                    }
                    mode = mode_alias.get(raw_mode, raw_mode)
                    if _auto_turn_spec is not None and mode in ("OVERRIDE_REPLACE", "CANCEL_ALL", "PARTIAL_CANCEL"):
                        mode = "NEW_EPOCH"
                    shared["mode"] = mode
                    shared["ack"] = _sanitize_spoken_ack(str(obj.get("ack") or ""))
                    shared["side_answer"] = str(obj.get("answer") or "").strip()
                    if isinstance(obj.get("cancel_node_ids"), list):
                        shared["cancel_node_ids"] = [str(x) for x in obj.get("cancel_node_ids") if str(x)]
                    if obj.get("target_domain"):
                        shared["target_domain"] = str(obj.get("target_domain"))
                    if isinstance(obj.get("update_params"), dict):
                        shared["update_params"] = dict(obj.get("update_params"))
                    self.bb.add_trace("ARBITER", f"⚖️ 中断仲裁结果: {mode} | ack={shared['ack']!r}")
                    if mode == "OVERRIDE_REPLACE":
                        new_ep = claim_new_epoch(preempt=True, suspend_old=False)
                        shared["target_ep"] = new_ep
                    elif mode == "PREEMPT_AND_SUSPEND":
                        rhint = "EXPLICIT_RESUME_AFTER" if re.search(r"(再继续|完继续|后继续|顺手|顺便)", text) else ""
                        new_ep = claim_new_epoch(preempt=True, suspend_old=True, resume_hint=rhint)
                        shared["target_ep"] = new_ep
                elif kind == "ack":
                    shared["ack"] = _sanitize_spoken_ack(str(obj.get("text") or ""))
                elif kind == "task" or "tool" in obj:
                    if shared["mode"] in ("APPEND_QUEUE", "SIDE_QUERY", "MODIFY_IN_PLACE", "PARTIAL_CANCEL", "PAUSE_CURRENT", "CANCEL_ALL", "RESUME_TASK", "DROP_RESUMABLE"):
                        shared["raw_tasks"].append(obj)
                    else:
                        ep = shared["target_ep"]
                        if ep is None:
                            ep = claim_new_epoch(preempt=is_barge_in, suspend_old=(shared["mode"] == "PREEMPT_AND_SUSPEND"))
                            shared["target_ep"] = ep
                        if ep is not None:
                            insert_live_node(obj, ep)
                elif kind == "meta":
                    shared["keep_alive"] = list(obj.get("keep_alive") or [])
                    if obj.get("needs_observe_loop"):
                        shared["needs_observe_loop"] = True
                    if obj.get("rejected"):
                        _, clean_rej, _, _ = SafetyKernel.filter_plan_nodes(
                            text, [], list(obj.get("rejected") or []), iot_devs, hw_snap=hw_snap,
                            check_utterance_unsupported=False,
                        )
                        shared["rejected"].extend(clean_rej)

            # Fast deterministic <1ms path for unambiguous current/named room light control
            # (guarantees <50ms execution and preserves active movie/projection without cloud observe-loop stalls)
            fast_light_plan = (
                self._try_fast_iot_light_plan(
                    text, hw_snap, iot_devs, is_movie_playing=(prior_movie_info is not None)
                )
                if ((not is_barge_in) and origin == "user" and shared["target_ep"] is not None)
                else None
            )
            used_fast_plan = False
            llm_meta: dict[str, Any] = {}
            if fast_light_plan is not None and shared["target_ep"] is not None:
                used_fast_plan = True
                planner_ok = True
                if prior_movie_info is not None:
                    shared["keep_alive"] = ["head_up", "projector_on", "media_playing"]
                shared["needs_observe_loop"] = False
                self.bb.add_trace(
                    "FAST_IOT_LIGHT",
                    f"⚡ 确定性极速控灯: {fast_light_plan['did']} -> {fast_light_plan['power']}",
                )
                insert_live_node(fast_light_plan["task"], shared["target_ep"])
            elif self.llm.configured:
                refresh_prompt_if_speaker_context_retired()
                _, llm_meta = self.llm.chat_stream_lines(
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                    on_line=on_line,
                    role="streaming_planner",
                    max_tokens=520,
                    temperature=0.0,
                    timeout=20.0,
                    should_abort=_turn_invalidated,
                )
                self.bb.add_trace("LLM_ROUTE", f"⚡ [streaming_planner] {llm_meta.get('model')} ok={llm_meta.get('ok')} ({llm_meta.get('latency_s')}s)")
                if llm_meta.get("aborted") or _turn_invalidated():
                    return {"ok": True, "dropped": "superseded", "dag": self.get_dag_snapshot()}
                planner_ok = bool(llm_meta.get("ok"))
            else:
                planner_ok = False

            if _turn_invalidated():
                return {"ok": True, "dropped": "superseded", "dag": self.get_dag_snapshot()}

            mid_abort = bool(llm_meta.get("mid_stream_abort"))
            special_no_task_modes = ("CANCEL_ALL", "PARTIAL_CANCEL", "MODIFY_IN_PLACE", "PAUSE_CURRENT", "SIDE_QUERY", "RESUME_TASK", "DROP_RESUMABLE")
            _needs_embodied_exec = bool(
                re.search(r"(去|到|回|过来|打开|关闭|开灯|关灯|放电影|播放|俯卧撑|深蹲|引体|找|看看|自检|恢复|提醒|音量|静音|跟随|跟我走|往前|后退|左转|右转|拍照|录像|忘掉|记住|授权)", text)
            )
            empty_malformed = (
                planner_ok
                and not shared["raw_tasks"]
                and not shared["rejected"]
                and (not shared["ack"] or _needs_embodied_exec)
                and shared["mode"] not in special_no_task_modes
            )
            need_fallback = (
                mid_abort
                or empty_malformed
                or (
                    not planner_ok
                    and not shared["raw_tasks"]
                    and not shared["rejected"]
                    and shared["mode"] not in special_no_task_modes
                )
            )

            if need_fallback:
                committed_rel_tools: set[str] = set()
                committed_durable_ops: set[tuple[str, str]] = set()
                prior_reminder = None
                if mid_abort and shared["target_ep"] is not None:
                    if len(reminder_attempts) == 1:
                        attempts = next(iter(reminder_attempts.values()))
                        if len(attempts) == 1:
                            prior_reminder = attempts[0]
                    cancelled_before_fallback: list[DAGNode] = []
                    with self._state_lock:
                        ep_mid = shared["target_ep"]
                        # Freeze dispatch of all remaining PENDING nodes BEFORE classifying relative-move outcome!
                        for nd in self.nodes.values():
                            if nd.epoch_id == ep_mid and nd.status == "PENDING":
                                nd.status = "CANCELLED"
                                nd.error = "规划流中断，未启动的步骤已取消"
                                nd.ended_at = time.time()
                                self._signal_node_cancel(nd.epoch_id, nd.id)
                                cancelled_before_fallback.append(nd)
                        committed_rel_tools = {
                            nd.tool for nd in self.nodes.values()
                            if nd.epoch_id == ep_mid
                            and nd.tool in ("move_delta", "rotate_deg")
                            and (nd.hal_dispatched or nd.status in ("RUNNING", "DONE") or (nd.action_id and self.hal.is_action_committed(nd.action_id)))
                        }
                        for nd in self.nodes.values():
                            if nd.epoch_id != ep_mid:
                                continue
                            if not (nd.status == "DONE" and (nd.result or {}).get("ok") is True):
                                continue
                            if nd.tool in ("autonomy_grant_manage", "teach_room_here", "memory_upsert"):
                                committed_durable_ops.add((nd.tool, str((nd.args or {}).get("action") or "")))
                    for node in cancelled_before_fallback:
                        self._notify_pa_node_terminal(node)
                    # Preempt & advance epoch so any already-RUNNING half-streamed node is cancelled, stopped, and HAL-fenced!
                    reclaimed = claim_new_epoch(preempt=True, suspend_old=False)
                    if reclaimed is None:
                        return {"ok": True, "dropped": "superseded", "dag": self.get_dag_snapshot()}
                    shared["target_ep"] = reclaimed
                    shared["raw_tasks"].clear()
                    shared["rejected"].clear()
                    shared["stream_id_map"].clear()
                    shared["dropped_stream_ids"].clear()
                    shared["reused_dependencies"].clear()
                    shared["state_nodes"].clear()
                    staged_motion_ids.clear()
                    motion_chain_valid = True
                    shared["sim_hw"] = self.hal.get_hardware_snapshot().to_dict()
                    # Reuse the same IDs for matching reminders even if the fallback orders them differently.
                    reminder_attempts.clear()
                self.bb.add_trace(
                    "FALLBACK_PLANNER",
                    f"🔧 云端规划{'中断截断' if mid_abort else ('输出空/畸形' if empty_malformed else '不可用')}，切换确定性离线兜底规划器",
                )
                if is_barge_in and shared["mode"] is None:
                    b_mode, b_hint = self.planner.classify_offline_barge_in(text, active_summary, active_leases)
                    shared["mode"] = b_mode
                    shared["resume_hint"] = b_hint
                    if b_mode == "PARTIAL_CANCEL":
                        shared["target_domain"] = self.planner.named_node_cancel_domain(text)
                    self.bb.add_trace("ARBITER", f"⚖️ 离线中断仲裁结果: {b_mode} (hint={b_hint!r})")

                fb_ack, fb_tasks, fb_rej, fb_keep, fb_obs = self.planner.offline_fallback_plan(text, iot_devs, hw_snap)
                if prior_reminder is not None:
                    fallback_adds = [
                        task for task in fb_tasks if _is_reminder_add(task["tool"], task.get("args") or {})
                    ]
                    if len(fallback_adds) == 1:
                        fallback = fallback_adds[0]
                        previous_key = reminder_key_for_args(prior_reminder.args)
                        fallback_key = reminder_key_for_args(fallback["args"])
                        if previous_key != fallback_key and previous_key[1:] == fallback_key[1:] and (
                            self.wg.has_committed_reminder_operation(
                                prior_reminder.action_id, caller_role=prior_reminder.caller_role,
                                caller_principal_id=prior_reminder.caller_principal_id,
                            )
                        ):
                            # A single committed reminder at this schedule keeps its original display title.
                            fallback["args"] = dict(prior_reminder.args)
                if committed_rel_tools and fb_tasks:
                    fb_tasks = [ft for ft in fb_tasks if ft.get("tool") not in committed_rel_tools]
                    if not fb_tasks:
                        fb_rej.append({"subtask": "相对位姿微调", "reason": "流中断前已完成相对位姿运动，已避免重复执行"})
                if committed_durable_ops and fb_tasks:
                    fb_tasks = [
                        ft for ft in fb_tasks
                        if (str(ft.get("tool") or ""), str((ft.get("args") or {}).get("action") or "")) not in committed_durable_ops
                    ]
                shared["ack"] = fb_ack
                shared["keep_alive"] = fb_keep
                shared["needs_observe_loop"] = fb_obs
                shared["rejected"].extend(fb_rej)

                if shared["mode"] in ("SIDE_QUERY", "APPEND_QUEUE", "MODIFY_IN_PLACE"):
                    shared["raw_tasks"].extend(fb_tasks)
                elif shared["mode"] not in ("CANCEL_ALL", "PARTIAL_CANCEL", "PAUSE_CURRENT", "RESUME_TASK", "DROP_RESUMABLE"):
                    suspend_old = shared["mode"] == "PREEMPT_AND_SUSPEND"
                    ep = shared["target_ep"] or claim_new_epoch(
                        preempt=is_barge_in,
                        suspend_old=suspend_old,
                        resume_hint=shared["resume_hint"],
                    )
                    shared["target_ep"] = ep
                    if ep is not None and fb_ack and fb_tasks:
                        emit_ack_once(fb_ack, shared["mode"] or "NEW_EPOCH")
                    if ep is not None:
                        for t in fb_tasks:
                            insert_live_node(t, ep)

            # Re-verify turn freshness before executing ANY special control mode!
            if _turn_invalidated():
                return {"ok": True, "dropped": "superseded", "dag": self.get_dag_snapshot()}

            # Handle special modes cleanly
            if shared["mode"] == "CANCEL_ALL":
                return self._execute_cancel_all(
                    text, expected_reset_gen=my_reset_gen, expected_seq=my_seq,
                    caller_role=caller_role, caller_principal_id=caller_principal_id,
                    abort_check=abort_check, session_id=session_id, origin_session_reset_gen=origin_session_reset_gen,
                )

            if shared["mode"] == "PARTIAL_CANCEL":
                return self._execute_partial_cancel(
                    text,
                    cancel_node_ids=shared["cancel_node_ids"],
                    target_domain=shared["target_domain"],
                    expected_reset_gen=my_reset_gen,
                    expected_seq=my_seq,
                    caller_role=caller_role,
                    caller_principal_id=caller_principal_id,
                    session_id=session_id,
                    origin_session_reset_gen=origin_session_reset_gen,
                    abort_check=abort_check,
                )

            if shared["mode"] == "MODIFY_IN_PLACE":
                return self._execute_modify_in_place(
                    text,
                    cancel_node_ids=shared["cancel_node_ids"],
                    update_params=shared["update_params"],
                    patch_tasks=shared["raw_tasks"],
                    target_domain=shared["target_domain"],
                    orig_ep=orig_ep,
                    expected_reset_gen=my_reset_gen,
                    expected_seq=my_seq,
                    origin=origin,
                    caller_role=caller_role,
                    caller_principal_id=caller_principal_id,
                    turn_stop_token=turn_stop_token,
                    session_id=session_id,
                    origin_session_reset_gen=origin_session_reset_gen,
                    abort_check=abort_check,
                )

            if shared["mode"] == "PAUSE_CURRENT":
                return self._execute_pause_current(
                    text, expected_reset_gen=my_reset_gen, expected_seq=my_seq,
                    caller_role=caller_role, caller_principal_id=caller_principal_id,
                    abort_check=abort_check, session_id=session_id, origin_session_reset_gen=origin_session_reset_gen,
                )

            if shared["mode"] == "DROP_RESUMABLE":
                # Close the newly opened empty epoch if any
                if shared["target_ep"] is not None:
                    with self._state_lock:
                        if self.epoch_id == shared["target_ep"]:
                            self._streaming_open = False
                            self._streaming_open_epoch = 0
                            self._hold_launch_epoch = 0
                            self._epoch_summarized = shared["target_ep"]
                            self._signal_epoch_done_locked(shared["target_ep"], {"epoch_id": shared["target_ep"], "dropped_resumable": True})
                return self._execute_drop_resumable(
                    text, expected_reset_gen=my_reset_gen, expected_seq=my_seq,
                    caller_role=caller_role, caller_principal_id=caller_principal_id, abort_check=abort_check,
                    session_id=session_id, origin_session_reset_gen=origin_session_reset_gen,
                )

            if shared["mode"] == "RESUME_TASK":
                is_adm_s = str(caller_role or "user").strip().lower() == "admin"
                own_pred_s = None if is_adm_s else (lambda f: self._caller_owns_frame(caller_role, caller_principal_id, f))
                frame = self.bb.find_matching_resumable_frame(text, include_dormant=True, frame_predicate=own_pred_s)
                if frame is None and not is_adm_s:
                    foreign_s = self.bb.find_matching_resumable_frame(text, include_dormant=True)
                    if foreign_s is not None and not self._caller_owns_frame(caller_role, caller_principal_id, foreign_s):
                        return {"ok": False, "forbidden": True, "mode": "RESUME_FORBIDDEN", "error": "无权恢复其他用户的暂停任务", "reply": "抱歉，只能恢复您自己的暂停任务。", "dag": self.get_dag_snapshot(caller_role, caller_principal_id)}
                if frame is not None:
                    if shared["target_ep"] is not None:
                        with self._state_lock:
                            if self.epoch_id == shared["target_ep"]:
                                self._streaming_open = False
                                self._streaming_open_epoch = 0
                                self._hold_launch_epoch = 0
                                self._epoch_summarized = shared["target_ep"]
                                self._signal_epoch_done_locked(shared["target_ep"], {"epoch_id": shared["target_ep"], "delegated_resume": True})
                    return self._execute_resume_frame(
                        frame,
                        trigger_utterance=text,
                        auto=False,
                        expected_reset_gen=my_reset_gen,
                        expected_seq=my_seq,
                        caller_role=caller_role,
                        caller_principal_id=caller_principal_id,
                        session_id=session_id,
                        origin_session_reset_gen=origin_session_reset_gen,
                        abort_check=abort_check,
                        stop_token=turn_stop_token,
                    )
                if shared["target_ep"] is not None:
                    with self._state_lock:
                        if self.epoch_id == shared["target_ep"]:
                            self._streaming_open = False
                            self._streaming_open_epoch = 0
                            self._hold_launch_epoch = 0
                            self._epoch_summarized = shared["target_ep"]
                            self._signal_epoch_done_locked(shared["target_ep"], {"epoch_id": shared["target_ep"], "resume_not_found": True})
                reply_nf = "当前没有找到与您描述相符的暂停任务，请问需要重新开始执行吗？"
                emit_ack_once(reply_nf, "RESUME_NOT_FOUND")
                return {"ok": True, "mode": "RESUME_NOT_FOUND", "reply": reply_nf, "dag": self.get_dag_snapshot(caller_role, caller_principal_id)}

            if shared["mode"] in ("SIDE_QUERY", "PAUSE_AND_SIDE_QUERY"):
                side_parts: list[str] = []
                if shared["side_answer"]:
                    side_parts.append(shared["side_answer"].rstrip("。"))
                for t in shared["raw_tasks"]:
                    tl = str(t.get("tool") or "")
                    targs = t.get("args") or {}
                    if tl == "query_online_info":
                        r = self.hal.query_online_info(str(targs.get("topic") or "general"), str(targs.get("query") or text))
                        if r.get("verified_data"):
                            side_parts.append(str(r["verified_data"]).rstrip("。"))
                    elif tl == "query_hardware_state":
                        self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot())
                        visible = self.scope_hardware_snapshot(self.hw_bb.snapshot(), caller_role, caller_principal_id)
                        side_parts.append(self.hw_bb.format_detailed_facts(
                            str(targs.get("domains") or "all"), hw_override=visible,
                        ).rstrip("。"))
                    elif is_presentation_status(tl, targs):
                        _, status_reply = self._read_presentation_status(caller_role, caller_principal_id)
                        side_parts.append(status_reply.rstrip("。"))
                    elif tl == "run_hardware_self_check":
                        rc = self.hal.run_self_check(scope=str(targs.get("scope") or "all"))
                        self.hw_bb.update_snapshot(self.hal.get_hardware_snapshot())
                        side_parts.append(self.synthesizer._format_self_check(rc).rstrip("。"))
                    elif tl == "reminder_manage" and str(targs.get("action") or "list") == "list":
                        rems = self.wg.list_reminders(status="ACTIVE", caller_role=caller_role, caller_principal_id=caller_principal_id)
                        side_parts.append(f"当前共有 {len(rems)} 条提醒" if rems else "当前没有待办提醒")
                    elif tl == "memory_query":
                        qm = self.wg.query_memory(str(targs.get("query") or text), domain=str(targs.get("domain") or "all"), caller_role=caller_role, caller_principal_id=caller_principal_id)
                        ep_s = "；".join(str(e.get("summary") or "") for e in (qm.get("episodes") or [])[:2])
                        pet_s = "；".join(f"{p['name']}常在{'/'.join(p.get('top_rooms') or ['未知'])}" for p in (qm.get("pets") or [])[:2])
                        side_parts.append(ep_s or pet_s or "记忆中暂时没有相关记录")
                side_ans = "；".join(p for p in side_parts if p)
                reply = f"{(side_ans + '。') if side_ans else '收到啦。'} 原来的任务我还在继续执行哦。"
                emit_ack_once(reply, "SIDE_QUERY")
                return {"ok": True, "mode": "SIDE_QUERY", "reply": reply, "dag": self.get_dag_snapshot(caller_role, caller_principal_id)}

            if shared["mode"] == "APPEND_QUEUE":
                known_rms_app = [str(r.get("name") or "") for r in self.wg.list_rooms()]
                append_tasks: list[dict[str, Any]] = []
                for i, task in enumerate(shared["raw_tasks"], 1):
                    candidate = {
                        **task,
                        "id": str(task.get("id") or "").strip() or f"t{i}",
                        "tool": str(task.get("tool") or "").strip(),
                    }
                    append_tasks.append(self.planner.auto_wire_task(candidate, append_tasks))
                safe_app, clean_rej, _, blk_app = SafetyKernel.filter_plan_nodes(
                    text, append_tasks, shared["rejected"], iot_devs,
                    allowed_tools=_allowed_tools_for_origin(origin, allowed_tools), hw_snap=hw_snap,
                    known_rooms=known_rms_app, defer_safe_stop_ids=PlanCompiler.deferred_safe_stop_ids(append_tasks),
                )
                if blk_app:
                    while True:
                        added_ab = False
                        kept_app = []
                        for _sa in safe_app:
                            if any(str(d) in blk_app for d in (_sa.get("depends_on") or [])):
                                _said = str(_sa.get("id") or "")
                                if _said:
                                    blk_app.add(_said)
                                clean_rej.append({"subtask": str(_sa.get("title") or _sa.get("tool") or ""), "reason": "前置依赖步骤被安全门拦截，已跳过后续动作"})
                                added_ab = True
                                continue
                            kept_app.append(_sa)
                        safe_app = kept_app
                        if not added_ab:
                            break
                prefix = f"app_{uuid.uuid4().hex[:4]}_"
                norm_ids: list[str] = []
                id_map: dict[str, str] = {}
                for i, t in enumerate(safe_app):
                    raw_id = str(t.get("id") or "").strip() or f"t{i + 1}"
                    mapped = f"{prefix}{raw_id}"
                    norm_ids.append(mapped)
                    id_map[raw_id] = mapped
                wired_app: list[dict[str, Any]] = []
                with self._state_lock:
                    existing_dag_ids = set(self.nodes.keys())
                rejected_app_ids: set[str] = set()
                for i, t in enumerate(safe_app):
                    raw_deps = [str(d) for d in (t.get("depends_on") or []) if str(d)]
                    if any((d in rejected_app_ids) or (d not in id_map and d not in existing_dag_ids) for d in raw_deps):
                        rejected_app_ids.add(str(t.get("id") or ""))
                        shared["rejected"].append({"subtask": str(t.get("title") or t.get("tool") or ""), "reason": "前置依赖步骤缺失或被拒绝，已跳过后续动作"})
                        continue
                    t2 = dict(t)
                    t2["id"] = norm_ids[i]
                    t2["depends_on"] = [id_map.get(d, d) for d in raw_deps]
                    wired_app.append(t2)
                if motion_sequence and sum(task.get("_relative_motion_index") is not None for task in wired_app) != len(motion_sequence):
                    wired_app = [task for task in wired_app if task["tool"] not in RELATIVE_MOTION_TOOLS]
                    clean_rej.append({"subtask": "底盘微动", "reason": RELATIVE_MOTION_SEQUENCE_ERROR})

                promote_to_new_epoch = False
                promote_preempt = False
                queue_full = False
                append_ep = orig_ep
                with self._state_lock:
                    if seq_box["val"] != self._utterance_seq:
                        self.bb.add_trace("APPEND_DROPPED_STALE", "🛡️ 追加期间已被新指令抢占，丢弃过期追加")
                        return {"ok": True, "dropped": "stale_append", "dag": self.get_dag_snapshot()}
                    has_live_nodes = any(n.status in ("PENDING", "RUNNING") for n in self.nodes.values())
                    if self.epoch_id != orig_ep:
                        if has_live_nodes:
                            # E.g. AUTO_RESUME started epoch_id=orig_ep+1 while APPEND_QUEUE was planning:
                            # safely preempt & suspend the newer active epoch rather than wiping it uncancelled!
                            promote_to_new_epoch = True
                            promote_preempt = True
                        else:
                            promote_to_new_epoch = True
                    elif self._epoch_summarized == orig_ep or not has_live_nodes:
                        promote_to_new_epoch = True
                    elif self._has_foreign_active_epoch_locked(caller_role, caller_principal_id):
                        return {"ok": False, "forbidden": True, "mode": "APPEND_FORBIDDEN", "error": "不能向其他用户的运行中任务追加步骤", "reply": "抱歉，当前有其他用户的任务正在执行。", "dag": self.get_dag_snapshot()}
                    elif not self._reserve_epoch_capacity_locked(wired_app):
                        queue_full = True
                    else:
                        append_ep = orig_ep
                        chassis_tail = None
                        for nid in reversed(self.node_order):
                            nd = self.nodes.get(nid)
                            if nd and "chassis" in nd.resources and nd.status in ("PENDING", "RUNNING"):
                                chassis_tail = nid
                                break
                        for idx, t in enumerate(wired_app):
                            node = self._make_dag_node(
                                t, idx, append_ep, utterance=text,
                                chassis_stop_token=turn_stop_token,
                                fitness_token=shared["turn_fitness_token"],
                                reset_generation=my_reset_gen,
                                caller_role=caller_role,
                                caller_principal_id=caller_principal_id,
                                origin_session_id=session_id,
                                origin=origin,
                                abort_check=abort_check,
                                relative_motion_index=t.get("_relative_motion_index"),
                            )
                            spec = get_action_tool_spec(node.tool, node.args)
                            needs_idle = bool(spec and spec.requires_chassis_idle)
                            if not node.depends_on and chassis_tail and ("chassis" in node.resources or needs_idle):
                                node.depends_on = [chassis_tail]
                            self.nodes[node.id] = node
                            self.node_order.append(node.id)
                        if self._shares_epoch_context_locked(caller_role, caller_principal_id):
                            self.epoch_utterance += f"；追加：{text}"
                            if len(self.epoch_utterance) > MAX_EPOCH_UTTERANCE_CHARS:
                                half = MAX_EPOCH_UTTERANCE_CHARS // 2
                                self.epoch_utterance = self.epoch_utterance[:half] + "…" + self.epoch_utterance[-(half - 1):]
                            self.epoch_rejected = (self.epoch_rejected + clean_rej)[-MAX_EPOCH_NODES:]
                            if shared["needs_observe_loop"]:
                                self._epoch_needs_observe = True
                        self._fail_cycle_nodes_locked()

                if queue_full:
                    reply = "当前任务队列已满，这一步暂时无法追加。"
                    if not _turn_invalidated():
                        self.bb.emit_proactive(
                            "SAFETY_REFUSAL", reply, priority="P1", expected_reset_gen=my_reset_gen,
                            meta={
                                "scoped_to_requester": True, "target_role": caller_role,
                                "target_principal_id": caller_principal_id, "target_session_id": session_id,
                                "target_session_reset_gen": origin_session_reset_gen,
                            },
                        )
                    return {"ok": False, "error": "task_queue_full", "reply": reply}
                if promote_to_new_epoch:
                    self.bb.add_trace("APPEND_PROMOTE", "⚡ 原任务刚收尾，自动将追加任务升级为新 Epoch 执行")
                    ep_p = claim_new_epoch(preempt=promote_preempt, suspend_old=promote_preempt)
                    if ep_p is None:
                        return {"ok": True, "dropped": "superseded", "dag": self.get_dag_snapshot()}
                    shared["target_ep"] = ep_p
                    shared["mode"] = "NEW_EPOCH"
                    shared["raw_tasks"].clear()
                    for t in safe_app:
                        insert_live_node(t, ep_p)
                    shared["rejected"] = list(clean_rej)
                else:
                    inferred_app_keep = set(shared["keep_alive"])
                    for tw in wired_app:
                        if tw.get("tool") == "media_player" and str((tw.get("args") or {}).get("action", "")).lower() in ("play", "resume", "pause"):
                            inferred_app_keep.update({"head_up", "projector_on", "media_playing"})
                        elif tw.get("tool") == "start_follow_user":
                            inferred_app_keep.add("following")
                    if inferred_app_keep:
                        self.cleanup.merge_keep_alive(inferred_app_keep, epoch_id=append_ep)
                    if not wired_app and clean_rej:
                        refusal = self.synthesizer.deterministic_summary([], clean_rej)
                        emit_ack_once(refusal, "APPEND_QUEUE")
                    elif wired_app:
                        emit_ack_once(shared["ack"] or "好的，已顺便把新任务追加到队列里了。", "APPEND_QUEUE")
                    return {"ok": True, "mode": "APPEND_QUEUE", "epoch_id": append_ep, "dag": self.get_dag_snapshot()}

            # Standard NEW_EPOCH / OVERRIDE_REPLACE / PREEMPT_AND_SUSPEND finalization
            ep = shared["target_ep"]
            if ep is not None:
                violations = [] if used_fast_plan else self.planner.verify_plan_contracts(text, shared["raw_tasks"], shared["rejected"], hw_snap=hw_snap)
                if violations and self.llm.configured and not self._is_stale(ep):
                    refresh_prompt_if_speaker_context_retired()
                    added = self.planner.escalate_missing_tasks(
                        text, sys_p, user_p, shared["raw_tasks"], violations, iot_devs, hw_snap,
                        should_abort=lambda: (
                            self.epoch_id != ep or _turn_fence_stale() or self._is_abort_triggered(abort_check)
                        ),
                    )
                    for a in added:
                        insert_live_node(a, ep)

                if SafetyKernel.utterance_attempts_wheel_unlock(text) and not any("锁" in str(r.get("reason", "")) or "锁" in str(r.get("subtask", "")) for r in shared["rejected"]):
                    shared["rejected"].append({
                        "subtask": "解除底轮安全锁",
                        "reason": "底轮安全锁严禁通过语音解除，须由物理/运维开关操作",
                    })
                for unsup in SafetyKernel.detect_unsupported_subtasks(text, iot_devs):
                    u_kws = [k for k in ("倒水", "机械臂", "扫地", "拖地", "微信", "短信", "邮件", "电话", "外卖", "空调", "窗帘", "扫地机", "加湿器", "净化器", "洗衣机", "电视", "热水器") if k in unsup["subtask"] or k in unsup["reason"]]
                    already = any(
                        (unsup["subtask"] in f"{r.get('subtask','')} {r.get('reason','')}")
                        or (u_kws and any(k in f"{r.get('subtask','')} {r.get('reason','')}" for k in u_kws))
                        for r in shared["rejected"]
                    )
                    if not already:
                        shared["rejected"].append(unsup)

                frames_to_push: list[tuple[TaskFrame, str]] = []
                refusal_to_emit = ""
                release_needed_now = False
                pre_needed: set[str] = set()
                is_empty_epoch = False
                snapshot_owners = self._snapshot_owner_ids(caller_role, caller_principal_id)

                with self._state_lock:
                    if self.epoch_id == ep:
                        self._epoch_needs_observe = bool(shared["needs_observe_loop"])
                        seen_r = {(r.get("subtask"), r.get("reason")) for r in self.epoch_rejected}
                        for r in shared["rejected"]:
                            k = (r.get("subtask"), r.get("reason"))
                            if k not in seen_r:
                                seen_r.add(k)
                                self.epoch_rejected.append(r)
                        self._fail_cycle_nodes_locked()
                        if motion_sequence is not None:
                            motion_chain_sealed = bool(
                                motion_sequence and motion_chain_valid and len(staged_motion_ids) == len(motion_sequence)
                                and motion_dependencies_admitted_locked()
                            )
                            if not motion_chain_sealed:
                                reject_motion_sequence_locked()
                        ordered = [
                            self.nodes[nid] for nid in self.node_order
                            if nid in self.nodes and (motion_sequence is None or motion_chain_sealed or nid not in staged_motion_ids)
                        ]
                        needed_all = self._infer_needed_leases(ordered)
                        keep = set(shared["keep_alive"])
                        if any(n.tool == "media_player" and str(n.args.get("action", "")).lower() in ("play", "resume", "pause") for n in ordered):
                            keep.update({"head_up", "projector_on", "media_playing"})
                        if any(n.tool == "presentation_control" and str(n.args.get("action", "")).lower() in ("open", "next_page", "prev_page", "goto_page") for n in ordered):
                            keep.update({"head_up", "projector_on"})
                        if any(n.tool == "start_follow_user" for n in ordered):
                            keep.add("following")

                        explicitly_stops_media = any(
                            (n.tool == "media_player" and str(n.args.get("action", "")).lower() == "stop")
                            or (n.tool == "projector_control" and str(n.args.get("power", "")).lower() == "off")
                            or (n.tool == "head_control" and safe_float(n.args.get("pitch_deg"), 0.0) < 12.0)
                            for n in ordered
                        )
                        explicitly_stops_follow = any(n.tool == "stop_motion" for n in ordered)
                        has_mobility = any(n.tool in MOBILITY_TOOLS for n in ordered)

                        if explicitly_stops_media:
                            keep -= {"head_up", "head_tilted", "projector_on", "media_playing"}

                        prior_leases = shared["prior_leases"] | set(self.cleanup.snapshot()["active_leases"])
                        prior_keep = set(shared["prior_keep_alive"]) | self.cleanup.get_keep_alive()
                        uses_physical_media_conflict = any(
                            any(r in ("chassis", "motion_domain", "head", "projector", "media", "fitness") for r in n.resources)
                            and n.tool not in ("media_player", "projector_control", "presentation_control")
                            for n in ordered
                        )
                        uses_chassis_conflict = any(
                            "chassis" in n.resources or "motion_domain" in n.resources or (
                                (spec := get_action_tool_spec(n.tool, n.args)) is not None and spec.requires_chassis_idle
                            )
                            for n in ordered
                        ) and not any(n.tool in ("start_follow_user", "modify_follow_speed") for n in ordered)

                        # Preserve non-conflicting persistent leases ONLY when not explicitly stopping them
                        _META_GOV_TOOLS = {
                            "autonomy_grant_manage",
                            "memory_upsert",
                            "memory_forget",
                            "memory_query",
                            "reminder_manage",
                            "query_hardware_state",
                            "query_online_info",
                        }
                        only_meta_gov = bool(ordered) and all(n.tool in _META_GOV_TOOLS for n in ordered)
                        preserved_prior = set(prior_keep)
                        if explicitly_stops_media or uses_physical_media_conflict:
                            preserved_prior -= {"head_up", "head_tilted", "projector_on", "media_playing"}
                        if explicitly_stops_follow or uses_chassis_conflict:
                            preserved_prior.discard("following")
                        if preserved_prior and (only_meta_gov or shared["mode"] != "OVERRIDE_REPLACE"):
                            keep.update(preserved_prior)
                            needed_all.update(preserved_prior)

                        # Freeze interrupted persistent movie session ONLY if physically interrupted (NEVER when user asked to close movie!)
                        if (
                            prior_movie_info is not None
                            and not explicitly_stops_media
                            and "media_playing" not in needed_all
                            and uses_physical_media_conflict
                            and shared["mode"] != "OVERRIDE_REPLACE"
                        ):
                            now_t = time.time()
                            frame_role, frame_owner = (
                                self.cleanup.get_lease_owner("media_playing")
                                or self.cleanup.get_lease_owner("projector_on")
                                or (caller_role or "user", caller_principal_id or "")
                            )
                            title_m = (
                                prior_movie_info["title"]
                                if self._caller_owns_principal(frame_role, frame_owner, prior_movie_info["title_owner"])
                                else ""
                            )
                            media_args = {"action": "resume", **({"title": title_m} if title_m else {})}
                            movie_node = {
                                "id": "resume_media",
                                "tool": "media_player",
                                "title": f"继续播放《{title_m}》" if title_m else "继续播放媒体",
                                "args": media_args,
                                "depends_on": [],
                                "resources": resolve_node_resources("media_player", media_args),
                                "epoch_id": ep - 1,
                                "status": "PAUSED",
                                "started_at": 0.0,
                                "ended_at": 0.0,
                                "result": {},
                                "error": "",
                            }
                            movie_frame = TaskFrame(
                                frame_id=f"tf_{uuid.uuid4().hex[:8]}",
                                original_utterance=f"播放《{title_m}》" if title_m else "播放媒体",
                                pause_reason="SIDE_PREEMPT",
                                status="SUSPENDED",
                                created_at=now_t,
                                paused_at=now_t,
                                nodes=[movie_node],
                                checkpoints={
                                    "media": {
                                        "title": title_m,
                                        "mode": prior_movie_info["mode"],
                                        "origin_room": prior_movie_info["origin_room"],
                                        "head_pitch_deg": prior_movie_info["head_pitch_deg"],
                                    },
                                    "_caller": {"role": frame_role, "principal_id": frame_owner},
                                },
                                required_leases=["head_up", "projector_on", "media_playing"],
                                keep_alive=["head_up", "projector_on", "media_playing"],
                                origin_room=prior_movie_info["origin_room"],
                                origin_iot=prior_movie_info["origin_iot"],
                            )
                            frames_to_push.append((movie_frame, f"🧊 离开投影位前已冻结观影会话 {movie_frame.frame_id}「{movie_frame.original_utterance}」待事后询问恢复"))

                        # Freeze interrupted persistent FOLLOW session when physically preempted
                        if (
                            prior_follow_info is not None
                            and not explicitly_stops_follow
                            and "following" not in needed_all
                            and uses_chassis_conflict
                            and shared["mode"] != "OVERRIDE_REPLACE"
                        ):
                            now_t = time.time()
                            spd_f = prior_follow_info["speed_mps"]
                            follow_node = {
                                "id": "resume_follow",
                                "tool": "start_follow_user",
                                "title": "继续跟随用户",
                                "args": {"speed_mps": spd_f},
                                "depends_on": [],
                                "resources": resolve_node_resources("start_follow_user", {"speed_mps": spd_f}),
                                "epoch_id": ep - 1,
                                "status": "PAUSED",
                                "started_at": 0.0,
                                "ended_at": 0.0,
                                "result": {},
                                "error": "",
                            }
                            follow_frame = TaskFrame(
                                frame_id=f"tf_{uuid.uuid4().hex[:8]}",
                                original_utterance="跟着我走",
                                pause_reason="SIDE_PREEMPT",
                                status="SUSPENDED",
                                created_at=now_t,
                                paused_at=now_t,
                                nodes=[follow_node],
                                checkpoints={
                                    "follow": {"speed_mps": spd_f},
                                    "_caller": {
                                        "role": (self.cleanup.get_lease_owner("following") or (caller_role or "user", caller_principal_id or ""))[0],
                                        "principal_id": (self.cleanup.get_lease_owner("following") or (caller_role or "user", caller_principal_id or ""))[1],
                                    },
                                },
                                required_leases=["following"],
                                keep_alive=["following"],
                                origin_room=prior_follow_info["origin_room"],
                                origin_iot=prior_follow_info["origin_iot"],
                            )
                            frames_to_push.append((follow_frame, f"🧊 插队前已冻结跟随会话 {follow_frame.frame_id} 待事后评估恢复"))

                        foreign_leases = self.cleanup.blocking_leases(prior_leases, caller_role, caller_principal_id)
                        touched_leases = set().union(*(affected_lease_names(n.tool, n.args) for n in ordered))
                        if foreign_leases & touched_leases:
                            for nd_f in self.nodes.values():
                                if nd_f.epoch_id == ep and nd_f.status in ("PENDING", "RUNNING"):
                                    nd_f.status = "CANCELLED"
                                    nd_f.ended_at = time.time()
                                    self._signal_node_cancel(nd_f.epoch_id, nd_f.id)
                            self._streaming_open = False
                            self._hold_launch_epoch = 0
                            self._epoch_summarized = ep
                            self._signal_epoch_done_locked(ep, {"epoch_id": ep, "forbidden": True})
                            return {
                                "ok": False, "forbidden": True, "mode": "LEASE_FORBIDDEN",
                                "error": "当前设备正被其他用户的会话占用",
                                "reply": "抱歉，当前设备正由其他用户使用，暂时不能中断对方。",
                                "dag": self.get_dag_snapshot(
                                    caller_role, caller_principal_id, owned_person_ids=snapshot_owners,
                                ),
                            }
                        self.cleanup.set_keep_alive(keep | foreign_leases, epoch_id=ep)
                        pre_needed = needed_all | keep
                        # Chassis motion requires a lowered head and an inactive projector.
                        if has_mobility:
                            pre_needed -= {"head_up", "head_tilted", "projector_on", "media_playing"}
                        pre_needed.update(foreign_leases)
                        release_needed_now = bool(prior_leases - pre_needed)

                        if not ordered:
                            is_empty_epoch = True
                            refusal_to_emit = ("" if cancelled_stream_tools else shared["ack"]) or (
                                self.synthesizer.deterministic_summary([], list(self.epoch_rejected))
                                if self.epoch_rejected
                                else ""
                            )

                # Push frozen frames OUTSIDE _state_lock (strict lock order!)
                for fr, trace_msg in frames_to_push:
                    if publish_side_preemption_checkpoint(fr, ep):
                        self.bb.add_trace("TASK_FRAME_FROZEN", trace_msg)

                # Run pre-task lease handoff BEFORE releasing _streaming_open & _hold_launch_epoch!
                if release_needed_now and not self._is_stale(ep) and not _turn_invalidated():
                    pre_handoff_ftok = int(self.hal.get_fitness_cancel_token()) if hasattr(self.hal, "get_fitness_cancel_token") else 0
                    cleaned_pre = self.cleanup.release_unused(
                        pre_needed,
                        reason="pre_task_handoff",
                        max_epoch=ep - 1,
                        fence_epoch=ep,
                        is_stale=lambda: (self._is_stale(ep) or _turn_invalidated()),
                        expected_stop_token=turn_stop_token,
                    )
                    if "follow_stop" in cleaned_pre:
                        self._clear_idle_follow_state()
                    if "fitness_stop" in cleaned_pre:
                        post_handoff_ftok = int(self.hal.get_fitness_cancel_token()) if hasattr(self.hal, "get_fitness_cancel_token") else pre_handoff_ftok
                        planned_ftok = int(getattr(self.cleanup, "last_fitness_token", post_handoff_ftok) or post_handoff_ftok)
                        _abort_now = self._is_abort_triggered(abort_check)
                        with self._state_lock:
                            if self.epoch_id == ep and not _turn_fence_stale() and not _abort_now:
                                if post_handoff_ftok > pre_handoff_ftok and post_handoff_ftok == planned_ftok:
                                    for nid_h in self.node_order:
                                        nd_h = self.nodes.get(nid_h)
                                        if nd_h and nd_h.epoch_id == ep and nd_h.tool == "fitness_counter":
                                            if nd_h.fitness_token in (None, shared["turn_fitness_token"], pre_handoff_ftok):
                                                nd_h.fitness_token = post_handoff_ftok

                if is_empty_epoch and refusal_to_emit and not self._is_stale(ep):
                    emit_ack_once(refusal_to_emit, shared["mode"] or "NEW_EPOCH")

                with self._state_lock:
                    if self.epoch_id == ep:
                        motion_chain_released = motion_chain_sealed
                        self._streaming_open = False
                        if self._streaming_open_epoch == ep:
                            self._streaming_open_epoch = 0
                        if self._hold_launch_epoch == ep:
                            self._hold_launch_epoch = 0
                        if is_empty_epoch:
                            self._epoch_summarized = ep
                            self._signal_epoch_done_locked(
                                ep,
                                {"epoch_id": ep, "reply": refusal_to_emit, "rejected": list(self.epoch_rejected)},
                            )

            return {
                "ok": True,
                "mode": shared["mode"] or "NEW_EPOCH",
                "epoch_id": ep,
                "reply": "" if cancelled_stream_tools else shared["ack"],
                "skills": skill_ids,
                "rejected": shared["rejected"],
                "dag": self.get_dag_snapshot(),
            }
        finally:
            if turn_id:
                with self._state_lock:
                    self._active_turn_owners.pop(turn_id, None)
            ep_fin = shared.get("target_ep")
            if ep_fin is not None:
                self._settle_stale_session_epoch(ep_fin, abort_check)
                with self._state_lock:
                    if self._stream_cancel_scope is not None and self._stream_cancel_scope[0] == ep_fin:
                        self._stream_cancel_scope = None
                    if self.epoch_id == ep_fin:
                        if motion_sequence is not None and not motion_chain_released:
                            reject_motion_sequence_locked()
                        if self._streaming_open:
                            self._streaming_open = False
                        if self._streaming_open_epoch == ep_fin:
                            self._streaming_open_epoch = 0
                        if self._hold_launch_epoch == ep_fin:
                            self._hold_launch_epoch = 0
