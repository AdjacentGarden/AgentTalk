"""Lightweight Deterministic Digital Twin (`MockRobotHAL`) with Live Fault Injection & HardwareEventBus.

Runs completely in-memory with zero 3D Isaac Sim dependency.
Supports:
  - 6-domain hardware telemetry (`HardwareSnapshot`)
  - Interruptible async navigation (interpolates pose smoothly so mid-nav barge-in works!)
  - Interruptible follow mode & speed control
  - Interruptible fitness rep counting with live progress callbacks
  - Head pitch + automatic `sensor_gate_enabled` coupling (>=12 deg)
  - Projection & media playback states
  - Safe IoT lights + irreversible high-risk `feeder_01`
  - Camera capture, async background recording, local NPU face recognition, reminders
  - Live hardware fault injection (low battery, wheel lock, SAFE_STOP, NPU overheat, sensor/IoT offline, low disk)
    that triggers immediate `HardwareEvent` alerts via subscribed callbacks.
"""
from __future__ import annotations

import math
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .hal import ActuatorCommitCheck, HardwareEvent, HardwareSnapshot
from .safety_kernel import normalize_camera_selector


DEFAULT_ROOMS_GROUND_TRUTH: dict[str, dict[str, Any]] = {
    "客厅": {
        "x": 0.0, "y": 0.0, "yaw": 0.0, "pet_present": False, "light_did": "light_living_01",
        "items": {"遥控器": "客厅茶几左侧放着电视遥控器", "水杯": "客厅茶几上有一个白色陶瓷杯"},
    },
    "客厅白墙": {
        "x": 1.2, "y": -0.6, "yaw": 1.57, "pet_present": False, "light_did": "light_living_01",
        "items": {},
    },
    "卧室": {
        "x": 3.2, "y": 1.6, "yaw": -0.3, "pet_present": True,
        "pet_desc": "一只橘猫正趴在卧室床尾地毯上打盹", "light_did": "light_bedroom_01",
        "items": {"猫": "一只橘猫正趴在卧室床尾地毯上打盹", "橘猫": "一只橘猫正趴在卧室床尾地毯上打盹", "充电器": "卧室床头柜上插着手机充电器"},
    },
    "书房": {
        "x": -2.4, "y": 1.8, "yaw": 0.5, "pet_present": False, "light_did": "light_study_01",
        "items": {"眼镜": "书房书桌电脑旁边放着一副黑框眼镜", "钥匙": "书房书桌角落放着一串门钥匙", "电脑": "书房书桌上开着一台笔记本电脑"},
    },
}

_ROOM_LUMA_LIT = 128.0
_ROOM_LUMA_UNLIT = 14.2


@dataclass(frozen=True)
class _ChassisFaultFence:
    epoch_id: int
    stopped_follow_token: int
    stop_token: int


@dataclass
class _FitnessRunFault:
    run_id: str = ""
    epoch_id: Optional[int] = None
    code: str = ""
    message: str = ""
    target_count: int = 0


class MockRobotHAL:
    """In-memory RobotHAL digital twin + hardware fault injector."""

    backend_name = "mock_hal"
    supports_content_ownership = True
    supports_media_cancel = True
    supports_fitness_start_target = True

    def __init__(self, speed_scale: float = 1.0) -> None:
        self._lock = threading.RLock()
        self._epoch = 0
        self.speed_scale = max(0.01, float(speed_scale))
        self._listeners: list[Callable[[HardwareEvent], None]] = []
        self._nav_thread: Optional[threading.Thread] = None
        self._nav_cancel = threading.Event()
        self._fit_cancel = threading.Event()
        self._fit_run_fault = _FitnessRunFault()
        self._motion_execution_cancel: Optional[threading.Event] = None
        self._fitness_execution_cancel: Optional[threading.Event] = None
        self._media_execution_cancel: Optional[threading.Event] = None
        self._media_token = 0
        self._chassis_stop_token: int = 0
        self._motion_owner_token: int = 0
        self._follow_token: int = 0
        self._fitness_edit_seqs: dict[str, int] = {}
        self._fitness_cancel_token: int = 0
        self._fitness_run_seq: int = 0
        self._active_fitness_run_id: str = ""
        self._autonomy_grant_version: int = 0
        self._committed_relative_actions: OrderedDict[str, int] = OrderedDict()
        self._iot_write_seq: dict[str, int] = {}
        self._last_snap_ts: float = 0.0

        self._init_state()

    def _init_state(self) -> None:
        self._arrived_room: tuple[str, float, float] | None = None
        self._power: dict[str, Any] = {
            "battery_pct": 82.0,
            "voltage_v": 24.8,
            "charging": False,
            "low_battery_warn": False,
            "est_runtime_min": 148,
        }
        self._mobility: dict[str, Any] = {
            "nav_stack_state": "NAVIGATION",  # NAVIGATION | IDLE | SAFE_STOP | FAULT
            "motion_mode": "IDLE",            # IDLE | NAV | FOLLOW | MICRO_MOVE
            "wheels_inhibited": False,
            "wheel_inhibit_reason": "",
            "pose": {"x": 0.0, "y": 0.0, "yaw": 0.0, "known_room": "客厅", "loc_conf": 0.98},
            "nav_target": None,
            "follow_speed_mps": 0.75,
            "collision_monitor_active": True,
            "tof_front_m": 1.65,
            "last_fault_code": None,
            "last_fault_detail": "",
        }
        self._actuators: dict[str, Any] = {
            "head_pitch_deg": 0.0,
            "sensor_gate_enabled": False,
            "projector_power": "off",
            "projector_mode": "idle",
            "media_state": "stopped",
            "media_title": "",
            "volume_pct": 60,
            "muted": False,
            "presentation_state": "closed",
            "presentation_title": "",
            "presentation_page": 0,
            "presentation_total_pages": 12,
            "fitness_state": "idle",
            "fitness_exercise": "",
            "fitness_count": 0,
            "fitness_target": 0,
        }
        self._sensors: dict[str, Any] = {
            "front_cam_ok": True,
            "back_cam_ok": True,
            "lidar_ok": True,
            "imu_ok": True,
            "rk3588_cpu_pct": 16.4,
            "npu_main_temp_c": 51.2,
            "rk1828_1_ok": True,
            "rk1828_2_pet_ok": True,
            "disk_free_gb": 18.6,
        }
        self._connectivity: dict[str, Any] = {
            "wifi_ok": True,
            "mijia_iot_ok": True,
            "cloud_omni_ok": True,
            "local_a100_ok": False,
        }
        self._iot_devices: dict[str, dict[str, Any]] = {
            "light_living_01": {
                "did": "light_living_01",
                "display_name": "客厅吸顶灯",
                "room_name": "客厅",
                "device_type": "light",
                "power": "on",
                "reversible": True,
                "risk_level": "low",
            },
            "light_bedroom_01": {
                "did": "light_bedroom_01",
                "display_name": "卧室主灯",
                "room_name": "卧室",
                "device_type": "light",
                "power": "off",
                "reversible": True,
                "risk_level": "low",
            },
            "light_study_01": {
                "did": "light_study_01",
                "display_name": "书房台灯",
                "room_name": "书房",
                "device_type": "light",
                "power": "off",
                "reversible": True,
                "risk_level": "low",
            },
            "feeder_01": {
                "did": "feeder_01",
                "display_name": "宠物自动投食机",
                "room_name": "客厅",
                "device_type": "feeder",
                "power": "idle",
                "reversible": False,
                "risk_level": "high",
            },
        }
        self._reminders: list[dict[str, Any]] = []
        self._runtime_overlay: dict[str, Any] = {
            "epoch_id": 0,
            "active_leases": [],
            "running_tasks": [],
        }

    # --- Epoch fencing ---
    def advance_epoch(self, new_epoch: int) -> int:
        with self._lock:
            self._epoch = max(self._epoch, int(new_epoch))
            self._runtime_overlay["epoch_id"] = self._epoch
            return self._epoch

    def current_epoch(self) -> int:
        with self._lock:
            return self._epoch

    def get_chassis_stop_token(self) -> int:
        with self._lock:
            return self._chassis_stop_token

    def get_active_follow_token(self) -> Optional[int]:
        with self._lock:
            return self._follow_token if self._mobility["motion_mode"] == "FOLLOW" else None

    def get_fitness_cancel_token(self) -> int:
        with self._lock:
            return self._fitness_cancel_token

    def _record_committed_action_locked(self, action_id: str, epoch_id: Optional[int]) -> None:
        if not action_id:
            return
        self._committed_relative_actions[action_id] = int(epoch_id if epoch_id is not None else self._epoch)
        self._committed_relative_actions.move_to_end(action_id)
        while len(self._committed_relative_actions) > 512:
            self._committed_relative_actions.popitem(last=False)

    def is_action_committed(self, action_id: str) -> bool:
        aid = str(action_id or "").strip()
        if not aid:
            return False
        with self._lock:
            return aid in self._committed_relative_actions

    def bump_autonomy_grant_version(self) -> int:
        with self._lock:
            self._autonomy_grant_version += 1
            return self._autonomy_grant_version

    def get_autonomy_grant_version(self) -> int:
        with self._lock:
            return self._autonomy_grant_version

    def get_iot_write_seq(self, did: str) -> int:
        with self._lock:
            return int(self._iot_write_seq.get(str(did or "").strip(), 0))

    def is_moving(self) -> bool:
        with self._lock:
            return str(self._mobility.get("motion_mode") or "IDLE") in ("NAV", "FOLLOW", "MICRO_MOVE")

    def _is_fenced(self, epoch_id: Optional[int]) -> bool:
        if epoch_id is None:
            return False
        with self._lock:
            return int(epoch_id) < self._epoch

    def _commit_refusal_locked(
        self, epoch_id: Optional[int], cancel_event: Optional[threading.Event],
        can_commit: Optional[ActuatorCommitCheck], expected_grant_version: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        if self._is_fenced(epoch_id):
            return {"ok": False, "stale_epoch": True}
        if cancel_event is not None and cancel_event.is_set():
            return {"ok": False, "cancelled": True, "error": "任务已被取消"}
        if expected_grant_version is not None and int(expected_grant_version) != self._autonomy_grant_version:
            return {"ok": False, "cancelled": True, "grant_revoked": True, "error": "自主授权已撤销或变更"}
        if can_commit is not None and not can_commit(dict(self._actuators)):
            return {"ok": False, "cancelled": True, "error": "task_commit_no_longer_authorized"}
        return None

    def update_runtime_overlay(self, active_leases: list[str], running_tasks: list[dict[str, Any]]) -> None:
        with self._lock:
            self._runtime_overlay["epoch_id"] = self._epoch
            self._runtime_overlay["active_leases"] = list(active_leases)
            self._runtime_overlay["running_tasks"] = list(running_tasks)

    # --- Events ---
    def subscribe_events(self, callback: Callable[[HardwareEvent], None]) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def unsubscribe_events(self, callback: Callable[[HardwareEvent], None]) -> None:
        with self._lock:
            self._listeners = [cb for cb in self._listeners if cb != callback]

    def _emit(
        self,
        priority: str,
        category: str,
        code: str,
        message: str,
        data: Optional[dict[str, Any]] = None,
        epoch_id: Optional[int] = None,
        *,
        fitness_fault_run_id: Optional[str] = None,
        stopped_follow_token: Optional[int] = None,
        chassis_fault: Optional[_ChassisFaultFence] = None,
    ) -> HardwareEvent:
        if chassis_fault is not None:
            epoch_id = chassis_fault.epoch_id
            stopped_follow_token = chassis_fault.stopped_follow_token
        with self._lock:
            ep_now = epoch_id if epoch_id is not None else self._epoch
            listeners = list(self._listeners)
        ev = HardwareEvent(
            event_id=f"hw_{uuid.uuid4().hex[:8]}",
            ts=round(time.time(), 3),
            priority=priority,
            category=category,
            code=code,
            message=message,
            epoch_id=ep_now,
            data=dict(data or {}),
        )
        if fitness_fault_run_id is not None:
            # Share the run identity with the local orchestrator only. It is not a public alert field.
            setattr(ev, "_fitness_fault_run_id", fitness_fault_run_id)
        if stopped_follow_token is not None:
            setattr(ev, "_stopped_follow_token", stopped_follow_token)
        if chassis_fault is not None:
            setattr(ev, "_chassis_fault_stop_token", chassis_fault.stop_token)
        for cb in listeners:
            try:
                cb(ev)
            except Exception:
                pass
        return ev

    # --- Telemetry & Diagnostics ---
    def _infer_room_label_locked(self) -> str:
        px = float(self._mobility["pose"]["x"])
        py = float(self._mobility["pose"]["y"])
        if self._arrived_room is not None:
            name, x, y = self._arrived_room
            if math.hypot(px - x, py - y) <= 1.2:
                return name
            self._arrived_room = None
        best_name, best_d = "走廊", 999.0
        for rname, info in DEFAULT_ROOMS_GROUND_TRUTH.items():
            d = math.hypot(px - info["x"], py - info["y"])
            if d < best_d and d <= 1.2:
                best_d = d
                best_name = rname
        return best_name

    def get_hardware_snapshot(self, max_cache_age_s: float = 0.0) -> HardwareSnapshot:
        with self._lock:
            room = self._infer_room_label_locked()
            self._mobility["pose"]["known_room"] = room
            sensors = dict(self._sensors)
            light_id = DEFAULT_ROOMS_GROUND_TRUTH.get(room, {}).get("light_did")
            light = self._iot_devices.get(light_id) if light_id else None
            if sensors.get("front_cam_ok") and light is not None:
                # The simulated forward camera observes the robot's room under the same lock as the lamp.
                sensors["mean_luma"] = _ROOM_LUMA_LIT if light.get("power") == "on" else _ROOM_LUMA_UNLIT
            ts_now = max(time.time(), self._last_snap_ts + 1e-6)
            self._last_snap_ts = ts_now
            return HardwareSnapshot(
                ts=ts_now,
                backend=self.backend_name,
                power=dict(self._power),
                mobility={
                    **{k: v for k, v in self._mobility.items() if k != "pose"},
                    "pose": dict(self._mobility["pose"]),
                },
                actuators=dict(self._actuators),
                sensors_and_compute=sensors,
                connectivity=dict(self._connectivity),
                runtime={
                    "epoch_id": self._runtime_overlay["epoch_id"],
                    "active_leases": list(self._runtime_overlay["active_leases"]),
                    "running_tasks": list(self._runtime_overlay["running_tasks"]),
                },
            )

    def run_self_check(self, scope: str = "all") -> dict[str, Any]:
        snap = self.get_hardware_snapshot()
        issues: list[dict[str, str]] = []
        checks: dict[str, str] = {}

        if scope in ("all", "power"):
            bat = float(snap.power["battery_pct"])
            if bat <= 10.0 and not snap.power["charging"]:
                checks["power"] = "CRITICAL"
                issues.append({"domain": "power", "severity": "critical", "detail": f"电量极低({bat:.0f}%)，已触发移动保护"})
            elif bat <= 20.0 and not snap.power["charging"]:
                checks["power"] = "WARN"
                issues.append({"domain": "power", "severity": "warn", "detail": f"电量偏低({bat:.0f}%)，建议尽快充电"})
            else:
                checks["power"] = "OK"

        if scope in ("all", "mobility"):
            if snap.mobility["wheels_inhibited"]:
                checks["wheels"] = "LOCKED"
                issues.append({"domain": "mobility", "severity": "warn", "detail": f"底轮处于安全锁止({snap.mobility['wheel_inhibit_reason'] or '硬件锁'})"})
            else:
                checks["wheels"] = "OK"
            nav_st = snap.mobility["nav_stack_state"]
            if nav_st in ("SAFE_STOP", "FAULT"):
                checks["nav_stack"] = nav_st
                issues.append({"domain": "mobility", "severity": "critical", "detail": f"导航栈处于 {nav_st}({snap.mobility['last_fault_code'] or '安全保护'})"})
            else:
                checks["nav_stack"] = "OK"

        if scope in ("all", "sensors"):
            for k, label in (
                ("front_cam_ok", "前置摄像头"),
                ("back_cam_ok", "后置摄像头"),
                ("lidar_ok", "激光雷达"),
                ("imu_ok", "IMU 姿态传感器"),
                ("rk1828_1_ok", "RK1828 推理卡1"),
                ("rk1828_2_pet_ok", "RK1828 寻宠卡2"),
            ):
                ok = bool(snap.sensors_and_compute.get(k, True))
                checks[k] = "OK" if ok else "FAULT"
                if not ok:
                    issues.append({"domain": "sensors", "severity": "critical", "detail": f"{label}离线或异常"})
            temp = float(snap.sensors_and_compute.get("npu_main_temp_c", 50.0))
            if temp >= 85.0:
                checks["thermal"] = "OVERHEAT"
                issues.append({"domain": "sensors", "severity": "critical", "detail": f"主 NPU 温度过高({temp:.1f}℃)"})
            else:
                checks["thermal"] = "OK"
            disk = float(snap.sensors_and_compute.get("disk_free_gb", 10.0))
            if disk < 2.0:
                checks["disk"] = "LOW"
                issues.append({"domain": "sensors", "severity": "warn", "detail": f"根分区磁盘余量偏低({disk:.1f}GB)"})
            else:
                checks["disk"] = "OK"

        if scope in ("all", "iot"):
            if not snap.connectivity.get("mijia_iot_ok", True):
                checks["iot"] = "OFFLINE"
                issues.append({"domain": "connectivity", "severity": "warn", "detail": "智能家居 IoT 网关离线"})
            else:
                checks["iot"] = "OK"

        return {
            "ok": True,
            "scope": scope,
            "overall_healthy": len(issues) == 0,
            "checks": checks,
            "issues": issues,
            "snapshot": snap.to_dict(),
        }

    def recover_safe_stop(
        self, epoch_id: Optional[int] = None, *,
        cancel_event: Optional[threading.Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]:
        with self._lock:
            if refusal := self._commit_refusal_locked(epoch_id, cancel_event, can_commit):
                return refusal if "stale_epoch" not in refusal else {**refusal, "error": "stale_epoch"}
            if self._mobility["nav_stack_state"] not in ("SAFE_STOP", "FAULT"):
                return {
                    "ok": True,
                    "recovered": False,
                    "message": f"底盘当前处于正常态（{self._mobility['nav_stack_state']}），无需恢复。",
                }
            if not self._sensors.get("lidar_ok", True):
                return {
                    "ok": False,
                    "recovered": False,
                    "error": "激光雷达仍处于离线状态，无法退出 SAFE_STOP 保护态。",
                }
            if not self._sensors.get("imu_ok", True):
                return {
                    "ok": False,
                    "recovered": False,
                    "error": "IMU 姿态传感器仍处于离线状态，无法退出 SAFE_STOP 保护态。",
                }
            raw_tof = self._mobility.get("tof_front_m", 1.5)
            try:
                tof_val = float(raw_tof)
            except (TypeError, ValueError):
                tof_val = float("nan")
            if (not math.isfinite(tof_val)) or tof_val < 0.30:
                return {
                    "ok": False,
                    "recovered": False,
                    "error": f"前方 ToF 读数无效或存在近距离障碍物({tof_val!r} < 0.30m)，请先确认传感器正常并清除障碍物后再恢复 SAFE_STOP。",
                }
            self._mobility["nav_stack_state"] = "NAVIGATION"
            self._mobility["motion_mode"] = "IDLE"
            self._mobility["last_fault_code"] = None
            self._mobility["last_fault_detail"] = ""
        self._emit("P3", "RECOVERY", "SAFE_STOP_RECOVERED", "安全急停保护已解除，底盘恢复导航就绪态。")
        return {"ok": True, "recovered": True, "nav_stack_state": "NAVIGATION"}

    # --- Live Fault Injection & Hardware Mutation (for Web Debug Panel & Unit Tests) ---
    def _stop_fitness_for_fault_locked(self, code: str, message: str) -> str:
        fault = self._fit_run_fault
        if self._actuators["fitness_state"] == "running" and not self._fit_cancel.is_set():
            fault.code = code
            fault.message = message
            fault.target_count = int(self._actuators["fitness_target"])
        self._actuators["fitness_state"] = "idle"
        self._fitness_cancel_token += 1
        self._fitness_execution_cancel = None
        self._fit_cancel.set()
        if fault.code and fault.epoch_id == self._epoch:
            return fault.run_id
        return ""

    def _stop_chassis_for_fault_locked(self) -> _ChassisFaultFence:
        self._nav_cancel.set()
        self._mobility.update(motion_mode="IDLE", nav_target=None)
        return _ChassisFaultFence(self._epoch, self._follow_token, self._chassis_stop_token)

    def _stop_follow_locked(self, *, camera_fault: bool = False) -> tuple[int, int] | None:
        if self._mobility["motion_mode"] != "FOLLOW":
            return None
        stopped = self._epoch, self._follow_token
        self._nav_cancel.set()
        if self._motion_execution_cancel is not None:
            self._motion_execution_cancel.set()
        self._motion_execution_cancel = None
        self._motion_owner_token += 1
        self._follow_token += 1
        self._mobility.update(motion_mode="IDLE", nav_target=None)
        if camera_fault:
            self._mobility.update(
                last_fault_code="FRONT_CAM_OFFLINE", last_fault_detail="前置摄像头离线，已停止视觉跟随",
            )
        return stopped

    def inject_fault(self, preset: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        p = dict(params or {})
        numeric_param = {
            "low_battery": ("battery_pct", 12.0),
            "safe_stop": ("tof_front_m", 0.18),
            "npu_overheat": ("temp_c", 89.5),
            "low_disk": ("disk_free_gb", 0.9),
            "clear_obstacle": ("tof_front_m", 1.45),
        }.get(preset)
        if numeric_param is not None:
            field, default = numeric_param
            raw = p.get(field, default)
            try:
                value = math.nan if isinstance(raw, bool) else float(raw)
            except (OverflowError, TypeError, ValueError):
                value = math.nan
            if not math.isfinite(value):
                return {"ok": False, "error": f"invalid_nonfinite_{field}"}
            if field == "battery_pct" and not 0.0 <= value <= 100.0:
                return {"ok": False, "error": "invalid_battery_pct"}
            p[field] = value

        ev: Optional[HardwareEvent] = None
        if preset == "low_battery":
            pct = p["battery_pct"]
            runtime_min = max(5, int(pct * 1.5))
            chassis_fault = None
            with self._lock:
                self._power["battery_pct"] = pct
                self._power["voltage_v"] = round(21.5 + pct * 0.04, 2)
                self._power["charging"] = False
                self._power["low_battery_warn"] = pct <= 20.0
                self._power["est_runtime_min"] = runtime_min
                if pct <= 10.0:
                    chassis_fault = self._stop_chassis_for_fault_locked()
            prio = "P0" if pct <= 10.0 else "P3"
            ev = self._emit(
                prio,
                "LOW_BATTERY",
                f"LOW_BATTERY_{int(pct)}",
                f"电量提醒：机器人当前电量仅剩 {pct:.0f}%，请尽快安排充电。"
                + ("已触发极低电保护暂停底盘移动。" if pct <= 10.0 else ""),
                data={"battery_pct": pct},
                chassis_fault=chassis_fault,
            )

        elif preset == "critical_battery":
            return self.inject_fault("low_battery", {"battery_pct": 8.0})

        elif preset == "wheel_lock":
            locked = bool(p.get("locked", True))
            reason = str(p.get("reason", "物理运维锁轮开关已启用")) if locked else ""
            with self._lock:
                self._mobility["wheels_inhibited"] = locked
                self._mobility["wheel_inhibit_reason"] = reason
                chassis_fault = self._stop_chassis_for_fault_locked() if locked else None
            if locked:
                ev = self._emit(
                    "P0",
                    "SAFETY_FAULT",
                    "WHEELS_INHIBITED",
                    "安全提示：底轮安全锁已启用，我已停稳并暂停一切底盘移动。",
                    data={"wheels_inhibited": True},
                    chassis_fault=chassis_fault,
                )
            else:
                ev = self._emit("P3", "RECOVERY", "WHEELS_UNLOCKED_ADMIN", "运维面板已解除底轮安全锁。")

        elif preset == "safe_stop":
            code = str(p.get("code", "TOF_NEAR_OBSTACLE"))
            detail = str(p.get("detail", "前向 ToF 检测到 0.18 米近场障碍物，触发防撞急停"))
            tof_m = p["tof_front_m"]
            with self._lock:
                chassis_fault = self._stop_chassis_for_fault_locked()
                self._mobility["nav_stack_state"] = "SAFE_STOP"
                self._mobility["tof_front_m"] = tof_m
                self._mobility["last_fault_code"] = code
                self._mobility["last_fault_detail"] = detail
            ev = self._emit(
                "P0",
                "SAFETY_FAULT",
                f"SAFE_STOP_{code}",
                f"紧急安全提示：{detail}，我已原地停稳并进入安全保护状态。",
                data={"code": code, "tof_front_m": tof_m},
                chassis_fault=chassis_fault,
            )

        elif preset == "npu_overheat":
            temp = p["temp_c"]
            message = f"硬件告警：主 NPU 温度已达 {temp:.1f} 度，已触发过热保护并暂停高负载视觉任务。"
            with self._lock:
                self._sensors["npu_main_temp_c"] = temp
                self._sensors["rk3588_cpu_pct"] = 78.0
                thermal_epoch = self._epoch
                thermal_run_id = self._stop_fitness_for_fault_locked("NPU_OVERHEAT", message)
            ev = self._emit(
                "P0", "THERMAL", "NPU_OVERHEAT", message, data={"npu_main_temp_c": temp},
                epoch_id=thermal_epoch, fitness_fault_run_id=thermal_run_id,
            )

        elif preset == "front_cam_offline":
            with self._lock:
                self._sensors["front_cam_ok"] = False
                camera_stop = self._stop_follow_locked(camera_fault=True)
            stopped_follow = camera_stop is not None
            stopped_epoch, follow_token = camera_stop if camera_stop is not None else (None, None)
            ev = self._emit(
                "P1" if stopped_follow else "P3",
                "SENSOR",
                "FRONT_CAM_OFFLINE",
                "硬件告警：前置摄像头离线，已停止视觉跟随。" if stopped_follow else "硬件提示：前置摄像头共享内存帧中断，视觉巡检暂时不可用。",
                data={"stopped_follow": stopped_follow}, epoch_id=stopped_epoch,
                stopped_follow_token=follow_token,
            )

        elif preset == "lidar_offline":
            with self._lock:
                chassis_fault = self._stop_chassis_for_fault_locked()
                self._sensors["lidar_ok"] = False
                self._mobility["nav_stack_state"] = "SAFE_STOP"
                self._mobility["last_fault_code"] = "LIDAR_TIMEOUT"
                self._mobility["last_fault_detail"] = "激光雷达 /scan 数据超时"
            ev = self._emit(
                "P0", "SAFETY_FAULT", "LIDAR_OFFLINE",
                "紧急告警：激光雷达数据中断，我已触发安全停机暂停自主导航。",
                chassis_fault=chassis_fault,
            )

        elif preset == "iot_offline":
            with self._lock:
                self._connectivity["mijia_iot_ok"] = False
            ev = self._emit("P3", "SENSOR", "IOT_OFFLINE", "硬件提示：智能家居 IoT 网关暂时离线，灯光控制不可用。")

        elif preset == "low_disk":
            disk_gb = p["disk_free_gb"]
            with self._lock:
                self._sensors["disk_free_gb"] = disk_gb
            ev = self._emit("P3", "SENSOR", "LOW_DISK", f"存储告警：机器人根分区仅剩 {disk_gb} GB 空间，已暂停录像。")

        elif preset == "clear_obstacle":
            with self._lock:
                self._mobility["tof_front_m"] = round(max(0.35, p["tof_front_m"]), 2)
                if self._mobility.get("last_fault_code") == "TOF_NEAR_OBSTACLE":
                    self._mobility["last_fault_detail"] = "前向障碍物已清除，可执行安全恢复自检"
            ev = self._emit("P3", "SENSOR", "OBSTACLE_CLEARED", "环境提示：前方近距离障碍物已移除。")

        elif preset == "restore_all":
            with self._lock:
                stopped_follow = self._stop_follow_locked()
                self._nav_cancel.set()
                self._fit_cancel.set()
                self._power.update({"battery_pct": 82.0, "voltage_v": 24.8, "charging": False, "low_battery_warn": False, "est_runtime_min": 148})
                self._mobility.update({
                    "nav_stack_state": "NAVIGATION",
                    "motion_mode": "IDLE",
                    "nav_target": None,
                    "wheels_inhibited": False,
                    "wheel_inhibit_reason": "",
                    "tof_front_m": 1.65,
                    "last_fault_code": None,
                    "last_fault_detail": "",
                })
                self._actuators["fitness_state"] = "idle"
                self._sensors.update({
                    "front_cam_ok": True,
                    "back_cam_ok": True,
                    "lidar_ok": True,
                    "imu_ok": True,
                    "rk3588_cpu_pct": 16.4,
                    "npu_main_temp_c": 51.2,
                    "rk1828_1_ok": True,
                    "rk1828_2_pet_ok": True,
                    "disk_free_gb": 18.6,
                })
                self._connectivity["mijia_iot_ok"] = True
            stopped_epoch, follow_token = stopped_follow if stopped_follow is not None else (None, None)
            ev = self._emit(
                "P3", "RECOVERY", "HARDWARE_RESTORED", "全部硬件状态已恢复正常。",
                epoch_id=stopped_epoch, stopped_follow_token=follow_token,
            )

        else:
            return {"ok": False, "error": f"unknown fault preset: {preset}"}

        return {
            "ok": True,
            "preset": preset,
            "event": ev.to_dict() if ev else None,
            "snapshot": self.get_hardware_snapshot().to_dict(),
        }

    def patch_hardware(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Fine-grained field update from Web Hardware Inspector (never emits callbacks under self._lock!)."""
        patch = dict(patch)
        for field in ("battery_pct", "head_pitch_deg", "npu_main_temp_c", "tof_front_m", "disk_free_gb"):
            if field not in patch:
                continue
            try:
                value = float(patch[field])
            except (OverflowError, TypeError, ValueError):
                value = math.nan
            if not math.isfinite(value):
                return {"ok": False, "error": f"invalid_nonfinite_{field}"}
            patch[field] = value
        for field in ("charging", "wheels_inhibited", "front_cam_ok", "back_cam_ok", "lidar_ok", "imu_ok", "mijia_iot_ok"):
            if field in patch:
                patch[field] = bool(patch[field])

        pending_emits: list[tuple[str, str, str, str, dict[str, Any]]] = []
        fitness_faults: dict[str, tuple[int, str]] = {}
        chassis_faults: dict[str, _ChassisFaultFence] = {}
        wheel_stop: Optional[tuple[int, int]] = None
        camera_stop: Optional[tuple[int, int]] = None
        with self._lock:
            previous_battery_pct = float(self._power["battery_pct"])
            was_charging = self._power["charging"]
            if "battery_pct" in patch:
                pct = max(0.0, min(100.0, patch["battery_pct"]))
                self._power["battery_pct"] = round(pct, 1)
                self._power["voltage_v"] = round(21.5 + pct * 0.04, 2)
                self._power["low_battery_warn"] = self._power["battery_pct"] <= 20.0
                self._power["est_runtime_min"] = max(3, int(pct * 1.6))
            if "charging" in patch:
                self._power["charging"] = patch["charging"]
            if ("battery_pct" in patch or "charging" in patch) and not self._power["charging"]:
                pct = float(self._power["battery_pct"])
                if pct <= 10.0:
                    was_moving = self._mobility["motion_mode"] != "IDLE"
                    chassis_fault = self._stop_chassis_for_fault_locked()
                    if was_charging or previous_battery_pct > 10.0 or was_moving:
                        code = f"LOW_BATTERY_{int(pct)}"
                        chassis_faults[code] = chassis_fault
                        pending_emits.append(("P0", "LOW_BATTERY", code, f"极低电保护：剩余电量 {pct:.0f}%，已暂停底盘移动。", {"battery_pct": pct}))
                elif pct <= 20.0 and (was_charging or previous_battery_pct > 20.0):
                    pending_emits.append(("P3", "LOW_BATTERY", "LOW_BATTERY", f"电量偏低提醒：当前剩余电量 {pct:.0f}%。", {"battery_pct": pct}))
            if "wheels_inhibited" in patch:
                locked = patch["wheels_inhibited"]
                was_locked = self._mobility["wheels_inhibited"]
                self._mobility["wheels_inhibited"] = locked
                self._mobility["wheel_inhibit_reason"] = "运维面板手动锁轮" if locked else ""
                if locked:
                    was_moving = self._mobility["motion_mode"] != "IDLE"
                    self._nav_cancel.set()
                    self._motion_execution_cancel = None
                    self._mobility["motion_mode"] = "IDLE"
                    self._mobility["nav_target"] = None
                    if not was_locked or was_moving:
                        wheel_stop = (self._epoch, self._follow_token)
                        self._chassis_stop_token += 1
                        self._motion_owner_token += 1
                        self._follow_token += 1
                        pending_emits.append((
                            "P0", "SAFETY_FAULT", "WHEELS_INHIBITED",
                            "安全提示：底轮安全锁已启用，我已停稳并暂停一切底盘移动。",
                            {"wheels_inhibited": True},
                        ))
            if "head_pitch_deg" in patch:
                deg = max(-20.0, min(40.0, patch["head_pitch_deg"]))
                self._actuators["head_pitch_deg"] = round(deg, 1)
                self._actuators["sensor_gate_enabled"] = deg >= 12.0
            if "npu_main_temp_c" in patch:
                temp = patch["npu_main_temp_c"]
                prev_temp = float(self._sensors.get("npu_main_temp_c", 50.0))
                self._sensors["npu_main_temp_c"] = round(temp, 1)
                if prev_temp < 85.0 <= self._sensors["npu_main_temp_c"]:
                    message = f"硬件告警：主 NPU 温度已达 {temp:.1f} 度，已触发过热保护。"
                    fitness_faults["NPU_OVERHEAT"] = (
                        self._epoch, self._stop_fitness_for_fault_locked("NPU_OVERHEAT", message),
                    )
                    pending_emits.append(("P0", "THERMAL", "NPU_OVERHEAT", message, {"npu_main_temp_c": temp}))
            if "tof_front_m" in patch:
                tof_v = round(max(0.05, patch["tof_front_m"]), 2)
                self._mobility["tof_front_m"] = tof_v
                if tof_v < 0.30:
                    chassis_faults["SAFE_STOP_TOF_NEAR_OBSTACLE"] = self._stop_chassis_for_fault_locked()
                    self._mobility["nav_stack_state"] = "SAFE_STOP"
                    self._mobility["last_fault_code"] = "TOF_NEAR_OBSTACLE"
                    self._mobility["last_fault_detail"] = f"前向 ToF 检测到 {tof_v:.2f}m 近场障碍物，触发防撞急停"
                    pending_emits.append(("P0", "SAFETY_FAULT", "SAFE_STOP_TOF_NEAR_OBSTACLE", f"紧急安全提示：前向 ToF 检测到 {tof_v:.2f}m 障碍物，已急停。", {"tof_front_m": tof_v}))
            if "disk_free_gb" in patch:
                self._sensors["disk_free_gb"] = round(max(0.1, patch["disk_free_gb"]), 2)
            for k in ("front_cam_ok", "back_cam_ok", "lidar_ok", "imu_ok"):
                if k in patch:
                    prev_ok = bool(self._sensors.get(k, True))
                    new_ok = patch[k]
                    self._sensors[k] = new_ok
                    if not new_ok:
                        if k == "front_cam_ok":
                            camera_stop = self._stop_follow_locked(camera_fault=True)
                            stopped_follow = camera_stop is not None
                            if prev_ok or stopped_follow:
                                pending_emits.append(("P1" if stopped_follow else "P3", "SENSOR", "FRONT_CAM_OFFLINE", "硬件告警：前置摄像头离线，已停止视觉跟随。" if stopped_follow else "硬件提示：前置摄像头共享内存帧中断。", {"stopped_follow": stopped_follow}))
                        elif k == "back_cam_ok" and prev_ok:
                            message = "硬件告警：后置摄像头离线，已暂停运动计数。"
                            fitness_faults["BACK_CAM_OFFLINE"] = (
                                self._epoch, self._stop_fitness_for_fault_locked("BACK_CAM_OFFLINE", message),
                            )
                            pending_emits.append(("P0", "SENSOR", "BACK_CAM_OFFLINE", message, {}))
                        elif k == "lidar_ok":
                            chassis_fault = self._stop_chassis_for_fault_locked()
                            self._mobility["nav_stack_state"] = "SAFE_STOP"
                            self._mobility["last_fault_code"] = "LIDAR_TIMEOUT"
                            self._mobility["last_fault_detail"] = "激光雷达 /scan 数据超时"
                            if prev_ok:
                                chassis_faults["LIDAR_OFFLINE"] = chassis_fault
                                pending_emits.append(("P0", "SAFETY_FAULT", "LIDAR_OFFLINE", "紧急告警：激光雷达数据中断，已触发安全停机暂停自主导航。", {}))
                        elif k == "imu_ok":
                            chassis_fault = self._stop_chassis_for_fault_locked()
                            self._mobility["nav_stack_state"] = "SAFE_STOP"
                            self._mobility["last_fault_code"] = "IMU_OFFLINE"
                            self._mobility["last_fault_detail"] = "IMU 传感器离线，已触发安全停机"
                            if prev_ok:
                                chassis_faults["IMU_OFFLINE"] = chassis_fault
                                pending_emits.append(("P0", "SAFETY_FAULT", "IMU_OFFLINE", "紧急告警：IMU 传感器离线，已触发安全停机暂停移动。", {}))
            if "mijia_iot_ok" in patch:
                self._connectivity["mijia_iot_ok"] = patch["mijia_iot_ok"]
        events = []
        for priority, category, code, message, data in pending_emits:
            if code in fitness_faults:
                fault_epoch, run_id = fitness_faults[code]
                ev = self._emit(
                    priority, category, code, message, data=data,
                    epoch_id=fault_epoch, fitness_fault_run_id=run_id,
                )
            elif code == "WHEELS_INHIBITED" and wheel_stop is not None:
                stopped_epoch, follow_token = wheel_stop
                ev = self._emit(
                    priority, category, code, message, data=data,
                    epoch_id=stopped_epoch, stopped_follow_token=follow_token,
                )
            elif code == "FRONT_CAM_OFFLINE" and camera_stop is not None:
                stopped_epoch, follow_token = camera_stop
                ev = self._emit(
                    priority, category, code, message, data=data,
                    epoch_id=stopped_epoch, stopped_follow_token=follow_token,
                )
            else:
                ev = self._emit(
                    priority, category, code, message, data=data, chassis_fault=chassis_faults.get(code),
                )
            events.append(ev.to_dict())
        return {"ok": True, "events": events, "snapshot": self.get_hardware_snapshot().to_dict()}

    # --- Mobility ---
    def _mobility_guard_locked(self) -> Optional[str]:
        if self._mobility["wheels_inhibited"]:
            return "底轮处于硬件安全锁止状态，禁止移动"
        if self._mobility["nav_stack_state"] in ("SAFE_STOP", "FAULT"):
            return f"底盘处于 {self._mobility['nav_stack_state']} 保护态"
        if float(self._power["battery_pct"]) <= 10.0 and not self._power["charging"]:
            return f"电量极低({self._power['battery_pct']:.0f}%)，底盘移动保护已触发"
        if self._sensors.get("lidar_ok") is False:
            return "激光雷达离线，禁止底盘移动"
        if self._sensors.get("imu_ok") is False:
            return "IMU 传感器离线，禁止底盘移动"
        if self._actuators.get("projector_power") == "on":
            return "投影仪处于开启状态，必须先关闭投影仪再移动底盘"
        raw_mg_tof = self._mobility.get("tof_front_m", 1.5)
        try:
            mg_tof_v = float(raw_mg_tof)
        except (TypeError, ValueError):
            mg_tof_v = float("nan")
        if (not math.isfinite(mg_tof_v)) or mg_tof_v < 0.30:
            return f"前方 ToF 读数无效或检测到近距离障碍物({mg_tof_v!r} < 0.30m)，禁止移动底盘"
        if float(self._actuators.get("head_pitch_deg") or 0.0) >= 12.0:
            return "头部处于抬头遮挡雷达姿态(>=12°)，必须先回正头部再移动底盘"
        return None

    def nav_goto(
        self,
        x: float,
        y: float,
        yaw: float = 0.0,
        room_name: str = "",
        wait: bool = False,
        speed_mps: float = 0.72,
        epoch_id: Optional[int] = None,
        stop_token: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
        *,
        can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]:
        with self._lock:
            if refusal := self._commit_refusal_locked(epoch_id, cancel_event, can_commit):
                return refusal
            if (epoch_id is not None and stop_token is None) or (stop_token is not None and int(stop_token) != self._chassis_stop_token):
                return {"ok": False, "cancelled": True, "stale_stop_token": True, "error": "chassis_stop_latch_active"}
            err = self._mobility_guard_locked()
            if err:
                return {"ok": False, "error": err}
            self._nav_cancel.set()
            self._nav_cancel = threading.Event()
            self._motion_execution_cancel = cancel_event
            cancel_ev = self._nav_cancel
            self._motion_owner_token += 1
            my_owner = self._motion_owner_token
            my_stop_tok = self._chassis_stop_token
            self._mobility["motion_mode"] = "NAV"
            self._mobility["nav_target"] = {"x": float(x), "y": float(y), "yaw": float(yaw), "room": room_name}

        def navigation_is_current_locked() -> bool:
            if (
                not cancel_ev.is_set()
                and self._motion_owner_token == my_owner
                and self._chassis_stop_token == my_stop_tok
                and self._commit_refusal_locked(epoch_id, cancel_event, can_commit) is None
                and self._mobility_guard_locked() is None
            ):
                return True
            if self._motion_owner_token == my_owner and self._nav_cancel is cancel_ev:
                self._mobility["motion_mode"] = "IDLE"
                self._mobility["nav_target"] = None
            return False

        def _nav_worker() -> None:
            with self._lock:
                sx = float(self._mobility["pose"]["x"])
                sy = float(self._mobility["pose"]["y"])
            dist = math.hypot(float(x) - sx, float(y) - sy)
            duration = max(1.8, min(6.5, dist / max(0.3, speed_mps) + 1.5)) * self.speed_scale
            steps = max(4, int(duration / (0.12 * self.speed_scale)))
            for i in range(1, steps + 1):
                with self._lock:
                    if not navigation_is_current_locked():
                        return
                    frac = i / steps
                    self._mobility["pose"]["x"] = round(sx + (float(x) - sx) * frac, 3)
                    self._mobility["pose"]["y"] = round(sy + (float(y) - sy) * frac, 3)
                    self._mobility["pose"]["yaw"] = round(float(yaw), 3)
                    self._mobility["pose"]["known_room"] = self._infer_room_label_locked()
                    if not self._power["charging"]:
                        self._power["battery_pct"] = round(max(1.0, float(self._power["battery_pct"]) - 0.02), 2)
                time.sleep(max(0.005, duration / steps))
            with self._lock:
                if not navigation_is_current_locked():
                    return
                self._mobility["pose"]["x"] = round(float(x), 3)
                self._mobility["pose"]["y"] = round(float(y), 3)
                self._mobility["pose"]["yaw"] = round(float(yaw), 3)
                name = str(room_name or "").strip()
                if name:
                    self._arrived_room = (name, float(x), float(y))
                self._mobility["pose"]["known_room"] = self._infer_room_label_locked()
                self._mobility["motion_mode"] = "IDLE"
                self._mobility["nav_target"] = None

        th = threading.Thread(target=_nav_worker, name="mock-nav", daemon=True)
        with self._lock:
            self._nav_thread = th
        th.start()
        if wait:
            th.join(timeout=30.0)
        return {"ok": True, "started": True, "room": room_name, "target": {"x": x, "y": y, "yaw": yaw}, "stop_token": my_stop_tok, "motion_owner_token": my_owner}

    def move_delta(
        self, forward_m: float, epoch_id: Optional[int] = None, stop_token: Optional[int] = None,
        action_id: Optional[str] = None, cancel_event: Optional[threading.Event] = None, *,
        can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]:
        if abs(float(forward_m)) < 1e-4:
            return {"ok": False, "error": "zero_micro_move_rejected"}
        clean_aid = str(action_id or "").strip()
        with self._lock:
            if refusal := self._commit_refusal_locked(epoch_id, cancel_event, can_commit):
                return refusal
            if clean_aid and clean_aid in self._committed_relative_actions:
                return {"ok": True, "already_committed": True, "action_id": clean_aid, "moved_m": round(float(forward_m), 3), "pose": dict(self._mobility["pose"])}
            if (epoch_id is not None and stop_token is None) or (stop_token is not None and int(stop_token) != self._chassis_stop_token):
                return {"ok": False, "cancelled": True, "stale_stop_token": True, "error": "chassis_stop_latch_active"}
            err = self._mobility_guard_locked()
            if err:
                return {"ok": False, "error": err}
            self._nav_cancel.set()
            self._nav_cancel = threading.Event()
            self._motion_execution_cancel = cancel_event
            cancel_ev = self._nav_cancel
            self._motion_owner_token += 1
            my_owner = self._motion_owner_token
            my_stop_tok = self._chassis_stop_token
            self._mobility["motion_mode"] = "MICRO_MOVE"
        time.sleep(min(0.6, max(0.02, abs(forward_m) * 0.45 * self.speed_scale)))
        with self._lock:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit)
            if refusal or cancel_ev.is_set() or self._motion_owner_token != my_owner or self._chassis_stop_token != my_stop_tok:
                if self._motion_owner_token == my_owner and self._nav_cancel is cancel_ev:
                    self._mobility["motion_mode"] = "IDLE"
                return {"ok": False, "stale_epoch": self._is_fenced(epoch_id), "cancelled": True, **(refusal or {})}
            err2 = self._mobility_guard_locked()
            if err2:
                if self._motion_owner_token == my_owner and self._nav_cancel is cancel_ev:
                    self._mobility["motion_mode"] = "IDLE"
                return {"ok": False, "error": err2}
            yaw = float(self._mobility["pose"]["yaw"])
            self._mobility["pose"]["x"] = round(float(self._mobility["pose"]["x"]) + float(forward_m) * math.cos(yaw), 3)
            self._mobility["pose"]["y"] = round(float(self._mobility["pose"]["y"]) + float(forward_m) * math.sin(yaw), 3)
            self._mobility["pose"]["known_room"] = self._infer_room_label_locked()
            self._mobility["motion_mode"] = "IDLE"
            if clean_aid:
                self._record_committed_action_locked(clean_aid, epoch_id)
            pose = dict(self._mobility["pose"])
        return {"ok": True, "moved_m": round(float(forward_m), 3), "action_id": clean_aid, "pose": pose}

    def rotate_deg(
        self, delta_deg: float, epoch_id: Optional[int] = None, stop_token: Optional[int] = None,
        action_id: Optional[str] = None, cancel_event: Optional[threading.Event] = None, *,
        can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]:
        if abs(float(delta_deg)) < 1e-4:
            return {"ok": False, "error": "zero_micro_move_rejected"}
        clean_aid = str(action_id or "").strip()
        with self._lock:
            if refusal := self._commit_refusal_locked(epoch_id, cancel_event, can_commit):
                return refusal
            if clean_aid and clean_aid in self._committed_relative_actions:
                return {"ok": True, "already_committed": True, "action_id": clean_aid, "rotated_deg": round(float(delta_deg), 1), "pose": dict(self._mobility["pose"])}
            if (epoch_id is not None and stop_token is None) or (stop_token is not None and int(stop_token) != self._chassis_stop_token):
                return {"ok": False, "cancelled": True, "stale_stop_token": True, "error": "chassis_stop_latch_active"}
            err = self._mobility_guard_locked()
            if err:
                return {"ok": False, "error": err}
            self._nav_cancel.set()
            self._nav_cancel = threading.Event()
            self._motion_execution_cancel = cancel_event
            cancel_ev = self._nav_cancel
            self._motion_owner_token += 1
            my_owner = self._motion_owner_token
            my_stop_tok = self._chassis_stop_token
            self._mobility["motion_mode"] = "MICRO_MOVE"
        time.sleep(min(0.5, max(0.02, abs(delta_deg) / 180.0 * 0.4 * self.speed_scale)))
        with self._lock:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit)
            if refusal or cancel_ev.is_set() or self._motion_owner_token != my_owner or self._chassis_stop_token != my_stop_tok:
                if self._motion_owner_token == my_owner and self._nav_cancel is cancel_ev:
                    self._mobility["motion_mode"] = "IDLE"
                return {"ok": False, "stale_epoch": self._is_fenced(epoch_id), "cancelled": True, **(refusal or {})}
            err2 = self._mobility_guard_locked()
            if err2:
                if self._motion_owner_token == my_owner and self._nav_cancel is cancel_ev:
                    self._mobility["motion_mode"] = "IDLE"
                return {"ok": False, "error": err2}
            rad = math.radians(float(delta_deg))
            self._mobility["pose"]["yaw"] = round(float(self._mobility["pose"]["yaw"]) + rad, 3)
            self._mobility["motion_mode"] = "IDLE"
            if clean_aid:
                self._record_committed_action_locked(clean_aid, epoch_id)
            pose = dict(self._mobility["pose"])
        return {"ok": True, "rotated_deg": round(float(delta_deg), 1), "action_id": clean_aid, "pose": pose}

    def start_follow(
        self, target_id: str = "owner", speed_mps: float = 0.75, epoch_id: Optional[int] = None,
        stop_token: Optional[int] = None, cancel_event: Optional[threading.Event] = None, *,
        can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]:
        with self._lock:
            if refusal := self._commit_refusal_locked(epoch_id, cancel_event, can_commit):
                return refusal
            if (epoch_id is not None and stop_token is None) or (stop_token is not None and int(stop_token) != self._chassis_stop_token):
                return {"ok": False, "cancelled": True, "stale_stop_token": True, "error": "chassis_stop_latch_active"}
            err = self._mobility_guard_locked()
            if err:
                return {"ok": False, "error": err}
            if not self._sensors.get("front_cam_ok", True):
                return {"ok": False, "error": "前置摄像头离线，无法视觉跟随"}
            self._nav_cancel.set()
            self._motion_execution_cancel = cancel_event
            self._motion_owner_token += 1
            my_owner = self._motion_owner_token
            self._follow_token += 1
            my_ftok = self._follow_token
            my_stop_tok = self._chassis_stop_token
            self._mobility["motion_mode"] = "FOLLOW"
            self._mobility["nav_target"] = None
            self._mobility["follow_speed_mps"] = round(max(0.2, min(1.2, float(speed_mps))), 2)
            spd = self._mobility["follow_speed_mps"]
        return {
            "ok": True,
            "following": True,
            "target_id": target_id,
            "speed_mps": spd,
            "stop_token": my_stop_tok,
            "motion_owner_token": my_owner,
            "follow_token": my_ftok,
            "spoken_ack": "好嘞，您往前走，我跟着您过去。",
        }

    def modify_follow(
        self, speed_mps: float, epoch_id: Optional[int] = None, expected_follow_token: Optional[int] = None, *,
        expected_stop_token: Optional[int] = None, cancel_event: Optional[threading.Event] = None,
        can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]:
        with self._lock:
            if refusal := self._commit_refusal_locked(epoch_id, cancel_event, can_commit):
                return refusal
            if expected_stop_token is not None and expected_stop_token != self._chassis_stop_token:
                return {"ok": False, "stale_stop_token": True, "error": "chassis_stop_latch_active"}
            if self._mobility.get("motion_mode") != "FOLLOW":
                return {"ok": False, "error": "not_following"}
            if expected_follow_token is not None and int(expected_follow_token) != self._follow_token:
                return {"ok": False, "stale_follow_token": True, "error": "follow_session_changed"}
            self._mobility["follow_speed_mps"] = round(max(0.2, min(1.2, float(speed_mps))), 2)
            spd = self._mobility["follow_speed_mps"]
        return {"ok": True, "speed_mps": spd, "follow_token": self._follow_token}

    def stop_motion(
        self, reason: str = "command", epoch_id: Optional[int] = None, *, latch: bool = True,
        chassis_only: bool = False,
        expected_stop_token: Optional[int] = None,
        expected_follow_token: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]:
        with self._lock:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit)
            if refusal:
                return refusal
            if expected_stop_token is not None and expected_stop_token != self._chassis_stop_token:
                return {"ok": False, "cancelled": True, "stale_stop_token": True}
            if expected_follow_token is not None and (
                expected_follow_token != self._follow_token or self._mobility["motion_mode"] != "FOLLOW"
            ):
                return {"ok": False, "cancelled": True, "stale_follow_token": True}
            if latch:
                self._chassis_stop_token += 1
                if not chassis_only:
                    self._fitness_cancel_token += 1
                    self._active_fitness_run_id = ""
            self._motion_owner_token += 1
            stopped_follow_token = self._follow_token
            self._follow_token += 1
            self._nav_cancel.set()
            self._motion_execution_cancel = None
            self._mobility["motion_mode"] = "IDLE"
            self._mobility["nav_target"] = None
            pose = dict(self._mobility["pose"])
            stok = self._chassis_stop_token
            otok = self._motion_owner_token
            ftok = self._fitness_cancel_token
        return {
            "ok": True, "stopped": True, "reason": reason, "pose": pose, "stop_token": stok,
            "motion_owner_token": otok, "fitness_token": ftok, "stopped_follow_token": stopped_follow_token,
        }

    def cancel_motion(self, cancel_event: threading.Event, *, epoch_id: int) -> dict[str, Any]:
        """Cancel the execution retaining this event without changing the emergency stop token."""
        with self._lock:
            cancel_event.set()
            if self._is_fenced(epoch_id) or self._motion_execution_cancel is not cancel_event:
                return {"ok": False}
            follow_token = self._follow_token if self._mobility["motion_mode"] == "FOLLOW" else None
            self._nav_cancel.set()
            self._motion_execution_cancel = None
            self._motion_owner_token += 1
            if follow_token is not None:
                self._follow_token += 1
            self._mobility["motion_mode"] = "IDLE"
            self._mobility["nav_target"] = None
            return {"ok": True, "follow_token": follow_token}

    # --- Head, Vision, Camera & Local NPU ---
    def set_head_pitch(
        self, pitch_deg: float, wait: bool = True, epoch_id: Optional[int] = None, *,
        cancel_event: Optional[threading.Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
        expected_grant_version: Optional[int] = None,
    ) -> dict[str, Any]:
        deg = max(-20.0, min(40.0, float(pitch_deg)))
        with self._lock:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit, expected_grant_version)
            if refusal:
                return refusal
            if deg < 12.0 and self._actuators.get("projector_power") == "on":
                return {"ok": False, "error": "投影仪处于开启状态，禁止将头部降回 12° 以下，请先关闭投影仪"}
        if cancel_event is None:
            time.sleep(0.15 * self.speed_scale)
        else:
            cancel_event.wait(0.15 * self.speed_scale)
        with self._lock:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit, expected_grant_version)
            if refusal:
                return refusal
            if deg < 12.0 and self._actuators.get("projector_power") == "on":
                return {"ok": False, "error": "投影仪处于开启状态，禁止将头部降回 12° 以下，请先关闭投影仪"}
            self._actuators["head_pitch_deg"] = round(deg, 1)
            self._actuators["sensor_gate_enabled"] = deg >= 12.0
        return {
            "ok": True,
            "head_pitch_deg": round(deg, 1),
            "sensor_gate_enabled": deg >= 12.0,
        }

    def active_visual_inspect(
        self,
        question: str,
        pitch_deg: float = 0.0,
        restore_head: bool = True,
        epoch_id: Optional[int] = None,
        *, cancel_event: Optional[threading.Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]:
        with self._lock:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit)
            if refusal:
                return refusal
            if not self._sensors.get("front_cam_ok", True):
                return {"ok": False, "error": "前置摄像头离线，无法拍照观察"}
            prev_pitch = float(self._actuators["head_pitch_deg"])
            room = self._infer_room_label_locked()
            room_info = DEFAULT_ROOMS_GROUND_TRUTH.get(room, {})
            light_did = room_info.get("light_did")
            light_on = (self._iot_devices.get(light_did, {}).get("power") == "on") if light_did else True
        if abs(pitch_deg - prev_pitch) > 1.0:
            hp_res1 = self.set_head_pitch(pitch_deg, wait=True, epoch_id=epoch_id, cancel_event=cancel_event, can_commit=can_commit)
            if not hp_res1.get("ok"):
                return hp_res1
        if cancel_event is None:
            time.sleep(0.45 * self.speed_scale)
        else:
            cancel_event.wait(0.45 * self.speed_scale)
        if restore_head and abs(pitch_deg - prev_pitch) > 1.0:
            hp_res2 = self.set_head_pitch(prev_pitch, wait=True, epoch_id=epoch_id)
            if not hp_res2.get("ok"):
                return hp_res2
        with self._lock:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit)
            if refusal:
                return refusal
            if not self._sensors.get("front_cam_ok", True):
                return {"ok": False, "error": "前置摄像头离线，无法完成视觉观察"}
            if float(self._sensors.get("npu_main_temp_c", 50.0)) >= 85.0:
                return {"ok": False, "cancelled": True, "error": "主 NPU 过热保护，已中止高负载视觉观察"}

        luma = _ROOM_LUMA_LIT if light_on else _ROOM_LUMA_UNLIT
        pet_here = bool(room_info.get("pet_present", False))
        items_map = dict(room_info.get("items") or {})
        q = (question or "").strip()

        # Check if user asked about a specific object/pet/item in this room
        searched_target = ""
        target_found: Optional[bool] = None
        found_detail = ""
        for kw in ("眼镜", "钥匙", "遥控器", "水杯", "充电器", "猫", "橘猫", "电脑"):
            if kw in q:
                searched_target = kw
                if kw in items_map:
                    target_found = True
                    found_detail = items_map[kw]
                else:
                    target_found = False
                break

        desc = f"当前在{room}，房间{'明亮，灯已开启' if light_on else '较暗，主灯未开'}。"
        if searched_target:
            if target_found:
                desc += f" 已找到{searched_target}：{found_detail}。"
            else:
                desc += f" 环视{room}后暂未发现{searched_target}。"
        elif pet_here:
            desc += f" 画面中可见：{room_info.get('pet_desc', '一只橘猫')}。"
        elif items_map:
            desc += " 画面中可见：" + "；".join(list(items_map.values())[:2]) + "。"

        return {
            "ok": True,
            "room": room,
            "head_pitch_deg": pitch_deg,
            "raw_mean_luma": luma,
            "target_found": target_found,
            "searched_target": searched_target,
            "camera_vlm_observation": {
                "scene_description": desc,
                "answer_to_question": desc,
                "light_state": "on" if light_on else "off",
                "room_brightness": "bright" if light_on else "dark",
                "pet_detected": pet_here,
                "target_found": target_found,
                "searched_target": searched_target,
                "confidence": 0.94,
                "raw_mean_luma": luma,
                "parse_ok": True,
            },
        }

    def inspect_pet_here(
        self, room_name: str = "", epoch_id: Optional[int] = None,
        on_temp_light: Optional[Callable[[str, int], None]] = None, *,
        cancel_event: Optional[threading.Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]:
        with self._lock:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit)
            if refusal:
                return refusal
            if not self._sensors.get("front_cam_ok", True):
                return {"ok": False, "error": "前置摄像头离线，无法执行寻宠观察"}
            cur_room = self._infer_room_label_locked()
            req_r = str(room_name or "").strip()
            norm_req = "客厅" if req_r == "客厅白墙" else req_r
            norm_cur = "客厅" if cur_room == "客厅白墙" else cur_room
            if norm_req and norm_cur != norm_req:
                return {
                    "ok": False,
                    "error": f"not_in_target_room:当前实际位于{cur_room}，尚未到达{req_r}",
                    "room": cur_room,
                    "requested_room": req_r,
                }
            room = cur_room if (cur_room and cur_room != "未知区域") else req_r
            room_info = DEFAULT_ROOMS_GROUND_TRUTH.get(room, {})
            light_did = room_info.get("light_did")
            orig_power = str(self._iot_devices.get(light_did, {}).get("power") or "") if light_did else ""
            light_was_off = bool(light_did and orig_power == "off")
            iot_ok = bool(self._connectivity.get("mijia_iot_ok", True))

        auto_lit = False
        auto_lit_seq = 0
        restored_temp_light = False
        try:
            if light_was_off and iot_ok and light_did:
                l_rcpt = self.set_iot_device(
                    light_did, "on", epoch_id=epoch_id, cancel_event=cancel_event, can_commit=can_commit,
                )
                if l_rcpt.get("cancelled") or l_rcpt.get("stale_epoch"):
                    return l_rcpt
                auto_lit = bool(l_rcpt.get("ok"))
                auto_lit_seq = int(l_rcpt.get("iot_write_seq") or 0)
                if auto_lit and on_temp_light is not None:
                    try:
                        on_temp_light(str(light_did), auto_lit_seq)
                    except Exception:
                        pass

            if cancel_event is None:
                time.sleep(0.55 * self.speed_scale)
            else:
                cancel_event.wait(0.55 * self.speed_scale)
            with self._lock:
                refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit)
                if refusal:
                    return refusal
                if not self._sensors.get("front_cam_ok", True):
                    return {"ok": False, "error": "前置摄像头离线，无法完成寻宠观察"}
                if float(self._sensors.get("npu_main_temp_c", 50.0)) >= 85.0:
                    return {"ok": False, "cancelled": True, "error": "主 NPU 过热保护，已中止寻宠视觉推理"}

            pet_here = bool(room_info.get("pet_present", False))
            ans = (
                f"在{room}找到小猫了：{room_info.get('pet_desc', '橘猫正在地毯上休息')}。"
                if pet_here
                else f"已环视{room}地面和家具周边，当前画面中没有发现小猫。"
            )
            lit_for_obs = bool(auto_lit or (light_did and not light_was_off) or (not light_did))
        finally:
            if auto_lit and orig_power == "off" and light_did and not self._is_fenced(epoch_id):
                r_off = self.set_iot_device(light_did, "off", epoch_id=epoch_id, expected_write_seq=auto_lit_seq)
                restored_temp_light = bool(r_off.get("ok"))

        return {
            "ok": True,
            "room": room,
            "auto_lit_room": auto_lit,
            "restored_temp_light": restored_temp_light,
            "pet_detected": pet_here,
            "camera_vlm_observation": {
                "scene_description": ans,
                "answer_to_question": ans,
                "pet_detected": pet_here,
                "light_state": "on" if lit_for_obs else "off",
                "room_brightness": "bright" if lit_for_obs else "dark",
                "confidence": 0.95,
                "raw_mean_luma": 132.0 if lit_for_obs else 15.0,
                "parse_ok": True,
            },
        }

    def _check_camera_locked(
        self, camera: str, epoch_id: Optional[int], cancel_event: Optional[threading.Event],
        can_commit: Optional[ActuatorCommitCheck],
    ) -> Optional[dict[str, Any]]:
        if refusal := self._commit_refusal_locked(epoch_id, cancel_event, can_commit):
            return refusal
        if not self._sensors.get(f"{camera}_cam_ok", True):
            label = "后置" if camera == "back" else "前置"
            return {"ok": False, "error": f"{label}摄像头离线"}
        return None

    def camera_capture(
        self, camera: str = "front", epoch_id: Optional[int] = None, *,
        cancel_event: Optional[threading.Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]:
        cam = normalize_camera_selector(camera)
        if cam not in ("front", "back"):
            return {"ok": False, "error": "invalid_camera_selector"}
        with self._lock:
            if failure := self._check_camera_locked(cam, epoch_id, cancel_event, can_commit):
                return failure
        if cancel_event is None:
            time.sleep(0.12 * self.speed_scale)
        else:
            cancel_event.wait(0.12 * self.speed_scale)
        with self._lock:
            if failure := self._check_camera_locked(cam, epoch_id, cancel_event, can_commit):
                return failure
            fname = f"/mock/captures/{cam}_{int(time.time())}.jpg"
            return {"ok": True, "camera": cam, "saved_path": fname}

    def camera_record(
        self, camera: str = "front", duration_s: float = 5.0, epoch_id: Optional[int] = None, *,
        cancel_event: Optional[threading.Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]:
        cam = normalize_camera_selector(camera)
        if cam not in ("front", "back"):
            return {"ok": False, "error": "invalid_camera_selector"}
        dur = max(1.0, min(30.0, float(duration_s)))

        def check_recording_locked(*, started: bool) -> dict[str, Any] | None:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit)
            if refusal:
                if started:
                    refusal["cancelled"] = True
                return refusal
            if not self._sensors.get(f"{cam}_cam_ok", True):
                camera_name = "后置" if cam == "back" else "前置"
                return {"ok": False, "cancelled": started, "error": f"{camera_name}摄像头离线"}
            if float(self._sensors.get("disk_free_gb", 10.0)) < 1.5:
                detail = "已中止录像" if started else "禁止录像"
                return {"ok": False, "cancelled": started, "error": f"磁盘剩余空间不足，{detail}"}
            if float(self._sensors.get("npu_main_temp_c", 50.0)) >= 85.0:
                detail = "已中止录像" if started else "禁止启动录像"
                return {"ok": False, "cancelled": True, "error": f"主 NPU 过热保护，{detail}"}
            return None

        with self._lock:
            blocked = check_recording_locked(started=False)
            if blocked is not None:
                return blocked
        steps = max(2, int(dur * 2))
        interval = max(0.01, (dur / steps) * 0.4 * self.speed_scale)
        for _ in range(steps):
            if cancel_event is None:
                time.sleep(interval)
            else:
                cancel_event.wait(interval)
            with self._lock:
                blocked = check_recording_locked(started=True)
                if blocked is not None:
                    return blocked
        with self._lock:
            blocked = check_recording_locked(started=True)
            if blocked is not None:
                return blocked
            fname = f"/mock/records/{cam}_{int(time.time())}.mp4"
            return {"ok": True, "camera": cam, "duration_s": dur, "saved_path": fname}

    def face_recognition(
        self, epoch_id: Optional[int] = None, *,
        cancel_event: Optional[threading.Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]:
        with self._lock:
            if failure := self._check_camera_locked("front", epoch_id, cancel_event, can_commit):
                return failure
        if cancel_event is None:
            time.sleep(0.25 * self.speed_scale)
        else:
            cancel_event.wait(0.25 * self.speed_scale)
        with self._lock:
            if failure := self._check_camera_locked("front", epoch_id, cancel_event, can_commit):
                return failure
            return {"ok": True, "recognized": True, "person_name": "主人", "confidence": 0.93}

    # --- Projection, Media & Fitness ---
    def projector_set(
        self, power: str, mode: str = "movie", epoch_id: Optional[int] = None, *,
        cancel_event: Optional[threading.Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
        expected_grant_version: Optional[int] = None,
    ) -> dict[str, Any]:
        pw = "on" if str(power).lower() == "on" else "off"
        with self._lock:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit, expected_grant_version)
            if refusal:
                return refusal
            if pw == "on" and float(self._actuators.get("head_pitch_deg") or 0.0) < 12.0:
                return {"ok": False, "error": "头部未抬起(>=12°)，禁止开启投影仪"}
        if cancel_event is None:
            time.sleep(0.15 * self.speed_scale)
        else:
            cancel_event.wait(0.15 * self.speed_scale)
        with self._lock:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit, expected_grant_version)
            if refusal:
                return refusal
            if pw == "on" and float(self._actuators.get("head_pitch_deg") or 0.0) < 12.0:
                return {"ok": False, "error": "头部未抬起(>=12°)，禁止开启投影仪"}
            self._actuators["projector_power"] = pw
            self._actuators["projector_mode"] = mode if pw == "on" else "idle"
            if pw == "off":
                self._actuators["media_state"] = "stopped"
                self._media_execution_cancel = None
                self._actuators["presentation_state"] = "closed"
                self._actuators["presentation_page"] = 0
                self._actuators["presentation_title"] = ""
                self._actuators["_presentation_title_owner"] = ""
            pmode = self._actuators["projector_mode"]
        return {"ok": True, "projector": {"power": pw, "mode": pmode}}

    def media_set(
        self, action: str, title: str = "", epoch_id: Optional[int] = None, *,
        owner_principal_id: str = "", cancel_event: Optional[threading.Event] = None,
        can_commit: Optional[ActuatorCommitCheck] = None, expected_grant_version: Optional[int] = None,
        expected_media_token: Optional[int] = None,
    ) -> dict[str, Any]:
        if self._is_fenced(epoch_id):
            return {"ok": False, "stale_epoch": True}
        act = str(action).lower()
        state_map = {"play": "playing", "resume": "playing", "pause": "paused", "stop": "stopped"}
        st = state_map.get(act, "stopped")
        if cancel_event is None:
            time.sleep(0.12 * self.speed_scale)
        else:
            cancel_event.wait(0.12 * self.speed_scale)
        with self._lock:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit, expected_grant_version)
            if refusal:
                return refusal
            previous_token = self.get_active_media_token()
            if expected_media_token is not None and expected_media_token != previous_token:
                return {"ok": False, "cancelled": True, "stale_media_token": True}
            if st == "stopped":
                self._media_execution_cancel = None
            elif st == "playing" or previous_token is None:
                self._media_token += 1
                self._media_execution_cancel = cancel_event
            elif cancel_event is not None:
                self._media_execution_cancel = cancel_event
            old_title = str(self._actuators.get("media_title") or "")
            resolved_title = title or old_title or "大雄兔"
            owner = owner_principal_id if title or not old_title else self._actuators.get("_media_title_owner", "")
            self._actuators["media_state"] = st
            self._actuators["media_title"] = resolved_title if st != "stopped" else ""
            self._actuators["_media_title_owner"] = owner if st != "stopped" else ""
            receipt = {"ok": True, "media": {"state": st, "title": resolved_title, "source": "mock_media", "_title_owner": owner}}
            if st != "stopped":
                receipt["_media_token"] = self._media_token
            return receipt

    def get_active_media_token(self) -> Optional[int]:
        with self._lock:
            return self._media_token if self._actuators["media_state"] in ("playing", "paused") else None

    def cancel_media(self, cancel_event: threading.Event, *, epoch_id: int) -> dict[str, Any]:
        """Stop only the playback still owned by this execution."""
        with self._lock:
            cancel_event.set()
            if self._is_fenced(epoch_id) or self._media_execution_cancel is not cancel_event:
                return {"ok": False}
            self._media_execution_cancel = None
            self._actuators["media_state"] = "stopped"
            self._actuators["media_title"] = ""
            self._actuators["_media_title_owner"] = ""
            return {"ok": True, "_media_token": self._media_token}

    def presentation_set(
        self,
        action: str,
        title: str = "",
        page: Optional[int] = None,
        epoch_id: Optional[int] = None,
        *,
        owner_principal_id: str = "",
        cancel_event: Optional[threading.Event] = None,
        can_commit: Optional[ActuatorCommitCheck] = None,
        expected_grant_version: Optional[int] = None,
    ) -> dict[str, Any]:
        """Orthogonal static PPT presentation control (never conflated with video pause)."""
        if self._is_fenced(epoch_id):
            return {"ok": False, "stale_epoch": True}
        act = str(action or "status").strip().lower()
        if cancel_event is None:
            time.sleep(0.08 * self.speed_scale)
        else:
            cancel_event.wait(0.08 * self.speed_scale)
        with self._lock:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit, expected_grant_version)
            if refusal:
                return refusal
            total = int(self._actuators.get("presentation_total_pages") or 12)
            cur_open = str(self._actuators.get("presentation_state") or "closed") == "open"
            cur_page = int(self._actuators.get("presentation_page") or 0)
            cur_title = str(self._actuators.get("presentation_title") or "")
            cur_owner = self._actuators.get("_presentation_title_owner", "")

            if act == "status":
                return {
                    "ok": True,
                    "presentation": {
                        "state": "open" if cur_open else "closed",
                        "title": cur_title,
                        "_title_owner": cur_owner,
                        "page": cur_page,
                        "total_pages": total,
                    },
                }

            if act == "close":
                self._actuators["presentation_state"] = "closed"
                self._actuators["presentation_page"] = 0
                self._actuators["presentation_title"] = ""
                self._actuators["_presentation_title_owner"] = ""
                return {
                    "ok": True,
                    "presentation": {"state": "closed", "title": cur_title, "_title_owner": cur_owner, "page": 0, "total_pages": total},
                }

            if self._actuators.get("projector_power") != "on" or float(self._actuators.get("head_pitch_deg") or 0.0) < 12.0:
                return {"ok": False, "error": "投影仪未开启或头部未抬起，无法操作 PPT 展示"}

            if act in ("next_page", "prev_page", "goto_page") and not cur_open:
                return {"ok": False, "error": "当前尚未打开 PPT"}

            if act == "open":
                target_page = max(1, min(total, int(page) if page is not None else 1))
                existing_title = cur_title if cur_open else ""
                self._actuators["presentation_state"] = "open"
                self._actuators["presentation_title"] = str(title or existing_title or "会议PPT")
                self._actuators["_presentation_title_owner"] = owner_principal_id if title or not existing_title else cur_owner
                self._actuators["presentation_page"] = target_page
            elif act == "next_page":
                step = max(1, int(page)) if page is not None else 1
                self._actuators["presentation_page"] = min(total, max(1, cur_page + step))
            elif act == "prev_page":
                step = max(1, int(page)) if page is not None else 1
                self._actuators["presentation_page"] = max(1, cur_page - step)
            elif act == "goto_page":
                target_page = max(1, min(total, int(page) if page is not None else 1))
                self._actuators["presentation_page"] = target_page
            else:
                return {"ok": False, "error": f"不支持的 PPT 动作: {act}"}

            return {
                "ok": True,
                "presentation": {
                    "state": str(self._actuators["presentation_state"]),
                    "title": str(self._actuators["presentation_title"]),
                    "_title_owner": self._actuators.get("_presentation_title_owner", ""),
                    "page": int(self._actuators["presentation_page"]),
                    "total_pages": total,
                },
            }

    def _record_fitness_edit_locked(self, run_id: str, edit_seq: int) -> None:
        self._fitness_edit_seqs[run_id] = edit_seq
        if len(self._fitness_edit_seqs) > 32:
            self._fitness_edit_seqs.pop(next(iter(self._fitness_edit_seqs)))

    def fitness_update_target(
        self,
        new_target_count: int,
        epoch_id: Optional[int] = None,
        expected_run_id: Optional[str] = None,
        edit_seq: Optional[int] = None,
        *,
        can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]:
        """Hot-modify the target rep count of an actively running fitness_counter without restarting from 0.

        Clamps effective target to `max(current_count, new_target_count)` so lowering target below
        already-completed reps finishes cleanly (e.g. `3/3`) instead of reporting `4/2`.
        """
        new_t = max(1, min(50, int(new_target_count)))
        with self._lock:
            if refusal := self._commit_refusal_locked(epoch_id, None, can_commit):
                return refusal
            if self._actuators.get("fitness_state") != "running":
                return {"ok": False, "error": "当前没有运行中的运动计数"}
            active_rid = str(self._active_fitness_run_id or "")
            if expected_run_id and active_rid != str(expected_run_id):
                return {"ok": False, "stale_run_id": True, "error": "fitness_run_changed"}
            if edit_seq is not None and active_rid:
                prev_sq = int(self._fitness_edit_seqs.get(active_rid, 0))
                if int(edit_seq) <= prev_sq:
                    return {"ok": False, "stale_edit_seq": True, "error": "stale_edit_order"}
                self._record_fitness_edit_locked(active_rid, int(edit_seq))
            done_cnt = int(self._actuators.get("fitness_count") or 0)
            old_t = int(self._actuators.get("fitness_target") or new_t)
            eff_t = max(done_cnt, new_t) if done_cnt > 0 else new_t
            self._actuators["fitness_target"] = eff_t
            return {
                "ok": True,
                "exercise": str(self._actuators.get("fitness_exercise") or ""),
                "run_id": active_rid,
                "old_target": old_t,
                "requested_target": new_t,
                "new_target": eff_t,
                "current_count": done_cnt,
            }

    def fitness_start(
        self,
        exercise: str = "push_up",
        target_count: int = 5,
        demo_video: bool = False,
        on_rep: Optional[Callable[[int, int, str], None]] = None,
        epoch_id: Optional[int] = None,
        start_count: int = 0,
        fitness_token: Optional[int] = None,
        run_id: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
        target_at_start: Optional[Callable[[], tuple[int, int]]] = None,
        *,
        can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]:
        target = max(1, min(50, int(target_count)))
        start = max(0, min(target, int(start_count)))
        with self._lock:
            if refusal := self._commit_refusal_locked(epoch_id, cancel_event, can_commit):
                return refusal
            if fitness_token is not None and int(fitness_token) != self._fitness_cancel_token:
                return {"ok": False, "cancelled": True, "stale_fitness_token": True}
            if not self._sensors.get("back_cam_ok", True):
                return {"ok": False, "error": "后置摄像头离线，无法计数"}
            if float(self._sensors["npu_main_temp_c"]) >= 85.0:
                return {"ok": False, "error": "NPU_OVERHEAT"}
            self._fit_cancel.set()
            self._fit_cancel = threading.Event()
            self._fitness_execution_cancel = cancel_event
            cancel_ev = self._fit_cancel
            self._fitness_run_seq += 1
            cur_run_id = str(run_id or f"fit_{self._fitness_run_seq}")
            if target_at_start is not None:
                # The orchestrator callback observes a published target without taking runtime locks.
                edit_seq, requested_target = target_at_start()
                target = max(1, min(50, int(requested_target)))
                start = max(0, min(target, int(start_count)))
                if edit_seq:
                    self._record_fitness_edit_locked(cur_run_id, edit_seq)
            self._active_fitness_run_id = cur_run_id
            run_fault = _FitnessRunFault(run_id=cur_run_id, epoch_id=self._epoch)
            self._fit_run_fault = run_fault
            my_fit_tok = self._fitness_cancel_token
            self._actuators.update({
                "fitness_state": "running",
                "fitness_exercise": exercise,
                "fitness_count": start,
                "fitness_target": target,
            })

        def run_is_current_locked() -> bool:
            return not cancel_ev.is_set() and self._commit_refusal_locked(epoch_id, cancel_event, can_commit) is None

        ex_cn = {"push_up": "俯卧撑", "squat": "深蹲", "pull_up": "引体向上"}.get(exercise, exercise)
        done_count = start
        interrupted = False
        while True:
            with self._lock:
                cur_target = max(1, min(50, int(self._actuators.get("fitness_target") or target)))
                if not run_is_current_locked():
                    interrupted = True
                    break
                if done_count >= cur_target:
                    target = cur_target
                    self._actuators["fitness_state"] = "idle"
                    break
            cancel_ev.wait(max(0.02, 1.0 * self.speed_scale))
            with self._lock:
                cur_target = max(1, min(50, int(self._actuators.get("fitness_target") or target)))
                if not run_is_current_locked():
                    interrupted = True
                    break
                if not self._sensors.get("back_cam_ok", True):
                    self._stop_fitness_for_fault_locked("BACK_CAM_OFFLINE", "后置摄像头离线，已暂停运动计数。")
                    interrupted = True
                    break
                if done_count >= cur_target:
                    target = cur_target
                    self._actuators["fitness_state"] = "idle"
                    break
                done_count += 1
                self._actuators["fitness_count"] = done_count
                target = cur_target
            if on_rep:
                try:
                    on_rep(done_count, target, ex_cn)
                except Exception:
                    pass

        if interrupted:
            with self._lock:
                if self._fit_cancel is cancel_ev:
                    self._actuators["fitness_state"] = "idle"
                fault_code = run_fault.code
            result = {
                "ok": False,
                "cancelled": True,
                "exercise": exercise,
                "count": done_count,
                "start_count": start,
                "target_count": cur_target,
                "demo_video": demo_video,
            }
            if fault_code:
                result.update(
                    fault_code=fault_code, error=run_fault.message, run_id=cur_run_id,
                    target_count=run_fault.target_count,
                )
            return result

        return {
            "ok": True,
            "exercise": exercise,
            "count": done_count,
            "start_count": start,
            "target_count": target,
            "demo_video": demo_video,
            "run_id": cur_run_id,
            "fitness_token": my_fit_tok,
        }

    def fitness_stop(self, epoch_id: Optional[int] = None, run_id: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            if self._is_fenced(epoch_id):
                return {"ok": False, "stale_epoch": True}
            ex = str(self._actuators.get("fitness_exercise") or "")
            active_rid = self._active_fitness_run_id or (self._fit_run_fault.run_id if ex else "")
            if run_id and run_id != active_rid:
                return {"ok": False, "stale_run_id": True, "error": "fitness_run_changed"}
            self._fitness_cancel_token += 1
            self._fit_cancel.set()
            self._fitness_execution_cancel = None
            done_cnt = int(self._actuators.get("fitness_count") or 0)
            target = int(self._actuators.get("fitness_target") or 0)
            self._actuators["fitness_state"] = "idle"
            ftok = self._fitness_cancel_token
        return {
            "ok": True,
            "stopped": True,
            "count": done_cnt,
            "exercise": ex,
            "target_count": target,
            "run_id": active_rid,
            "fitness_token": ftok,
        }

    def cancel_fitness(self, cancel_event: threading.Event, *, epoch_id: int) -> dict[str, Any]:
        with self._lock:
            cancel_event.set()
            if self._is_fenced(epoch_id) or self._fitness_execution_cancel is not cancel_event:
                return {"ok": False}
            self._fit_cancel.set()
            self._fitness_execution_cancel = None
            self._actuators["fitness_state"] = "idle"
            return {"ok": True}

    # --- Smart Home IoT ---
    def list_iot_devices(self, max_cache_age_s: float = 0.0) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in self._iot_devices.values()]

    def set_iot_device(
        self,
        did: str,
        power: str,
        epoch_id: Optional[int] = None,
        expected_grant_version: Optional[int] = None,
        expected_write_seq: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
        can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]:
        clean_did = str(did or "").strip()
        if self._is_fenced(epoch_id):
            return {"ok": False, "stale_epoch": True}
        with self._lock:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit, expected_grant_version)
            if refusal:
                return refusal
            if expected_write_seq is not None and int(expected_write_seq) != int(self._iot_write_seq.get(clean_did, 0)):
                return {"ok": False, "superseded_write": True, "error": "已有更新的灯光指令，跳过临时灯光回滚"}
            if not self._connectivity.get("mijia_iot_ok", True):
                return {"ok": False, "error": "IoT 网关离线"}
            dev = self._iot_devices.get(clean_did)
            if not dev:
                return {"ok": False, "error": f"未找到设备 {clean_did}"}
            if (not dev.get("reversible", True)) or str(dev.get("risk_level", "low")) != "low":
                return {"ok": False, "safety_blocked": True, "error": f"不可逆/高风险设备 {clean_did} 禁止通过通用开关操作"}
        # Simulate network RTT BEFORE committing state so mid-flight preemption leaves clean state!
        if cancel_event is not None:
            cancel_event.wait(0.18 * self.speed_scale)
        else:
            time.sleep(0.18 * self.speed_scale)
        with self._lock:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit, expected_grant_version)
            if refusal:
                return refusal
            if expected_write_seq is not None and int(expected_write_seq) != int(self._iot_write_seq.get(clean_did, 0)):
                return {"ok": False, "superseded_write": True, "error": "已有更新的灯光指令，跳过临时灯光回滚"}
            if not self._connectivity.get("mijia_iot_ok", True):
                return {"ok": False, "error": "IoT 网关离线"}
            dev = self._iot_devices.get(clean_did)
            if not dev:
                return {"ok": False, "error": f"未找到设备 {clean_did}"}
            pw = "on" if str(power).lower() == "on" else "off"
            dev["power"] = pw
            wseq = int(self._iot_write_seq.get(clean_did, 0)) + 1
            self._iot_write_seq[clean_did] = wseq
            snap = dict(dev)
        return {"ok": True, "did": clean_did, "power": pw, "display_name": snap["display_name"], "room_name": snap.get("room_name", ""), "iot_write_seq": wseq}

    # --- Reminders & Online Info ---
    def manage_reminder(
        self, action: str, title: str = "", time_text: str = "", reminder_id: str = "", epoch_id: Optional[int] = None
    ) -> dict[str, Any]:
        act = str(action or "list").lower()
        with self._lock:
            if self._is_fenced(epoch_id):
                return {"ok": False, "stale_epoch": True}
            if act == "add":
                rid = str(reminder_id or "").strip() or f"rem_{uuid.uuid4().hex[:8]}"
                item = {"id": rid, "title": title or "提醒事项", "time_text": time_text or "稍后", "created_at": round(time.time(), 1)}
                self._reminders = [r for r in self._reminders if r.get("id") != rid]
                self._reminders.append(item)
                if len(self._reminders) > 200:
                    self._reminders = self._reminders[-200:]
                return {"ok": True, "action": "add", "reminder": item, "total": len(self._reminders)}
            if act == "cancel":
                before = len(self._reminders)
                self._reminders = [
                    r for r in self._reminders
                    if (reminder_id and r.get("id") != reminder_id)
                    or (not reminder_id and (not title or title not in str(r.get("title") or "")))
                ]
                return {"ok": True, "action": "cancel", "removed": before - len(self._reminders), "remaining": list(self._reminders)}
            return {"ok": True, "action": "list", "reminders": list(self._reminders)}

    def retire_reminder(self, reminder_id: str = "", title: str = "", reminder_ids: Optional[list[str] | tuple[str, ...] | set[str]] = None) -> int:
        """Retire fired or deleted reminder copies synchronized from authoritative WorldGraphStore."""
        rid = str(reminder_id or "").strip()
        rids = {str(x).strip() for x in (reminder_ids or ()) if str(x).strip()}
        if rid:
            rids.add(rid)
        tt = str(title or "").strip()
        with self._lock:
            before = len(self._reminders)
            if rids:
                self._reminders = [r for r in self._reminders if str(r.get("id") or "") not in rids]
            elif tt:
                self._reminders = [r for r in self._reminders if str(r.get("title") or "") != tt]
            return max(0, before - len(self._reminders))

    def query_online_info(self, topic: str, query: str) -> dict[str, Any]:
        time.sleep(0.20 * self.speed_scale)
        t = str(topic or "").lower()
        q = str(query or "")
        if t == "weather" or any(k in q for k in ("天气", "下雨", "温度", "带伞")):
            data = "今天多云转晴，气温 12℃～20℃，空气质量良，无明显降水，出门无需带伞。（Mock 在线信息回执）"
        elif t == "traffic" or any(k in q for k in ("路况", "堵", "机场", "高速")):
            data = "当前前往首都机场方向预计约 40 分钟，机场高速局部轻微缓行，建议提前 10 分钟出发。（Mock 在线信息回执）"
        else:
            data = f"已查询「{q or topic}」相关实时信息，目前各项通行与生活服务正常。（Mock 在线信息回执）"
        return {"ok": True, "topic": topic, "query": query, "verified_data": data}

    def set_audio_volume(
        self,
        action: str = "up",
        delta_pct: int = 15,
        level_pct: Optional[int] = None,
        epoch_id: Optional[int] = None,
        *, cancel_event: Optional[threading.Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
        expected_grant_version: Optional[int] = None,
    ) -> dict[str, Any]:
        act = str(action or "up").strip().lower()
        step = max(5, min(50, int(delta_pct or 15)))
        with self._lock:
            refusal = self._commit_refusal_locked(epoch_id, cancel_event, can_commit, expected_grant_version)
            if refusal:
                return refusal
            cur = int(self._actuators.get("volume_pct", 60))
            muted = bool(self._actuators.get("muted", False))
            if act == "mute":
                muted = True
            elif act == "unmute":
                muted = False
                if cur == 0:
                    cur = 50
            elif act == "set" and level_pct is not None:
                cur = max(0, min(100, int(level_pct)))
                muted = cur == 0
            elif act == "down":
                cur = max(0, cur - step)
                muted = cur == 0
            else:
                act = "up"
                cur = min(100, cur + step)
                muted = False
            self._actuators["volume_pct"] = cur
            self._actuators["muted"] = muted
        return {
            "ok": True,
            "action": act,
            "volume_pct": cur,
            "muted": muted,
            "audio": {"volume_pct": cur, "muted": muted},
        }

    def reset_state(self) -> dict[str, Any]:
        with self._lock:
            self._chassis_stop_token += 1
            self._motion_owner_token += 1
            self._committed_relative_actions.clear()
            self._nav_cancel.set()
            self._fit_cancel.set()
            self._motion_execution_cancel = None
            self._fitness_execution_cancel = None
            self._media_execution_cancel = None
            self._active_fitness_run_id = ""
            self._fit_run_fault = _FitnessRunFault()
            self._init_state()
        return {"ok": True, "snapshot": self.get_hardware_snapshot().to_dict()}
