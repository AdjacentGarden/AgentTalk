"""Standardized Robot Hardware Abstraction Layer (RobotHAL) & 6-Domain Telemetry Schemas.

All upper layers (Skill Orchestrator, SafetyKernel, ScopedCleanupGuard, Voice Duplex Server)
interact ONLY with `RobotHAL` — never with Isaac Sim or ROS2 directly.
This enables hot-swapping between:
  1. MockRobotHAL (zero-3D digital twin + live fault injection while real robot is under repair)
  2. IsaacSim4090HAL (optional 3D visual simulation backend)
  3. Lvr16ResidentHAL (real RK3588 robot via skills.sock + Car_real_copy ROS2)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from threading import Event
import time
from typing import Any, Callable, Optional, Protocol, runtime_checkable


ActuatorCommitCheck = Callable[[dict[str, Any]], bool]


def movie_playback_active(actuators: dict[str, Any]) -> bool:
    return str(actuators.get("media_state") or "").lower() == "playing"


def projection_trigger_kind(condition: str) -> str:
    if condition == "movie_start" or any(word in condition for word in ("电影", "观影")):
        return "movie_start"
    if condition == "projector_on" or "投影" in condition:
        return "projector_on"
    return ""


def projection_trigger_active(kind: str, actuators: dict[str, Any]) -> bool:
    if kind == "movie_start":
        return movie_playback_active(actuators)
    return kind == "projector_on" and str(actuators.get("projector_power") or "").lower() == "on"


def is_darkness_trigger(condition: str) -> bool:
    return condition in ("ambient_dark", "dark") or any(word in condition for word in ("暗", "黑"))


def darkness_trigger_active(
    sensors: dict[str, Any],
    *,
    current_room: str,
    target_room: str,
) -> bool:
    def below(value: object, threshold: float) -> bool:
        return type(value) in (int, float) and 0.0 <= value < threshold

    if current_room == "客厅白墙":
        current_room = "客厅"
    if target_room == "客厅白墙":
        target_room = "客厅"
    return (
        bool(current_room)
        and current_room == target_room
        and (
            sensors.get("ambient_dark") is True
            or below(sensors.get("ambient_lux"), 45.0)
            or below(sensors.get("mean_luma"), 45.0)
            or below(sensors.get("raw_mean_luma"), 40.0)
        )
    )


@dataclass
class HardwareEvent:
    """Proactive state-transition or safety alert emitted by RobotHAL."""

    event_id: str
    ts: float
    priority: str  # "P0" (emergency/fault) | "P1" | "P2" (progress/rep) | "P3" (reminder/info)
    category: str  # "SAFETY_FAULT" | "LOW_BATTERY" | "THERMAL" | "SENSOR" | "TASK_PROGRESS" | "RECOVERY"
    code: str      # e.g. "SAFE_STOP_TOF", "LOW_BATTERY_12", "WHEELS_INHIBITED", "NPU_OVERHEAT"
    message: str
    epoch_id: Optional[int] = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HardwareSnapshot:
    """Canonical 6-domain hardware & runtime telemetry snapshot (refreshed at 2-5 Hz)."""

    ts: float = field(default_factory=time.time)
    backend: str = "mock_hal"
    power: dict[str, Any] = field(default_factory=dict)
    mobility: dict[str, Any] = field(default_factory=dict)
    actuators: dict[str, Any] = field(default_factory=dict)
    sensors_and_compute: dict[str, Any] = field(default_factory=dict)
    connectivity: dict[str, Any] = field(default_factory=dict)
    runtime: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HardwareSnapshot":
        return cls(
            ts=float(data.get("ts") or time.time()),
            backend=str(data.get("backend") or "mock_hal"),
            power=dict(data.get("power") or {}),
            mobility=dict(data.get("mobility") or {}),
            actuators=dict(data.get("actuators") or {}),
            sensors_and_compute=dict(data.get("sensors_and_compute") or {}),
            connectivity=dict(data.get("connectivity") or {}),
            runtime=dict(data.get("runtime") or {}),
        )


@runtime_checkable
class RobotHAL(Protocol):
    """Execution & telemetry contract shared across Mock, Sim, and Real RK3588 backends."""

    backend_name: str

    # --- Epoch fencing & chassis stop latch ---
    def advance_epoch(self, new_epoch: int) -> int: ...
    def get_chassis_stop_token(self) -> int: return 0
    def get_active_follow_token(self) -> Optional[int]: ...
    def current_epoch(self) -> int: ...
    def is_moving(self) -> bool: ...

    # --- Telemetry & Diagnostics (Hardware State as First-Class Citizen) ---
    def get_hardware_snapshot(self, max_cache_age_s: float = 0.0) -> HardwareSnapshot: ...
    def subscribe_events(self, callback: Callable[[HardwareEvent], None]) -> None: ...
    def unsubscribe_events(self, callback: Callable[[HardwareEvent], None]) -> None: ...
    def run_self_check(self, scope: str = "all") -> dict[str, Any]: ...
    def recover_safe_stop(
        self, epoch_id: Optional[int] = None, *,
        cancel_event: Optional[Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]: ...

    # --- Mobility ---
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
        cancel_event: Optional[Event] = None,
        *,
        can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]: ...
    def move_delta(
        self, forward_m: float, epoch_id: Optional[int] = None, stop_token: Optional[int] = None,
        action_id: Optional[str] = None, cancel_event: Optional[Event] = None, *,
        can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]: ...
    def rotate_deg(
        self, delta_deg: float, epoch_id: Optional[int] = None, stop_token: Optional[int] = None,
        action_id: Optional[str] = None, cancel_event: Optional[Event] = None, *,
        can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]: ...
    def start_follow(
        self, target_id: str = "owner", speed_mps: float = 0.75, epoch_id: Optional[int] = None,
        stop_token: Optional[int] = None, cancel_event: Optional[Event] = None, *,
        can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]: ...
    def modify_follow(
        self, speed_mps: float, epoch_id: Optional[int] = None, expected_follow_token: Optional[int] = None, *,
        expected_stop_token: Optional[int] = None, cancel_event: Optional[Event] = None,
        can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]: ...
    def stop_motion(
        self, reason: str = "command", epoch_id: Optional[int] = None, *, latch: bool = True,
        chassis_only: bool = False,
        expected_stop_token: Optional[int] = None,
        expected_follow_token: Optional[int] = None,
        cancel_event: Optional[Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]: ...
    def cancel_motion(self, cancel_event: Event, *, epoch_id: int) -> dict[str, Any]: ...

    # --- Head, Vision, Camera & Local NPU ---
    def set_head_pitch(
        self, pitch_deg: float, wait: bool = True, epoch_id: Optional[int] = None, *,
        cancel_event: Optional[Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
        expected_grant_version: Optional[int] = None,
    ) -> dict[str, Any]: ...
    def active_visual_inspect(
        self,
        question: str,
        pitch_deg: float = 0.0,
        restore_head: bool = True,
        epoch_id: Optional[int] = None,
        *, cancel_event: Optional[Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]: ...
    def inspect_pet_here(
        self, room_name: str = "", epoch_id: Optional[int] = None, *,
        on_temp_light: Optional[Callable[[str, int], None]] = None,
        cancel_event: Optional[Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]: ...
    def camera_capture(
        self, camera: str = "front", epoch_id: Optional[int] = None, *,
        cancel_event: Optional[Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]: ...
    def camera_record(
        self, camera: str = "front", duration_s: float = 5.0, epoch_id: Optional[int] = None, *,
        cancel_event: Optional[Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]: ...
    def face_recognition(
        self, epoch_id: Optional[int] = None, *,
        cancel_event: Optional[Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]: ...

    # --- Projection, Media & Fitness ---
    def projector_set(
        self, power: str, mode: str = "movie", epoch_id: Optional[int] = None, *,
        cancel_event: Optional[Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
        expected_grant_version: Optional[int] = None,
    ) -> dict[str, Any]: ...
    def media_set(
        self, action: str, title: str = "大雄兔", epoch_id: Optional[int] = None, *,
        cancel_event: Optional[Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
        expected_grant_version: Optional[int] = None, expected_media_token: Optional[int] = None,
    ) -> dict[str, Any]: ...
    def get_active_media_token(self) -> Optional[int]: ...
    def cancel_media(self, cancel_event: Event, *, epoch_id: int) -> dict[str, Any]: ...
    def set_audio_volume(
        self,
        action: str = "up",
        delta_pct: int = 15,
        level_pct: Optional[int] = None,
        epoch_id: Optional[int] = None,
        *, cancel_event: Optional[Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
        expected_grant_version: Optional[int] = None,
    ) -> dict[str, Any]: ...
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
        cancel_event: Optional[Event] = None,
        target_at_start: Optional[Callable[[], tuple[int, int]]] = None,
        *,
        can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]: ...
    def fitness_stop(self, epoch_id: Optional[int] = None, run_id: Optional[str] = None) -> dict[str, Any]: ...
    def cancel_fitness(self, cancel_event: Event, *, epoch_id: int) -> dict[str, Any]: ...

    # --- Smart Home IoT ---
    def list_iot_devices(self, max_cache_age_s: float = 0.0) -> list[dict[str, Any]]: ...
    def set_iot_device(
        self, did: str, power: str, epoch_id: Optional[int] = None, *,
        expected_grant_version: Optional[int] = None, expected_write_seq: Optional[int] = None,
        cancel_event: Optional[Event] = None, can_commit: Optional[ActuatorCommitCheck] = None,
    ) -> dict[str, Any]: ...

    # --- Reminders & Online Info ---
    def manage_reminder(
        self, action: str, title: str = "", time_text: str = "", reminder_id: str = "", epoch_id: Optional[int] = None
    ) -> dict[str, Any]: ...
    def query_online_info(self, topic: str, query: str) -> dict[str, Any]: ...

    # --- Reset ---
    def reset_state(self) -> dict[str, Any]: ...
