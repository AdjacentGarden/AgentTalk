"""Epoch-Fenced Resource Lease Manager (`ScopedCleanupGuard`) refactored for RobotHAL.

Guarantees:
  - Smart LEASE_HANDOFF across epochs (e.g. push_up -> squat keeps `head_up` without nodding down/up).
  - Safe hardware teardown order: following -> fitness -> media -> projector -> head_level(0 deg).
  - Stale epoch fencing: never releases a lease re-acquired by a newer epoch during I/O.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Optional

from .hal import RobotHAL
from .world_memory import WorldBlackboard

LeaseSession = tuple[str, Callable[[], bool]]


@dataclass(frozen=True)
class LeaseAuthorization:
    """Identifies which cookie authorized a request with no WebSocket session."""

    scope: str = field(repr=False)
    retired: Callable[[], bool]

    def __call__(self) -> bool:
        return self.retired()


class ScopedCleanupGuard:
    """Epoch-fenced try...finally resource lease manager with smart LEASE_HANDOFF.

    Strict Lock Discipline: NEVER invokes external callbacks (`is_stale`, `bb.add_trace`, or HAL I/O)
    while holding `self._lock`, eliminating AB-BA deadlocks with `orchestrator._state_lock`.
    """

    def __init__(self, hal: RobotHAL, bb: WorldBlackboard) -> None:
        self.hal = hal
        self.bb = bb
        self._lock = threading.Lock()
        self.leases: dict[str, int] = {}
        self._lease_owners: dict[str, tuple[str, str]] = {}
        self._lease_instances: dict[str, tuple[int, str, str]] = {}
        self._lease_tokens: dict[str, int] = {}
        self._lease_batches: dict[str, str] = {}
        self._lease_serials: dict[str, int] = {}
        self._lease_sessions: dict[str, LeaseSession] = {}
        self._next_lease_serial = 0
        self.last_stop_token: int = 0
        self.last_fitness_token: int = 0
        self.keep_alive: set[str] = set()
        self._keep_alive_epoch: int = 0
        self._min_epoch: int = 0
        self.cleanup_log: list[dict[str, Any]] = []

    @staticmethod
    def _sanitize_keep_alive(names: list[str] | set[str]) -> set[str]:
        """Hardware invariant: `head_up`/`head_tilted` may ONLY stay alive with `projector_on` or `media_playing`."""
        s = set(names)
        if not (s & {"projector_on", "media_playing"}):
            s.discard("head_up")
            s.discard("head_tilted")
        return s

    def advance_epoch(self, new_epoch: int) -> None:
        with self._lock:
            self._min_epoch = max(self._min_epoch, int(new_epoch))

    def acquire(
        self, epoch_id: int, *names: str, caller_role: str = "admin", caller_principal_id: str = "",
        lease_token: Optional[int] = None, lease_batch_id: str = "", lease_session: LeaseSession | None = None,
    ) -> bool:
        ep = int(epoch_id)
        role_l = str(caller_role or "admin").strip().lower()
        pid_s = str(caller_principal_id or "").strip()
        with self._lock:
            if ep < self._min_epoch:
                return False
            for n in names:
                self.leases[n] = max(ep, self.leases.get(n, 0))
                self._lease_owners[n] = (role_l, pid_s)
                self._lease_instances[n] = (int(self.leases[n]), role_l, pid_s)
                self._lease_batches[n] = lease_batch_id
                self._next_lease_serial += 1
                self._lease_serials[n] = self._next_lease_serial
                if lease_session is None:
                    self._lease_sessions.pop(n, None)
                else:
                    self._lease_sessions[n] = lease_session
                if lease_token is not None:
                    self._lease_tokens[n] = int(lease_token)
            return True

    def get_lease_owner(self, name: str) -> Optional[tuple[str, str]]:
        with self._lock:
            return self._lease_owners.get(name)

    def get_lease_instance(self, name: str) -> Optional[tuple[int, str, str]]:
        with self._lock:
            return self._lease_instances.get(name)

    def get_lease_token(self, name: str) -> Optional[int]:
        with self._lock:
            return self._lease_tokens.get(name)

    def get_lease_if_owned_by(
        self,
        name: str,
        *,
        caller_principal_id: str = "",
        caller_role: str = "admin",
        allow_admin_any: bool = True,
    ) -> tuple[bool, int]:
        """Atomically authorize lease ownership and snapshot its fenced token."""
        role_l = str(caller_role or "user").strip().lower()
        pid_s = str(caller_principal_id or "").strip()
        with self._lock:
            if name not in self.leases:
                return False, 0
            tok = int(self._lease_tokens.get(name, 0) or 0)
            if role_l == "admin" and allow_admin_any:
                return True, tok
            o_role, o_pid = self._lease_owners.get(name, ("admin", ""))
            if o_role == "admin" and not o_pid:
                return False, 0
            if not pid_s or o_pid != pid_s:
                return False, 0
            return True, tok

    def snapshot_instances(self) -> dict[str, list[Any]]:
        with self._lock:
            return {k: [v[0], v[1], v[2]] for k, v in self._lease_instances.items() if k in self.leases}

    def snapshot_lease_instance(self, name: str) -> tuple[tuple[int, str, str], int] | None:
        """Capture an exact lease for a selective release."""
        with self._lock:
            instance = self._lease_instances.get(name)
            return (instance, self._lease_serials[name]) if instance is not None else None

    def snapshot_session_lease(
        self, name: str, session_id: str,
    ) -> tuple[tuple[int, str, str], int, Callable[[], bool]] | None:
        """Return the exact lease and authorization check for its originating transport."""
        with self._lock:
            session = self._lease_sessions.get(name)
            instance = self._lease_instances.get(name)
            if session is None or instance is None or session[0] != session_id:
                return None
            return instance, self._lease_serials[name], session[1]

    def snapshot_session_leases(
        self, epoch_id: int, caller_role: str, caller_principal_id: str, session_id: str,
    ) -> dict[str, tuple[tuple[int, str, str], int, Callable[[], bool]]]:
        owner = (epoch_id, caller_role, caller_principal_id)
        with self._lock:
            return {
                name: (owner, self._lease_serials[name], check)
                for name, (sid, check) in self._lease_sessions.items()
                if sid == session_id and self._lease_instances.get(name) == owner
            }

    def is_lease_present_and_owned_by(self, name: str, caller_role: str = "admin", caller_principal_id: str = "") -> bool:
        role_l = str(caller_role or "admin").strip().lower()
        pid_s = str(caller_principal_id or "").strip()
        with self._lock:
            if name not in self.leases:
                return False
            if role_l == "admin":
                return True
            o_role, o_pid = self._lease_owners.get(name, ("admin", ""))
            if o_role == "admin" and not o_pid:
                return False
            return bool(pid_s and o_pid == pid_s)

    def is_lease_owned_by(self, name: str, caller_role: str = "admin", caller_principal_id: str = "") -> bool:
        role_l = str(caller_role or "admin").strip().lower()
        pid_s = str(caller_principal_id or "").strip()
        with self._lock:
            if name not in self.leases:
                return True
            if role_l == "admin":
                return True
            o_role, o_pid = self._lease_owners.get(name, ("admin", ""))
            if o_role == "admin" and not o_pid:
                return False
            return bool(pid_s and o_pid == pid_s)

    def blocking_leases(
        self, names: set[str], caller_role: str, caller_principal_id: str,
        *, non_preemptive: bool = False, lease_batch_id: str = "",
    ) -> set[str]:
        role = str(caller_role or "user").strip().lower()
        principal = str(caller_principal_id or "").strip()
        blocked: set[str] = set()
        with self._lock:
            for name in names & self.leases.keys():
                if non_preemptive and (not lease_batch_id or self._lease_batches.get(name) != lease_batch_id):
                    blocked.add(name)
                    continue
                if role != "admin":
                    _, owner = self._lease_owners.get(name, ("admin", ""))
                    if not principal or owner != principal:
                        blocked.add(name)
        return blocked

    def has_foreign_lease(self, names: list[str] | set[str], caller_role: str = "admin", caller_principal_id: str = "") -> bool:
        return bool(self.blocking_leases(set(names), caller_role, caller_principal_id))

    def discard(self, *names: str, epoch_id: Optional[int] = None, expected_token: Optional[int] = None) -> None:
        with self._lock:
            can_touch_keep = epoch_id is None or self._keep_alive_epoch <= int(epoch_id)
            for n in names:
                if expected_token is not None and self._lease_tokens.get(n) != expected_token:
                    continue
                if epoch_id is None or self.leases.get(n, 0) <= int(epoch_id):
                    self._discard_lease_locked(n)
                    if can_touch_keep:
                        self.keep_alive.discard(n)
            if can_touch_keep:
                self.keep_alive = self._sanitize_keep_alive(self.keep_alive)

    def _discard_lease_locked(self, name: str) -> None:
        self.leases.pop(name, None)
        self._lease_owners.pop(name, None)
        self._lease_instances.pop(name, None)
        self._lease_tokens.pop(name, None)
        self._lease_batches.pop(name, None)
        self._lease_serials.pop(name, None)
        self._lease_sessions.pop(name, None)

    def set_keep_alive(self, names: list[str] | set[str], epoch_id: Optional[int] = None) -> None:
        sanitized = self._sanitize_keep_alive(names)
        with self._lock:
            if epoch_id is not None and int(epoch_id) < self._keep_alive_epoch:
                return
            if epoch_id is not None:
                self._keep_alive_epoch = int(epoch_id)
            self.keep_alive = sanitized

    def merge_keep_alive(self, names: list[str] | set[str], epoch_id: Optional[int] = None) -> None:
        with self._lock:
            if epoch_id is not None and int(epoch_id) < self._keep_alive_epoch:
                return
            if epoch_id is not None:
                self._keep_alive_epoch = int(epoch_id)
            self.keep_alive = self._sanitize_keep_alive(self.keep_alive | set(names))

    def get_keep_alive(self) -> set[str]:
        with self._lock:
            return set(self.keep_alive)

    def has_active_leases(self) -> bool:
        with self._lock:
            return bool(self.leases)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_leases": sorted(self.leases.keys()),
                "keep_alive": sorted(self.keep_alive),
                "recent_cleanups": list(self.cleanup_log[-8:]),
            }

    def release_unused(
        self,
        needed_by_next: set[str],
        reason: str = "dag_finished",
        max_epoch: Optional[int] = None,
        is_stale: Optional[Callable[[], bool]] = None,
        fence_epoch: Optional[int] = None,
        expected_stop_token: Optional[int] = None,
    ) -> list[str]:
        actions: list[str] = []
        with self._lock:
            current = {k: ep for k, ep in self.leases.items() if (max_epoch is None or ep <= max_epoch)}

        reused = set(current.keys()) & needed_by_next
        if reused:
            self.bb.add_trace("LEASE_HANDOFF", f"♻️ 资源租约无缝复用 ({reason}): 保留 {sorted(reused)} 不重复开关/回正")

        to_release = {k: ep for k, ep in current.items() if k not in needed_by_next}
        if not to_release:
            return actions

        released_ok: set[str] = set()

        def aborted() -> bool:
            return bool(is_stale and is_stale())

        # Safe hardware teardown order: following -> fitness -> media -> projector -> head_level
        if "following" in to_release and not aborted():
            stop_args = (
                {"latch": False, "expected_stop_token": expected_stop_token}
                if expected_stop_token is not None else {}
            )
            res = self.hal.stop_motion(reason=f"cleanup:{reason}", epoch_id=fence_epoch, **stop_args)
            if res.get("ok"):
                with self._lock:
                    if res.get("stop_token") is not None:
                        self.last_stop_token = int(res["stop_token"])
                    if res.get("fitness_token") is not None:
                        self.last_fitness_token = int(res["fitness_token"])
                actions.append("follow_stop")
                released_ok.add("following")

        if "fitness_running" in to_release and not aborted():
            res = self.hal.fitness_stop(epoch_id=fence_epoch)
            if res.get("ok"):
                if res.get("fitness_token") is not None:
                    with self._lock:
                        self.last_fitness_token = int(res["fitness_token"])
                actions.append("fitness_stop")
                released_ok.add("fitness_running")

        if "media_playing" in to_release and not aborted():
            res = self.hal.media_set("stop", epoch_id=fence_epoch)
            if res.get("ok"):
                actions.append("media_stop")
                released_ok.add("media_playing")

        projector_still_active = ("projector_on" in needed_by_next)
        if "projector_on" in to_release and not aborted():
            res = self.hal.projector_set("off", "idle", epoch_id=fence_epoch)
            if res.get("ok"):
                actions.append("projector_off")
                released_ok.add("projector_on")
            else:
                projector_still_active = True

        need_head_level = (
            ("head_up" in to_release or "head_tilted" in to_release)
            and ("head_up" not in needed_by_next and "head_tilted" not in needed_by_next)
            and (not projector_still_active)
        )
        if need_head_level and not aborted():
            res = self.hal.set_head_pitch(0.0, wait=True, epoch_id=fence_epoch)
            if res.get("ok"):
                actions.append("head_level_0deg")
                released_ok.add("head_up")
                released_ok.add("head_tilted")

        # Pure lock-only state update (NEVER call aborted() or bb.add_trace() inside self._lock!)
        trace_msg = ""
        with self._lock:
            actually_popped: set[str] = set()
            for k in released_ok:
                orig_ep = to_release.get(k, 0)
                cur_ep = self.leases.get(k)
                if cur_ep is not None and cur_ep <= orig_ep and (max_epoch is None or cur_ep <= max_epoch):
                    self._discard_lease_locked(k)
                    actually_popped.add(k)
            if actually_popped and (max_epoch is None or self._keep_alive_epoch <= max_epoch):
                self.keep_alive = self._sanitize_keep_alive(self.keep_alive - actually_popped)
            if actions:
                entry = {"ts": round(time.time(), 2), "reason": reason, "actions": actions, "reused": sorted(reused)}
                self.cleanup_log.append(entry)
                if len(self.cleanup_log) > 64:
                    self.cleanup_log = self.cleanup_log[-64:]
                trace_msg = f"🧹 ScopedCleanupGuard({reason}): 自动安全收尾 -> {actions}"
        if trace_msg:
            self.bb.add_trace("SCOPED_CLEANUP", trace_msg)
        return actions

    def release_all(
        self,
        reason: str = "cancel_all",
        max_epoch: Optional[int] = None,
        fence_epoch: Optional[int] = None,
        is_stale: Optional[Callable[[], bool]] = None,
        expected_stop_token: Optional[int] = None,
    ) -> list[str]:
        with self._lock:
            if max_epoch is None or self._keep_alive_epoch <= max_epoch:
                self.keep_alive.clear()
            if fence_epoch is not None:
                self._min_epoch = max(self._min_epoch, int(fence_epoch))
        return self.release_unused(
            set(), reason=reason, max_epoch=max_epoch, is_stale=is_stale,
            fence_epoch=fence_epoch, expected_stop_token=expected_stop_token,
        )

    def release_instances(
        self,
        instances: dict[str, Any],
        preserve_names: set[str] | None = None,
        reason: str = "drop_resumable",
        fence_epoch: Optional[int] = None,
        is_stale: Optional[Callable[[], bool]] = None,
        *,
        expected_serials: dict[str, int] | None = None,
        can_commit: Callable[[], bool] | None = None,
    ) -> list[str]:
        if not instances:
            return []
        pres = set(preserve_names or ())
        actions: list[str] = []
        matched: dict[str, tuple[tuple[int, str, str], int | None]] = {}
        follow_token: Optional[int] = None
        media_token: Optional[int] = None
        with self._lock:
            for k, raw_inst in instances.items():
                if k in pres or not isinstance(raw_inst, (list, tuple)) or len(raw_inst) != 3:
                    continue
                exp = (int(raw_inst[0]), str(raw_inst[1]), str(raw_inst[2]))
                cur = self._lease_instances.get(k)
                serial = self._lease_serials.get(k)
                if cur == exp and (expected_serials is None or serial == expected_serials.get(k)):
                    matched[k] = (exp, serial)
            if "following" in matched and expected_serials is not None:
                follow_token = self._lease_tokens.get("following")
            if "media_playing" in matched and expected_serials is not None:
                media_token = self._lease_tokens.get("media_playing")
        if not matched:
            return []
        def aborted() -> bool:
            return bool(is_stale and is_stale())
        def matches_locked(k: str) -> bool:
            return k in matched and (self._lease_instances.get(k), self._lease_serials.get(k)) == matched[k]

        def still_matches(*names: str, protect: tuple[str, ...] = ()) -> bool:
            if can_commit is not None and not can_commit():
                return False
            with self._lock:
                return all(matches_locked(name) for name in names) and all(
                    name not in self.leases or (name in released_ok and matches_locked(name))
                    for name in protect
                )
        released_ok: set[str] = set()
        if "following" in matched and not aborted() and still_matches("following"):
            stop_fence = {} if expected_serials is None else {
                "latch": False, "chassis_only": True, "can_commit": lambda _a: still_matches("following"),
            }
            if follow_token is not None:
                stop_fence["expected_follow_token"] = follow_token
            res = self.hal.stop_motion(reason=f"cleanup:{reason}", epoch_id=fence_epoch, **stop_fence)
            if res.get("ok"):
                with self._lock:
                    if res.get("stop_token") is not None:
                        self.last_stop_token = int(res["stop_token"])
                    if res.get("fitness_token") is not None:
                        self.last_fitness_token = int(res["fitness_token"])
                actions.append("follow_stop")
            if res.get("ok") or res.get("stale_follow_token"):
                released_ok.add("following")
        if "fitness_running" in matched and not aborted() and still_matches("fitness_running"):
            res = self.hal.fitness_stop(epoch_id=fence_epoch)
            if res.get("ok"):
                if res.get("fitness_token") is not None:
                    with self._lock:
                        self.last_fitness_token = int(res["fitness_token"])
                actions.append("fitness_stop")
                released_ok.add("fitness_running")
        if "media_playing" in matched and not aborted() and still_matches("media_playing"):
            media_fence = {} if expected_serials is None else {"can_commit": lambda _a: still_matches("media_playing")}
            if media_token is not None:
                media_fence["expected_media_token"] = media_token
            res = self.hal.media_set("stop", epoch_id=fence_epoch, **media_fence)
            if res.get("ok"):
                actions.append("media_stop")
            if res.get("ok") or res.get("stale_media_token"):
                released_ok.add("media_playing")
        with self._lock:
            proj_still = "projector_on" in pres or ("projector_on" not in matched and "projector_on" in self.leases)
        if "projector_on" in matched and not aborted() and still_matches("projector_on"):
            projection_fence = {} if expected_serials is None else {
                "can_commit": lambda _a: still_matches("projector_on", protect=("media_playing",)),
            }
            res = self.hal.projector_set("off", "idle", epoch_id=fence_epoch, **projection_fence)
            if res.get("ok"):
                actions.append("projector_off")
                released_ok.add("projector_on")
            else:
                proj_still = True
        need_hl = (
            ("head_up" in matched or "head_tilted" in matched)
            and ("head_up" not in pres and "head_tilted" not in pres)
            and (not proj_still)
        )
        if need_hl and not aborted():
            head_leases = tuple(name for name in ("head_up", "head_tilted") if name in matched)
            if still_matches(*head_leases):
                protected = ("projector_on", "media_playing") + tuple(
                    name for name in ("head_up", "head_tilted") if name not in head_leases
                )
                head_fence = {} if expected_serials is None else {
                    "can_commit": lambda _a: still_matches(*head_leases, protect=protected),
                }
                res = self.hal.set_head_pitch(0.0, wait=True, epoch_id=fence_epoch, **head_fence)
                if res.get("ok"):
                    actions.append("head_level_0deg")
                    if "head_up" in matched: released_ok.add("head_up")
                    if "head_tilted" in matched: released_ok.add("head_tilted")
        with self._lock:
            popped = set()
            for k in released_ok:
                if matches_locked(k):
                    self._discard_lease_locked(k)
                    popped.add(k)
            if popped:
                self.keep_alive = self._sanitize_keep_alive(self.keep_alive - popped)
        return actions
