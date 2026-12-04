"""Shared WorldGraph (SQLite), WorldBlackboard, and First-Class HardwareStateBlackboard (v5)."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import math
import pathlib
import sqlite3
import threading
import time
from typing import Any, Callable, Optional, Sequence
import uuid
from weakref import WeakValueDictionary

from .embodied_memory_mixin import (
    AUTHORITY_RANK,
    EmbodiedMemoryMixin,
    ReminderDispatch,
    SessionWriteFence,
    authority_rank_for,
    make_person_name_tombstone_fingerprint,
    make_room_tombstone_fingerprint,
    make_tombstone_fingerprint,
    parse_due_timestamp,
)
from .hal import HardwareEvent, HardwareSnapshot
from .intent_router import IntentRouter


PROTECTED_ANCHOR_ROOMS: frozenset[str] = frozenset({"客厅", "客厅白墙"})


def _l2_normalize_vec(vec: Sequence[float]) -> list[float]:
    vals = [float(x) for x in vec]
    norm = math.sqrt(sum(v * v for v in vals))
    if norm <= 1e-12:
        return []
    inv = 1.0 / norm
    return [round(v * inv, 6) for v in vals]


def _cosine_vec(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return -1.0
    return float(sum(float(x) * float(y) for x, y in zip(a, b)))


@dataclass
class GoalItem:
    goal_id: str
    description: str
    target_room: str
    target_action: str
    status: str = "SUSPENDED"  # ACTIVE | SUSPENDED | COMPLETED | CANCELLED
    missing_slot: str = ""
    created_at: float = field(default_factory=time.time)
    owner_role: str = "admin"
    owner_principal_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskFrame:
    """Persistable suspend/resume execution frame for preempted or paused DAG tasks."""

    frame_id: str
    original_utterance: str
    pause_reason: str  # USER_PAUSE | SIDE_PREEMPT | HW_FAULT | SLOT_CLARIFY
    status: str = "SUSPENDED"  # SUSPENDED | AWAITING_CONFIRM | DORMANT | RESUMED | DROPPED | COMPLETED
    created_at: float = field(default_factory=time.time)
    paused_at: float = field(default_factory=time.time)
    ttl_s: float = 900.0
    nodes: list[dict[str, Any]] = field(default_factory=list)
    checkpoints: dict[str, Any] = field(default_factory=dict)
    required_leases: list[str] = field(default_factory=list)
    keep_alive: list[str] = field(default_factory=list)
    origin_room: str = ""
    origin_iot: dict[str, str] = field(default_factory=dict)
    asked_count: int = 0
    resume_hint: str = ""
    drop_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskFrame":
        return cls(
            frame_id=str(data.get("frame_id") or ""),
            original_utterance=str(data.get("original_utterance") or ""),
            pause_reason=str(data.get("pause_reason") or "SIDE_PREEMPT"),
            status=str(data.get("status") or "SUSPENDED"),
            created_at=float(data.get("created_at") or time.time()),
            paused_at=float(data.get("paused_at") or time.time()),
            ttl_s=float(data.get("ttl_s") or 900.0),
            nodes=[dict(n) for n in (data.get("nodes") or [])],
            checkpoints=dict(data.get("checkpoints") or {}),
            required_leases=[str(x) for x in (data.get("required_leases") or [])],
            keep_alive=[str(x) for x in (data.get("keep_alive") or [])],
            origin_room=str(data.get("origin_room") or ""),
            origin_iot=dict(data.get("origin_iot") or {}),
            asked_count=int(data.get("asked_count") or 0),
            resume_hint=str(data.get("resume_hint") or ""),
            drop_reason=str(data.get("drop_reason") or ""),
        )

    def is_expired(self, now: Optional[float] = None) -> bool:
        t = time.time() if now is None else float(now)
        return (t - self.paused_at) > self.ttl_s

    def completed_nodes(self) -> list[dict[str, Any]]:
        return [n for n in self.nodes if n.get("status") == "DONE"]

    def remaining_nodes(self) -> list[dict[str, Any]]:
        return [n for n in self.nodes if n.get("status") in ("PAUSED", "PENDING", "RUNNING")]

    def fitness_checkpoint_node(self, nodes: Sequence[dict[str, Any]]) -> Optional[dict[str, Any]]:
        checkpoint = self.checkpoints.get("fitness")
        if not isinstance(checkpoint, dict):
            return None
        fitness_nodes = [node for node in nodes if node.get("tool") == "fitness_counter"]
        node_id = checkpoint.get("node_id")
        if node_id:
            return next((node for node in fitness_nodes if node.get("id") == node_id), None)
        run_id = checkpoint.get("run_id")
        if run_id:
            exact = next((node for node in fitness_nodes if node.get("fitness_run_id") == run_id), None)
            if exact is not None:
                return exact
            fitness_nodes = [node for node in fitness_nodes if not node.get("fitness_run_id")]
        exercise = checkpoint.get("exercise")
        if exercise:
            fitness_nodes = [
                node for node in fitness_nodes
                if (node.get("args") or {}).get("exercise") in (None, "", exercise)
            ]
        return fitness_nodes[0] if len(fitness_nodes) == 1 else None

    def compact_summary(self, now: Optional[float] = None) -> dict[str, Any]:
        t = time.time() if now is None else float(now)
        return {
            "frame_id": self.frame_id,
            "original_utterance": self.original_utterance,
            "pause_reason": self.pause_reason,
            "status": self.status,
            "elapsed_s": round(max(0.0, t - self.paused_at), 1),
            "origin_room": self.origin_room,
            "asked_count": self.asked_count,
            "resume_hint": self.resume_hint,
            "completed_tools": [n.get("tool") for n in self.completed_nodes()],
            "remaining_nodes": [
                {"id": n.get("id"), "tool": n.get("tool"), "args": n.get("args"), "status": n.get("status")}
                for n in self.remaining_nodes()
            ],
            "checkpoints": dict(self.checkpoints),
            "required_leases": list(self.required_leases),
        }


@dataclass
class ProactiveEvent:
    seq: int
    ts: float
    kind: str       # ACK | FINAL_SUMMARY | DIALOGUE_REPLY | SIDE_QUERY_REPLY | HW_ALERT | FITNESS_REP | SAFETY_REFUSAL
    text: str
    priority: str = "P1"  # P0 | P1 | P2 | P3
    epoch_id: Optional[int] = None
    meta: dict[str, Any] = field(default_factory=dict)
    reminder_dispatch: Optional[ReminderDispatch] = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq, "ts": self.ts, "kind": self.kind, "text": self.text,
            "priority": self.priority, "epoch_id": self.epoch_id, "meta": deepcopy(self.meta),
        }


class WorldGraphStore(EmbodiedMemoryMixin):
    """Persistent cross-scene indoor map, verified IoT bindings, and v9 six-domain embodied memory."""

    def __init__(self, db_path: str | pathlib.Path) -> None:
        self.db_path = pathlib.Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._content_generation_lock = threading.Lock()
        self._closed = False
        self._in_batch_tx = False
        self._person_forget_listener: Optional[Callable[[tuple[str, ...]], None]] = None
        self._person_forget_state = (0, 0)
        self._pending_person_forget_ids: list[str] | None = None
        self._cached_reset_gen = 1
        self._committed_generation = 0
        self._pending_shared_gen: int | None = None
        self._shared_content_gen: Any = None
        self._content_generation_slot = 0
        self._wal_checkpoint_errors = 0
        self._wal_last_busy_frames = 0
        self._reminder_delivery_cancellations = WeakValueDictionary()
        self._reminder_dispatches = WeakValueDictionary()
        self._leased_reminder_dispatches: dict[str, tuple[str, ReminderDispatch]] = {}
        self._conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                try:
                    self._conn.close()
                except Exception:
                    pass

    def __enter__(self) -> "WorldGraphStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _begin_tx_if_needed_locked(self) -> None:
        if (not self._in_batch_tx) and (not self._conn.in_transaction):
            self._conn.execute("BEGIN IMMEDIATE")

    @property
    def _cached_generation(self) -> int:
        slots = self._shared_content_gen
        if slots is None:
            return self._committed_generation
        return max(self._committed_generation, slots[0], slots[1])

    @_cached_generation.setter
    def _cached_generation(self, gen: int) -> None:
        self._publish_committed_generation(gen)

    def _publish_committed_generation(self, gen: int) -> None:
        with self._content_generation_lock:
            self._committed_generation = max(self._committed_generation, int(gen))
            self._write_generation_slot_locked()

    def _write_generation_slot_locked(self) -> None:
        # The server and worker each own one slot. All writes to a slot share a local lock.
        slots = self._shared_content_gen
        if slots is not None:
            slot = self._content_generation_slot
            slots[slot] = max(slots[slot], self._committed_generation)

    def _commit_if_not_batched_locked(self) -> None:
        if not self._in_batch_tx:
            self._conn.commit()
            gen = self._pending_shared_gen
            self._pending_shared_gen = None
            if gen is not None:
                self._publish_committed_generation(gen)

    def _rollback_if_not_batched_locked(self) -> None:
        if not self._in_batch_tx:
            self._pending_shared_gen = None
            try:
                self._conn.rollback()
            except Exception:
                pass

    def checkpoint_wal(self, mode: str = "PASSIVE") -> dict[str, int]:
        """Run non-blocking SQLite WAL checkpoint to keep -wal compact across long-lived processes."""
        mode_u = str(mode or "PASSIVE").strip().upper()
        if mode_u not in {"PASSIVE", "FULL", "RESTART", "TRUNCATE"}:
            mode_u = "PASSIVE"
        with self._lock:
            if self._closed:
                return {"busy": 0, "log_frames": 0, "checkpointed_frames": 0}
            try:
                row = self._conn.execute(f"PRAGMA wal_checkpoint({mode_u});").fetchone()
                if not row:
                    return {"busy": 0, "log_frames": 0, "checkpointed_frames": 0}
                busy_n = int(row[0] or 0)
                log_f = int(row[1] or 0)
                cp_f = int(row[2] or 0)
                incomplete_f = max(0, log_f - cp_f) if (log_f > 0 and cp_f >= 0) else 0
                self._wal_last_busy_frames = busy_n
                self._wal_last_incomplete_frames = incomplete_f
                return {
                    "busy": busy_n,
                    "log_frames": log_f,
                    "checkpointed_frames": cp_f,
                    "incomplete_frames": incomplete_f,
                }
            except Exception:
                self._wal_checkpoint_errors += 1
                raise

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                PRAGMA busy_timeout=8000;
                PRAGMA wal_autocheckpoint=200;
                PRAGMA foreign_keys=ON;
                CREATE TABLE IF NOT EXISTS rooms (
                    name TEXT PRIMARY KEY,
                    x REAL NOT NULL,
                    y REAL NOT NULL,
                    yaw REAL NOT NULL,
                    radius REAL DEFAULT 1.5,
                    source TEXT NOT NULL,
                    visual_summary TEXT DEFAULT '',
                    verified INTEGER DEFAULT 1,
                    verified_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS device_bindings (
                    did TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    room_name TEXT,
                    device_type TEXT NOT NULL,
                    reversible INTEGER DEFAULT 1,
                    risk_level TEXT DEFAULT 'low',
                    verified_by_vision INTEGER DEFAULT 0,
                    source TEXT DEFAULT 'system_discovery',
                    verified_at REAL DEFAULT 0,
                    notes TEXT DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS scene_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scene TEXT NOT NULL,
                    mem_key TEXT NOT NULL,
                    mem_value TEXT NOT NULL,
                    room_name TEXT DEFAULT '',
                    source TEXT NOT NULL,
                    verified INTEGER DEFAULT 1,
                    updated_at REAL NOT NULL,
                    UNIQUE(scene, mem_key)
                );
                CREATE TABLE IF NOT EXISTS task_frames (
                    frame_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    paused_at REAL NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_task_frames_status_paused
                    ON task_frames(status, paused_at);
                CREATE TABLE IF NOT EXISTS person_memory (
                    person_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    embeddings_json TEXT NOT NULL,
                    voice_embeddings_json TEXT DEFAULT '[]',
                    f0_mean_hz REAL DEFAULT 0.0,
                    f0_var_hz2 REAL DEFAULT 0.0,
                    hf_ratio_frontal REAL DEFAULT 0.0,
                    rms_frontal_dbfs REAL DEFAULT 0.0,
                    acoustic_samples INTEGER DEFAULT 0,
                    aliases_json TEXT DEFAULT '[]',
                    created_at REAL NOT NULL,
                    last_seen_at REAL NOT NULL,
                    seen_count INTEGER DEFAULT 1
                );
                CREATE INDEX IF NOT EXISTS idx_person_memory_name
                    ON person_memory(display_name);
                CREATE TABLE IF NOT EXISTS kv_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                INSERT OR IGNORE INTO kv_meta (key, value) VALUES ('memory_generation', '1');
                """
            )
            # Idempotent migration for pre-existing person_memory tables
            existing_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(person_memory)").fetchall()
            }
            for col_name, col_ddl in (
                ("voice_embeddings_json", "TEXT DEFAULT '[]'"),
                ("f0_mean_hz", "REAL DEFAULT 0.0"),
                ("f0_var_hz2", "REAL DEFAULT 0.0"),
                ("hf_ratio_frontal", "REAL DEFAULT 0.0"),
                ("rms_frontal_dbfs", "REAL DEFAULT 0.0"),
                ("acoustic_samples", "INTEGER DEFAULT 0"),
                ("owner_principal_id", "TEXT DEFAULT ''"),
            ):
                if col_name not in existing_cols:
                    self._conn.execute(f"ALTER TABLE person_memory ADD COLUMN {col_name} {col_ddl}")
            self._init_v9_memory_schema_locked()
            self._conn.execute("INSERT OR IGNORE INTO kv_meta (key, value) VALUES ('frame_reset_gen', '1')")
            seeded_row = self._conn.execute("SELECT value FROM kv_meta WHERE key = 'defaults_seeded'").fetchone()
            if not seeded_row:
                self._seed_defaults_locked()
                self._conn.execute("INSERT OR IGNORE INTO kv_meta (key, value) VALUES ('defaults_seeded', '1')")
            self._prune_terminal_task_frames_locked(max_keep=40)
            rgen_row = self._conn.execute("SELECT value FROM kv_meta WHERE key = 'memory_generation'").fetchone()
            try:
                self._cached_reset_gen = int(rgen_row[0]) if rgen_row else 1
            except Exception:
                self._cached_reset_gen = 1
            self._conn.commit()

    def _seed_defaults_locked(self) -> None:
        now = time.time()
        default_rooms = [
            ("客厅", 0.0, 0.0, 0.0, 1.6, "factory_anchor", "客厅基准点"),
            ("客厅白墙", 1.2, -0.6, 1.57, 1.4, "factory_anchor", "客厅白墙投影区"),
            ("卧室", 3.2, 1.6, -0.3, 1.5, "pre_mapped", "主卧区域"),
            ("书房", -2.4, 1.8, 0.5, 1.5, "pre_mapped", "书房区域"),
        ]
        for name, x, y, yaw, rad, src, desc in default_rooms:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO rooms (name, x, y, yaw, radius, source, visual_summary, verified, verified_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (name, x, y, yaw, rad, src, desc, now, now),
            )
        default_bindings = [
            ("light_living_01", "客厅吸顶灯", "客厅", "light", 1, "low", 1, "factory_seed", now),
            ("light_bedroom_01", "卧室主灯", "卧室", "light", 1, "low", 1, "factory_seed", now),
            ("light_study_01", "书房台灯", "书房", "light", 1, "low", 1, "factory_seed", now),
        ]
        for row in default_bindings:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO device_bindings
                    (did, display_name, room_name, device_type, reversible, risk_level, verified_by_vision, source, verified_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                row,
            )

    def get_reset_epoch_generation(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            row = self._conn.execute("SELECT value FROM kv_meta WHERE key = 'memory_generation'").fetchone()
            try:
                val = int(row[0]) if row else 1
            except Exception:
                val = 1
            self._cached_reset_gen = val
            return val

    def get_reset_epoch_generation_fast(self) -> int:
        """Lock-free cached reset epoch read safe for HTTP health probes."""
        return int(getattr(self, "_cached_reset_gen", 1))

    def get_frame_reset_gen(self) -> int:
        with self._lock:
            if self._closed:
                return 1
            row = self._conn.execute("SELECT value FROM kv_meta WHERE key = 'frame_reset_gen'").fetchone()
            try:
                return int(row[0]) if row else 1
            except Exception:
                return 1

    def attach_shared_content_gen(self, slots: Any, *, worker: bool = False) -> None:
        """Bind one writer to the shared slots and preserve any previously observed generation."""
        with self._content_generation_lock:
            self._committed_generation = self._cached_generation
            self._shared_content_gen = slots
            self._content_generation_slot = 1 if worker else 0
            self._write_generation_slot_locked()

    def get_memory_generation_fast(self) -> int:
        """Lock-free monotonic content generation including cross-process daemon updates."""
        return self._cached_generation

    def reset_learned_memory(self, *, reset_persons: bool = False) -> None:
        with self._lock:
            if self._closed:
                return
            self._begin_tx_if_needed_locked()
            try:
                self._conn.execute("DELETE FROM rooms")
                self._conn.execute("DELETE FROM device_bindings")
                self._conn.execute("DELETE FROM scene_memory")
                self._conn.execute("DELETE FROM task_frames")
                if reset_persons:
                    self._conn.execute("DELETE FROM person_memory")
                self._reset_v9_memory_tables_locked(reset_persons=reset_persons)
                row = self._conn.execute("SELECT value FROM kv_meta WHERE key = 'memory_generation'").fetchone()
                next_gen = (int(row[0]) if row else 1) + 1
                self._conn.execute(
                    "INSERT INTO kv_meta (key, value) VALUES ('memory_generation', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (str(next_gen),),
                )
                fg_row = self._conn.execute("SELECT value FROM kv_meta WHERE key = 'frame_reset_gen'").fetchone()
                next_fg = (int(fg_row[0]) if fg_row else 1) + 1
                self._conn.execute(
                    "INSERT INTO kv_meta (key, value) VALUES ('frame_reset_gen', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (str(next_fg),),
                )
                self._conn.execute("INSERT OR IGNORE INTO kv_meta (key, value) VALUES ('defaults_seeded', '1')")
                self._seed_defaults_locked()
                self._commit_if_not_batched_locked()
                self._cached_reset_gen = next_gen
                for _, dispatch in self._leased_reminder_dispatches.values():
                    dispatch.release_delivery()
                self._leased_reminder_dispatches.clear()
                self._autonomy_grant_version = int(getattr(self, "_autonomy_grant_version", 0)) + 1
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
        if hasattr(self, "_notify_grant_change"):
            self._notify_grant_change()

    def _prune_terminal_task_frames_locked(self, max_keep: int = 40) -> int:
        cur = self._conn.execute(
            """
            DELETE FROM task_frames
            WHERE status IN ('DROPPED', 'RESUMED', 'COMPLETED')
              AND frame_id NOT IN (
                  SELECT frame_id FROM task_frames
                  WHERE status IN ('DROPPED', 'RESUMED', 'COMPLETED')
                  ORDER BY paused_at DESC
                  LIMIT ?
              )
            """,
            (max(0, int(max_keep)),),
        )
        return int(cur.rowcount or 0)

    def prune_terminal_task_frames(self, max_keep: int = 40) -> int:
        with self._lock:
            if self._closed:
                return 0
            n = self._prune_terminal_task_frames_locked(max_keep=max_keep)
            self._commit_if_not_batched_locked()
            return n

    def upsert_task_frame(
        self,
        frame: TaskFrame,
        *,
        expected_frame_reset_gen: Optional[int] = None,
        replaced_frame_ids: Sequence[str] = (),
    ) -> bool:
        return self.upsert_task_frames(
            (frame,), expected_frame_reset_gen=expected_frame_reset_gen,
            replaced_frame_ids=replaced_frame_ids,
        )

    def upsert_task_frames(
        self,
        frames: Sequence[TaskFrame],
        *,
        expected_frame_reset_gen: Optional[int] = None,
        replaced_frame_ids: Sequence[str] = (),
        can_commit: Optional[Callable[[], bool]] = None,
    ) -> bool:
        with self._lock:
            if self._closed:
                return False
            if can_commit is not None and self._in_batch_tx:
                return False
            self._begin_tx_if_needed_locked()
            try:
                if expected_frame_reset_gen is not None:
                    fg_r = self._conn.execute("SELECT value FROM kv_meta WHERE key = 'frame_reset_gen'").fetchone()
                    cur_fg = int(fg_r[0]) if fg_r else 1
                    if cur_fg != int(expected_frame_reset_gen):
                        self._rollback_if_not_batched_locked()
                        return False
                if replaced_frame_ids:
                    self._conn.executemany(
                        "DELETE FROM task_frames WHERE frame_id = ?",
                        [(frame_id,) for frame_id in replaced_frame_ids],
                    )
                self._conn.executemany(
                    """
                    INSERT INTO task_frames (frame_id, status, paused_at, payload_json)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(frame_id) DO UPDATE SET
                        status=excluded.status,
                        paused_at=excluded.paused_at,
                        payload_json=excluded.payload_json
                    """,
                    (
                        (frame.frame_id, frame.status, float(frame.paused_at), json.dumps(frame.to_dict(), ensure_ascii=False))
                        for frame in frames
                    ),
                )
                if any(frame.status in ("DROPPED", "RESUMED", "COMPLETED") for frame in frames):
                    self._prune_terminal_task_frames_locked(max_keep=40)
                if can_commit is not None and not can_commit():
                    self._rollback_if_not_batched_locked()
                    return False
                self._commit_if_not_batched_locked()
                return True
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    def load_resumable_task_frames(self) -> list[TaskFrame]:
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute(
                """
                SELECT frame_id, payload_json FROM task_frames
                WHERE status IN ('SUSPENDED', 'AWAITING_CONFIRM', 'DORMANT')
                ORDER BY paused_at ASC
                """
            ).fetchall()
            out: list[TaskFrame] = []
            corrupt_ids: list[str] = []
            for r in rows:
                try:
                    raw = json.loads(r["payload_json"])
                    if not isinstance(raw, dict) or not str(raw.get("frame_id") or "").strip():
                        corrupt_ids.append(str(r["frame_id"]))
                        continue
                    out.append(TaskFrame.from_dict(raw))
                except Exception:
                    corrupt_ids.append(str(r["frame_id"]))
            if corrupt_ids:
                for cid in corrupt_ids:
                    self._conn.execute("DELETE FROM task_frames WHERE frame_id = ?", (cid,))
                self._commit_if_not_batched_locked()
        return out

    def delete_task_frame(self, frame_id: str) -> None:
        with self._lock:
            if self._closed:
                return
            self._conn.execute("DELETE FROM task_frames WHERE frame_id = ?", (frame_id,))
            self._commit_if_not_batched_locked()

    def clear_task_frames(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            self._begin_tx_if_needed_locked()
            try:
                self._conn.execute("DELETE FROM task_frames")
                fg_r = self._conn.execute("SELECT value FROM kv_meta WHERE key = 'frame_reset_gen'").fetchone()
                next_fg = (int(fg_r[0]) if fg_r else 1) + 1
                self._conn.execute(
                    "INSERT INTO kv_meta (key, value) VALUES ('frame_reset_gen', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (str(next_fg),),
                )
                self._commit_if_not_batched_locked()
                return next_fg
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    def upsert_room(
        self,
        name: str,
        x: float,
        y: float,
        yaw: float,
        source: str = "user_guided_in_situ",
        visual_summary: str = "",
        verified: bool = True,
        allow_overwrite_protected: bool = False,
        expected_mem_reset_gen: Optional[int] = None,
        can_commit: Optional[Callable[[], bool]] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> dict[str, Any]:
        if name in PROTECTED_ANCHOR_ROOMS and not allow_overwrite_protected and source == "user_guided_in_situ":
            existing = self.get_room(name)
            if existing:
                return {**existing, "protected_anchor_preserved": True}
        now = time.time()
        with self._lock:
            if self._closed:
                return {}
            self._begin_tx_if_needed_locked()
            release_session = None
            try:
                if expected_mem_reset_gen is not None and not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "aborted": "memory_generation_changed"}
                if can_commit is not None and not can_commit():
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "aborted": "request_cancelled"}
                if session_write_fence is not None:
                    release_session = session_write_fence()
                    if release_session is None:
                        self._rollback_if_not_batched_locked()
                        return {"ok": False, "aborted": "request_cancelled"}
                self._conn.execute(
                    """
                    INSERT INTO rooms (name, x, y, yaw, radius, source, visual_summary, verified, verified_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(name) DO UPDATE SET
                        x=excluded.x, y=excluded.y, yaw=excluded.yaw,
                        source=excluded.source,
                        visual_summary=CASE WHEN excluded.visual_summary != '' THEN excluded.visual_summary ELSE rooms.visual_summary END,
                        verified=excluded.verified,
                        verified_at=excluded.verified_at,
                        updated_at=excluded.updated_at
                    """,
                    (name, float(x), float(y), float(yaw), 1.6, source, visual_summary, 1 if verified else 0, now, now),
                )
                self._commit_if_not_batched_locked()
                row = self._conn.execute("SELECT * FROM rooms WHERE name = ?", (name,)).fetchone()
                return dict(row) if row else {}
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
            finally:
                if release_session is not None:
                    release_session()

    def delete_room(
        self, name: str, *, expected_mem_reset_gen: Optional[int] = None,
        can_commit: Optional[Callable[[], bool]] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> bool:
        if name in PROTECTED_ANCHOR_ROOMS:
            return False
        with self._lock:
            if self._closed:
                return False
            self._begin_tx_if_needed_locked()
            release_session = None
            try:
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return False
                if can_commit is not None and not can_commit():
                    self._rollback_if_not_batched_locked()
                    return False
                if session_write_fence is not None:
                    release_session = session_write_fence()
                    if release_session is None:
                        self._rollback_if_not_batched_locked()
                        return False
                self._add_tombstone_locked(make_room_tombstone_fingerprint(name), "room")
                cur = self._conn.execute("DELETE FROM rooms WHERE name = ?", (name,))
                self._conn.execute("DELETE FROM device_bindings WHERE room_name = ?", (name,))
                room_value = json.dumps(name, ensure_ascii=False)
                self._conn.execute(
                    "DELETE FROM scene_memory WHERE room_name = ? OR "
                    "(SUBSTR(mem_key, -LENGTH(':default_location')) = ':default_location' AND mem_value = ?)",
                    (name, room_value),
                )
                self._conn.execute(
                    "DELETE FROM scene_preferences WHERE room_name = ? OR "
                    "(pref_key = 'default_location' AND pref_value_json = ?)",
                    (name, room_value),
                )
                self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return cur.rowcount > 0
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
            finally:
                if release_session is not None:
                    release_session()

    def delete_device_binding(
        self, did: str, *, expected_mem_reset_gen: Optional[int] = None,
        can_commit: Optional[Callable[[], bool]] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> bool:
        with self._lock:
            if self._closed:
                return False
            self._begin_tx_if_needed_locked()
            release_session = None
            try:
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return False
                if can_commit is not None and not can_commit():
                    self._rollback_if_not_batched_locked()
                    return False
                if session_write_fence is not None:
                    release_session = session_write_fence()
                    if release_session is None:
                        self._rollback_if_not_batched_locked()
                        return False
                cur = self._conn.execute("DELETE FROM device_bindings WHERE did = ?", (did,))
                self._commit_if_not_batched_locked()
                return cur.rowcount > 0
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
            finally:
                if release_session is not None:
                    release_session()

    def get_room(self, name: str) -> Optional[dict[str, Any]]:
        with self._lock:
            if self._closed:
                return None
            row = self._conn.execute("SELECT * FROM rooms WHERE name = ?", (name,)).fetchone()
            return dict(row) if row else None

    def list_rooms(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute("SELECT * FROM rooms ORDER BY updated_at ASC").fetchall()
            return [dict(r) for r in rows]

    def infer_known_room_at(self, x: float, y: float) -> str:
        best_name = "未知区域"
        best_dist = float("inf")
        with self._lock:
            if self._closed:
                return best_name
            rows = self._conn.execute("SELECT name, x, y, radius FROM rooms").fetchall()
        for r in rows:
            d = ((x - float(r["x"])) ** 2 + (y - float(r["y"])) ** 2) ** 0.5
            rad = max(1.6, float(r["radius"] or 1.6))
            if d <= rad and d < best_dist:
                best_dist = d
                best_name = str(r["name"])
        return best_name

    def find_devices_for_room(self, room_name: str, device_type: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock:
            if self._closed:
                return []
            if device_type:
                rows = self._conn.execute(
                    "SELECT * FROM device_bindings WHERE room_name = ? AND device_type = ? ORDER BY verified_by_vision DESC",
                    (room_name, device_type),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM device_bindings WHERE room_name = ? ORDER BY verified_by_vision DESC",
                    (room_name,),
                ).fetchall()
            return [dict(r) for r in rows]

    def upsert_device_binding(
        self,
        did: str,
        display_name: str,
        room_name: Optional[str],
        device_type: str,
        reversible: bool = True,
        risk_level: str = "low",
        verified_by_vision: bool = False,
        source: str = "visual_probe_verified",
        expected_mem_reset_gen: Optional[int] = None,
        *,
        can_commit: Optional[Callable[[], bool]] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            if self._closed:
                return {}
            owns_transaction = not self._in_batch_tx and not self._conn.in_transaction
            if session_write_fence is not None and not owns_transaction:
                # The session ticket must cover the enclosing SQLite commit.
                return {}
            if owns_transaction:
                self._begin_tx_if_needed_locked()
            release_session = None
            try:
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    return {}
                if can_commit is not None and not can_commit():
                    return {}
                if session_write_fence is not None:
                    release_session = session_write_fence()
                    if release_session is None:
                        return {}
                self._conn.execute(
                    """
                    INSERT INTO device_bindings
                        (did, display_name, room_name, device_type, reversible, risk_level, verified_by_vision, source, verified_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(did) DO UPDATE SET
                        display_name=excluded.display_name,
                        room_name=excluded.room_name,
                        verified_by_vision=excluded.verified_by_vision,
                        source=excluded.source,
                        verified_at=excluded.verified_at
                    """,
                    (did, display_name, room_name, device_type, int(bool(reversible)), risk_level, int(bool(verified_by_vision)), source, now),
                )
                if owns_transaction:
                    self._conn.commit()
                row = self._conn.execute("SELECT * FROM device_bindings WHERE did = ?", (did,)).fetchone()
                return dict(row) if row else {}
            finally:
                try:
                    if owns_transaction and self._conn.in_transaction:
                        self._conn.rollback()
                finally:
                    if release_session is not None:
                        release_session()

    def get_device_binding(self, did: str) -> Optional[dict[str, Any]]:
        with self._lock:
            if self._closed:
                return None
            row = self._conn.execute("SELECT * FROM device_bindings WHERE did = ?", (did,)).fetchone()
            return dict(row) if row else None

    def list_device_bindings(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute("SELECT * FROM device_bindings ORDER BY verified_at DESC").fetchall()
            return [dict(r) for r in rows]

    # --- On-Demand Natural Person Memory (Multi-Centroid Face Re-ID Persistence) ---

    def _parse_centroids(self, raw_json: str) -> list[list[float]]:
        try:
            data = json.loads(raw_json or "[]")
            if not isinstance(data, list):
                return []
            out: list[list[float]] = []
            for item in data:
                if isinstance(item, list) and len(item) >= 8:
                    nv = _l2_normalize_vec(item)
                    if nv:
                        out.append(nv)
            return out
        except Exception:
            return []

    @staticmethod
    def _merge_centroids(
        centroids: list[list[float]],
        nv: list[float],
        *,
        max_centroids: int = 5,
        merge_cos: float = 0.82,
        ema_alpha: float = 0.25,
    ) -> list[list[float]]:
        if not nv:
            return list(centroids)
        out = [list(c) for c in centroids]
        best_idx, best_sim = -1, -1.0
        for idx, c in enumerate(out):
            sim = _cosine_vec(nv, c)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        if best_idx >= 0 and best_sim >= merge_cos:
            merged = [
                (1.0 - ema_alpha) * float(out[best_idx][i]) + ema_alpha * float(nv[i])
                for i in range(len(nv))
            ]
            out[best_idx] = _l2_normalize_vec(merged) or nv
        elif len(out) < max(1, int(max_centroids)):
            out.append(nv)
        else:
            out = out[1:] + [nv]
        return out

    @staticmethod
    def _update_acoustic_stats(
        row: Any,
        *,
        f0_hz: Optional[float] = None,
        frontal_hf_ratio: Optional[float] = None,
        frontal_rms_dbfs: Optional[float] = None,
    ) -> tuple[float, float, float, float, int]:
        f0_mean = float(row["f0_mean_hz"] or 0.0) if row is not None else 0.0
        f0_var = float(row["f0_var_hz2"] or 0.0) if row is not None else 0.0
        hf_base = float(row["hf_ratio_frontal"] or 0.0) if row is not None else 0.0
        rms_base = float(row["rms_frontal_dbfs"] or 0.0) if row is not None else 0.0
        n_ac = int(row["acoustic_samples"] or 0) if row is not None else 0

        if f0_hz is not None and 55.0 <= float(f0_hz) <= 480.0:
            f0_v = float(f0_hz)
            if f0_mean <= 0.0:
                f0_mean = f0_v
                f0_var = 225.0  # initial ~15 Hz std
            else:
                alpha = 0.22
                diff = f0_v - f0_mean
                f0_mean = (1.0 - alpha) * f0_mean + alpha * f0_v
                f0_var = max(64.0, min(2500.0, (1.0 - alpha) * f0_var + alpha * (diff * diff)))

        if frontal_hf_ratio is not None and 0.0 < float(frontal_hf_ratio) < 1.0:
            hf_v = float(frontal_hf_ratio)
            if hf_base <= 0.0 or n_ac == 0:
                hf_base = hf_v
            else:
                hf_base = 0.78 * hf_base + 0.22 * hf_v
            n_ac += 1
            if frontal_rms_dbfs is not None and -60.0 <= float(frontal_rms_dbfs) <= 0.0:
                rms_v = float(frontal_rms_dbfs)
                rms_base = rms_v if rms_base == 0.0 else (0.78 * rms_base + 0.22 * rms_v)

        return (round(f0_mean, 2), round(f0_var, 2), round(hf_base, 5), round(rms_base, 2), n_ac)

    def _resolve_owned_person_ids_locked(self, principal_id: str) -> set[str]:
        cpid = str(principal_id or "").strip()
        if not cpid:
            return set()
        rows = self._conn.execute(
            "SELECT person_id FROM person_memory WHERE person_id = ? OR owner_principal_id = ?",
            (cpid, cpid),
        ).fetchall()
        out = {str(r["person_id"]) for r in rows if r["person_id"]}
        out.add(cpid)
        return out

    def resolve_owned_person_ids(self, principal_id: str) -> set[str]:
        cpid = str(principal_id or "").strip()
        if not cpid:
            return set()
        with self._lock:
            if self._closed:
                return {cpid}
            return self._resolve_owned_person_ids_locked(cpid)

    def upsert_person(
        self,
        display_name: str,
        embedding: Optional[Sequence[float]] = None,
        *,
        voice_embedding: Optional[Sequence[float]] = None,
        f0_hz: Optional[float] = None,
        frontal_hf_ratio: Optional[float] = None,
        frontal_rms_dbfs: Optional[float] = None,
        person_id: Optional[str] = None,
        aliases: Optional[list[str]] = None,
        max_centroids: int = 5,
        merge_cos: float = 0.82,
        ema_alpha: float = 0.25,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_mem_reset_gen: Optional[int] = None,
        expected_person_forget_gen: Optional[int] = None,
        authorization_check: Optional[Callable[[], bool]] = None,
        session_fence_check: Optional[Callable[[], bool]] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> dict[str, Any]:
        name = str(display_name or "").strip()
        nv = _l2_normalize_vec(embedding) if embedding is not None else []
        vv = _l2_normalize_vec(voice_embedding) if voice_embedding is not None else []
        if not name or (not nv and not vv):
            return {}
        role_l = str(caller_role or "admin").strip().lower()
        cpid = str(caller_principal_id or "").strip()
        now = time.time()
        with self._lock:
            if self._closed:
                return {}
            self._begin_tx_if_needed_locked()
            release_session = None
            try:
                if authorization_check is not None and not authorization_check():
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "aborted": "authentication_expired"}
                if expected_person_forget_gen is not None and self._person_forget_state != (expected_person_forget_gen, 0):
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "aborted": "person_forgotten_during_enrollment"}
                if session_write_fence is not None:
                    release_session = session_write_fence()
                if (session_write_fence is not None and release_session is None) or (
                    session_fence_check is not None and not session_fence_check()
                ):
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "aborted": "session_reset_during_bind", "stale_session": True}
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "aborted": "memory_generation_changed"}
                row = None
                if person_id:
                    row = self._conn.execute("SELECT * FROM person_memory WHERE person_id = ?", (str(person_id),)).fetchone()
                if row is None and nv:
                    best_row = None
                    best_face_sim = 0.78
                    for cand in self._conn.execute("SELECT * FROM person_memory").fetchall():
                        c_cents = self._parse_centroids(str(cand["embeddings_json"]))
                        if not c_cents:
                            continue
                        c_sim = max(_cosine_vec(nv, c) for c in c_cents)
                        if c_sim >= best_face_sim:
                            best_face_sim = c_sim
                            best_row = cand
                    if best_row is not None:
                        row = best_row
                if row is None:
                    name_row = self._conn.execute(
                        "SELECT * FROM person_memory WHERE LOWER(display_name) = LOWER(?)",
                        (name,),
                    ).fetchone()
                    if name_row is not None:
                        n_cents = self._parse_centroids(str(name_row["embeddings_json"]))
                        if nv and n_cents:
                            n_sim = max(_cosine_vec(nv, c) for c in n_cents)
                            if n_sim < 0.45:
                                self._rollback_if_not_batched_locked()
                                return {
                                    "ok": False,
                                    "error": f"同名人物「{name}」已绑定其他面部特征，请区分姓名或使用本人账号更新",
                                    "name_collision": True,
                                    "conflict_person_id": str(name_row["person_id"]),
                                }
                        row = name_row

                if row is not None:
                    pid = str(row["person_id"])
                    row_owner = str(row["owner_principal_id"] or "") if "owner_principal_id" in row.keys() else ""
                    if role_l != "admin":
                        if (not cpid) or (pid != cpid and row_owner != cpid):
                            self._rollback_if_not_batched_locked()
                            return {}
                    centroids = self._parse_centroids(str(row["embeddings_json"]))
                    if nv:
                        centroids = self._merge_centroids(
                            centroids, nv, max_centroids=max_centroids, merge_cos=merge_cos, ema_alpha=ema_alpha
                        )
                    v_centroids = self._parse_centroids(str(row["voice_embeddings_json"] or "[]"))
                    if vv:
                        v_centroids = self._merge_centroids(
                            v_centroids, vv, max_centroids=max_centroids, merge_cos=0.80, ema_alpha=0.22
                        )
                    f0_mean, f0_var, hf_base, rms_base, n_ac = self._update_acoustic_stats(
                        row, f0_hz=f0_hz, frontal_hf_ratio=frontal_hf_ratio, frontal_rms_dbfs=frontal_rms_dbfs
                    )

                    try:
                        cur_aliases = json.loads(str(row["aliases_json"] or "[]"))
                        if not isinstance(cur_aliases, list):
                            cur_aliases = []
                    except Exception:
                        cur_aliases = []
                    old_name = str(row["display_name"] or "").strip()
                    if old_name and old_name != name and old_name not in cur_aliases:
                        cur_aliases.append(old_name)
                    for al in (aliases or []):
                        al_s = str(al or "").strip()
                        if al_s and al_s != name and al_s not in cur_aliases:
                            cur_aliases.append(al_s)

                    seen_count = int(row["seen_count"] or 1) + 1
                    self._conn.execute(
                        """
                        UPDATE person_memory
                        SET display_name = ?, embeddings_json = ?, voice_embeddings_json = ?,
                            f0_mean_hz = ?, f0_var_hz2 = ?, hf_ratio_frontal = ?, rms_frontal_dbfs = ?,
                            acoustic_samples = ?, aliases_json = ?, last_seen_at = ?, seen_count = ?
                        WHERE person_id = ?
                        """,
                        (
                            name,
                            json.dumps(centroids, ensure_ascii=False),
                            json.dumps(v_centroids, ensure_ascii=False),
                            f0_mean,
                            f0_var,
                            hf_base,
                            rms_base,
                            n_ac,
                            json.dumps(cur_aliases[-8:], ensure_ascii=False),
                            now,
                            seen_count,
                            pid,
                        ),
                    )
                    self._bump_generation_locked()
                    self._commit_if_not_batched_locked()
                    return {
                        "person_id": pid,
                        "owner_principal_id": (row_owner or cpid) if role_l != "admin" else row_owner,
                        "display_name": name,
                        "aliases": cur_aliases[-8:],
                        "centroid_count": len(centroids),
                        "voice_centroid_count": len(v_centroids),
                        "f0_mean_hz": f0_mean,
                        "hf_ratio_frontal": hf_base,
                        "acoustic_samples": n_ac,
                        "created_at": float(row["created_at"]),
                        "last_seen_at": now,
                        "seen_count": seen_count,
                        "updated": True,
                    }

                pid = str(person_id or f"per_{uuid.uuid4().hex[:8]}")
                al_clean = [str(a).strip() for a in (aliases or []) if str(a or "").strip() and str(a).strip() != name]
                f0_mean, f0_var, hf_base, rms_base, n_ac = self._update_acoustic_stats(
                    None, f0_hz=f0_hz, frontal_hf_ratio=frontal_hf_ratio, frontal_rms_dbfs=frontal_rms_dbfs
                )
                self._conn.execute(
                    """
                    INSERT INTO person_memory
                        (person_id, display_name, embeddings_json, voice_embeddings_json,
                         f0_mean_hz, f0_var_hz2, hf_ratio_frontal, rms_frontal_dbfs, acoustic_samples,
                         aliases_json, created_at, last_seen_at, seen_count, owner_principal_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        pid,
                        name,
                        json.dumps([nv] if nv else [], ensure_ascii=False),
                        json.dumps([vv] if vv else [], ensure_ascii=False),
                        f0_mean,
                        f0_var,
                        hf_base,
                        rms_base,
                        n_ac,
                        json.dumps(al_clean[-8:], ensure_ascii=False),
                        now,
                        now,
                        cpid if role_l != "admin" else "",
                    ),
                )
                self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return {
                    "person_id": pid,
                    "display_name": name,
                    "aliases": al_clean[-8:],
                    "centroid_count": 1 if nv else 0,
                    "voice_centroid_count": 1 if vv else 0,
                    "f0_mean_hz": f0_mean,
                    "hf_ratio_frontal": hf_base,
                    "acoustic_samples": n_ac,
                    "created_at": now,
                    "last_seen_at": now,
                    "seen_count": 1,
                    "updated": False,
                }
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
            finally:
                if release_session is not None:
                    release_session()

    def update_person_voiceprint(
        self,
        person_id: str,
        voice_embedding: Optional[Sequence[float]] = None,
        *,
        f0_hz: Optional[float] = None,
        frontal_hf_ratio: Optional[float] = None,
        frontal_rms_dbfs: Optional[float] = None,
        max_centroids: int = 5,
        merge_cos: float = 0.80,
        ema_alpha: float = 0.22,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_mem_reset_gen: Optional[int] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> bool:
        """Silent visual-supervised voiceprint & personal frontal-acoustic baseline update."""
        vv = _l2_normalize_vec(voice_embedding) if voice_embedding is not None else []
        role_l = str(caller_role or "admin").strip().lower()
        cpid = str(caller_principal_id or "").strip()
        now = time.time()
        with self._lock:
            if self._closed:
                return False
            self._begin_tx_if_needed_locked()
            release_session = None
            try:
                if session_write_fence is not None:
                    release_session = session_write_fence()
                    if release_session is None:
                        self._rollback_if_not_batched_locked()
                        return False
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return False
                row = self._conn.execute("SELECT * FROM person_memory WHERE person_id = ?", (str(person_id),)).fetchone()
                if row is None:
                    self._rollback_if_not_batched_locked()
                    return False
                if role_l != "admin":
                    owned = self._resolve_owned_person_ids_locked(cpid) if cpid else set()
                    if str(person_id) not in owned:
                        self._rollback_if_not_batched_locked()
                        return False
                v_centroids = self._parse_centroids(str(row["voice_embeddings_json"] or "[]"))
                if vv:
                    v_centroids = self._merge_centroids(
                        v_centroids, vv, max_centroids=max_centroids, merge_cos=merge_cos, ema_alpha=ema_alpha
                    )
                f0_mean, f0_var, hf_base, rms_base, n_ac = self._update_acoustic_stats(
                    row, f0_hz=f0_hz, frontal_hf_ratio=frontal_hf_ratio, frontal_rms_dbfs=frontal_rms_dbfs
                )
                self._conn.execute(
                    """
                    UPDATE person_memory
                    SET voice_embeddings_json = ?, f0_mean_hz = ?, f0_var_hz2 = ?,
                        hf_ratio_frontal = ?, rms_frontal_dbfs = ?, acoustic_samples = ?, last_seen_at = ?
                    WHERE person_id = ?
                    """,
                    (
                        json.dumps(v_centroids, ensure_ascii=False),
                        f0_mean,
                        f0_var,
                        hf_base,
                        rms_base,
                        n_ac,
                        now,
                        str(person_id),
                    ),
                )
                self._commit_if_not_batched_locked()
                return True
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
            finally:
                if release_session is not None:
                    release_session()

    def get_person_acoustic_profile(self, person_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            if self._closed:
                return None
            row = self._conn.execute("SELECT * FROM person_memory WHERE person_id = ?", (str(person_id),)).fetchone()
            if row is None:
                return None
            v_centroids = self._parse_centroids(str(row["voice_embeddings_json"] or "[]"))
            return {
                "person_id": str(row["person_id"]),
                "display_name": str(row["display_name"]),
                "voice_centroid_count": len(v_centroids),
                "f0_mean_hz": float(row["f0_mean_hz"] or 0.0),
                "f0_var_hz2": float(row["f0_var_hz2"] or 0.0),
                "hf_ratio_frontal": float(row["hf_ratio_frontal"] or 0.0),
                "rms_frontal_dbfs": float(row["rms_frontal_dbfs"] or 0.0),
                "acoustic_samples": int(row["acoustic_samples"] or 0),
            }

    def score_voice_candidates(
        self,
        voice_embedding: Optional[Sequence[float]],
        *,
        f0_hz: Optional[float] = None,
        candidate_person_ids: Optional[Sequence[str]] = None,
        dur_s: float = 1.5,
    ) -> list[dict[str, Any]]:
        """Score voiceprint (+ F0 pitch compatibility) across open-set or closed-set candidate persons."""
        vv = _l2_normalize_vec(voice_embedding) if voice_embedding is not None else []
        cand_set = {str(x) for x in candidate_person_ids if str(x)} if candidate_person_ids is not None else None
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute("SELECT * FROM person_memory").fetchall()

        # Short utterances lean slightly more on F0 compatibility (0.3s F0 is rock-solid for gender/age!)
        f0_weight = 0.22 if float(dur_s) < 1.2 else 0.12
        results: list[dict[str, Any]] = []
        for r in rows:
            pid = str(r["person_id"])
            if cand_set is not None and pid not in cand_set:
                continue
            v_centroids = self._parse_centroids(str(r["voice_embeddings_json"] or "[]"))
            voice_sim = max((_cosine_vec(vv, c) for c in v_centroids), default=None) if (vv and v_centroids) else None
            p_f0 = float(r["f0_mean_hz"] or 0.0)
            p_var = max(144.0, float(r["f0_var_hz2"] or 225.0))
            f0_compat: Optional[float] = None
            if f0_hz is not None and 55.0 <= float(f0_hz) <= 480.0 and p_f0 > 0.0:
                z2 = ((float(f0_hz) - p_f0) ** 2) / (2.0 * max(p_var, 400.0))
                # Maps match -> +1.0, strong pitch mismatch (>3 sigma) -> ~-0.6
                f0_compat = round(2.0 * math.exp(-min(z2, 8.0)) - 1.0, 4)

            if voice_sim is None and f0_compat is None:
                continue
            if voice_sim is not None and f0_compat is not None:
                combined = (1.0 - f0_weight) * float(voice_sim) + f0_weight * float(f0_compat)
            elif voice_sim is not None:
                combined = float(voice_sim)
            else:
                # F0-only fallback (capped modestly so it helps disambiguate closed-set without claiming open-set identity)
                combined = 0.35 * float(f0_compat)

            results.append(
                {
                    "person_id": pid,
                    "display_name": str(r["display_name"]),
                    "voice_sim": round(float(voice_sim), 4) if voice_sim is not None else None,
                    "f0_compat": f0_compat,
                    "combined_score": round(float(combined), 4),
                    "hf_ratio_frontal": float(r["hf_ratio_frontal"] or 0.0),
                    "rms_frontal_dbfs": float(r["rms_frontal_dbfs"] or 0.0),
                    "acoustic_samples": int(r["acoustic_samples"] or 0),
                }
            )
        results.sort(key=lambda x: x["combined_score"], reverse=True)
        return results

    def match_person_by_voice(
        self,
        voice_embedding: Optional[Sequence[float]],
        *,
        f0_hz: Optional[float] = None,
        candidate_person_ids: Optional[Sequence[str]] = None,
        threshold: float = 0.45,
        margin: float = 0.05,
        dur_s: float = 1.5,
    ) -> tuple[Optional[dict[str, Any]], float, list[dict[str, Any]]]:
        """Match speaker by CAM++ voiceprint (+ F0 pitch). Supports both open-set and in-view closed-set."""
        scored = self.score_voice_candidates(
            voice_embedding, f0_hz=f0_hz, candidate_person_ids=candidate_person_ids, dur_s=dur_s
        )
        if not scored:
            return None, -1.0, []
        top = scored[0]
        # Closed-set with clear margin allows slightly softer threshold on short utterances
        eff_thr = float(threshold) - (0.06 if (candidate_person_ids is not None and len(scored) >= 2) else 0.0)
        if top["combined_score"] < eff_thr:
            return None, top["combined_score"], scored
        if len(scored) >= 2 and (top["combined_score"] - scored[1]["combined_score"]) < float(margin):
            return None, top["combined_score"], scored
        return top, top["combined_score"], scored

    def match_person(
        self,
        embedding: Sequence[float],
        *,
        threshold: float = 0.45,
        margin: float = 0.04,
        candidate_person_ids: Optional[Sequence[str]] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
    ) -> tuple[Optional[dict[str, Any]], float]:
        nv = _l2_normalize_vec(embedding)
        if not nv:
            return None, -1.0
        cand_set: Optional[set[str]] = set(str(x) for x in candidate_person_ids) if candidate_person_ids is not None else None
        if str(caller_role or "admin").strip().lower() != "admin":
            owned = set(self.resolve_owned_person_ids(caller_principal_id) or ())
            if not owned:
                return None, -1.0
            cand_set = owned if cand_set is None else (cand_set & owned)
            if not cand_set:
                return None, -1.0
        with self._lock:
            if self._closed:
                return None, -1.0
            if cand_set is not None:
                ph = ",".join("?" for _ in cand_set)
                rows = self._conn.execute(f"SELECT * FROM person_memory WHERE person_id IN ({ph})", tuple(sorted(cand_set))).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM person_memory").fetchall()

        scored: list[tuple[float, dict[str, Any]]] = []
        for r in rows:
            centroids = self._parse_centroids(str(r["embeddings_json"]))
            if not centroids:
                continue
            best_sim = max(_cosine_vec(nv, c) for c in centroids)
            scored.append(
                (
                    best_sim,
                    {
                        "person_id": str(r["person_id"]),
                        "display_name": str(r["display_name"]),
                        "centroid_count": len(centroids),
                        "last_seen_at": float(r["last_seen_at"]),
                        "seen_count": int(r["seen_count"] or 1),
                    },
                )
            )
        if not scored:
            return None, -1.0
        scored.sort(key=lambda x: x[0], reverse=True)
        top_sim, top_person = scored[0]
        if top_sim < float(threshold):
            return None, round(float(top_sim), 4)
        if len(scored) >= 2 and scored[1][0] >= float(threshold) and (top_sim - scored[1][0]) < float(margin):
            # Too ambiguous between two registered people
            return None, round(float(top_sim), 4)
        return top_person, round(float(top_sim), 4)

    def record_person_sighting(
        self,
        person_id: str,
        *,
        new_embedding: Optional[Sequence[float]] = None,
        refresh_threshold: float = 0.50,
        max_centroids: int = 5,
    ) -> bool:
        now = time.time()
        nv = _l2_normalize_vec(new_embedding) if new_embedding is not None else []
        with self._lock:
            if self._closed:
                return False
            row = self._conn.execute("SELECT * FROM person_memory WHERE person_id = ?", (str(person_id),)).fetchone()
            if row is None:
                return False
            centroids = self._parse_centroids(str(row["embeddings_json"]))
            if nv and centroids:
                sims = [_cosine_vec(nv, c) for c in centroids]
                best_idx = max(range(len(sims)), key=lambda i: sims[i])
                best_sim = sims[best_idx]
                if best_sim >= 0.85:
                    merged = [
                        0.85 * float(centroids[best_idx][i]) + 0.15 * float(nv[i])
                        for i in range(len(nv))
                    ]
                    centroids[best_idx] = _l2_normalize_vec(merged) or centroids[best_idx]
                elif best_sim >= float(refresh_threshold):
                    if len(centroids) < max(1, int(max_centroids)):
                        centroids.append(nv)
                    else:
                        centroids = centroids[1:] + [nv]
            self._conn.execute(
                """
                UPDATE person_memory
                SET embeddings_json = ?, last_seen_at = ?, seen_count = seen_count + 1
                WHERE person_id = ?
                """,
                (json.dumps(centroids, ensure_ascii=False), now, str(person_id)),
            )
            self._commit_if_not_batched_locked()
            return True

    def set_person_forget_listener(self, listener: Callable[[tuple[str, ...]], None]) -> None:
        with self._lock:
            self._person_forget_listener = listener

    def get_person_forget_state(self) -> tuple[int, int]:
        return self._person_forget_state

    def _begin_person_forget_notification_locked(self) -> Optional[Callable[[tuple[str, ...]], None]]:
        listener = self._person_forget_listener
        forget_gen, pending = self._person_forget_state
        self._person_forget_state = (forget_gen + 1, pending + int(listener is not None))
        return listener

    def _notify_forgotten_persons(
        self, listener: Optional[Callable[[tuple[str, ...]], None]], person_ids: tuple[str, ...],
    ) -> None:
        # Tracker reads can enter SQLite. Notify only after releasing the database lock.
        if listener is not None:
            try:
                listener(person_ids)
            finally:
                with self._lock:
                    forget_gen, pending = self._person_forget_state
                    self._person_forget_state = (forget_gen, pending - 1)

    def forget_person(
        self,
        name_or_id: str,
        *,
        person_id_only: bool = False,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_mem_reset_gen: Optional[int] = None,
        authorization_check: Optional[Callable[[], bool]] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> bool:
        key = str(name_or_id or "").strip()
        if not key:
            return False
        predicate = "person_id = ?" if person_id_only else "person_id = ? OR LOWER(display_name) = LOWER(?)"
        params = (key,) if person_id_only else (key, key)
        role_l = str(caller_role or "admin").strip().lower()
        cpid = str(caller_principal_id or "").strip()
        with self._lock:
            if self._closed:
                return False
            self._begin_tx_if_needed_locked()
            release_session = None
            try:
                if authorization_check is not None and not authorization_check():
                    self._rollback_if_not_batched_locked()
                    return False
                if session_write_fence is not None:
                    release_session = session_write_fence()
                    if release_session is None:
                        self._rollback_if_not_batched_locked()
                        return False
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return False
                rows = self._conn.execute(
                    f"SELECT person_id, display_name, aliases_json FROM person_memory WHERE {predicate}",
                    params,
                ).fetchall()
                if not rows:
                    self._rollback_if_not_batched_locked()
                    return False
                if role_l != "admin":
                    owned = self._resolve_owned_person_ids_locked(cpid)
                    if (not cpid) or any(str(r["person_id"]) not in owned for r in rows):
                        self._rollback_if_not_batched_locked()
                        return False
                person_ids = tuple(str(row["person_id"]) for row in rows)
                deleted_at = time.time()
                # Queue entries can refer to a profile by its current or former display name.
                name_fingerprints = set()
                for row in rows:
                    names = [row["display_name"]]
                    try:
                        aliases = json.loads(row["aliases_json"] or "[]")
                    except (TypeError, ValueError):
                        aliases = []
                    if isinstance(aliases, list):
                        names.extend(aliases)
                    name_fingerprints.update(
                        make_person_name_tombstone_fingerprint(name)
                        for name in names if isinstance(name, str) and name.strip()
                    )
                for person_id in person_ids:
                    self._add_tombstone_locked(
                        make_tombstone_fingerprint("person", person_id), "person", deleted_at=deleted_at,
                    )
                for fingerprint in sorted(name_fingerprints):
                    self._add_tombstone_locked(fingerprint, "person_name", deleted_at=deleted_at)
                cur = self._conn.execute(f"DELETE FROM person_memory WHERE {predicate}", params)
                if cur.rowcount > 0:
                    self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                if cur.rowcount <= 0:
                    return False
                if self._pending_person_forget_ids is not None:
                    self._pending_person_forget_ids.extend(person_ids)
                    return True
                listener = self._begin_person_forget_notification_locked()
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
            finally:
                if release_session is not None:
                    release_session()
        self._notify_forgotten_persons(listener, person_ids)
        return True

    def clear_persons(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            self._begin_tx_if_needed_locked()
            try:
                cur = self._conn.execute("DELETE FROM person_memory")
                if (cur.rowcount or 0) > 0:
                    self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return int(cur.rowcount or 0)
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    def list_persons(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute(
                "SELECT person_id, display_name, embeddings_json, voice_embeddings_json, "
                "f0_mean_hz, hf_ratio_frontal, rms_frontal_dbfs, acoustic_samples, "
                "aliases_json, created_at, last_seen_at, seen_count, COALESCE(owner_principal_id, '') AS owner_principal_id "
                "FROM person_memory ORDER BY last_seen_at DESC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            centroids = self._parse_centroids(str(r["embeddings_json"]))
            v_centroids = self._parse_centroids(str(r["voice_embeddings_json"] or "[]"))
            try:
                aliases = json.loads(str(r["aliases_json"] or "[]"))
            except Exception:
                aliases = []
            out.append(
                {
                    "person_id": str(r["person_id"]),
                    "owner_principal_id": str(r["owner_principal_id"] or ""),
                    "display_name": str(r["display_name"]),
                    "aliases": aliases if isinstance(aliases, list) else [],
                    "centroid_count": len(centroids),
                    "voice_centroid_count": len(v_centroids),
                    "f0_mean_hz": float(r["f0_mean_hz"] or 0.0),
                    "hf_ratio_frontal": float(r["hf_ratio_frontal"] or 0.0),
                    "rms_frontal_dbfs": float(r["rms_frontal_dbfs"] or 0.0),
                    "acoustic_samples": int(r["acoustic_samples"] or 0),
                    "created_at": float(r["created_at"]),
                    "last_seen_at": float(r["last_seen_at"]),
                    "seen_count": int(r["seen_count"] or 1),
                }
            )
        return out

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                return {"rooms": [], "device_bindings": [], "persons": []}
            rooms = self._conn.execute("SELECT * FROM rooms ORDER BY updated_at ASC").fetchall()
            devs = self._conn.execute("SELECT * FROM device_bindings ORDER BY verified_at DESC").fetchall()
        return {
            "rooms": [dict(r) for r in rooms],
            "device_bindings": [dict(r) for r in devs],
            "persons": self.list_persons(),
            "v9_memory": self.v9_memory_summary(),
        }


def scope_private_actuator_fields(
    hardware: dict[str, Any],
    caller_role: str,
    owns_principal: Callable[[str], bool],
) -> dict[str, Any]:
    actuators = hardware.get("actuators")
    if not isinstance(actuators, dict):
        return hardware
    visible = dict(actuators)
    for key in ("media_title", "presentation_title"):
        owner = str(visible.pop(f"_{key}_owner", "") or "")
        if caller_role.strip().lower() != "admin" and not (owner and owns_principal(owner)):
            visible.pop(key, None)
    return {**hardware, "actuators": visible}


class HardwareStateBlackboard:
    """First-class live hardware telemetry blackboard (~2-5Hz refresh + event history)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snapshot: HardwareSnapshot = HardwareSnapshot(ts=0.0)
        self._events: list[dict[str, Any]] = []

    def update_snapshot(self, snap: HardwareSnapshot, *, force: bool = False) -> bool:
        with self._lock:
            cur_ts = float(getattr(self._snapshot, "ts", 0.0) or 0.0)
            new_ts = float(getattr(snap, "ts", 0.0) or 0.0)
            if not force and cur_ts > 0.0 and new_ts > 0.0 and new_ts <= cur_ts:
                return False
            self._snapshot = snap
            return True

    def record_event(self, ev: HardwareEvent) -> None:
        with self._lock:
            self._events.append(ev.to_dict())
            if len(self._events) > 80:
                self._events = self._events[-80:]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot.to_dict()

    def recent_events(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events[-limit:])

    def format_compact_header(self) -> str:
        """~55-token 2-line hardware status header injected into Gate, Planner, and Omni prompts."""
        s = self.snapshot()
        pwr = s.get("power") or {}
        mob = s.get("mobility") or {}
        act = s.get("actuators") or {}
        sens = s.get("sensors_and_compute") or {}
        rt = s.get("runtime") or {}
        pose = mob.get("pose") or {}

        flags: list[str] = []
        if mob.get("wheels_inhibited"):
            flags.append("底轮锁止")
        if mob.get("nav_stack_state") in ("SAFE_STOP", "FAULT"):
            flags.append(f"急停({mob.get('last_fault_code') or '保护'})")
        if pwr.get("low_battery_warn"):
            flags.append("低电")
        if sens.get("front_cam_ok") is False:
            flags.append("前摄离线")
        if sens.get("lidar_ok") is False:
            flags.append("雷达离线")
        if float(sens.get("npu_main_temp_c", 50.0)) >= 85.0:
            flags.append(f"NPU过热{sens.get('npu_main_temp_c')}℃")

        line1 = (
            f"硬件状态: 电量={pwr.get('battery_pct', 0):.0f}%({'充电中' if pwr.get('charging') else '未充电'}), "
            f"底盘={mob.get('nav_stack_state', 'NAVIGATION')}/{mob.get('motion_mode', 'IDLE')}, "
            f"锁轮={'是' if mob.get('wheels_inhibited') else '否'}, "
            f"位置={pose.get('known_room', '未知')}({pose.get('x', 0)},{pose.get('y', 0)})"
        )
        line2 = (
            f"执行与传感: 头={act.get('head_pitch_deg', 0)}°(gate={'开' if act.get('sensor_gate_enabled') else '关'}), "
            f"投影={act.get('projector_power', 'off')}/{act.get('media_state', 'stopped')}, "
            f"NPU={sens.get('npu_main_temp_c', 50)}℃, 磁盘余={sens.get('disk_free_gb', 0)}GB, "
            f"租约={rt.get('active_leases', [])}, 告警={flags or '无'}"
        )
        return f"{line1}\n{line2}"

    def format_detailed_facts(self, domains: str = "all", *, hw_override: Optional[dict[str, Any]] = None) -> str:
        """Exact measured hardware facts for zero-hallucination fast Q&A."""
        s = dict(hw_override) if isinstance(hw_override, dict) else self.snapshot()
        pwr = s.get("power") or {}
        mob = s.get("mobility") or {}
        act = s.get("actuators") or {}
        sens = s.get("sensors_and_compute") or {}
        conn = s.get("connectivity") or {}
        rt = s.get("runtime") or {}
        pose = mob.get("pose") or {}

        d = (domains or "all").lower()
        parts: list[str] = []
        if d in ("all", "power"):
            parts.append(
                f"【电源】电量 {pwr.get('battery_pct', 0):.0f}%，电压 {pwr.get('voltage_v', 0)}V，"
                f"{'正在充电' if pwr.get('charging') else '未在充电'}，预计可用约 {pwr.get('est_runtime_min', 0)} 分钟"
                + ("（已触发低电告警）" if pwr.get("low_battery_warn") else "")
            )
        if d in ("all", "mobility"):
            fault = f"，最近故障：{mob.get('last_fault_code')}（{mob.get('last_fault_detail')}）" if mob.get("last_fault_code") else ""
            parts.append(
                f"【底盘与定位】导航栈状态 {mob.get('nav_stack_state')}，运动模式 {mob.get('motion_mode')}，"
                f"底轮安全锁 {'已启用（禁止移动，语音无法解锁）' if mob.get('wheels_inhibited') else '未锁定'}，"
                f"当前位于 {pose.get('known_room')}（x={pose.get('x')}, y={pose.get('y')}），"
                f"前向 ToF 距障 {mob.get('tof_front_m')} 米{fault}"
            )
        if d in ("all", "actuators"):
            parts.append(
                f"【执行器】头部俯仰角 {act.get('head_pitch_deg', 0)}°（雷达遮挡门禁 sensor_gate {'开启' if act.get('sensor_gate_enabled') else '关闭'}），"
                f"投影仪 {act.get('projector_power')}（模式 {act.get('projector_mode')}），"
                f"媒体播放 {act.get('media_state')}"
                + (f"《{act.get('media_title')}》" if act.get("media_title") else "")
            )
        if d in ("all", "sensors"):
            parts.append(
                f"【传感器与算力】前摄 {'正常' if sens.get('front_cam_ok') else '离线'}，后摄 {'正常' if sens.get('back_cam_ok') else '离线'}，"
                f"激光雷达 {'正常' if sens.get('lidar_ok') else '离线'}，IMU {'正常' if sens.get('imu_ok') else '离线'}，"
                f"RK3588 CPU 占用 {sens.get('rk3588_cpu_pct')}%，主 NPU 温度 {sens.get('npu_main_temp_c')}℃，"
                f"磁盘剩余 {sens.get('disk_free_gb')} GB"
            )
        if d in ("all", "connectivity"):
            parts.append(
                f"【连接状态】Wi-Fi {'正常' if conn.get('wifi_ok') else '断开'}，"
                f"米家 IoT 网关 {'在线' if conn.get('mijia_iot_ok') else '离线'}，"
                f"云端实时语音 {'在线' if conn.get('cloud_omni_ok') else '离线'}"
            )
        if d in ("all", "runtime"):
            tasks = rt.get("running_tasks") or []
            task_str = "、".join(f"{t.get('tool')}({t.get('title', '')})" for t in tasks) if tasks else "无"
            parts.append(
                f"【当前运行态】Epoch={rt.get('epoch_id', 0)}，进行中任务：{task_str}，资源租约：{rt.get('active_leases') or '无'}"
            )
        return "\n".join(parts)


class WorldBlackboard:
    """Thread-safe shared dialogue, goal stack, proactive event, and trace store."""

    GOAL_TTL_S: float = 120.0
    MAX_GOAL_STACK: int = 32
    MAX_TASK_FRAMES: int = 8

    def __init__(self, wg: WorldGraphStore, hw: HardwareStateBlackboard) -> None:
        self.wg = wg
        self.hw = hw
        self._lock = threading.RLock()
        # Keep the in-memory transition order when writing frames to SQLite.
        self._frame_write_lock = threading.Lock()
        self._reset_finish_lock = threading.Lock()
        self.task_state: str = "IDLE"
        self.task_detail: str = ""
        self.home_anchor: str = "客厅"
        self.previous_room: str = "客厅"
        self.goal_stack: list[GoalItem] = []
        self._goal_seq: int = 0
        self._frame_reset_gen: int = self.wg.get_frame_reset_gen() if hasattr(self.wg, "get_frame_reset_gen") else 1
        self.task_frame_stack: list[TaskFrame] = self._recover_persisted_frames()
        self.dialogue_history: list[dict[str, Any]] = []
        self._dialogue_seq: int = 0
        self.proactive_events: list[ProactiveEvent] = []
        self._proactive_seq: int = 0
        self.trace_logs: list[dict[str, Any]] = []
        self._proactive_listeners: list[Callable[[ProactiveEvent], None]] = []
        # This lock never covers SQLite work. Enrollment checks this slot within its transaction.
        self._identity_bind_lock = threading.Lock()
        self._pending_identity_binds: dict[tuple[str, str], dict[str, Any]] = {}
        self._pending_proposal: Optional[dict[str, Any]] = None
        self._proposal_revision = 0
        self._reset_generation: int = 0
        self._cached_reset_gen: int = 0
        self._resetting: bool = False

    def get_reset_generation(self) -> int:
        with self._lock:
            return int(self._reset_generation)

    def get_reset_generation_fast(self) -> int:
        """Lock-free cached reset generation read safe for /health."""
        return int(getattr(self, "_cached_reset_gen", 0))

    def _recover_persisted_frames(self) -> list[TaskFrame]:
        """Startup crash recovery: purge expired frames, demote AWAITING_CONFIRM, block silent AUTO_RESUME."""
        loaded = self.wg.load_resumable_task_frames()
        now = time.time()
        recovered: list[TaskFrame] = []
        for f in loaded:
            if f.is_expired(now):
                f.status = "DROPPED"
                f.drop_reason = "重启恢复时发现挂起已超有效时效(TTL)"
                self.wg.upsert_task_frame(f, expected_frame_reset_gen=self._frame_reset_gen)
                continue
            caller = f.checkpoints.get("_caller") or {}
            principal_id = str(caller.get("principal_id") or "") if isinstance(caller, dict) else ""
            if isinstance(caller, dict) and caller and any(
                (node.get("caller_principal_id") and node["caller_principal_id"] != principal_id)
                or (node.get("caller_role") == "admin" and caller.get("role") != "admin")
                for node in f.nodes
            ):
                f.status = "DROPPED"
                f.drop_reason = "挂起任务包含来自其他主体的步骤"
                self.wg.upsert_task_frame(f, expected_frame_reset_gen=self._frame_reset_gen)
                continue
            changed = False
            if f.status == "AWAITING_CONFIRM":
                f.status = "DORMANT"
                changed = True
            if f.pause_reason == "SIDE_PREEMPT":
                # Never silently AUTO_RESUME a pre-crash frame after process reboot
                f.pause_reason = "USER_PAUSE"
                changed = True
            if changed and not self.wg.upsert_task_frame(f, expected_frame_reset_gen=self._frame_reset_gen):
                continue
            recovered.append(f)
        return recovered[-self.MAX_TASK_FRAMES:]

    def subscribe_proactive(self, callback: Callable[[ProactiveEvent], None]) -> None:
        with self._lock:
            if callback not in self._proactive_listeners:
                self._proactive_listeners.append(callback)

    def unsubscribe_proactive(self, callback: Callable[[ProactiveEvent], None]) -> None:
        with self._lock:
            self._proactive_listeners = [cb for cb in self._proactive_listeners if cb is not callback]

    def set_task_state(self, state: str, detail: str = "") -> None:
        with self._lock:
            self.task_state = state
            self.task_detail = detail

    def get_task_state(self) -> str:
        with self._lock:
            return self.task_state

    def add_trace(self, tag: str, message: str) -> None:
        entry = {"ts": round(time.time(), 2), "tag": tag, "msg": message}
        with self._lock:
            self.trace_logs.append(entry)
            if len(self.trace_logs) > 200:
                self.trace_logs = self.trace_logs[-200:]

    def add_user_turn(self, text: str, gate_decision: str = "A") -> int:
        with self._lock:
            self._dialogue_seq += 1
            seq = self._dialogue_seq
            self.dialogue_history.append(
                {"seq": seq, "ts": round(time.time(), 2), "role": "user", "text": text, "gate": gate_decision}
            )
            if len(self.dialogue_history) > 80:
                self.dialogue_history = self.dialogue_history[-80:]
            return seq

    @staticmethod
    def _goal_matches_caller(g: GoalItem, caller_role: str = "admin", caller_principal_id: str = "") -> bool:
        role_l = str(caller_role or "admin").strip().lower()
        if role_l == "admin":
            return True
        cpid = str(caller_principal_id or "").strip()
        if not cpid:
            return False
        return str(getattr(g, "owner_role", "admin") or "admin").strip().lower() != "admin" and str(getattr(g, "owner_principal_id", "") or "").strip() == cpid

    def push_goal(
        self,
        description: str,
        target_room: str = "",
        target_action: str = "",
        status: str = "SUSPENDED",
        missing_slot: str = "",
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_reset_gen: Optional[int] = None,
        *,
        can_publish: Optional[Callable[[], bool]] = None,
    ) -> Optional[GoalItem]:
        with self._lock:
            if self._resetting or (expected_reset_gen is not None and int(expected_reset_gen) != int(self._reset_generation)):
                return None
            if can_publish is not None and not can_publish():
                return None
            self._goal_seq += 1
            gid = f"g{self._goal_seq}"
            item = GoalItem(
                gid,
                description,
                target_room,
                target_action,
                status=status,
                missing_slot=missing_slot,
                owner_role=str(caller_role or "admin").strip().lower(),
                owner_principal_id=str(caller_principal_id or "").strip(),
            )
            self.goal_stack.append(item)
            if len(self.goal_stack) > self.MAX_GOAL_STACK:
                # Prefer retaining active/suspended goals; drop oldest completed/cancelled first
                active = [g for g in self.goal_stack if g.status in ("ACTIVE", "SUSPENDED")]
                terminal = [g for g in self.goal_stack if g.status not in ("ACTIVE", "SUSPENDED")]
                keep_term = max(0, self.MAX_GOAL_STACK - len(active))
                self.goal_stack = (terminal[-keep_term:] if keep_term else []) + active[-self.MAX_GOAL_STACK:]
            return item

    def _is_goal_fresh(self, g: GoalItem, now: float) -> bool:
        return (now - float(g.created_at or 0.0)) <= self.GOAL_TTL_S

    def has_suspended_goal(self, now: Optional[float] = None, *, caller_role: str = "admin", caller_principal_id: str = "") -> bool:
        t = time.time() if now is None else float(now)
        with self._lock:
            return any(
                g.status == "SUSPENDED"
                and self._is_goal_fresh(g, t)
                and self._goal_matches_caller(g, caller_role, caller_principal_id)
                for g in self.goal_stack
            )

    def active_suspended_goals(self, now: Optional[float] = None, *, caller_role: str = "admin", caller_principal_id: str = "") -> list[dict[str, Any]]:
        t = time.time() if now is None else float(now)
        with self._lock:
            return [
                g.to_dict()
                for g in self.goal_stack
                if g.status == "SUSPENDED"
                and self._is_goal_fresh(g, t)
                and self._goal_matches_caller(g, caller_role, caller_principal_id)
            ]

    def complete_suspended_goals(self, *, caller_role: str = "admin", caller_principal_id: str = "") -> int:
        cnt = 0
        with self._lock:
            for g in self.goal_stack:
                if g.status == "SUSPENDED" and self._goal_matches_caller(g, caller_role, caller_principal_id):
                    g.status = "COMPLETED"
                    cnt += 1
        return cnt

    def complete_goals_matching(
        self,
        utterance: str,
        tools: list[Any],
        nodes: Optional[list[Any]] = None,
        *,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_reset_gen: Optional[int] = None,
        can_publish: Optional[Callable[[], bool]] = None,
    ) -> int:
        """Complete suspended goals with matching successful execution receipts."""
        receipts: set[tuple[str, str]] = set()
        # Older callers supplied a planned tool list before the node list.
        for node in tools if nodes is None else nodes:
            if isinstance(node, dict):
                status, result, args, tool = (node.get(key) for key in ("status", "result", "args", "tool"))
            else:
                status, result, args, tool = (getattr(node, key, None) for key in ("status", "result", "args", "tool"))
            if status != "DONE" or not isinstance(result, dict) or not result.get("ok") or not tool:
                continue
            args = args if isinstance(args, dict) else {}
            room = str(result.get("room") or result.get("room_name") or args.get("room_name") or "")
            did = str(result.get("did") or args.get("did") or "").strip()
            if not room and did:
                binding = self.wg.get_device_binding(did)
                if binding and binding.get("room_name"):
                    room = str(binding["room_name"])
                else:
                    room = next((
                        name for part, name in (("living", "客厅"), ("bedroom", "卧室"), ("study", "书房"))
                        if part in did
                    ), "")
            if tool in ("iot_set_device", "ensure_room_light"):
                receipts.update({("iot_set_device", room), ("ensure_room_light", room)})
            else:
                receipts.add((str(tool), room))
        if not receipts:
            return 0
        tools = {tool for tool, _ in receipts}
        rooms = {room for _, room in receipts if room}

        completed = 0
        with self._lock:
            if self._resetting or (expected_reset_gen is not None and expected_reset_gen != self._reset_generation):
                return 0
            if can_publish is not None and not can_publish():
                return 0
            for goal in self.goal_stack:
                if goal.status != "SUSPENDED" or not self._goal_matches_caller(goal, caller_role, caller_principal_id):
                    continue
                if goal.target_action:
                    matched = any(
                        goal.target_action == tool and (not goal.target_room or goal.target_room == room)
                        for tool, room in receipts
                    )
                elif goal.target_room:
                    matched = goal.target_room in rooms
                else:
                    matched = (
                        any(word in utterance for word in ("继续", "算了", "不用"))
                        or (goal.missing_slot == "exercise" and "fitness_counter" in tools)
                        or (
                            goal.missing_slot in ("room", "device")
                            and (bool(rooms) or bool(tools & {"iot_set_device", "ensure_room_light", "navigate_to_room"}))
                        )
                    )
                if matched:
                    goal.status = "COMPLETED"
                    completed += 1
        return completed

    def complete_goals_for_room(
        self, room_name: str, *, caller_role: str, caller_principal_id: str,
        expected_reset_gen: Optional[int] = None,
    ) -> None:
        """Settle room-teaching goals belonging to the caller after the map write."""
        with self._lock:
            if self._resetting or (expected_reset_gen is not None and expected_reset_gen != self._reset_generation):
                return
            for g in self.goal_stack:
                if (
                    g.target_room == room_name
                    and g.target_action == "teach_room_here"
                    and g.status in ("ACTIVE", "SUSPENDED")
                    and self._goal_matches_caller(g, caller_role, caller_principal_id)
                ):
                    g.status = "COMPLETED"

    def cancel_all_goals_and_frames(
        self,
        reason: str = "用户显式取消",
        *,
        frame_predicate: Optional[Any] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_reset_gen: Optional[int] = None,
        can_cancel: Optional[Callable[[], bool]] = None,
    ) -> tuple[int, int]:
        """Atomically drop matching resumable task frames and cancel caller-owned goals."""
        with self._frame_write_lock:
            with self._lock:
                if self._resetting or (expected_reset_gen is not None and expected_reset_gen != self._reset_generation):
                    return 0, 0
                if can_cancel is not None and not can_cancel():
                    return 0, 0
                runtime_gen = self._reset_generation
                fg_cancel = self._frame_reset_gen
                frames = [f for f in self.task_frame_stack if frame_predicate is None or frame_predicate(f)]
                dropped_frames = [deepcopy(frame) for frame in frames]
                goal_ids = {
                    g.goal_id for g in self.goal_stack
                    if g.status in ("ACTIVE", "SUSPENDED") and self._goal_matches_caller(g, caller_role, caller_principal_id)
                }
            for frame in dropped_frames:
                frame.status = "DROPPED"
                frame.drop_reason = reason
            if dropped_frames and not self.wg.upsert_task_frames(
                dropped_frames, expected_frame_reset_gen=fg_cancel,
            ):
                return 0, 0
            with self._lock:
                if self._resetting or runtime_gen != self._reset_generation:
                    return 0, 0
                frame_ids = {frame.frame_id for frame in frames}
                for frame in frames:
                    frame.status = "DROPPED"
                    frame.drop_reason = reason
                self.task_frame_stack = [frame for frame in self.task_frame_stack if frame.frame_id not in frame_ids]
                cancelled_goals = 0
                for g in self.goal_stack:
                    if g.goal_id in goal_ids and g.status in ("ACTIVE", "SUSPENDED"):
                        g.status = "CANCELLED"
                        cancelled_goals += 1
            return len(dropped_frames), cancelled_goals

    # --- TaskFrameStack (Persistent Preemptible / Checkpointable Task Stack) ---
    def push_task_frame(
        self, frame: TaskFrame, *, expected_reset_gen: Optional[int] = None,
        can_publish: Optional[Callable[[], bool]] = None,
        can_commit: Optional[Callable[[], bool]] = None,
    ) -> Optional[TaskFrame]:
        """Publish a frame under the same write lock used to cancel frames."""
        with self._frame_write_lock:
            def _frame_owner_key(fr: TaskFrame) -> tuple[str, str]:
                c = (fr.checkpoints or {}).get("_caller") if isinstance(fr.checkpoints, dict) else None
                if not isinstance(c, dict):
                    return ("admin", "")
                return (str(c.get("role") or "user").strip().lower(), str(c.get("principal_id") or "").strip())

            del_frame_ids: list[str] = []
            with self._lock:
                if self._resetting or (expected_reset_gen is not None and int(expected_reset_gen) != int(self._reset_generation)):
                    return None
                # The admission predicate reads a published epoch without taking another lock.
                if can_publish is not None and not can_publish():
                    return None
                runtime_gen = self._reset_generation
                frame_reset_gen = self._frame_reset_gen
                staged = deepcopy(frame)
                new_owner = _frame_owner_key(frame)
                is_new_media = "media" in (frame.checkpoints or {})
                deduped: list[TaskFrame] = []
                replaced: list[TaskFrame] = []
                for f in self.task_frame_stack:
                    if f.frame_id == frame.frame_id:
                        replaced.append(f)
                        continue
                    same_owner = (_frame_owner_key(f) == new_owner)
                    if same_owner and is_new_media and "media" in (f.checkpoints or {}):
                        replaced.append(f)
                        del_frame_ids.append(f.frame_id)
                        continue
                    if (
                        same_owner
                        and f.original_utterance == frame.original_utterance
                        and f.origin_room == frame.origin_room
                        and f.status in ("SUSPENDED", "AWAITING_CONFIRM", "DORMANT")
                    ):
                        replaced.append(f)
                        del_frame_ids.append(f.frame_id)
                        continue
                    deduped.append(f)

                # Never let a weaker SIDE_PREEMPT downgrade an existing USER_PAUSE / HW_FAULT / DORMANT frame
                if staged.pause_reason == "SIDE_PREEMPT":
                    for old in replaced:
                        if old.pause_reason in ("USER_PAUSE", "HW_FAULT"):
                            staged.pause_reason = old.pause_reason
                            staged.paused_at = min(staged.paused_at, old.paused_at)
                            staged.asked_count = max(staged.asked_count, old.asked_count)
                            if old.status == "DORMANT":
                                staged.status = "DORMANT"
                        elif old.status == "DORMANT":
                            staged.status = "DORMANT"
                            staged.asked_count = max(staged.asked_count, old.asked_count)
                        if not staged.origin_room and old.origin_room:
                            staged.origin_room = old.origin_room

                if len(deduped) >= self.MAX_TASK_FRAMES:
                    del_frame_ids.append(deduped.pop(0).frame_id)

            if not self.wg.upsert_task_frames(
                (staged,), expected_frame_reset_gen=frame_reset_gen, replaced_frame_ids=del_frame_ids,
                can_commit=can_commit,
            ):
                return None
            with self._lock:
                if (
                    self._resetting or self._reset_generation != runtime_gen
                    or self._frame_reset_gen != frame_reset_gen
                ):
                    return None
                frame.pause_reason = staged.pause_reason
                frame.paused_at = staged.paused_at
                frame.asked_count = staged.asked_count
                frame.status = staged.status
                frame.origin_room = staged.origin_room
                self.task_frame_stack = [*deduped, frame]
                return frame

    def iter_active_task_frames(self, now: Optional[float] = None) -> list[TaskFrame]:
        t = time.time() if now is None else float(now)
        with self._lock:
            return [f for f in self.task_frame_stack if not f.is_expired(t)]

    def has_suspended_frame_only(self, now: Optional[float] = None) -> bool:
        t = time.time() if now is None else float(now)
        with self._lock:
            return any(f.status == "SUSPENDED" and not f.is_expired(t) for f in self.task_frame_stack)

    def has_dormant_frame(self, now: Optional[float] = None) -> bool:
        t = time.time() if now is None else float(now)
        with self._lock:
            return any(f.status == "DORMANT" and not f.is_expired(t) for f in self.task_frame_stack)

    def dormant_frame_keywords(self, now: Optional[float] = None) -> list[str]:
        t = time.time() if now is None else float(now)
        kws: list[str] = []
        tokens = (
            "俯卧撑", "深蹲", "引体向上",
            "找猫", "找眼镜", "找钥匙", "找水杯", "找充电器",
            "大雄兔", "电影", "投影", "录像",
            "去卧室", "去书房", "去客厅", "跟我走", "跟随",
        )
        with self._lock:
            for f in self.task_frame_stack:
                if f.status == "DORMANT" and not f.is_expired(t):
                    utt = f.original_utterance or ""
                    for token in tokens:
                        if token in utt and token not in kws:
                            kws.append(token)
        return kws

    def purge_expired_frames(self, now: Optional[float] = None) -> list[TaskFrame]:
        t = time.time() if now is None else float(now)
        with self._frame_write_lock:
            with self._lock:
                if self._resetting:
                    return []
                runtime_gen = self._reset_generation
                frame_reset_gen = self._frame_reset_gen
                changes = []
                for frame in self.task_frame_stack:
                    if frame.status in ("SUSPENDED", "AWAITING_CONFIRM", "DORMANT") and frame.is_expired(t):
                        staged = deepcopy(frame)
                        staged.status = "DROPPED"
                        staged.drop_reason = "挂起已超有效时效(TTL)"
                        changes.append((frame, staged))
            return self._persist_frame_status_changes(changes, runtime_gen, frame_reset_gen)

    def peek_resumable_frame(self, include_dormant: bool = False, now: Optional[float] = None) -> Optional[TaskFrame]:
        t = time.time() if now is None else float(now)
        allowed = ("SUSPENDED", "AWAITING_CONFIRM", "DORMANT") if include_dormant else ("SUSPENDED", "AWAITING_CONFIRM")
        with self._lock:
            for f in reversed(self.task_frame_stack):
                if f.status in allowed and not f.is_expired(t):
                    return f
        return None

    def peek_awaiting_confirm_frame(self, now: Optional[float] = None) -> Optional[TaskFrame]:
        t = time.time() if now is None else float(now)
        with self._lock:
            for f in reversed(self.task_frame_stack):
                if f.status == "AWAITING_CONFIRM" and not f.is_expired(t):
                    return f
        return None

    def find_matching_resumable_frame(
        self,
        utterance: str = "",
        include_dormant: bool = True,
        now: Optional[float] = None,
        frame_predicate: Optional[Any] = None,
    ) -> Optional[TaskFrame]:
        """Select the best resumable frame: match structured slots (exercise, item/pet, room, direction)."""
        t = time.time() if now is None else float(now)
        u = (utterance or "").strip()
        tiers = ("AWAITING_CONFIRM", "SUSPENDED", "DORMANT") if include_dormant else ("AWAITING_CONFIRM", "SUSPENDED")
        domain_groups = [
            (("电影", "投影", "大雄兔", "播放", "看片", "续播", "放映", "PPT", "ppt"), {"media_player", "projector_control", "presentation_control"}),
            (("俯卧撑", "深蹲", "引体", "运动", "计数", "接着数"), {"fitness_counter"}),
            (("找猫", "找狗", "找眼镜", "找钥匙", "找水杯", "找充电器", "宠物", "猫", "狗", "眼镜", "钥匙", "水杯", "充电器"), {"inspect_pet_here", "active_visual_inspect"}),
            (("跟随", "跟我走", "跟着"), {"start_follow_user"}),
            (("录像", "录制", "拍视频"), {"camera_record"}),
            (("开灯", "关灯", "灯"), {"iot_set_device", "ensure_room_light"}),
        ]
        matched_tools: set[str] = set()
        for kws, tools in domain_groups:
            if any(k in u for k in kws):
                matched_tools.update(tools)

        req_ex = "push_up" if "俯卧撑" in u else ("squat" if "深蹲" in u else ("pull_up" if "引体" in u else ""))
        req_vis = ""
        for vtk, vnorm in (("猫", "cat"), ("豆豆", "cat"), ("狗", "dog"), ("眼镜", "眼镜"), ("钥匙", "钥匙"), ("水杯", "水杯"), ("杯子", "水杯"), ("充电器", "充电器"), ("遥控器", "遥控器")):
            if vtk in u:
                req_vis = vnorm
                break
        req_rooms = [rm for rm in ("客厅白墙", "客厅", "卧室", "书房", "厨房", "阳台") if rm in u]
        req_dir = "on" if any(k in u for k in ("开灯", "打开", "开启")) else ("off" if any(k in u for k in ("关灯", "关闭", "关掉")) else "")

        with self._lock:
            live = [
                f for f in self.task_frame_stack
                if f.status in tiers and not f.is_expired(t) and (frame_predicate is None or bool(frame_predicate(f)))
            ]
            if not live:
                return None
            has_explicit_target = bool(matched_tools or req_rooms or req_ex or req_vis)
            if has_explicit_target:
                for tier in tiers:
                    for f in reversed(live):
                        if f.status != tier:
                            continue
                        rem_nodes = f.remaining_nodes()
                        rem_tools = {str(n.get("tool") or "") for n in rem_nodes}
                        cp = f.checkpoints or {}
                        if cp.get("pending_react"):
                            rem_tools.add("inspect_pet_here" if any(k in (f.original_utterance or "") for k in ("猫", "宠物")) else "active_visual_inspect")
                        if matched_tools and not (rem_tools & matched_tools):
                            continue
                        f_utt = str(f.original_utterance or "")
                        if req_ex:
                            exercises = {
                                str((node.get("args") or {}).get("exercise") or "")
                                for node in rem_nodes if node.get("tool") == "fitness_counter"
                            } - {""}
                            if not exercises and f.fitness_checkpoint_node(rem_nodes) is not None:
                                legacy_exercise = str((cp.get("fitness") or {}).get("exercise") or "")
                                if legacy_exercise:
                                    exercises.add(legacy_exercise)
                            ex_kw_map = {"push_up": "俯卧撑", "squat": "深蹲", "pull_up": "引体"}
                            if exercises and req_ex not in exercises:
                                continue
                            if not exercises and ex_kw_map[req_ex] not in f_utt:
                                continue
                        if req_vis:
                            if req_vis == "cat" and not (any(k in f_utt for k in ("猫", "豆豆", "宠物")) or "inspect_pet_here" in rem_tools):
                                continue
                            elif req_vis == "dog" and ("狗" not in f_utt):
                                continue
                            elif req_vis not in ("cat", "dog") and req_vis not in f_utt:
                                continue
                        if req_rooms:
                            f_rooms = {
                                str((n.get("args") or {}).get("room_name") or "").strip()
                                for n in rem_nodes
                                if str((n.get("args") or {}).get("room_name") or "").strip()
                            }
                            tp_room = str((cp.get("target_room") or "")).strip()
                            if tp_room:
                                f_rooms.add(tp_room)
                            if f_rooms:
                                if not any(rm in f_rooms for rm in req_rooms):
                                    continue
                            elif not any(rm in f_utt for rm in req_rooms):
                                continue
                        if req_dir and (rem_tools & {"iot_set_device", "ensure_room_light", "projector_control"}):
                            f_dirs = {
                                str((n.get("args") or {}).get("power") or (n.get("args") or {}).get("desired_power") or "").lower()
                                for n in rem_nodes
                            } - {""}
                            if f_dirs and req_dir not in f_dirs:
                                continue
                        return f
                return None
            for tier in tiers:
                for f in reversed(live):
                    if f.status == tier:
                        return f
        return None

    def has_resumable_frame(self, include_dormant: bool = False) -> bool:
        return self.peek_resumable_frame(include_dormant=include_dormant) is not None

    def has_awaiting_resume_confirm(self) -> bool:
        return self.peek_awaiting_confirm_frame() is not None

    def update_task_frame(self, frame: TaskFrame) -> None:
        with self._frame_write_lock:
            with self._lock:
                if self._resetting or not any(active is frame for active in self.task_frame_stack):
                    return
                fg = self._frame_reset_gen
                frame_copy = deepcopy(frame)
            self.wg.upsert_task_frame(frame_copy, expected_frame_reset_gen=fg)

    def _persist_frame_status_changes(
        self,
        changes: Sequence[tuple[TaskFrame, TaskFrame]],
        runtime_gen: int,
        frame_reset_gen: int,
        *,
        can_commit: Optional[Callable[[], bool]] = None,
    ) -> list[TaskFrame]:
        """Persist staged changes with the frame write lock held, then publish them."""
        if not changes or not self.wg.upsert_task_frames(
            [staged for _, staged in changes], expected_frame_reset_gen=frame_reset_gen,
            can_commit=can_commit,
        ):
            return []
        with self._lock:
            if (
                self._resetting or self._reset_generation != runtime_gen
                or self._frame_reset_gen != frame_reset_gen
            ):
                return []
            terminal_ids = set()
            for frame, staged in changes:
                frame.status = staged.status
                frame.asked_count = staged.asked_count
                frame.drop_reason = staged.drop_reason
                if frame.status in ("RESUMED", "DROPPED", "COMPLETED"):
                    terminal_ids.add(frame.frame_id)
            if terminal_ids:
                self.task_frame_stack = [frame for frame in self.task_frame_stack if frame.frame_id not in terminal_ids]
            return [frame for frame, _ in changes]

    def transition_frame_status(
        self,
        frame_id: str,
        allowed_from: tuple[str, ...] | set[str],
        new_status: str,
        *,
        inc_asked: bool = False,
        drop_reason: str = "",
        can_commit: Optional[Callable[[], bool]] = None,
    ) -> Optional[TaskFrame]:
        """Atomically transition a frame only if currently in allowed_from (CAS semantics)."""
        return self._change_frame_status(
            frame_id, new_status, allowed_from=allowed_from, inc_asked=inc_asked, drop_reason=drop_reason,
            can_commit=can_commit,
        )

    def claim_task_frame_for_resume(
        self, frame_id: str, *, can_commit: Callable[[], bool],
    ) -> Optional[tuple[TaskFrame, tuple[str, ...]]]:
        checkpoint = None

        def remember(frame: TaskFrame, preceding_ids: tuple[str, ...]) -> None:
            nonlocal checkpoint
            checkpoint = (frame, preceding_ids)

        claimed = self._change_frame_status(
            frame_id, "RESUMED", allowed_from=("SUSPENDED", "AWAITING_CONFIRM", "DORMANT"),
            can_commit=can_commit, remember_checkpoint=remember,
        )
        return checkpoint if claimed is not None else None

    def restore_unstarted_task_frame(
        self, frame: TaskFrame, preceding_ids: tuple[str, ...], *, expected_reset_gen: int,
    ) -> bool:
        """Restore a failed resume in stack order without replacing other checkpoints."""
        with self._frame_write_lock:
            with self._lock:
                if (
                    self._resetting or self._reset_generation != expected_reset_gen
                    or frame.is_expired() or len(self.task_frame_stack) >= self.MAX_TASK_FRAMES
                    or any(current.frame_id == frame.frame_id for current in self.task_frame_stack)
                ):
                    return False
                frame_reset_gen = self._frame_reset_gen
                insert_at = max(
                    (index + 1 for index, current in enumerate(self.task_frame_stack) if current.frame_id in preceding_ids),
                    default=0,
                )
            if not self.wg.upsert_task_frame(frame, expected_frame_reset_gen=frame_reset_gen):
                return False
            with self._lock:
                if (
                    self._resetting or self._reset_generation != expected_reset_gen
                    or self._frame_reset_gen != frame_reset_gen
                ):
                    return False
                self.task_frame_stack.insert(insert_at, frame)
                return True

    def mark_frame_status(self, frame_id: str, status: str, drop_reason: str = "") -> Optional[TaskFrame]:
        return self._change_frame_status(frame_id, status, drop_reason=drop_reason)

    def _change_frame_status(
        self,
        frame_id: str,
        new_status: str,
        *,
        allowed_from: tuple[str, ...] | set[str] | None = None,
        inc_asked: bool = False,
        drop_reason: str = "",
        can_commit: Optional[Callable[[], bool]] = None,
        remember_checkpoint: Optional[Callable[[TaskFrame, tuple[str, ...]], None]] = None,
    ) -> Optional[TaskFrame]:
        with self._frame_write_lock:
            with self._lock:
                if self._resetting:
                    return None
                frame = next((frame for frame in self.task_frame_stack if frame.frame_id == frame_id), None)
                if frame is None or (allowed_from is not None and frame.status not in allowed_from):
                    return None
                runtime_gen = self._reset_generation
                frame_reset_gen = self._frame_reset_gen
                expired_resume = allowed_from is not None and new_status == "RESUMED" and frame.is_expired()
                if remember_checkpoint is not None and not expired_resume:
                    previous = self.task_frame_stack[:self.task_frame_stack.index(frame)]
                    remember_checkpoint(deepcopy(frame), tuple(item.frame_id for item in previous))
                staged = deepcopy(frame)
                if expired_resume:
                    staged.status = "DROPPED"
                    staged.drop_reason = "expired_during_resume_claim"
                else:
                    staged.status = new_status
                    if inc_asked:
                        staged.asked_count += 1
                    if drop_reason:
                        staged.drop_reason = drop_reason
            changed = self._persist_frame_status_changes(
                [(frame, staged)], runtime_gen, frame_reset_gen, can_commit=can_commit,
            )
            return frame if changed and not expired_resume else None

    def demote_awaiting_frames_to_dormant(
        self, frame_predicate: Optional[Any] = None, *, expected_reset_gen: Optional[int] = None,
    ) -> list[TaskFrame]:
        """Prevent nagging: if user ignores a resume question and moves on, demote to DORMANT."""
        with self._frame_write_lock:
            with self._lock:
                if self._resetting or (expected_reset_gen is not None and expected_reset_gen != self._reset_generation):
                    return []
                runtime_gen = self._reset_generation
                frame_reset_gen = self._frame_reset_gen
                changes = []
                for frame in self.task_frame_stack:
                    if frame.status == "AWAITING_CONFIRM" and (frame_predicate is None or bool(frame_predicate(frame))):
                        staged = deepcopy(frame)
                        staged.status = "DORMANT"
                        changes.append((frame, staged))
            return self._persist_frame_status_changes(changes, runtime_gen, frame_reset_gen)

    def list_active_task_frames(self, read_only: bool = True, now: Optional[float] = None) -> list[dict[str, Any]]:
        t = time.time() if now is None else float(now)
        if not read_only:
            self.purge_expired_frames(now=t)
        with self._lock:
            return [f.to_dict() for f in self.task_frame_stack if not f.is_expired(t)]

    def emit_proactive(
        self,
        kind: str,
        text: str,
        priority: str = "P1",
        epoch_id: Optional[int] = None,
        meta: Optional[dict[str, Any]] = None,
        expected_reset_gen: Optional[int] = None,
        *,
        notify_listeners: bool = True,
        authorization_check: Optional[Callable[[], bool]] = None,
    ) -> ProactiveEvent:
        with self._lock:
            if authorization_check is not None and not authorization_check():
                return ProactiveEvent(
                    seq=0, ts=round(time.time(), 2), kind=kind, text=text, priority=priority,
                    epoch_id=epoch_id, meta={**dict(meta or {}), "dropped_authorization": True},
                )
            if self._resetting or (expected_reset_gen is not None and int(expected_reset_gen) != int(self._reset_generation)):
                return ProactiveEvent(seq=0, ts=round(time.time(), 2), kind=kind, text=text, priority=priority, epoch_id=epoch_id, meta={**dict(meta or {}), "dropped_stale_reset": True})
            event_meta = dict(meta or {})
            if event_meta.get("reminder_occurrence"):
                delivery_keys = ("reminder_occurrence", "target_principal_id", "target_session_id", "target_session_reset_gen")
                previous = next((
                    event for event in reversed(self.proactive_events)
                    if all(event.meta.get(key) == event_meta.get(key) for key in delivery_keys)
                ), None)
                if previous is not None:
                    return previous
            self._proactive_seq += 1
            ev = ProactiveEvent(
                seq=self._proactive_seq,
                ts=round(time.time(), 2),
                kind=kind,
                text=text,
                priority=priority,
                epoch_id=epoch_id,
                meta=event_meta,
            )
            self.proactive_events.append(ev)
            if len(self.proactive_events) > 100:
                self.proactive_events = self.proactive_events[-100:]
            self._dialogue_seq += 1
            self.dialogue_history.append(
                {"seq": self._dialogue_seq, "ts": ev.ts, "role": "assistant", "text": text, "kind": kind, "gate": "A"}
            )
            if len(self.dialogue_history) > 80:
                self.dialogue_history = self.dialogue_history[-80:]
            listeners = list(self._proactive_listeners) if notify_listeners else []

        for cb in listeners:
            try:
                cb(ev)
            except Exception:
                pass
        return ev

    def record_room_transition(self, old_room: str, new_room: str) -> None:
        with self._lock:
            if old_room and old_room != new_room and old_room not in ("未知区域", "走廊"):
                self.previous_room = old_room

    def _prune_expired_binds_locked(self, t: float) -> None:
        stale_keys = [k for k, v in self._pending_identity_binds.items() if t > float(v.get("expires_at", 0.0))]
        for k in stale_keys:
            self._pending_identity_binds.pop(k, None)

    def set_pending_identity_bind(
        self,
        *,
        track_id: str,
        side: str = "",
        embedding: Optional[Sequence[float]] = None,
        ttl_s: float = 30.0,
        session_id: str = "",
        principal_id: str = "",
        session_reset_gen: Optional[int] = None,
    ) -> None:
        now = time.time()
        sid = str(session_id or "")
        pid = str(principal_id or "")
        with self._identity_bind_lock:
            self._prune_expired_binds_locked(now)
            self._pending_identity_binds[(sid, pid)] = {
                "bind_id": uuid.uuid4().hex,
                "track_id": str(track_id or ""),
                "side": str(side or ""),
                "embedding": _l2_normalize_vec(embedding) if embedding is not None else [],
                "session_id": sid,
                "principal_id": pid,
                "session_reset_gen": (int(session_reset_gen) if session_reset_gen is not None else None),
                "created_at": now,
                "expires_at": now + max(5.0, float(ttl_s)),
            }

    def get_pending_identity_bind(
        self,
        now: Optional[float] = None,
        *,
        session_id: str = "",
        principal_id: str = "",
        caller_role: str = "admin",
        session_reset_gen: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        t = time.time() if now is None else float(now)
        sid = str(session_id or "")
        pid = str(principal_id or "")
        role_l = str(caller_role or "admin").strip().lower()
        with self._identity_bind_lock:
            self._prune_expired_binds_locked(t)
            if not self._pending_identity_binds:
                return None
            match_key = None
            item = None
            if sid or pid or role_l != "admin":
                for k, v in self._pending_identity_binds.items():
                    own_sid = str(v.get("session_id") or "")
                    own_pid = str(v.get("principal_id") or "")
                    if own_sid and sid != own_sid:
                        continue
                    if own_pid and pid != own_pid:
                        continue
                    if k == (sid, pid) or match_key is None:
                        match_key, item = k, v
                        if k == (sid, pid):
                            break
            else:
                match_key, item = max(self._pending_identity_binds.items(), key=lambda kv: float(kv[1].get("created_at", 0.0)))
            if not item or match_key is None:
                return None
            item_sgen = item.get("session_reset_gen")
            if session_reset_gen is not None and item_sgen is not None and int(item_sgen) != int(session_reset_gen):
                return None
            return {key: value for key, value in item.items() if key != "_claimed"}

    def claim_pending_identity_bind(
        self, pending: dict[str, Any],
    ) -> Optional[tuple[Callable[[], bool], Callable[[bool], None]]]:
        """Claim this record until enrollment settles, and recheck it at write admission."""
        scope = (pending["session_id"], pending["principal_id"])
        with self._identity_bind_lock:
            self._prune_expired_binds_locked(time.time())
            record = self._pending_identity_binds.get(scope)
            if record is None or record["bind_id"] != pending["bind_id"] or record.get("_claimed"):
                return None
            record["_claimed"] = True

        def is_current() -> bool:
            with self._identity_bind_lock:
                return (
                    self._pending_identity_binds.get(scope) is record
                    and record.get("_claimed") is True
                    and time.time() <= record["expires_at"]
                )

        def finish(consumed: bool) -> None:
            with self._identity_bind_lock:
                if self._pending_identity_binds.get(scope) is record:
                    if consumed:
                        self._pending_identity_binds.pop(scope)
                    else:
                        record.pop("_claimed", None)

        return is_current, finish

    def clear_pending_identity_bind(
        self,
        *,
        session_id: str = "",
        principal_id: str = "",
        force: bool = False,
        expected_bind_id: Optional[str] = None,
    ) -> None:
        sid = str(session_id or "")
        pid = str(principal_id or "")
        with self._identity_bind_lock:
            if expected_bind_id is None and (force or (not sid and not pid)):
                self._pending_identity_binds.clear()
                return
            for key, record in list(self._pending_identity_binds.items()):
                if expected_bind_id is not None and record["bind_id"] != expected_bind_id:
                    continue
                own_sid, own_pid = key
                if (not own_sid or own_sid == sid) and (not own_pid or own_pid == pid):
                    self._pending_identity_binds.pop(key)

    def set_pending_proposal(
        self,
        *,
        proposal_id: str,
        summary: str,
        goal_text: str,
        topic_key: str = "",
        log_id: int = 0,
        ttl_s: float = 35.0,
        session_id: str = "",
        speaker_person_id: str = "",
        owner_principal_id: str = "",
        session_reset_gen: Optional[int] = None,
        reset_generation: Optional[int] = None,
        allow_overwrite: bool = False,
        now: Optional[float] = None,
        session_is_current: Optional[Callable[[], bool]] = None,
    ) -> Optional[dict[str, Any]]:
        t = time.time() if now is None else float(now)
        with self._lock:
            if self._resetting or (reset_generation is not None and int(reset_generation) != int(self._reset_generation)):
                return None
            if session_is_current is not None and not session_is_current():
                return None
            existing = self._pending_proposal
            if existing is not None and t <= float(existing.get("expires_at", 0.0)) and not allow_overwrite:
                return None
            item = {
                "proposal_id": str(proposal_id or f"prop_{uuid.uuid4().hex[:8]}"),
                "summary": str(summary or "").strip(),
                "goal_text": str(goal_text or "").strip(),
                "action_direction": IntentRouter.proposal_action_direction(goal_text),
                "topic_key": str(topic_key or "").strip(),
                "log_id": int(log_id or 0),
                "session_id": str(session_id or "").strip(),
                "speaker_person_id": str(speaker_person_id or "").strip(),
                "owner_principal_id": str(owner_principal_id or "").strip(),
                "reset_generation": int(self._reset_generation),
                "session_reset_gen": int(session_reset_gen) if session_reset_gen is not None else None,
                "created_at": t,
                "expires_at": t + max(8.0, float(ttl_s)),
            }
            self._proposal_revision += 1
            self._pending_proposal = item
            return dict(item)

    def get_pending_proposal(self, now: Optional[float] = None) -> Optional[dict[str, Any]]:
        t = time.time() if now is None else float(now)
        with self._lock:
            item = self._pending_proposal
            if not item:
                return None
            if t > float(item.get("expires_at", 0.0)):
                self._pending_proposal = None
                return None
            return dict(item)

    def claim_pending_proposal(
        self,
        *,
        proposal_id: str = "",
        session_id: str = "",
        speaker_person_id: str = "",
        expected_reset_gen: Optional[int] = None,
        expected_session_gen: Optional[int] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        require_proposal_id: bool = False,
        reply_text: str = "",
        now: Optional[float] = None,
        session_is_current: Optional[Callable[[], bool]] = None,
    ) -> tuple[Optional[dict[str, Any]], str]:
        """Atomically verify reset_generation, proposal_id, session/principal ownership, speaker, and TTL before consuming."""
        t = time.time() if now is None else float(now)
        req_pid = str(proposal_id or "").strip()
        if req_pid == "__NO_PROPOSAL__" or (require_proposal_id and not req_pid):
            return None, "proposal_id_mismatch"
        req_sid = str(session_id or "").strip()
        req_spk = str(speaker_person_id or "").strip()
        role_l = str(caller_role or "admin").strip().lower()
        cpid = str(caller_principal_id or "").strip()
        owned_ids: set[str] = set()
        if role_l != "admin" and cpid:
            try:
                owned_ids = set(self.wg.resolve_owned_person_ids(cpid))
            except Exception:
                owned_ids = {cpid}
        with self._lock:
            if self._resetting or (expected_reset_gen is not None and int(expected_reset_gen) != int(self._reset_generation)):
                return None, "reset_generation_mismatch"
            if session_is_current is not None and not session_is_current():
                return None, "proposal_session_gen_mismatch"
            item = self._pending_proposal
            if not item:
                return None, "no_pending_proposal"
            if item.get("reset_generation") is not None and int(item["reset_generation"]) != int(self._reset_generation):
                self._pending_proposal = None
                return None, "reset_generation_mismatch"
            if expected_session_gen is not None and item.get("session_reset_gen") is not None and int(item["session_reset_gen"]) != int(expected_session_gen):
                return None, "proposal_session_gen_mismatch"
            if t > float(item.get("expires_at", 0.0)):
                self._pending_proposal = None
                return None, "proposal_expired"
            if req_pid and req_pid != str(item.get("proposal_id") or ""):
                return None, "proposal_id_mismatch"
            owner_sid = str(item.get("session_id") or "").strip()
            if owner_sid and req_sid != owner_sid:
                return None, "proposal_session_mismatch"
            owner_principal = str(item.get("owner_principal_id") or "").strip()
            owner_spk = str(item.get("speaker_person_id") or "").strip()
            if role_l != "admin":
                if owner_principal:
                    if owner_principal not in owned_ids:
                        return None, "proposal_owner_mismatch"
                elif owner_spk:
                    if owner_spk not in owned_ids:
                        return None, "proposal_speaker_mismatch"
                elif not owner_sid:
                    return None, "proposal_owner_mismatch"
            if owner_spk:
                if req_spk:
                    if req_spk != owner_spk:
                        return None, "proposal_speaker_mismatch"
                else:
                    if not (role_l != "admin" and owner_spk in owned_ids):
                        return None, "proposal_speaker_mismatch"
            if reply_text and not IntentRouter.proposal_reply_direction_matches(reply_text, item):
                return None, "opposite_proposal_direction"
            self._pending_proposal = None
            return {**item, "_claim_revision": self._proposal_revision}, "ok"

    def restore_busy_proposal(
        self, proposal: dict[str, Any], *, session_is_current: Callable[[], bool], now: Optional[float] = None,
    ) -> bool:
        """Restore an unsubmitted offer without changing its deadline or replacing newer offers."""
        with self._lock:
            if (
                self._resetting or self._pending_proposal is not None
                or proposal.get("_claim_revision") != self._proposal_revision
                or proposal.get("reset_generation") != self._reset_generation
                or not session_is_current()
                or (time.time() if now is None else float(now)) > float(proposal.get("expires_at", 0.0))
            ):
                return False
            restored = dict(proposal)
            del restored["_claim_revision"]
            self._pending_proposal = restored
            return True

    def clear_pending_proposal(
        self, *, session_id: str = "", through_session_reset_gen: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            old = self._pending_proposal
            if old is None:
                if not session_id and through_session_reset_gen is None:
                    self._proposal_revision += 1
                return None
            if session_id and old.get("session_id") != session_id:
                return None
            old_session_gen = old.get("session_reset_gen")
            if through_session_reset_gen is not None and old_session_gen is not None and old_session_gen > through_session_reset_gen:
                return None
            self._proposal_revision += 1
            self._pending_proposal = None
            return dict(old)

    def begin_reset_barrier(self) -> int:
        with self._lock:
            self._resetting = True
            self._reset_generation += 1
            self._cached_reset_gen = self._reset_generation
            self.clear_pending_identity_bind(force=True)
            self._pending_proposal = None
            return int(self._reset_generation)

    def finish_reset_runtime(self, expected_gen: Optional[int] = None) -> int:
        # Outstanding frame writers use the SQLite generation fence. Serialize reset
        # completions without waiting for a writer that already holds its own lock.
        with self._reset_finish_lock:
            with self._lock:
                if expected_gen is not None and int(expected_gen) != self._reset_generation:
                    return self._reset_generation
                runtime_gen = self._reset_generation
            try:
                frame_reset_gen = self.wg.clear_task_frames()
                if frame_reset_gen <= 0:
                    raise RuntimeError("Could not clear persisted task frames")
                with self._lock:
                    self._frame_reset_gen = frame_reset_gen
                    if runtime_gen != self._reset_generation:
                        return self._reset_generation
                    self.task_state = "IDLE"
                    self.task_detail = ""
                    self.home_anchor = "客厅"
                    self.previous_room = "客厅"
                    self.goal_stack.clear()
                    self.task_frame_stack.clear()
                    self.dialogue_history.clear()
                    self.proactive_events.clear()
                    self.trace_logs.clear()
                    self.clear_pending_identity_bind(force=True)
                    self._pending_proposal = None
            finally:
                with self._lock:
                    if runtime_gen == self._reset_generation:
                        self._resetting = False
        return self.get_reset_generation()

    def reset_runtime(self) -> None:
        g = self.begin_reset_barrier()
        self.finish_reset_runtime(g)

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            live_frames = [f.compact_summary(now=now) for f in self.task_frame_stack if not f.is_expired(now)]
            live_goals = [g.to_dict() for g in self.goal_stack if g.status != "SUSPENDED" or self._is_goal_fresh(g, now)]
            prop = self._pending_proposal
            if prop and now > float(prop.get("expires_at", 0.0)):
                self._pending_proposal = None
                prop = None
            snap_d = {
                "task_state": self.task_state,
                "task_detail": self.task_detail,
                "home_anchor": self.home_anchor,
                "previous_room": self.previous_room,
                "goal_stack": live_goals[-8:],
                "task_frame_stack": live_frames[-6:],
                "pending_proposal": dict(prop) if prop else None,
                "dialogue_history": list(self.dialogue_history[-16:]),
                "proactive_events": [e.to_dict() for e in self.proactive_events[-20:]],
                "trace_logs": list(self.trace_logs[-40:]),
            }
        snap_d["world_graph"] = self.wg.snapshot()
        snap_d["hardware"] = self.hw.snapshot()
        return snap_d
