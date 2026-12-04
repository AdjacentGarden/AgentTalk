"""v9 Six-Domain Embodied Memory Mixin for WorldGraphStore (SQLite WAL + FTS5).

Adds:
  1. Person Profile (`person_memory` role/last_room + `person_attributes`)
  2. Pet Profile (`pet_memory` + `pet_sightings`)
  3. Spatial & Object World (`rooms`/`device_bindings` stale flag + `object_locations`)
  4. Scene Preferences (`scene_preferences`, activating verified per-scene memory)
  5. Episodic Memory (`episodes` + optional FTS5 `episodes_fts` + compaction)
  6. Reminders, Autonomy Grants & Proactive Log (`reminders`, `autonomy_grants`, `proactive_log`)
  7. Durable Async Inbox (`memory_inbox`), Authority Guard, Tombstones (`memory_tombstones`),
     Audit History (`memory_history`), and `<3ms` generation-cached `build_working_card()`.
"""
from __future__ import annotations

from contextlib import contextmanager
import datetime
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import math
import re
import sqlite3
from threading import Event, Lock
import time
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence
import unicodedata
import uuid


SessionWriteFence = Callable[[], Optional[Callable[[], None]]]


# The durable inbox remains bounded while its worker is stopped.
MAX_PENDING_MEMORY_EVENTS = 4096
MAX_MEMORY_EVENT_BYTES = 64 * 1024


class MemoryInboxAdmissionError(RuntimeError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class ReminderDispatch:
    """Live dispatch state shared with an accepted queue reservation."""

    cancelled: Event
    ready: Event = field(default_factory=Event)
    lease_until: Optional[float] = None
    lease_id: str = ""
    _publication_lock: Any = field(default_factory=Lock, init=False, repr=False)
    _published: bool = field(default=False, init=False)
    _delivered: Optional[bool] = field(default=None, init=False)

    def can_deliver(self) -> bool:
        return self.ready.is_set() and not self.cancelled.is_set() and self._delivered is not False

    def claim_publication(self, *, min_lease_remaining: float = 0.0) -> bool:
        with self._publication_lock:
            if self._published or not self.can_deliver():
                return False
            if self.lease_until is not None and time.time() + min_lease_remaining >= self.lease_until:
                self._delivered = False
                return False
            self._published = True
            return True

    def acknowledge_delivery(self) -> bool:
        with self._publication_lock:
            if self.lease_until is None or self._delivered is not None or not self._published or not self.can_deliver():
                return False
            if time.time() >= self.lease_until:
                self._delivered = False
                return False
            self._delivered = True
            return True

    def release_delivery(self) -> None:
        with self._publication_lock:
            if self.lease_until is not None and self._delivered is None:
                self._delivered = False

    def delivery_outcome(self, now: float) -> Optional[bool]:
        with self._publication_lock:
            if self.lease_until is not None and self._delivered is None and (self.cancelled.is_set() or now >= self.lease_until):
                self._delivered = False
            return self._delivered


AUTHORITY_RANK: dict[str, int] = {
    "factory_anchor": 4,
    "factory_seed": 4,
    "user_explicit": 3,
    "user_guided_verified": 3,
    "user_guided_in_situ": 3,
    "task_receipt": 2,
    "realtime_observation": 2,
    "verified_observation": 2,
    "async_inferred": 1,
    "system_discovery": 1,
    "system_default": 0,
}

DEFAULT_TOMBSTONE_TTL_S = 7 * 86400.0
DIRECTIONAL_AUTONOMY_TOOLS = frozenset({
    "iot_set_device", "projector_control", "media_player", "presentation_control", "audio_volume_control",
})

_CREATE_PERSON_ATTRIBUTES = """
CREATE TABLE IF NOT EXISTS person_attributes (
    person_id TEXT NOT NULL REFERENCES person_memory(person_id) ON DELETE CASCADE,
    attr_key TEXT NOT NULL,
    attr_value TEXT NOT NULL,
    category TEXT DEFAULT 'preference',
    source TEXT NOT NULL,
    authority_rank INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'VERIFIED',
    confidence REAL NOT NULL DEFAULT 0.8,
    evidence_count INTEGER NOT NULL DEFAULT 1,
    verified_at REAL DEFAULT 0.0,
    updated_at REAL NOT NULL,
    expires_at REAL DEFAULT 0.0,
    conflict_value TEXT DEFAULT '',
    source_event_ts REAL DEFAULT 0.0,
    PRIMARY KEY (person_id, attr_key)
)
"""


def autonomy_action_clause(description: str) -> str:
    """Separate the explicitly automated action from an earlier trigger clause."""
    action = re.search(r"自动(?=开|关|调|播|放|设置|静音)", description)
    return description[action.start():] if action else description


_CREATE_AUTONOMY_GRANTS = """
CREATE TABLE IF NOT EXISTS autonomy_grants (
    grant_id TEXT PRIMARY KEY,
    scope_key TEXT NOT NULL,
    description TEXT NOT NULL,
    allowed_tools_json TEXT DEFAULT '[]',
    room_scope TEXT DEFAULT '',
    person_id TEXT DEFAULT '',
    autonomy_tier INTEGER NOT NULL DEFAULT 1,
    enabled INTEGER NOT NULL DEFAULT 1,
    source TEXT NOT NULL DEFAULT 'user_explicit',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    constraints_json TEXT DEFAULT '{}',
    owner_principal_id TEXT NOT NULL DEFAULT '',
    scheduled_playback_day TEXT NOT NULL DEFAULT '',
    scheduled_playback_claim_id TEXT NOT NULL DEFAULT '',
    UNIQUE (owner_principal_id, scope_key)
)
"""


def authority_rank_for(source: str) -> int:
    return int(AUTHORITY_RANK.get(str(source or "").strip().lower(), 1))


def make_tombstone_fingerprint(entity_type: str, *parts: str) -> str:
    norm = [str(p or "").strip().lower() for p in parts]
    return f"{str(entity_type or '').strip().lower()}::" + "::".join(norm)


def make_person_name_tombstone_fingerprint(name: str) -> str:
    """Fingerprint a display name or alias for the deletion cutoff."""
    normalized = unicodedata.normalize("NFKC", name).casefold().strip()
    return make_tombstone_fingerprint("person_name", hashlib.sha256(normalized.encode("utf-8")).hexdigest())


def make_room_tombstone_fingerprint(name: str) -> str:
    # Preserve the case-sensitive room key used in SQLite.
    return make_tombstone_fingerprint("room", hashlib.sha256(name.encode("utf-8")).hexdigest())


def _scene_preference_keyword_prefix(owner_scope: Optional[str], scene: Optional[str]) -> str:
    scope = json.dumps([owner_scope, scene], ensure_ascii=False, separators=(",", ":"))
    return f"scene_preference_kw::{scope}::"


_CN_NUM_MAP = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def _parse_cn_or_digit(token: str) -> Optional[float]:
    s = (token or "").strip()
    if not s:
        return None
    if s == "半":
        return 0.5
    try:
        return float(s)
    except ValueError:
        pass
    if s in _CN_NUM_MAP:
        return float(_CN_NUM_MAP[s])
    if "十" in s:
        left, _, right = s.partition("十")
        tens = _CN_NUM_MAP.get(left, 1) if left else 1
        ones = _CN_NUM_MAP.get(right, 0) if right else 0
        return float(tens * 10 + ones)
    return None


def reminder_cancellation_target(text: str) -> tuple[str, bool]:
    """Extract the spoken reminder subject and any explicit permission to cancel several."""
    command, noun = r"(?:取消|删除|删掉)", r"(?:提醒|闹钟)"
    clean = str(text or "").strip(" ，。！？,.!?")
    if not re.search(command, clean) or not re.search(noun, clean):
        return "", False
    clean = re.sub(r"^(?:理想同学|小智)[，, ]*", "", clean)
    bulk = bool(re.search(
        rf"{command}(?:我(?:的)?)?(?:所有|全部)(?:的)?[^，。！？]*{noun}|{noun}(?:都|全部){command}", clean,
    ))
    clean = re.sub(rf"{command}(?:掉|了|一下)?", "", clean, count=1)
    clean = re.sub(rf"的?{noun}(?:一下)?(?:我们|我)?", "", clean, count=1)
    clean = re.sub(r"^(?:(?:请|帮我|把|我的|之前的|那个|这条|那条)|[，,\s])+", "", clean)
    if bulk:
        clean = re.sub(r"^(?:所有|全部)(?:的)?|(?:全部|都)$", "", clean)
    if time_text := reminder_cancellation_schedule(text):
        clean = re.sub(re.escape(time_text) + r"\s*的?", "", clean, count=1)
    return clean.strip(" ，。！？,.!?"), bulk


def reminder_repeat_rule(text: str) -> str:
    """Classify recurrence language used in reminder schedules."""
    interval = (
        r"每\s*(?:隔\s*)?(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百半]+)?\s*(?:个\s*)?"
        r"(?:秒|分钟|小时)|\b(?:hourly|minutely|every\s+(?:\d+\s+)?(?:seconds?|minutes?|hours?))\b"
    )
    mention = re.search(r"提醒(?:我们|我|一下)?", text)
    if mention:
        following = text[mention.end():].lstrip()
        follows_with_schedule = (
            following.startswith(("每", "天天", "工作日"))
            and re.search(r"^.{0,15}(?:\d\s*[:：点]|[零一二两三四五六七八九十]点)", following)
        )
        if follows_with_schedule or re.match(interval, following, re.I):
            text = text[:mention.start()] + " " + following
        else:
            text = text[:mention.start()]
    unsupported = rf"(?:{interval}|每周|每星期|每月|每年|每隔|工作日|每个?周末|\b(?:weekly|monthly|yearly)\b)"
    if re.search(unsupported, text, re.I):
        return "unsupported"
    if re.search(r"(每天|每日|每晚|每早|天天|\b(?:daily|every\s+day)\b)", text, re.I):
        return "daily"
    return ""


REMINDER_IMMEDIATE_TIME_PATTERN = r"(?:马上|立刻|现在|立即)"
_REMINDER_NUMBER = r"(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百]+)"
_REMINDER_DURATION_UNIT = r"(?:个?小时|钟头|分钟?|秒钟?|hr\b|h\b|min\b|m\b|sec\b|s\b)"
_REMINDER_HOURS_AND_HALF = (
    rf"{_REMINDER_NUMBER}\s*(?:(?:个\s*)?半\s*(?:小时|钟头)|(?:个\s*)?(?:小时|钟头)\s*半)"
)
_REMINDER_DURATION_COMPONENT = rf"(?:{_REMINDER_HOURS_AND_HALF}|半(?:个)?小时|{_REMINDER_NUMBER}\s*{_REMINDER_DURATION_UNIT})"
_REMINDER_DURATION = rf"{_REMINDER_DURATION_COMPONENT}(?:\s*(?:又|和)?\s*{_REMINDER_DURATION_COMPONENT})*"
REMINDER_RELATIVE_TIME_PATTERN = rf"{_REMINDER_DURATION}\s*(?:之)?后"
_REMINDER_DURATION_PAT = re.compile(rf"{_REMINDER_DURATION}(?:\s*(?:之)?后)?", re.IGNORECASE)
_REMINDER_DAY = r"(?:今天|明天|明日|后天|今晚|明早|明晚|每天|每日|每晚|每早|天天)"
_REMINDER_EXPLICIT_DAYS = {"今天", "明天", "明日", "后天", "今晚", "明早", "明晚"}
_REMINDER_PERIOD = r"(?:凌晨|早上|早晨|上午|中午|下午|傍晚|晚上)"
_REMINDER_CLOCK_NUMBER = r"(?:\d{1,2}|[零一二两三四五六七八九十]+)"
_REMINDER_CLOCK = (
    rf"(?:\d{{1,2}}\s*[:：]\s*\d{{1,2}}|{_REMINDER_CLOCK_NUMBER}\s*点"
    rf"(?:半|{_REMINDER_CLOCK_NUMBER}\s*分?)?)"
)
REMINDER_CLOCK_TIME_PATTERN = rf"(?:{_REMINDER_DAY}\s*)?(?:{_REMINDER_PERIOD}\s*)?{_REMINDER_CLOCK}"
_REMINDER_CLOCK_PAT = re.compile(
    rf"(?:(?P<day>{_REMINDER_DAY})\s*)?(?:(?P<period>{_REMINDER_PERIOD})\s*)?(?P<clock>{_REMINDER_CLOCK})",
)
_REMINDER_CANCELLATION_SCHEDULE_PAT = re.compile(
    rf"(?:{REMINDER_RELATIVE_TIME_PATTERN}|{REMINDER_CLOCK_TIME_PATTERN})", re.IGNORECASE,
)
_REMINDER_CN_TENS = r"[一二三四五六七八九]?十[一二三四五六七八九]?"
_REMINDER_CN_HUNDREDS = re.compile(
    rf"(?P<hundreds>[一二两三四五六七八九])?百(?P<remainder>零[一二三四五六七八九]|{_REMINDER_CN_TENS})?"
)


def _parse_reminder_number(text: str) -> Optional[float]:
    if match := _REMINDER_CN_HUNDREDS.fullmatch(text):
        hundreds = _CN_NUM_MAP[match["hundreds"] or "一"]
        remainder = (match["remainder"] or "").removeprefix("零")
        return hundreds * 100.0 + (_parse_cn_or_digit(remainder) or 0.0)
    if re.fullmatch(rf"\d+(?:\.\d+)?|[零一二两三四五六七八九]|{_REMINDER_CN_TENS}", text):
        return _parse_cn_or_digit(text)
    return None


def reminder_cancellation_schedule(text: str) -> str:
    match = _REMINDER_CANCELLATION_SCHEDULE_PAT.search(str(text or ""))
    return match.group() if match else ""


def parse_due_timestamp(time_text: str, now: Optional[float] = None, *, allow_elapsed: bool = False) -> float:
    """Parse a complete reminder time, defaulting to five minutes when no time is given."""
    current = time.time() if now is None else float(now)
    text = str(time_text or "").strip().rstrip("。").strip()
    if not text:
        return current + 300.0
    if re.fullmatch(REMINDER_IMMEDIATE_TIME_PATTERN, text):
        return current + 1.0

    if _REMINDER_DURATION_PAT.fullmatch(text):
        seconds = 0.0
        for component in re.finditer(_REMINDER_DURATION_COMPONENT, text, re.IGNORECASE):
            term = component.group()
            if term.startswith("半"):
                seconds += 1800.0
                continue
            if re.fullmatch(_REMINDER_HOURS_AND_HALF, term):
                whole_hours = re.match(_REMINDER_NUMBER, term)
                assert whole_hours is not None
                amount = _parse_reminder_number(whole_hours.group())
                if amount is None or not math.isfinite(amount):
                    raise ValueError("invalid_reminder_time")
                seconds += (amount + 0.5) * 3600.0
                continue
            match = re.fullmatch(rf"({_REMINDER_NUMBER})\s*({_REMINDER_DURATION_UNIT})", term, re.IGNORECASE)
            assert match is not None
            amount = _parse_reminder_number(match.group(1))
            if amount is None or not math.isfinite(amount):
                raise ValueError("invalid_reminder_time")
            unit = match.group(2).lower()
            if unit in ("个小时", "小时", "钟头", "h", "hr"):
                seconds += amount * 3600.0
            elif unit in ("分钟", "分", "min", "m"):
                seconds += amount * 60.0
            else:
                seconds += amount
        due = current + max(0.5, seconds)
        if math.isfinite(due):
            return due
        raise ValueError("invalid_reminder_time")

    clock_match = _REMINDER_CLOCK_PAT.fullmatch(text)
    if clock_match is None:
        raise ValueError("invalid_reminder_time")
    day, period, clock = (clock_match[name] or "" for name in ("day", "period", "clock"))
    if colon := re.fullmatch(r"(\d{1,2})\s*[:：]\s*(\d{1,2})", clock):
        hour, minute = (int(part) for part in colon.groups())
    else:
        hour_text, _, minute_text = clock.partition("点")
        hour_value = _parse_reminder_number(hour_text.strip())
        minute_value = 30 if minute_text == "半" else _parse_reminder_number(minute_text.removesuffix("分").strip() or "0")
        if hour_value is None or minute_value is None:
            raise ValueError("invalid_reminder_time")
        hour, minute = int(hour_value), int(minute_value)
    if not (0 <= hour <= 24 and 0 <= minute < 60) or (hour == 24 and minute):
        raise ValueError("invalid_reminder_time")

    explicit_day = day in _REMINDER_EXPLICIT_DAYS
    day_offset = 2 if day == "后天" else int(day in ("明天", "明日", "明早", "明晚"))
    evening = period in ("晚上", "傍晚") or day in ("今晚", "明晚", "每晚")
    if hour == 24:
        hour = 0
        day_offset += 1
        explicit_day = True
    elif hour == 12 and (evening or period == "凌晨"):
        hour = 0
        if evening and explicit_day:
            day_offset += 1
    elif (evening or period == "下午") and 1 <= hour < 12:
        hour += 12
    elif period == "中午" and 1 <= hour <= 3:
        hour += 12
    target = datetime.datetime.fromtimestamp(current).replace(
        hour=hour, minute=minute, second=0, microsecond=0,
    ) + datetime.timedelta(days=day_offset)
    if target.timestamp() <= current:
        if explicit_day:
            if not allow_elapsed:
                raise ValueError("invalid_reminder_time")
        else:
            target += datetime.timedelta(days=1)
    return target.timestamp()


_REMINDER_TITLE_SCHEDULE = re.compile(
    rf"(?:{_REMINDER_CANCELLATION_SCHEDULE_PAT.pattern}|{REMINDER_IMMEDIATE_TIME_PATTERN})", re.IGNORECASE,
)
_REMINDER_TITLE_LEAD_IN = re.compile(
    r"(?:理想同学|小智|请(?:你)?|麻烦(?:你)?|帮我|给我|然后|接着|另外|再|在|"
    r"(?:设|设置|定)(?:一个|个)?|马上|现在|立即|立刻|[\s,，。；;])*",
)


def reminder_operation_key(
    title: str, time_text: str, repeat_rule: str, *, now: float,
) -> tuple[str, float | str, str]:
    """Identify a reminder across planner wording and equivalent schedule formats."""
    def schedule_key(text: str) -> float | str:
        clean = unicodedata.normalize("NFKC", text or "").strip()
        try:
            return parse_due_timestamp(clean, now=now, allow_elapsed=True)
        except (TypeError, ValueError, OverflowError, OSError):
            return clean

    punctuation = " \t\r\n，。！？；,.!?;"
    subject = unicodedata.normalize("NFKC", title or "").strip(punctuation)
    schedule = schedule_key(time_text)
    schedule_before_subject = False
    mention = re.search(r"提醒(?:一下)?(?P<recipient>我们|我|你)?|闹钟", subject)
    if mention is not None:
        prefix = subject[:mention.start()]
        suffix = subject[mention.end():].strip(punctuation)
        timing = _REMINDER_TITLE_SCHEDULE.search(prefix)
        if timing and schedule_key(timing.group()) == schedule:
            prefix = prefix[:timing.start()] + prefix[timing.end():]
            schedule_before_subject = True
        if suffix and _REMINDER_TITLE_LEAD_IN.fullmatch(prefix) and (
            schedule_before_subject or mention["recipient"] or prefix.strip(punctuation)
        ):
            subject = suffix

    if not schedule_before_subject:
        timed_subject = subject.removeprefix("在").lstrip()
        timing = _REMINDER_TITLE_SCHEDULE.match(timed_subject)
        if timing and schedule_key(timing.group()) == schedule:
            remainder = timed_subject[timing.end():].strip(punctuation)
            if remainder:
                subject = remainder

    recurrence = (repeat_rule or "").strip().casefold()
    return subject, schedule, "daily" if recurrence == "每天" else recurrence


def _reminder_operation_row_id(operation_id: str, caller_role: str, caller_principal_id: str) -> str:
    role = str(caller_role or "admin").strip().lower()
    principal = str(caller_principal_id or "").strip()
    identity = json.dumps([role, principal, operation_id], ensure_ascii=False)
    return f"rem_{uuid.uuid5(uuid.NAMESPACE_URL, identity).hex}"


class EmbodiedMemoryMixin:
    """Mixin extending `WorldGraphStore` with v9 six-domain embodied memory & async inbox."""

    # Attributes provided by WorldGraphStore
    _lock: Any
    _closed: bool
    _conn: sqlite3.Connection
    _fts5_enabled: bool
    _wc_cache_gen: int
    _wc_cache: dict[str, tuple[float, dict[str, Any]]]

    def _init_v9_memory_schema_locked(self) -> None:
        self._fts5_enabled = False
        self._wc_cache_gen = -1
        self._wc_cache = {}

        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memory_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            INSERT OR IGNORE INTO memory_meta (key, value) VALUES ('generation', '1');

            CREATE TABLE IF NOT EXISTS memory_tombstones (
                fingerprint TEXT PRIMARY KEY,
                entity_type TEXT NOT NULL,
                reason TEXT DEFAULT '',
                deleted_at REAL NOT NULL,
                expires_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_tombstones_exp ON memory_tombstones(expires_at);

            CREATE TABLE IF NOT EXISTS memory_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity_type TEXT NOT NULL,
                entity_key TEXT NOT NULL,
                old_value_json TEXT DEFAULT '',
                new_value_json TEXT DEFAULT '',
                source TEXT NOT NULL,
                authority_rank INTEGER NOT NULL,
                changed_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS pet_memory (
                pet_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                species TEXT DEFAULT 'pet',
                breed TEXT DEFAULT '',
                appearance TEXT DEFAULT '',
                room_freq_json TEXT DEFAULT '{}',
                favorite_spots_json TEXT DEFAULT '[]',
                forbidden_zones_json TEXT DEFAULT '[]',
                care_rules_json TEXT DEFAULT '{}',
                last_fed_at REAL DEFAULT 0.0,
                last_seen_at REAL DEFAULT 0.0,
                last_room TEXT DEFAULT '',
                source TEXT NOT NULL DEFAULT 'user_explicit',
                authority_rank INTEGER NOT NULL DEFAULT 3,
                status TEXT NOT NULL DEFAULT 'VERIFIED',
                updated_at REAL NOT NULL,
                source_event_ts REAL NOT NULL DEFAULT 0.0
            );
            CREATE INDEX IF NOT EXISTS idx_pet_memory_name ON pet_memory(name);
            DELETE FROM pet_memory WHERE rowid NOT IN (
                SELECT MIN(rowid) FROM pet_memory GROUP BY LOWER(TRIM(name))
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_pet_memory_norm_name ON pet_memory(LOWER(TRIM(name)));

            CREATE TABLE IF NOT EXISTS pet_sightings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pet_id TEXT NOT NULL,
                pet_name TEXT NOT NULL,
                room_name TEXT NOT NULL,
                summary TEXT DEFAULT '',
                confidence REAL DEFAULT 0.9,
                source TEXT DEFAULT 'realtime_observation',
                ts REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_pet_sightings_ts ON pet_sightings(ts DESC);

            CREATE TABLE IF NOT EXISTS object_locations (
                object_name TEXT PRIMARY KEY,
                room_name TEXT NOT NULL,
                spot_detail TEXT DEFAULT '',
                owner_person_id TEXT DEFAULT '',
                source TEXT NOT NULL,
                authority_rank INTEGER NOT NULL DEFAULT 2,
                status TEXT NOT NULL DEFAULT 'VERIFIED',
                confidence REAL NOT NULL DEFAULT 0.85,
                evidence_count INTEGER NOT NULL DEFAULT 1,
                verified_at REAL DEFAULT 0.0,
                updated_at REAL NOT NULL,
                conflict_value TEXT DEFAULT '',
                source_event_ts REAL DEFAULT 0.0
            );

            CREATE TABLE IF NOT EXISTS scene_preferences (
                scene TEXT NOT NULL,
                owner_scope TEXT NOT NULL DEFAULT 'global',
                pref_key TEXT NOT NULL,
                pref_value_json TEXT NOT NULL,
                room_name TEXT DEFAULT '',
                source TEXT NOT NULL,
                authority_rank INTEGER NOT NULL DEFAULT 2,
                status TEXT NOT NULL DEFAULT 'VERIFIED',
                confidence REAL NOT NULL DEFAULT 0.85,
                evidence_count INTEGER NOT NULL DEFAULT 1,
                verified_at REAL DEFAULT 0.0,
                updated_at REAL NOT NULL,
                expires_at REAL DEFAULT 0.0,
                conflict_value TEXT DEFAULT '',
                source_event_ts REAL DEFAULT 0.0,
                PRIMARY KEY (scene, owner_scope, pref_key)
            );
            CREATE INDEX IF NOT EXISTS idx_scene_prefs_scene ON scene_preferences(scene, owner_scope);

            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                kind TEXT NOT NULL DEFAULT 'observation',
                room_name TEXT DEFAULT '',
                actors_json TEXT DEFAULT '[]',
                pets_json TEXT DEFAULT '[]',
                summary TEXT NOT NULL,
                importance REAL NOT NULL DEFAULT 0.5,
                source TEXT NOT NULL DEFAULT 'realtime_observation',
                compacted INTEGER NOT NULL DEFAULT 0,
                expires_at REAL DEFAULT 0.0,
                owner_principal_id TEXT DEFAULT '',
                source_event_ts REAL DEFAULT 0.0
            );
            CREATE INDEX IF NOT EXISTS idx_episodes_ts ON episodes(ts DESC);
            CREATE INDEX IF NOT EXISTS idx_episodes_room ON episodes(room_name);

            CREATE TABLE IF NOT EXISTS reminders (
                reminder_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                time_text TEXT DEFAULT '',
                due_at REAL NOT NULL,
                repeat_rule TEXT DEFAULT '',
                target_person_id TEXT DEFAULT '',
                room_name TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                created_at REAL NOT NULL,
                fired_at REAL DEFAULT 0.0
            );
            CREATE INDEX IF NOT EXISTS idx_reminders_due ON reminders(status, due_at);

            CREATE TABLE IF NOT EXISTS proactive_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                trigger_source TEXT NOT NULL,
                decision TEXT NOT NULL,
                topic_key TEXT DEFAULT '',
                utterance TEXT DEFAULT '',
                action_goal TEXT DEFAULT '',
                thought TEXT DEFAULT '',
                outcome TEXT DEFAULT 'PENDING',
                outcome_detail TEXT DEFAULT '',
                updated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_proactive_log_ts ON proactive_log(ts DESC);
            CREATE INDEX IF NOT EXISTS idx_proactive_log_topic ON proactive_log(topic_key, ts DESC);

            CREATE TABLE IF NOT EXISTS memory_inbox (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                processed INTEGER NOT NULL DEFAULT 0,
                processed_at REAL DEFAULT 0.0,
                worker_note TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_memory_inbox_pending ON memory_inbox(processed, id);
            """
        )
        # Idempotent column migrations on pre-existing tables
        self._begin_tx_if_needed_locked()
        self._conn.execute(_CREATE_PERSON_ATTRIBUTES)
        self._conn.execute(_CREATE_AUTONOMY_GRANTS)
        for table_name, cols in (
            ("person_memory", (
                ("role", "TEXT DEFAULT 'member'"),
                ("last_room", "TEXT DEFAULT ''"),
                ("last_room_observed_at", "REAL NOT NULL DEFAULT 0.0"),
            )),
            ("rooms", (("stale", "INTEGER DEFAULT 0"),)),
            ("device_bindings", (("stale", "INTEGER DEFAULT 0"),)),
            ("autonomy_grants", (
                ("constraints_json", "TEXT DEFAULT '{}'"),
                ("owner_principal_id", "TEXT DEFAULT ''"),
                ("scheduled_playback_day", "TEXT NOT NULL DEFAULT ''"),
                ("scheduled_playback_claim_id", "TEXT NOT NULL DEFAULT ''"),
            )),
            ("proactive_log", (("owner_principal_id", "TEXT DEFAULT ''"),)),
            ("reminders", (
                ("owner_principal_id", "TEXT DEFAULT ''"),
                ("delivery_claim_id", "TEXT NOT NULL DEFAULT ''"),
                ("delivery_claim_until", "REAL NOT NULL DEFAULT 0.0"),
            )),
            ("memory_inbox", (("retry_count", "INTEGER DEFAULT 0"),)),
            ("episodes", (("owner_principal_id", "TEXT DEFAULT ''"), ("source_event_ts", "REAL DEFAULT 0.0"))),
            ("object_locations", (("source_event_ts", "REAL DEFAULT 0.0"),)),
            ("person_attributes", (("source_event_ts", "REAL DEFAULT 0.0"),)),
            ("scene_preferences", (("source_event_ts", "REAL DEFAULT 0.0"),)),
            ("pet_memory", (("source_event_ts", "REAL NOT NULL DEFAULT 0.0"),)),
        ):
            existing = {
                str(r["name"])
                for r in self._conn.execute(f"PRAGMA table_info({table_name})").fetchall()
            }
            for col_name, col_ddl in cols:
                if col_name not in existing:
                    self._conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_ddl}")
                    if table_name == "pet_memory" and col_name == "source_event_ts":
                        self._conn.execute("UPDATE pet_memory SET source_event_ts = updated_at")
                    if table_name == "person_memory" and col_name == "last_room_observed_at":
                        self._conn.execute(
                            "UPDATE person_memory SET last_room_observed_at = COALESCE(last_seen_at, 0.0) "
                            "WHERE COALESCE(last_room, '') != ''"
                        )
        self._migrate_person_attributes_locked()
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_person_attr_pid ON person_attributes(person_id)")
        self._migrate_autonomy_grant_scope_locked()
        row_g = self._conn.execute("SELECT value FROM memory_meta WHERE key = 'generation'").fetchone()
        self._cached_generation = int(row_g["value"]) if row_g else 0

        # Optional FTS5 full-text index over episodes (graceful fallback if build lacks FTS5)
        try:
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                    episode_id UNINDEXED,
                    summary,
                    room_name,
                    actors,
                    pets
                )
                """
            )
            self._fts5_enabled = True
        except sqlite3.OperationalError:
            self._fts5_enabled = False

    def _migrate_person_attributes_locked(self) -> None:
        foreign_keys = self._conn.execute("PRAGMA foreign_key_list(person_attributes)").fetchall()
        if any(
            row["table"] == "person_memory" and row["from"] == row["to"] == "person_id"
            and row["on_delete"] == "CASCADE"
            for row in foreign_keys
        ):
            return
        self._conn.execute("ALTER TABLE person_attributes RENAME TO person_attributes_legacy")
        self._conn.execute(_CREATE_PERSON_ATTRIBUTES)
        self._conn.execute(
            """
            INSERT INTO person_attributes (
                person_id, attr_key, attr_value, category, source, authority_rank, status, confidence,
                evidence_count, verified_at, updated_at, expires_at, conflict_value, source_event_ts
            )
            SELECT a.person_id, a.attr_key, a.attr_value, a.category, a.source, a.authority_rank, a.status,
                   a.confidence, a.evidence_count, a.verified_at, a.updated_at, a.expires_at,
                   a.conflict_value, a.source_event_ts
            FROM person_attributes_legacy AS a
            JOIN person_memory AS p ON p.person_id = a.person_id
            """
        )
        self._conn.execute("DROP TABLE person_attributes_legacy")

    def _migrate_autonomy_grant_scope_locked(self) -> None:
        legacy_key = self._conn.execute(
            """
            SELECT 1 FROM pragma_index_list('autonomy_grants') AS indices
            WHERE indices.[unique] = 1
              AND (SELECT group_concat(name, ',') FROM pragma_index_info(indices.name)) = 'scope_key'
            LIMIT 1
            """
        ).fetchone()
        if not legacy_key:
            return
        self._conn.execute("ALTER TABLE autonomy_grants RENAME TO autonomy_grants_legacy")
        self._conn.execute(_CREATE_AUTONOMY_GRANTS)
        self._conn.execute(
            """
            INSERT INTO autonomy_grants (
                grant_id, scope_key, description, allowed_tools_json, room_scope, person_id,
                autonomy_tier, enabled, source, created_at, updated_at, constraints_json, owner_principal_id
            )
            SELECT grant_id, scope_key, description, allowed_tools_json, room_scope, person_id,
                autonomy_tier, enabled, source, created_at, updated_at, constraints_json,
                COALESCE(NULLIF(TRIM(owner_principal_id), ''), TRIM(person_id), '')
            FROM autonomy_grants_legacy
            """
        )
        self._conn.execute("DROP TABLE autonomy_grants_legacy")

    def _reset_v9_memory_tables_locked(self, *, reset_persons: bool = False) -> None:
        for tbl in (
            "memory_tombstones",
            "memory_history",
            "pet_memory",
            "pet_sightings",
            "object_locations",
            "scene_preferences",
            "episodes",
            "reminders",
            "autonomy_grants",
            "proactive_log",
            "memory_inbox",
        ):
            self._conn.execute(f"DELETE FROM {tbl}")
        if reset_persons:
            self._conn.execute("DELETE FROM person_attributes")
        if getattr(self, "_fts5_enabled", False):
            try:
                self._conn.execute("DELETE FROM episodes_fts")
            except sqlite3.OperationalError as exc:
                if "no such table" not in str(exc).lower():
                    raise
        self._bump_generation_locked()

    def _bump_generation_locked(self) -> int:
        row = self._conn.execute("SELECT value FROM memory_meta WHERE key = 'generation'").fetchone()
        gen = (int(row["value"]) if row else 0) + 1
        self._conn.execute(
            "INSERT INTO memory_meta (key, value) VALUES ('generation', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(gen),),
        )
        self._pending_shared_gen = gen
        return gen

    def get_memory_generation(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            row = self._conn.execute("SELECT value FROM memory_meta WHERE key = 'generation'").fetchone()
            gen = int(row["value"]) if row else 0
            if not self._conn.in_transaction and gen > self._committed_generation:
                self._publish_committed_generation(gen)
            return gen

    def read_snapshot_with_gen(self, reader_fn: Callable[[], Any]) -> tuple[Any, int]:
        """Run reader_fn inside one SQLite deferred snapshot aligned with memory_meta generation."""
        with self._lock:
            if self._closed:
                return reader_fn(), 0
            started_tx = not self._conn.in_transaction
            if started_tx:
                self._conn.execute("BEGIN DEFERRED")
            try:
                row = self._conn.execute("SELECT value FROM memory_meta WHERE key = 'generation'").fetchone()
                gen = int(row["value"]) if row else 0
                res = reader_fn()
                if started_tx:
                    self._conn.commit()
            except Exception:
                if started_tx:
                    self._conn.rollback()
                raise
            if started_tx and gen > self._committed_generation:
                self._publish_committed_generation(gen)
            return res, gen

    def _read_daemon_wal_stats(self) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                return {}
            try:
                r = self._conn.execute("SELECT value FROM kv_meta WHERE key = 'daemon_wal_stats_json'").fetchone()
                return json.loads(str(r[0])) if r and r[0] else {}
            except Exception:
                return {}

    def record_daemon_wal_stats(self, stats: dict[str, Any]) -> None:
        with self._lock:
            if self._closed:
                return
            self._conn.execute(
                "INSERT INTO kv_meta (key, value) VALUES ('daemon_wal_stats_json', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (json.dumps(stats or {}, ensure_ascii=False),),
            )
            self._commit_if_not_batched_locked()

    def get_memory_generation_fast(self) -> int:
        """Lock-free in-memory generation read safe for real-time asyncio hot paths."""
        return int(getattr(self, "_cached_generation", 0))

    def _record_history_locked(
        self,
        entity_type: str,
        entity_key: str,
        old_val: Any,
        new_val: Any,
        source: str,
        authority_rank: int,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO memory_history (entity_type, entity_key, old_value_json, new_value_json, source, authority_rank, changed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(entity_type),
                str(entity_key),
                json.dumps(old_val, ensure_ascii=False) if old_val is not None else "",
                json.dumps(new_val, ensure_ascii=False) if new_val is not None else "",
                str(source),
                int(authority_rank),
                time.time(),
            ),
        )

    # ------------------------------------------------------------------
    # Tombstones (anti-resurrection guard)
    # ------------------------------------------------------------------
    def _mem_reset_gen_matches_locked(self, expected_mem_reset_gen: Optional[int]) -> bool:
        if expected_mem_reset_gen is None:
            return True
        row = self._conn.execute("SELECT value FROM kv_meta WHERE key = 'memory_generation'").fetchone()
        cur = int(row[0]) if row else 1
        return cur == int(expected_mem_reset_gen)

    def _rebuild_fts_locked(self) -> None:
        if getattr(self, "_fts5_enabled", False):
            self._conn.execute("DELETE FROM episodes_fts")
            rows = self._conn.execute(
                "SELECT episode_id, summary, room_name, actors_json, pets_json FROM episodes WHERE compacted = 0"
            ).fetchall()
            for r in rows:
                try:
                    acts = json.loads(str(r["actors_json"] or "[]"))
                    if not isinstance(acts, list):
                        acts = []
                except Exception:
                    acts = []
                try:
                    pets = json.loads(str(r["pets_json"] or "[]"))
                    if not isinstance(pets, list):
                        pets = []
                except Exception:
                    pets = []
                self._conn.execute(
                    "INSERT INTO episodes_fts (episode_id, summary, room_name, actors, pets) VALUES (?, ?, ?, ?, ?)",
                    (
                        str(r["episode_id"]),
                        str(r["summary"] or ""),
                        str(r["room_name"] or ""),
                        " ".join(str(x) for x in acts),
                        " ".join(str(x) for x in pets),
                    ),
                )

    def _oldest_unprocessed_inbox_ts_locked(self) -> Optional[float]:
        row = self._conn.execute("SELECT MIN(ts) AS min_ts FROM memory_inbox WHERE processed = 0").fetchone()
        if row and row["min_ts"] is not None:
            return float(row["min_ts"])
        return None

    def _get_tombstone_deleted_at_locked(self, fingerprint: str, now: Optional[float] = None) -> Optional[float]:
        t = time.time() if now is None else float(now)
        row = self._conn.execute(
            "SELECT deleted_at, expires_at FROM memory_tombstones WHERE fingerprint = ?",
            (fingerprint,),
        ).fetchone()
        if not row:
            return None
        del_at = float(row["deleted_at"] or 0.0)
        exp_at = float(row["expires_at"] or 0.0)
        if exp_at > 0.0 and t > exp_at:
            min_inb = self._oldest_unprocessed_inbox_ts_locked()
            if min_inb is not None and del_at >= min_inb - 1e-6:
                return del_at
            self._conn.execute("DELETE FROM memory_tombstones WHERE fingerprint = ?", (fingerprint,))
            return None
        return del_at

    def _is_tombstoned_locked(self, fingerprint: str, now: Optional[float] = None) -> bool:
        return self._get_tombstone_deleted_at_locked(fingerprint, now=now) is not None

    def _room_event_predates_forget_locked(self, room: str, event_ts: float) -> bool:
        deleted_at = self._get_tombstone_deleted_at_locked(make_room_tombstone_fingerprint(room))
        return deleted_at is not None and event_ts <= deleted_at + 1e-6

    def _add_tombstone_locked(
        self,
        fingerprint: str,
        entity_type: str,
        reason: str = "user_forget",
        ttl_s: float = DEFAULT_TOMBSTONE_TTL_S,
        *,
        deleted_at: Optional[float] = None,
    ) -> None:
        now = time.time()
        self._conn.execute(
            """
            INSERT INTO memory_tombstones (fingerprint, entity_type, reason, deleted_at, expires_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(fingerprint) DO UPDATE SET
                reason=CASE WHEN excluded.deleted_at >= memory_tombstones.deleted_at THEN excluded.reason ELSE memory_tombstones.reason END,
                deleted_at=MAX(memory_tombstones.deleted_at, excluded.deleted_at),
                expires_at=MAX(memory_tombstones.expires_at, excluded.expires_at)
            """,
            (fingerprint, entity_type, reason, now if deleted_at is None else deleted_at, now + max(60.0, float(ttl_s))),
        )

    def _clear_tombstone_locked(self, fingerprint: str) -> None:
        self._conn.execute("DELETE FROM memory_tombstones WHERE fingerprint = ?", (fingerprint,))

    def is_tombstoned(self, entity_type: str, *parts: str) -> bool:
        fp = make_tombstone_fingerprint(entity_type, *parts)
        with self._lock:
            if self._closed:
                return False
            return self._is_tombstoned_locked(fp)

    def prune_expired_tombstones(self, now: Optional[float] = None) -> int:
        t = time.time() if now is None else float(now)
        with self._lock:
            if self._closed:
                return 0
            min_inb = self._oldest_unprocessed_inbox_ts_locked()
            if min_inb is not None:
                cur = self._conn.execute(
                    "DELETE FROM memory_tombstones WHERE expires_at > 0 AND expires_at < ? AND deleted_at < ?",
                    (t, float(min_inb) - 1e-6),
                )
            else:
                cur = self._conn.execute("DELETE FROM memory_tombstones WHERE expires_at > 0 AND expires_at < ?", (t,))
            self._commit_if_not_batched_locked()
            return int(cur.rowcount or 0)

    # ------------------------------------------------------------------
    # Domain 1: Person Profile
    # ------------------------------------------------------------------
    def _resolve_person_row_locked(self, name_or_id: str) -> Optional[sqlite3.Row]:
        key = str(name_or_id or "").strip()
        if not key:
            return None
        return self._conn.execute(
            "SELECT person_id, display_name, created_at FROM person_memory "
            "WHERE person_id = ? OR LOWER(display_name) = LOWER(?) LIMIT 1",
            (key, key),
        ).fetchone()

    def _resolve_person_id_locked(self, name_or_id: str) -> Optional[str]:
        row = self._resolve_person_row_locked(name_or_id)
        return str(row["person_id"]) if row is not None else None

    def _person_event_is_stale_locked(
        self,
        person_ref: str,
        person: Optional[sqlite3.Row],
        event_ts: float,
        *,
        require_profile_at_event: bool = False,
        now: Optional[float] = None,
    ) -> bool:
        fingerprints = {
            make_tombstone_fingerprint("person", person_ref),
            make_person_name_tombstone_fingerprint(person_ref),
        }
        if person is not None:
            if require_profile_at_event and event_ts < float(person["created_at"]) - 1e-6:
                return True
            fingerprints.update((
                make_tombstone_fingerprint("person", person["person_id"]),
                make_person_name_tombstone_fingerprint(person["display_name"]),
            ))
        return any(
            cutoff is not None and event_ts <= cutoff + 1e-6
            for cutoff in (self._get_tombstone_deleted_at_locked(fp, now) for fp in fingerprints)
        )

    def set_person_role(self, name_or_id: str, role: str, *, event_ts: Optional[float] = None) -> bool:
        role_norm = str(role or "member").strip().lower()
        if role_norm not in ("owner", "family", "guest", "member"):
            role_norm = "member"
        if event_ts is not None and not math.isfinite(event_ts):
            return False
        with self._profile_write_transaction(None, None) as error:
            if error is not None:
                return False
            person = self._resolve_person_row_locked(name_or_id)
            if person is None or (
                event_ts is not None and self._person_event_is_stale_locked(
                    name_or_id, person, event_ts, require_profile_at_event=True,
                )
            ):
                self._rollback_if_not_batched_locked()
                return False
            self._conn.execute(
                "UPDATE person_memory SET role = ? WHERE person_id = ?", (role_norm, person["person_id"]),
            )
            self._bump_generation_locked()
            self._commit_if_not_batched_locked()
            return True

    def update_person_last_room(self, name_or_id: str, room_name: str, ts: Optional[float] = None) -> bool:
        room = str(room_name or "").strip()
        observed_at = time.time() if ts is None else float(ts)
        if not room or not math.isfinite(observed_at):
            return False
        with self._profile_write_transaction(None, None) as error:
            if error is not None:
                return False
            person_id = self._resolve_person_id_locked(name_or_id)
            if not person_id:
                self._rollback_if_not_batched_locked()
                return False
            changed = self._conn.execute(
                "UPDATE person_memory "
                "SET last_room = ?, last_room_observed_at = ?, last_seen_at = MAX(COALESCE(last_seen_at, 0.0), ?) "
                "WHERE person_id = ? AND (COALESCE(last_room, '') = '' OR last_room_observed_at < ?)",
                (room, observed_at, observed_at, person_id, observed_at),
            ).rowcount > 0
            if changed:
                self._bump_generation_locked()
            self._commit_if_not_batched_locked()
            return changed

    @contextmanager
    def _profile_write_transaction(
        self, expected_mem_reset_gen: Optional[int], session_write_fence: Optional[SessionWriteFence],
    ) -> Iterator[Optional[dict[str, Any]]]:
        with self._lock:
            if self._closed:
                yield {"ok": False, "error": "store_closed"}
                return
            self._begin_tx_if_needed_locked()
            release_session = None
            try:
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    yield {"ok": False, "aborted": "memory_generation_changed"}
                    return
                if session_write_fence is not None:
                    release_session = session_write_fence()
                    if release_session is None:
                        self._rollback_if_not_batched_locked()
                        yield {"ok": False, "aborted": "request_cancelled"}
                        return
                yield None
            except BaseException:
                self._rollback_if_not_batched_locked()
                raise
            finally:
                if release_session is not None:
                    release_session()

    def upsert_person_attribute(
        self,
        person_ref: str,
        attr_key: str,
        attr_value: str,
        *,
        category: str = "preference",
        source: str = "user_explicit",
        confidence: float = 0.9,
        ttl_s: float = 0.0,
        create_person_if_missing: bool = True,
        event_ts: Optional[float] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_mem_reset_gen: Optional[int] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
        require_profile_at_event: bool = False,
    ) -> dict[str, Any]:
        key = str(attr_key or "").strip()
        val = str(attr_value or "").strip()
        pref = str(person_ref or "").strip()
        if not pref or not key or not val:
            return {"ok": False, "error": "invalid_person_attribute"}
        rank = authority_rank_for(source)
        now = time.time()
        exp = (now + float(ttl_s)) if ttl_s > 0 else 0.0

        with self._profile_write_transaction(expected_mem_reset_gen, session_write_fence) as admission_error:
            if admission_error is not None:
                return admission_error
            return self._upsert_person_attribute_tx_locked(
                pref,
                key,
                val,
                category=category,
                source=source,
                rank=rank,
                confidence=confidence,
                now=now,
                exp=exp,
                create_person_if_missing=create_person_if_missing,
                event_ts=event_ts,
                caller_role=caller_role,
                caller_principal_id=caller_principal_id,
                require_profile_at_event=require_profile_at_event,
            )

    def _upsert_person_attribute_tx_locked(
        self,
        pref: str,
        key: str,
        val: str,
        *,
        category: str,
        source: str,
        rank: int,
        confidence: float,
        now: float,
        exp: float,
        create_person_if_missing: bool,
        event_ts: Optional[float] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        require_profile_at_event: bool = False,
    ) -> dict[str, Any]:
        role_l = str(caller_role or "admin").strip().lower()
        cpid = str(caller_principal_id or "").strip()
        person = self._resolve_person_row_locked(pref)
        if event_ts is not None and self._person_event_is_stale_locked(
            pref, person, float(event_ts), require_profile_at_event=require_profile_at_event, now=now,
        ):
            self._rollback_if_not_batched_locked()
            return {"ok": False, "rejected": "tombstoned"}
        pid = str(person["person_id"]) if person is not None else None
        create_person = pid is None
        if create_person:
            if not create_person_if_missing:
                self._rollback_if_not_batched_locked()
                return {"ok": False, "error": "person_not_found"}
            if role_l != "admin" and (not cpid or pref != cpid):
                self._rollback_if_not_batched_locked()
                return {"ok": False, "error": "forbidden_person_attribute"}
            pid = pref if (role_l != "admin" and pref == cpid) else f"p_{uuid.uuid4().hex[:10]}"
        elif role_l != "admin":
            owned = self._resolve_owned_person_ids_locked(cpid)
            if (not cpid) or (pid not in owned):
                self._rollback_if_not_batched_locked()
                return {"ok": False, "error": "forbidden_person_attribute"}
        attribute_owners = (pid, cpid) if role_l != "admin" and cpid and cpid != pid else (pid,)
        if event_ts is not None and any(
            self._person_attribute_keyword_forgotten_locked(owner, key, val, event_ts=float(event_ts), now=now)
            for owner in attribute_owners
        ):
            self._rollback_if_not_batched_locked()
            return {"ok": False, "rejected": "tombstoned", "person_id": pid, "attr_key": key}
        fp = make_tombstone_fingerprint("person_attribute", pid, key)
        tb_del_at = self._get_tombstone_deleted_at_locked(fp, now)
        if tb_del_at is not None:
            stale_vs_tombstone = (event_ts is not None) and (float(event_ts) <= float(tb_del_at) + 1e-6)
            if rank < 3 or stale_vs_tombstone:
                self._rollback_if_not_batched_locked()
                return {"ok": False, "rejected": "tombstoned", "person_id": pid, "attr_key": key}
            self._clear_tombstone_locked(fp)

        if create_person:
            self._conn.execute(
                """
                INSERT INTO person_memory (person_id, display_name, embeddings_json, aliases_json, created_at, last_seen_at, seen_count, role, last_room, owner_principal_id)
                VALUES (?, ?, '[]', '[]', ?, ?, 1, 'member', '', ?)
                """,
                (pid, pref, now, now, cpid if role_l != "admin" else ""),
            )

        existing = self._conn.execute(
            "SELECT * FROM person_attributes WHERE person_id = ? AND attr_key = ?",
            (pid, key),
        ).fetchone()
        eff_event_ts = float(event_ts) if event_ts is not None else float(now)
        if existing:
            old_rank = int(existing["authority_rank"])
            old_val = str(existing["attr_value"])
            old_cnt = int(existing["evidence_count"] or 1)
            old_sts = float(existing["source_event_ts"] or 0.0) if "source_event_ts" in existing.keys() else 0.0
            if old_rank == rank and event_ts is not None and old_sts > 0.0 and float(event_ts) < old_sts - 1e-6:
                self._rollback_if_not_batched_locked()
                return {"ok": False, "rejected": "stale_event_ts", "person_id": pid, "attr_key": key}
            if old_val == val:
                new_cnt = old_cnt + 1
                new_rank = max(old_rank, rank)
                new_status = "VERIFIED" if (new_rank >= 2 or new_cnt >= 3) else str(existing["status"])
                ver_at = now if new_status == "VERIFIED" else float(existing["verified_at"] or 0.0)
                self._conn.execute(
                    """
                    UPDATE person_attributes
                    SET authority_rank=?, status=?, confidence=MAX(confidence, ?),
                        evidence_count=?, verified_at=?, updated_at=?, conflict_value='',
                        source_event_ts=MAX(COALESCE(source_event_ts, 0.0), ?)
                    WHERE person_id=? AND attr_key=?
                    """,
                    (new_rank, new_status, min(1.0, float(confidence)), new_cnt, ver_at, now, eff_event_ts, pid, key),
                )
                self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return {"ok": True, "action": "confirmed", "person_id": pid, "attr_key": key, "status": new_status}

            # Conflicting value: guard higher authority!
            if old_rank > rank:
                self._conn.execute(
                    "UPDATE person_attributes SET conflict_value = ?, updated_at = ? WHERE person_id = ? AND attr_key = ?",
                    (val, now, pid, key),
                )
                self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return {
                    "ok": False,
                    "conflict": True,
                    "person_id": pid,
                    "attr_key": key,
                    "existing_value": old_val,
                    "proposed_value": val,
                    "existing_rank": old_rank,
                    "incoming_rank": rank,
                }
            self._record_history_locked("person_attribute", f"{pid}:{key}", old_val, val, source, rank)

        status = "VERIFIED" if rank >= 2 else "CANDIDATE"
        ver_at = now if status == "VERIFIED" else 0.0
        self._conn.execute(
            """
            INSERT INTO person_attributes
                (person_id, attr_key, attr_value, category, source, authority_rank, status, confidence,
                 evidence_count, verified_at, updated_at, expires_at, conflict_value, source_event_ts)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, '', ?)
            ON CONFLICT(person_id, attr_key) DO UPDATE SET
                attr_value=excluded.attr_value,
                category=excluded.category,
                source=excluded.source,
                authority_rank=excluded.authority_rank,
                status=excluded.status,
                confidence=excluded.confidence,
                evidence_count=1,
                verified_at=excluded.verified_at,
                updated_at=excluded.updated_at,
                expires_at=excluded.expires_at,
                conflict_value='',
                source_event_ts=CASE WHEN excluded.source_event_ts > COALESCE(person_attributes.source_event_ts, 0.0) THEN excluded.source_event_ts ELSE person_attributes.source_event_ts END
            WHERE excluded.authority_rank > person_attributes.authority_rank
               OR (excluded.authority_rank = person_attributes.authority_rank
                   AND (COALESCE(person_attributes.source_event_ts, 0.0) <= 0.0 OR excluded.source_event_ts >= COALESCE(person_attributes.source_event_ts, 0.0) - 1e-6))
            """,
            (pid, key, val, str(category or "preference"), source, rank, status, float(confidence), ver_at, now, exp, eff_event_ts),
        )
        self._bump_generation_locked()
        self._commit_if_not_batched_locked()
        return {"ok": True, "action": "upserted", "person_id": pid, "attr_key": key, "attr_value": val, "status": status}

    def forget_person_attribute(
        self,
        person_ref: str,
        attr_key: str,
        *,
        reason: str = "user_forget",
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_mem_reset_gen: Optional[int] = None,
    ) -> bool:
        key = str(attr_key or "").strip()
        if not key:
            return False
        role_l = str(caller_role or "admin").strip().lower()
        cpid = str(caller_principal_id or "").strip()
        with self._lock:
            if self._closed:
                return False
            self._begin_tx_if_needed_locked()
            try:
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return False
                pid = self._resolve_person_id_locked(person_ref)
                if not pid:
                    self._rollback_if_not_batched_locked()
                    return False
                if role_l != "admin":
                    owned = self._resolve_owned_person_ids_locked(cpid)
                    if (not cpid) or (pid not in owned):
                        self._rollback_if_not_batched_locked()
                        return False
                fp = make_tombstone_fingerprint("person_attribute", pid, key)
                self._add_tombstone_locked(fp, "person_attribute", reason=reason)
                cur = self._conn.execute(
                    "DELETE FROM person_attributes WHERE person_id = ? AND attr_key = ?",
                    (pid, key),
                )
                self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return cur.rowcount > 0
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    def _person_attribute_keyword_forgotten_locked(
        self, person_id: str, key: str, value: str, *, event_ts: float, now: float,
    ) -> bool:
        prefix = make_tombstone_fingerprint("person_attribute_kw", person_id) + "::"
        oldest_pending = self._oldest_unprocessed_inbox_ts_locked()
        active_since = None if oldest_pending is None else oldest_pending - 1e-6
        rows = self._conn.execute(
            "SELECT fingerprint FROM memory_tombstones WHERE entity_type = 'person_attribute_kw' "
            "AND SUBSTR(fingerprint, 1, ?) = ? AND deleted_at >= ? "
            "AND (expires_at >= ? OR deleted_at >= ?)",
            (len(prefix), prefix, event_ts - 1e-6, now, active_since),
        ).fetchall()
        attribute = f"{key} {value}".lower()
        return any(str(row["fingerprint"])[len(prefix):] in attribute for row in rows)

    def forget_person_attributes_matching(
        self,
        person_refs: Sequence[str],
        keywords: Sequence[str],
        *,
        reason: str = "user_forget",
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_mem_reset_gen: Optional[int] = None,
        forget_before_ts: Optional[float] = None,
    ) -> int:
        clean_kws = [str(k).strip().lower() for k in keywords if str(k or "").strip()]
        if not person_refs or not clean_kws:
            return 0
        role_l = str(caller_role or "admin").strip().lower()
        cpid = str(caller_principal_id or "").strip()
        now = time.time()
        with self._lock:
            if self._closed:
                return 0
            self._begin_tx_if_needed_locked()
            try:
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return 0
                owned = self._resolve_owned_person_ids_locked(cpid) if role_l != "admin" else set()
                target_pids: list[str] = []
                for ref in person_refs:
                    clean_ref = str(ref or "").strip()
                    pid = clean_ref if clean_ref in owned else self._resolve_person_id_locked(clean_ref)
                    if pid and pid not in target_pids:
                        if role_l != "admin" and pid not in owned:
                            continue
                        target_pids.append(pid)
                if not target_pids:
                    self._rollback_if_not_batched_locked()
                    return 0
                forget_at = time.time() if forget_before_ts is None else forget_before_ts
                for pid in target_pids:
                    for keyword in clean_kws:
                        self._add_tombstone_locked(
                            make_tombstone_fingerprint("person_attribute_kw", pid, keyword),
                            "person_attribute_kw", reason=reason, deleted_at=forget_at,
                        )
                ph = ",".join("?" for _ in target_pids)
                rows = self._conn.execute(
                    f"SELECT person_id, attr_key, attr_value FROM person_attributes "
                    f"WHERE person_id IN ({ph}) AND (expires_at = 0 OR expires_at > ?) "
                    "AND (? IS NULL OR COALESCE(NULLIF(source_event_ts, 0.0), updated_at) <= ?)",
                    (*target_pids, now, forget_before_ts, forget_before_ts),
                ).fetchall()
                deleted = 0
                for r in rows:
                    r_pid = str(r["person_id"])
                    ak = str(r["attr_key"] or "")
                    av = str(r["attr_value"] or "")
                    ablob = f"{ak} {av}".lower()
                    if ak and any(kw in ablob for kw in clean_kws):
                        fp = make_tombstone_fingerprint("person_attribute", r_pid, ak)
                        self._add_tombstone_locked(fp, "person_attribute", reason=reason, deleted_at=forget_before_ts)
                        cur = self._conn.execute(
                            "DELETE FROM person_attributes WHERE person_id = ? AND attr_key = ?",
                            (r_pid, ak),
                        )
                        deleted += int(cur.rowcount or 0)
                if deleted > 0:
                    self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return deleted
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    def list_person_attributes(self, person_ref: str, *, include_candidates: bool = True) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock:
            if self._closed:
                return []
            pid = self._resolve_person_id_locked(person_ref)
            if not pid:
                return []
            q = "SELECT * FROM person_attributes WHERE person_id = ? AND (expires_at = 0 OR expires_at > ?)"
            if not include_candidates:
                q += " AND status = 'VERIFIED'"
            q += " ORDER BY authority_rank DESC, updated_at DESC"
            rows = self._conn.execute(q, (pid, now)).fetchall()
        return [dict(r) for r in rows]

    def get_primary_owner_ref(self) -> Optional[str]:
        """Resolve canonical primary owner (explicit `role='owner'`, or sole registered person)."""
        with self._lock:
            if self._closed:
                return None
            row = self._conn.execute(
                "SELECT person_id FROM person_memory WHERE role = 'owner' ORDER BY last_seen_at DESC LIMIT 1"
            ).fetchone()
            if row:
                return str(row["person_id"])
            rows = self._conn.execute("SELECT person_id FROM person_memory ORDER BY last_seen_at DESC LIMIT 2").fetchall()
            if len(rows) == 1:
                return str(rows[0]["person_id"])
            return None

    def get_person_profile(self, person_ref: str, *, include_owner: bool = False) -> Optional[dict[str, Any]]:
        with self._lock:
            if self._closed:
                return None
            pid = self._resolve_person_id_locked(person_ref)
            if not pid:
                return None
            row = self._conn.execute("SELECT * FROM person_memory WHERE person_id = ?", (pid,)).fetchone()
            if not row:
                return None
        attrs = self.list_person_attributes(pid)
        profile = {
            "person_id": str(row["person_id"]),
            "display_name": str(row["display_name"]),
            "role": str(row["role"] or "member"),
            "last_room": str(row["last_room"] or ""),
            "last_room_observed_at": float(row["last_room_observed_at"] or 0.0),
            "last_seen_at": float(row["last_seen_at"] or 0.0),
            "seen_count": int(row["seen_count"] or 1),
            "attributes": attrs,
        }
        if include_owner:
            profile["owner_principal_id"] = str(row["owner_principal_id"] or "")
        return profile

    # ------------------------------------------------------------------
    # Domain 2: Pet Profile & Sightings
    # ------------------------------------------------------------------
    def _get_pet_locked(self, name_or_id: str) -> Optional[sqlite3.Row]:
        key = str(name_or_id or "").strip()
        if not key:
            return None
        return self._conn.execute(
            "SELECT * FROM pet_memory WHERE pet_id = ? OR LOWER(name) = LOWER(?) LIMIT 1",
            (key, key),
        ).fetchone()

    def upsert_pet(
        self,
        name: str,
        *,
        species: str = "",
        breed: str = "",
        appearance: str = "",
        favorite_spots: Optional[Sequence[str]] = None,
        forbidden_zones: Optional[Sequence[str]] = None,
        care_rules: Optional[dict[str, Any]] = None,
        source: str = "user_explicit",
        event_ts: Optional[float] = None,
        expected_mem_reset_gen: Optional[int] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> dict[str, Any]:
        clean_name = str(name or "").strip()
        if not clean_name:
            return {"ok": False, "error": "empty_pet_name"}
        rank = authority_rank_for(source)
        now = time.time()
        event_time = now if event_ts is None else float(event_ts)
        if not math.isfinite(event_time):
            return {"ok": False, "error": "invalid_pet_event_time"}
        with self._profile_write_transaction(expected_mem_reset_gen, session_write_fence) as admission_error:
            if admission_error is not None:
                return admission_error
            row = self._get_pet_locked(clean_name)
            name_for_cutoff = str(row["name"]) if row else clean_name
            tb_del_at = self._get_tombstone_deleted_at_locked(make_tombstone_fingerprint("pet", name_for_cutoff), now)
            # Only a fresh explicit write can recreate a forgotten profile. Keep the cutoff
            # after recreation so queued observations cannot update the replacement.
            if tb_del_at is not None and (event_time <= tb_del_at + 1e-6 or (row is None and rank < 3)):
                self._rollback_if_not_batched_locked()
                return {"ok": False, "rejected": "tombstoned", "name": clean_name}
            if row:
                pid = str(row["pet_id"])
                if event_time < float(row["source_event_ts"] or 0.0) - 1e-6:
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "rejected": "stale_event_ts", "pet_id": pid, "name": clean_name}
                old_rank = int(row["authority_rank"] or 1)
                if old_rank > rank and (species or breed or appearance or care_rules or forbidden_zones):
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "conflict": True, "pet_id": pid, "name": clean_name}
                cur_spots = json.loads(str(row["favorite_spots_json"] or "[]"))
                cur_forb = json.loads(str(row["forbidden_zones_json"] or "[]"))
                cur_care = json.loads(str(row["care_rules_json"] or "{}"))
                if favorite_spots is not None:
                    for s in favorite_spots:
                        if isinstance(s, str) and s.strip() and s.strip() not in cur_spots:
                            cur_spots.append(s.strip())
                if forbidden_zones is not None:
                    for z in forbidden_zones:
                        if isinstance(z, str) and z.strip() and z.strip() not in cur_forb:
                            cur_forb.append(z.strip())
                if care_rules:
                    cur_care.update(care_rules)
                self._conn.execute(
                    """
                    UPDATE pet_memory
                    SET species=CASE WHEN ?!='' THEN ? ELSE species END,
                        breed=CASE WHEN ?!='' THEN ? ELSE breed END,
                        appearance=CASE WHEN ?!='' THEN ? ELSE appearance END,
                        favorite_spots_json=?,
                        forbidden_zones_json=?,
                        care_rules_json=?,
                        source=?,
                        authority_rank=MAX(authority_rank, ?),
                        status='VERIFIED',
                        updated_at=?,
                        source_event_ts=MAX(source_event_ts, ?)
                    WHERE pet_id=?
                    """,
                    (
                        species, species, breed, breed, appearance, appearance,
                        json.dumps(cur_spots, ensure_ascii=False),
                        json.dumps(cur_forb, ensure_ascii=False),
                        json.dumps(cur_care, ensure_ascii=False),
                        source, rank, now, event_time, pid,
                    ),
                )
            else:
                pid = f"pet_{uuid.uuid4().hex[:8]}"
                self._conn.execute(
                    """
                    INSERT INTO pet_memory
                        (pet_id, name, species, breed, appearance, room_freq_json, favorite_spots_json,
                         forbidden_zones_json, care_rules_json, last_fed_at, last_seen_at, last_room,
                         source, authority_rank, status, updated_at, source_event_ts)
                    VALUES (?, ?, ?, ?, ?, '{}', ?, ?, ?, 0.0, 0.0, '', ?, ?, ?, ?, ?)
                    """,
                    (
                        pid,
                        clean_name,
                        species or "pet",
                        breed,
                        appearance,
                        json.dumps([s.strip() for s in (favorite_spots or []) if isinstance(s, str) and s.strip()], ensure_ascii=False),
                        json.dumps([z.strip() for z in (forbidden_zones or []) if isinstance(z, str) and z.strip()], ensure_ascii=False),
                        json.dumps(dict(care_rules or {}), ensure_ascii=False),
                        source,
                        rank,
                        "VERIFIED" if rank >= 2 else "CANDIDATE",
                        now,
                        event_time,
                    ),
                )
            self._bump_generation_locked()
            self._commit_if_not_batched_locked()
            return {"ok": True, "pet_id": pid, "name": clean_name}

    def record_pet_sighting(
        self,
        pet_name: str,
        room_name: str,
        *,
        summary: str = "",
        confidence: float = 0.9,
        source: str = "realtime_observation",
        ts: Optional[float] = None,
    ) -> dict[str, Any]:
        pname = str(pet_name or "").strip() or "宠物"
        room = str(room_name or "").strip()
        if not room:
            return {"ok": False, "error": "empty_room"}
        now = time.time() if ts is None else float(ts)
        if not math.isfinite(now):
            return {"ok": False, "error": "invalid_pet_event_time"}
        with self._profile_write_transaction(None, None) as error:
            if error is not None:
                return error
            row = self._get_pet_locked(pname)
            if row:
                pname = str(row["name"])
            tb_del_at = self._get_tombstone_deleted_at_locked(make_tombstone_fingerprint("pet", pname))
            if tb_del_at is not None and (row is None or now <= tb_del_at + 1e-6):
                self._rollback_if_not_batched_locked()
                return {"ok": False, "rejected": "tombstoned", "aborted": "tombstoned", "name": pname}
            if row:
                pid = str(row["pet_id"])
            else:
                # Auto-create pet record on verified sighting
                pid = f"pet_{uuid.uuid4().hex[:8]}"
                self._conn.execute(
                    """
                    INSERT INTO pet_memory
                        (pet_id, name, species, room_freq_json, last_seen_at, last_room, source, authority_rank, status, updated_at)
                    VALUES (?, ?, 'pet', '{}', ?, ?, ?, 2, 'VERIFIED', ?)
                    """,
                    (pid, pname, now, room, source, now),
                )
            freq = json.loads(str(row["room_freq_json"] or "{}")) if row else {}
            freq[room] = int(freq.get(room, 0)) + 1
            self._conn.execute(
                """
                UPDATE pet_memory
                SET room_freq_json=?,
                    last_room=CASE WHEN COALESCE(last_room, '')='' OR COALESCE(last_seen_at, 0.0) < ?
                                   THEN ? ELSE last_room END,
                    last_seen_at=MAX(COALESCE(last_seen_at, 0.0), ?),
                    updated_at=MAX(COALESCE(updated_at, 0.0), ?)
                WHERE pet_id=?
                """,
                (json.dumps(freq, ensure_ascii=False), now, room, now, now, pid),
            )
            self._conn.execute(
                """
                INSERT INTO pet_sightings (pet_id, pet_name, room_name, summary, confidence, source, ts)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (pid, pname, room, summary or f"在{room}看到{pname}", float(confidence), source, now),
            )
            self._bump_generation_locked()
            self._commit_if_not_batched_locked()
            return {"ok": True, "pet_id": pid, "pet_name": pname, "room_name": room, "room_freq": freq}

    def record_pet_fed(self, pet_name: str, *, ts: Optional[float] = None) -> bool:
        now = time.time()
        observed_at = now if ts is None else float(ts)
        if not math.isfinite(observed_at):
            return False
        with self._lock:
            if self._closed:
                return False
            self._begin_tx_if_needed_locked()
            try:
                row = self._get_pet_locked(pet_name)
                if not row:
                    self._rollback_if_not_batched_locked()
                    return False
                fp = make_tombstone_fingerprint("pet", str(row["name"]))
                tb_del_at = self._get_tombstone_deleted_at_locked(fp, now)
                if tb_del_at is not None and observed_at <= tb_del_at + 1e-6:
                    self._rollback_if_not_batched_locked()
                    return False
                result = self._conn.execute(
                    "UPDATE pet_memory SET last_fed_at = ?, updated_at = ? "
                    "WHERE pet_id = ? AND COALESCE(last_fed_at, 0.0) < ?",
                    (observed_at, now, str(row["pet_id"]), observed_at),
                )
                if result.rowcount:
                    self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return True
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    def list_pets(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute("SELECT * FROM pet_memory ORDER BY last_seen_at DESC, updated_at DESC").fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            freq = json.loads(str(r["room_freq_json"] or "{}"))
            top_rooms = [k for k, _ in sorted(freq.items(), key=lambda kv: kv[1], reverse=True)]
            out.append(
                {
                    "pet_id": str(r["pet_id"]),
                    "name": str(r["name"]),
                    "species": str(r["species"] or "pet"),
                    "breed": str(r["breed"] or ""),
                    "appearance": str(r["appearance"] or ""),
                    "room_freq": freq,
                    "top_rooms": top_rooms[:4],
                    "favorite_spots": [x for x in (json.loads(str(r["favorite_spots_json"] or "[]")) if isinstance(json.loads(str(r["favorite_spots_json"] or "[]")), list) else []) if isinstance(x, str) and x.strip()],
                    "forbidden_zones": [x for x in (json.loads(str(r["forbidden_zones_json"] or "[]")) if isinstance(json.loads(str(r["forbidden_zones_json"] or "[]")), list) else []) if isinstance(x, str) and x.strip()],
                    "care_rules": json.loads(str(r["care_rules_json"] or "{}")),
                    "last_fed_at": float(r["last_fed_at"] or 0.0),
                    "last_seen_at": float(r["last_seen_at"] or 0.0),
                    "last_room": str(r["last_room"] or ""),
                    "status": str(r["status"] or "VERIFIED"),
                }
            )
        return out

    def get_pet(self, name_or_id: str) -> Optional[dict[str, Any]]:
        key = str(name_or_id or "").strip().lower()
        for p in self.list_pets():
            if p["pet_id"].lower() == key or p["name"].lower() == key:
                return p
        return None

    def forget_pet(self, name_or_id: str, *, reason: str = "user_forget", expected_mem_reset_gen: Optional[int] = None) -> bool:
        key = str(name_or_id or "").strip()
        if not key:
            return False
        with self._lock:
            if self._closed:
                return False
            self._begin_tx_if_needed_locked()
            try:
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return False
                row = self._get_pet_locked(key)
                name = str(row["name"]) if row else key
                self._add_tombstone_locked(make_tombstone_fingerprint("pet", name), "pet", reason=reason)
                if row:
                    pid = str(row["pet_id"])
                    self._conn.execute("DELETE FROM pet_sightings WHERE pet_id = ?", (pid,))
                    self._conn.execute("DELETE FROM pet_memory WHERE pet_id = ?", (pid,))
                self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return row is not None
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    # ------------------------------------------------------------------
    # Domain 3: Spatial Stale Marks & Object Locations
    # ------------------------------------------------------------------
    def mark_room_stale(self, room_name: str, stale: bool = True, *, event_ts: Optional[float] = None) -> bool:
        room = str(room_name or "").strip()
        with self._lock:
            if self._closed:
                return False
            self._begin_tx_if_needed_locked()
            try:
                if event_ts is not None and self._room_event_predates_forget_locked(room, event_ts):
                    self._rollback_if_not_batched_locked()
                    return False
                cur = self._conn.execute(
                    "UPDATE rooms SET stale = ?, updated_at = ? WHERE name = ?",
                    (1 if stale else 0, time.time(), room),
                )
                self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return cur.rowcount > 0
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    def upsert_object_location(
        self,
        object_name: str,
        room_name: str,
        *,
        spot_detail: str = "",
        owner_person_id: str = "",
        source: str = "user_explicit",
        confidence: float = 0.9,
        event_ts: Optional[float] = None,
        expected_mem_reset_gen: Optional[int] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> dict[str, Any]:
        obj = str(object_name or "").strip()
        room = str(room_name or "").strip()
        if not obj or not room:
            return {"ok": False, "error": "invalid_object_location"}
        rank = authority_rank_for(source)
        now = time.time()
        event_time = now if event_ts is None else float(event_ts)
        if not math.isfinite(event_time):
            return {"ok": False, "error": "invalid_object_event_time"}
        with self._lock:
            if self._closed:
                return {"ok": False, "error": "store_closed"}
            self._begin_tx_if_needed_locked()
            release_session = None
            try:
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "aborted": "memory_generation_changed"}
                if session_write_fence is not None:
                    release_session = session_write_fence()
                    if release_session is None:
                        self._rollback_if_not_batched_locked()
                        return {"ok": False, "aborted": "session_reset"}
                fp = make_tombstone_fingerprint("object_location", obj)
                tb_del_at = self._get_tombstone_deleted_at_locked(fp, now)
                if tb_del_at is not None and (rank < 3 or event_time <= tb_del_at + 1e-6):
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "rejected": "tombstoned", "object_name": obj}
                existing = self._conn.execute(
                    "SELECT * FROM object_locations WHERE object_name = ?",
                    (obj,),
                ).fetchone()
                if existing:
                    stored_event_time = float(existing["source_event_ts"] or existing["updated_at"])
                    if event_time < stored_event_time - 1e-6:
                        self._rollback_if_not_batched_locked()
                        return {"ok": False, "rejected": "stale_event_ts", "object_name": obj}
                    location_changed = str(existing["room_name"]) != room or (
                        spot_detail and str(existing["spot_detail"]) != spot_detail
                    )
                    if int(existing["authority_rank"]) > rank and location_changed:
                        self._conn.execute(
                            "UPDATE object_locations SET conflict_value = ?, updated_at = ? WHERE object_name = ?",
                            (f"{room}:{spot_detail}", now, obj),
                        )
                        self._bump_generation_locked()
                        self._commit_if_not_batched_locked()
                        return {"ok": False, "conflict": True, "object_name": obj}
                if tb_del_at is not None:
                    self._clear_tombstone_locked(fp)
                status = "VERIFIED" if rank >= 2 else "CANDIDATE"
                self._conn.execute(
                    """
                    INSERT INTO object_locations
                        (object_name, room_name, spot_detail, owner_person_id, source, authority_rank, status,
                         confidence, evidence_count, verified_at, updated_at, conflict_value, source_event_ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, '', ?)
                    ON CONFLICT(object_name) DO UPDATE SET
                        room_name=excluded.room_name,
                        spot_detail=CASE
                            WHEN excluded.spot_detail != '' OR excluded.room_name != object_locations.room_name
                            THEN excluded.spot_detail ELSE object_locations.spot_detail END,
                        owner_person_id=CASE WHEN excluded.owner_person_id!='' THEN excluded.owner_person_id ELSE object_locations.owner_person_id END,
                        source=CASE WHEN excluded.authority_rank >= object_locations.authority_rank THEN excluded.source ELSE object_locations.source END,
                        authority_rank=MAX(object_locations.authority_rank, excluded.authority_rank),
                        status=CASE WHEN MAX(object_locations.authority_rank, excluded.authority_rank) >= 2 THEN 'VERIFIED' ELSE object_locations.status END,
                        confidence=MAX(object_locations.confidence, excluded.confidence),
                        evidence_count=object_locations.evidence_count+1,
                        verified_at=CASE WHEN excluded.verified_at > 0 THEN excluded.verified_at ELSE object_locations.verified_at END,
                        updated_at=excluded.updated_at,
                        conflict_value='',
                        source_event_ts=MAX(COALESCE(NULLIF(object_locations.source_event_ts, 0.0), object_locations.updated_at), excluded.source_event_ts)
                    """,
                    (obj, room, spot_detail, owner_person_id, source, rank, status, float(confidence), now if status == "VERIFIED" else 0.0, now, event_time),
                )
                self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return {"ok": True, "object_name": obj, "room_name": room, "spot_detail": spot_detail, "status": status}
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
            finally:
                if release_session is not None:
                    release_session()

    def list_object_locations(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute("SELECT * FROM object_locations ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    def forget_object_location(
        self,
        object_name: str,
        *,
        reason: str = "user_forget",
        expected_mem_reset_gen: Optional[int] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> bool:
        obj = str(object_name or "").strip()
        if not obj:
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
                if session_write_fence is not None:
                    release_session = session_write_fence()
                    if release_session is None:
                        self._rollback_if_not_batched_locked()
                        return False
                self._add_tombstone_locked(make_tombstone_fingerprint("object_location", obj), "object_location", reason=reason)
                cur = self._conn.execute("DELETE FROM object_locations WHERE object_name = ?", (obj,))
                self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return cur.rowcount > 0
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
            finally:
                if release_session is not None:
                    release_session()

    # ------------------------------------------------------------------
    # Domain 4: Scene Preferences & Last Session (activates scene_memory)
    # ------------------------------------------------------------------
    def _scene_preference_keyword_forgotten_locked(
        self, scene: str, owner_scope: str, text: str, *, event_ts: float, now: float,
    ) -> bool:
        prefixes = tuple(
            _scene_preference_keyword_prefix(scope, scene_filter)
            for scope in (owner_scope, None)
            for scene_filter in (scene, None)
        )
        oldest_pending = self._oldest_unprocessed_inbox_ts_locked()
        active_since = None if oldest_pending is None else oldest_pending - 1e-6
        rows = self._conn.execute(
            "SELECT fingerprint FROM memory_tombstones WHERE entity_type = 'scene_preference_kw' "
            "AND deleted_at >= ? AND (expires_at >= ? OR deleted_at >= ?)",
            (event_ts - 1e-6, now, active_since),
        ).fetchall()
        return any(
            fingerprint.startswith(prefix) and fingerprint[len(prefix):] in text
            for (fingerprint,) in rows
            for prefix in prefixes
        )

    def upsert_scene_preference(
        self,
        scene: str,
        pref_key: str,
        pref_value: Any,
        *,
        owner_scope: str = "global",
        room_name: str = "",
        source: str = "user_explicit",
        verified: bool = True,
        is_explicit_default: bool = True,
        confidence: float = 0.9,
        ttl_s: float = 0.0,
        event_ts: Optional[float] = None,
        expected_mem_reset_gen: Optional[int] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> dict[str, Any]:
        """Store verified per-scene preference (default location/content/playbook).

        Enforces the doc rule: temporary one-off commands must NOT overwrite long-term defaults
        (`is_explicit_default=False` and `pref_key.startswith('default_')` is rejected).
        """
        sc = str(scene or "").strip().lower()
        pk = str(pref_key or "").strip()
        scope = str(owner_scope or "global").strip()
        if not sc or not pk:
            return {"ok": False, "error": "invalid_scene_preference"}
        if pk.startswith("default_") and not is_explicit_default:
            return {"ok": False, "skipped": "temporary_override_does_not_overwrite_default"}

        rank = authority_rank_for(source)
        now = time.time()
        val_json = json.dumps(pref_value, ensure_ascii=False)
        exp = (now + float(ttl_s)) if ttl_s > 0 else 0.0
        value_room = pref_value.strip() if pk == "default_location" and isinstance(pref_value, str) else ""
        room = str(room_name or "").strip() or value_room

        eff_sp_ts = float(event_ts) if event_ts is not None else float(now)
        if not math.isfinite(eff_sp_ts):
            return {"ok": False, "error": "invalid_scene_preference_time"}
        with self._profile_write_transaction(expected_mem_reset_gen, session_write_fence) as admission_error:
            if admission_error is not None:
                return admission_error
            if event_ts is not None and any(
                self._room_event_predates_forget_locked(name, eff_sp_ts)
                for name in dict.fromkeys((room, value_room)) if name
            ):
                self._rollback_if_not_batched_locked()
                return {"ok": False, "rejected": "tombstoned", "scene": sc, "pref_key": pk}
            if event_ts is not None and pk != "last_session":
                text = f"{sc} {pk} {val_json} {room}".lower()
                if self._scene_preference_keyword_forgotten_locked(
                    sc, scope, text, event_ts=eff_sp_ts, now=now,
                ):
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "rejected": "tombstoned", "scene": sc, "pref_key": pk}
            fp = make_tombstone_fingerprint("scene_preference", sc, scope, pk)
            tb_del_at = self._get_tombstone_deleted_at_locked(fp, now)
            if tb_del_at is not None:
                stale_vs_tb = (event_ts is not None) and (float(event_ts) <= float(tb_del_at) + 1e-6)
                if rank < 3 or stale_vs_tb:
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "rejected": "tombstoned", "scene": sc, "pref_key": pk}
                self._clear_tombstone_locked(fp)

            existing = self._conn.execute(
                "SELECT * FROM scene_preferences WHERE scene=? AND owner_scope=? AND pref_key=?",
                (sc, scope, pk),
            ).fetchone()
            if existing:
                old_rank = int(existing["authority_rank"])
                old_val_json = str(existing["pref_value_json"])
                old_sp_sts = float(existing["source_event_ts"] or 0.0) if "source_event_ts" in existing.keys() else 0.0
                if old_rank == rank and event_ts is not None and old_sp_sts > 0.0 and float(event_ts) < old_sp_sts - 1e-6:
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "rejected": "stale_event_ts", "scene": sc, "pref_key": pk}
                if old_val_json != val_json and old_rank > rank:
                    self._conn.execute(
                        "UPDATE scene_preferences SET conflict_value=?, updated_at=? WHERE scene=? AND owner_scope=? AND pref_key=?",
                        (val_json, now, sc, scope, pk),
                    )
                    self._bump_generation_locked()
                    self._commit_if_not_batched_locked()
                    return {
                        "ok": False,
                        "conflict": True,
                        "scene": sc,
                        "pref_key": pk,
                        "existing": json.loads(old_val_json),
                        "proposed": pref_value,
                    }
                if old_val_json != val_json:
                    self._record_history_locked("scene_preference", f"{sc}:{scope}:{pk}", old_val_json, val_json, source, rank)

            status = "VERIFIED" if (verified and rank >= 2) else "CANDIDATE"
            ver_at = now if status == "VERIFIED" else 0.0
            self._conn.execute(
                """
                INSERT INTO scene_preferences
                    (scene, owner_scope, pref_key, pref_value_json, room_name, source, authority_rank, status,
                     confidence, evidence_count, verified_at, updated_at, expires_at, conflict_value, source_event_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, '', ?)
                ON CONFLICT(scene, owner_scope, pref_key) DO UPDATE SET
                    pref_value_json=excluded.pref_value_json,
                    room_name=CASE WHEN excluded.room_name!='' THEN excluded.room_name ELSE scene_preferences.room_name END,
                    source=CASE WHEN excluded.authority_rank >= scene_preferences.authority_rank THEN excluded.source ELSE scene_preferences.source END,
                    authority_rank=MAX(scene_preferences.authority_rank, excluded.authority_rank),
                    status=CASE WHEN MAX(scene_preferences.authority_rank, excluded.authority_rank) >= 2 THEN 'VERIFIED' ELSE scene_preferences.status END,
                    confidence=excluded.confidence,
                    evidence_count=scene_preferences.evidence_count+1,
                    verified_at=CASE WHEN excluded.verified_at>0 THEN excluded.verified_at ELSE scene_preferences.verified_at END,
                    updated_at=excluded.updated_at,
                    expires_at=excluded.expires_at,
                    conflict_value='',
                    source_event_ts=CASE WHEN excluded.source_event_ts > COALESCE(scene_preferences.source_event_ts, 0.0) THEN excluded.source_event_ts ELSE scene_preferences.source_event_ts END
                """,
                (sc, scope, pk, val_json, room, source, rank, status, float(confidence), ver_at, now, exp, eff_sp_ts),
            )
            # Mirror into legacy scene_memory table for compatibility
            self._conn.execute(
                """
                INSERT INTO scene_memory (scene, mem_key, mem_value, room_name, source, verified, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(scene, mem_key) DO UPDATE SET
                    mem_value=excluded.mem_value,
                    room_name=excluded.room_name,
                    source=excluded.source,
                    verified=excluded.verified,
                    updated_at=excluded.updated_at
                """,
                (sc, f"{scope}:{pk}", val_json, room, source, 1 if status == "VERIFIED" else 0, now),
            )
            self._bump_generation_locked()
            self._commit_if_not_batched_locked()
            return {"ok": True, "scene": sc, "owner_scope": scope, "pref_key": pk, "status": status}

    def record_scene_session(
        self,
        scene: str,
        session_data: dict[str, Any],
        *,
        owner_scope: str = "global",
        room_name: str = "",
        success: bool = True,
        event_ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Record verified last_session receipt; NEVER records failure as success playbook."""
        if not success:
            return {"ok": False, "skipped": "failed_execution_never_recorded_as_success"}
        return self.upsert_scene_preference(
            scene,
            "last_session",
            {**dict(session_data or {}), "recorded_at": round(time.time() if event_ts is None else event_ts, 2)},
            owner_scope=owner_scope,
            room_name=room_name,
            source="task_receipt",
            verified=True,
            is_explicit_default=True,
            confidence=0.95,
            event_ts=event_ts,
        )

    def get_scene_preferences(self, scene: str, *, owner_scope: str = "global") -> dict[str, Any]:
        sc = str(scene or "").strip().lower()
        scope = str(owner_scope or "global").strip()
        now = time.time()
        with self._lock:
            if self._closed:
                return {}
            rows = self._conn.execute(
                """
                SELECT * FROM scene_preferences
                WHERE scene = ? AND owner_scope IN ('global', ?)
                  AND (expires_at = 0 OR expires_at > ?)
                ORDER BY CASE WHEN owner_scope = ? THEN 1 ELSE 0 END ASC, updated_at ASC
                """,
                (sc, scope, now, scope),
            ).fetchall()
        out: dict[str, Any] = {}
        for r in rows:
            try:
                val = json.loads(str(r["pref_value_json"]))
            except Exception:
                val = str(r["pref_value_json"])
            out[str(r["pref_key"])] = {
                "value": val,
                "owner_scope": str(r["owner_scope"]),
                "room_name": str(r["room_name"] or ""),
                "source": str(r["source"]),
                "status": str(r["status"]),
                "verified_at": float(r["verified_at"] or 0.0),
                "conflict_value": str(r["conflict_value"] or ""),
            }
        return out

    def forget_scene_preference(
        self,
        scene: str,
        pref_key: str,
        *,
        owner_scope: str = "global",
        reason: str = "user_forget",
        expected_mem_reset_gen: Optional[int] = None,
    ) -> bool:
        sc = str(scene or "").strip().lower()
        pk = str(pref_key or "").strip()
        scope = str(owner_scope or "global").strip()
        with self._lock:
            if self._closed:
                return False
            self._begin_tx_if_needed_locked()
            try:
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return False
                self._add_tombstone_locked(make_tombstone_fingerprint("scene_preference", sc, scope, pk), "scene_preference", reason=reason)
                cur = self._conn.execute(
                    "DELETE FROM scene_preferences WHERE scene=? AND owner_scope=? AND pref_key=?",
                    (sc, scope, pk),
                )
                self._conn.execute(
                    "DELETE FROM scene_memory WHERE scene=? AND mem_key=?",
                    (sc, f"{scope}:{pk}"),
                )
                self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return cur.rowcount > 0
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    @staticmethod
    def extract_forget_keywords(text: str, extra: Sequence[str] = ()) -> list[str]:
        """Extract surgical subject keywords for forgetting preferences/rules without collateral wipes."""
        stopwords = {
            "我", "我的", "用户", "主人", "本人", "自己", "个人", "偏好", "饮食", "饮食偏好",
            "习惯", "记忆", "记录", "规则", "任务", "授权", "自动", "自动执行", "房间", "设备",
            "客厅", "卧室", "主卧", "次卧", "书房", "厨房", "阳台", "玄关", "餐厅",
            "之前", "以前", "刚才", "此前", "那个", "那条", "这个", "这条", "一下", "相关",
            "person", "scene", "global", "owner", "user", "user_default", "default",
            "preference", "diet", "habit", "all", "memory",
        }
        kws: list[str] = []

        def _add(tok: str) -> None:
            t = str(tok or "").strip(" ，。！？,.!?“”\"'「」『』（）()")
            if len(t) >= 2 and t.lower() not in stopwords and t not in kws:
                kws.append(t)

        u = str(text or "").strip()
        if u:
            subj = re.sub(
                r"^(?:理想同学[，,]?|小智[，,]?)?(?:帮我|请)?(?:忘掉|忘记|别再?记(?:着|住)?|不要再?记(?:着|住)?|删掉|删除|清除|撤销|取消(?:记录)?)(?:我|之前|以前|刚才|此前|那条|那个|关于)?(?:的)?",
                "",
                u,
            )
            subj = re.sub(
                r"(?:这[条个]|那[条个])?(?:饮食|个人|生活)?(?:偏好|习惯|记忆|记录|信息|规则|授权|任务)?[吧啊呀呢了。！!？?]*$",
                "",
                subj,
            ).strip(" ，。！？,.!?“”\"'「」")
            _add(subj)
            if subj.startswith("对") and len(subj) >= 4:
                _add(subj[1:])
            if subj.endswith("过敏") and len(subj) >= 4:
                _add(subj[:-2].lstrip("对"))
            if "晚上十点" in u or "22:00" in u or "22点" in u:
                _add("晚上十点")
                _add("22:00")
            if "自动关" in u:
                _add("自动关")
            if "自动开" in u or "自动打开" in u:
                _add("自动开")
                _add("自动打开")
            m_t = re.search(r"(\d{1,2}[:：]\d{2})", u)
            if m_t:
                _add(m_t.group(1).replace("：", ":"))
        for ex in extra:
            _add(ex)
        return kws

    def forget_episodes_matching(
        self,
        keywords: Sequence[str],
        *,
        owner_person_id: str = "",
        owner_display_name: str = "",
        allowed_owner_principals: Optional[Sequence[str]] = None,
        additional_owner_principal_id: str = "",
        other_person_tokens: Optional[Sequence[str]] = None,
        anonymous_only: bool = False,
        allow_anonymous_episodes: bool = True,
        expected_mem_reset_gen: Optional[int] = None,
        forget_before_ts: Optional[float] = None,
    ) -> int:
        """Forget the scoped episodes and any additional principal's owned matches."""
        clean_kws = [str(k).strip().lower() for k in keywords if str(k).strip() and len(str(k).strip()) >= 2]
        if not clean_kws:
            return 0
        own_pid = str(owner_person_id or "").strip()
        own_name = str(owner_display_name or "").strip()
        extra_owner = str(additional_owner_principal_id or "").strip()
        allow_owners = {str(x).strip() for x in (allowed_owner_principals or ()) if str(x).strip()}
        own_tokens = {t.lower() for t in (own_pid, own_name, *allow_owners) if t}
        if not allow_anonymous_episodes and not own_tokens:
            return 0
        other_toks = {str(t).strip().lower() for t in (other_person_tokens or ()) if str(t).strip()} - own_tokens

        with self._lock:
            if self._closed:
                return 0
            self._begin_tx_if_needed_locked()
            try:
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return 0
                rows = self._conn.execute(
                    "SELECT episode_id, summary, actors_json, COALESCE(owner_principal_id, '') AS owner_principal_id "
                    "FROM episodes WHERE (? IS NULL OR COALESCE(NULLIF(source_event_ts, 0.0), ts) <= ?)",
                    (forget_before_ts, forget_before_ts),
                ).fetchall()
                to_del: list[str] = []
                for r in rows:
                    summary_l = str(r["summary"] or "").lower()
                    if not any(kw in summary_l for kw in clean_kws):
                        continue
                    row_owner_pid = str(r["owner_principal_id"] or "").strip()
                    try:
                        actors_raw = json.loads(str(r["actors_json"] or "[]"))
                        if not isinstance(actors_raw, list):
                            actors_raw = []
                    except Exception:
                        actors_raw = []
                    actors_l = {str(a).strip().lower() for a in actors_raw if str(a).strip()}

                    if row_owner_pid:
                        scoped_owner = (
                            row_owner_pid in allow_owners if allow_owners else row_owner_pid.lower() in own_tokens
                        )
                        if row_owner_pid != extra_owner and (anonymous_only or not scoped_owner):
                            continue
                    elif not allow_anonymous_episodes and not actors_l:
                        continue
                    elif anonymous_only:
                        if actors_l or any(ot in summary_l for ot in other_toks):
                            continue
                    elif own_tokens:
                        if actors_l:
                            if not (actors_l & own_tokens):
                                continue
                            if (actors_l - own_tokens) & other_toks:
                                continue
                        else:
                            if any(ot in summary_l for ot in other_toks) and not any(mt in summary_l for mt in own_tokens):
                                continue
                    to_del.append(str(r["episode_id"]))

                owner_tags = set(own_tokens)
                if not owner_tags:
                    owner_tags.add("anonymous" if anonymous_only else "global")
                if extra_owner:
                    owner_tags.add(extra_owner.lower())
                forget_at = time.time() if forget_before_ts is None else forget_before_ts
                def _write_ep_tombstones() -> None:
                    for otag in sorted(owner_tags):
                        for kw_del in clean_kws:
                            fp_kw = make_tombstone_fingerprint("episode_kw", otag, kw_del)
                            self._add_tombstone_locked(
                                fp_kw, "episode_kw", reason=f"forget:{kw_del}", ttl_s=3600.0, deleted_at=forget_at,
                            )
                if not to_del:
                    _write_ep_tombstones()
                    self._commit_if_not_batched_locked()
                    return 0

                ph = ",".join("?" for _ in to_del)
                self._conn.execute(f"DELETE FROM episodes WHERE episode_id IN ({ph})", to_del)
                _write_ep_tombstones()
                if getattr(self, "_fts5_enabled", False):
                    try:
                        self._conn.execute(f"DELETE FROM episodes_fts WHERE episode_id IN ({ph})", to_del)
                    except sqlite3.OperationalError:
                        self._rebuild_fts_locked()
                self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return len(to_del)
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    def forget_scene_preferences_matching(
        self,
        keywords: Sequence[str],
        *,
        scenes: Sequence[str] = (),
        owner_scopes: Optional[Sequence[str]] = None,
        reason: str = "user_forget",
        expected_mem_reset_gen: Optional[int] = None,
        forget_before_ts: Optional[float] = None,
    ) -> int:
        clean_kws = [str(k).strip().lower() for k in keywords if str(k).strip() and len(str(k).strip()) >= 2]
        allowed_scenes = {str(s).strip().lower() for s in scenes if str(s).strip()}
        allowed_scopes = {str(s).strip() for s in (owner_scopes or ()) if str(s).strip()} if owner_scopes is not None else None
        if not clean_kws and not allowed_scenes:
            return 0
        with self._lock:
            if self._closed:
                return 0
            self._begin_tx_if_needed_locked()
            try:
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return 0
                forget_at = time.time() if forget_before_ts is None else forget_before_ts
                # Fence older queued evidence even when no matching preference exists yet.
                for scope in (sorted(allowed_scopes) if allowed_scopes is not None else [None]):
                    for scene in (sorted(allowed_scenes) if allowed_scenes else [None]):
                        prefix = _scene_preference_keyword_prefix(scope, scene)
                        for keyword in sorted(set(clean_kws)) or [""]:
                            self._add_tombstone_locked(
                                prefix + keyword, "scene_preference_kw", reason=reason, deleted_at=forget_at,
                            )
                rows = self._conn.execute(
                    "SELECT scene, owner_scope, pref_key, pref_value_json, room_name FROM scene_preferences "
                    "WHERE (? IS NULL OR COALESCE(NULLIF(source_event_ts, 0.0), updated_at) <= ?)",
                    (forget_before_ts, forget_before_ts),
                ).fetchall()
                removed = 0
                for r in rows:
                    sc = str(r["scene"] or "").strip().lower()
                    scope = str(r["owner_scope"] or "global").strip()
                    pk = str(r["pref_key"] or "").strip()
                    if pk == "last_session":
                        continue
                    if allowed_scenes and sc not in allowed_scenes:
                        continue
                    if allowed_scopes is not None and scope not in allowed_scopes:
                        continue
                    blob = f"{sc} {pk} {r['pref_value_json'] or ''} {r['room_name'] or ''}".lower()
                    if not clean_kws or any(kw in blob for kw in clean_kws):
                        self._add_tombstone_locked(
                            make_tombstone_fingerprint("scene_preference", sc, scope, pk),
                            "scene_preference",
                            reason=reason,
                            deleted_at=forget_at,
                        )
                        self._conn.execute(
                            "DELETE FROM scene_preferences WHERE scene=? AND owner_scope=? AND pref_key=?",
                            (sc, scope, pk),
                        )
                        self._conn.execute(
                            "DELETE FROM scene_memory WHERE scene=? AND mem_key=?",
                            (sc, f"{scope}:{pk}"),
                        )
                        removed += 1
                if removed > 0:
                    self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return removed
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    @contextmanager
    def forget_memory_transaction(
        self,
        *,
        expected_mem_reset_gen: Optional[int] = None,
        can_commit: Optional[Callable[[], bool]] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> Iterator[Optional[dict[str, Any]]]:
        # The daemon already owns the write transaction and the event savepoint.
        listener = None
        with self._profile_write_transaction(expected_mem_reset_gen, session_write_fence) as error:
            if error is not None:
                yield error
                return
            if can_commit is not None and not can_commit():
                self._rollback_if_not_batched_locked()
                yield {"ok": False, "aborted": "request_cancelled"}
                return
            if self._in_batch_tx:
                yield None
                return

            forgotten_person_ids: list[str] = []
            self._in_batch_tx = True
            self._pending_person_forget_ids = forgotten_person_ids
            try:
                yield None
            finally:
                self._pending_person_forget_ids = None
                self._in_batch_tx = False
            self._commit_if_not_batched_locked()
            if forgotten_person_ids:
                listener = self._begin_person_forget_notification_locked()
        self._notify_forgotten_persons(listener, tuple(forgotten_person_ids))

    def forget_matching_memory_by_text(
        self,
        text: str,
        *,
        entity: str = "",
        key: str = "",
        speaker_person_id: str = "",
        scenes: Sequence[str] = (),
        reason: str = "user_forget",
        require_resolved_speaker_if_multi: bool = True,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        allow_single_person_fallback: bool = True,
        trusted_only_speaker: bool = False,
        expected_mem_reset_gen: Optional[int] = None,
        forget_before_ts: Optional[float] = None,
        can_commit: Optional[Callable[[], bool]] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> dict[str, Any]:
        forget_scope = {"expected_mem_reset_gen": expected_mem_reset_gen, "forget_before_ts": forget_before_ts}
        kws = self.extract_forget_keywords(text, extra=(key,))
        if not kws:
            return {
                "keywords": [],
                "person_attrs_deleted": 0,
                "scene_prefs_deleted": 0,
                "episodes_deleted": 0,
                "scoped_person_id": "",
                "needs_clarification": False,
            }

        with self.forget_memory_transaction(
            expected_mem_reset_gen=expected_mem_reset_gen,
            can_commit=can_commit,
            session_write_fence=session_write_fence,
        ) as admission_error:
            if admission_error is not None:
                return {
                    "keywords": kws,
                    "person_attrs_deleted": 0,
                    "scene_prefs_deleted": 0,
                    "episodes_deleted": 0,
                    "scoped_person_id": "",
                    "needs_clarification": False,
                    **admission_error,
                }

            persons = self.list_persons()
            by_pid = {str(p.get("person_id") or ""): p for p in persons if p.get("person_id")}
            by_name = {str(p.get("display_name") or "").strip().lower(): p for p in persons if p.get("display_name")}

            def _lookup_person(ref: str) -> Optional[dict[str, Any]]:
                r = str(ref or "").strip()
                if not r or r in ("我", "本人", "主人", "用户", "owner", "user_default"):
                    return None
                if r in by_pid:
                    return by_pid[r]
                if r.lower() in by_name:
                    return by_name[r.lower()]
                with self._lock:
                    if not self._closed:
                        pid_res = self._resolve_person_id_locked(r)
                        if pid_res and pid_res in by_pid:
                            return by_pid[pid_res]
                return None

            is_admin_caller = str(caller_role or "admin").strip().lower() == "admin"
            cpid = str(caller_principal_id or "").strip()
            owned_pids: set[str] = set()
            target_person: Optional[dict[str, Any]] = None
            if not is_admin_caller:
                if not cpid:
                    return {
                        "keywords": kws,
                        "person_attrs_deleted": 0,
                        "scene_prefs_deleted": 0,
                        "episodes_deleted": 0,
                        "scoped_person_id": "",
                        "needs_clarification": True,
                    }
                owned_pids = self.resolve_owned_person_ids(cpid)
                owned_persons = [p for p in persons if str(p.get("person_id") or "") in owned_pids]
                ent_clean = str(entity or "").strip()
                if ent_clean:
                    for p in owned_persons:
                        if str(p.get("person_id") or "") == ent_clean or str(p.get("display_name") or "").strip().lower() == ent_clean.lower():
                            target_person = p
                            break
                if target_person is None and speaker_person_id and str(speaker_person_id).strip() in owned_pids:
                    target_person = by_pid.get(str(speaker_person_id).strip())
                if target_person is None and cpid in by_pid:
                    target_person = by_pid[cpid]
                if target_person is None and owned_persons:
                    target_person = owned_persons[0]
            elif trusted_only_speaker:
                target_person = by_pid.get(cpid) or _lookup_person(speaker_person_id)
            else:
                target_person = _lookup_person(entity) or _lookup_person(speaker_person_id)
            if allow_single_person_fallback and is_admin_caller and (not trusted_only_speaker) and target_person is None and len(persons) == 1 and str(entity or "").strip() in ("", "我", "本人", "主人", "用户", "owner", "user_default"):
                target_person = persons[0]

            pattr_del = 0
            sp_del = 0
            ep_del = 0
            needs_clarification = False
            scoped_pid = str((target_person or {}).get("person_id") or "")
            scoped_name = str((target_person or {}).get("display_name") or "")

            all_person_tokens: list[str] = []
            for p in persons:
                if p.get("person_id"):
                    all_person_tokens.append(str(p["person_id"]))
                if p.get("display_name"):
                    all_person_tokens.append(str(p["display_name"]))

            if not is_admin_caller:
                canonical_keys = sorted({k for k in ({cpid, scoped_pid} | owned_pids) if k})
                if reason != "autonomy_revoke":
                    pattr_del = self.forget_person_attributes_matching(
                        sorted(owned_pids),
                        kws,
                        reason=reason,
                        caller_role=caller_role,
                        caller_principal_id=cpid,
                        **forget_scope,
                    )
                sp_del = self.forget_scene_preferences_matching(
                    kws, scenes=scenes, owner_scopes=canonical_keys, reason=reason, **forget_scope,
                )
                ep_del = self.forget_episodes_matching(
                    kws,
                    owner_person_id=(scoped_pid or cpid),
                    owner_display_name=scoped_name,
                    allowed_owner_principals=canonical_keys,
                    other_person_tokens=all_person_tokens,
                    allow_anonymous_episodes=False,
                    **forget_scope,
                )
                return {
                    "keywords": kws,
                    "person_attrs_deleted": pattr_del,
                    "scene_prefs_deleted": sp_del,
                    "episodes_deleted": ep_del,
                    "scoped_person_id": scoped_pid or cpid,
                    "needs_clarification": False,
                }

            if reason == "autonomy_revoke":
                allowed_sp_scopes = ["global", scoped_pid] if scoped_pid else ["global"]
                sp_del = self.forget_scene_preferences_matching(
                    kws, scenes=scenes, owner_scopes=allowed_sp_scopes, reason=reason, **forget_scope,
                )
                ep_del = self.forget_episodes_matching(
                    kws,
                    owner_person_id=scoped_pid,
                    owner_display_name=scoped_name,
                    other_person_tokens=all_person_tokens,
                    anonymous_only=(not scoped_pid and len(persons) >= 1),
                    **forget_scope,
                )
                return {
                    "keywords": kws,
                    "person_attrs_deleted": 0,
                    "scene_prefs_deleted": sp_del,
                    "episodes_deleted": ep_del,
                    "scoped_person_id": scoped_pid,
                    "needs_clarification": False,
                }

            if target_person is not None:
                pattr_del += self.forget_person_attributes_matching(
                    [scoped_pid],
                    kws,
                    reason=reason,
                    caller_role=caller_role,
                    caller_principal_id=caller_principal_id,
                    **forget_scope,
                )
                sp_scopes = [scoped_pid, "global"] if len(persons) <= 1 else [scoped_pid]
                sp_del = self.forget_scene_preferences_matching(
                    kws, scenes=scenes, owner_scopes=sp_scopes, reason=reason, **forget_scope,
                )
                ep_del = self.forget_episodes_matching(
                    kws,
                    owner_person_id=scoped_pid,
                    owner_display_name=scoped_name,
                    allowed_owner_principals=[k for k in (scoped_pid, cpid) if k] or None,
                    other_person_tokens=all_person_tokens,
                    anonymous_only=False,
                    **forget_scope,
                )
            elif (len(persons) >= 2 and require_resolved_speaker_if_multi) or (len(persons) >= 1 and (trusted_only_speaker or (not allow_single_person_fallback))):
                matched_owners: set[str] = set()
                for p_it in persons:
                    pid_i = str(p_it.get("person_id") or "")
                    for attr in self.list_person_attributes(pid_i, include_candidates=True):
                        ablob = f"{attr.get('attr_key') or ''} {attr.get('attr_value') or ''}".lower()
                        if any(kw.lower() in ablob for kw in kws):
                            matched_owners.add(pid_i)
                needs_clarification = bool(matched_owners) or True
                ep_del = self.forget_episodes_matching(
                    kws,
                    additional_owner_principal_id=cpid,
                    other_person_tokens=all_person_tokens,
                    anonymous_only=True,
                    **forget_scope,
                )
            else:
                sp_del = self.forget_scene_preferences_matching(
                    kws, scenes=scenes, owner_scopes=["global"], reason=reason, **forget_scope,
                )
                ep_del = self.forget_episodes_matching(
                    kws, additional_owner_principal_id=cpid, other_person_tokens=all_person_tokens, **forget_scope,
                )

            return {
                "keywords": kws,
                "person_attrs_deleted": pattr_del,
                "scene_prefs_deleted": sp_del,
                "episodes_deleted": ep_del,
                "scoped_person_id": scoped_pid,
                "needs_clarification": needs_clarification,
            }

    # ------------------------------------------------------------------
    # Domain 5: Episodic Event Stream (+ FTS5)
    # ------------------------------------------------------------------
    def add_episode(
        self,
        summary: str,
        *,
        kind: str = "observation",
        room_name: str = "",
        actors: Optional[Sequence[str]] = None,
        pets: Optional[Sequence[str]] = None,
        importance: float = 0.5,
        source: str = "realtime_observation",
        ts: Optional[float] = None,
        ttl_s: float = 14 * 86400.0,
        source_event_ts: Optional[float] = None,
        expected_mem_reset_gen: Optional[int] = None,
        owner_principal_id: str = "",
    ) -> str:
        clean_sum = str(summary or "").strip()
        if not clean_sum:
            return ""
        now = time.time() if ts is None else float(ts)
        event_time = now if source_event_ts is None else float(source_event_ts)
        if not math.isfinite(event_time):
            return ""
        eid = f"ep_{uuid.uuid4().hex[:10]}"
        actors_list = [str(a).strip() for a in (actors or []) if str(a).strip()]
        pets_list = [str(p).strip() for p in (pets or []) if str(p).strip()]
        eff_owner_pid = str(owner_principal_id or "").strip()
        exp = (now + float(ttl_s)) if ttl_s > 0 else 0.0

        with self._lock:
            if self._closed:
                return ""
            self._begin_tx_if_needed_locked()
            try:
                if expected_mem_reset_gen is not None and not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return ""
                if source_event_ts is not None:
                    sum_low = clean_sum.lower()
                    now_tb = time.time()
                    min_inb = self._oldest_unprocessed_inbox_ts_locked()
                    if min_inb is not None:
                        tb_rows = self._conn.execute(
                            "SELECT fingerprint, deleted_at FROM memory_tombstones WHERE entity_type = 'episode_kw' AND (expires_at > ? OR deleted_at >= ?)",
                            (now_tb, float(min_inb) - 1e-6),
                        ).fetchall()
                    else:
                        tb_rows = self._conn.execute(
                            "SELECT fingerprint, deleted_at FROM memory_tombstones WHERE entity_type = 'episode_kw' AND expires_at > ?",
                            (now_tb,),
                        ).fetchall()
                    owner_tokens = {eff_owner_pid.lower()} if eff_owner_pid else {a.lower() for a in actors_list}
                    for tbr in tb_rows:
                        parts = str(tbr["fingerprint"] or "").split("::")
                        if len(parts) >= 3:
                            tb_owner, tb_kw = parts[1], "::".join(parts[2:])
                            owner_match = (tb_owner == "global") or (tb_owner in owner_tokens) or (tb_owner == "anonymous" and not owner_tokens)
                            if owner_match and tb_kw and tb_kw in sum_low and event_time <= float(tbr["deleted_at"]) + 1e-6:
                                self._rollback_if_not_batched_locked()
                                return ""
                self._conn.execute(
                    """
                    INSERT INTO episodes
                        (episode_id, ts, kind, room_name, actors_json, pets_json, summary, importance,
                         source, compacted, expires_at, owner_principal_id, source_event_ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                    """,
                    (
                        eid, now, str(kind), str(room_name or ""),
                        json.dumps(actors_list, ensure_ascii=False),
                        json.dumps(pets_list, ensure_ascii=False),
                        clean_sum, float(importance), str(source), exp, eff_owner_pid, event_time,
                    ),
                )
                if getattr(self, "_fts5_enabled", False):
                    try:
                        self._conn.execute(
                            "INSERT INTO episodes_fts (episode_id, summary, room_name, actors, pets) VALUES (?, ?, ?, ?, ?)",
                            (eid, clean_sum, str(room_name or ""), " ".join(actors_list), " ".join(pets_list)),
                        )
                    except sqlite3.OperationalError:
                        self._rebuild_fts_locked()
                self._bump_generation_locked()
                self._commit_if_not_batched_locked()
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
        return eid

    @staticmethod
    def _episode_row_authorized(
        r: Any,
        *,
        allow_owners: Optional[set[str]],
        allow_acts: Optional[set[str]],
    ) -> bool:
        if allow_owners is None and allow_acts is None:
            return True
        row_owner = str(r["owner_principal_id"] or "").strip() if "owner_principal_id" in r.keys() else ""
        if row_owner:
            if allow_owners:
                return row_owner in allow_owners
            return row_owner.lower() in (allow_acts or set())
        try:
            acts = {str(a).strip().lower() for a in json.loads(str(r["actors_json"] or "[]")) if str(a).strip()}
        except Exception:
            acts = set()
        return bool(acts & (allow_acts or set()))

    def list_recent_episodes(
        self,
        *,
        limit: int = 10,
        room_name: str = "",
        kind: str = "",
        allowed_actors: Optional[Sequence[str]] = None,
        allowed_owner_principals: Optional[Sequence[str]] = None,
    ) -> list[dict[str, Any]]:
        now = time.time()
        allow_owners = {str(a).strip() for a in allowed_owner_principals if str(a).strip()} if allowed_owner_principals is not None else None
        allow_acts = {str(a).strip().lower() for a in allowed_actors if str(a).strip()} if allowed_actors is not None else None
        if (allow_owners is not None and not allow_owners) and (allow_acts is not None and not allow_acts):
            return []
        if allow_acts is not None and not allow_acts and allow_owners is None:
            return []
        with self._lock:
            if self._closed:
                return []
            clauses = ["compacted = 0", "(expires_at = 0 OR expires_at > ?)"]
            params: list[Any] = [now]
            if room_name:
                clauses.append("room_name = ?")
                params.append(room_name)
            if kind:
                clauses.append("kind = ?")
                params.append(kind)
            if allow_owners is not None or allow_acts is not None:
                own_list = sorted(allow_owners) if allow_owners is not None else sorted(allow_acts or set())
                act_list = sorted(allow_acts or set())
                own_cond = "1=0"
                act_cond = "1=0"
                sub_params: list[Any] = []
                if own_list:
                    ph_o = ",".join("?" for _ in own_list)
                    own_cond = f"(COALESCE(owner_principal_id, '') != '' AND LOWER(owner_principal_id) IN ({ph_o}))"
                    sub_params.extend(o.lower() for o in own_list)
                if act_list:
                    ph_a = ",".join("?" for _ in act_list)
                    act_cond = f"(COALESCE(owner_principal_id, '') = '' AND EXISTS (SELECT 1 FROM json_each(episodes.actors_json) WHERE LOWER(TRIM(CAST(json_each.value AS TEXT))) IN ({ph_a})))"
                    sub_params.extend(act_list)
                clauses.append(f"({own_cond} OR {act_cond})")
                params.extend(sub_params)
            eff_lim = max(1, int(limit))
            params.append(eff_lim)
            rows = self._conn.execute(
                f"SELECT * FROM episodes WHERE {' AND '.join(clauses)} ORDER BY ts DESC LIMIT ?",
                params,
            ).fetchall()
            if allow_owners is not None or allow_acts is not None:
                rows = [r for r in rows if self._episode_row_authorized(r, allow_owners=allow_owners, allow_acts=allow_acts)][:eff_lim]
        return [
            {
                "episode_id": str(r["episode_id"]),
                "ts": float(r["ts"]),
                "kind": str(r["kind"]),
                "room_name": str(r["room_name"] or ""),
                "actors": json.loads(str(r["actors_json"] or "[]")),
                "pets": json.loads(str(r["pets_json"] or "[]")),
                "summary": str(r["summary"]),
                "importance": float(r["importance"]),
                "source": str(r["source"]),
                "owner_principal_id": str(r["owner_principal_id"] or "") if "owner_principal_id" in r.keys() else "",
            }
            for r in rows
        ]

    def search_episodes(
        self,
        query: str,
        *,
        limit: int = 5,
        allowed_actors: Optional[Sequence[str]] = None,
        allowed_owner_principals: Optional[Sequence[str]] = None,
    ) -> list[dict[str, Any]]:
        q = str(query or "").strip()
        if not q:
            return self.list_recent_episodes(limit=limit, allowed_actors=allowed_actors, allowed_owner_principals=allowed_owner_principals)
        allow_owners = {str(a).strip() for a in allowed_owner_principals if str(a).strip()} if allowed_owner_principals is not None else None
        allow_acts = {str(a).strip().lower() for a in allowed_actors if str(a).strip()} if allowed_actors is not None else None
        if (allow_owners is not None and not allow_owners) and (allow_acts is not None and not allow_acts):
            return []
        if allow_acts is not None and not allow_acts and allow_owners is None:
            return []
        now = time.time()
        tokens = [tok for tok in re.findall(r"[\u4e00-\u9fff]{1,4}|[A-Za-z0-9_]+", q) if tok]
        eff_lim = max(1, int(limit))
        with self._lock:
            if self._closed:
                return []
            acl_sql = ""
            acl_params: list[Any] = []
            if allow_owners is not None or allow_acts is not None:
                own_list = sorted(allow_owners) if allow_owners is not None else sorted(allow_acts or set())
                act_list = sorted(allow_acts or set())
                own_cond = "1=0"
                act_cond = "1=0"
                if own_list:
                    ph_o = ",".join("?" for _ in own_list)
                    own_cond = f"(COALESCE(episodes.owner_principal_id, '') != '' AND LOWER(episodes.owner_principal_id) IN ({ph_o}))"
                    acl_params.extend(o.lower() for o in own_list)
                if act_list:
                    ph_a = ",".join("?" for _ in act_list)
                    act_cond = f"(COALESCE(episodes.owner_principal_id, '') = '' AND EXISTS (SELECT 1 FROM json_each(episodes.actors_json) WHERE LOWER(TRIM(CAST(json_each.value AS TEXT))) IN ({ph_a})))"
                    acl_params.extend(act_list)
                acl_sql = f"({own_cond} OR {act_cond})"

            rows: list[Any] = []
            if getattr(self, "_fts5_enabled", False) and tokens:
                fts_expr = " OR ".join(f'"{t}"' for t in tokens[:8])
                fts_clauses = ["f.episodes_fts MATCH ?", "(e.expires_at = 0 OR e.expires_at > ?)"]
                fts_params: list[Any] = [fts_expr, now]
                if acl_sql:
                    fts_clauses.append(acl_sql.replace("episodes.", "e."))
                    fts_params.extend(acl_params)
                fts_params.append(eff_lim)
                try:
                    rows = self._conn.execute(
                        f"SELECT e.* FROM episodes e JOIN episodes_fts f ON f.episode_id = e.episode_id "
                        f"WHERE {' AND '.join(fts_clauses)} ORDER BY e.importance DESC, e.ts DESC LIMIT ?",
                        fts_params,
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = []
            if not rows:
                like_clauses = []
                params: list[Any] = [now]
                for tok in (tokens[:6] or [q]):
                    like_clauses.append("(summary LIKE ? OR room_name LIKE ? OR actors_json LIKE ? OR pets_json LIKE ?)")
                    pat = f"%{tok}%"
                    params.extend([pat, pat, pat, pat])
                like_sql = f"(expires_at=0 OR expires_at>?) AND ({' OR '.join(like_clauses)})"
                if acl_sql:
                    like_sql += f" AND {acl_sql}"
                    params.extend(acl_params)
                params.append(eff_lim)
                rows = self._conn.execute(
                    f"SELECT * FROM episodes WHERE {like_sql} ORDER BY importance DESC, ts DESC LIMIT ?",
                    params,
                ).fetchall()
            if allow_owners is not None or allow_acts is not None:
                rows = [r for r in rows if self._episode_row_authorized(r, allow_owners=allow_owners, allow_acts=allow_acts)][:eff_lim]
        return [
            {
                "episode_id": str(r["episode_id"]),
                "ts": float(r["ts"]),
                "kind": str(r["kind"]),
                "room_name": str(r["room_name"] or ""),
                "actors": json.loads(str(r["actors_json"] or "[]")),
                "pets": json.loads(str(r["pets_json"] or "[]")),
                "summary": str(r["summary"]),
                "importance": float(r["importance"]),
                "owner_principal_id": str(r["owner_principal_id"] or "") if "owner_principal_id" in r.keys() else "",
            }
            for r in rows
        ]

    def compact_old_episodes(self, *, max_raw_keep: int = 80, min_age_s: float = 3600.0) -> int:
        """Delete expired episodes and mark old low-importance episodes compacted."""
        now = time.time()
        with self._lock:
            if self._closed:
                return 0
            self._begin_tx_if_needed_locked()
            try:
                cur1 = self._conn.execute("DELETE FROM episodes WHERE expires_at > 0 AND expires_at < ?", (now,))
                cur2 = self._conn.execute(
                    """
                    DELETE FROM episodes
                    WHERE ts < ? AND importance < 0.7 AND episode_id NOT IN (
                        SELECT episode_id FROM episodes ORDER BY ts DESC LIMIT ?
                    )
                    """,
                    (now - float(min_age_s), max(10, int(max_raw_keep))),
                )
                removed = int((cur1.rowcount or 0) + (cur2.rowcount or 0))
                if removed > 0 and getattr(self, "_fts5_enabled", False):
                    try:
                        self._conn.execute("DELETE FROM episodes_fts WHERE episode_id NOT IN (SELECT episode_id FROM episodes)")
                    except sqlite3.OperationalError:
                        self._rebuild_fts_locked()
                if removed > 0:
                    self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                return removed
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    # ------------------------------------------------------------------
    # Domain 6: Persistent Reminders, Autonomy Grants & Proactive Log
    # ------------------------------------------------------------------
    def has_committed_reminder_operation(
        self, operation_id: str, *, caller_role: str, caller_principal_id: str,
    ) -> bool:
        """Check the durable receipt even while the reminder worker is still returning."""
        if not operation_id:
            return False
        reminder_id = _reminder_operation_row_id(operation_id, caller_role, caller_principal_id)
        with self._lock:
            return not self._closed and self._conn.execute(
                "SELECT 1 FROM reminders WHERE reminder_id = ?", (reminder_id,),
            ).fetchone() is not None

    def add_reminder(
        self,
        title: str,
        time_text: str = "",
        *,
        due_at: Optional[float] = None,
        repeat_rule: str = "",
        target_person_id: str = "",
        room_name: str = "",
        now: Optional[float] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_mem_reset_gen: Optional[int] = None,
        operation_id: str = "",
        can_commit: Optional[Callable[[], bool]] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> dict[str, Any]:
        repeat_rule = str(repeat_rule or "").strip()
        if repeat_rule.lower() not in ("", "daily", "每天"):
            return {"ok": False, "error": "unsupported_reminder_recurrence"}
        t = time.time() if now is None else float(now)
        try:
            due = float(due_at) if due_at is not None else parse_due_timestamp(time_text, now=t)
        except (TypeError, ValueError, OverflowError):
            due = None
        if due is not None and not math.isfinite(due):
            due = None
        if due is None and not operation_id:
            return {"ok": False, "error": "invalid_reminder_time"}
        clean_title = str(title or "定时提醒").strip()
        role_l = str(caller_role or "admin").strip().lower()
        cpid = str(caller_principal_id or "").strip()
        if operation_id:
            rid = _reminder_operation_row_id(operation_id, role_l, cpid)
        else:
            rid = f"rem_{uuid.uuid4().hex[:8]}"
        eff_target = str(target_person_id or "").strip()
        eff_owner = cpid if (role_l != "admin" and cpid) else eff_target
        if role_l != "admin" and not eff_target and cpid:
            eff_target = cpid
        with self._lock:
            if self._closed:
                return {"ok": False, "error": "store_closed"}
            self._begin_tx_if_needed_locked()
            release_session = None
            try:
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "aborted": "memory_generation_changed"}
                if role_l != "admin" and eff_target:
                    owned = self._resolve_owned_person_ids_locked(cpid)
                    if not cpid or eff_target not in owned:
                        self._rollback_if_not_batched_locked()
                        return {"ok": False, "error": "forbidden_reminder_target"}
                if can_commit is not None and not can_commit():
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "error": "reminder_create_cancelled"}
                if session_write_fence is not None:
                    release_session = session_write_fence()
                    if release_session is None:
                        self._rollback_if_not_batched_locked()
                        return {"ok": False, "error": "reminder_create_cancelled"}
                existing = self._conn.execute(
                    "SELECT title, time_text, due_at, repeat_rule, status, created_at FROM reminders WHERE reminder_id = ?",
                    (rid,),
                ).fetchone() if operation_id else None
                if existing is None:
                    if due is None:
                        self._rollback_if_not_batched_locked()
                        return {"ok": False, "error": "invalid_reminder_time"}
                    self._conn.execute(
                        """
                        INSERT INTO reminders (reminder_id, title, time_text, due_at, repeat_rule, target_person_id, room_name, status, created_at, fired_at, owner_principal_id)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, 0.0, ?)
                        """,
                        (rid, clean_title, str(time_text or ""), due, str(repeat_rule or ""), eff_target, str(room_name or ""), t, eff_owner),
                    )
                    if can_commit is not None and not can_commit():
                        self._rollback_if_not_batched_locked()
                        return {"ok": False, "error": "reminder_create_cancelled"}
                    self._autonomy_grant_version = int(getattr(self, "_autonomy_grant_version", 0)) + 1
                    self._bump_generation_locked()
                else:
                    existing = dict(existing)
                    original_time = float(existing.pop("created_at"))
                    previous_key = reminder_operation_key(
                        existing["title"], existing["time_text"], existing["repeat_rule"], now=original_time,
                    )
                    retry_key = reminder_operation_key(clean_title, str(time_text or ""), repeat_rule, now=original_time)
                    if previous_key != retry_key or (due_at is not None and due != existing["due_at"]):
                        self._rollback_if_not_batched_locked()
                        return {"ok": False, "error": "reminder_operation_mismatch"}
                self._commit_if_not_batched_locked()
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
            finally:
                if release_session is not None:
                    release_session()
        return {
            "grant_version": self.get_autonomy_grant_version(),
            "ok": True,
            "id": rid,
            "reminder_id": rid,
            **(dict(existing) if existing is not None else {
                "title": clean_title,
                "time_text": str(time_text or ""),
                "due_at": due,
                "repeat_rule": str(repeat_rule or ""),
                "status": "ACTIVE",
            }),
        }

    def list_reminders(self, *, status: str = "ACTIVE", caller_role: str = "admin", caller_principal_id: str = "") -> list[dict[str, Any]]:
        role_l = str(caller_role or "admin").strip().lower()
        cpid = str(caller_principal_id or "").strip()
        with self._lock:
            if self._closed:
                return []
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM reminders WHERE status = ? ORDER BY due_at ASC",
                    (status,),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM reminders ORDER BY due_at ASC").fetchall()
            owned = self._resolve_owned_person_ids_locked(cpid) if (role_l != "admin" and cpid) else set()
        out = [
            {**{key: r[key] for key in r.keys() if key not in ("delivery_claim_id", "delivery_claim_until")},
             "id": str(r["reminder_id"])}
            for r in rows
        ]
        if role_l == "admin":
            return out
        return [
            r for r in out
            if (
                (str(r.get("owner_principal_id") or "") in owned)
                or (str(r.get("target_person_id") or "") in owned)
                or (not r.get("owner_principal_id") and not r.get("target_person_id"))
            )
        ]

    def cancel_reminder(
        self,
        reminder_id: str = "",
        title: str = "",
        *,
        time_text: str = "",
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_mem_reset_gen: Optional[int] = None,
        can_commit: Optional[Callable[[], bool]] = None,
        require_unique: bool = False,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> dict[str, Any]:
        """Cancel matching reminders under the optional request and session fences."""
        rid = str(reminder_id or "").strip()
        t_kw = str(title or "").strip()
        schedule = str(time_text or "").strip() if not rid else ""
        clock = _REMINDER_CLOCK_PAT.fullmatch(schedule)
        due_at = None
        clock_time = None
        delay = None
        if schedule:
            try:
                if clock:
                    due = parse_due_timestamp(schedule, allow_elapsed=True)
                    if clock["day"] in _REMINDER_EXPLICIT_DAYS:
                        due_at = due
                    else:
                        clock_time = datetime.datetime.fromtimestamp(due).time()
                elif _REMINDER_DURATION_PAT.fullmatch(schedule):
                    delay = parse_due_timestamp(schedule, now=0.0)
                else:
                    raise ValueError("invalid_reminder_time")
            except ValueError:
                return {"ok": False, "removed": 0, "error": "invalid_reminder_time"}
        role_l = str(caller_role or "admin").strip().lower()
        cpid = str(caller_principal_id or "").strip()
        with self._lock:
            if self._closed:
                return {"ok": False, "removed": 0}
            self._begin_tx_if_needed_locked()
            release_session = None
            savepoint_open = False
            prior_pending = self._pending_shared_gen
            try:
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "removed": 0, "aborted": "memory_generation_changed"}
                owner_clause = ""
                owner_params: list[Any] = []
                if role_l != "admin":
                    owned = sorted(self._resolve_owned_person_ids_locked(cpid))
                    if not owned:
                        self._rollback_if_not_batched_locked()
                        return {"ok": False, "removed": 0, "error": "forbidden_reminder_cancel"}
                    ph = ",".join("?" for _ in owned)
                    owner_clause = f" AND (COALESCE(owner_principal_id, '') IN ({ph}) OR COALESCE(target_person_id, '') IN ({ph}))"
                    owner_params = [*owned, *owned]
                if rid:
                    selector = f"reminder_id = ? AND status = 'ACTIVE'{owner_clause}"
                    sel_p = (rid, *owner_params)
                elif t_kw:
                    selector = f"instr(lower(title), lower(?)) > 0 AND status = 'ACTIVE'{owner_clause}"
                    sel_p = (t_kw, *owner_params)
                else:
                    selector = f"status = 'ACTIVE'{owner_clause}"
                    sel_p = tuple(owner_params)
                candidates = self._conn.execute(
                    f"SELECT reminder_id, due_at, time_text FROM reminders WHERE {selector}", sel_p,
                ).fetchall()
                removed_ids = []
                for reminder_id, candidate_due, candidate_time in candidates:
                    if not reminder_id or (due_at is not None and not due_at <= candidate_due < due_at + 60.0):
                        continue
                    if clock_time is not None:
                        local_time = datetime.datetime.fromtimestamp(candidate_due).time()
                        if (local_time.hour, local_time.minute) != (clock_time.hour, clock_time.minute):
                            continue
                    if delay is not None:
                        stored = str(candidate_time or "").strip()
                        if not _REMINDER_DURATION_PAT.fullmatch(stored):
                            continue
                        try:
                            if not math.isclose(parse_due_timestamp(stored, now=0.0), delay):
                                continue
                        except ValueError:
                            continue
                    removed_ids.append(str(reminder_id))
                if require_unique and len(removed_ids) != 1:
                    self._rollback_if_not_batched_locked()
                    return {
                        "ok": False, "removed": 0,
                        "error": "ambiguous_reminder" if removed_ids else "reminder_not_found",
                    }
                if can_commit is not None and not can_commit():
                    self._rollback_if_not_batched_locked()
                    return {"ok": False, "removed": 0, "aborted": "request_cancelled"}
                if session_write_fence is not None:
                    release_session = session_write_fence()
                    if release_session is None:
                        self._rollback_if_not_batched_locked()
                        return {"ok": False, "removed": 0, "aborted": "request_cancelled"}
                # A writer running inside a batch can undo its own change without discarding the batch.
                if self._in_batch_tx and can_commit is not None:
                    self._conn.execute("SAVEPOINT cancel_reminder")
                    savepoint_open = True
                if schedule:
                    cur = self._conn.executemany(
                        f"UPDATE reminders SET status = 'CANCELLED' WHERE reminder_id = ? AND {selector}",
                        [(item_id, *sel_p) for item_id in removed_ids],
                    )
                else:
                    cur = self._conn.execute(f"UPDATE reminders SET status = 'CANCELLED' WHERE {selector}", sel_p)
                removed = int(cur.rowcount or 0)
                if removed:
                    self._bump_generation_locked()
                if can_commit is not None and not can_commit():
                    if savepoint_open:
                        self._conn.execute("ROLLBACK TO cancel_reminder")
                        self._conn.execute("RELEASE cancel_reminder")
                    self._rollback_if_not_batched_locked()
                    self._pending_shared_gen = prior_pending
                    return {"ok": False, "removed": 0, "aborted": "request_cancelled"}
                if savepoint_open:
                    self._conn.execute("RELEASE cancel_reminder")
                self._commit_if_not_batched_locked()
            except Exception:
                if savepoint_open:
                    self._conn.execute("ROLLBACK TO cancel_reminder")
                    self._conn.execute("RELEASE cancel_reminder")
                self._rollback_if_not_batched_locked()
                self._pending_shared_gen = prior_pending
                raise
            else:
                for removed_id in removed_ids:
                    cancelled = self._reminder_delivery_cancellations.get(removed_id)
                    if cancelled is not None:
                        cancelled.set()
            finally:
                if release_session is not None:
                    release_session()
        return {
            "ok": True,
            "removed": removed,
            "removed_ids": removed_ids,
            "remaining": self.list_reminders(status="ACTIVE", caller_role=caller_role, caller_principal_id=caller_principal_id),
        }

    def _finish_reminder_occurrence_locked(self, reminder: Any, fired_at: float) -> None:
        repeat = str(reminder["repeat_rule"] or "").strip().lower()
        if repeat in ("daily", "每天"):
            old_due = float(reminder["due_at"])
            next_due = old_due + max(1, int((fired_at - old_due) // 86400.0) + 1) * 86400.0
            self._conn.execute(
                "UPDATE reminders SET due_at = ?, fired_at = ?, delivery_claim_id = '', delivery_claim_until = 0 "
                "WHERE reminder_id = ?", (next_due, fired_at, reminder["reminder_id"]),
            )
        else:
            self._conn.execute(
                "UPDATE reminders SET status = 'FIRED', fired_at = ?, delivery_claim_id = '', delivery_claim_until = 0 "
                "WHERE reminder_id = ?", (fired_at, reminder["reminder_id"]),
            )

    def claim_due_reminders(
        self, now: Optional[float] = None, *, allowed_owner_ids: Optional[set[str]] = None,
        for_delivery: bool = False, limit: Optional[int] = None,
        defer_until_publication: bool = False,
    ) -> list[dict[str, Any]]:
        """Reserve due occurrences for delivery, or consume them immediately for legacy callers."""
        t = time.time() if now is None else float(now)
        with self._lock:
            if self._closed:
                return []
            self._begin_tx_if_needed_locked()
            try:
                rows = self._conn.execute(
                    "SELECT * FROM reminders WHERE status = 'ACTIVE' AND due_at <= ? "
                    "AND delivery_claim_until <= ? ORDER BY due_at ASC",
                    (t, t),
                ).fetchall()
                due = []
                new_leases = []
                for row in rows:
                    reminder_id = str(row["reminder_id"])
                    if reminder_id in self._leased_reminder_dispatches:
                        continue
                    owner = str(row["owner_principal_id"] or row["target_person_id"] or "").strip()
                    if allowed_owner_ids is not None and owner and owner not in allowed_owner_ids:
                        continue
                    if limit is not None and len(due) >= limit:
                        break
                    item = {key: row[key] for key in row.keys() if key not in ("delivery_claim_id", "delivery_claim_until")}
                    item["id"] = reminder_id
                    if for_delivery:
                        delivery_id = uuid.uuid4().hex
                        lease_until = t + 30.0
                        self._conn.execute(
                            "UPDATE reminders SET delivery_claim_id = ?, delivery_claim_until = ? WHERE reminder_id = ?",
                            (delivery_id, lease_until, reminder_id),
                        )
                        item["_delivery_claim_id"] = delivery_id
                        cancelled = self._reminder_delivery_cancellations.get(reminder_id)
                        if cancelled is None:
                            cancelled = self._reminder_delivery_cancellations[reminder_id] = Event()
                        if defer_until_publication:
                            dispatch = ReminderDispatch(cancelled, lease_until=lease_until, lease_id=delivery_id)
                            new_leases.append((reminder_id, delivery_id, dispatch))
                        else:
                            occurrence_key = (reminder_id, float(row["due_at"]))
                            dispatch = self._reminder_dispatches.get(occurrence_key)
                            if dispatch is None:
                                dispatch = self._reminder_dispatches[occurrence_key] = ReminderDispatch(cancelled)
                        item["_dispatch"] = dispatch
                    else:
                        self._finish_reminder_occurrence_locked(row, t)
                    due.append(item)
                if due and not for_delivery:
                    self._bump_generation_locked()
                self._commit_if_not_batched_locked()
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
            for reminder_id, delivery_id, dispatch in new_leases:
                self._leased_reminder_dispatches[reminder_id] = (delivery_id, dispatch)
                dispatch.ready.set()
            return due

    def settle_reminder_deliveries(self, *, now: Optional[float] = None) -> list[str]:
        """Persist confirmed deliveries and release failed or expired attempts."""
        t = time.time() if now is None else float(now)
        completed: list[str] = []
        with self._lock:
            for reminder_id, (delivery_id, dispatch) in list(self._leased_reminder_dispatches.items()):
                delivered = dispatch.delivery_outcome(t)
                if delivered is None:
                    continue
                if self.finish_reminder_delivery(reminder_id, delivery_id, accepted=delivered, now=t) and delivered:
                    completed.append(reminder_id)
                del self._leased_reminder_dispatches[reminder_id]
        return completed

    def finish_reminder_delivery(
        self, reminder_id: str, delivery_id: str, *, accepted: bool, now: Optional[float] = None,
    ) -> bool:
        if not delivery_id:
            return False
        t = time.time() if now is None else float(now)
        with self._lock:
            if self._closed:
                return False
            self._begin_tx_if_needed_locked()
            try:
                row = self._conn.execute(
                    "SELECT * FROM reminders WHERE reminder_id = ? AND status = 'ACTIVE' AND delivery_claim_id = ?",
                    (reminder_id, delivery_id),
                ).fetchone()
                if row is None:
                    self._commit_if_not_batched_locked()
                    return False
                if accepted:
                    self._finish_reminder_occurrence_locked(row, t)
                    self._bump_generation_locked()
                else:
                    self._conn.execute(
                        "UPDATE reminders SET delivery_claim_id = '', delivery_claim_until = 0 WHERE reminder_id = ?",
                        (reminder_id,),
                    )
                self._commit_if_not_batched_locked()
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
            if accepted:
                dispatch = self._reminder_dispatches.get((reminder_id, float(row["due_at"])))
                if dispatch is not None:
                    dispatch.ready.set()
            return True

    @staticmethod
    def parse_autonomy_constraints(
        description: str,
        *,
        allowed_tools: Sequence[str] = (),
        room_scope: str = "",
        target_dids: Sequence[str] = (),
        device_types: Sequence[str] = (),
        allowed_actions: Sequence[str] = (),
        time_window: Optional[dict[str, Any]] = None,
        trigger_condition: str = "",
    ) -> dict[str, Any]:
        """Extract strict structured constraints (devices, device_types, actions, clock time_window, trigger)."""
        desc = str(description or "").strip()
        tools = [str(t).strip() for t in (allowed_tools or ()) if str(t).strip()]

        dids = [str(d).strip() for d in (target_dids or ()) if str(d).strip()]
        dtypes = [str(dt).strip().lower() for dt in (device_types or ()) if str(dt).strip()]
        if not dtypes and "iot_set_device" in tools:
            if any(k in desc for k in ("灯", "吸顶灯", "台灯", "主灯", "小夜灯", "照明")):
                dtypes = ["light"]
            elif any(k in desc for k in ("空调",)):
                dtypes = ["ac"]
            elif any(k in desc for k in ("风扇",)):
                dtypes = ["fan"]
            elif any(k in desc for k in ("插座",)):
                dtypes = ["plug"]

        actions = [str(a).strip().lower() for a in (allowed_actions or ()) if str(a).strip()]
        if not actions:
            action_text = autonomy_action_clause(desc)
            has_both = bool(re.search(r"(开关灯|开关|打开或关闭|开或关|开和关)", action_text))
            has_off = bool(
                re.search(
                    r"(关闭|关掉|关灯|关了|熄灭|停播|停止|静音|关[^\s，。！？,!?]{0,8}(?:灯|照明|投影|电影|空调|风扇|插座|音量|声音))",
                    action_text,
                )
            )
            has_on = bool(
                re.search(
                    r"(打开|开灯|开启|开了|播放|开[^\s，。！？,!?]{0,8}(?:灯|照明|投影|电影|空调|风扇|插座))",
                    action_text,
                )
            )
            if "audio_volume_control" in tools:
                if re.search(r"(取消静音|解除静音|恢复声音)", action_text):
                    actions = ["unmute"]
                elif re.search(r"(静音|闭嘴|别说话|关.{0,6}(?:声音|音量))", action_text) or has_off:
                    actions = ["mute"]
                elif re.search(r"(小一点|小点|调小|调低|降|太大|太响|太吵)", action_text):
                    actions = ["down"]
                elif re.search(r"(大一点|大点|调大|调高|太小)", action_text):
                    actions = ["up"]
                elif has_on:
                    actions = ["unmute"]
            elif has_both:
                actions = ["on", "off"]
            elif has_off and not has_on:
                actions = ["off"]
            elif has_on and not has_off:
                actions = ["on"]

        tw: Optional[dict[str, Any]] = dict(time_window) if isinstance(time_window, dict) and time_window else None
        if tw is None and desc:
            weekdays: list[int] = []
            wd_map = {
                "周一": 0, "星期一": 0, "礼拜一": 0,
                "周二": 1, "星期二": 1, "礼拜二": 1,
                "周三": 2, "星期三": 2, "礼拜三": 2,
                "周四": 3, "星期四": 3, "礼拜四": 3,
                "周五": 4, "星期五": 4, "礼拜五": 4,
                "周六": 5, "星期六": 5, "礼拜六": 5,
                "周日": 6, "周天": 6, "星期日": 6, "星期天": 6, "礼拜日": 6, "礼拜天": 6,
            }
            for wk_tok, wk_num in wd_map.items():
                if wk_tok in desc and wk_num not in weekdays:
                    weekdays.append(wk_num)
            if "工作日" in desc:
                for d_i in range(5):
                    if d_i not in weekdays:
                        weekdays.append(d_i)
            if "周末" in desc:
                for d_i in (5, 6):
                    if d_i not in weekdays:
                        weekdays.append(d_i)
            hour: Optional[int] = None
            minute = 0
            m_colon = re.search(r"(\d{1,2})\s*[:：]\s*(\d{1,2})", desc)
            if m_colon:
                hour = int(m_colon.group(1))
                minute = int(m_colon.group(2))
            else:
                m_cn = re.search(
                    r"(\d{1,2}|[零一二两三四五六七八九十]+)\s*点(?:(半)|(\d{1,2}|[零一二两三四五六七八九十]+)\s*分?)?",
                    desc,
                )
                if m_cn:
                    hv = _parse_cn_or_digit(m_cn.group(1))
                    if hv is not None:
                        hour = int(hv)
                        if m_cn.group(2) == "半":
                            minute = 30
                        elif m_cn.group(3):
                            mv = _parse_cn_or_digit(m_cn.group(3))
                            if mv is not None:
                                minute = int(mv)
            if hour is not None:
                if any(k in desc for k in ("晚上", "每晚", "傍晚", "下午", "今晚")) and 1 <= hour < 12:
                    hour += 12
                hour = max(0, min(23, hour))
                minute = max(0, min(59, minute))
                tw = {"hour": hour, "minute": minute, "tolerance_min": 30}
            if weekdays:
                tw = dict(tw or {})
                tw["weekdays"] = sorted(weekdays)

        trig = str(trigger_condition or "").strip()
        if not trig:
            if any(k in desc for k in ("天黑", "太暗", "暗了", "光线暗")):
                trig = "ambient_dark"
            elif any(k in desc for k in ("电影", "观影")):
                trig = "movie_start"
            elif "投影开始" in desc:
                trig = "projector_on"
            elif tw is not None:
                trig = "scheduled_time"

        unsup = ""
        m_unsup = re.search(r"(每月|每个月|每年|空气质量|PM2\.?5|pm2\.?5|下雨|降雨|下雪|温度(?:高于|低于|超过))", desc)
        if m_unsup and not trigger_condition:
            unsup = m_unsup.group(1)
        if not unsup and desc and (tw is None or ("hour" not in tw and "start_hour" not in tw)):
            if re.search(r"(?:\d{1,2}\s*[:：]|(?:[零一二两三四五六七八九十]+|\d{1,2})\s*点)", desc):
                unsup = "unparsed_time_window"
            elif (not trig) and re.search(r"(?:夜间|夜晚|夜里|深夜|半夜|凌晨|晚上|每晚|傍晚|早上|早晨|上午|下午|中午)", desc):
                unsup = "unparsed_time_window"
        return {
            "target_dids": dids,
            "device_types": dtypes,
            "allowed_actions": actions,
            "time_window": tw,
            "trigger_condition": trig,
            "room_scope": str(room_scope or "").strip(),
            "unsupported_constraint": unsup,
        }

    def upsert_autonomy_grant(
        self,
        scope_key: str,
        description: str,
        *,
        allowed_tools: Sequence[str] = (),
        room_scope: str = "",
        person_id: str = "",
        autonomy_tier: int = 2,
        enabled: bool = True,
        source: str = "user_explicit",
        target_dids: Sequence[str] = (),
        device_types: Sequence[str] = (),
        allowed_actions: Sequence[str] = (),
        time_window: Optional[dict[str, Any]] = None,
        trigger_condition: str = "",
        constraints: Optional[dict[str, Any]] = None,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_mem_reset_gen: Optional[int] = None,
        can_commit: Optional[Callable[[], bool]] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> dict[str, Any]:
        skey = str(scope_key or "").strip()
        if not skey:
            return {"ok": False, "error": "empty_scope_key"}
        now = time.time()
        gid = f"grant_{uuid.uuid4().hex[:8]}"
        tier = max(0, min(2, int(autonomy_tier)))
        tools_list = [str(x).strip() for x in allowed_tools if str(x).strip()]
        if not tools_list:
            return {"ok": False, "error": "empty_allowed_tools"}
        parsed_c = self.parse_autonomy_constraints(
            description,
            allowed_tools=tools_list,
            room_scope=room_scope,
            target_dids=target_dids,
            device_types=device_types,
            allowed_actions=allowed_actions,
            time_window=time_window,
            trigger_condition=trigger_condition,
        )
        if parsed_c.get("unsupported_constraint"):
            return {"ok": False, "needs_clarification": True, "error": f"unsupported_constraint:{parsed_c['unsupported_constraint']}"}
        if isinstance(constraints, dict):
            for k, v in constraints.items():
                if v is not None and v != [] and v != "":
                    parsed_c[k] = v
        # Auto-bind exact verified device IDs when single room + single device type (e.g. "客厅灯" -> ["light_living_01"])
        if "iot_set_device" in tools_list and not parsed_c.get("target_dids") and room_scope and parsed_c.get("device_types"):
            try:
                if hasattr(self, "find_devices_for_room"):
                    matched_dids: list[str] = []
                    for dt in parsed_c["device_types"]:
                        for b in self.find_devices_for_room(room_scope, device_type=dt):
                            did_b = str(b.get("did") or "").strip()
                            if did_b and did_b not in matched_dids:
                                matched_dids.append(did_b)
                    if matched_dids:
                        parsed_c["target_dids"] = matched_dids
            except Exception:
                pass
        c_json = json.dumps(parsed_c, ensure_ascii=False)
        role_l = str(caller_role or "admin").strip().lower()
        cpid = str(caller_principal_id or "").strip()
        if role_l != "admin" and not cpid:
            return {"ok": False, "error": "forbidden_grant_owner", "scope_key": skey}
        owner_principal_id = str(person_id or "").strip() if role_l == "admin" else cpid
        with self._lock:
            if self._closed:
                return {"ok": False, "error": "store_closed"}
            self._begin_tx_if_needed_locked()
            release_session = None
            if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                self._rollback_if_not_batched_locked()
                return {"ok": False, "aborted": "memory_generation_changed"}
            try:
                if role_l != "admin":
                    # Continue updating a legacy grant owned by one of this principal's registered identities.
                    owned = sorted(self._resolve_owned_person_ids_locked(cpid))
                    if person_id and str(person_id).strip() not in owned:
                        self._rollback_if_not_batched_locked()
                        return {"ok": False, "error": "forbidden_grant_owner", "scope_key": skey}
                    ph = ",".join("?" for _ in owned)
                    existing = self._conn.execute(
                        f"SELECT owner_principal_id FROM autonomy_grants "
                        f"WHERE scope_key = ? AND owner_principal_id IN ({ph}) "
                        "ORDER BY owner_principal_id = ? DESC, updated_at DESC, grant_id LIMIT 1",
                        (skey, *owned, cpid),
                    ).fetchone()
                    if existing is not None:
                        owner_principal_id = str(existing["owner_principal_id"])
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
                    INSERT INTO autonomy_grants (
                        grant_id, scope_key, description, allowed_tools_json, room_scope, person_id,
                        autonomy_tier, enabled, source, created_at, updated_at, constraints_json, owner_principal_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(owner_principal_id, scope_key) DO UPDATE SET
                        description=excluded.description,
                        allowed_tools_json=excluded.allowed_tools_json,
                        room_scope=excluded.room_scope,
                        person_id=excluded.person_id,
                        autonomy_tier=excluded.autonomy_tier,
                        enabled=excluded.enabled,
                        updated_at=excluded.updated_at,
                        constraints_json=excluded.constraints_json
                    """,
                    (
                        gid, skey, str(description or ""), json.dumps(tools_list, ensure_ascii=False),
                        room_scope, person_id, tier, 1 if enabled else 0, source, now, now, c_json, owner_principal_id,
                    ),
                )
                self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                self._autonomy_grant_version = int(getattr(self, "_autonomy_grant_version", 0)) + 1
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
            finally:
                if release_session is not None:
                    release_session()
        self._notify_grant_change()
        return {
            "ok": True,
            "scope_key": skey,
            "autonomy_tier": tier,
            "allowed_tools": tools_list,
            "enabled": enabled,
            "constraints": parsed_c,
        }

    def set_grant_change_callback(self, cb: Optional[Callable[[], Any]]) -> None:
        if cb is None:
            return
        with self._lock:
            cbs = list(getattr(self, "_grant_change_callbacks", []) or [])
            if cb not in cbs:
                cbs.append(cb)
            self._grant_change_callbacks = cbs

    def _notify_grant_change(self) -> None:
        with self._lock:
            cbs = list(getattr(self, "_grant_change_callbacks", []) or [])
        for cb in cbs:
            try:
                cb()
            except Exception:
                pass

    def list_autonomy_grants(
        self,
        *,
        enabled_only: bool = True,
        caller_role: str = "admin",
        caller_principal_id: str = "",
    ) -> list[dict[str, Any]]:
        role_l = str(caller_role or "admin").strip().lower()
        cpid = str(caller_principal_id or "").strip()
        with self._lock:
            if self._closed:
                return []
            where_parts: list[str] = []
            params: list[Any] = []
            if enabled_only:
                where_parts.append("enabled = 1")
            if role_l != "admin":
                owned = sorted(self._resolve_owned_person_ids_locked(cpid))
                if not owned:
                    return []
                ph = ",".join("?" for _ in owned)
                where_parts.append(f"owner_principal_id IN ({ph})")
                params.extend(owned)
            q = "SELECT * FROM autonomy_grants"
            if where_parts:
                q += " WHERE " + " AND ".join(where_parts)
            q += " ORDER BY updated_at DESC"
            rows = self._conn.execute(q, tuple(params)).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            raw_c = {}
            try:
                raw_c = json.loads(str(r["constraints_json"] or "{}")) if "constraints_json" in r.keys() else {}
                if not isinstance(raw_c, dict):
                    raw_c = {}
            except Exception:
                raw_c = {}
            tools_l = json.loads(str(r["allowed_tools_json"] or "[]"))
            if not raw_c:
                raw_c = self.parse_autonomy_constraints(
                    str(r["description"] or ""),
                    allowed_tools=tools_l,
                    room_scope=str(r["room_scope"] or ""),
                )
            out.append(
                {
                    "grant_id": str(r["grant_id"]),
                    "scope_key": str(r["scope_key"]),
                    "description": str(r["description"]),
                    "allowed_tools": tools_l,
                    "room_scope": str(r["room_scope"] or ""),
                    "person_id": str(r["person_id"] or ""),
                    "owner_principal_id": str(r["owner_principal_id"] or "") if "owner_principal_id" in r.keys() else "",
                    "autonomy_tier": int(r["autonomy_tier"]),
                    "enabled": bool(r["enabled"]),
                    "constraints": raw_c,
                }
            )
        return out

    def get_autonomy_grant_version(self) -> int:
        with self._lock:
            return int(getattr(self, "_autonomy_grant_version", 0))

    def delete_autonomy_grant(
        self,
        scope_key: str,
        *,
        grant_id: str = "",
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_mem_reset_gen: Optional[int] = None,
        can_commit: Optional[Callable[[], bool]] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> bool:
        skey = str(scope_key or "").strip()
        role_l = str(caller_role or "admin").strip().lower()
        cpid = str(caller_principal_id or "").strip()
        with self._lock:
            if self._closed:
                return False
            self._begin_tx_if_needed_locked()
            release_session = None
            try:
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return False
                clauses = ["scope_key = ?"]
                params = [skey]
                if grant_id:
                    clauses.append("grant_id = ?")
                    params.append(grant_id)
                if role_l != "admin":
                    owned = sorted(self._resolve_owned_person_ids_locked(cpid))
                    if not owned:
                        self._rollback_if_not_batched_locked()
                        return False
                    ph = ",".join("?" for _ in owned)
                    clauses.append(f"owner_principal_id IN ({ph})")
                    params.extend(owned)
                matches = self._conn.execute(
                    f"SELECT grant_id FROM autonomy_grants WHERE {' AND '.join(clauses)} LIMIT 2", params,
                ).fetchall()
                if len(matches) != 1:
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
                self._conn.execute("DELETE FROM autonomy_grants WHERE grant_id = ?", (matches[0]["grant_id"],))
                self._bump_generation_locked()
                self._commit_if_not_batched_locked()
                self._autonomy_grant_version = int(getattr(self, "_autonomy_grant_version", 0)) + 1
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
            finally:
                if release_session is not None:
                    release_session()
        self._notify_grant_change()
        return True

    @staticmethod
    def _matches_time_window(
        tw: dict[str, Any], now_ts: Optional[float], *, window_start_date: Optional[datetime.date] = None,
    ) -> bool:
        if not tw:
            return True
        if now_ts is None:
            now_ts = time.time()
        dt = datetime.datetime.fromtimestamp(float(now_ts))
        wds = tw.get("weekdays")
        if isinstance(wds, (list, tuple, set)) and len(wds) > 0:
            if (window_start_date or dt.date()).weekday() not in {int(x) for x in wds}:
                return False
            if ("start_hour" not in tw) and ("hour" not in tw):
                return True
        cur_min = dt.hour * 60 + dt.minute
        if "start_hour" in tw and "end_hour" in tw:
            s_min = int(tw["start_hour"]) * 60 + int(tw.get("start_minute", 0))
            e_min = int(tw["end_hour"]) * 60 + int(tw.get("end_minute", 0))
            if s_min <= e_min:
                return s_min <= cur_min <= e_min
            return cur_min >= s_min or cur_min <= e_min
        if "hour" in tw:
            target_min = int(tw["hour"]) * 60 + int(tw.get("minute", 0))
            tol = max(1, int(tw.get("tolerance_min", 30)))
            diff = abs(cur_min - target_min)
            diff = min(diff, 1440 - diff)
            return diff <= tol
        return False

    @staticmethod
    def _has_scheduled_playback_scope(constraints: dict[str, Any]) -> bool:
        return (
            constraints.get("trigger_condition") == "scheduled_time"
            and constraints.get("allowed_actions_by_tool") == {"media_player": ["play"]}
        )

    @classmethod
    def scheduled_playback_day(
        cls, time_window: Any, now: Optional[float],
    ) -> str:
        """Return the local start date of a due playback window, including across midnight."""
        if not isinstance(time_window, dict) or not time_window:
            return ""
        try:
            timestamp = time.time() if now is None else float(now)
            current = datetime.datetime.fromtimestamp(timestamp)
            current_minute = current.hour * 60 + current.minute
            day = current.date()
            if "start_hour" in time_window and "end_hour" in time_window:
                start_minute = int(time_window["start_hour"]) * 60 + int(time_window.get("start_minute", 0))
                if current_minute < start_minute:
                    day -= datetime.timedelta(days=1)
            elif "hour" in time_window:
                target_minute = int(time_window["hour"]) * 60 + int(time_window.get("minute", 0))
                difference = current_minute - target_minute
                offset = (difference + 720) % 1440 - 720
                if offset < 0:
                    return ""
                day += datetime.timedelta(days=(difference - offset) // 1440)
            else:
                return ""
            if not cls._matches_time_window(time_window, timestamp, window_start_date=day):
                return ""
        except (TypeError, ValueError, OverflowError, OSError):
            return ""
        return day.isoformat()

    def list_due_scheduled_playbacks(
        self, owner_ids: Iterable[str], room_name: str, now: float,
    ) -> list[dict[str, str]]:
        owners = sorted(set(owner_ids) - {""})
        if not owners:
            return []
        placeholders = ",".join("?" for _ in owners)
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute(
                f"""
                SELECT grant_id, COALESCE(NULLIF(owner_principal_id, ''), person_id) AS owner_id,
                       constraints_json, scheduled_playback_day
                FROM autonomy_grants
                WHERE enabled = 1 AND autonomy_tier = 2 AND allowed_tools_json = ?
                  AND (room_scope = '' OR room_scope = ?)
                  AND COALESCE(NULLIF(owner_principal_id, ''), person_id) IN ({placeholders})
                ORDER BY updated_at DESC, grant_id
                """,
                (json.dumps(["media_player"]), room_name, *owners),
            ).fetchall()
        due = []
        for row in rows:
            try:
                constraints = json.loads(row["constraints_json"] or "{}")
            except (TypeError, ValueError):
                continue
            if not isinstance(constraints, dict) or not self._has_scheduled_playback_scope(constraints):
                continue
            day = self.scheduled_playback_day(constraints.get("time_window"), now)
            if day and day > row["scheduled_playback_day"]:
                due.append({
                    "grant_id": row["grant_id"], "owner_id": row["owner_id"],
                    "day": day, "title": str(constraints.get("playback_title") or ""),
                })
        return due

    def claim_scheduled_playback(
        self, grant_id: str, day: str, expected_grant_version: int,
    ) -> Optional[tuple[str, str]]:
        """Persist an occurrence before dispatch so a restart cannot replay an uncertain start."""
        with self._lock:
            if self._closed or self._in_batch_tx or self.get_autonomy_grant_version() != expected_grant_version:
                return None
            self._begin_tx_if_needed_locked()
            try:
                row = self._conn.execute(
                    """
                    SELECT scheduled_playback_day FROM autonomy_grants
                    WHERE grant_id = ? AND enabled = 1 AND autonomy_tier = 2 AND scheduled_playback_day < ?
                    """,
                    (grant_id, day),
                ).fetchone()
                if row is None:
                    self._rollback_if_not_batched_locked()
                    return None
                claim_id = uuid.uuid4().hex
                self._conn.execute(
                    """
                    UPDATE autonomy_grants SET scheduled_playback_day = ?, scheduled_playback_claim_id = ?
                    WHERE grant_id = ?
                    """,
                    (day, claim_id, grant_id),
                )
                self._commit_if_not_batched_locked()
                return claim_id, row["scheduled_playback_day"]
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    def release_scheduled_playback(self, grant_id: str, claim_id: str, previous_day: str) -> None:
        """Allow retry after a definite failure while preserving earlier occurrences."""
        with self._lock:
            if self._closed:
                return
            self._begin_tx_if_needed_locked()
            try:
                self._conn.execute(
                    """
                    UPDATE autonomy_grants SET scheduled_playback_day = ?, scheduled_playback_claim_id = ''
                    WHERE grant_id = ? AND scheduled_playback_claim_id = ?
                    """,
                    (previous_day, grant_id, claim_id),
                )
                self._commit_if_not_batched_locked()
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    def is_tool_set_authorized_for_proactive_act(
        self,
        tools: Iterable[str],
        room_name: str = "",
        *,
        person_id: str = "",
        owner_principal_id: str = "",
        target_dids: Iterable[str] = (),
        device_type: str = "",
        action: str = "",
        now_ts: Optional[float] = None,
        context: Optional[dict[str, Any]] = None,
        matched_constraints: Optional[dict[str, Any]] = None,
    ) -> tuple[bool, str]:
        from .hal import darkness_trigger_active, is_darkness_trigger, projection_trigger_active, projection_trigger_kind

        tool_list = [str(t).strip() for t in tools if str(t).strip()]
        if not tool_list:
            return False, "empty_tools"
        req_room = str(room_name or "").strip()
        req_person = str(person_id or "").strip()
        req_owner_pid = str(owner_principal_id or "").strip()
        req_dids = [str(d).strip() for d in (target_dids or ()) if str(d).strip()]
        req_dtype = str(device_type or "").strip().lower()
        req_action = str(action or "").strip().lower()

        caller_identities: set[str] = set()
        for cid in (req_person, req_owner_pid):
            if cid:
                caller_identities.add(cid)
                if hasattr(self, "resolve_owned_person_ids"):
                    caller_identities |= set(self.resolve_owned_person_ids(cid) or ())
        if req_person and not self._closed:
            with self._lock:
                prow = self._conn.execute(
                    "SELECT owner_principal_id FROM person_memory WHERE person_id = ?",
                    (req_person,),
                ).fetchone()
            if prow and str(prow["owner_principal_id"] or "").strip():
                p_own = str(prow["owner_principal_id"]).strip()
                caller_identities.add(p_own)
                if hasattr(self, "resolve_owned_person_ids"):
                    caller_identities |= set(self.resolve_owned_person_ids(p_own) or ())

        required_grant_id = (context or {}).get("scheduled_playback_grant_id")
        grants = self.list_autonomy_grants(enabled_only=True)
        for g in grants:
            if required_grant_id and g["grant_id"] != required_grant_id:
                continue
            if int(g.get("autonomy_tier", 0)) < 2:
                continue
            allowed = set(g.get("allowed_tools") or [])
            if not ("*" in allowed or all(t in allowed for t in tool_list)):
                continue

            # 1. Room scope check (fail-closed if grant specifies room_scope and caller omits room_name)
            g_room = str(g.get("room_scope") or "").strip()
            if g_room and (not req_room or g_room != req_room):
                continue

            # 2. Person / Principal ownership scope check (supports principal_id <-> owned biometric person_id)
            g_person = str(g.get("person_id") or "").strip()
            g_owner_pid = str(g.get("owner_principal_id") or "").strip()
            if g_person and (not caller_identities or g_person not in caller_identities):
                if (not g_owner_pid) or g_owner_pid not in caller_identities:
                    continue
            if (not g_person) and g_owner_pid and (not caller_identities or g_owner_pid not in caller_identities):
                continue

            c = g.get("constraints") or {}
            scheduled_playback = allowed == {"media_player"} and self._has_scheduled_playback_scope(c)
            if required_grant_id and not scheduled_playback:
                continue
            if (context or {}).get("requires_playback_setup") and c.get("allowed_actions_by_tool") != {"media_player": ["play"]}:
                continue
            # 3. Target device ID check (fail-closed when grant binds specific did(s))
            g_dids = [str(d).strip() for d in (c.get("target_dids") or []) if str(d).strip()]
            if g_dids:
                if not req_dids or any(d not in g_dids for d in req_dids):
                    continue

            # 4. Device type check (fail-closed when grant binds device_type, e.g. light vs plug/fan)
            g_dtypes = [str(dt).strip().lower() for dt in (c.get("device_types") or []) if str(dt).strip()]
            if g_dtypes and "iot_set_device" in tool_list:
                if not req_dtype or req_dtype not in g_dtypes:
                    continue

            # 5. Action/power direction check (e.g. "off" ONLY vs "on" ONLY — STRICT FAIL-CLOSED for directional tools!)
            needs_direction = not DIRECTIONAL_AUTONOMY_TOOLS.isdisjoint(tool_list)
            g_actions = [str(a).strip().lower() for a in (c.get("allowed_actions") or []) if str(a).strip()]
            if "allowed_actions_by_tool" in c:
                by_tool = c["allowed_actions_by_tool"]
                if not isinstance(by_tool, dict) or not req_action or not all(
                    isinstance(by_tool.get(tool), list) and req_action in by_tool[tool] for tool in tool_list
                ):
                    continue
                if "playback_title" in c:
                    title = c["playback_title"]
                    if not isinstance(title, str) or not title or title != (context or {}).get("playback_title"):
                        continue
            elif (needs_direction or g_actions) and (not req_action or req_action not in g_actions):
                continue

            # 6. Scoped movie playback starts at the due time. Other rules use their configured window.
            g_tw = c.get("time_window")
            if scheduled_playback:
                if not self.scheduled_playback_day(g_tw, now_ts):
                    continue
            elif isinstance(g_tw, dict) and g_tw:
                if not self._matches_time_window(g_tw, now_ts):
                    continue

            # 7. Trigger condition check (strictly fail-closed when trigger_condition lacks live evidence!)
            g_trig = str(c.get("trigger_condition") or "").strip().lower()
            if not scheduled_playback and g_trig and g_trig not in ("any", "always", "unconditional", "none"):
                if g_trig in ("scheduled_time", "schedule") or "定时" in g_trig:
                    if not (isinstance(g_tw, dict) and g_tw and self._matches_time_window(g_tw, now_ts)):
                        continue
                elif is_darkness_trigger(g_trig):
                    ctx = context if isinstance(context, dict) else {}
                    hw_c = ctx.get("hw_snap") if isinstance(ctx.get("hw_snap"), dict) else {}
                    pose = (hw_c.get("mobility") or {}).get("pose") or {}
                    dark_ok = ctx.get("ambient_dark") is True or darkness_trigger_active(
                        hw_c.get("sensors_and_compute") or {},
                        current_room=str(pose.get("known_room") or ""),
                        target_room=req_room,
                    )
                    if not dark_ok:
                        continue
                elif trigger_kind := projection_trigger_kind(g_trig):
                    ctx = context if isinstance(context, dict) else {}
                    hw_c = ctx.get("hw_snap")
                    trigger_ok = (
                        projection_trigger_active(trigger_kind, hw_c.get("actuators") or {})
                        if isinstance(hw_c, dict) else ctx.get(trigger_kind) is True
                    )
                    if not trigger_ok:
                        continue
                else:
                    ctx = context if isinstance(context, dict) else {}
                    if not (ctx.get(g_trig) is True or ctx.get("trigger_condition_satisfied") is True):
                        continue

            if matched_constraints is not None:
                matched_constraints.update(c)
                if scheduled_playback:
                    matched_constraints["scheduled_playback_grant_id"] = g["grant_id"]
                    matched_constraints["scheduled_playback_room"] = g_room
            return True, str(g.get("scope_key") or "")
        return False, "no_matching_tier2_autonomy_grant"

    def log_proactive_decision(
        self,
        *,
        trigger_source: str,
        decision: str,
        topic_key: str = "",
        utterance: str = "",
        action_goal: str = "",
        thought: str = "",
        outcome: str = "PENDING",
        outcome_detail: str = "",
        owner_principal_id: str = "",
        ts: Optional[float] = None,
        expected_mem_reset_gen: Optional[int] = None,
        authorization_check: Optional[Callable[[], bool]] = None,
    ) -> int:
        now = time.time() if ts is None else float(ts)
        with self._lock:
            if self._closed:
                return 0
            self._begin_tx_if_needed_locked()
            try:
                if authorization_check is not None and not authorization_check():
                    self._rollback_if_not_batched_locked()
                    return 0
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return 0
                cur = self._conn.execute(
                    """
                    INSERT INTO proactive_log (ts, trigger_source, decision, topic_key, utterance, action_goal, thought, outcome, outcome_detail, updated_at, owner_principal_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (now, str(trigger_source), str(decision), str(topic_key or ""), str(utterance or ""), str(action_goal or ""), str(thought or ""), str(outcome), str(outcome_detail or ""), now, str(owner_principal_id or "")),
                )
                self._commit_if_not_batched_locked()
                return int(cur.lastrowid or 0)
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    def update_proactive_outcome(
        self, log_id: int, outcome: str, detail: str = "", *, expected_outcome: Optional[str] = None,
    ) -> bool:
        if not log_id:
            return False
        with self._lock:
            if self._closed:
                return False
            cur = self._conn.execute(
                "UPDATE proactive_log SET outcome = ?, outcome_detail = ?, updated_at = ? "
                "WHERE id = ? AND (? IS NULL OR outcome = ?)",
                (str(outcome), str(detail or ""), time.time(), int(log_id), expected_outcome, expected_outcome),
            )
            self._commit_if_not_batched_locked()
            return cur.rowcount > 0

    def list_recent_proactive_logs(
        self,
        *,
        limit: int = 10,
        window_s: float = 1800.0,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        outcomes: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        since = time.time() - max(1.0, float(window_s))
        role_l = str(caller_role or "admin").strip().lower()
        cpid = str(caller_principal_id or "").strip()
        with self._lock:
            if self._closed:
                return []
            filters = ["ts >= ?"]
            values: list[Any] = [since]
            if role_l != "admin":
                if not cpid:
                    return []
                owned = sorted(self._resolve_owned_person_ids_locked(cpid) | {cpid})
                filters.append("COALESCE(owner_principal_id, '') IN (" + ",".join("?" for _ in owned) + ")")
                values.extend(owned)
            if outcomes:
                filters.append("outcome IN (" + ",".join("?" for _ in outcomes) + ")")
                values.extend(outcomes)
            rows = self._conn.execute(
                f"SELECT * FROM proactive_log WHERE {' AND '.join(filters)} ORDER BY ts DESC LIMIT ?",
                (*values, max(1, int(limit))),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Durable Async Event Inbox (Main Process -> AsyncMemoryDaemon)
    # ------------------------------------------------------------------
    def enqueue_memory_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        ts: Optional[float] = None,
        expected_mem_reset_gen: Optional[int] = None,
        authorization_check: Optional[Callable[[], bool]] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> int:
        """Queue a durable event or reject it before admission when the inbox is unavailable."""
        now = time.time() if ts is None else float(ts)
        with self._lock:
            if self._closed:
                return 0
            self._begin_tx_if_needed_locked()
            release_session = None
            try:
                if authorization_check is not None and not authorization_check():
                    self._rollback_if_not_batched_locked()
                    return 0
                if not self._mem_reset_gen_matches_locked(expected_mem_reset_gen):
                    self._rollback_if_not_batched_locked()
                    return 0
                if session_write_fence is not None:
                    release_session = session_write_fence()
                    if release_session is None:
                        self._rollback_if_not_batched_locked()
                        return 0
                event_name = str(event_type or "generic")
                payload_json = json.dumps(payload or {}, ensure_ascii=False)
                if len(event_name.encode("utf-8")) + len(payload_json.encode("utf-8")) > MAX_MEMORY_EVENT_BYTES:
                    raise MemoryInboxAdmissionError("memory_event_too_large")
                # The capacity check and insert share the same SQLite write transaction.
                full = self._conn.execute(
                    "SELECT 1 FROM memory_inbox WHERE processed = 0 LIMIT 1 OFFSET ?",
                    (MAX_PENDING_MEMORY_EVENTS - 1,),
                ).fetchone()
                if full:
                    raise MemoryInboxAdmissionError("memory_inbox_full")
                cur = self._conn.execute(
                    "INSERT INTO memory_inbox (ts, event_type, payload_json, processed) VALUES (?, ?, ?, 0)",
                    (now, event_name, payload_json),
                )
                self._commit_if_not_batched_locked()
                return int(cur.lastrowid or 0)
            except Exception:
                self._rollback_if_not_batched_locked()
                raise
            finally:
                if release_session is not None:
                    release_session()

    def fetch_pending_inbox_events(self, *, limit: int = 40) -> list[dict[str, Any]]:
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute(
                "SELECT id, ts, event_type, payload_json FROM memory_inbox WHERE processed = 0 ORDER BY id ASC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                payload = json.loads(str(r["payload_json"] or "{}"))
            except Exception:
                payload = {}
            out.append({"id": int(r["id"]), "ts": float(r["ts"]), "event_type": str(r["event_type"]), "payload": payload})
        return out

    def mark_inbox_processed(self, event_ids: Sequence[int], *, worker_note: str = "") -> int:
        ids = [int(i) for i in event_ids if int(i) > 0]
        if not ids:
            return 0
        now = time.time()
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            if self._closed:
                return 0
            cur = self._conn.execute(
                f"UPDATE memory_inbox SET processed = 1, processed_at = ?, worker_note = ? WHERE id IN ({placeholders}) AND processed = 0",
                (now, str(worker_note or "")[:200], *ids),
            )
            self._commit_if_not_batched_locked()
            return int(cur.rowcount or 0)

    def count_pending_inbox(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            row = self._conn.execute("SELECT COUNT(*) AS c FROM memory_inbox WHERE processed = 0").fetchone()
            return int(row["c"]) if row else 0

    def fetch_pending_inbox_with_reset_gen(self, *, limit: int = 40) -> tuple[int, list[dict[str, Any]]]:
        """Atomically read current reset generation and pending inbox rows in a single SQLite snapshot."""
        with self._lock:
            if self._closed:
                return 0, []
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN DEFERRED")
            try:
                r_row = self._conn.execute("SELECT value FROM kv_meta WHERE key = 'memory_generation'").fetchone()
                rgen = int(r_row[0]) if r_row else 1
                rows = self._conn.execute(
                    "SELECT id, ts, event_type, payload_json, COALESCE(retry_count, 0) AS retry_count "
                    "FROM memory_inbox WHERE processed = 0 ORDER BY id ASC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
                self._conn.commit()
            except Exception:
                try:
                    self._conn.rollback()
                except Exception:
                    pass
                raise
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                payload = json.loads(str(r["payload_json"] or "{}"))
            except Exception:
                payload = {}
            out.append(
                {
                    "id": int(r["id"]),
                    "ts": float(r["ts"]),
                    "event_type": str(r["event_type"]),
                    "payload": payload,
                    "retry_count": int(r["retry_count"] or 0),
                }
            )
        return rgen, out

    def record_inbox_failure(self, event_ids: Sequence[int], *, error: str = "", max_attempts: int = 3) -> int:
        """Increment retry_count and quarantine repeated poison events (processed=2)."""
        ids = [int(i) for i in event_ids if int(i) > 0]
        if not ids:
            return 0
        now = time.time()
        note = f"quarantined:{str(error or '')[:140]}"
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            if self._closed:
                return 0
            self._begin_tx_if_needed_locked()
            try:
                self._conn.execute(
                    f"UPDATE memory_inbox SET retry_count = COALESCE(retry_count, 0) + 1 WHERE id IN ({placeholders}) AND processed = 0",
                    (*ids,),
                )
                cur = self._conn.execute(
                    f"UPDATE memory_inbox SET processed = 2, processed_at = ?, worker_note = ? "
                    f"WHERE id IN ({placeholders}) AND processed = 0 AND COALESCE(retry_count, 0) >= ?",
                    (now, note, *ids, max(1, int(max_attempts))),
                )
                self._commit_if_not_batched_locked()
                return int(cur.rowcount or 0)
            except Exception:
                self._rollback_if_not_batched_locked()
                raise

    def commit_memory_daemon_batch(
        self,
        *,
        expected_reset_gen: int,
        event_ids: Sequence[int],
        apply_fn: Any,
        worker_note: str = "",
    ) -> dict[str, Any]:
        """Execute daemon writes + mark_inbox_processed in ONE BEGIN IMMEDIATE tx guarded by reset generation."""
        with self._lock:
            if self._closed:
                return {"ok": False, "aborted": "store_closed", "processed": 0, "insights": []}
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN IMMEDIATE")
            self._in_batch_tx = True
            try:
                row = self._conn.execute("SELECT value FROM kv_meta WHERE key = 'memory_generation'").fetchone()
                cur_gen = int(row[0]) if row else 1
                self._cached_reset_gen = cur_gen
                if cur_gen != int(expected_reset_gen):
                    self._conn.rollback()
                    return {"ok": False, "aborted": "memory_generation_changed", "processed": 0, "insights": []}
                req_ids = [int(i) for i in (event_ids or ()) if int(i) > 0]
                live_id_set: Optional[set[int]] = None
                if req_ids:
                    ph_live = ",".join("?" for _ in req_ids)
                    live_rows = self._conn.execute(
                        f"SELECT id FROM memory_inbox WHERE id IN ({ph_live}) AND processed = 0",
                        tuple(req_ids),
                    ).fetchall()
                    live_id_set = {int(r["id"]) for r in live_rows}
                    if not live_id_set:
                        self._conn.rollback()
                        return {"ok": False, "aborted": "already_processed", "processed": 0, "insights": []}
                try:
                    sig_params = inspect.signature(apply_fn).parameters
                except Exception:
                    sig_params = {}
                if "live_event_ids" in sig_params:
                    res = apply_fn(live_event_ids=live_id_set) or {}
                else:
                    res = apply_fn() or {}
                eff_ack_ids = res.pop("_ack_ids", event_ids) if isinstance(res, dict) else event_ids
                if eff_ack_ids:
                    self.mark_inbox_processed(eff_ack_ids, worker_note=worker_note)
                grow = self._conn.execute("SELECT value FROM memory_meta WHERE key = 'generation'").fetchone()
                cgen = int(grow["value"]) if grow else int(getattr(self, "_cached_generation", 0))
                self._conn.commit()
                self._pending_shared_gen = None
                self._publish_committed_generation(cgen)
                res["content_memory_gen"] = cgen
                res["reset_epoch_gen"] = cur_gen
                res.setdefault("ok", True)
                return res
            except Exception:
                self._pending_shared_gen = None
                try:
                    self._conn.rollback()
                except Exception:
                    pass
                raise
            finally:
                self._in_batch_tx = False

    def prune_processed_inbox(self, *, older_than_s: float = 86400.0) -> int:
        cutoff = time.time() - max(60.0, float(older_than_s))
        with self._lock:
            if self._closed:
                return 0
            cur = self._conn.execute(
                "DELETE FROM memory_inbox WHERE processed IN (1, 2) AND processed_at > 0 AND processed_at < ?",
                (cutoff,),
            )
            self._commit_if_not_batched_locked()
            return int(cur.rowcount or 0)

    # ------------------------------------------------------------------
    # Unified Query & Fast (<3ms) Scoped Memory Working Card
    # ------------------------------------------------------------------
    def query_memory(
        self,
        query: str = "",
        *,
        domain: str = "all",
        person_ref: str = "",
        limit: int = 6,
        caller_role: str = "admin",
        caller_principal_id: str = "",
    ) -> dict[str, Any]:
        dom = str(domain or "all").strip().lower()
        q = str(query or "").strip()
        role_l = str(caller_role or "admin").strip().lower()
        cpid = str(caller_principal_id or "").strip()
        owned = self.resolve_owned_person_ids(cpid) if (role_l != "admin" and cpid) else set()
        result: dict[str, Any] = {"ok": True, "domain": dom, "query": q}

        if dom in ("all", "person", "profile"):
            if person_ref:
                prof = self.get_person_profile(person_ref)
                if role_l != "admin" and prof and str(prof.get("person_id") or "") not in owned:
                    prof = None
                result["persons"] = [prof] if prof else []
            else:
                profs = []
                for p in self.list_persons()[:max(limit, 24)]:  # type: ignore[attr-defined]
                    if role_l != "admin" and str(p.get("person_id") or "") not in owned:
                        continue
                    prof = self.get_person_profile(p["person_id"])
                    if prof and (not q or q.lower() in json.dumps(prof, ensure_ascii=False).lower()):
                        profs.append(prof)
                result["persons"] = profs[:limit]

        if dom in ("all", "pet"):
            pets = self.list_pets()
            if q:
                filtered = [p for p in pets if q.lower() in json.dumps(p, ensure_ascii=False).lower()]
                result["pets"] = (filtered or pets)[:limit]
            else:
                result["pets"] = pets[:limit]

        if dom in ("all", "object", "spatial"):
            objs = self.list_object_locations()
            if q:
                objs = [o for o in objs if q.lower() in f"{o['object_name']} {o['room_name']} {o['spot_detail']}".lower()]
            result["objects"] = objs[:limit]

        if dom in ("all", "scene", "preference"):
            scenes = ["projection", "fitness", "lighting", "pet_care", "welcome"]
            sc_out: dict[str, Any] = {}
            eff_sc = (cpid or "__none__") if role_l != "admin" else (person_ref or "global")
            for sc in scenes:
                prefs = self.get_scene_preferences(sc, owner_scope=eff_sc)
                if prefs:
                    sc_out[sc] = prefs
            result["scene_preferences"] = sc_out

        if dom in ("all", "episode", "history"):
            allow_ep = sorted(owned) if role_l != "admin" else None
            allow_own = ([cpid] if cpid else []) if role_l != "admin" else None
            eps_q = self.search_episodes(q, limit=limit, allowed_actors=allow_ep, allowed_owner_principals=allow_own) if q else self.list_recent_episodes(limit=limit, allowed_actors=allow_ep, allowed_owner_principals=allow_own)
            result["episodes"] = eps_q[:limit]

        if dom in ("all", "reminder"):
            result["reminders"] = self.list_reminders(status="ACTIVE", caller_role=caller_role, caller_principal_id=caller_principal_id)[:limit]

        if dom in ("all", "autonomy"):
            ags = self.list_autonomy_grants(enabled_only=True, caller_role=caller_role, caller_principal_id=caller_principal_id)
            result["autonomy_grants"] = ags[:limit]

        return result

    def build_working_card(
        self,
        *,
        speaker_person_id: str = "",
        present_person_ids: Sequence[str] = (),
        utterance: str = "",
        active_scenes: Sequence[str] = (),
        include_episodes: bool = True,
        max_chars: int = 1100,
        role: str = "admin",
        principal_id: str = "",
    ) -> dict[str, Any]:
        """Compile a scoped, token-budgeted (<400 tok) Memory Working Card in <3ms."""
        role_l = str(role or "admin").strip().lower()
        pid_scope = str(principal_id or "").strip()
        owned = self.resolve_owned_person_ids(pid_scope) if (role_l != "admin" and pid_scope) else set()
        if role_l != "admin":
            if speaker_person_id not in owned:
                speaker_person_id = next(iter(sorted(owned)), "") if owned else ""
            present_person_ids = [p for p in present_person_ids if str(p) in owned] or ([speaker_person_id] if speaker_person_id else [])
        gen = self.get_memory_generation()
        cache_key = json.dumps(
            [role_l, pid_scope, speaker_person_id, list(present_person_ids), utterance[:80], list(active_scenes), include_episodes, max_chars],
            ensure_ascii=False,
        )
        with self._lock:
            if not self._in_batch_tx:
                if self._wc_cache_gen != gen:
                    self._wc_cache.clear()
                    self._wc_cache_gen = gen
                else:
                    cached = self._wc_cache.get(cache_key)
                    if cached is not None and time.time() < cached[0]:
                        return dict(cached[1])

        lines: list[str] = []
        data: dict[str, Any] = {"generation": gen}
        cache_expires_at = math.inf

        # 1. Present / speaker person profiles
        pids: list[str] = []
        for p in [speaker_person_id, *list(present_person_ids)]:
            ps = str(p or "").strip()
            if ps and ps not in pids:
                pids.append(ps)
        prof_cards: list[dict[str, Any]] = []
        for pid in pids[:3]:
            if role_l != "admin":
                if not owned or pid not in owned:
                    continue
                with self._lock:
                    if self._closed:
                        continue
                    prow = self._conn.execute("SELECT person_id FROM person_memory WHERE person_id = ?", (pid,)).fetchone()
                if not prow:
                    continue
            prof = self.get_person_profile(pid)
            if not prof or (role_l != "admin" and str(prof.get("person_id") or "") not in owned):
                continue
            prof_cards.append(prof)
            top_attrs = [
                f"{a['attr_key']}={a['attr_value']}" + ("(待确认)" if a["status"] != "VERIFIED" else "")
                for a in prof["attributes"][:5]
            ]
            attr_s = "；".join(top_attrs) if top_attrs else "无特别记录"
            lines.append(f"- 人物[{prof['display_name']}/{prof['role']}]: {attr_s}")
        data["persons"] = prof_cards

        # 2. Pets (always include if utterance mentions pet OR pet records exist)
        pets = self.list_pets()
        data["pets"] = pets[:3]
        for pt in pets[:2]:
            rooms_s = "/".join(pt["top_rooms"][:3]) if pt["top_rooms"] else (pt["last_room"] or "未知")
            care_s = json.dumps(pt["care_rules"], ensure_ascii=False) if pt["care_rules"] else ""
            forb_clean = [str(z) for z in (pt.get("forbidden_zones") or []) if isinstance(z, str) and z.strip()]
            forb_s = f" 禁区:{','.join(forb_clean)}" if forb_clean else ""
            lines.append(f"- 宠物[{pt['name']}/{pt['species']}]: 常出没={rooms_s} 最近={pt['last_room'] or '未知'}{forb_s} {care_s}".strip())

        # 3. Objects (scoped to utterance or top 4)
        objs = self.list_object_locations()
        if objs:
            matched_objs = [o for o in objs if utterance and o["object_name"] in utterance] or objs[:4]
            data["objects"] = matched_objs
            obj_s = "、".join(f"{o['object_name']}@{o['room_name']}{o['spot_detail']}" for o in matched_objs[:4])
            lines.append(f"- 常放物品: {obj_s}")

        # 4. Scoped scene preferences
        sc_list = [str(s).strip().lower() for s in active_scenes if str(s).strip()]
        if not sc_list:
            sc_list = ["projection", "fitness", "pet_care", "lighting"]
        sc_map: dict[str, Any] = {}
        for sc in sc_list[:3]:
            if role_l != "admin" and not pid_scope:
                continue
            prefs = self.get_scene_preferences(sc, owner_scope=(pid_scope if role_l != "admin" else (speaker_person_id or "global")))
            if prefs:
                sc_map[sc] = prefs
                brief = "；".join(
                    f"{k}={json.dumps(v['value'], ensure_ascii=False)[:60]}"
                    for k, v in list(prefs.items())[:4]
                )
                lines.append(f"- 场景记忆[{sc}]: {brief}")
        data["scene_preferences"] = sc_map

        # 5. Active reminders & Tier 2 autonomy grants
        rems = self.list_reminders(status="ACTIVE", caller_role=role_l, caller_principal_id=pid_scope)
        if rems:
            data["reminders"] = rems[:4]
            rem_s = "；".join(f"{r['title']}({r['time_text'] or '待触发'})" for r in rems[:3])
            lines.append(f"- 活跃提醒: {rem_s}")
        grants = self.list_autonomy_grants(enabled_only=True, caller_role=role_l, caller_principal_id=pid_scope)
        if grants:
            data["autonomy_grants"] = grants[:4]
            gr_s = "；".join(f"{g['scope_key']}(Tier{g['autonomy_tier']}:{g['description'][:30]})" for g in grants[:3])
            lines.append(f"- 已授权自主边界: {gr_s}")

        # 6. Scoped episodes (only if requested)
        if include_episodes:
            allow_ep_wc = sorted(owned) if role_l != "admin" else None
            allow_own_wc = ([pid_scope] if pid_scope else []) if role_l != "admin" else None
            eps = self.search_episodes(utterance, limit=3, allowed_actors=allow_ep_wc, allowed_owner_principals=allow_own_wc) if utterance else self.list_recent_episodes(limit=3, allowed_actors=allow_ep_wc, allowed_owner_principals=allow_own_wc)
            if eps:
                data["episodes"] = eps[:3]
                episode_ids = [e["episode_id"] for e in data["episodes"]]
                placeholders = ",".join("?" for _ in episode_ids)
                with self._lock:
                    if not self._closed:
                        deadline = self._conn.execute(
                            f"SELECT MIN(expires_at) FROM episodes WHERE episode_id IN ({placeholders}) AND expires_at > 0",
                            episode_ids,
                        ).fetchone()[0]
                        if deadline is not None:
                            cache_expires_at = float(deadline)
                ep_s = " | ".join(f"{e['room_name'] or '家'}:{e['summary'][:55]}" for e in eps[:3])
                lines.append(f"- 近期情景: {ep_s}")

        text = "\n".join(lines)
        if len(text) > max_chars:
            text = text[: max_chars - 3] + "..."
        out = {"generation": gen, "text": text, "data": data}
        with self._lock:
            if not self._in_batch_tx and self._wc_cache_gen == gen:
                if len(self._wc_cache) >= 16 and cache_key not in self._wc_cache:
                    self._wc_cache.pop(next(iter(self._wc_cache)))
                self._wc_cache[cache_key] = (cache_expires_at, dict(out))
        return out

    def v9_memory_summary(self, *, role: str = "admin", principal_id: str = "") -> dict[str, Any]:
        role_l = str(role or "admin").strip().lower()
        pid_scope = str(principal_id or "").strip()
        owned = self.resolve_owned_person_ids(pid_scope) if (role_l != "admin" and pid_scope) else set()
        rems = self.list_reminders(status="ACTIVE", caller_role=role_l, caller_principal_id=pid_scope)
        grants = self.list_autonomy_grants(enabled_only=True, caller_role=role_l, caller_principal_id=pid_scope)
        allow_ep_sum = sorted(owned) if role_l != "admin" else None
        allow_own_sum = ([pid_scope] if pid_scope else []) if role_l != "admin" else None
        eps = self.list_recent_episodes(limit=8, allowed_actors=allow_ep_sum, allowed_owner_principals=allow_own_sum)
        if role_l != "admin":
            grants = [g for g in grants if str(g.get("person_id") or "") in ({"", *owned})]
            proactive_logs: list[dict[str, Any]] = []
            sc_prefs = (
                {
                    sc: self.get_scene_preferences(sc, owner_scope=pid_scope)
                    for sc in ("projection", "fitness", "pet_care", "lighting", "welcome")
                    if self.get_scene_preferences(sc, owner_scope=pid_scope)
                }
                if pid_scope
                else {}
            )
        else:
            proactive_logs = self.list_recent_proactive_logs(limit=8, window_s=3600.0)
            sc_prefs = {
                sc: self.get_scene_preferences(sc)
                for sc in ("projection", "fitness", "pet_care", "lighting", "welcome")
                if self.get_scene_preferences(sc)
            }
        return {
            "generation": self.get_memory_generation(),
            "pending_inbox": self.count_pending_inbox(),
            "wal_checkpoint_errors": int((self._read_daemon_wal_stats() or {}).get("errors", getattr(self, "_wal_checkpoint_errors", 0))),
            "wal_last_busy_frames": int((self._read_daemon_wal_stats() or {}).get("busy_frames", getattr(self, "_wal_last_busy_frames", 0))),
            "wal_last_incomplete_frames": int((self._read_daemon_wal_stats() or {}).get("incomplete_frames", getattr(self, "_wal_last_incomplete_frames", 0))),
            "pets": self.list_pets(),
            "objects": self.list_object_locations(),
            "reminders": rems,
            "autonomy_grants": grants,
            "recent_episodes": eps,
            "recent_proactive": proactive_logs,
            "scene_preferences": sc_prefs,
        }
