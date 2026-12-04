"""Standalone Independent Asynchronous Proactive Interaction Agent (`AsyncProactiveAgent`).

Encapsulates the entire proactive interaction lifecycle into an independent,
non-blocking asynchronous worker module decoupled from the real-time audio/video loop:

  1. Dedicated background polling & event loop thread (`0ms` main asyncio-loop blocking).
  2. Dual-drive trigger architecture:
       - Timer / Polling triggers:
           * Ignored-proposal timeout tracking + deferred-decision floor flush
           * Due SQLite reminders (`reminder_due`) and scheduled playback grants
           * AsyncMemoryDaemon insight drain (`memory_delta`)
           * Hardware soft-state edge watcher (`hardware_delta`, e.g. battery <= 25%)
           * Visual novelty & calm ambient patrol (`vision_change` / `ambient_heartbeat`)
       - Event-driven triggers (priority delayed queue):
           * Post-action follow-up hook (`task_completed`): triggered asynchronously after
             `AsyncPreemptibleOrchestrator` completes a meaningful embodied action, with
             strict anti-recursion guards (`origin == "user"` only) and per-category cooldowns
           * Dialogue-settled hook (`dialogue_settled`)
           * Explicit external/API pulses (`trigger_pulse_async` / `trigger_pulse_sync`)
  3. All candidate decisions pass through `ProactiveController` (`ProactiveAgent` +
     `ThinEtiquetteAndSafetyShell`) enforcing turn-taking floor lock, TTL expiry,
     topic cooldowns, physical capability boundaries, and 35s `PendingProposal` closure.
"""
from __future__ import annotations

from collections import deque
import heapq
import threading
import time
from typing import Any, Callable, Optional, Sequence

from .proactive_agent import ProactiveController, WakeupPulse
from .world_memory import HardwareStateBlackboard, WorldBlackboard

# Tools whose completion warrants considering a helpful post-action follow-up.
POST_ACTION_MEANINGFUL_TOOLS: frozenset[str] = frozenset(
    {
        "projector_control",
        "media_player",
        "presentation_control",
        "fitness_counter",
        "inspect_pet_here",
        "active_visual_inspect",
        "navigate_to_room",
        "recover_motion_safe_stop",
        "ensure_room_light",
        "iot_set_device",
        "camera_capture",
        "camera_record",
        "reminder_manage",
    }
)

SIGHTING_DEBOUNCE_S = 20.0
MAX_SIGHTING_DEBOUNCE_KEYS = 1024


class AsyncProactiveAgent:
    """Independent background asynchronous Proactive Agent service."""

    def __init__(
        self,
        *,
        controller: ProactiveController,
        hw_bb: HardwareStateBlackboard,
        bb: WorldBlackboard,
        context_provider: Callable[[], dict[str, Any]],
        reminder_context_provider: Optional[Callable[[], dict[str, Any]]] = None,
        memory_daemon: Any = None,
        on_memory_event: Optional[Callable[..., Any]] = None,
        memory_reset_generation_fn: Optional[Callable[[], int]] = None,
        luma_delta_fn: Optional[Callable[[str], tuple[Optional[float], Optional[float]]]] = None,
        poll_interval_s: float = 1.5,
        post_action_settle_s: float = 2.0,
        post_action_cooldown_s: float = 20.0,
        idle_checkin_min_s: float = 180.0,
        soft_battery_warn_pct: float = 25.0,
        max_queue_size: int = 32,
        session_gen_fn: Optional[Callable[[str], Optional[int]]] = None,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.controller = controller
        self.hw_bb = hw_bb
        self.bb = bb
        self._context_provider = context_provider
        self._reminder_context_provider = reminder_context_provider or context_provider
        self._memory_daemon = memory_daemon
        self._on_memory_event = on_memory_event
        self._memory_reset_generation_fn = memory_reset_generation_fn
        self._luma_delta_fn = luma_delta_fn
        self._session_gen_fn = session_gen_fn
        self._log = log_fn or (lambda _msg: None)

        self.poll_interval_s = max(0.2, float(poll_interval_s))
        self.post_action_settle_s = max(0.0, float(post_action_settle_s))
        self.post_action_cooldown_s = max(0.0, float(post_action_cooldown_s))
        self.idle_checkin_min_s = max(15.0, float(idle_checkin_min_s))
        self.soft_battery_warn_pct = float(soft_battery_warn_pct)
        self.max_queue_size = max(4, int(max_queue_size))

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._reminder_wake_event = threading.Event()
        self._reminder_thread: Optional[threading.Thread] = None

        # Delayed priority queue: heap of (due_mono, seq, pulse, speaker_override)
        self._queue: list[tuple[float, int, WakeupPulse, str]] = []
        self._seq = 0
        self._pending_insights: deque[dict[str, Any]] = deque(maxlen=32)

        # Anti-spam & edge-trigger state
        self._last_post_action_by_cat: dict[str, float] = {}
        self._last_seen_event_by_key: dict[tuple[Optional[int], str, str], float] = {}
        self._soft_low_bat_latched = False
        self._last_idle_checkin_mono = 0.0
        self._last_user_activity_mono = time.monotonic()

        # Telemetry
        self._tick_count = 0
        self._pulses_evaluated = 0
        self._post_action_enqueued = 0
        self._post_action_skipped = 0
        self._hw_transitions = 0
        self._last_tick_ts = 0.0
        self._last_source = ""
        self._last_decision = ""
        self._last_error = ""
        self._last_skipped_no_sessions = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def is_running(self) -> bool:
        with self._lock:
            return (
                not self._stop_event.is_set()
                and self._thread is not None and self._thread.is_alive()
                and self._reminder_thread is not None and self._reminder_thread.is_alive()
            )

    def _has_reasoner(self) -> bool:
        ag = getattr(self.controller, "agent", None)
        if ag is None:
            return False
        if getattr(ag, "_reasoner_fn", None) is not None:
            return True
        llm = getattr(ag, "llm", None)
        return bool(llm is not None and getattr(llm, "configured", False))

    def start(self) -> None:
        with self._lock:
            if self.is_running:
                return
            self._stop_event.set()
            self._wake_event.set()
            self._reminder_wake_event.set()
            self._stop_event = threading.Event()
            self._wake_event = threading.Event()
            self._reminder_wake_event = threading.Event()
            self._thread = threading.Thread(
                target=self._run_loop,
                args=(self._stop_event, self._wake_event),
                name="async-proactive-agent",
                daemon=True,
            )
            self._reminder_thread = threading.Thread(
                target=self._run_reminder_loop,
                args=(self._stop_event, self._reminder_wake_event),
                name="async-proactive-reminders",
                daemon=True,
            )
            self._thread.start()
            self._reminder_thread.start()

    def stop(self, timeout_s: float = 3.0) -> None:
        deadline = time.monotonic() + timeout_s
        with self._lock:
            self._stop_event.set()
            self._wake_event.set()
            self._reminder_wake_event.set()
            threads = (self._thread, self._reminder_thread)
            self._thread = None
            self._reminder_thread = None
        for thread in threads:
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=max(0.0, deadline - time.monotonic()))

    def reset(self) -> None:
        with self._lock:
            self._queue.clear()
            self._pending_insights.clear()
            self._last_post_action_by_cat.clear()
            self._last_seen_event_by_key.clear()
            self._soft_low_bat_latched = False
            self._last_idle_checkin_mono = 0.0
            self._last_user_activity_mono = time.monotonic()
            self._last_source = ""
            self._last_decision = ""
            self._last_error = ""
            self._last_skipped_no_sessions = False
        if self._memory_daemon is not None:
            try:
                self._memory_daemon.drain_insights(max_items=128)
            except Exception:
                pass
        self.controller.reset()

    def wake(self) -> None:
        with self._lock:
            self._last_skipped_no_sessions = False
            self._wake_event.set()
            self._reminder_wake_event.set()

    def touch_user_activity(self, now_mono: Optional[float] = None) -> None:
        with self._lock:
            self._last_user_activity_mono = time.monotonic() if now_mono is None else float(now_mono)

    # ------------------------------------------------------------------
    # Event-driven Hooks (non-blocking for audio/video/orchestrator!)
    # ------------------------------------------------------------------
    def trigger_pulse_async(
        self,
        pulse: WakeupPulse,
        *,
        delay_s: float = 0.0,
        speaker_person_id: str = "",
        expected_reset_gen: Optional[int] = None,
        now_mono: Optional[float] = None,
        origin_session_id: str = "",
        origin_principal_id: str = "",
        origin_principal_role: str = "",
        origin_session_reset_gen: Optional[int] = None,
        _post_action_category: str = "",
    ) -> bool:
        now_m = time.monotonic() if now_mono is None else float(now_mono)
        due = now_m + max(0.0, float(delay_s))
        cur_rgen = int(self.bb.get_reset_generation()) if hasattr(self.bb, "get_reset_generation") else 0
        item_rgen = cur_rgen if expected_reset_gen is None else int(expected_reset_gen)
        if item_rgen != cur_rgen:
            return False
        with self._lock:
            if _post_action_category:
                last_send = self._last_post_action_by_cat.get(_post_action_category, -1e9)
                if now_m - last_send < self.post_action_cooldown_s:
                    self._post_action_skipped += 1
                    return False
            self._seq += 1
            sequence = self._seq
            heapq.heappush(
                self._queue,
                (due, self._seq, pulse, str(speaker_person_id or ""), item_rgen, str(origin_session_id or ""), str(origin_principal_id or ""), str(origin_principal_role or ""), origin_session_reset_gen),
            )
            if len(self._queue) > self.max_queue_size:
                # Keep the most recent/soonest bounded queue entries
                self._queue.sort(key=lambda x: (x[0], -x[1]))
                del self._queue[self.max_queue_size:]
                heapq.heapify(self._queue)
                if not any(item[1] == sequence for item in self._queue):
                    if _post_action_category:
                        self._post_action_skipped += 1
                    return False
            if _post_action_category:
                self._last_post_action_by_cat[_post_action_category] = now_m
                self._post_action_enqueued += 1
        self._wake_event.set()
        return True

    def _recipient_authorization_check(
        self,
        session_id: str,
        generation: Optional[int],
        caller_check: Optional[Callable[[], bool]] = None,
    ) -> Optional[Callable[[], bool]]:
        read_generation = self._session_gen_fn
        if not session_id or read_generation is None:
            return caller_check

        def is_current() -> bool:
            try:
                return (
                    generation is not None and read_generation(session_id) == generation
                    and (caller_check is None or caller_check())
                )
            except Exception:
                return False

        return is_current

    def trigger_pulse_sync(
        self,
        pulse: WakeupPulse,
        *,
        present_persons: Optional[Sequence[str]] = None,
        speaker_person_id: str = "",
        owner_principal_id: str = "",
        session_id: str = "",
        in_speech: Optional[bool] = None,
        is_ai_speaking: Optional[bool] = None,
        mutual_chat: Optional[bool] = None,
        hw_snap: Optional[dict[str, Any]] = None,
        now: Optional[float] = None,
        expected_reset_gen: Optional[int] = None,
        expected_session_reset_gen: Optional[int] = None,
        authorization_check: Optional[Callable[[], bool]] = None,
        runtime_is_current: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        read_reset_gen = getattr(self.bb, "get_reset_generation_fast", None) or getattr(self.bb, "get_reset_generation", lambda: 0)
        live_reset_gen = read_reset_gen()
        start_reset_gen = live_reset_gen if expected_reset_gen is None else expected_reset_gen
        if start_reset_gen != live_reset_gen:
            return {"result": {"action": "DROPPED_RESET", "reason": "reset_before_pulse"}}
        ctx = self._safe_context()
        sp_list_s = [dict(s) for s in (ctx.get("session_principals") or []) if isinstance(s, dict)]
        sess_rec = next((s for s in sp_list_s if session_id and str(s.get("session_id") or "") == str(session_id)), None)
        isolated_unbound = (not session_id) and bool(pulse.image_b64 or owner_principal_id or speaker_person_id or present_persons is not None)
        if session_id:
            eff_sid = str(session_id)
            eff_present = list(present_persons) if present_persons is not None else (list(sess_rec.get("present") or []) if sess_rec else [])
            eff_spk = speaker_person_id or (str(sess_rec.get("speaker_ref") or "") if sess_rec else "")
            eff_owner_pid = str(owner_principal_id or (sess_rec.get("principal_id") if sess_rec else "") or "")
            eff_owner_role = str((sess_rec.get("role") if sess_rec else "") or ("user" if eff_owner_pid else "admin"))
        elif isolated_unbound:
            eff_sid = ""
            eff_present = list(present_persons) if present_persons is not None else []
            eff_spk = str(speaker_person_id or "")
            eff_owner_pid = str(owner_principal_id or "")
            eff_owner_role = "user" if eff_owner_pid else "admin"
        else:
            eff_sid = str(ctx.get("primary_session_id") or "")
            eff_present = list(ctx.get("present") or [])
            eff_spk = str(ctx.get("speaker_ref") or "")
            eff_owner_pid = str(ctx.get("primary_principal_id") or "")
            eff_owner_role = str(ctx.get("primary_principal_role") or ("user" if eff_owner_pid else "admin"))
        eff_in_spk = bool(ctx.get("in_speech", False)) if in_speech is None else bool(in_speech)
        eff_ai_spk = bool(ctx.get("is_ai_speaking", False)) if is_ai_speaking is None else bool(is_ai_speaking)
        eff_mutual = bool(ctx.get("mutual_chat", False)) if mutual_chat is None else bool(mutual_chat)
        eff_hw = hw_snap if hw_snap is not None else self.hw_bb.snapshot()
        if (not pulse.image_b64) and (not isolated_unbound) and (not session_id) and ctx.get("latest_keyframe"):
            pulse.image_b64 = str(ctx.get("latest_keyframe") or "")
        eff_sgen = None
        if sess_rec and sess_rec.get("session_reset_gen") is not None:
            eff_sgen = int(sess_rec["session_reset_gen"])
        elif eff_sid == str(ctx.get("primary_session_id") or "") and ctx.get("primary_session_reset_gen") is not None:
            eff_sgen = int(ctx["primary_session_reset_gen"])
        elif eff_sid and callable(getattr(self, "_session_gen_fn", None)):
            try:
                eff_sgen = self._session_gen_fn(eff_sid)
            except Exception:
                eff_sgen = None

        def session_gen() -> Optional[int]:
            if self._session_gen_fn is None:
                return eff_sgen
            try:
                return self._session_gen_fn(eff_sid)
            except Exception:
                return None

        if expected_session_reset_gen is not None:
            if not eff_sid or eff_sgen != expected_session_reset_gen or session_gen() != expected_session_reset_gen:
                return {"result": {"action": "DROPPED_RESET", "reason": "session_reset_before_pulse"}}
            eff_sgen = expected_session_reset_gen
        recipient_is_current = self._recipient_authorization_check(eff_sid, eff_sgen)
        if read_reset_gen() != start_reset_gen:
            return {"result": {"action": "DROPPED_RESET", "reason": "reset_before_pulse"}}
        if authorization_check is not None and not authorization_check():
            return {"result": {"action": "DROPPED_AUTHORIZATION", "reason": "authentication_expired"}}
        current_capture = (
            (sess_rec or {}).get("observation_is_current") if session_id
            else (None if isolated_unbound else ctx.get("observation_is_current"))
        )

        def observation_is_current() -> bool:
            return (
                read_reset_gen() == start_reset_gen
                and (runtime_is_current is None or runtime_is_current())
                and (recipient_is_current is None or recipient_is_current())
                and (current_capture is None or current_capture())
            )

        out = self.controller.evaluate_pulse(
            pulse,
            present_persons=eff_present,
            speaker_person_id=eff_spk,
            owner_principal_id=eff_owner_pid,
            owner_principal_role=eff_owner_role,
            expected_session_reset_gen=eff_sgen,
            session_gen_fn=session_gen if eff_sid else None,
            session_id=eff_sid,
            in_speech=eff_in_spk,
            is_ai_speaking=eff_ai_spk,
            mutual_chat=eff_mutual,
            hw_snap=eff_hw,
            fresh_social_fn=self._fresh_social,
            expected_reset_gen=start_reset_gen,
            observation_is_current=observation_is_current,
            **({"authorization_check": authorization_check} if authorization_check is not None else {}),
            now=now,
        )
        with self._lock:
            self._pulses_evaluated += 1
            self._last_source = pulse.source
            self._last_decision = str((out.get("decision") or {}).get("decision") or "")
        return out

    def notify_action_completed(
        self,
        *,
        utterance: str,
        tools_used: Sequence[str],
        summary_text: str,
        speaker_person_id: str = "",
        room_name: str = "",
        origin: str = "user",
        expected_reset_gen: Optional[int] = None,
        now_mono: Optional[float] = None,
        origin_session_id: str = "",
        origin_principal_id: str = "",
        origin_principal_role: str = "",
        origin_session_reset_gen: Optional[int] = None,
    ) -> bool:
        """Async post-action hook called when an embodied task finishes.

        Decides whether to enqueue a `task_completed` WakeupPulse so the ProactiveAgent
        can evaluate if a natural follow-up question or helpful suggestion is warranted.
        Strictly blocks recursion on proactive-originated actions (`origin != "user"`).
        """
        now_m = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            self._last_user_activity_mono = now_m

        if expected_reset_gen is not None and hasattr(self.bb, "get_reset_generation"):
            if int(expected_reset_gen) != int(self.bb.get_reset_generation()):
                with self._lock:
                    self._post_action_skipped += 1
                return False

        if origin != "user":
            with self._lock:
                self._post_action_skipped += 1
            return False

        meaningful = [t for t in (tools_used or ()) if t in POST_ACTION_MEANINGFUL_TOOLS]
        if not meaningful:
            with self._lock:
                self._post_action_skipped += 1
            return False

        # Categorize to prevent repeated nagging for the same action category
        cat = self._action_category(meaningful)
        pulse = WakeupPulse(
            source="task_completed",
            summary=(
                f"刚刚完成了用户指令「{(utterance or '')[:60]}」"
                f"（工具: {', '.join(meaningful[:4])}，当前房间: {room_name or '未知'}，"
                f"执行回执: {(summary_text or '')[:100]}）。"
                "请评估是否需要顺手提出一个自然有价值的后续关怀或建议（无必要则输出 SILENT）。"
            ),
            extra={
                "action_category": cat,
                "tools_used": list(meaningful),
                "utterance": (utterance or "")[:120],
                "summary_text": (summary_text or "")[:160],
                "room_name": room_name or "",
            },
        )
        return self.trigger_pulse_async(
            pulse,
            delay_s=self.post_action_settle_s,
            speaker_person_id=speaker_person_id,
            expected_reset_gen=expected_reset_gen,
            now_mono=now_m,
            origin_session_id=origin_session_id,
            origin_principal_id=origin_principal_id,
            origin_principal_role=origin_principal_role,
            origin_session_reset_gen=origin_session_reset_gen,
            _post_action_category=cat,
        )

    def notify_dialogue_settled(
        self,
        *,
        user_text: str,
        speaker_person_id: str = "",
        now_mono: Optional[float] = None,
    ) -> None:
        del user_text, speaker_person_id
        self.touch_user_activity(now_mono=now_mono)

    @staticmethod
    def _action_category(tools: Sequence[str]) -> str:
        tset = set(tools)
        if tset & {"projector_control", "media_player", "presentation_control"}:
            return "media_projection"
        if "fitness_counter" in tset:
            return "fitness"
        if tset & {"inspect_pet_here", "active_visual_inspect"}:
            return "visual_search"
        if tset & {"ensure_room_light", "iot_set_device"}:
            return "lighting_iot"
        if "recover_motion_safe_stop" in tset:
            return "hw_recovery"
        if tset & {"camera_capture", "camera_record"}:
            return "camera"
        return "general_action"

    # ------------------------------------------------------------------
    # Polling Tick (invoked by background thread AND directly by tests)
    # ------------------------------------------------------------------
    def _safe_context(self) -> dict[str, Any]:
        try:
            ctx = self._context_provider() or {}
            return dict(ctx)
        except Exception as exc:
            with self._lock:
                self._last_error = f"context_provider: {exc}"
            return {"has_sessions": False}

    def _fresh_social(self) -> dict[str, Any]:
        ctx = self._safe_context()
        return {
            "in_speech": bool(ctx.get("in_speech", False)),
            "is_ai_speaking": bool(ctx.get("is_ai_speaking", False)),
            "mutual_chat": bool(ctx.get("mutual_chat", False)),
        }

    @staticmethod
    def _was_delivered(out: dict[str, Any]) -> bool:
        act = str((out.get("result") or out).get("action") or "").upper()
        return act in ("SPOKEN", "EXECUTED", "ADMITTED")

    def _poll_reminders(
        self, ctx: dict[str, Any], reset_gen: int, now_wall: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        if not ctx.get("has_sessions"):
            return []
        principal = str(ctx.get("primary_principal_id") or "")
        return self.controller.poll_due_reminders(
            session_id=str(ctx.get("primary_session_id") or ""),
            owner_principal_id=principal,
            owner_principal_role=str(ctx.get("primary_principal_role") or ("user" if principal else "admin")),
            session_principals=list(ctx.get("session_principals") or []),
            expected_reset_gen=reset_gen,
            now=now_wall,
        )

    def _poll_scheduled_playback(
        self, ctx: dict[str, Any], reset_gen: int, *, now_wall: Optional[float] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> bool:
        if ctx.get("in_speech") or ctx.get("is_ai_speaking") or ctx.get("mutual_chat"):
            return False
        sessions = ctx.get("scheduled_playback_sessions", ctx.get("session_principals")) or ()
        return self.controller.poll_due_scheduled_playback(
            sessions, expected_reset_gen=reset_gen, session_gen_fn=self._session_gen_fn,
            clock_is_current=(lambda: not stop_event.is_set()) if stop_event is not None else None,
            now=now_wall,
        )

    def run_single_tick(
        self, *, now_mono: Optional[float] = None, now_wall: Optional[float] = None, poll_reminders: bool = True,
    ) -> dict[str, Any]:
        """Execute one complete asynchronous proactive polling & queue-drain cycle.

        Guarantees at most ONE proactive delivery (`SPOKEN` / `EXECUTED`) per tick and
        re-checks live floor-lock via `fresh_social_fn` after every LLM deliberation!
        """
        now_m = time.monotonic() if now_mono is None else float(now_mono)
        now_w = time.time() if now_wall is None else float(now_wall)
        tick_reset_gen = self.bb.get_reset_generation() if hasattr(self.bb, "get_reset_generation") else 0
        # Capture the wipe fence before reading the observation. The store checks it at insertion.
        read_memory_reset_gen = self._memory_reset_generation_fn
        observed_memory_reset_gen = read_memory_reset_gen() if read_memory_reset_gen else None
        ctx = self._safe_context()
        with self._lock:
            self._tick_count += 1
            self._last_tick_ts = now_w
            self._last_seen_event_by_key = {
                key: timestamp for key, timestamp in self._last_seen_event_by_key.items()
                if now_m - timestamp < SIGHTING_DEBOUNCE_S
            }

        if not ctx.get("has_sessions"):
            # Keep isolated memory daemon alive and sync generation even while idle with 0 sessions
            if self._memory_daemon:
                try:
                    idle_ins = self._memory_daemon.drain_insights()
                    wg_obj = getattr(self.controller, "wg", None)
                    if wg_obj is not None and idle_ins:
                        max_cgen = max((int(i.get("content_memory_gen") or 0) for i in idle_ins if isinstance(i, dict)), default=0)
                        if max_cgen > int(getattr(wg_obj, "_cached_generation", 0)):
                            wg_obj._cached_generation = max_cgen
                except Exception:
                    pass
            # Drop stale overdue pulses (>60s past due) when nobody is connected & back off to poll_interval_s!
            with self._lock:
                self._last_skipped_no_sessions = True
                while self._queue and (now_m - self._queue[0][0]) > 60.0:
                    heapq.heappop(self._queue)
            return {"skipped": "no_sessions", "evaluated": 0}
        with self._lock:
            self._last_skipped_no_sessions = False

        hw_snap = self.hw_bb.snapshot()
        cur_room = str((hw_snap.get("mobility") or {}).get("pose", {}).get("known_room") or "客厅")
        present = list(ctx.get("present") or [])
        cam_on = bool(ctx.get("cam_on", False))
        # Visually seen persons ONLY (never treat off-camera voiceprint speaker as visually in-frame!)
        if "visual_present" in ctx:
            visual_present = list(ctx.get("visual_present") or [])
        else:
            visual_present = list(present) if cam_on else []
        visible_cnt = int(ctx.get("visible_people_count") or 0)
        latest_kf = str(ctx.get("latest_keyframe") or "")
        spk_ref = str(ctx.get("speaker_ref") or "")
        observation_is_current = ctx.get("observation_is_current")
        if observation_is_current is not None and not observation_is_current():
            cam_on = False
            present = []
            visual_present = []
            visible_cnt = 0
            latest_kf = ""
            spk_ref = ""
        primary_sid = str(ctx.get("primary_session_id") or "")
        primary_pid = str(ctx.get("primary_principal_id") or "")
        primary_role = str(ctx.get("primary_principal_role") or ("user" if primary_pid else "admin"))
        primary_sgen = ctx.get("primary_session_reset_gen")
        if primary_sgen is None and primary_sid:
            primary_record = next(
                (
                    sp for sp in (ctx.get("session_principals") or ())
                    if isinstance(sp, dict) and str(sp.get("session_id") or "") == primary_sid
                ),
                {},
            )
            primary_sgen = primary_record.get("session_reset_gen")
            if primary_sgen is None and callable(self._session_gen_fn):
                try:
                    primary_sgen = self._session_gen_fn(primary_sid)
                except Exception:
                    pass
        primary_authorized = self._recipient_authorization_check(primary_sid, primary_sgen)
        in_spk = bool(ctx.get("in_speech", False))
        ai_spk = bool(ctx.get("is_ai_speaking", False))
        mutual = bool(ctx.get("mutual_chat", False))
        evaluated = 0
        delivered_this_tick = False

        if in_spk:
            self.touch_user_activity(now_mono=now_m)

        # 1) Record visual sightings of registered people, debouncing consecutive sightings in the same room.
        if self._on_memory_event is not None and cam_on and visual_present:
            # An observation rejected after a wipe must not debounce sightings in the new generation.
            observation_metadata = {}
            if observed_memory_reset_gen is not None:
                observation_metadata = {
                    "expected_mem_reset_gen": observed_memory_reset_gen, "ts": now_w,
                }
            if observation_is_current is not None:
                observation_metadata["authorization_check"] = observation_is_current
            observation_scope = {}
            if primary_sid and primary_pid and type(primary_sgen) is int and observation_is_current is not None:
                observation_scope = {
                    "session_id": primary_sid,
                    "session_reset_gen": primary_sgen,
                    "caller_principal_id": primary_pid,
                    "caller_role": primary_role,
                }
            for p_ref in visual_present:
                person_key = (observed_memory_reset_gen, str(p_ref))
                sighting_key = (*person_key, cur_room)
                with self._lock:
                    if sighting_key in self._last_seen_event_by_key:
                        continue
                    previous = next(
                        ((key, ts) for key, ts in self._last_seen_event_by_key.items() if key[:2] == person_key),
                        None,
                    )
                    if previous is not None:
                        previous_key, previous_at = previous
                        if previous_at > now_m:
                            continue
                        del self._last_seen_event_by_key[previous_key]
                    self._last_seen_event_by_key[sighting_key] = now_m
                    if len(self._last_seen_event_by_key) > MAX_SIGHTING_DEBOUNCE_KEYS:
                        self._last_seen_event_by_key.pop(next(iter(self._last_seen_event_by_key)))
                try:
                    event_id = self._on_memory_event(
                        "vision_person_seen",
                        {"person_id": p_ref, "room_name": cur_room, **observation_scope},
                        **observation_metadata,
                    )
                except Exception:
                    event_id = 0
                if type(event_id) is int and event_id <= 0:
                    with self._lock:
                        if self._last_seen_event_by_key.get(sighting_key) == now_m:
                            del self._last_seen_event_by_key[sighting_key]
                            if previous is not None:
                                self._last_seen_event_by_key[previous[0]] = previous[1]

        # 2) Track ignored proactive timeout + flush deferred decisions once floor clears
        self.controller.shell.check_ignored_timeout(ignore_after_s=18.0, now=now_w)
        if not (in_spk or ai_spk or mutual):
            flushed = self.controller.shell.flush_deferred(
                in_speech=in_spk,
                is_ai_speaking=ai_spk,
                mutual_chat=mutual,
                orch=self.controller.orch,
                hw_snap=hw_snap,
                now=now_w,
            )
            if any(self._was_delivered(r) for r in (flushed or [])):
                delivered_this_tick = True

        def _lookup_sess_gen(target_sid: str) -> Optional[int]:
            if not target_sid:
                return None
            if callable(getattr(self, "_session_gen_fn", None)):
                try:
                    v = self._session_gen_fn(target_sid)
                    return int(v) if v is not None else None
                except Exception:
                    return None
            c_now = self._safe_context()
            if (
                str(c_now.get("primary_session_id") or "") == target_sid
                and c_now.get("primary_session_reset_gen") is not None
            ):
                return int(c_now["primary_session_reset_gen"])
            for sp in (c_now.get("session_principals") or []):
                if isinstance(sp, dict) and str(sp.get("session_id") or "") == target_sid and sp.get("session_reset_gen") is not None:
                    return int(sp["session_reset_gen"])
            return None

        # Manual ticks also serve callers driving their own clock.
        due_res = self._poll_reminders(ctx, tick_reset_gen, now_wall) if poll_reminders else []
        evaluated += len(due_res)
        if any(self._was_delivered(r) for r in (due_res or [])):
            delivered_this_tick = True
        if poll_reminders and not delivered_this_tick and self._poll_scheduled_playback(ctx, tick_reset_gen, now_wall=now_wall):
            evaluated += 1
            delivered_this_tick = True

        # 4) Drain due event-driven pulses (at most 1 per tick once a delivery occurs, avoiding proposal clobbering)
        if not delivered_this_tick:
            ready_item: Optional[tuple[WakeupPulse, str, int, str, str, str]] = None
            sess_principals = list(ctx.get("session_principals") or [])
            while self._queue and self._queue[0][0] <= now_m:
                with self._lock:
                    if not (self._queue and self._queue[0][0] <= now_m):
                        break
                    popped = heapq.heappop(self._queue)
                p_item = popped[2]
                spk_ov = popped[3]
                item_rgen = int(popped[4]) if len(popped) > 4 else tick_reset_gen
                o_sid = str(popped[5] or "") if len(popped) > 5 else ""
                o_pid = str(popped[6] or "") if len(popped) > 6 else ""
                o_role = str(popped[7] or "") if len(popped) > 7 else ""
                o_sgen = popped[8] if len(popped) > 8 else None
                live_rgen = int(self.bb.get_reset_generation()) if hasattr(self.bb, "get_reset_generation") else tick_reset_gen
                if item_rgen != live_rgen:
                    continue
                eff_sid, eff_pid, eff_role = primary_sid, primary_pid, primary_role
                eff_sgen = o_sgen
                if o_sid:
                    matched_s = next((sp for sp in sess_principals if sp.get("session_id") == o_sid and (not o_pid or sp.get("principal_id") == o_pid)), None)
                    if matched_s is None:
                        continue
                    eff_sid = o_sid
                    eff_pid = str(matched_s.get("principal_id") or o_pid)
                    eff_role = str(matched_s.get("role") or o_role or "user")
                    if eff_sgen is None:
                        eff_sgen = matched_s.get("session_reset_gen")
                elif o_pid:
                    eff_pid = o_pid
                    eff_role = o_role or "user"
                    if sess_principals:
                        matched_s = next((sp for sp in sess_principals if sp.get("principal_id") == o_pid), None)
                        if matched_s is None:
                            continue
                        eff_sid = str(matched_s.get("session_id") or "")
                        eff_role = str(matched_s.get("role") or eff_role)
                        if eff_sgen is None and matched_s.get("session_reset_gen") is not None:
                            eff_sgen = int(matched_s["session_reset_gen"])
                    elif primary_pid and o_pid != primary_pid:
                        continue
                if eff_sgen is not None and eff_sid:
                    live_sg = _lookup_sess_gen(eff_sid)
                    if live_sg != int(eff_sgen):
                        continue
                if eff_sgen is None and eff_sid:
                    eff_sgen = primary_sgen if eff_sid == primary_sid else _lookup_sess_gen(eff_sid)
                ready_item = (p_item, spk_ov, item_rgen, eff_sid, eff_pid, eff_role, eff_sgen)
                break
            if ready_item is not None:
                p_item, spk_ov, item_rgen, eff_sid, eff_pid, eff_role, eff_sgen = ready_item
                eff_kf = latest_kf
                eff_present = present
                eff_spk = spk_ref
                eff_observation_check = observation_is_current
                if eff_pid or eff_sid:
                    rec_s = next((sp for sp in sess_principals if eff_sid and sp.get("session_id") == eff_sid), None)
                    if rec_s is not None:
                        eff_kf = str(rec_s.get("latest_keyframe") or "") if ("latest_keyframe" in rec_s) else ""
                        eff_present = list(rec_s.get("present") or [])
                        eff_spk = str(rec_s.get("speaker_ref") or "")
                        eff_observation_check = rec_s.get("observation_is_current")
                    elif eff_sid and eff_sid != primary_sid:
                        eff_kf = ""
                        eff_present = []
                        eff_spk = ""
                        eff_observation_check = None
                if not p_item.image_b64 and eff_kf:
                    p_item.image_b64 = eff_kf
                queued_authorized = self._recipient_authorization_check(eff_sid, eff_sgen)
                out = self.controller.evaluate_pulse(
                    p_item,
                    present_persons=eff_present,
                    speaker_person_id=spk_ov or eff_spk,
                    session_id=eff_sid,
                    owner_principal_id=eff_pid,
                    owner_principal_role=eff_role,
                    in_speech=in_spk,
                    is_ai_speaking=ai_spk,
                    mutual_chat=mutual,
                    hw_snap=hw_snap,
                    fresh_social_fn=self._fresh_social,
                    expected_reset_gen=item_rgen,
                    expected_session_reset_gen=eff_sgen,
                    session_gen_fn=(lambda _sid=eff_sid: _lookup_sess_gen(_sid)),
                    observation_is_current=eff_observation_check,
                    **({"authorization_check": queued_authorized} if queued_authorized is not None else {}),
                    now=now_wall,
                )
                evaluated += 1
                if self._was_delivered(out):
                    delivered_this_tick = True
                with self._lock:
                    self._pulses_evaluated += 1
                    self._last_source = p_item.source
                    self._last_decision = str((out.get("decision") or {}).get("decision") or "")

        # 5) Soft hardware state edge transitions (e.g., battery crossing <= 25% while not charging)
        pwr = hw_snap.get("power") or {}
        try:
            bat_pct = float(pwr.get("battery_pct", 100.0))
        except (TypeError, ValueError):
            bat_pct = 100.0
        charging = bool(pwr.get("charging", False))
        trigger_soft_bat = False
        can_evaluate_battery = not delivered_this_tick and self._has_reasoner()
        with self._lock:
            if charging or bat_pct > self.soft_battery_warn_pct + 5.0:
                self._soft_low_bat_latched = False
            elif can_evaluate_battery and bat_pct <= self.soft_battery_warn_pct and not self._soft_low_bat_latched:
                self._soft_low_bat_latched = True
                trigger_soft_bat = True
        if trigger_soft_bat:
            p_hw = WakeupPulse(
                source="hardware_delta",
                summary=f"机器人当前电量降至 {bat_pct:.0f}% 且未在充电，可评估是否礼貌提醒用户安排充电。",
                extra={"battery_pct": bat_pct, "charging": charging},
            )
            handled = False
            try:
                out = self.controller.evaluate_pulse(
                    p_hw,
                    present_persons=present,
                    speaker_person_id=spk_ref,
                    session_id=primary_sid,
                    owner_principal_id=primary_pid,
                    owner_principal_role=primary_role,
                    in_speech=in_spk,
                    is_ai_speaking=ai_spk,
                    mutual_chat=mutual,
                    hw_snap=hw_snap,
                    fresh_social_fn=self._fresh_social,
                    expected_reset_gen=tick_reset_gen,
                    expected_session_reset_gen=primary_sgen,
                    session_gen_fn=(lambda _sid=primary_sid: _lookup_sess_gen(_sid)),
                    **({"authorization_check": primary_authorized} if primary_authorized is not None else {}),
                    now=now_wall,
                )
                action = (out.get("result") or {}).get("action")
                handled = bool(action) and action not in ("DROPPED_RESET", "DROPPED_AUTHORIZATION")
            finally:
                observed_generation = self.bb.get_reset_generation() if hasattr(self.bb, "get_reset_generation") else 0
                with self._lock:
                    if observed_generation == tick_reset_gen:
                        if handled:
                            self._hw_transitions += 1
                        else:
                            self._soft_low_bat_latched = False
            evaluated += 1
            if self._was_delivered(out):
                delivered_this_tick = True
            with self._lock:
                self._pulses_evaluated += 1
                self._last_source = p_hw.source
                self._last_decision = str((out.get("decision") or {}).get("decision") or "")

        # 6) Insights from isolated AsyncMemoryDaemon process -> bounded queue (no loss across ticks!)
        if not delivered_this_tick:
            with self._lock:
                _ins_cap = max(0, 32 - len(self._pending_insights))
            new_ins = []
            if _ins_cap > 0 and self._memory_daemon:
                try:
                    new_ins = self._memory_daemon.drain_insights(max_items=min(16, _ins_cap))
                except TypeError:
                    new_ins = self._memory_daemon.drain_insights()
            with self._lock:
                if new_ins:
                    self._pending_insights.extend(new_ins)
            wg_obj = getattr(self.controller, "wg", None)
            cur_rgen = wg_obj.get_reset_epoch_generation() if wg_obj is not None else 0
            inspected_ins = 0
            while inspected_ins < 4:
                with self._lock:
                    if not self._pending_insights:
                        break
                    ins = self._pending_insights.popleft()
                inspected_ins += 1
                if wg_obj is not None:
                    cgen = int(ins.get("content_memory_gen") or 0)
                    if cgen > int(getattr(wg_obj, "_cached_generation", 0)):
                        wg_obj._cached_generation = cgen
                ins_rgen = ins.get("reset_epoch_gen")
                if wg_obj is not None and ins_rgen is not None and int(ins_rgen) != cur_rgen:
                    continue
                ins_role = str(ins.get("owner_role") or "").strip().lower()
                ins_pid = str(ins.get("owner_principal_id") or "").strip()
                ins_person_id = str(ins.get("person_id") or "").strip()
                ins_kind = str(ins.get("kind") or "")
                observation_session = str(ins.get("session_id") or "") if ins_kind == "person_returned" else ""
                observation_gen = ins.get("session_reset_gen")
                if ins_kind == "person_returned" and not observation_session:
                    continue
                target_m_sid, target_m_pid, target_m_role = primary_sid, primary_pid, primary_role
                target_m_present, target_m_spk = present, spk_ref
                sess_p_mem = list(ctx.get("session_principals") or [])
                is_owned_or_private = bool(ins_pid or ins_person_id or ins_role == "admin" or ins_kind in ("memory_conflict", "person_returned", "semantic_update"))
                if is_owned_or_private:
                    owner_candidates = {x for x in (ins_pid, ins_person_id) if x}
                    matched_m = None
                    for sp in sess_p_mem:
                        sp_pid = str(sp.get("principal_id") or "").strip()
                        if observation_session:
                            if (
                                ins_pid and sp_pid == ins_pid and sp.get("role") == ins_role
                                and sp.get("session_id") == observation_session
                                and type(observation_gen) is int and sp.get("session_reset_gen") == observation_gen
                            ):
                                matched_m = sp
                                break
                            continue
                        sp_owned = ({sp_pid} | set(wg_obj.resolve_owned_person_ids(sp_pid) or ())) if (sp_pid and wg_obj is not None and hasattr(wg_obj, "resolve_owned_person_ids")) else ({sp_pid} if sp_pid else set())
                        if owner_candidates and (owner_candidates & sp_owned):
                            matched_m = sp
                            break
                        if (not owner_candidates) and ins_role == "admin" and str(sp.get("role") or "").lower() == "admin":
                            matched_m = sp
                            break
                    if matched_m is not None:
                        target_m_sid = str(matched_m.get("session_id") or primary_sid)
                        target_m_pid = str(matched_m.get("principal_id") or ins_pid or primary_pid)
                        target_m_role = str(matched_m.get("role") or ("user" if target_m_pid else "admin"))
                        if "present" in matched_m:
                            target_m_present = list(matched_m.get("present") or ())
                        if "speaker_ref" in matched_m:
                            target_m_spk = str(matched_m.get("speaker_ref") or "")
                    elif observation_session or sess_p_mem:
                        continue
                    else:
                        prim_owned = ({primary_pid} | set(wg_obj.resolve_owned_person_ids(primary_pid) or ())) if (primary_pid and wg_obj is not None and hasattr(wg_obj, "resolve_owned_person_ids")) else ({primary_pid} if primary_pid else set())
                        if owner_candidates:
                            if not (owner_candidates & prim_owned) and not (primary_role == "admin" and not ins_pid):
                                continue
                        elif primary_role != "admin":
                            continue
                p_mem = WakeupPulse(
                    source="memory_delta",
                    summary=str(ins.get("reason") or "后台记忆系统更新了新信息"),
                    extra=ins,
                )
                target_generation = _lookup_sess_gen(target_m_sid)
                observation_authorized = None
                if observation_session:
                    if target_generation != observation_gen or wg_obj is None:
                        continue
                    forget_state = wg_obj.get_person_forget_state()
                    if forget_state[1]:
                        continue
                    profile = wg_obj.get_person_profile(ins_person_id, include_owner=True)
                    if not profile or profile["person_id"] != ins_person_id:
                        continue
                    profile_owner = profile["owner_principal_id"]
                    if profile_owner and profile_owner != target_m_pid:
                        continue
                    if not profile_owner and target_m_role != "admin" and ins_person_id != target_m_pid:
                        continue
                    observation_authorized = lambda expected=forget_state: wg_obj.get_person_forget_state() == expected
                    if not observation_authorized():
                        continue
                target_authorized = self._recipient_authorization_check(
                    target_m_sid, target_generation, observation_authorized,
                )
                out = self.controller.evaluate_pulse(
                    p_mem,
                    present_persons=target_m_present,
                    speaker_person_id=target_m_spk,
                    session_id=target_m_sid,
                    owner_principal_id=target_m_pid,
                    owner_principal_role=target_m_role,
                    in_speech=in_spk,
                    is_ai_speaking=(ai_spk or delivered_this_tick),
                    mutual_chat=mutual,
                    hw_snap=hw_snap,
                    fresh_social_fn=self._fresh_social,
                    expected_reset_gen=tick_reset_gen,
                    expected_session_reset_gen=target_generation,
                    session_gen_fn=(lambda _sid=target_m_sid: _lookup_sess_gen(_sid)),
                    **({"authorization_check": target_authorized} if target_authorized is not None else {}),
                    now=now_wall,
                )
                evaluated += 1
                if self._was_delivered(out):
                    delivered_this_tick = True
                with self._lock:
                    self._pulses_evaluated += 1
                    self._last_source = p_mem.source
                    self._last_decision = str((out.get("decision") or {}).get("decision") or "")
                if delivered_this_tick:
                    break

        # 7) Domain-agnostic visual novelty (ONLY when camera is genuinely ON!) vs audio-only calm idle check-in
        if (not delivered_this_tick) and self._has_reasoner():
            if cam_on and (visual_present or visible_cnt > 0 or latest_kf):
                luma, fdelta = (None, None)
                if self._luma_delta_fn is not None and latest_kf:
                    try:
                        luma, fdelta = self._luma_delta_fn(latest_kf)
                    except Exception:
                        luma, fdelta = (None, None)
                pulse_v = None
                if observation_is_current is None or observation_is_current():
                    pulse_v = self.controller.wakeup.observe_vision_state(
                        present_persons=visual_present,
                        visible_people_count=visible_cnt,
                        cam_on=cam_on,
                        scene_luma=luma,
                        frame_delta=fdelta,
                        image_b64=latest_kf,
                        now=now_w,
                    )
                if pulse_v is not None:
                    out = self.controller.evaluate_pulse(
                        pulse_v,
                        present_persons=present,
                        speaker_person_id=spk_ref,
                        session_id=primary_sid,
                        owner_principal_id=primary_pid,
                        owner_principal_role=primary_role,
                        in_speech=in_spk,
                        is_ai_speaking=ai_spk,
                        mutual_chat=mutual,
                        hw_snap=hw_snap,
                        fresh_social_fn=self._fresh_social,
                        expected_reset_gen=tick_reset_gen,
                        expected_session_reset_gen=primary_sgen,
                        session_gen_fn=(lambda _sid=primary_sid: _lookup_sess_gen(_sid)),
                        observation_is_current=observation_is_current,
                        **({"authorization_check": primary_authorized} if primary_authorized is not None else {}),
                        now=now_wall,
                    )
                    evaluated += 1
                    with self._lock:
                        self._pulses_evaluated += 1
                        self._last_source = pulse_v.source
                        self._last_decision = str((out.get("decision") or {}).get("decision") or "")
            else:
                # Audio-only / off-camera calm idle check-in timer (strictly cooldown-gated)
                has_active_tasks = bool(self.controller.orch and self.controller.orch.has_active_tasks())
                has_pending = self.bb.get_pending_proposal(now=now_w) is not None
                do_idle_ci = False
                idle_s = 0.0
                with self._lock:
                    idle_s = now_m - self._last_user_activity_mono
                    since_last_ci = now_m - self._last_idle_checkin_mono
                    if (
                        idle_s >= self.idle_checkin_min_s
                        and since_last_ci >= self.idle_checkin_min_s
                        and not (in_spk or ai_spk or mutual or has_active_tasks or has_pending)
                    ):
                        self._last_idle_checkin_mono = now_m
                        do_idle_ci = True
                if do_idle_ci:
                    p_idle = WakeupPulse(
                        source="ambient_heartbeat",
                        summary=f"用户已安静 {int(idle_s)} 秒，执行一次低打扰常规巡检（无明显关怀价值请输出 SILENT）。",
                        extra={"idle_s": round(idle_s, 1), "cam_on": cam_on},
                    )
                    out = self.controller.evaluate_pulse(
                        p_idle,
                        present_persons=present,
                        speaker_person_id=spk_ref,
                        session_id=primary_sid,
                        owner_principal_id=primary_pid,
                        owner_principal_role=primary_role,
                        in_speech=in_spk,
                        is_ai_speaking=ai_spk,
                        mutual_chat=mutual,
                        hw_snap=hw_snap,
                        fresh_social_fn=self._fresh_social,
                        expected_reset_gen=tick_reset_gen,
                        expected_session_reset_gen=primary_sgen,
                        session_gen_fn=(lambda _sid=primary_sid: _lookup_sess_gen(_sid)),
                        **({"authorization_check": primary_authorized} if primary_authorized is not None else {}),
                        now=now_wall,
                    )
                    evaluated += 1
                    with self._lock:
                        self._pulses_evaluated += 1
                        self._last_source = p_idle.source
                        self._last_decision = str((out.get("decision") or {}).get("decision") or "")

        return {"skipped": "", "evaluated": evaluated, "delivered": delivered_this_tick}

    def _next_wait_seconds(self) -> float:
        with self._lock:
            if self._last_skipped_no_sessions or not self._queue:
                return self.poll_interval_s
            due = self._queue[0][0]
        rem = due - time.monotonic()
        if rem <= 0.0:
            return self.poll_interval_s
        return min(self.poll_interval_s, max(0.05, rem))

    def _run_loop(self, stop_event: threading.Event, wake_event: threading.Event) -> None:
        while not stop_event.is_set():
            wait_s = self._next_wait_seconds()
            wake_event.wait(timeout=wait_s)
            wake_event.clear()
            if stop_event.is_set():
                break
            try:
                self.run_single_tick(poll_reminders=False)
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
                self._log(f"ASYNC_PROACTIVE_AGENT_WARN: {exc}")

    def _run_reminder_loop(self, stop_event: threading.Event, wake_event: threading.Event) -> None:
        while not stop_event.is_set():
            context = {}
            try:
                reset_gen = self.bb.get_reset_generation()
                context = self._reminder_context_provider() or {}
                if not stop_event.is_set() and self.bb.get_reset_generation() == reset_gen:
                    due = self._poll_reminders(context, reset_gen)
                    with self._lock:
                        self._pulses_evaluated += len(due)
            except Exception as exc:
                self._log(f"ASYNC_PROACTIVE_REMINDER_WARN: {type(exc).__name__}")
            try:
                if context and not stop_event.is_set() and self.bb.get_reset_generation() == reset_gen:
                    if self._poll_scheduled_playback(context, reset_gen, stop_event=stop_event):
                        with self._lock:
                            self._pulses_evaluated += 1
            except Exception as exc:
                self._log(f"ASYNC_PROACTIVE_PLAYBACK_WARN: {type(exc).__name__}")
            wake_event.wait(timeout=self.poll_interval_s)
            wake_event.clear()

    def get_status(self, *, include_sensitive: bool = False) -> dict[str, Any]:
        prop = self.bb.get_pending_proposal()
        with self._lock:
            out: dict[str, Any] = {
                "running": self.is_running,
                "has_reasoner": self._has_reasoner(),
                "poll_interval_s": self.poll_interval_s,
                "tick_count": self._tick_count,
                "pulses_evaluated": self._pulses_evaluated,
                "post_action_enqueued": self._post_action_enqueued,
                "post_action_skipped": self._post_action_skipped,
                "hw_transitions": self._hw_transitions,
                "queue_depth": len(self._queue),
                "last_tick_ts": round(self._last_tick_ts, 3),
                "last_source": self._last_source,
                "last_decision": self._last_decision,
                "has_pending_proposal": bool(prop),
            }
            if include_sensitive:
                out["last_error"] = self._last_error
                out["pending_proposal"] = prop
            return out
