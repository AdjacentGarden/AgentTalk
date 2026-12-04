"""Deterministic 4-Pass Plan Compiler & Safety/Precondition Guard (v9).

Sits strictly between ReactivePlanner (or ProactiveAgent) and AsyncPreemptibleOrchestrator:
  Pass 1: Tool existence, runtime availability (`ToolSpec.available`), and parameter clamping
  Pass 2: Hardware-blackboard precondition auto-injection & active-lease deduplication
          (never re-opens already-on projector or re-raises already-up head; auto-prepends
           head/projector when missing; auto-tears-down projector/head before chassis motion)
  Pass 3: Causal dependency auto-wiring + topological acyclicity verification
  Pass 4: Hard SafetyKernel enforcement (indoor, irreversible IoT, wheel lock, battery, cams)

Also exposes `check_proactive_act_authorization()` so any autonomous `ACT` decision from
ProactiveAgent is verified for reversibility, low-risk, Tier 2 user grant, and zero resource
collision with active user tasks — gracefully downgrading to `SPEAK + PendingProposal` otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from .safety_kernel import (
    RELATIVE_MOTION_SEQUENCE_ERROR, RELATIVE_MOTION_TOOLS, SafetyKernel, normalize_camera_selector, safe_float,
)
from .tool_registry import TOOL_REGISTRY, get_action_tool_spec, is_presentation_status, resolve_node_resources, resources_conflict


_CHASSIS_MOTION_TOOLS = frozenset({"navigate_to_room", "move_delta", "rotate_deg", "start_follow_user"})
_PROJECTION_START_ACTIONS = frozenset({"play", "resume", "open"})
_PRESENTATION_PAGE_ACTIONS = frozenset({"next_page", "prev_page", "goto_page"})


@dataclass
class CompiledPlan:
    tasks: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[dict[str, str]] = field(default_factory=list)
    keep_alive: list[str] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
    stripped_count: int = 0
    reused_preconditions: list[str] = field(default_factory=list)
    reused_dependencies: dict[str, list[str]] = field(default_factory=dict)
    injected_preconditions: list[str] = field(default_factory=list)
    has_cycle: bool = False


def expand_reused_dependencies(
    dependencies: Iterable[str], reused: Mapping[str, Sequence[str]],
) -> list[str]:
    """Resolve reused steps to the work still required to satisfy them."""
    resolved: dict[str, None] = {}
    active: set[str] = set()
    expanded: set[str] = set()

    def visit(dep: str) -> None:
        if dep not in reused or dep in active:
            resolved[dep] = None
        elif dep not in expanded:
            active.add(dep)
            for prerequisite in reused[dep]:
                visit(prerequisite)
            active.remove(dep)
            expanded.add(dep)

    for dependency in dependencies:
        visit(dependency)
    return list(resolved)


def _clamp_tool_args(tool: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    clean = dict(args or {})
    notes: list[str] = []
    if tool == "head_control":
        p = safe_float(clean.get("pitch_deg"), 0.0)
        clamped = max(-20.0, min(40.0, p))
        if clamped != p:
            notes.append(f"head_control.pitch_deg clamped {p}->{clamped}")
        clean["pitch_deg"] = clamped
    elif tool == "move_delta":
        raw_d = clean["forward_m"] if "forward_m" in clean else clean.get("distance_m")
        d = safe_float(raw_d, 0.0)
        clamped = max(-2.0, min(2.0, d))
        if clamped != d:
            notes.append(f"move_delta.forward_m clamped {d}->{clamped}")
        clean["forward_m"] = clamped
        clean.pop("distance_m", None)
    elif tool == "rotate_deg":
        raw_deg = clean["delta_deg"] if "delta_deg" in clean else clean.get("angle_deg")
        deg = safe_float(raw_deg, 0.0)
        clamped = max(-360.0, min(360.0, deg))
        clean["delta_deg"] = clamped
        clean.pop("angle_deg", None)
    elif tool in ("start_follow_user", "modify_follow_speed"):
        sp = safe_float(clean.get("speed_mps"), 0.75)
        clean["speed_mps"] = max(0.2, min(1.2, sp))
    elif tool == "fitness_counter":
        ex = str(clean.get("exercise") or "push_up").strip().lower()
        if ex not in ("push_up", "squat", "pull_up"):
            ex = "push_up"
        clean["exercise"] = ex
        cnt = int(safe_float(clean.get("target_count"), 5.0))
        clean["target_count"] = max(1, min(50, cnt))
        clean["demo_video"] = bool(clean.get("demo_video", False))
    elif tool == "projector_control":
        pw = str(clean.get("power") or "on").strip().lower()
        clean["power"] = "off" if pw == "off" else "on"
        mode = str(clean.get("mode") or ("idle" if clean["power"] == "off" else "movie")).strip().lower()
        if mode not in ("movie", "fitness_demo", "meeting", "idle"):
            mode = "movie"
        clean["mode"] = mode
    elif tool == "media_player":
        act = str(clean.get("action") or "play").strip().lower()
        if act not in ("play", "pause", "resume", "stop"):
            act = "play"
        clean["action"] = act
    elif tool == "presentation_control":
        act = str(clean.get("action") or "status").strip().lower()
        if act not in ("open", "next_page", "prev_page", "goto_page", "status", "close"):
            act = "status"
        clean["action"] = act
        if clean.get("page") is not None:
            clean["page"] = max(1, min(500, int(safe_float(clean.get("page"), 1.0))))
    elif tool in ("camera_capture", "camera_record"):
        clean["camera"] = normalize_camera_selector(clean.get("camera"))
        if tool == "camera_record":
            dur = safe_float(clean.get("duration_s"), 5.0)
            clean["duration_s"] = max(3.0, min(30.0, dur))
    elif tool == "audio_volume_control":
        act = str(clean.get("action") or "up").strip().lower()
        if act not in ("up", "down", "set", "mute", "unmute"):
            act = "up"
        clean["action"] = act
        if clean.get("delta_pct") is not None:
            clean["delta_pct"] = max(5, min(50, int(safe_float(clean.get("delta_pct"), 15.0))))
        if clean.get("level_pct") is not None:
            clean["level_pct"] = max(0, min(100, int(safe_float(clean.get("level_pct"), 60.0))))
    elif tool == "autonomy_grant_manage":
        tier = int(safe_float(clean.get("autonomy_tier"), 2.0))
        clean["autonomy_tier"] = max(0, min(2, tier))
    return clean, notes


_READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "query_hardware_state",
        "run_hardware_self_check",
        "query_online_info",
        "memory_query",
    }
)


def find_dag_cycle_nodes(nodes: Iterable[Any]) -> set[str]:
    """Return node IDs participating in or blocked by a cycle in an assembled DAG."""
    adj: dict[str, list[str]] = {}
    for nd in nodes:
        nid = str(nd.get("id") if isinstance(nd, dict) else getattr(nd, "id", "") or "").strip()
        if not nid:
            continue
        deps = nd.get("depends_on") if isinstance(nd, dict) else getattr(nd, "depends_on", ())
        adj[nid] = [str(d) for d in (deps or ()) if str(d)]
    state: dict[str, int] = {}
    in_cycle: set[str] = set()
    def _dfs(u: str, path: list[str]) -> None:
        st = state.get(u, 0)
        if st == 1:
            if u in path:
                in_cycle.update(path[path.index(u):])
            else:
                in_cycle.add(u)
            return
        if st == 2:
            return
        state[u] = 1
        path.append(u)
        for dep in adj.get(u, ()):
            if dep in adj:
                _dfs(dep, path)
        path.pop()
        state[u] = 2
    for nid in list(adj.keys()):
        if state.get(nid, 0) == 0:
            _dfs(nid, [])
    return in_cycle


def _is_read_only_safe_task(task: dict[str, Any]) -> bool:
    tool = str((task or {}).get("tool") or "").strip()
    if tool in _READ_ONLY_TOOLS:
        return True
    args = (task or {}).get("args") or {}
    if is_presentation_status(tool, args):
        return True
    if tool in ("reminder_manage", "autonomy_grant_manage"):
        return str(args.get("action") or "list").strip().lower() == "list"
    return False


def _detect_and_break_cycles(
    tasks: list[dict[str, Any]],
    prior_ids: Sequence[str] = (),
    allow_unresolved_deps: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    """Ensure DAG is strictly acyclic while preserving valid forward references & prior_ids."""
    prior_set = {str(x) for x in (prior_ids or ()) if str(x)}
    batch_ids = {str(t.get("id") or "") for t in tasks if str(t.get("id") or "")}
    known_ids = batch_ids | prior_set
    cleaned_map: dict[str, dict[str, Any]] = {}
    ordered_ids: list[str] = []
    had_cycle = False

    for t in tasks:
        tid = str(t.get("id") or "")
        deps_raw = [str(d) for d in (t.get("depends_on") or []) if str(d)]
        deps_kept: list[str] = []
        for d in deps_raw:
            if d == tid:
                had_cycle = True
                continue
            if (not allow_unresolved_deps) and (d not in known_ids):
                continue
            if d not in deps_kept:
                deps_kept.append(d)
        nt = dict(t)
        nt["depends_on"] = deps_kept
        cleaned_map[tid] = nt
        ordered_ids.append(tid)

    # Ordered reachability cycle-breaking: break edges in original task order (preserves valid forward refs & priority)
    def _is_reachable(start: str, target: str) -> bool:
        seen: set[str] = set()
        stack: list[str] = [start]
        while stack:
            cur = stack.pop()
            if cur == target:
                return True
            if cur in seen or cur not in cleaned_map:
                continue
            seen.add(cur)
            for nxt in cleaned_map[cur]["depends_on"]:
                if nxt not in seen:
                    stack.append(nxt)
        return False

    for tid in ordered_ids:
        kept: list[str] = []
        for dep in cleaned_map[tid]["depends_on"]:
            if dep in cleaned_map and _is_reachable(dep, tid):
                had_cycle = True
                continue
            kept.append(dep)
        cleaned_map[tid]["depends_on"] = kept

    # Topological ordering preserving original relative order where independent
    emitted: set[str] = set()
    topo_out: list[dict[str, Any]] = []

    def _emit(u: str) -> None:
        if u in emitted or u not in cleaned_map:
            return
        for dep in cleaned_map[u]["depends_on"]:
            if dep in cleaned_map:
                _emit(dep)
        emitted.add(u)
        topo_out.append(cleaned_map[u])

    for tid in ordered_ids:
        _emit(tid)

    return topo_out, had_cycle


class PlanCompiler:
    """Deterministic 4-pass compiler enforcing availability, hardware preconditions, acyclicity & safety."""

    @staticmethod
    def deferred_safe_stop_ids(tasks: Sequence[dict[str, Any]]) -> set[str]:
        recovery = {
            str(task["id"]) for task in tasks
            if task.get("tool") == "recover_motion_safe_stop" and task.get("id")
        }
        if not recovery:
            return set()
        dependents: dict[str, set[str]] = {}
        for task in tasks:
            if task.get("id"):
                for dependency in task.get("depends_on") or ():
                    dependents.setdefault(str(dependency), set()).add(str(task["id"]))
        seen = set(recovery)
        pending = list(recovery)
        while pending:
            for successor in dependents.get(pending.pop(), ()):
                if successor not in seen:
                    seen.add(successor)
                    pending.append(successor)
        return seen - recovery

    @classmethod
    def compile(
        cls,
        utterance: str,
        raw_tasks: Sequence[dict[str, Any]],
        raw_rejected: Sequence[dict[str, str]],
        iot_devices: list[dict[str, Any]],
        hw_snap: dict[str, Any],
        *,
        keep_alive: Sequence[str] = (),
        auto_wire_fn: Optional[Any] = None,
        enforce_safety: bool = True,
        allow_auto_preconditions: bool = True,
        prior_ids: Sequence[str] = (),
        allow_unresolved_deps: bool = False,
        known_rooms: Optional[Sequence[str]] = None,
        allow_react_explore: bool = False,
        allowed_tools: Optional[set[str]] = None,
        prior_state_nodes: Optional[Mapping[str, str]] = None,
    ) -> CompiledPlan:
        out = CompiledPlan(keep_alive=list(keep_alive or []))
        act = (hw_snap or {}).get("actuators") or {}
        mob = (hw_snap or {}).get("mobility") or {}
        cur_head = float(act.get("head_pitch_deg") or 0.0)
        cur_proj_on = str(act.get("projector_power") or "off").lower() == "on"
        cur_media_active = str(act.get("media_state") or "stopped").lower() in ("playing", "paused")
        cur_ppt_open = str(act.get("presentation_state") or "closed").lower() == "open"
        cur_room = str((mob.get("pose") or {}).get("known_room") or "")

        # --- Pass 1: Existence, runtime availability & parameter clamping ---
        pass1: list[dict[str, Any]] = []
        rejected = [dict(r) for r in (raw_rejected or []) if isinstance(r, dict)]
        blocked_upstream_ids: set[str] = set()
        used_ids: set[str] = set()
        seq = 0

        def next_comp_id(prefix: str = "c") -> str:
            nonlocal seq
            while True:
                seq += 1
                cand = f"{prefix}{seq}"
                if cand not in used_ids:
                    used_ids.add(cand)
                    return cand

        for raw in raw_tasks or []:
            if not isinstance(raw, dict):
                continue
            tool = str(raw.get("tool") or "").strip()
            spec = TOOL_REGISTRY.get(tool)
            raw_tid = str(raw.get("id") or "").strip()
            if spec is None:
                out.stripped_count += 1
                out.diagnostics.append(f"unknown_tool:{tool}")
                rejected.append({"subtask": tool or "未知动作", "reason": f"未注册原子工具({tool})"})
                if raw_tid:
                    blocked_upstream_ids.add(raw_tid)
                continue
            if not spec.available:
                out.stripped_count += 1
                out.diagnostics.append(f"unavailable_tool:{tool}")
                rejected.append({"subtask": tool, "reason": f"当前硬件能力暂未上线({tool})"})
                if raw_tid:
                    blocked_upstream_ids.add(raw_tid)
                continue
            if allowed_tools is not None and tool not in allowed_tools:
                out.stripped_count += 1
                rejected.append({"subtask": tool, "reason": f"工具白名单拦截：未授权工具 `{tool}`"})
                if raw_tid:
                    blocked_upstream_ids.add(raw_tid)
                continue
            tid = str(raw.get("id") or "").strip() or next_comp_id("t")
            if tid in used_ids:
                tid = next_comp_id("t")
            else:
                used_ids.add(tid)
            clamped_args, clamp_notes = _clamp_tool_args(tool, dict(raw.get("args") or {}))
            out.diagnostics.extend(clamp_notes)
            pass1.append(
                {
                    "id": tid,
                    "tool": tool,
                    "args": clamped_args,
                    "depends_on": [str(d) for d in (raw.get("depends_on") or []) if str(d)],
                    "resources": resolve_node_resources(tool, clamped_args),
                }
            )

        # --- Pass 2: Hardware-aware precondition auto-injection & active-lease reuse ---
        pass2: list[dict[str, Any]] = []
        if allow_auto_preconditions:
            sim_head = cur_head
            sim_proj_on = cur_proj_on
            sim_media_active = cur_media_active
            sim_ppt_open = cur_ppt_open
            sim_room = cur_room
            plan_opened_proj = False
            plan_raised_head = False
            last_head_id = (prior_state_nodes or {}).get("head_control", "")
            last_proj_id = (prior_state_nodes or {}).get("projector_control", "")
            last_teardown_id = ""
            reused = out.reused_dependencies

            for t in pass1:
                tool = t["tool"]
                args = t["args"]
                deps = list(t["depends_on"])

                # 2a) Redundant navigate to exact current room when projector/PPT session is ALREADY active in that same room
                if tool == "navigate_to_room" and str(args.get("room_name") or "") == sim_room and sim_proj_on and (
                    any(
                        x["tool"] in ("presentation_control", "media_player")
                        and not is_presentation_status(x["tool"], x["args"])
                        for x in pass1
                    )
                ):
                    out.reused_preconditions.append(f"reuse_room:{sim_room}")
                    reused[t["id"]] = deps
                    continue

                # 2b) Safe intra-plan teardown before chassis motion ONLY when an earlier step in THIS plan opened projector/raised head
                #     (Pre-existing active movie/projector sessions are frozen & torn down by Orchestrator's ScopedCleanupGuard so TaskFrame resume stays intact!)
                if tool in _CHASSIS_MOTION_TOOLS and ((plan_opened_proj and sim_proj_on) or (plan_raised_head and sim_head >= 12.0)):
                    td_prev = ""
                    if sim_media_active:
                        mid = next_comp_id("td_m")
                        pass2.append(
                            {
                                "id": mid,
                                "tool": "media_player",
                                "args": {"action": "stop"},
                                "depends_on": [],
                                "resources": resolve_node_resources("media_player", {"action": "stop"}),
                            }
                        )
                        sim_media_active = False
                        td_prev = mid
                        out.injected_preconditions.append("teardown:media_player(stop)")
                    if sim_ppt_open:
                        pid = next_comp_id("td_ppt")
                        pass2.append(
                            {
                                "id": pid,
                                "tool": "presentation_control",
                                "args": {"action": "close"},
                                "depends_on": [],
                                "resources": resolve_node_resources("presentation_control", {"action": "close"}),
                            }
                        )
                        sim_ppt_open = False
                        td_prev = pid
                        out.injected_preconditions.append("teardown:presentation_control(close)")
                    if sim_proj_on:
                        prid = next_comp_id("td_p")
                        pass2.append(
                            {
                                "id": prid,
                                "tool": "projector_control",
                                "args": {"power": "off", "mode": "idle"},
                                "depends_on": [td_prev] if td_prev else [],
                                "resources": resolve_node_resources("projector_control", {"power": "off"}),
                            }
                        )
                        sim_proj_on = False
                        td_prev = prid
                        out.injected_preconditions.append("teardown:projector_control(off)")
                    if sim_head >= 12.0:
                        hid = next_comp_id("td_h")
                        pass2.append(
                            {
                                "id": hid,
                                "tool": "head_control",
                                "args": {"pitch_deg": 0.0},
                                "depends_on": [td_prev] if td_prev else [],
                                "resources": resolve_node_resources("head_control", {"pitch_deg": 0.0}),
                            }
                        )
                        sim_head = 0.0
                        td_prev = hid
                        out.injected_preconditions.append("teardown:head_control(0)")
                    last_teardown_id = td_prev
                    if last_teardown_id and last_teardown_id not in deps:
                        deps.append(last_teardown_id)

                # 2c) Reuse already-raised head when no motion reset it (prevents duplicate 26° -> 15° head moves!)
                if tool == "head_control":
                    target_p = float(args.get("pitch_deg") or 0.0)
                    if (
                        (target_p >= 20.0 and sim_head >= 20.0 and abs(sim_head - target_p) <= 8.0)
                        or (plan_raised_head and target_p >= 12.0 and sim_head >= 12.0)
                    ):
                        out.reused_preconditions.append(f"reuse_head:{sim_head:.0f}")
                        reused[t["id"]] = [*deps, last_head_id] if last_head_id else deps
                        continue
                    sim_head = target_p
                    plan_raised_head = target_p >= 12.0
                    last_head_id = t["id"]

                # 2d) Reuse already-on projector or auto-inject head_control before projector_control(on)
                if tool == "projector_control":
                    pw = str(args.get("power") or "on").lower()
                    if pw == "on":
                        if sim_proj_on:
                            out.reused_preconditions.append("reuse_projector:on")
                            reused[t["id"]] = [*deps, last_proj_id] if last_proj_id else deps
                            continue
                        if sim_head < 12.0:
                            hid = next_comp_id("pre_h")
                            pass2.append(
                                {
                                    "id": hid,
                                    "tool": "head_control",
                                    "args": {"pitch_deg": 26.0},
                                    "depends_on": list(deps),
                                    "resources": resolve_node_resources("head_control", {"pitch_deg": 26.0}),
                                }
                            )
                            sim_head = 26.0
                            plan_raised_head = True
                            last_head_id = hid
                            deps = [hid]
                            out.injected_preconditions.append("pre:head_control(26)")
                        sim_proj_on = True
                        plan_opened_proj = True
                        last_proj_id = t["id"]
                    else:
                        sim_proj_on = False
                        plan_opened_proj = False
                        sim_media_active = False
                        sim_ppt_open = False

                # 2e) Auto-inject head_control / projector_control for media_player & presentation_control
                if tool in ("media_player", "presentation_control"):
                    act_name = str(args.get("action") or "").lower()
                    if act_name in _PROJECTION_START_ACTIONS:
                        if sim_head < 12.0:
                            hid = next_comp_id("pre_h")
                            pass2.append(
                                {
                                    "id": hid,
                                    "tool": "head_control",
                                    "args": {"pitch_deg": 26.0},
                                    "depends_on": list(deps),
                                    "resources": resolve_node_resources("head_control", {"pitch_deg": 26.0}),
                                }
                            )
                            sim_head = 26.0
                            last_head_id = hid
                            deps = [hid]
                            out.injected_preconditions.append("pre:head_control(26)")
                        if not sim_proj_on:
                            prid = next_comp_id("pre_p")
                            pmode = "meeting" if tool == "presentation_control" else "movie"
                            pass2.append(
                                {
                                    "id": prid,
                                    "tool": "projector_control",
                                    "args": {"power": "on", "mode": pmode},
                                    "depends_on": list(deps),
                                    "resources": resolve_node_resources("projector_control", {"power": "on", "mode": pmode}),
                                }
                            )
                            sim_proj_on = True
                            last_proj_id = prid
                            deps = [prid]
                            out.injected_preconditions.append(f"pre:projector_control(on,{pmode})")
                        if tool == "media_player":
                            sim_media_active = True
                            for k in ("head_up", "projector_on", "media_playing"):
                                if k not in out.keep_alive:
                                    out.keep_alive.append(k)
                        else:
                            sim_ppt_open = True
                            for k in ("head_up", "projector_on"):
                                if k not in out.keep_alive:
                                    out.keep_alive.append(k)
                    elif act_name in ("stop", "close"):
                        if tool == "media_player":
                            sim_media_active = False
                        else:
                            sim_ppt_open = False
                    elif sim_proj_on and sim_ppt_open and act_name in _PRESENTATION_PAGE_ACTIONS:
                        for k in ("head_up", "projector_on"):
                            if k not in out.keep_alive:
                                out.keep_alive.append(k)

                # 2f) Auto-inject head_control(26) before fitness_counter
                if tool == "fitness_counter" and sim_head < 12.0:
                    hid = next_comp_id("pre_h")
                    pass2.append(
                        {
                            "id": hid,
                            "tool": "head_control",
                            "args": {"pitch_deg": 26.0},
                            "depends_on": list(deps),
                            "resources": resolve_node_resources("head_control", {"pitch_deg": 26.0}),
                        }
                    )
                    sim_head = 26.0
                    last_head_id = hid
                    deps = [hid]
                    out.injected_preconditions.append("pre:head_control(26)")

                if tool == "navigate_to_room":
                    sim_room = str(args.get("room_name") or sim_room)

                nt = dict(t)
                nt["depends_on"] = deps
                pass2.append(nt)
            # Resolve reused steps after the entire batch is known, including forward references.
            for task in pass2:
                task["depends_on"] = expand_reused_dependencies(task["depends_on"], reused)
        else:
            pass2 = list(pass1)

        # --- Pass 3: Causal auto-wiring & DAG acyclicity check ---
        wired: list[dict[str, Any]] = []
        for t in pass2:
            if auto_wire_fn is not None:
                wired.append(auto_wire_fn(t, wired))
            else:
                wired.append(dict(t))
        # Propagate rejected or missing prerequisites before sorting can erase their edges.
        known_ids = {str(t.get("id") or "") for t in wired} | {str(d) for d in prior_ids}
        if not allow_unresolved_deps:
            blocked_upstream_ids.update(
                str(dep) for task in wired for dep in (task.get("depends_on") or ())
                if str(dep) not in known_ids
            )
        filtered_wired = wired
        while blocked_upstream_ids:
            kept: list[dict[str, Any]] = []
            for task in filtered_wired:
                blocked_dep = next((str(d) for d in task.get("depends_on", ()) if str(d) in blocked_upstream_ids), None)
                if blocked_dep is None:
                    kept.append(task)
                    continue
                blocked_upstream_ids.add(str(task.get("id") or ""))
                out.stripped_count += 1
                rejected.append({
                    "subtask": str(task.get("title") or task.get("tool") or ""),
                    "reason": f"前置步骤被拦截或不可用({blocked_dep})，已跳过后续依赖动作",
                })
            if len(kept) == len(filtered_wired):
                break
            filtered_wired = kept

        acyclic, had_cycle = _detect_and_break_cycles(
            filtered_wired,
            prior_ids=prior_ids,
            allow_unresolved_deps=allow_unresolved_deps,
        )
        out.has_cycle = had_cycle
        if had_cycle:
            out.diagnostics.append("dag_cycle_broken")
            if enforce_safety and SafetyKernel.relative_motion_sequence(utterance) is not None:
                relative_ids = {task["id"] for task in acyclic if task["tool"] in RELATIVE_MOTION_TOOLS}
                if relative_ids:
                    rejected.append({"subtask": "底盘微动", "reason": RELATIVE_MOTION_SEQUENCE_ERROR})
                    blocked_upstream_ids.update(relative_ids)
                    acyclic = [task for task in acyclic if task["id"] not in relative_ids]

        # --- Pass 4: Hard SafetyKernel enforcement ---
        if enforce_safety:
            safe_tasks, final_rej, stripped, safety_blocked = SafetyKernel.filter_plan_nodes(
                utterance,
                acyclic,
                rejected,
                iot_devices,
                allowed_tools=allowed_tools,
                hw_snap=hw_snap,
                known_rooms=known_rooms,
                allow_react_explore=allow_react_explore,
                defer_safe_stop_ids=cls.deferred_safe_stop_ids(acyclic),
            )
            blocked_all = set(blocked_upstream_ids) | set(safety_blocked or ())
            final_tasks: list[dict[str, Any]] = []
            for st in safe_tasks:
                st_deps = [str(d) for d in (st.get("depends_on") or []) if str(d)]
                hit_b = [d for d in st_deps if d in blocked_all]
                if hit_b:
                    blocked_all.add(str(st.get("id") or ""))
                    stripped += 1
                    final_rej.append({"subtask": str(st.get("title") or st.get("tool") or ""), "reason": f"前置依赖步骤被安全门拦截({hit_b[0]})，已跳过后续动作"})
                    continue
                final_tasks.append(st)
            out.tasks = final_tasks
            out.rejected = final_rej
            out.stripped_count += int(stripped)
        else:
            out.tasks = acyclic
            out.rejected = rejected

        return out

    @staticmethod
    def check_proactive_act_authorization(
        compiled_tasks: Sequence[dict[str, Any]],
        wg: Any,
        iot_devices: list[dict[str, Any]],
        active_user_resources: Iterable[str] = (),
        room_name: str = "",
        *,
        speaker_person_id: str = "",
        owner_principal_id: str = "",
        now_ts: Optional[float] = None,
        context: Optional[dict[str, Any]] = None,
        matched_constraints: Optional[dict[str, Any]] = None,
    ) -> tuple[bool, str]:
        """Verify whether ProactiveAgent's ACT plan may auto-execute (Tier 2) or must downgrade to SPEAK+Proposal.

        Strictly enforces action-level side effects, room, device ID, device type, action direction,
        person scope, time window, and trigger condition.
        """
        if not compiled_tasks:
            return False, "empty_plan"

        active_res = list(active_user_resources or [])
        dev_by_id = {str(d.get("did") or ""): d for d in (iot_devices or [])}
        task_checks: list[tuple[dict[str, Any], str, str, list[str], str, str]] = []

        for t in compiled_tasks:
            tool = str(t.get("tool") or "")
            args = dict(t.get("args") or {})
            if tool == "suspend_goal_and_ask":
                return False, "suspend_goal_not_allowed_in_proactive_act"
            spec = get_action_tool_spec(tool, args)
            if spec is None or not spec.available:
                return False, f"unavailable_tool:{tool}"
            if not spec.reversible or spec.risk not in ("none", "low"):
                return False, f"non_low_risk_or_irreversible:{tool}"
            accepted_args = spec.accepted_arg_names() if hasattr(spec, "accepted_arg_names") else set(((getattr(spec, "args_schema", None) or {}).get("properties") or {}).keys())
            if "room_name" in args and "room_name" not in accepted_args:
                return False, f"unexpected_room_arg:{tool}"
            ctx_room = str((context or {}).get("current_room") or (context or {}).get("room_name") or "").strip()
            eff_room = (str(args.get("room_name") or "").strip() if "room_name" in accepted_args else (ctx_room or str(room_name or "").strip()))
            target_dids: list[str] = []
            dev_type = ""
            action_val = ""
            if tool == "iot_set_device":
                did = str(args.get("did") or "").strip()
                pw = str(args.get("power") or "").strip().lower()
                if not did or pw not in ("on", "off"):
                    return False, f"missing_required_iot_fields:{did}:{pw}"
                dev = dev_by_id.get(did)
                if not dev or not dev.get("reversible", True) or str(dev.get("risk_level", "low")) != "low":
                    return False, f"unsafe_iot_device:{did}"
                eff_room = str(dev.get("room_name") or eff_room).strip()
                target_dids = [did]
                dev_type = str(dev.get("device_type") or "").strip().lower()
                action_val = pw
            elif tool == "projector_control":
                action_val = str(args.get("power") or "").strip().lower()
                if action_val not in ("on", "off"):
                    return False, f"missing_required_projector_power:{action_val}"
            elif tool in ("media_player", "presentation_control", "audio_volume_control", "reminder_manage", "autonomy_grant_manage"):
                action_val = str(args.get("action") or ("list" if tool == "reminder_manage" else "")).strip().lower()
                if not action_val:
                    return False, f"missing_required_action:{tool}"
            # Never preempt/collide with active user task resources!
            t_res = resolve_node_resources(tool, args)
            if active_res and resources_conflict(active_res, t_res):
                return False, f"resource_conflict_with_user_task:{tool}"
            task_checks.append((t, tool, eff_room, target_dids, dev_type, action_val))

        # Action-scoped read-only check (reminder add/cancel & suspend_goal_and_ask are NEVER read_only_safe!)
        if all(_is_read_only_safe_task(t_obj) for t_obj, _, _, _, _, _ in task_checks):
            return True, "read_only_safe"

        # State-mutating proactive actions MUST match an explicit Tier 2 user autonomy grant
        last_reason = ""
        for t_obj, tool, eff_room, target_dids, dev_type, action_val in task_checks:
            if _is_read_only_safe_task(t_obj):
                continue
            import inspect as _inspect_pc
            _itsa_p = _inspect_pc.signature(wg.is_tool_set_authorized_for_proactive_act).parameters
            _itsa_kw = dict(room_name=eff_room, person_id=speaker_person_id, target_dids=target_dids, device_type=dev_type, action=action_val, now_ts=now_ts, context=context)
            if "owner_principal_id" in _itsa_p:
                _itsa_kw["owner_principal_id"] = str(owner_principal_id or "")
            if matched_constraints is not None and "matched_constraints" in _itsa_p:
                _itsa_kw["matched_constraints"] = matched_constraints
            ok_grant, grant_reason = wg.is_tool_set_authorized_for_proactive_act([tool], **_itsa_kw)
            if not ok_grant:
                return False, grant_reason
            last_reason = grant_reason
        return True, f"authorized:{last_reason}"
