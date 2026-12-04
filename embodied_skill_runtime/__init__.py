"""Decoupled Embodied Robot Skill Runtime (v5).

Extracted and refactored from 4090 embodied_home_sim v4 Plane B, adding:
  - Standardized RobotHAL abstraction (MockRobotHAL / future IsaacSimHAL / future Lvr16ResidentHAL)
  - First-class 6-domain Hardware Telemetry, Pre-Flight Safety Gate, and HardwareEventBus
  - Dual-Path Intent Router for seamless integration with A800 Smart Duplex Vision (:18026)
"""

from .hal import HardwareEvent, HardwareSnapshot, RobotHAL
from .mock_hal import MockRobotHAL
from .tool_registry import TOOL_REGISTRY, ToolSpec, resolve_node_resources, resources_conflict
from .skill_registry import SKILL_CATALOG, SceneSkill, SkillRouter
from .safety_kernel import SafetyKernel
from .world_memory import HardwareStateBlackboard, TaskFrame, WorldBlackboard, WorldGraphStore
from .resource_manager import ScopedCleanupGuard
from .llm_client import CloudPlannerClient
from .deepseek_client import DeepSeekFlashClient, parse_json_object
from .embodied_memory_mixin import AUTHORITY_RANK, authority_rank_for, make_tombstone_fingerprint, parse_due_timestamp
from .memory_daemon import AsyncMemoryDaemon, AsyncMemoryProcessor
from .plan_compiler import CompiledPlan, PlanCompiler
from .proactive_agent import (
    GenericAttentionWakeup,
    ProactiveAgent,
    ProactiveController,
    ProactiveDecision,
    ThinEtiquetteAndSafetyShell,
    WakeupPulse,
)
from .async_proactive_agent import AsyncProactiveAgent, POST_ACTION_MEANINGFUL_TOOLS
from .reactive_planner import ReactivePlanner
from .evidence_synthesizer import EvidenceSynthesizer, ResumeDecision
from .async_orchestrator import AsyncPreemptibleOrchestrator, DAGNode
from .intent_router import IntentRouter, RouteDecision
from .voice_policy import (
    AdaptiveNoiseFloor,
    EngagementHysteresis,
    PRIO_RANK,
    can_silent_pure_stop,
    compute_gate_task_state,
    enqueue_arbiter_event,
    evaluate_l1_acoustic_gate,
    is_proactive_event_stale,
    parse_natural_identity_intent,
    resolve_5state_split_mass,
    should_defer_arbiter_event,
    should_retract_barge_confirmed,
)
from .visual_perception_v2 import (
    SessionVisualTrackerV2,
    VisionPerceptionEngineV2,
    annotate_som_keyframe,
    classify_visual_tier,
    compress_keyframe_b64,
    format_scene_identity_card,
    pose_from_euler_and_tier,
    solve_head_pose_3d,
    strip_private_summary_fields,
)
from .voiceprint_fusion import (
    AudioVisualIdentityFusion,
    DEFAULT_CAMPPLUS_PATH,
    ShortUtteranceStitcher,
    VoiceprintEngine,
    estimate_pitch_f0_hz,
    extract_deoverlapped_slices,
    extract_voiced_core,
)

__all__ = [
    "HardwareEvent",
    "HardwareSnapshot",
    "RobotHAL",
    "MockRobotHAL",
    "TOOL_REGISTRY",
    "ToolSpec",
    "resolve_node_resources",
    "resources_conflict",
    "SKILL_CATALOG",
    "SceneSkill",
    "SkillRouter",
    "SafetyKernel",
    "HardwareStateBlackboard",
    "TaskFrame",
    "WorldBlackboard",
    "WorldGraphStore",
    "ScopedCleanupGuard",
    "CloudPlannerClient",
    "DeepSeekFlashClient",
    "parse_json_object",
    "AUTHORITY_RANK",
    "authority_rank_for",
    "make_tombstone_fingerprint",
    "parse_due_timestamp",
    "AsyncMemoryDaemon",
    "AsyncMemoryProcessor",
    "CompiledPlan",
    "PlanCompiler",
    "GenericAttentionWakeup",
    "ProactiveAgent",
    "ProactiveController",
    "ProactiveDecision",
    "ThinEtiquetteAndSafetyShell",
    "WakeupPulse",
    "AsyncProactiveAgent",
    "POST_ACTION_MEANINGFUL_TOOLS",
    "ReactivePlanner",
    "EvidenceSynthesizer",
    "ResumeDecision",
    "AsyncPreemptibleOrchestrator",
    "DAGNode",
    "IntentRouter",
    "RouteDecision",
    "AdaptiveNoiseFloor",
    "EngagementHysteresis",
    "PRIO_RANK",
    "can_silent_pure_stop",
    "compute_gate_task_state",
    "enqueue_arbiter_event",
    "evaluate_l1_acoustic_gate",
    "is_proactive_event_stale",
    "parse_natural_identity_intent",
    "resolve_5state_split_mass",
    "should_defer_arbiter_event",
    "should_retract_barge_confirmed",
    "SessionVisualTrackerV2",
    "VisionPerceptionEngineV2",
    "annotate_som_keyframe",
    "classify_visual_tier",
    "compress_keyframe_b64",
    "format_scene_identity_card",
    "pose_from_euler_and_tier",
    "solve_head_pose_3d",
    "strip_private_summary_fields",
    "AudioVisualIdentityFusion",
    "DEFAULT_CAMPPLUS_PATH",
    "ShortUtteranceStitcher",
    "VoiceprintEngine",
    "estimate_pitch_f0_hz",
    "extract_deoverlapped_slices",
    "extract_voiced_core",
]
