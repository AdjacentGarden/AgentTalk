#!/usr/bin/env python3
"""Smart Duplex Embodied Server (:18026) — Unified 5-State Vision Gate + Skill Orchestrator.

Combines:
  1. Native 5-State Embodied Vision Gate (`Qwen2.5-1.5B-Embodied-5State-v1`: C/K/B/W/R, GPU 1 ONLY)
     with live `task_state` injection + Vision Open v2 multi-face 6FPS perception
  2. Decoupled embodied_skill_runtime (v5, HAL-agnostic + MockRobotHAL + 6-domain Hardware Telemetry)
  3. Direct Semantic Routing (`C -> CHAT_OR_LIVE_VISION`, `K -> S_MOTION_REFLEX / HW_STATE_FAST_QUERY / EMBODIED_SKILL_DAG`)
  4. 4-Priority VoiceOutputArbiter speaking through the unified Qwen3.8-Omni (Tina) voice!
"""
from __future__ import annotations

import asyncio
import base64
from collections import deque
from contextlib import contextmanager, nullcontext
import copy
from dataclasses import dataclass
import fcntl
import hashlib
import inspect
import heapq
import hmac
import json
import math
import mmap
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat
import struct
import sys
import tempfile
import threading
import time
from types import MappingProxyType
from typing import Any, Callable, Iterator, Mapping, NamedTuple, Optional, Sequence
import uuid

# STRICT GPU ISOLATION: default GPU 2 on A100 (or override via CUDA_VISIBLE_DEVICES env var).
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_LOCAL_VISION_DIR = PROJECT_ROOT / "vision_base"
VISION_SCRIPTS_DIR = _LOCAL_VISION_DIR if _LOCAL_VISION_DIR.exists() else Path("/data0/rundong/voice-lab/smart_duplex_vision/scripts")
for p in (str(PROJECT_ROOT), str(VISION_SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from aiohttp import WSCloseCode, WSMsgType, web
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from funasr import AutoModel as FunASRAutoModel
import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from vision_perception import VisionPerceptionEngine
import smart_duplex_vision_server as base_srv
from smart_duplex_vision_server import (
    BACKCHANNEL_MAX_DUR_S,
    BACKCHANNEL_SET,
    DEFAULT_QWEN_MODEL,
    DEFAULT_QWEN_VOICE,
    EXPLICIT_BARGE_CUES,
    GRAY_RETRY_MIN_PA,
    GRAY_RETRY_WINDOW_S,
    IN_RATE,
    MODEL_ROOT,
    OUT_RATE,
    PREFIX_R_CONF_LATER,
    PREFIX_R_CONF_STEP0,
    QWEN_CONFIG_PATH,
    USE_LOUDNESS_IN_PROMPT,
    VISION_ONNX_DIR,
    TEMP_VOICE_MUTE_TTL_S,
    DuplexSession,
    QwenResponseQueue,
    QwenTurnStale,
    SpeechCaptureFences,
    TurnPlayback,
    classify_mute_session_command,
    clean_sensevoice_text,
    compute_acoustic_features,
    is_explicit_barge_prefix,
    is_mute_session_command,
    is_pure_stop_command,
    is_similar_retry,
    is_unmute_session_command,
    log,
    normalize_for_backchannel,
    redact_secrets,
    strip_all_punct,
)

from embodied_skill_runtime import (
    AsyncMemoryDaemon,
    AsyncPreemptibleOrchestrator,
    AsyncProactiveAgent,
    CloudPlannerClient,
    DeepSeekFlashClient,
    HardwareStateBlackboard,
    IntentRouter,
    MockRobotHAL,
    ProactiveController,
    SKILL_CATALOG,
    WakeupPulse,
    WorldBlackboard,
    WorldGraphStore,
)
from embodied_skill_runtime import gate_5state_schema as g5
from embodied_skill_runtime.embodied_memory_mixin import MemoryInboxAdmissionError, ReminderDispatch
from embodied_skill_runtime.intent_router import has_leading_chassis_stop
from embodied_skill_runtime.resource_manager import LeaseAuthorization
from embodied_skill_runtime.safety_kernel import CAPABILITY_BOUNDARIES_TEXT, SafetyKernel
from embodied_skill_runtime.visual_perception_v2 import (
    SessionVisualTrackerV2,
    VisionPerceptionEngineV2,
    _describe_frame_side,
    has_complete_face_detections,
    strip_private_summary_fields,
)
from embodied_skill_runtime.voiceprint_fusion import (
    AudioVisualIdentityFusion,
    DEFAULT_CAMPPLUS_PATH,
    VoiceprintEngine,
)
from embodied_skill_runtime.voice_policy import (
    AdaptiveNoiseFloor,
    EngagementHysteresis,
    PRIO_RANK,
    WAKEWORD_RE,
    can_silent_pure_stop,
    compute_gate_task_state,
    enqueue_arbiter_event,
    evaluate_l1_acoustic_gate,
    is_narrow_emergency_chassis_stop,
    is_narrow_emergency_stop_utterance,
    is_proactive_event_stale,
    parse_natural_identity_intent,
    resolve_5state_split_mass,
    should_defer_arbiter_event,
    should_retract_barge_confirmed,
)
from embodied_skill_runtime.world_memory import ProactiveEvent, SessionWriteFence, scope_private_actuator_fields


GATE_HISTORY_IDLE_TTL_S = 120.0
GATE_HISTORY_MAX_AGE_S = 300.0
POST_SPEECH_PURE_STOP_WINDOW_S = 6.0
_CLASSIFY_DEBUG_TIMEOUT_S = 5.0
_QWEN_NO_SPEAKER_CONTEXT = {"speaker_ref": "", "registered_present": (), "scene_card": ""}
_POST_SPEECH_EXPLICIT_STOP_RE = re.compile(
    r"(?:说话|讲话|出声|搭话|插话|闭嘴|安静|打住|停一下|停一停|停下|停停停|别说|不要说|不用说|别讲|不要讲|不用讲|别念|别聊)"
)

HOST = os.environ.get("SMART_DUPLEX_EMBODIED_HOST", "127.0.0.1")
PORT = int(os.environ.get("SMART_DUPLEX_EMBODIED_PORT", "18028"))
WEB_DIR = PROJECT_ROOT / "web"
RUN_DIR = PROJECT_ROOT / "run"
RUN_DIR.mkdir(parents=True, exist_ok=True)

_DEFAULT_V42_GATE = PROJECT_ROOT / "assets/models/Qwen2.5-1.5B-Embodied-5State-Lixiang-v4.2-Semantic"
_DEFAULT_V41_GATE = PROJECT_ROOT / "assets/models/Qwen2.5-1.5B-Embodied-5State-Lixiang-v4.1-Semantic"
_DEFAULT_V4_GATE = PROJECT_ROOT / "assets/models/Qwen2.5-1.5B-Embodied-5State-Lixiang-v4-Semantic"
_DEFAULT_V3_GATE = PROJECT_ROOT / "assets/models/Qwen2.5-1.5B-Embodied-5State-Lixiang-v3"
_DEFAULT_GATE_DIR = (
    _DEFAULT_V42_GATE
    if _DEFAULT_V42_GATE.exists()
    else (
        _DEFAULT_V41_GATE
        if _DEFAULT_V41_GATE.exists()
        else (
            _DEFAULT_V4_GATE
            if _DEFAULT_V4_GATE.exists()
            else (_DEFAULT_V3_GATE if _DEFAULT_V3_GATE.exists() else (PROJECT_ROOT / "models/Qwen2.5-1.5B-Embodied-5State-v1"))
        )
    )
)
GATE_5STATE_DIR = Path(os.environ.get("EMBODIED_5STATE_GATE_DIR", str(_DEFAULT_GATE_DIR)))

# Pure-Semantic Gate default (v10): vision is strictly auxiliary (identity/memory/QA), NEVER vetoes commands!
VISION_GATE_VETO = os.environ.get("EMBODIED_VISION_GATE_VETO", "0").strip().lower() in ("1", "true", "yes")
KEYFRAME_MAX_WIDTH = int(os.environ.get("EMBODIED_KEYFRAME_MAX_WIDTH", "512"))
KEYFRAME_JPEG_QUALITY = int(os.environ.get("EMBODIED_KEYFRAME_JPEG_QUALITY", "62"))
_VISUAL_QA_HINT_RE = re.compile(
    r"(看|拿|穿|颜色|画面|镜头|识别|前面|手里|桌上|这是|谁|几个人|衣服|表情|字|报错|屏幕|猫|狗|宠物|动作|姿势|样子|旁边|左边|右边)"
)


class Embodied5StateEngine:
    """Thread-safe GPU engine running native 5-State Embodied Vision Gate (C/K/B/W/R)."""

    def __init__(self) -> None:
        assert torch.cuda.is_available(), "CUDA must be available"
        assert torch.cuda.device_count() == 1, f"Expected 1 masked GPU, got {torch.cuda.device_count()}"
        gpu_name = torch.cuda.get_device_name(0)
        expected_gpu_substr = os.environ.get("EMBODIED_EXPECT_GPU_SUBSTR", "").strip()
        if expected_gpu_substr:
            assert expected_gpu_substr in gpu_name, f"Wrong GPU visible: {gpu_name} (expected {expected_gpu_substr})"
        default_mem_frac = "0.75" if ("4090" in gpu_name or torch.cuda.get_device_properties(0).total_memory < 32 * 1024**3) else "0.24"
        mem_frac = float(os.environ.get("EMBODIED_GPU_MEM_FRACTION", default_mem_frac))
        torch.cuda.set_per_process_memory_fraction(mem_frac, 0)
        log(f"Initializing Embodied5StateEngine on CUDA GPU ({os.environ.get('CUDA_VISIBLE_DEVICES', '0')}): {gpu_name}")
        sys.setswitchinterval(0.0005)

        self.pvad_model_path = str(MODEL_ROOT / "FireRedChat-pvad" / "pvad.onnx")
        # DuplexSession passes its own recurrent buffers to the shared CPU model.
        self._pvad_session = ort.InferenceSession(self.pvad_model_path, providers=["CPUExecutionProvider"])

        self.gate_lock = threading.Lock()
        self.sv_lock = threading.Lock()
        self.td_lock = threading.Lock()
        self.gate_stream = torch.cuda.Stream(priority=-1)
        self.sv_stream = torch.cuda.Stream(priority=-1)

        self.fast_gpu_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="emb-gpu")
        self.cpu_exec = ThreadPoolExecutor(max_workers=4, thread_name_prefix="emb-cpu")
        self.orch_exec = ThreadPoolExecutor(max_workers=6, thread_name_prefix="emb-orch")
        self.vision_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="emb-vis")
        self.proactive_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="emb-proact")
        self.control_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="emb-ctrl")
        self.emergency_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="emb-emergency")
        self._pending_emergency_brake: tuple[int, asyncio.Future] | None = None

        td_dir = MODEL_ROOT / "FireRedChat-turn-detector"
        self.td_tok = AutoTokenizer.from_pretrained(str(td_dir / "tokenizer"), local_files_only=True, truncation_side="left")
        self.td_sess = ort.InferenceSession(str(td_dir / "chinese_best_model_q8.onnx"), providers=["CPUExecutionProvider"])

        vision_det_sz = int(os.environ.get("EMBODIED_VISION_DET_SIZE", "640"))
        vision_cuda = os.environ.get("EMBODIED_VISION_CUDA", "1").strip().lower() not in ("0", "false", "no")
        log(f"Loading VisionPerceptionEngineV2 (det_500m@{vision_det_sz} + 2d106det 3D-PnP + w600k_mbf Re-ID, prefer_cuda={vision_cuda})...")
        self.vision = VisionPerceptionEngineV2(
            VISION_ONNX_DIR,
            det_input_size=vision_det_sz,
            num_threads=2,
            enable_reid=True,
            prefer_cuda=vision_cuda,
        )

        vp_model_path = Path(os.environ.get("EMBODIED_VOICEPRINT_ONNX", str(DEFAULT_CAMPPLUS_PATH)))
        self.voiceprint = VoiceprintEngine(vp_model_path, num_threads=2)
        log(f"VoiceprintEngine (CAM++ CPU) ready: available={self.voiceprint.available} path={vp_model_path}")

        log("Loading SenseVoiceSmall on CUDA...")
        self.sv_model = FunASRAutoModel(
            model=str(MODEL_ROOT / "SenseVoiceSmall"),
            disable_update=True,
            disable_pbar=True,
            disable_log=True,
            device="cuda:0",
        )

        assert GATE_5STATE_DIR.exists(), f"Missing 5-State Gate model dir: {GATE_5STATE_DIR}"
        log(f"Loading 5-State Embodied Vision Gate ({g5.SCHEMA_VERSION}) from {GATE_5STATE_DIR}...")
        self.gate_tok = AutoTokenizer.from_pretrained(str(GATE_5STATE_DIR), local_files_only=True)
        self.gate_model = AutoModelForCausalLM.from_pretrained(
            str(GATE_5STATE_DIR),
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="cuda:0",
        ).eval()
        self.gate_ids = [self.gate_tok.encode(ch, add_special_tokens=False)[0] for ch in g5.GATE_LABELS]
        self.gate_id_tensor = torch.tensor(self.gate_ids, dtype=torch.long, device="cuda:0")

        self.gate_buckets = (512, 640, 768)
        self.gate_pad_id = self.gate_tok.pad_token_id if self.gate_tok.pad_token_id is not None else self.gate_tok.eos_token_id
        self._gate_graphs: dict[int, dict[str, Any]] = {}
        for b_len in self.gate_buckets:
            s_ids = torch.full((1, b_len), self.gate_pad_id, dtype=torch.long, device="cuda:0")
            s_pos = torch.zeros((1, b_len), dtype=torch.long, device="cuda:0")
            s_mask4d = torch.zeros((1, 1, b_len, b_len), dtype=torch.bfloat16, device="cuda:0")
            c_tri = torch.triu(
                torch.full((b_len, b_len), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16, device="cuda:0"),
                diagonal=1,
            )
            with torch.cuda.stream(self.gate_stream), torch.inference_mode():
                for _ in range(2):
                    _ = self.gate_model(
                        input_ids=s_ids, attention_mask=s_mask4d, position_ids=s_pos, use_cache=False, logits_to_keep=1
                    )
                self.gate_stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(g, stream=self.gate_stream):
                g_out = self.gate_model(
                    input_ids=s_ids, attention_mask=s_mask4d, position_ids=s_pos, use_cache=False, logits_to_keep=1
                )
                g_logits5 = g_out.logits[0, -1, self.gate_id_tensor].float()
            self.gate_stream.synchronize()
            self._gate_graphs[b_len] = {
                "ids": s_ids,
                "pos": s_pos,
                "mask4d": s_mask4d,
                "causal_tri": c_tri,
                "graph": g,
                "logits5": g_logits5,
            }
        log(f"Captured bucketed static CUDA Graphs {self.gate_buckets} for 5-State Gate (C/K/B/W/R).")

        cfg: dict[str, Any] = {}
        if QWEN_CONFIG_PATH.exists():
            cfg = json.loads(QWEN_CONFIG_PATH.read_text(encoding="utf-8"))
        self.qwen_model = str(os.environ.get("QWEN_REALTIME_MODEL") or cfg.get("model") or DEFAULT_QWEN_MODEL)
        self.qwen_url = str(
            os.environ.get("QWEN_REALTIME_URL")
            or cfg.get("url")
            or f"wss://llm-vbknjfpop6x81rf1.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime?model={self.qwen_model}"
        )
        self.qwen_voice = str(os.environ.get("QWEN_REALTIME_VOICE") or cfg.get("voice") or DEFAULT_QWEN_VOICE)
        self.qwen_api_key = str(os.environ.get("DASHSCOPE_API_KEY") or cfg.get("api_key") or "").strip()
        assert self.qwen_api_key, f"Missing Qwen Realtime API key in {QWEN_CONFIG_PATH}"
        self.qwen_system_prompt = ""
        self.active_sessions: set[Any] = set()
        self._warmup()

    def _warmup(self) -> None:
        _ = self.predict_eou("测试一下")
        _ = self.transcribe_sv(np.zeros(IN_RATE // 2, dtype=np.float32))
        _ = self.classify_gate_5state(
            text="打开客厅灯光",
            ai_speaking=False,
            is_prefix=False,
            task_state="无",
            delta_t_s=None,
            eou_prob=0.95,
            loudness_dbfs=None,
            hf_ratio=0.03,
            dur_s=1.4,
            tags=["NEUTRAL", "Speech"],
            recent_history=[],
            cam_on=True,
            scene="单人",
            pose="正视",
            lip="同步",
        )
        free_gb = torch.cuda.mem_get_info(0)[0] / (1024**3)
        vis_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        log(f"Embodied5StateEngine ready (model={GATE_5STATE_DIR.name}, voice={self.qwen_voice}), GPU {vis_gpu} free VRAM: {free_gb:.2f} GiB")

    def new_pvad_session(self) -> ort.InferenceSession:
        return self._pvad_session

    def predict_eou(self, text: str) -> float:
        clean = strip_all_punct(text)
        if not clean:
            return 0.0
        with self.td_lock:
            enc = self.td_tok(clean, return_tensors="np", max_length=128, padding="max_length", truncation=True, add_special_tokens=False)
            logits = self.td_sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
        exps = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = exps / np.sum(exps, axis=-1, keepdims=True)
        return float(probs.flatten()[-1])

    def transcribe_sv(self, pcm_f32: np.ndarray) -> tuple[str, list[str]]:
        if len(pcm_f32) < 800:
            return "", []
        with self.sv_lock, torch.cuda.stream(self.sv_stream), torch.inference_mode():
            res = self.sv_model.generate(input=np.asarray(pcm_f32, dtype=np.float32), language="zh", use_itn=True, batch_size_s=60)
            self.sv_stream.synchronize()
        raw = res[0].get("text", "") if res else ""
        return clean_sensevoice_text(raw)

    @contextmanager
    def _acquire_diagnostic_gate(
        self,
        deadline: float,
        authorization_check: Callable[[], bool] | None,
    ) -> Iterator[None]:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not self.gate_lock.acquire(timeout=remaining):
            raise asyncio.TimeoutError
        try:
            if authorization_check is not None and not authorization_check():
                raise RequestAuthorizationExpired
            if time.monotonic() >= deadline:
                raise asyncio.TimeoutError
            yield
        finally:
            self.gate_lock.release()

    def classify_user_prompt(
        self,
        user_prompt: str,
        valid_idx: tuple[int, ...],
        *,
        admission_deadline: float | None = None,
        authorization_check: Callable[[], bool] | None = None,
    ) -> tuple[str, dict[str, float], float]:
        t0 = time.perf_counter()
        _, ids_list, _ = g5.trim_user_prompt_to_budget(
            self.gate_tok, user_prompt, max_prompt_tokens=768, system_prompt=g5.GATE_SYSTEM_PROMPT
        )
        seq_len = len(ids_list)
        bucket_len = next((b for b in self.gate_buckets if seq_len <= b), None)
        gate = self.gate_lock
        if admission_deadline is not None:
            gate = self._acquire_diagnostic_gate(admission_deadline, authorization_check)
        with gate, torch.cuda.stream(self.gate_stream), torch.inference_mode():
            if bucket_len is not None:
                entry = self._gate_graphs[bucket_len]
                pad_n = bucket_len - seq_len
                ids_cpu = torch.tensor([[self.gate_pad_id] * pad_n + ids_list], dtype=torch.long)
                pos_cpu = torch.tensor([[0] * pad_n + list(range(seq_len))], dtype=torch.long)
                entry["ids"].copy_(ids_cpu, non_blocking=True)
                entry["pos"].copy_(pos_cpu, non_blocking=True)
                entry["mask4d"].copy_(entry["causal_tri"].unsqueeze(0).unsqueeze(0))
                if pad_n > 0:
                    entry["mask4d"][:, :, :, :pad_n] = torch.finfo(torch.bfloat16).min
                entry["graph"].replay()
                logits5 = entry["logits5"].clone()
            else:
                ids_gpu = torch.tensor([ids_list], dtype=torch.long, device="cuda:0")
                out = self.gate_model(input_ids=ids_gpu, use_cache=False, logits_to_keep=1)
                logits5 = out.logits[0, -1, self.gate_id_tensor].float()
            mask = torch.full_like(logits5, -1e9)
            for idx in valid_idx:
                mask[idx] = logits5[idx]
            probs_cpu = torch.softmax(mask, dim=0).cpu().tolist()
            self.gate_stream.synchronize()

        cls_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        scores = {lbl: (round(probs_cpu[i], 4) if i in valid_idx else 0.0) for i, lbl in enumerate(g5.GATE_LABELS)}
        best = max((g5.GATE_LABELS[i] for i in valid_idx), key=lambda k: scores[k])
        return best, scores, cls_ms

    def classify_gate_5state(
        self,
        *,
        text: str,
        ai_speaking: bool,
        is_prefix: bool,
        task_state: str,
        delta_t_s: float | None,
        eou_prob: float,
        loudness_dbfs: float | None,
        hf_ratio: float,
        dur_s: float,
        tags: list[str],
        recent_history: list[dict[str, str]],
        cam_on: bool = False,
        scene: str = "未知",
        pose: str = "未知",
        lip: str = "未知",
    ) -> tuple[str, dict[str, float], float]:
        user_prompt = g5.format_gate_5state_user_prompt(
            text=text,
            ai_speaking=ai_speaking,
            is_prefix=is_prefix,
            task_state=task_state,
            delta_t_s=delta_t_s,
            eou_prob=eou_prob,
            loudness_dbfs=loudness_dbfs,
            hf_ratio=hf_ratio,
            dur_s=dur_s,
            tags=tags,
            recent_history=recent_history,
            cam_on=cam_on,
            scene=scene,
            pose=pose,
            lip=lip,
            apply_aec_comp=False,
        )
        valid_idx = g5.valid_indices_for_prompt(user_prompt)
        return self.classify_user_prompt(user_prompt, valid_idx)


    def shutdown(self, wait: bool = True) -> None:
        for ex_name in ("emergency_exec", "control_exec", "fast_gpu_exec", "cpu_exec", "orch_exec", "vision_exec", "proactive_exec"):
            ex = getattr(self, ex_name, None)
            if ex is not None:
                try:
                    ex.shutdown(wait=wait)
                except Exception:
                    pass


def _current_chassis_stop_token(hal: Any) -> int | None:
    read = getattr(hal, "get_chassis_stop_token", None)
    return read() if callable(read) else None


async def _run_emergency_brake(
    engine: Any, orchestrator: Any, reset_generation: int, *, caller_role: str, caller_principal_id: str,
    abort_check: Callable[[], bool] | None = None,
    expected_motion_stop_token: int | None = None,
) -> dict[str, Any]:
    """Keep physical stop separate from bookkeeping and coalesce requests for the same motion generation."""
    loop = asyncio.get_running_loop()
    read_stop_token = getattr(getattr(orchestrator, "hal", None), "get_chassis_stop_token", None)

    async def run_brake() -> dict[str, Any]:
        reconcile: Callable[[], None] | None = None

        def defer_reconciliation(operation: Callable[[], None]) -> None:
            nonlocal reconcile
            reconcile = operation

        def brake() -> dict[str, Any]:
            kwargs = {"defer_reconciliation": defer_reconciliation} if callable(read_stop_token) else {}
            if expected_motion_stop_token is not None:
                kwargs["expected_motion_stop_token"] = expected_motion_stop_token
            return orchestrator.handle_reflex_signal(
                "STOP_CHASSIS", expected_reset_gen=reset_generation,
                caller_role=caller_role, caller_principal_id=caller_principal_id, abort_check=abort_check, **kwargs,
            )

        result = await loop.run_in_executor(getattr(engine, "emergency_exec", None), brake)
        if reconcile is not None:
            await loop.run_in_executor(getattr(engine, "control_exec", None), reconcile)
        return result

    while True:
        if abort_check is not None and abort_check():
            return {"ok": False, "dropped": "reflex_admission_aborted", "reflex": "STOP_CHASSIS"}
        stop_token = read_stop_token() if callable(read_stop_token) else None
        if expected_motion_stop_token is not None and stop_token != expected_motion_stop_token:
            return {"ok": False, "dropped": "stale_motion_stop_token", "reflex": "STOP_CHASSIS"}
        admission = (reset_generation, stop_token)
        pending = getattr(engine, "_pending_emergency_brake", None)
        if pending is None or pending[1].done() or pending[0] != admission:
            operation = asyncio.create_task(run_brake())
            engine._pending_emergency_brake = (admission, operation)
            return await asyncio.shield(operation)
        result = await asyncio.shield(pending[1])
        # A rejected admission did not brake. An independent, current request may still need to.
        if result.get("dropped") != "reflex_admission_aborted":
            return result


@dataclass(frozen=True)
class _TypedStopReceipt:
    cancellation: str


async def _typed_stop_receipt(pending_cancel: asyncio.Future[dict[str, Any]]) -> _TypedStopReceipt:
    try:
        cancellation = await pending_cancel
    except Exception as exc:
        log(f"WS_STOP_CANCEL_ERR: {type(exc).__name__}")
        return _TypedStopReceipt("cancel_failed")
    if cancellation.get("ok"):
        disposition = "cancelled"
    elif cancellation.get("forbidden"):
        disposition = "cancel_forbidden"
    else:
        dropped = cancellation.get("dropped")
        disposition = dropped if dropped in ("stop_superseded", "stale_or_reset") else "cancel_failed"
    return _TypedStopReceipt(disposition)


def _secure_string_equal(candidate: str, expected: str) -> bool:
    try:
        return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))
    except UnicodeEncodeError:
        return False


BROWSER_AUTH_SCOPE_HEADER = "X-Embodied-Auth-Scope"


class EmbodiedAuthManager:
    """Application-layer authentication & role/principal authorization (user session vs admin privilege)."""

    COOKIE_NAME = "embodied_sid"

    COOKIE_TTL_S = 86400
    REVOCATION_REFRESH_INTERVAL_S = 0.25
    REVOCATION_MAX_AGE_S = 2.0
    _REVOCATION_IO_TIMEOUT_S = 0.5
    _REVOCATION_EPOCH_SIZE = 16
    # One publication byte followed by the store epoch and a random revision.
    _REVOCATION_STATE_SIZE = 1 + 2 * _REVOCATION_EPOCH_SIZE
    _SESSION_COOKIE_VERSION = "session-v1"
    _BROWSER_SCOPE_VERSION = "scope-v1"
    # Deferred authorization carries expiration in a float.
    _MAX_SESSION_EXPIRY = (1 << 53) - 1
    _PRINCIPAL_ID_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
    _SESSION_CLAIMS_PATTERN = re.compile(
        rf"{_SESSION_COOKIE_VERSION}\|({_PRINCIPAL_ID_PATTERN.pattern})\|(user|admin)\|"
        r"([1-9][0-9]{0,15})\|([0-9a-f]{12})\|([0-9a-f]{16})"
    )

    def __init__(self, token_store_path: Optional[Path] = None, revocation_db_path: Optional[Path] = None) -> None:
        self._store_path = token_store_path
        credentials = self._load_credentials(token_store_path)
        self.api_token = credentials["api_token"]
        self.admin_token = credentials["admin_token"]
        self.cookie_secret = credentials["cookie_secret"]
        self._revoked_lock = threading.Lock()
        self._revoked_jtis: dict[str, float] = {}
        self._revocation_snapshot: tuple[float, Mapping[str, float], bytes] = (0.0, MappingProxyType({}), b"")
        self._rev_verified_revision = b""
        self._rev_store_epoch: bytes | None = None
        self._rev_db_identity: tuple[int, int] | None = None
        self._rev_state_file: Any = None
        self._rev_state_map: mmap.mmap | None = None
        self._rev_store_closed = False
        self._rev_db_path: Optional[Path] = revocation_db_path or (
            token_store_path.parent / ".revoked_jtis.sqlite3" if token_store_path is not None else None
        )
        self._rev_db_enabled: bool = self._rev_db_path is not None
        self._rev_healthy: bool = not self._rev_db_enabled
        self._rev_data_version: int = -1
        self._rev_retry_after_mono: float = 0.0
        self._rev_conn: sqlite3.Connection | None = None
        # A persistent manager derives its real keys from the store after a successful bind.
        self._derive_session_keys(secrets.token_bytes(self._REVOCATION_EPOCH_SIZE) if self._rev_db_enabled else b"")
        if self._rev_db_enabled:
            self._refresh_revocation_snapshot_locked(time.time())

    def _derive_session_keys(self, store_epoch: bytes) -> None:
        root_key = self.cookie_secret.encode("utf-8")
        self._session_signing_key = hmac.digest(root_key, b"embodied/session-cookie/v1" + store_epoch, "sha256")
        self._browser_scope_key = hmac.digest(root_key, b"embodied/browser-scope/v1" + store_epoch, "sha256")

    @staticmethod
    def _choose_credentials(saved: dict[str, Any]) -> dict[str, str]:
        saved_strings = {key: value for key, value in saved.items() if isinstance(value, str) and value}
        credentials = {
            name: os.environ.get(env_name, "").strip() or saved_strings.get(name) or secrets.token_urlsafe(32)
            for name, env_name in (
                ("api_token", "EMBODIED_API_TOKEN"),
                ("admin_token", "EMBODIED_ADMIN_TOKEN"),
                ("cookie_secret", "EMBODIED_COOKIE_SECRET"),
            )
        }
        if credentials["api_token"] == credentials["admin_token"]:
            raise ValueError("EMBODIED_API_TOKEN and EMBODIED_ADMIN_TOKEN must be distinct")
        return credentials

    @classmethod
    def _load_credentials(cls, path: Optional[Path]) -> dict[str, str]:
        if path is None:
            return cls._choose_credentials({})

        path.parent.mkdir(parents=True, exist_ok=True)
        # Use a separate inode so atomic replacement keeps all workers on the same lock.
        lock_path = path.with_name(f"{path.name}.lock")
        lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                saved = {}
            if not isinstance(saved, dict):
                raise ValueError("The authentication credential store must contain a JSON object")
            credentials = cls._choose_credentials(saved)
            if credentials == saved and stat.S_IMODE(path.stat().st_mode) == 0o600:
                return credentials

            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
                ) as temporary:
                    temp_path = Path(temporary.name)
                    os.fchmod(temporary.fileno(), 0o600)
                    json.dump(credentials, temporary, indent=2)
                    temporary.flush()
                    os.fsync(temporary.fileno())
                os.replace(temp_path, path)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
            return credentials
        finally:
            os.close(lock_fd)

    def _sign(self, session_payload: str) -> str:
        return hmac.new(
            self._session_signing_key,
            session_payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def _cred_version(self, role: str) -> str:
        tok = self.admin_token if role == "admin" else self.api_token
        return hashlib.sha256(tok.encode("utf-8")).hexdigest()[:12]

    def issue_session_cookie(self, principal_id: Optional[str] = None, role: str = "user", ttl_s: Optional[int] = None) -> tuple[str, str]:
        if role not in ("user", "admin"):
            raise ValueError("Invalid session role")
        pid = principal_id or ("admin" if role == "admin" else f"usr_{uuid.uuid4().hex[:12]}")
        if not self._PRINCIPAL_ID_PATTERN.fullmatch(pid):
            raise ValueError("Invalid session principal")
        exp_ts = int(time.time()) + max(1, int(ttl_s if ttl_s is not None else self.COOKIE_TTL_S))
        if not 0 < exp_ts <= self._MAX_SESSION_EXPIRY:
            raise ValueError("Session expiration is out of range")
        jti = secrets.token_hex(8)
        payload = f"{self._SESSION_COOKIE_VERSION}|{pid}|{role}|{exp_ts}|{self._cred_version(role)}|{jti}"
        return pid, f"{payload}.{self._sign(payload)}"

    @contextmanager
    def _revocation_file_lock(self) -> Iterator[None]:
        path = self._rev_db_path.with_name(self._rev_db_path.name + ".state")
        if self._rev_state_file is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            self._rev_state_file = os.fdopen(fd, "r+b")
        fd = self._rev_state_file.fileno()
        deadline = time.monotonic() + self._REVOCATION_IO_TIMEOUT_S
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Revocation store lock is busy")
                time.sleep(0.005)
        try:
            opened = os.fstat(fd)
            current = path.stat()
            if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
                raise OSError("Revocation state was replaced")
            if not stat.S_ISREG(opened.st_mode) or stat.S_IMODE(opened.st_mode) != 0o600:
                raise OSError("Revocation state is not a private file")
            if self._rev_state_map is None:
                if opened.st_size == 0:
                    os.ftruncate(fd, self._REVOCATION_STATE_SIZE)
                elif opened.st_size != self._REVOCATION_STATE_SIZE:
                    raise OSError("Invalid revocation state size")
                self._rev_state_map = mmap.mmap(fd, self._REVOCATION_STATE_SIZE)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)

    def _read_shared_revocation_revision(self) -> bytes:
        state = self._rev_state_map
        try:
            if state is not None and state[0] == 1:
                revision = state[1:]
                if state[0] == 1:
                    return revision
        except ValueError:
            pass  # The manager closed the mapping.
        return b""

    def _publish_shared_revocation_revision(self, store_epoch: bytes) -> bytes:
        state = self._rev_state_map
        assert state is not None
        revision = store_epoch + secrets.token_bytes(self._REVOCATION_EPOCH_SIZE)
        state[0] = 0
        state[1:] = revision
        state[0] = 1
        return revision

    def _load_revoked_jtis(self, conn: sqlite3.Connection, now_t: float, *, force: bool = False) -> None:
        version = int(conn.execute("PRAGMA data_version").fetchone()[0])
        if force or version != self._rev_data_version:
            self._revoked_jtis = {
                str(jti): float(expires)
                for jti, expires in conn.execute("SELECT jti, expires_at FROM revoked_auth_tokens WHERE expires_at > ?", (now_t,))
            }
        self._rev_data_version = version

    def _try_recover_rev_store_locked(self, now_t: float) -> bool:
        db_path = self._rev_db_path
        if self._rev_store_closed or db_path is None:
            return False
        now_m = time.monotonic()
        if now_m < self._rev_retry_after_mono:
            return False
        self._rev_retry_after_mono = now_m + 1.0
        conn = None
        try:
            if self._rev_conn is not None:
                self._rev_conn.close()
                self._rev_conn = None
            with self._revocation_file_lock():
                bootstrap = self._rev_store_epoch is None
                uri = db_path.resolve().as_uri() + ("?mode=rwc" if bootstrap else "?mode=rw")
                conn = sqlite3.connect(uri, uri=True, timeout=self._REVOCATION_IO_TIMEOUT_S, check_same_thread=False)
                if bootstrap:
                    with conn:
                        conn.execute("BEGIN IMMEDIATE")
                        conn.execute(
                            "CREATE TABLE IF NOT EXISTS auth_store_epoch "
                            "(id INTEGER PRIMARY KEY CHECK(id=1), epoch BLOB NOT NULL)"
                        )
                        revocation_table = conn.execute(
                            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'revoked_auth_tokens'"
                        ).fetchone()
                        if revocation_table is None:
                            self._rev_state_map[0] = 0
                            conn.execute("CREATE TABLE revoked_auth_tokens (jti TEXT PRIMARY KEY, expires_at REAL NOT NULL)")
                            # The signing epoch cannot survive reinitialization of its revocation history.
                            conn.execute("DELETE FROM auth_store_epoch")
                        conn.execute(
                            "INSERT OR IGNORE INTO auth_store_epoch (id, epoch) VALUES (1, ?)",
                            (secrets.token_bytes(self._REVOCATION_EPOCH_SIZE),),
                        )
                row = conn.execute("SELECT epoch FROM auth_store_epoch WHERE id = 1").fetchone()
                store_epoch = row[0] if row else None
                if not isinstance(store_epoch, bytes) or len(store_epoch) != self._REVOCATION_EPOCH_SIZE:
                    raise OSError("Invalid revocation store epoch")
                if not bootstrap and self._rev_store_epoch != store_epoch:
                    raise OSError("Revocation store epoch changed")
                identity = db_path.stat()
                db_identity = (identity.st_dev, identity.st_ino)
                if not bootstrap and self._rev_db_identity != db_identity:
                    raise OSError("Revocation database was replaced")
                self._load_revoked_jtis(conn, now_t, force=True)
                revision = self._read_shared_revocation_revision()
                if not revision or revision[:self._REVOCATION_EPOCH_SIZE] != store_epoch:
                    revision = self._publish_shared_revocation_revision(store_epoch)
                if bootstrap:
                    self._derive_session_keys(store_epoch)
                self._rev_store_epoch = store_epoch
                self._rev_db_identity = db_identity
                self._rev_verified_revision = revision
                self._rev_conn, conn = conn, None
                self._rev_healthy = True
                self._rev_retry_after_mono = 0.0
                return True
        except (OSError, sqlite3.Error):
            self._rev_healthy = False
            return False
        finally:
            if conn is not None:
                conn.close()

    @contextmanager
    def _revocation_lock(self) -> Iterator[bool]:
        acquired = self._revoked_lock.acquire(timeout=self._REVOCATION_IO_TIMEOUT_S)
        try:
            yield acquired
        finally:
            if acquired:
                self._revoked_lock.release()

    def is_revocation_store_healthy(self) -> bool:
        if self._rev_store_closed:
            return False
        if not self._rev_db_enabled:
            return True
        with self._revocation_lock() as locked:
            return locked and self._refresh_revocation_snapshot_locked(time.time())

    def _refresh_revocation_snapshot_locked(self, now_t: float) -> bool:
        healthy = self._sync_revocations_locked(now_t)
        self._install_revocation_snapshot(now_t, healthy)
        return healthy

    def _install_revocation_snapshot(self, now_t: float, healthy: bool) -> None:
        deadline = time.monotonic() + self.REVOCATION_MAX_AGE_S if healthy else 0.0
        self._revoked_jtis = {jti: expires for jti, expires in self._revoked_jtis.items() if expires > now_t}
        revision = self._rev_verified_revision if healthy else b""
        self._revocation_snapshot = deadline, MappingProxyType(self._revoked_jtis), revision

    def _sync_revocations_locked(self, now_t: float) -> bool:
        if not self._rev_db_enabled:
            return True
        if self._rev_conn is None or not self._rev_healthy:
            return self._try_recover_rev_store_locked(now_t)
        try:
            with self._revocation_file_lock():
                identity = self._rev_db_path.stat()
                if self._rev_db_identity != (identity.st_dev, identity.st_ino):
                    raise OSError("Revocation database was replaced")
                revision = self._read_shared_revocation_revision()
                if revision and revision[:self._REVOCATION_EPOCH_SIZE] != self._rev_store_epoch:
                    raise OSError("Revocation store epoch changed")
                self._load_revoked_jtis(self._rev_conn, now_t, force=revision != self._rev_verified_revision)
                self._rev_verified_revision = revision or self._publish_shared_revocation_revision(self._rev_store_epoch)
                return True
        except (OSError, sqlite3.Error):
            self._rev_healthy = False
            return False

    def is_jti_active_cached(self, jti: str, exp_ts: float, role: str, cver: str) -> bool:
        return self.jti_status_cached(jti, exp_ts, role, cver) is True

    def jti_status_cached(self, jti: str, exp_ts: float, role: str, cver: str) -> bool | None:
        """Return None while the persistent revocation snapshot needs refreshing."""
        now_t = time.time()
        if self._rev_store_closed or not jti or float(exp_ts) <= now_t:
            return False
        if not _secure_string_equal(str(cver or ""), self._cred_version(str(role or "user"))):
            return False
        snapshot = self._revocation_snapshot
        if len(snapshot) != 3:
            return None
        deadline, revoked, revision = snapshot
        if self._rev_db_enabled:
            if time.monotonic() >= deadline or not revision or revision != self._read_shared_revocation_revision():
                return None
        return revoked.get(jti, 0.0) <= now_t

    def is_jti_active(self, jti: str, exp_ts: float, role: str, cver: str) -> bool:
        if not jti or float(exp_ts) <= time.time():
            return False
        with self._revocation_lock() as locked:
            if not locked or not self._refresh_revocation_snapshot_locked(time.time()):
                return False
            return self.is_jti_active_cached(jti, exp_ts, role, cver)

    def _read_signed_session_claims(self, cookie_val: str) -> Optional[tuple[str, str, str, int, str]]:
        payload, separator, sig = str(cookie_val or "").rpartition(".")
        if not separator or len(sig) != 64:
            return None
        claims = self._SESSION_CLAIMS_PATTERN.fullmatch(payload)
        if claims is None or not _secure_string_equal(sig, self._sign(payload)):
            return None
        pid, role, exp_s, cver, jti = claims.groups()
        exp_ts = int(exp_s)
        if exp_ts > self._MAX_SESSION_EXPIRY:
            return None
        return pid, role, jti, exp_ts, cver

    def verify_session_cookie_with_meta(self, cookie_val: str) -> tuple[Optional[str], Optional[str], str, int, str]:
        if self._rev_db_enabled and self._rev_store_epoch is None:
            if not self.is_revocation_store_healthy():
                return None, None, "", 0, ""
        claims = self._read_signed_session_claims(cookie_val)
        if claims is None:
            return None, None, "", 0, ""
        pid, role, jti, exp_ts, cver = claims
        if not _secure_string_equal(cver, self._cred_version(role)) or not self.is_jti_active(jti, exp_ts, role, cver):
            return None, None, "", 0, ""
        return pid, role, jti, exp_ts, cver

    def verify_session_cookie_with_role(self, cookie_val: str) -> tuple[Optional[str], Optional[str]]:
        pid, role, _, _, _ = self.verify_session_cookie_with_meta(cookie_val)
        return pid, role

    def revoke_cookie_with_jti(self, cookie_val: str) -> tuple[bool, str]:
        if self._rev_db_enabled and self._rev_store_epoch is None and not self.is_revocation_store_healthy():
            return False, "storage_error"
        claims = self._read_signed_session_claims(cookie_val)
        if claims is None:
            return False, ""
        _, _, jti, exp_ts, _ = claims
        keep_until = max(exp_ts, time.time() + 60.0)
        with self._revocation_lock() as locked:
            if not locked or self._rev_store_closed:
                return False, "storage_error"
            if self._rev_db_enabled:
                if not self._refresh_revocation_snapshot_locked(time.time()):
                    return False, "storage_error"
                try:
                    with self._revocation_file_lock():
                        identity = self._rev_db_path.stat()
                        revision = self._read_shared_revocation_revision()
                        if self._rev_db_identity != (identity.st_dev, identity.st_ino) or (
                            revision and revision[:self._REVOCATION_EPOCH_SIZE] != self._rev_store_epoch
                        ):
                            raise OSError("Revocation store changed before logout")
                        # Invalidate every cached read before making the database mutation visible.
                        self._rev_state_map[0] = 0
                        with self._rev_conn:
                            self._rev_conn.execute("DELETE FROM revoked_auth_tokens WHERE expires_at <= ?", (time.time(),))
                            self._rev_conn.execute(
                                "INSERT INTO revoked_auth_tokens (jti, expires_at) VALUES (?, ?) "
                                "ON CONFLICT(jti) DO UPDATE SET expires_at = MAX(expires_at, excluded.expires_at)",
                                (jti, keep_until),
                            )
                        self._load_revoked_jtis(self._rev_conn, time.time(), force=True)
                        self._rev_verified_revision = self._publish_shared_revocation_revision(self._rev_store_epoch)
                except (OSError, sqlite3.Error):
                    self._rev_healthy = False
                    self._install_revocation_snapshot(time.time(), False)
                    return False, "storage_error"
            else:
                self._revoked_jtis = {**self._revoked_jtis, jti: keep_until}
            self._install_revocation_snapshot(time.time(), True)
        return True, jti

    def close(self) -> None:
        with self._revoked_lock:
            self._rev_store_closed = True
            self._install_revocation_snapshot(time.time(), False)
            if self._rev_conn is not None:
                self._rev_conn.close()
                self._rev_conn = None
            if self._rev_state_map is not None:
                self._rev_state_map.close()
                self._rev_state_map = None
            if self._rev_state_file is not None:
                self._rev_state_file.close()
                self._rev_state_file = None

    def revoke_cookie(self, cookie_val: str) -> bool:
        ok, _ = self.revoke_cookie_with_jti(cookie_val)
        return ok

    def verify_session_cookie(self, cookie_val: str) -> Optional[str]:
        pid, _ = self.verify_session_cookie_with_role(cookie_val)
        return pid

    def browser_auth_scope(self, cookie: str) -> str:
        proof = hmac.new(self._browser_scope_key, cookie.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{self._BROWSER_SCOPE_VERSION}.{proof}"

    def _authenticate_cookie(self, cookie: str) -> tuple[Optional[str], Optional[str], dict[str, Any]]:
        if cookie:
            pid, role, jti, exp_ts, cver = self.verify_session_cookie_with_meta(cookie)
            if pid and role:
                return pid, role, {
                    "via_cookie": True,
                    "cookie_role": role,
                    "jti": jti,
                    "exp_ts": exp_ts,
                    "cver": cver,
                    "browser_auth_scope": self.browser_auth_scope(cookie),
                }
        return None, None, {}

    def authenticate_request_with_meta(self, req: web.Request) -> tuple[Optional[str], Optional[str], dict[str, Any]]:
        cookie = req.cookies.get(self.COOKIE_NAME, "")
        expected_scope = str(req.headers.get(BROWSER_AUTH_SCOPE_HEADER) or "").strip()
        cookie_auth = None
        header_auth_meta = {"via_cookie": False}
        if expected_scope:
            cookie_auth = self._authenticate_cookie(cookie)
            header_auth_meta = cookie_auth[2]
            if not _secure_string_equal(expected_scope, header_auth_meta.get("browser_auth_scope", "")):
                return None, None, header_auth_meta
            if req.path == "/ws":
                return cookie_auth

        admin_hdr = str(req.headers.get("X-Admin-Token") or "").strip()
        api_hdr = str(req.headers.get("X-API-Token") or "").strip()
        auth_hdr = str(req.headers.get("Authorization") or "").strip()
        bearer = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
        q_tok = str(req.query.get("token") or "").strip() if req.path == "/ws" else ""

        if admin_hdr and _secure_string_equal(admin_hdr, self.admin_token):
            return "admin", "admin", header_auth_meta
        if bearer and _secure_string_equal(bearer, self.admin_token):
            return "admin", "admin", header_auth_meta
        if q_tok and _secure_string_equal(q_tok, self.admin_token):
            return "admin", "admin", header_auth_meta
        if api_hdr and _secure_string_equal(api_hdr, self.api_token):
            return "api_user", "user", header_auth_meta
        if bearer and _secure_string_equal(bearer, self.api_token):
            return "api_user", "user", header_auth_meta
        if q_tok and _secure_string_equal(q_tok, self.api_token):
            return "api_user", "user", header_auth_meta
        return cookie_auth if cookie_auth is not None else self._authenticate_cookie(cookie)

    def authenticate_request(self, req: web.Request) -> tuple[Optional[str], Optional[str]]:
        pid, role, _ = self.authenticate_request_with_meta(req)
        return pid, role


class SnapshotResetInProgress(RuntimeError):
    """The collected state crossed a reset boundary or was superseded before publication."""


class RequestAuthorizationExpired(RuntimeError):
    """A cookie lost authority before its deferred operation started."""


class RuntimeStopping(RuntimeError):
    """Normal runtime work is unavailable during service shutdown."""


def _runtime_unavailable(hub: EmbodiedRuntimeHub) -> str:
    if getattr(hub, "_runtime_stopping", False):
        return "server_shutting_down"
    if getattr(hub, "_shared_reset_in_progress", False):
        return "reset_in_progress"
    return ""


def _gate_activity(hub: EmbodiedRuntimeHub) -> dict[str, bool]:
    return {
        "has_active_tasks": hub.orch.has_active_tasks(),
        "has_active_leases": hub.orch.cleanup.has_active_leases(),
        "has_resumable_frames": hub.bb.has_resumable_frame(include_dormant=True),
    }


def _user_holds_conversation_floor(session: EmbodiedDuplexSession) -> bool:
    # The speech burst can be cleared before its tracked evaluation dispatches the accepted turn.
    pending = tuple(getattr(session, "_pending_tasks", ()))
    return session.in_speech or any(not task.done() for task in pending)


class EmbodiedRuntimeHub:
    """Shared singleton owning RobotHAL, HardwareStateBlackboard, WorldGraph, and Orchestrator."""

    def __init__(self, *, hal: Optional[Any] = None, db_path: Optional[Path] = None, auth_store_path: Optional[Path] = None) -> None:
        speed_scale = float(os.environ.get("EMBODIED_MOCK_SPEED_SCALE", "1.0"))
        self.hal = hal if hal is not None else MockRobotHAL(speed_scale=speed_scale)
        eff_db = db_path if db_path is not None else (RUN_DIR / "world_graph.sqlite")
        eff_auth_store = auth_store_path if auth_store_path is not None else (RUN_DIR / ".auth_tokens.json")
        self.auth = EmbodiedAuthManager(eff_auth_store, revocation_db_path=eff_db.parent / ".revoked_jtis.sqlite3")
        self.wg = WorldGraphStore(eff_db)
        self._started_mono = time.monotonic()
        try:
            cuda_ok = torch.cuda.is_available()
            self._cached_gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "cpu"
            self._cached_free_vram_gb = round(torch.cuda.mem_get_info(0)[0] / (1024**3), 2) if cuda_ok else 0.0
        except Exception:
            self._cached_gpu_name = "cpu"
            self._cached_free_vram_gb = 0.0
        self.hw_bb = HardwareStateBlackboard()
        self.bb = WorldBlackboard(self.wg, self.hw_bb)
        self.planner_llm = CloudPlannerClient()
        self.deepseek_llm = DeepSeekFlashClient()
        self.orch = AsyncPreemptibleOrchestrator(
            hal=self.hal,
            wg=self.wg,
            bb=self.bb,
            hw_bb=self.hw_bb,
            llm=self.planner_llm,
            on_task_completed=self._on_orch_task_completed,
            admit_session_memory_write=self._admit_session_memory_write,
        )
        self.proactive = ProactiveController(
            wg=self.wg,
            bb=self.bb,
            orch=self.orch,
            llm=self.deepseek_llm,
            reminder_enqueue=self._enqueue_due_reminder,
            confirm_reminder_delivery=True,
        )
        # Disabling the worker pauses draining. The store still admits a bounded backlog.
        enable_mem_daemon = os.environ.get("EMBODIED_ASYNC_MEMORY_DAEMON", "1").strip().lower() not in ("0", "false", "no")
        self.memory_daemon: Optional[AsyncMemoryDaemon] = None
        if enable_mem_daemon:
            self.memory_daemon = AsyncMemoryDaemon(
                eff_db,
                use_llm=self.deepseek_llm.configured,
                poll_interval_s=0.35,
            )
            self.memory_daemon.start()
            if hasattr(self.memory_daemon, "bind_world_graph"):
                self.memory_daemon.bind_world_graph(self.wg)
        self.instance_id: str = uuid.uuid4().hex[:12]
        self._sessions_lock = threading.Lock()
        self._sessions: set[EmbodiedDuplexSession] = set()
        self.wg.set_person_forget_listener(self._invalidate_forgotten_persons)
        self._state_ver_lock = threading.Lock()
        self._state_version: int = 0
        self._shared_reset_in_progress = False
        self._runtime_stopping = False
        self._runtime_shutdown_lock = threading.Lock()
        self._runtime_quiesced = False
        self._prev_kf_thumb: Optional[np.ndarray] = None
        self._health_cache_lock = threading.Lock()
        self._health_cached_daemon_alive: bool = bool(self.memory_daemon.is_alive()) if self.memory_daemon is not None else False
        self._health_cached_mem_gen: int = int(self.wg.get_memory_generation_fast())
        self._health_cache_ts: float = time.monotonic()
        self.async_proactive = AsyncProactiveAgent(
            controller=self.proactive,
            hw_bb=self.hw_bb,
            bb=self.bb,
            context_provider=self._aggregate_session_context,
            reminder_context_provider=self._reminder_session_context,
            memory_daemon=self.memory_daemon,
            on_memory_event=self.enqueue_memory_event,
            memory_reset_generation_fn=self.wg.get_reset_epoch_generation_fast,
            luma_delta_fn=self._compute_keyframe_luma_and_delta,
            poll_interval_s=float(os.environ.get("EMBODIED_PROACTIVE_POLL_S", "1.5")),
            post_action_settle_s=float(os.environ.get("EMBODIED_POST_ACTION_SETTLE_S", "2.0")),
            post_action_cooldown_s=float(os.environ.get("EMBODIED_POST_ACTION_COOLDOWN_S", "20.0")),
            idle_checkin_min_s=float(os.environ.get("EMBODIED_IDLE_CHECKIN_S", "180.0")),
            session_gen_fn=self.get_session_reset_gen,
            log_fn=log,
        )
        self.bb.subscribe_proactive(self._broadcast_proactive_event)
        log(
            f"EmbodiedRuntimeHub ready (hal={self.hal.backend_name}, planner={self.planner_llm.configured}, "
            f"deepseek_flash={self.deepseek_llm.configured}, vision_gate_veto={VISION_GATE_VETO}, "
            f"mem_daemon_pid={self.memory_daemon.pid if self.memory_daemon else 0})"
        )

    def _on_orch_task_completed(self, info: dict[str, Any]) -> None:
        try:
            cpid = str(info.get("caller_principal_id") or "")
            crole = str(info.get("caller_role") or "")
            osid = ""
            os_gen = None
            osid = str(info.get("origin_session_id") or "")
            os_gen = info.get("origin_session_reset_gen")
            if os_gen is not None:
                os_gen = int(os_gen)
            elif cpid and not osid:
                with self._sessions_lock:
                    cands_s = [s for s in self._sessions if (not s.closed) and str(getattr(s, "principal_id", "") or "") == cpid]
                    if len(cands_s) == 1:
                        osid = str(getattr(cands_s[0], "session_id", "") or "")
                        os_gen = int(getattr(cands_s[0], "session_reset_gen", 0))
            self.async_proactive.notify_action_completed(
                utterance=str(info.get("utterance") or ""),
                tools_used=list(info.get("tools_used") or ()),
                summary_text=str(info.get("summary_text") or ""),
                speaker_person_id=str(info.get("speaker_person_id") or ""),
                room_name=str(info.get("room_name") or ""),
                origin=str(info.get("origin") or "user"),
                expected_reset_gen=info.get("reset_generation"),
                origin_session_id=osid,
                origin_session_reset_gen=os_gen,
                origin_principal_id=cpid,
                origin_principal_role=crole,
            )
        except Exception as exc:
            log(f"ON_TASK_COMPLETED_WARN: {exc}")

    def refresh_health_cache(self) -> None:
        d_alive = bool(self.memory_daemon.is_alive()) if self.memory_daemon is not None else False
        m_gen = int(self.wg.get_memory_generation_fast())
        with self._health_cache_lock:
            self._health_cached_daemon_alive = d_alive
            self._health_cached_mem_gen = max(self._health_cached_mem_gen, m_gen)
            self._health_cache_ts = time.monotonic()

    def _state_snapshot_is_current(self, runtime_generation: int, memory_reset_generation: int) -> bool:
        return (
            not getattr(self, "_shared_reset_in_progress", False)
            and not self.bb._resetting
            and not self.orch._resetting
            and self.bb.get_reset_generation() == runtime_generation
            and self.wg.get_reset_epoch_generation_fast() == memory_reset_generation
        )

    def capture_coherent_generations_and_read(self, reader_fn: Callable[[], Any]) -> tuple[Any, int, int, int]:
        """Read data coherently with (reset_generation, memory_generation, memory_reset_generation)."""
        for _ in range(3):
            rg = int(self.bb.get_reset_generation())
            mrg = int(self.wg.get_reset_epoch_generation_fast())
            if not self._state_snapshot_is_current(rg, mrg):
                continue
            if hasattr(self.wg, "read_snapshot_with_gen"):
                res, mg = self.wg.read_snapshot_with_gen(reader_fn)
            else:
                res = reader_fn()
                mg = int(self.wg.get_memory_generation_fast())
            if self._state_snapshot_is_current(rg, mrg):
                with self._health_cache_lock:
                    self._health_cached_mem_gen = max(self._health_cached_mem_gen, mg)
                return res, rg, mg, mrg
        raise SnapshotResetInProgress

    def _capture_versioned_snapshot(
        self,
        memory_reader: Callable[[], Any],
        *,
        assemble: Optional[Callable[[Any], Any]] = None,
    ) -> tuple[Any, int, int, int]:
        """Capture state on a worker and publish only if its starting version is still current."""
        for _ in range(8):
            with self._state_ver_lock:
                starting_version = self._state_version
            try:
                data, runtime_gen, memory_gen, reset_gen = self.capture_coherent_generations_and_read(memory_reader)
            except SnapshotResetInProgress:
                time.sleep(0.01)
                continue
            if assemble is not None:
                data = assemble(data)
            if not self._state_snapshot_is_current(runtime_gen, reset_gen):
                time.sleep(0.01)
                continue
            # Reset also uses this lock on the event loop, so leave SQLite and runtime reads outside it.
            with self._state_ver_lock:
                if self._state_version != starting_version:
                    continue
                self._state_version += 1
                version = self._state_version
            if self._state_snapshot_is_current(runtime_gen, reset_gen):
                return data, runtime_gen, memory_gen, version
        raise SnapshotResetInProgress

    def enqueue_memory_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        expected_mem_reset_gen: Optional[int] = None,
        ts: Optional[float] = None,
        authorization_check: Optional[Callable[[], bool]] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> int:
        ev_id = self.wg.enqueue_memory_event(
            event_type,
            payload,
            expected_mem_reset_gen=expected_mem_reset_gen,
            ts=ts,
            authorization_check=authorization_check,
            session_write_fence=session_write_fence,
        )
        if self.memory_daemon is not None and int(ev_id or 0) > 0:
            self.memory_daemon.notify()
            self._health_cached_daemon_alive = bool(self.memory_daemon.is_alive())
        return ev_id

    def _compute_keyframe_luma_and_delta(self, image_b64: str) -> tuple[Optional[float], Optional[float]]:
        """Compute coarse scene brightness (0..255) and frame pixel delta (0..1) in <0.5ms off-loop."""
        if not image_b64:
            return None, None
        try:
            import io as _io
            from PIL import Image as _Image
            raw = base64.b64decode(image_b64)
            im = _Image.open(_io.BytesIO(raw)).convert("L").resize((32, 18))
            arr = np.asarray(im, dtype=np.float32)
            luma = float(arr.mean())
            delta: Optional[float] = None
            prev = self._prev_kf_thumb
            if prev is not None and prev.shape == arr.shape:
                delta = float(np.abs(arr - prev).mean() / 255.0)
            self._prev_kf_thumb = arr
            return luma, delta
        except Exception:
            return None, None

    def _reminder_session_context(self) -> dict[str, Any]:
        if _runtime_unavailable(self):
            return {}
        with self._sessions_lock:
            sessions = tuple(self._sessions)
        recipients = []
        playback_sessions = []
        floor_busy = False
        runtime_gen = self.bb.get_reset_generation_fast()
        now_mono = time.monotonic()
        for session in sorted(sessions, key=lambda session: (not session.in_speech, session.session_id)):
            arbiter = session._arbiter_task
            if (
                arbiter is None or arbiter.done()
                or session.closed or session.ws.closed or session._reset_in_progress
                or not session.is_auth_valid()
            ):
                continue
            session_gen = session.session_reset_gen
            principal = session.principal_id
            recipient = {
                "session_id": session.session_id,
                "principal_id": principal,
                "role": session.principal_role,
                "session_reset_gen": session_gen,
            }

            def session_is_current(
                current=session, generation=session_gen, account=principal,
            ) -> bool:
                return (
                    not _runtime_unavailable(self) and not current.closed and not current.ws.closed
                    and current.principal_id == account and not current._session_dispatch_stale(runtime_gen, generation)
                )

            playback_sessions.append({**recipient, "session_is_current": session_is_current})
            floor_busy = floor_busy or session.in_speech or session.is_ai_speaking()
            mute_until = session._voice_muted_until_mono
            if not session._voice_muted or (mute_until > 0 and mute_until <= now_mono):
                recipients.append(recipient)
        if _runtime_unavailable(self) or not playback_sessions:
            return {}
        context = {"scheduled_playback_sessions": playback_sessions, "in_speech": floor_busy}
        if not recipients:
            return context
        primary = recipients[0]
        return {
            **context,
            "has_sessions": True,
            "primary_session_id": primary["session_id"],
            "primary_principal_id": primary["principal_id"],
            "primary_principal_role": primary["role"],
            "session_principals": recipients,
        }

    def _aggregate_session_context(self) -> dict[str, Any]:
        """Aggregate LIVE social, visual presence (registered + unregistered) & keyframe across ALL active WS sessions."""
        with self._sessions_lock:
            sessions = [s for s in self._sessions if not s.closed]
        observations = [(session, session._live_vision_presence()) for session in sessions]
        snaps = [(session, view) for session, view in observations if view is not None and view["observation_is_current"]()]
        self.refresh_health_cache()
        if not snaps:
            return {
                "has_sessions": False,
                "in_speech": False,
                "is_ai_speaking": False,
                "mutual_chat": False,
                "present": [],
                "visual_present": [],
                "visible_people_count": 0,
                "cam_on": False,
                "speaker_ref": "",
                "latest_keyframe": "",
            }
        in_spk = any(_user_holds_conversation_floor(s) for s, _ in snaps)
        ai_spk = any(bool(s.is_ai_speaking()) for s, _ in snaps)
        def _score_sess(item: tuple[Any, dict[str, Any]]) -> tuple[int, int, int, int, int]:
            sess_o, vp = item
            return (
                1 if bool(sess_o.in_speech) else 0,
                1 if bool(vp.get("speaker_ref")) else 0,
                1 if bool(vp.get("registered_present")) else 0,
                1 if int(vp.get("visible_people_count") or 0) > 0 else 0,
                1 if bool(vp.get("cam_on")) else 0,
            )
        chosen_sess, chosen_vp = max(snaps, key=_score_sess)
        return {
            "has_sessions": True,
            "primary_session_id": str(getattr(chosen_sess, "session_id", "") or ""),
            "primary_session_reset_gen": chosen_vp["session_reset_gen"],
            "observation_is_current": chosen_vp["observation_is_current"],
            "primary_principal_id": str(getattr(chosen_sess, "principal_id", "") or ""),
            "primary_principal_role": str(getattr(chosen_sess, "principal_role", "") or "user"),
            "session_principals": [
                {
                    "session_id": str(getattr(s, "session_id", "") or ""),
                    "session_reset_gen": vp["session_reset_gen"],
                    "observation_is_current": vp["observation_is_current"],
                    "principal_id": str(getattr(s, "principal_id", "") or ""),
                    "role": str(getattr(s, "principal_role", "") or "user"),
                    "present": list(vp.get("registered_present") or []),
                    "visual_present": list(vp.get("visual_present") or []),
                    "visible_people_count": int(vp.get("visible_people_count") or 0),
                    "cam_on": bool(vp.get("cam_on")),
                    "mutual_chat": bool(vp.get("mutual_chat")),
                    "speaker_ref": str(vp.get("speaker_ref") or ""),
                    "latest_keyframe": str(vp.get("latest_keyframe") or ""),
                }
                for s, vp in snaps
            ],
            "in_speech": in_spk,
            "is_ai_speaking": ai_spk,
            "mutual_chat": bool(chosen_vp.get("mutual_chat")),
            "present": list(chosen_vp.get("registered_present") or []),
            "visual_present": list(chosen_vp.get("visual_present") or []),
            "visible_people_count": int(chosen_vp.get("visible_people_count") or 0),
            "cam_on": bool(chosen_vp.get("cam_on")),
            "speaker_ref": str(chosen_vp.get("speaker_ref") or ""),
            "latest_keyframe": str(chosen_vp.get("latest_keyframe") or ""),
        }

    def quiesce_runtime(self) -> None:
        self._runtime_stopping = True
        with self._runtime_shutdown_lock:
            if self._runtime_quiesced:
                return
            try:
                self.orch.shutdown()
            except Exception as exc:
                log(f"ORCHESTRATOR_SHUTDOWN_ERR: {redact_secrets(exc)}")
            try:
                self.async_proactive.stop(timeout_s=3.0)
            except Exception as exc:
                log(f"PROACTIVE_SHUTDOWN_ERR: {redact_secrets(exc)}")
            self._runtime_quiesced = True

    def shutdown(self, engine: Optional[Any] = None) -> None:
        self.quiesce_runtime()
        if engine is not None:
            eng_sd = getattr(engine, "shutdown", None)
            if callable(eng_sd):
                try:
                    eng_sd()
                except Exception:
                    pass
        if self.memory_daemon is not None:
            try:
                self.memory_daemon.stop(timeout_s=3.0)
            except Exception:
                pass
        try:
            self.wg.close()
        except Exception:
            pass
        close_auth = getattr(getattr(self, "auth", None), "close", None)
        if close_auth is not None:
            close_auth()

    def _invalidate_forgotten_persons(self, person_ids: tuple[str, ...]) -> None:
        with self._sessions_lock:
            sessions = list(self._sessions)
        for session in sessions:
            if session.closed:
                continue
            try:
                session.invalidate_person_cache(person_ids)
            except Exception as exc:
                log(f"PERSON_CACHE_INVALIDATION_ERR: {redact_secrets(exc)}")

    def register_session(self, sess: "EmbodiedDuplexSession") -> None:
        with self._sessions_lock:
            self._sessions.add(sess)

    def unregister_session(self, sess: "EmbodiedDuplexSession") -> None:
        with self._sessions_lock:
            self._sessions.discard(sess)
        if sess.session_id:
            self.bb.clear_pending_proposal(session_id=sess.session_id)

    def get_session_by_id(self, session_id: str) -> Optional["EmbodiedDuplexSession"]:
        sid = str(session_id or "").strip()
        if not sid:
            return None
        with self._sessions_lock:
            for s in self._sessions:
                if not s.closed and getattr(s, "session_id", "") == sid:
                    return s
        return None

    def _admit_session_memory_write(
        self, session_id: str, is_current: Callable[[], bool],
    ) -> Optional[Callable[[], None]]:
        session = self.get_session_by_id(session_id)
        return session._admit_session_write(is_current) if session is not None else None

    def _enqueue_due_reminder(
        self, text: str, meta: dict[str, Any], expected_reset_gen: int, *, dispatch: ReminderDispatch,
    ) -> bool:
        if _runtime_unavailable(self):
            return False
        session = self.get_session_by_id(str(meta.get("target_session_id") or ""))
        if session is None:
            return False
        receipt: Future[bool] = Future()

        def enqueue() -> None:
            if not receipt.set_running_or_notify_cancel():
                return
            try:
                receipt.set_result(session._accept_due_reminder(text, meta, expected_reset_gen, dispatch=dispatch))
            except Exception as exc:
                receipt.set_exception(exc)

        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None
        if current_loop is session.loop:
            enqueue()
        else:
            try:
                session.loop.call_soon_threadsafe(enqueue)
            except RuntimeError:
                return False
        try:
            return receipt.result(timeout=1.0)
        except FutureTimeoutError:
            receipt.cancel()
            return False

    def get_session_reset_gen(self, session_id: str) -> Optional[int]:
        s = self.get_session_by_id(session_id)
        if s is None or getattr(s, "_reset_in_progress", False) or not s.is_auth_valid():
            return None
        return int(s.session_reset_gen)

    def next_state_version(self) -> int:
        with self._state_ver_lock:
            self._state_version += 1
            return self._state_version

    def _event_owner_tuple(self, ev_like: Any) -> tuple[str, str]:
        meta = ev_like.get("meta") if isinstance(ev_like, dict) else getattr(ev_like, "meta", None)
        ep = ev_like.get("epoch_id") if isinstance(ev_like, dict) else getattr(ev_like, "epoch_id", None)
        kind = ev_like.get("kind") if isinstance(ev_like, dict) else getattr(ev_like, "kind", "")
        meta_d = meta if isinstance(meta, dict) else {}
        owner = str(
            meta_d.get("target_principal_id")
            or meta_d.get("caller_principal_id")
            or meta_d.get("principal_id")
            or meta_d.get("speaker_person_id")
            or ""
        ).strip()
        sid = str(meta_d.get("target_session_id") or meta_d.get("session_id") or "").strip()
        if (not owner) and (not meta_d.get("scoped_to_requester")) and ep is not None and int(ep or 0) > 0 and kind != "HW_ALERT" and hasattr(self.orch, "get_epoch_owner"):
            owner = str(self.orch.get_epoch_owner(ep) or "").strip()
        return owner, sid

    def _principal_owns_id(self, principal_id: str, owner_id: str) -> bool:
        pid = str(principal_id or "").strip()
        own = str(owner_id or "").strip()
        if not own or not pid:
            return False
        if pid == own:
            return True
        if hasattr(self.wg, "resolve_owned_person_ids"):
            return own in set(self.wg.resolve_owned_person_ids(pid))
        return False

    def _scope_dag_for_principal(self, dag_snap: dict[str, Any], role: str, principal_id: str) -> dict[str, Any]:
        if str(role or "admin").strip().lower() == "admin":
            return dag_snap
        out = dict(dag_snap)
        nodes = list(dag_snap.get("nodes") or [])
        scoped_nodes = []
        for nd in nodes:
            if not isinstance(nd, dict):
                continue
            pa = nd.get("proactive_auth") if isinstance(nd.get("proactive_auth"), dict) else {}
            owner = str(nd.get("caller_principal_id") or pa.get("speaker_person_id") or "").strip()
            if owner and self._principal_owns_id(principal_id, owner):
                scoped_nodes.append(nd)
        out["nodes"] = scoped_nodes
        ep_owner = str(dag_snap.get("epoch_owner_principal_id") or "").strip()
        if (nodes and not scoped_nodes) or (ep_owner and not self._principal_owns_id(principal_id, ep_owner)):
            out["epoch_owner_principal_id"] = ""
            out["utterance"] = ""
            out["rejected"] = []
        frames = list(dag_snap.get("task_frame_stack") or [])
        scoped_frames = []
        for fr in frames:
            if not isinstance(fr, dict):
                continue
            ck = fr.get("checkpoints") if isinstance(fr.get("checkpoints"), dict) else {}
            ca = ck.get("_caller") if isinstance(ck.get("_caller"), dict) else {}
            fr_owner = str(ca.get("principal_id") or fr.get("owner_principal_id") or "").strip()
            if fr_owner and self._principal_owns_id(principal_id, fr_owner):
                scoped_frames.append(fr)
        out["task_frame_stack"] = scoped_frames
        lrd = out.get("last_resume_decision")
        if isinstance(lrd, dict) and lrd:
            lrd_owner = str(lrd.get("owner_principal_id") or "").strip()
            lrd_fid = str(lrd.get("frame_id") or "").strip()
            allowed_fids = {str(fr.get("frame_id") or "") for fr in scoped_frames if isinstance(fr, dict)}
            if lrd_owner:
                if not self._principal_owns_id(principal_id, lrd_owner):
                    out["last_resume_decision"] = {}
            elif (not lrd_fid) or (lrd_fid not in allowed_fids):
                out["last_resume_decision"] = {}
        return out

    def _scope_hardware_for_principal(self, hw_snap: Any, dag_snap: dict[str, Any], role: str, principal_id: str) -> Any:
        if not isinstance(hw_snap, dict):
            return hw_snap
        role = str(role or "admin").strip().lower()
        hw_snap = scope_private_actuator_fields(hw_snap, role, lambda owner: self._principal_owns_id(principal_id, owner))
        if role == "admin":
            return hw_snap
        rt = hw_snap.get("runtime")
        if not isinstance(rt, dict) or not rt.get("running_tasks"):
            return hw_snap
        out_hw = dict(hw_snap)
        out_rt = dict(rt)
        allowed_ids = {str(nd.get("id") or "") for nd in (dag_snap.get("nodes") or ()) if isinstance(nd, dict)}
        dag_ep = dag_snap.get("epoch_id")
        scoped_rt = []
        for t in (rt.get("running_tasks") or []):
            if not isinstance(t, dict):
                continue
            t_id = str(t.get("id") or "")
            t_owner = str(t.get("owner_principal_id") or "").strip()
            t_ep = t.get("epoch_id")
            if t_id not in allowed_ids:
                continue
            if (not t_owner) or (not self._principal_owns_id(principal_id, t_owner)):
                continue
            if t_ep is None or dag_ep is None or int(t_ep) != int(dag_ep):
                continue
            scoped_rt.append(t)
        out_rt["running_tasks"] = scoped_rt
        out_hw["runtime"] = out_rt
        return out_hw

    def read_scoped_hardware_facts(self, domains: str, role: str, principal_id: str) -> tuple[Any, str]:
        """Read and scope telemetry on a worker, including SQLite-backed ownership."""
        snapshot = self.hal.get_hardware_snapshot()
        visible = self._scope_hardware_for_principal(
            snapshot.to_dict() if hasattr(snapshot, "to_dict") else dict(snapshot),
            self.orch.get_dag_snapshot(role, principal_id),
            role,
            principal_id,
        )
        return snapshot, self.hw_bb.format_detailed_facts(domains, hw_override=visible)

    def _scope_response_for_caller(self, obj: Any, role: str, principal_id: str) -> Any:
        if str(role or "admin").strip().lower() == "admin":
            return obj
        if isinstance(obj, list):
            return [self._scope_response_for_caller(x, role, principal_id) for x in obj]
        if not isinstance(obj, dict):
            return obj
        out_r = {}
        for k, v in obj.items():
            if k == "dag" and isinstance(v, dict):
                out_r[k] = self._scope_dag_for_principal(v, role, principal_id)
            elif k == "nodes" and isinstance(v, list):
                scoped_nodes = []
                for node in v:
                    if not isinstance(node, dict):
                        continue
                    owner = str(node.get("caller_principal_id") or "").strip()
                    proactive = node.get("proactive_auth")
                    if not owner and isinstance(proactive, dict):
                        owner = str(proactive.get("owner_principal_id") or proactive.get("speaker_person_id") or "").strip()
                    if owner and self._principal_owns_id(principal_id, owner):
                        scoped_nodes.append(node)
                out_r[k] = scoped_nodes
            elif k == "resume_decision" and isinstance(v, dict) and v:
                _ro = str(v.get("owner_principal_id") or "").strip()
                out_r[k] = v if (_ro and self._principal_owns_id(principal_id, _ro)) else {"decision": "NONE"}
            elif k in ("paused_frame", "frame", "resumed_frame") and isinstance(v, dict):
                out_r[k] = v if self.orch._caller_owns_frame(role, principal_id, v) else None
            elif isinstance(v, (dict, list)):
                out_r[k] = self._scope_response_for_caller(v, role, principal_id)
            else:
                out_r[k] = v
        return out_r

    def _scope_events_for_principal(self, events: list[dict[str, Any]], role: str, principal_id: str) -> list[dict[str, Any]]:
        if str(role or "admin").strip().lower() == "admin":
            return events
        out: list[dict[str, Any]] = []
        for ev in events:
            if not isinstance(ev, dict):
                continue
            owner, _ = self._event_owner_tuple(ev)
            if not owner and ev.get("kind") == "HW_ALERT":
                out.append(ev)
            elif owner and self._principal_owns_id(principal_id, owner):
                out.append(ev)
        return out

    def _broadcast_proactive_event(self, ev: ProactiveEvent) -> None:
        ev_owner, ev_sid = self._event_owner_tuple(ev)
        with self._sessions_lock:
            sessions = list(self._sessions)
        ev_meta_b = getattr(ev, "meta", None) or {}
        if not isinstance(ev_meta_b, dict):
            ev_meta_b = {}
        ev_trole = str(ev_meta_b.get("target_role") or "").strip().lower()
        for sess in sessions:
            if sess.closed:
                continue
            if ev_sid and ev_sid != str(getattr(sess, "session_id", "") or ""):
                continue
            s_role = str(getattr(sess, "principal_role", "user")).lower()
            if s_role == "admin" and ev_trole == "user" and ev_owner and str(getattr(sess, "principal_id", "") or "") != ev_owner:
                continue
            if s_role != "admin":
                is_sys_hw = (getattr(ev, "kind", "") == "HW_ALERT" and not ev_owner and not ev_sid)
                if not is_sys_hw:
                    if not ev_owner or not self._principal_owns_id(getattr(sess, "principal_id", ""), ev_owner):
                        continue
            try:
                sess.queue_proactive_event(ev)
            except Exception:
                pass

    def scope_pending_proposal(
        self,
        proposal: Optional[dict[str, Any]],
        role: str,
        principal_id: str,
        *,
        session_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        if not isinstance(proposal, dict):
            return None
        bound_session = str(proposal.get("session_id") or "")
        if session_id is not None and bound_session and bound_session != session_id:
            return None
        if str(role or "user").strip().lower() == "admin":
            return proposal
        owner = str(proposal.get("owner_principal_id") or proposal.get("speaker_person_id") or "")
        if owner:
            return proposal if self._principal_owns_id(principal_id, owner) else None
        session = self.get_session_by_id(bound_session)
        return proposal if principal_id and session is not None and session.principal_id == principal_id else None

    def current_gate_task_state(self, role: str = "admin", principal_id: str = "", session_id: Optional[str] = None) -> str:
        proposal = self.scope_pending_proposal(self.bb.get_pending_proposal(), role, principal_id, session_id=session_id)
        awaiting = any(
            frame.get("status") == "AWAITING_CONFIRM" and self.orch._caller_owns_frame(role, principal_id, frame)
            for frame in self.bb.list_active_task_frames(read_only=True)
        )
        return compute_gate_task_state(
            self.hw_bb.snapshot(),
            has_pending_proposal=proposal is not None,
            has_awaiting_resume_confirm=awaiting,
        )

    def capability_summary_text(self) -> str:
        rooms = "、".join(r["name"] for r in self.wg.list_rooms())
        lights = "、".join(d["display_name"] for d in self.hal.list_iot_devices() if d.get("reversible"))
        skills = "、".join(s.title for s in SKILL_CATALOG.values())
        return (
            f"已挂载具身能力：{skills}。\n"
            f"已知室内房间：{rooms}；当前可安全远程控制设备：{lights}（宠物自动投食机为不可逆高风险设备严禁随意开关）。\n"
            f"{CAPABILITY_BOUNDARIES_TEXT}"
        )

    def should_promote_c_to_k(self, text: str) -> tuple[bool, str]:
        """Delegate C->K promotion to IntentRouter SSOT (covers active task controls, resume confirm, boundaries)."""
        has_dormant = self.bb.has_dormant_frame()
        return IntentRouter.should_promote_c_to_k(
            text,
            has_active_tasks=self.orch.has_active_tasks(),
            has_active_leases=self.orch.cleanup.has_active_leases(),
            has_suspended_goal=self.bb.has_suspended_goal(),
            has_resumable_frame=self.bb.has_resumable_frame(include_dormant=True),
            has_suspended_frame=self.bb.has_suspended_frame_only(),
            has_dormant_frame=has_dormant,
            dormant_keywords=self.bb.dormant_frame_keywords() if has_dormant else [],
            has_awaiting_resume_confirm=self.bb.has_awaiting_resume_confirm(),
            iot_devs=self.hal.list_iot_devices(),
        )

    def full_state_snapshot(self, *, role: str = "admin", principal_id: str = "") -> dict[str, Any]:
        role_l = str(role or "admin").strip().lower()
        pid_scope = str(principal_id or "").strip()
        payload, runtime_gen, _, version = self._capture_versioned_snapshot(
            lambda: (self.wg.snapshot(), self.wg.v9_memory_summary(role=role_l, principal_id=pid_scope)),
            assemble=lambda data: self._assemble_full_state(*data, role_l=role_l, pid_scope=pid_scope),
        )
        return {
            "instance_id": self.instance_id,
            "state_version": version,
            "reset_generation": runtime_gen,
            **payload,
        }

    def _assemble_full_state(
        self, wg_snap: dict[str, Any], v9_sum: dict[str, Any], *, role_l: str, pid_scope: str,
    ) -> dict[str, Any]:
        prop = self.bb.get_pending_proposal()
        dag_snap = self.orch.get_dag_snapshot(caller_role=role_l, caller_principal_id=pid_scope)
        bb_snap = self.bb.snapshot()
        hw_raw = self.hw_bb.snapshot()
        d_alive = bool(self.memory_daemon.is_alive()) if self.memory_daemon else False
        with self._health_cache_lock:
            self._health_cached_daemon_alive = d_alive
        ev_list = bb_snap.get("proactive_events", [])
        if role_l != "admin":
            owned_pids = set(self.wg.resolve_owned_person_ids(pid_scope)) if (pid_scope and hasattr(self.wg, "resolve_owned_person_ids")) else ({pid_scope} if pid_scope else set())
            wg_snap = dict(wg_snap)
            wg_snap["persons"] = [
                p for p in (wg_snap.get("persons") or [])
                if owned_pids and str(p.get("person_id") or "") in owned_pids
            ]
            wg_snap["v9_memory"] = v9_sum
            dag_snap = self._scope_dag_for_principal(dag_snap, role_l, pid_scope)
            ev_list = self._scope_events_for_principal(ev_list, role_l, pid_scope)
        prop = self.scope_pending_proposal(prop, role_l, pid_scope)
        hw_pub = self._scope_hardware_for_principal(hw_raw, dag_snap, role_l, pid_scope)
        proactive_status = self.async_proactive.get_status(include_sensitive=(role_l == "admin"))
        proactive_status["has_pending_proposal"] = prop is not None
        if role_l == "admin":
            proactive_status["pending_proposal"] = prop
        return {
            "hardware": hw_pub,
            "dag": dag_snap,
            "iot_devices": self.hal.list_iot_devices(),
            "world_graph": wg_snap,
            "v9_memory": v9_sum,
            "memory_daemon": {
                "pid": self.memory_daemon.pid if self.memory_daemon else 0,
                "alive": d_alive,
            },
            "pending_proposal": prop,
            "async_proactive": proactive_status,
            "vision_gate_veto": VISION_GATE_VETO,
            "events": ev_list,
            "traces": (bb_snap.get("trace_logs", []) if role_l == "admin" else []),
            "hw_header": self.hw_bb.format_compact_header(),
            "gate_task_state": compute_gate_task_state(
                hw_pub,
                has_pending_proposal=prop is not None,
                has_awaiting_resume_confirm=any(
                    frame.get("status") == "AWAITING_CONFIRM" for frame in dag_snap["task_frame_stack"]
                ),
            ),
        }

    def memory_state_snapshot(self, *, role: str, principal_id: str) -> dict[str, Any]:
        (summary, working_card), runtime_gen, memory_gen, version = self._capture_versioned_snapshot(
            lambda: (
                self.wg.v9_memory_summary(role=role, principal_id=principal_id),
                self.wg.build_working_card(role=role, principal_id=principal_id),
            )
        )
        return {
            "ok": True,
            "instance_id": self.instance_id,
            "server_instance_id": self.instance_id,
            "state_version": version,
            "reset_generation": runtime_gen,
            "memory_generation": memory_gen,
            "memory_daemon": {
                "pid": self.memory_daemon.pid if self.memory_daemon else 0,
                "alive": self.memory_daemon.is_alive() if self.memory_daemon else False,
            },
            "v9_memory": summary,
            "working_card": working_card,
        }

    def state_after_utterance(self, *, role: str, principal_id: str) -> dict[str, Any]:
        try:
            return self.full_state_snapshot(role=role, principal_id=principal_id)
        except SnapshotResetInProgress:
            # The command may already have completed. Omit the snapshot without requesting a retry of the command.
            return {"snapshot_pending": True}


class _StopOnlyCapture(NamedTuple):
    frames: list[np.ndarray]
    motion_stop_token: int


class _StopOnlyClip(NamedTuple):
    wav: np.ndarray
    burst_epoch: int
    voice_sequence: int
    generations: tuple[int, int]
    motion_stop_token: int
    playback_turn_id: int
    ai_speaking: bool


class _QueuedTextUtterance(NamedTuple):
    text: str
    request_unmute: bool
    runtime_generation: int
    session_generation: int
    mute_generation: int
    forget_generation: int
    proposal_id: str
    utterance_mono: float
    request_id: int | None
    motion_stop_token: int | None
    camera_generation: int | None


class _PendingProactivePublication(NamedTuple):
    event: ProactiveEvent
    generations: tuple[int, int]
    dispatch: ReminderDispatch | None = None


class _BufferedCameraPlayback(NamedTuple):
    turn_id: int
    generations: tuple[int, int]
    last_ack: int


class _RetryVoiceWithoutCamera(Exception):
    def __init__(self, transcript: tuple[str, list[str], float | None]) -> None:
        self.transcript = transcript


class EmbodiedDuplexSession(DuplexSession):
    """Full-Duplex 5-State Embodied Vision Session with unified Tina voice & 4-priority arbiter."""

    SPEAKER_IDENTITY_TTL_S: float = 60.0
    _STOP_ONLY_MAX_FRAMES = 150
    _PROACTIVE_PUBLICATION_CAPACITY = 32
    principal_id: str = ""
    principal_role: str = "user"
    auth_jti: str = ""
    auth_expires_at: float = 0.0
    auth_cred_version: str = ""
    _last_vis_mono: float = 0.0
    _last_voice_speaker_mono: float = 0.0
    _turn_speaker_snap: dict[str, Any] | None = None
    _turn_speaker_snap_mono: float = 0.0
    _turn_speaker_snap_forget_gen: int | None = None
    _voice_muted: bool = False
    _voice_muted_since_mono: float = 0.0
    _voice_muted_until_mono: float = 0.0
    _scene_identity_card: str = ""
    _last_sent_scene_card: str = ""
    _last_sent_speaker_ref: str = ""
    _last_sent_qwen_sig: tuple[Any, ...] = ()
    av_fusion: Any = None

    def __init__(
        self,
        ws: web.WebSocketResponse,
        engine: Embodied5StateEngine,
        hub: EmbodiedRuntimeHub,
        loop: asyncio.AbstractEventLoop,
        video_enabled: bool = False,
        *,
        principal_id: str = "",
        principal_role: str = "user",
        session_id: str = "",
        auth_jti: str = "",
        auth_expires_at: float = 0.0,
        auth_cred_version: str = "",
        reminder_receipts: bool = False,
    ) -> None:
        super().__init__(ws, engine, loop, video_enabled=video_enabled)
        self._video_source_available = bool(video_enabled)
        self.reminder_receipts = reminder_receipts
        self.hub = hub
        self.session_id: str = str(session_id or f"ws_{uuid.uuid4().hex[:12]}")
        self.principal_id: str = str(principal_id or "")
        self.principal_role: str = str(principal_role or "user").strip().lower() or "user"
        self.auth_jti: str = str(auth_jti or "")
        self.auth_expires_at: float = float(auth_expires_at or 0.0)
        self.auth_cred_version: str = str(auth_cred_version or "")
        # Upgrade tracker to V2 (SQLite natural person memory + Dominant ASD + Mutual-Gaze + Gaze-Shift + SoM)
        self.visual_tracker = SessionVisualTrackerV2(
            wg=self.hub.wg,
            enrollment_reid=getattr(getattr(engine, "vision", None), "complete_enrollment_observation", None),
        )
        self.visual_tracker.set_auth_scope(self.principal_role, self.principal_id)
        self.av_fusion = AudioVisualIdentityFusion(wg=self.hub.wg, vp_engine=engine.voiceprint, sr=IN_RATE)
        self.visual_tracker.set_anon_evicted_callback(self.av_fusion.evict_anon_voice)
        self._presented_proposal_id: str = ""
        self._reset_in_progress: bool = False
        self._reset_captured_tasks: list[asyncio.Task] = []
        self.noise_floor = AdaptiveNoiseFloor()
        self._stop_only_capture: _StopOnlyCapture | None = None
        self._stop_only_quiet_ms = 0
        self._stop_only_voice_seq = 0
        self._stop_only_next: _StopOnlyClip | None = None
        self._stop_only_task: asyncio.Task | None = None
        self.engagement = EngagementHysteresis(vision_veto_enabled=VISION_GATE_VETO)
        self._ambient_pcm_counter = 0
        self._scene_identity_card: str = ""
        self._last_sent_scene_card: str = ""
        self._last_sent_speaker_ref: str = ""
        self._last_sent_qwen_sig: tuple[Any, ...] = ()
        self._last_voice_speaker_mono: float = 0.0
        self._last_voice_speaker_info: dict[str, Any] = {}
        self._last_vis_mono: float = 0.0
        self._last_vis_full: dict[str, Any] = {}
        self._identity_cache_forget_gen: int | None = None
        self._turn_speaker_snap: dict[str, Any] | None = None
        self._turn_speaker_snap_mono: float = 0.0
        self._turn_speaker_snap_forget_gen: int | None = None
        self._pcm_budget_tokens: float = 3.0
        self._pcm_budget_mono: float = time.monotonic()
        self._arbiter_heap: list[tuple[int, int, ProactiveEvent]] = []
        self._outstanding_reminder: Optional[ProactiveEvent] = None
        self._arbiter_seq = 0
        self._arbiter_wake = asyncio.Event()
        self._arbiter_task: asyncio.Task | None = None
        self._state_push_task: asyncio.Task | None = None
        self._last_pushed_sig: str = ""
        self._bg_tasks: set[asyncio.Task] = set()
        self._buffered_camera_playback: deque[_BufferedCameraPlayback] = deque()
        self._proactive_ingress_lock = threading.Lock()
        self._proactive_ingress: deque[_PendingProactivePublication] = deque()
        self._proactive_ingress_scheduled = False
        self._pending_proactive_publications: deque[_PendingProactivePublication] = deque()
        self._proactive_publication_task: asyncio.Future | None = None
        self._auth_close_task: asyncio.Task | None = None
        self._auth_close_required = False
        self._reset_op_tasks: dict[int, list[Any]] = {}
        self._biometric_write_gate = threading.Lock()
        self._biometric_writes: set[Future] = set()
        self._reset_biometric_writes: dict[int, tuple[Future, ...]] = {}
        self._perception_reset_job: asyncio.Future | None = None
        self._voice_muted: bool = False
        self._voice_muted_since_mono: float = 0.0
        self._voice_muted_until_mono: float = 0.0
        self._voice_mute_gen: int = 0
        self._mute_expiry_task: asyncio.Task | None = None
        self._client_media_sgen: int = 0
        self._text_queue: asyncio.Queue[_QueuedTextUtterance] | None = None
        self._text_worker_task: asyncio.Task | None = None
        self._reset_text_requests: list[int] = []

    def is_auth_valid(self) -> bool:
        if getattr(self, "_auth_close_required", False):
            return False
        if not getattr(self, "auth_jti", ""):
            return True
        if getattr(self, "hub", None) is None:
            return True
        return self.hub.auth.is_jti_active_cached(
            self.auth_jti,
            self.auth_expires_at,
            self.principal_role,
            self.auth_cred_version,
        )

    async def _revalidate_auth(self) -> bool:
        if getattr(self, "_auth_close_required", False):
            return False
        if self.is_auth_valid():
            return True
        auth = self.hub.auth
        claims = (self.auth_jti, self.auth_expires_at, self.principal_role, self.auth_cred_version)
        clock = asyncio.get_running_loop().time
        deadline = clock() + 2.0
        while not self.closed and not getattr(self, "_auth_close_required", False):
            remaining = deadline - clock()
            if remaining <= 0:
                break
            try:
                await asyncio.wait_for(asyncio.to_thread(auth.is_jti_active, *claims), timeout=remaining)
            except asyncio.TimeoutError:
                break
            if self.is_auth_valid():
                return True
            if not getattr(auth, "_rev_db_enabled", False) or auth.jti_status_cached(*claims) is False:
                return False
            # A concurrent logout may publish a second revision after the worker's read.
            await asyncio.sleep(min(0.02, max(0.0, deadline - clock())))
        return False

    def _session_dispatch_stale(self, reset_gen: int, session_gen: int) -> bool:
        return (
            getattr(self, "_reset_in_progress", False)
            or self._is_gen_stale(reset_gen, session_gen)
            or not self.is_auth_valid()
        )

    def _schedule_auth_close(self, reason: str, *, revalidate: bool = True) -> asyncio.Task:
        if not revalidate or reason == "logged_out":
            self._auth_close_required = True
        task = getattr(self, "_auth_close_task", None)
        if task is None or (task.done() and not self.closed):
            task = self.loop.create_task(self._finish_auth_close(reason))
            self._auth_close_task = task
        return task

    async def close_for_auth_revoked(self, reason: str = "auth_revoked") -> None:
        await asyncio.shield(self._schedule_auth_close(reason))

    async def _retire_follow(self) -> None:
        retire = getattr(getattr(self.hub, "orch", None), "retire_session_follow", None)
        if retire is None or not self.session_id:
            return
        pending = getattr(self, "_follow_retirement", None)
        if pending is None:
            executor = getattr(self.engine, "control_exec", None) or getattr(self.engine, "cpu_exec", None)
            pending = asyncio.get_running_loop().run_in_executor(executor, retire, self.session_id)
            self._follow_retirement = pending
        await asyncio.shield(pending)

    async def _finish_auth_close(self, reason: str) -> None:
        if (
            getattr(self, "auth_jti", "")
            and await self._revalidate_auth()
            and not getattr(self, "_auth_close_required", False)
        ):
            return
        self._auth_close_required = True
        try:
            self.begin_session_reset()
        except Exception:
            pass
        finally:
            self.closed = True
            try:
                try:
                    await self._retire_follow()
                except Exception as exc:
                    log(f"SESSION_FOLLOW_RETIRE_ERR: {redact_secrets(exc)}")
                if not self.ws.closed:
                    await asyncio.wait_for(self.ws.close(code=4401, message=reason.encode("utf-8"), drain=False), timeout=1.5)
            except Exception:
                pass
            finally:
                self.hub.unregister_session(self)
                self.engine.active_sessions.discard(self)
                try:
                    await self.close_upstream()
                except Exception:
                    pass

    def _current_gen_pair(self) -> tuple[int, int]:
        blackboard = self.hub.bb
        # Admission checks can run under SQLite's lock. The blackboard barrier publishes a lock-free generation.
        read_generation = getattr(blackboard, "get_reset_generation_fast", None) or blackboard.get_reset_generation
        return int(read_generation()), self.session_reset_gen

    async def _scoped_gate_task_state(self) -> str:
        return await self.loop.run_in_executor(
            self.engine.cpu_exec,
            self.hub.current_gate_task_state,
            self.principal_role,
            self.principal_id,
            self.session_id,
        )

    async def _read_gate_activity(self) -> dict[str, bool]:
        return await self.loop.run_in_executor(self.engine.cpu_exec, _gate_activity, self.hub)

    def _is_gen_stale(self, expected_bb_gen: int | None = None, expected_sess_gen: int | None = None) -> bool:
        if self.closed:
            return True
        if expected_bb_gen is not None and self._current_gen_pair()[0] != int(expected_bb_gen):
            return True
        if expected_sess_gen is not None and self.session_reset_gen != int(expected_sess_gen):
            return True
        return False

    def _is_turn_stale(self, turn: TurnPlayback) -> bool:
        return self._is_turn_context_stale(turn) or not self.is_auth_valid()

    def _is_turn_context_stale(self, turn: TurnPlayback) -> bool:
        return bool(
            self._is_gen_stale(turn.reset_generation, turn.session_reset_gen)
            or turn.cancel_event.is_set()
            or not self._camera_generation_is_current(turn.camera_generation)
        )

    def _is_voice_muted_now(self, now_mono: float | None = None) -> bool:
        if not self._voice_muted:
            return False
        now_m = time.monotonic() if now_mono is None else float(now_mono)
        if self._voice_muted_until_mono > 0.0 and now_m >= self._voice_muted_until_mono:
            self._voice_mute_gen = getattr(self, "_voice_mute_gen", 0) + 1
            self._voice_muted = False
            self._voice_muted_since_mono = 0.0
            self._voice_muted_until_mono = 0.0
            try:
                if (not getattr(self, "closed", False)) and getattr(self, "ws", None) is not None and not self.ws.closed:
                    loop = getattr(self, "loop", None)
                    if loop is not None and loop.is_running():
                        self._spawn_bg_task(self.send_json({"type": "voice_mute_status", "muted": False, "reason": "expired"}))
            except Exception:
                pass
            return False
        return True

    def _capture_speech_fences(self) -> SpeechCaptureFences:
        self._is_voice_muted_now()
        hal = getattr(getattr(self, "hub", None), "hal", None)
        return SpeechCaptureFences(
            mute_generation=getattr(self, "_voice_mute_gen", 0),
            motion_stop_token=_current_chassis_stop_token(hal),
            proposal_id=str(getattr(self, "_presented_proposal_id", "") or "").strip(),
        )

    def _motion_stop_token_is_stale(self, expected_token: int | None) -> bool:
        if expected_token is None:
            return False
        return self.hub.hal.get_chassis_stop_token() != expected_token

    def _voice_route_blocked(self, expected_mute_gen: int | None) -> bool:
        return self._is_voice_muted_now() or (
            expected_mute_gen is not None and getattr(self, "_voice_mute_gen", 0) != expected_mute_gen
        )

    def _commit_text_gate_mute(self, expected_mute_gen: int, admitted_while_muted: bool) -> int | None:
        muted = self._is_voice_muted_now()
        if self._voice_mute_gen != expected_mute_gen or muted != admitted_while_muted:
            return None
        if admitted_while_muted:
            self._set_voice_muted(False)
        return self._voice_mute_gen

    def _is_turn_output_blocked(self, turn: TurnPlayback) -> bool:
        if self._is_turn_stale(turn) or self._is_turn_identity_stale(turn):
            return True
        if turn.proposal_id and not self._proposal_is_current(turn.proposal_id):
            return True
        reminder_dispatch = getattr(turn, "reminder_dispatch", None)
        if reminder_dispatch is not None and not reminder_dispatch.can_deliver():
            return True
        if (not turn.allow_while_muted) and self._is_voice_muted_now():
            return True
        return False

    async def _turn_output_allowed(self, turn: TurnPlayback, *, terminal: bool = False) -> bool:
        def context_stale() -> bool:
            if terminal:
                return (
                    self.current_turn is not turn or turn.cancel_event.is_set() or turn.terminal_sent
                    or self._is_gen_stale(turn.reset_generation, turn.session_reset_gen)
                )
            return self._is_turn_context_stale(turn)

        if context_stale():
            return False
        if not self.is_auth_valid():
            # An unrelated logout invalidates the cache for every cookie. Wait for fresh
            # authority before sending media or prompt data, then recheck the turn.
            active = await self._revalidate_auth()
            if context_stale():
                return False
            if not active:
                self._schedule_auth_close("auth_revoked", revalidate=False)
                return False
        return self.is_auth_valid() if terminal else not self._is_turn_output_blocked(turn)

    async def _send_turn_status(self, turn: TurnPlayback, payload: dict[str, Any]) -> None:
        await self.send_json(payload, expected_turn=turn)

    def _cancel_mute_expiry_task(self) -> asyncio.Task | None:
        tk = getattr(self, "_mute_expiry_task", None)
        if tk is not None and not tk.done():
            tk.cancel()
        self._mute_expiry_task = None
        return tk

    def _set_voice_muted(
        self,
        muted: bool,
        *,
        mode: str = "persistent",
        now_mono: float | None = None,
        ttl_s: float | None = None,
    ) -> None:
        now_m = time.monotonic() if now_mono is None else float(now_mono)
        self._voice_mute_gen = int(getattr(self, "_voice_mute_gen", 0)) + 1
        my_mgen = self._voice_mute_gen
        my_sgen = getattr(self, "session_reset_gen", 0)
        self._cancel_mute_expiry_task()
        if muted:
            eff_ttl = float(ttl_s if ttl_s is not None else TEMP_VOICE_MUTE_TTL_S) if mode == "temporary" else 0.0
            self._voice_muted = True
            self._voice_muted_since_mono = now_m
            self._voice_muted_until_mono = (now_m + eff_ttl) if (mode == "temporary" and eff_ttl > 0.0) else 0.0
            if mode == "temporary" and eff_ttl > 0.0:
                loop = getattr(self, "loop", None)
                if loop is not None and loop.is_running():
                    async def _expire_mute_after() -> None:
                        try:
                            await asyncio.sleep(eff_ttl + 0.02)
                            if (not getattr(self, "closed", False)) and int(getattr(self, "_voice_mute_gen", 0)) == my_mgen and getattr(self, "session_reset_gen", 0) == my_sgen:
                                self._is_voice_muted_now()
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            pass
                    try:
                        self._mute_expiry_task = loop.create_task(_expire_mute_after())
                    except Exception:
                        pass
        else:
            self._voice_muted = False
            self._voice_muted_since_mono = 0.0
            self._voice_muted_until_mono = 0.0

    def _is_turn_identity_stale(self, turn: TurnPlayback) -> bool:
        generation = turn.person_forget_gen
        return generation is not None and self._person_forget_state() != (generation, 0)

    def _cancel_stale_identity_turn(self) -> None:
        turn = self.current_turn
        if not self.closed and turn is not None and self._is_turn_identity_stale(turn):
            self._spawn_bg_task(self.cancel_active_turn("person_forgotten", expected_turn_id=turn.turn_id))

    def _current_emergency_turn(self) -> TurnPlayback | None:
        turn = self.current_turn
        if turn is not None and turn.priority_tag == "P0" and self.is_ai_speaking():
            return turn
        return None

    async def _cancel_active_turn_locked(self, reason: str, *, expected_turn_id: int | None = None) -> bool:
        if reason not in ("client_stop", "session_reset") and self._current_emergency_turn() is not None:
            return False
        turn = self.current_turn
        unplayed_proposal_turn_id = (
            turn.turn_id if reason == "stale_proposal" and turn is not None and turn.proposal_id
            and turn.last_sent_ack > self.last_played_ack else None
        )
        cancelled = await super()._cancel_active_turn_locked(reason, expected_turn_id=expected_turn_id)
        if cancelled and unplayed_proposal_turn_id is not None:
            # Qwen may have finished the transcript before the browser played the full offer.
            for history in (self.history, self.qwen_committed_history):
                history[:] = [entry for entry in history if entry.get("turn_id") != unplayed_proposal_turn_id]
        return cancelled

    async def _stop_conversational_playback(self, target_turn_id: int | None) -> int | None:
        async with self._turn_switch_lock:
            if not self._matches_current_turn(target_turn_id) or self._current_emergency_turn() is not None:
                return None
            if self.is_ai_speaking():
                await self._cancel_active_turn_locked("pure_stop", expected_turn_id=target_turn_id)
            return self._rollback_last_turn_on_stop(target_turn_id=target_turn_id)

    async def _enter_voice_mute(
        self,
        mode: str,
        *,
        target_turn_id: int | None,
        can_commit: Callable[[], bool],
    ) -> int | None:
        async with self._turn_switch_lock:
            if not can_commit():
                return None
            emergency_turn = self._current_emergency_turn()
            if emergency_turn is None and self.is_ai_speaking():
                await self._cancel_active_turn_locked("mute_session", expected_turn_id=target_turn_id)
                if not can_commit():
                    return None
            rolled = 0
            if emergency_turn is None:
                rolled = self._rollback_last_turn_on_stop(window_s=20.0, target_turn_id=target_turn_id)
            self._set_voice_muted(True, mode=mode)

        status: dict[str, Any] = {"type": "voice_mute_status", "muted": True, "mode": mode}
        if emergency_turn is not None:
            status["emergency_turn"] = emergency_turn.turn_id
        await self.send_json(status)
        return rolled

    async def _acknowledge_voice_unmute(
        self,
        text: str,
        *,
        target_turn_id: int | None,
        gen_pair: tuple[int, int],
        mute_gen: int,
        forget_gen: int,
        speaker_snap: dict[str, Any] | None = None,
    ) -> None:
        self.engagement.arm_active_window()
        self.last_gray_reject = None
        await self.send_json({"type": "input_text", "text": text})

        alert = self._current_emergency_turn()
        if alert is not None and target_turn_id is None:
            target_turn_id = alert.turn_id

        async def _speak() -> None:
            while self._current_emergency_turn() is not None:
                if (
                    self._is_gen_stale(*gen_pair) or self._voice_route_blocked(mute_gen)
                    or self._person_forget_state() != (forget_gen, 0) or not self.is_auth_valid()
                    or not self._matches_current_turn(target_turn_id)
                ):
                    return
                await asyncio.sleep(0.1)
            await self._call_start_text_turn(
                "【用户刚解除了静音/免打扰模式，请用极简短亲切的一句话回应表示已在听，例如：好的，我在听。】",
                display_user_text=text, record_user=True, priority_tag="P2", speaker_snap=speaker_snap,
                expected_gen_pair=gen_pair, expected_replace_turn_id=target_turn_id,
                expected_mute_gen=mute_gen, expected_person_forget_gen=forget_gen,
            )

        if alert is not None:
            self._spawn_bg_task(_speak())
        else:
            await _speak()

    def invalidate_person_cache(self, deleted_key: Sequence[str] | str = ()) -> None:
        person_ids = (deleted_key,) if isinstance(deleted_key, str) and deleted_key else tuple(deleted_key)
        if person_ids:
            loop = getattr(self, "loop", None)
            if loop is not None and loop.is_running():
                try:
                    loop.call_soon_threadsafe(self._cancel_stale_identity_turn)
                except RuntimeError:
                    pass
            anon_ids = self.visual_tracker.evict_forgotten_persons(person_ids)
            if self.av_fusion is not None:
                self.av_fusion.evict_forgotten_persons(person_ids, anon_ids)
            pending = self.hub.bb.get_pending_identity_bind(
                session_id=self.session_id, principal_id=self.principal_id,
                caller_role=self.principal_role, session_reset_gen=self.session_reset_gen,
            )
            if pending and pending.get("track_id") in anon_ids:
                self.hub.bb.clear_pending_identity_bind(
                    session_id=self.session_id, principal_id=self.principal_id,
                    expected_bind_id=pending["bind_id"],
                )
        self._last_vis_full = {}
        self._last_vis_mono = 0.0
        self._last_voice_speaker_info = {}
        self._last_voice_speaker_mono = 0.0
        self._scene_identity_card = ""
        self._turn_speaker_snap = None
        self._turn_speaker_snap_mono = 0.0
        self._turn_speaker_snap_forget_gen = None
        self._last_sent_scene_card = ""
        self._last_sent_speaker_ref = ""
        self._last_sent_qwen_sig = ()
        self._qwen_context_dirty = True

    def _commit_visual_fusion_result(
        self,
        vis_full: dict[str, Any],
        *,
        now_mono: float | None = None,
        expected_person_forget_gen: int | None = None,
        observed_speech: bool = True,
    ) -> None:
        forget_gen, pending = self._person_forget_state()
        if pending or (expected_person_forget_gen is not None and forget_gen != expected_person_forget_gen):
            return
        now_m = time.monotonic() if now_mono is None else float(now_mono)
        self._identity_cache_forget_gen = forget_gen
        self._last_vis_full = vis_full
        if bool(vis_full.get("cam_on")) and bool(vis_full.get("people")):
            self._last_vis_mono = now_m
        self._scene_identity_card = str(vis_full.get("scene_card") or "")
        if not observed_speech:
            return
        spk_chk = vis_full.get("active_speaker") or {}
        if spk_chk.get("registered"):
            self._last_voice_speaker_mono = now_m
            self._last_voice_speaker_info = copy.deepcopy(spk_chk)
        else:
            # A fresh, unmatched utterance ends the previous speaker attribution.
            self._last_voice_speaker_mono = 0.0
            self._last_voice_speaker_info = {}

    def _person_forget_state(self) -> tuple[int, int]:
        wg = getattr(getattr(self, "hub", None), "wg", None)
        get_state = getattr(wg, "get_person_forget_state", None)
        return get_state() if get_state is not None else (0, 0)

    def _biometric_write_fence(
        self,
        expected_sgen: int,
        expected_forget_gen: int,
        *,
        authorization_check: Callable[[], bool] | None = None,
    ) -> SessionWriteFence:
        def is_current() -> bool:
            return (
                self.session_reset_gen == expected_sgen
                and (authorization_check is None or authorization_check())
                and self._person_forget_state() == (expected_forget_gen, 0)
            )

        return lambda: self._admit_session_write(is_current)

    def _admit_session_write(self, is_current: Callable[[], bool]) -> Optional[Callable[[], None]]:
        # SQLite already holds the write transaction. Reset captures the ticket without holding this lock across SQL.
        with self._biometric_write_gate:
            if self.closed or self._reset_in_progress or not self.is_auth_valid() or not is_current():
                return None
            ticket = Future()
            self._biometric_writes.add(ticket)

        def release() -> None:
            with self._biometric_write_gate:
                self._biometric_writes.discard(ticket)
            ticket.set_result(None)

        return release

    async def _wait_for_biometric_writes(self, target_sgen: int) -> None:
        pending_writes = getattr(self, "_reset_biometric_writes", {})
        tickets = pending_writes.get(target_sgen, ())
        waits = [asyncio.shield(asyncio.wrap_future(ticket)) for ticket in tickets]
        perception_job = getattr(self, "_perception_reset_job", None)
        if perception_job is not None:
            waits.append(asyncio.shield(perception_job))
        if waits:
            await asyncio.gather(*waits)
        pending_writes.pop(target_sgen, None)

    def _clear_perception_for_reset(self) -> None:
        for component in (getattr(self, "visual_tracker", None), self.av_fusion):
            reset = getattr(component, "reset_session", None)
            if reset is not None:
                try:
                    reset()
                except Exception as exc:
                    log(f"PERCEPTION_RESET_ERR: {redact_secrets(exc)}")

    def begin_session_reset(self) -> tuple[int, list[Any]]:
        """Synchronous Reset barrier: invalidate all in-flight bursts, turns, PCM, caches before runtime reset."""
        # Some offline session fixtures instantiate without __init__.
        gate = getattr(self, "_biometric_write_gate", None)
        if gate is None:
            self._biometric_write_gate = gate = threading.Lock()
            self._biometric_writes = set()
            self._reset_biometric_writes = {}
        with gate:
            self._reset_in_progress = True
            self.session_reset_gen = new_sgen = self.session_reset_gen + 1
            self._reset_biometric_writes[new_sgen] = tuple(self._biometric_writes)
        self._presented_proposal_id = ""
        if hasattr(self, "_proactive_ingress_lock"):
            with self._proactive_ingress_lock:
                self._proactive_ingress.clear()
        if hasattr(self, "_pending_proactive_publications"):
            self._pending_proactive_publications = deque()
            self._proactive_publication_task = None
        self._last_pushed_sig = ""
        session_id = getattr(self, "session_id", "")
        blackboard = getattr(getattr(self, "hub", None), "bb", None)
        if session_id and blackboard is not None:
            blackboard.clear_pending_proposal(session_id=session_id, through_session_reset_gen=new_sgen - 1)
        self._client_media_sgen = 0
        text_queue = getattr(self, "_text_queue", None)
        if text_queue is not None:
            # A worker in a slow await owns only the retired queue.
            self._text_queue = None
            text_worker = getattr(self, "_text_worker_task", None)
            self._text_worker_task = None
            if text_worker is not None:
                text_worker.cancel()
            while True:
                try:
                    item = text_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                text_queue.task_done()
                if item.request_id is not None:
                    self._reset_text_requests.append(item.request_id)
        captured = list({
            *(getattr(self, "_pending_tasks", None) or ()),
            *(getattr(self, "_turn_tasks", None) or ()),
            *(getattr(self, "_vision_tasks", None) or ()),
            *(getattr(self, "_bg_tasks", None) or ()),
        })
        if getattr(self, "pending_task", None) and self.pending_task not in self._reset_captured_tasks:
            self._reset_captured_tasks.append(self.pending_task)
        if hasattr(self, "pre_roll_ts"):
            self.pre_roll_ts.clear()
        if hasattr(self, "_poisoned_conn_gens"):
            self._poisoned_conn_gens.clear()
        try:
            self.hub.bb.clear_pending_identity_bind(session_id=self.session_id, principal_id=self.principal_id)
        except Exception:
            pass
        t = getattr(self, "current_turn", None)
        if t is not None:
            t.cancel_event.set()
            t.generating = False
        old_q = getattr(self, "active_turn_queue", None)
        self.active_turn_queue = None
        if old_q is not None:
            old_q.put_nowait({"type": "_turn_cancelled"})
        self.qwen_cancel_requested = True
        if getattr(self, "pending_task", None) and not self.pending_task.done():
            self.pending_task.cancel()
        for cname in ("_pending_tasks", "_turn_tasks", "_vision_tasks", "_bg_tasks"):
            coll = getattr(self, cname, None) or ()
            for tk in list(coll):
                if not tk.done():
                    tk.cancel()
        self._release_due_reminders()
        for bname in (
            "pcm_leftover", "pre_roll", "history", "qwen_committed_history",
            "_arbiter_heap", "_buffered_camera_playback",
        ):
            buf = getattr(self, bname, None)
            if buf is not None and hasattr(buf, "clear"):
                buf.clear()
        self._reset_pvad_state()
        if hasattr(self, "speech_frames"):
            self._reset_speech_burst()
        self.rejected_until_silence = False
        self.silence_since_reject_ms = 0
        self._stop_only_capture = None
        self._stop_only_quiet_ms = 0
        self._stop_only_next = None
        if getattr(self, "engagement", None) is not None:
            self.engagement.reset()
        self._set_voice_muted(False)
        self.playout_end_mono = 0.0
        self.last_turn_end_mono = None
        self.last_gray_reject = None
        self._last_rolled_back_turn_id = 0
        self._last_completed_turn_id = 0
        self._last_cancelled_turn_id = 0
        self._last_vis_full = {}
        self._last_vis_mono = 0.0
        self._last_voice_speaker_info = {}
        self._last_voice_speaker_mono = 0.0
        self._scene_identity_card = ""
        self._turn_speaker_snap = None
        self._turn_speaker_snap_mono = 0.0
        self._turn_speaker_snap_forget_gen = None
        self._last_sent_scene_card = ""
        self._last_sent_speaker_ref = ""
        self._last_sent_qwen_sig = ()
        self._qwen_has_visual = None
        self._qwen_context_dirty = True
        loop = getattr(self, "loop", None)
        if loop is not None and loop.is_running():
            # A tracker worker may hold its lock while querying SQLite. Keep that wait off the loop.
            prior_job = getattr(self, "_perception_reset_job", None)
            if prior_job is None or prior_job.done():
                self._perception_reset_job = loop.run_in_executor(
                    getattr(getattr(self, "engine", None), "cpu_exec", None), self._clear_perception_for_reset,
                )
        else:
            self._clear_perception_for_reset()
        self._reset_captured_tasks = captured
        _op_t = getattr(self, "_reset_op_tasks", None)
        if _op_t is None:
            _op_t = {}
            self._reset_op_tasks = _op_t
        _op_t[new_sgen] = captured
        return new_sgen, captured

    async def finish_session_reset(
        self,
        r_gen: int,
        st_ver: int,
        *,
        reset_op_id: str = "",
        expected_sgen: Optional[int] = None,
        captured_tasks: Optional[list[Any]] = None,
        reset_error: str = "",
        publish_ack: bool = True,
    ) -> str:
        target_sgen = int(expected_sgen if expected_sgen is not None else self.session_reset_gen)
        cleanup_error = ""
        _op_m = getattr(self, "_reset_op_tasks", None)
        _pop_t = _op_m.pop(target_sgen, None) if isinstance(_op_m, dict) else None
        wait_tasks = list(captured_tasks if captured_tasks is not None else (_pop_t or getattr(self, "_reset_captured_tasks", ()) or ()))
        if self.session_reset_gen == target_sgen:
            self._reset_captured_tasks = []
        try:
            await self._wait_for_biometric_writes(target_sgen)
            if wait_tasks:
                try:
                    await asyncio.wait_for(asyncio.gather(*wait_tasks, return_exceptions=True), timeout=2.0)
                except asyncio.TimeoutError:
                    cleanup_error = "session_reset_cleanup_failed"
            cur_t = getattr(self, "current_turn", None)
            if cur_t is not None and int(getattr(cur_t, "session_reset_gen", target_sgen)) < target_sgen:
                await self.cancel_active_turn("session_reset", expected_turn_id=cur_t.turn_id)
        except Exception as exc:
            cleanup_error = "session_reset_cleanup_failed"
            log(f"SESSION_RESET_DRAIN_ERR: {redact_secrets(exc)}")
        finally:
            if self.session_reset_gen == target_sgen:
                try:
                    await self.close_upstream()
                except Exception as exc:
                    cleanup_error = "session_reset_cleanup_failed"
                    log(f"SESSION_RESET_CLOSE_ERR: {redact_secrets(exc)}")
                finally:
                    if self.session_reset_gen == target_sgen:
                        self._reset_in_progress = False
        if publish_ack:
            await _publish_session_reset(self, r_gen, st_ver, target_sgen, reset_op_id, reset_error or cleanup_error)
        return cleanup_error

    async def _reject_undispatched_text(self, request_id: int | None, error: str) -> None:
        if request_id is not None:
            await self.send_json({
                "type": "error", "error": error, "request_id": request_id,
                "session_reset_gen": self.session_reset_gen,
            })

    def _augment_ws_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        if isinstance(payload, dict):
            out = dict(payload)
            out.setdefault("reset_generation", self.hub.bb.get_reset_generation())
            out.setdefault("instance_id", self.hub.instance_id)
            return out
        return payload

    async def send_json(
        self,
        payload: dict[str, Any],
        *,
        expected_vision_epoch: tuple[int, int, int] | None = None,
        expected_camera_gen: int | None = None,
        expected_session_epoch: tuple[int, int] | None = None,
        expected_live_observation: tuple[float, int, float] | None = None,
        expected_turn: TurnPlayback | None = None,
        can_publish: Callable[[], bool] | None = None,
    ) -> bool:
        aug = self._augment_ws_payload(payload)
        p_type = str(aug.get("type") or "") if isinstance(aug, dict) else ""
        terminal = expected_turn is not None and p_type in ("turn_end", "error") and bool(aug.get("terminal"))
        is_protected = (
            expected_session_epoch is not None
            or p_type not in ("error", "reset_ack")
            or (p_type == "error" and "request_id" in aug)
        )
        refresh_authority = p_type in ("ready", "cancel") or (
            p_type in ("input_text", "error") and (expected_session_epoch is not None or "request_id" in aug)
        )
        if self.closed or self.ws.closed:
            return False
        if expected_turn is None and is_protected and not refresh_authority and not self.is_auth_valid():
            self._schedule_auth_close("auth_revoked")
            return False
        async with self.ws_send_lock:
            if self.closed or self.ws.closed:
                return False

            async def _publish_current() -> bool:
                if expected_turn is not None:
                    if not await self._turn_output_allowed(expected_turn, terminal=terminal):
                        return False
                elif is_protected and not self.is_auth_valid():
                    # Another login can invalidate the snapshot before this one-time frame is sent.
                    if not refresh_authority or not await self._revalidate_auth():
                        self._schedule_auth_close("auth_revoked")
                        return False
                if self.closed or self.ws.closed:
                    return False
                if p_type == "reset_ack" and aug.get("session_reset_gen") != self.session_reset_gen:
                    return False
                if (
                    p_type == "state" and aug.get("state") == "thinking" and aug.get("priority") != "P0"
                    and self._current_emergency_turn() is not None
                ):
                    return False
                if expected_session_epoch is not None and self._session_dispatch_stale(*expected_session_epoch):
                    return False
                if can_publish is not None and not can_publish():
                    return False
                if not self._camera_generation_is_current(expected_camera_gen):
                    return False
                if expected_vision_epoch is not None:
                    runtime_gen, session_gen, forget_gen = expected_vision_epoch
                    if (
                        self._reset_in_progress
                        or (p_type == "vision_status" and not self.video_enabled)
                        or self._is_gen_stale(runtime_gen, session_gen)
                        or self._person_forget_state() != (forget_gen, 0)
                    ):
                        return False
                if expected_live_observation is not None and not self.visual_tracker.live_observation_is_current(
                    expected_live_observation, latest_only=True,
                ):
                    return False
                frame = aug
                if terminal and p_type == "error" and self._is_turn_output_blocked(expected_turn):
                    # A retired evidence source must not prevent completing the browser's turn.
                    frame = self._augment_ws_payload({
                        "type": "turn_end", "turn": expected_turn.turn_id, "terminal": True,
                        "reset_generation": expected_turn.reset_generation,
                    })
                if expected_turn is not None and not self.is_auth_valid():
                    return False
                await self.ws.send_json(frame)
                if terminal:
                    expected_turn.terminal_sent = True
                return True

            try:
                return await asyncio.wait_for(_publish_current(), timeout=3.0)
            except Exception:
                try:
                    await asyncio.wait_for(self.ws.close(), timeout=0.5)
                except Exception:
                    pass
                return False

    def _after_vad_non_speech(self, frame_f32: np.ndarray) -> None:
        if self.in_speech or self.active_run_frames > 0 or self.is_ai_speaking():
            return
        self._ambient_pcm_counter += 1
        if (self._ambient_pcm_counter % 5 == 0) and len(frame_f32) >= 160:
            try:
                rms_val = float(np.sqrt(np.mean(frame_f32 * frame_f32)))
                if rms_val > 1e-7:
                    self.noise_floor.update_ambient(20.0 * math.log10(rms_val))
            except Exception:
                pass

    async def feed_pcm_bytes(self, pcm_bytes: bytes) -> None:
        if self.closed or getattr(self, "_reset_in_progress", False) or not pcm_bytes:
            return
        await super().feed_pcm_bytes(pcm_bytes)

    def _capture_camera_generation(self) -> int | None:
        return self.visual_tracker.get_generation() if self.video_enabled else None

    def _camera_generation_is_current(self, expected: int | None) -> bool:
        return expected is None or self._capture_camera_generation() == expected

    def _install_turn(self, turn: TurnPlayback) -> None:
        previous = self.current_turn
        if (
            previous is not None and previous.camera_generation is not None
            and previous.last_sent_ack > self.last_played_ack
            and not self._is_turn_context_stale(previous)
        ):
            # A new turn can start before the browser finishes the previous camera answer.
            self._buffered_camera_playback.append(_BufferedCameraPlayback(
                previous.turn_id, (previous.reset_generation, previous.session_reset_gen), previous.last_sent_ack,
            ))
        super()._install_turn(turn)

    def _retire_video_source(self, *, permanent: bool = True) -> None:
        # Order source retirement with admission of visual evidence to biometric writes.
        gate = getattr(self, "_biometric_write_gate", None)
        with gate if gate is not None else nullcontext():
            if permanent:
                self._video_source_available = False
            if not self.video_enabled:
                return
            self.video_enabled = False
            self.visual_tracker.retire_live_frames()
        for task in tuple(self._vision_tasks):
            task.cancel()
        self.invalidate_person_cache()
        pending = tuple(self._buffered_camera_playback)
        self._buffered_camera_playback.clear()
        turn = self.current_turn
        current = turn if turn is not None and turn.camera_generation is not None else None
        if current is not None or pending:
            self._spawn_bg_task(self._settle_retired_camera_playback(current, pending))

    async def _send_camera_playback_cancel(
        self, turn_id: int, generations: tuple[int, int], *, pending_ack: int | None = None,
    ) -> None:
        await self.send_json({
            "type": "cancel", "reason": "camera_source_lost", "source": "model",
            "turn": turn_id, "terminal": True, "reset_generation": generations[0],
            "session_reset_gen": generations[1],
        }, expected_session_epoch=generations, can_publish=(
            None if pending_ack is None else lambda: self.last_played_ack < pending_ack
        ))

    async def _send_cancelled_turn(self, turn: TurnPlayback, reason: str) -> None:
        if reason == "camera_source_lost":
            await self._send_camera_playback_cancel(turn.turn_id, (turn.reset_generation, turn.session_reset_gen))
        else:
            # These cancellations clear the browser's entire playback queue.
            self._buffered_camera_playback.clear()
            await super()._send_cancelled_turn(turn, reason)

    async def _settle_retired_camera_playback(
        self, current: TurnPlayback | None, pending: tuple[_BufferedCameraPlayback, ...],
    ) -> None:
        if current is not None:
            await self._settle_retired_turn(current, "camera_source_lost")
        for item in pending:
            if item.last_ack > self.last_played_ack:
                await self._send_camera_playback_cancel(item.turn_id, item.generations, pending_ack=item.last_ack)

    async def _settle_retired_turn(self, turn: TurnPlayback, reason: str) -> None:
        if await self.cancel_active_turn(reason, expected_turn_id=turn.turn_id):
            return
        if reason == "camera_source_lost" and self.current_turn is not turn:
            if not turn.cancel_event.is_set() and turn.last_sent_ack > self.last_played_ack:
                await self._send_camera_playback_cancel(
                    turn.turn_id, (turn.reset_generation, turn.session_reset_gen), pending_ack=turn.last_sent_ack,
                )
            return
        await self._send_turn_status(turn, {
            "type": "turn_end", "turn": turn.turn_id, "terminal": True, "reset_generation": turn.reset_generation,
        })

    def _resume_video_source(self) -> None:
        if self._video_source_available:
            self.video_enabled = True

    def _admit_media_generation(self, generation: Any) -> bool:
        if self.closed or self._reset_in_progress or _runtime_unavailable(self.hub):
            return False
        if generation is None:
            return self._client_media_sgen == self.session_reset_gen
        if type(generation) is not int or generation != self.session_reset_gen:
            return False
        self._client_media_sgen = generation
        return True

    def _speech_visual_summary(
        self,
        wav_f32: np.ndarray,
        *,
        hf_ratio: float,
        eff_rms_dbfs: float,
        snr_db: float,
        speech_start_mono: float | None,
        speech_end_mono: float | None,
        pcm_start_mono: float | None,
        is_prefix_probe: bool = False,
        use_camera: bool = True,
    ) -> dict[str, Any]:
        use_camera = use_camera and self.video_enabled
        if use_camera:
            vis_full = self.visual_tracker.get_summary(
                start_mono=speech_start_mono,
                end_mono=speech_end_mono,
                caller_role=self.principal_role,
                caller_principal_id=self.principal_id,
                include_lip_timeline=not is_prefix_probe,
            )
        else:
            vis_full = {
                "cam_on": False, "scene": "未知", "pose": "未知", "lip": "未知",
                "vis_tier": "LOW", "vis_degraded": "cam_off", "face_px": 0.0,
                "yaw": None, "yaw_deg": None, "max_abs_yaw": None, "lip_act": 0.0,
                "n_recent": 0, "reason": "cam_off", "all_static": False,
                "mutual_chat": False, "gaze_shift_to_robot": False,
                "active_speaker": None, "people": [], "scene_card": "",
            }

        if is_prefix_probe:
            return vis_full
        return self.av_fusion.fuse_utterance(
            pcm_f32=wav_f32,
            vis_summary=vis_full,
            hf_ratio=hf_ratio,
            eff_rms_dbfs=eff_rms_dbfs,
            snr_db=snr_db,
            speech_start_mono=speech_start_mono,
            pcm_start_mono=speech_start_mono if pcm_start_mono is None else pcm_start_mono,
            lip_timeline=vis_full.get("_lip_timeline", []) if use_camera else None,
            apply_writes=False,
            caller_role=self.principal_role,
            caller_principal_id=self.principal_id,
        )

    def _acoustic_vision_check(
        self,
        wav_f32: np.ndarray,
        text: str,
        tags: list[str],
        ai_speaking: bool,
        speech_start_mono: float | None = None,
        speech_end_mono: float | None = None,
        is_prefix_probe: bool = False,
        pcm_start_mono: float | None = None,
        use_camera: bool = True,
    ) -> tuple[bool, str, dict[str, Any]]:
        ac = compute_acoustic_features(wav_f32)
        dur_s = len(wav_f32) / IN_RATE
        eff_active_rms = g5.compensate_aec_loudness(ac["active_rms_dbfs"], ai_speaking)
        assert eff_active_rms is not None
        nf_db = self.noise_floor.get_floor_dbfs()
        vis_full = self._speech_visual_summary(
            wav_f32,
            hf_ratio=ac["hf_ratio"],
            eff_rms_dbfs=eff_active_rms,
            snr_db=round(eff_active_rms - nf_db, 2),
            speech_start_mono=speech_start_mono,
            speech_end_mono=speech_end_mono,
            pcm_start_mono=pcm_start_mono,
            is_prefix_probe=is_prefix_probe,
            use_camera=use_camera,
        )
        vis_pub = strip_private_summary_fields(vis_full)

        eng_state = self.engagement.current_state()
        passed, l1_reason, snr_db = evaluate_l1_acoustic_gate(
            active_rms_dbfs=ac["active_rms_dbfs"],
            eff_active_rms_dbfs=eff_active_rms,
            noise_floor_dbfs=nf_db,
            text=text,
            tags=tags,
            vis_summary=vis_pub,
            engage_state=eng_state,
            vision_veto_enabled=VISION_GATE_VETO,
        )
        meta: dict[str, Any] = {
            **ac,
            "eff_active_rms_dbfs": eff_active_rms,
            "noise_floor_dbfs": nf_db,
            "snr_db": snr_db,
            "engage_state": eng_state,
            "dur_s": round(dur_s, 3),
            "tags": tags,
            "vision": vis_pub,
            "_vis_full": vis_full,
            "_pending_fusion_writes": list(vis_full.get("_pending_fusion_writes") or []) if isinstance(vis_full, dict) else [],
            "silent_lip_shadow": bool(vis_pub.get("all_static") and vis_pub.get("vis_tier") == "HIGH"),
        }
        return passed, l1_reason, meta

    async def _commit_deferred_fusion_writes(
        self,
        pending_writes: Sequence[Any],
        *,
        snap_bb_gen: int,
        snap_sess_gen: int,
        snap_forget_gen: int,
        expected_camera_gen: int | None = None,
    ) -> int:
        if self.av_fusion is None or not pending_writes:
            return 0
        mem_rgen = self.hub.wg.get_reset_epoch_generation_fast() if hasattr(self.hub.wg, "get_reset_epoch_generation_fast") else None
        def camera_is_current() -> bool:
            return self._camera_generation_is_current(expected_camera_gen)

        if self._is_gen_stale(snap_bb_gen, snap_sess_gen) or not camera_is_current():
            return 0
        return await self.loop.run_in_executor(
            self.engine.cpu_exec,
            lambda: self.av_fusion.commit_fusion_writes(
                pending_writes,
                caller_role=self.principal_role,
                caller_principal_id=self.principal_id,
                expected_mem_reset_gen=mem_rgen,
                stale_check=lambda: (
                    self._is_gen_stale(snap_bb_gen, snap_sess_gen)
                    or self._person_forget_state() != (snap_forget_gen, 0)
                    or not camera_is_current()
                ),
                session_write_fence=self._biometric_write_fence(
                    snap_sess_gen, snap_forget_gen, authorization_check=camera_is_current,
                ),
            ),
        )

    def _spawn_bg_task(self, coro: Any) -> asyncio.Future:
        tk = asyncio.ensure_future(coro)
        self._bg_tasks.add(tk)
        tk.add_done_callback(self._bg_tasks.discard)
        return tk

    def _append_user_history(self, text: str, *, turn_id: int | None = None) -> None:
        self._append_history_entry("user", text, turn_id=turn_id)

    def _get_fresh_gate_history(self, now_mono: float | None = None) -> list[dict[str, Any]]:
        """Return recent turns for 5-State Gate with 120s idle decay & 300s item expiry."""
        if not self.history:
            return []
        now = time.monotonic() if now_mono is None else float(now_mono)
        ts_vals = [
            float(item["ts_mono"])
            for item in self.history
            if isinstance(item, dict) and item.get("ts_mono") is not None
        ]
        if ts_vals and (now - max(ts_vals)) > GATE_HISTORY_IDLE_TTL_S:
            return []
        fresh: list[dict[str, Any]] = []
        for item in self.history[-12:]:
            if not isinstance(item, dict):
                continue
            ts_m = item.get("ts_mono")
            if ts_m is not None and (now - float(ts_m)) > GATE_HISTORY_MAX_AGE_S:
                continue
            fresh.append(item)
        return fresh[-6:]

    def _can_silent_stop(self) -> bool:
        return can_silent_pure_stop(
            True,
            hw_snap=self.hub.hw_bb.snapshot(),
            has_active_tasks=self.hub.orch.has_active_tasks(),
            has_active_leases=self.hub.orch.cleanup.has_active_leases(),
            has_awaiting_resume_confirm=self.hub.bb.has_awaiting_resume_confirm(),
            has_pending_proposal=(self.hub.bb.get_pending_proposal() is not None),
        )

    async def _can_silent_stop_without_blocking(self) -> bool:
        return await self.loop.run_in_executor(self.engine.cpu_exec, self._can_silent_stop)

    async def _can_stop_conversation(self, text: str, mute_kind: str | None, *, pure_stop: bool = False) -> bool:
        if mute_kind is not None and classify_mute_session_command(text, explicit_only=True) is not None:
            return True
        return (mute_kind is not None or pure_stop) and await self._can_silent_stop_without_blocking()

    def _rollback_last_turn_on_stop(
        self,
        window_s: float = 20.0,
        now_mono: float | None = None,
        *,
        target_turn_id: int | None = None,
    ) -> int:
        """Idempotently roll back the targeted (or just-cancelled/tail) turn by turn_id and dirty-reconnect Qwen."""
        now = time.monotonic() if now_mono is None else float(now_mono)

        def _is_recent(item: Any) -> bool:
            if not isinstance(item, dict):
                return False
            ts_m = item.get("ts_mono")
            return ts_m is not None and (now - float(ts_m)) <= window_s

        eff_tid = int(target_turn_id or 0)
        if eff_tid <= 0:
            cand_tids = [
                int(getattr(self, "_last_cancelled_turn_id", 0) or 0),
                int(getattr(self, "_last_completed_turn_id", 0) or 0),
                int(self.current_turn.turn_id) if (self.current_turn is not None and self.current_turn.turn_id > 0) else 0,
            ]
            if self.history and isinstance(self.history[-1], dict) and self.history[-1].get("turn_id") and _is_recent(self.history[-1]):
                cand_tids.append(int(self.history[-1]["turn_id"]))
            eff_tid = max([tid for tid in cand_tids if tid > 0], default=0)

        popped = 0
        if eff_tid > 0 and eff_tid == self._last_rolled_back_turn_id:
            self.playout_end_mono = 0.0
            self.last_turn_end_mono = None
            self.last_gray_reject = None
            self.engagement.force_passive()
            return 0

        if eff_tid > 0:
            tid_items = [x for x in self.history if isinstance(x, dict) and x.get("turn_id") == eff_tid]
            q_tid_items = [x for x in self.qwen_committed_history if isinstance(x, dict) and x.get("turn_id") == eff_tid]
            if tid_items or q_tid_items:
                cur_generating = bool(
                    self.current_turn is not None
                    and self.current_turn.turn_id == eff_tid
                    and getattr(self.current_turn, "generating", False)
                )
                tid_recent = any(_is_recent(x) for x in tid_items) or any(_is_recent(x) for x in q_tid_items) or cur_generating
                if tid_recent:
                    new_hist: list[dict[str, Any]] = []
                    for x in self.history:
                        if isinstance(x, dict) and x.get("turn_id") == eff_tid:
                            popped += 1
                        else:
                            new_hist.append(x)
                    self.history = new_hist
                    q_before = len(self.qwen_committed_history)
                    self.qwen_committed_history = [
                        x for x in self.qwen_committed_history
                        if not (isinstance(x, dict) and x.get("turn_id") == eff_tid)
                    ]
                    q_removed = q_before - len(self.qwen_committed_history)
                    self._last_rolled_back_turn_id = eff_tid
                    if popped > 0 or q_removed > 0 or self._last_cancelled_turn_id == eff_tid:
                        self._qwen_context_dirty = True
                if target_turn_id is None or self.current_turn is None or self.current_turn.turn_id == eff_tid:
                    self.playout_end_mono = 0.0
                    self.last_turn_end_mono = None
                self.last_gray_reject = None
                self.engagement.force_passive()
                return popped
            # Zero items matched eff_tid: only clean untagged (turn_id is None) tail items if present; never pop a different turn_id!
            tail_h = self.history[-1] if self.history else None
            if isinstance(tail_h, dict) and tail_h.get("turn_id") is not None:
                self._last_rolled_back_turn_id = eff_tid
                if target_turn_id is None or self.current_turn is None or self.current_turn.turn_id == eff_tid:
                    self.playout_end_mono = 0.0
                    self.last_turn_end_mono = None
                self.last_gray_reject = None
                self.engagement.force_passive()
                return 0
            self._last_rolled_back_turn_id = eff_tid

        if self.history and self.history[-1].get("role") == "assistant" and self.history[-1].get("turn_id") is None and _is_recent(self.history[-1]):
            self.history.pop()
            popped += 1
            if self.history and self.history[-1].get("role") == "user" and self.history[-1].get("turn_id") is None and _is_recent(self.history[-1]):
                self.history.pop()
                popped += 1
        elif self.history and self.history[-1].get("role") == "user" and self.history[-1].get("turn_id") is None and _is_recent(self.history[-1]):
            self.history.pop()
            popped += 1

        q_removed = 0
        if (
            self.qwen_committed_history
            and self.qwen_committed_history[-1].get("role") == "assistant"
            and self.qwen_committed_history[-1].get("turn_id") is None
            and _is_recent(self.qwen_committed_history[-1])
        ):
            self.qwen_committed_history.pop()
            q_removed += 1
            if (
                self.qwen_committed_history
                and self.qwen_committed_history[-1].get("role") == "user"
                and self.qwen_committed_history[-1].get("turn_id") is None
                and _is_recent(self.qwen_committed_history[-1])
            ):
                self.qwen_committed_history.pop()
                q_removed += 1
        elif (
            self.qwen_committed_history
            and self.qwen_committed_history[-1].get("role") == "user"
            and self.qwen_committed_history[-1].get("turn_id") is None
            and _is_recent(self.qwen_committed_history[-1])
        ):
            self.qwen_committed_history.pop()
            q_removed += 1

        if popped > 0 or q_removed > 0:
            self._qwen_context_dirty = True
        self.playout_end_mono = 0.0
        self.last_turn_end_mono = None
        self.last_gray_reject = None
        self.engagement.force_passive()
        return popped

    def start_background_loops(self) -> None:
        self._arbiter_task = asyncio.create_task(self._arbiter_loop())
        self._state_push_task = asyncio.create_task(self._state_push_loop())
        self.hub.async_proactive.wake()

    async def stop_background_loops(self) -> None:
        self._release_due_reminders()
        for tk in (self._arbiter_task, self._state_push_task):
            if tk and not tk.done():
                tk.cancel()
        tasks = [tk for tk in (self._arbiter_task, self._state_push_task) if tk]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _get_valid_speaker_snapshot(
        self,
        *,
        now_mono: Optional[float] = None,
        vis_override: Optional[dict[str, Any]] = None,
        allow_tracker_read: bool = False,
        observed_speech: bool = False,
    ) -> dict[str, Any]:
        """Unified SSOT speaker & presence reader enforcing strict 60s TTL across C, K, Proactive & text_utterance."""
        now_m = time.monotonic() if now_mono is None else float(now_mono)
        camera_generation = self._capture_camera_generation()
        cam_on = camera_generation is not None
        forget_gen, forget_pending = self._person_forget_state()
        cache_gen = getattr(self, "_identity_cache_forget_gen", None)
        cache_current = not forget_pending and (cache_gen is None or cache_gen == forget_gen)
        vis_fresh = (
            cache_current and self._last_vis_mono > 0.0
            and (now_m - self._last_vis_mono) <= self.SPEAKER_IDENTITY_TTL_S
        )
        voice_fresh = (
            cache_current and self._last_voice_speaker_mono > 0.0
            and (now_m - self._last_voice_speaker_mono) <= self.SPEAKER_IDENTITY_TTL_S
        )
        vis: dict[str, Any] = {}
        has_live_override = vis_override is not None
        if vis_override is not None:
            vis = vis_override
        elif cam_on and allow_tracker_read:
            try:
                vis = self.visual_tracker.get_summary()
            except Exception:
                vis = {}
        elif cam_on and vis_fresh and self._last_vis_full and bool(self._last_vis_full.get("cam_on")):
            vis = self._last_vis_full

        visible_camera = cam_on and bool(vis.get("cam_on"))
        people = list(vis.get("people") or []) if visible_camera else []
        visual_present: list[str] = []
        registered_present: list[str] = []
        for p in people:
            if not p.get("registered"):
                continue
            nm = str(p.get("person_id") or p.get("display_name") or "").strip()
            if nm and nm not in visual_present and not nm.startswith("陌生人") and not nm.startswith("anon_"):
                visual_present.append(nm)
                registered_present.append(nm)

        if (not has_live_override) and (not voice_fresh) and (not vis_fresh or not cam_on):
            if getattr(self, '_last_vis_full', None) or self._scene_identity_card or getattr(self, '_last_voice_speaker_info', None):
                self._last_vis_full = {}
                self._last_vis_mono = 0.0
                self._last_voice_speaker_info = {}
                self._last_voice_speaker_mono = 0.0
                self._scene_identity_card = ""

        cand_spk = vis.get("active_speaker") or {}
        if not cam_on and not voice_fresh and not cand_spk.get("registered"):
            return {
                "cam_on": False,
                "people": [],
                "visual_present": [],
                "registered_present": [],
                "visible_people_count": 0,
                "speaker_ref": "",
                "mutual_chat": False,
                "scene_card": "",
                "vis": {"cam_on": False, "scene": "未知", "pose": "未知", "lip": "未知", "people": []},
            }

        spk: dict[str, Any] = {}
        # Prefer explicit current-turn fused active_speaker over raw tracker list!
        anon_active = bool(cand_spk and not cand_spk.get("registered"))
        if cand_spk.get("registered") and (people or voice_fresh or vis_fresh or has_live_override):
            spk = cand_spk
        if not observed_speech and not spk and not anon_active and voice_fresh:
            last_spk = getattr(self, "_last_voice_speaker_info", None) or ((getattr(self, "_last_vis_full", None) or {}).get("active_speaker") or {})
            if last_spk.get("registered"):
                spk = last_spk

        if cam_on and (not people) and (not voice_fresh) and (not spk):
            self._last_vis_full = {}
            self._last_vis_mono = 0.0
            self._scene_identity_card = ""

        spk_raw = str(spk.get("person_id") or spk.get("display_name") or "").strip()
        spk_ref = "" if (not spk.get("registered") or not spk_raw or spk_raw.startswith("陌生人") or spk_raw.startswith("anon_")) else spk_raw
        if spk_ref and spk_ref not in registered_present:
            registered_present.insert(0, spk_ref)

        scene_card = ""
        if spk_ref or (cam_on and people):
            fallback_scene = ""
            if cache_current and (not has_live_override or people):
                fallback_scene = (self._last_vis_full or {}).get("scene_card") or self._scene_identity_card
            scene_card = str(vis.get("scene_card") or fallback_scene or "")

        if visible_camera and people:
            eff_vis = vis
        else:
            eff_vis = {
                "cam_on": visible_camera,
                "scene": vis.get("scene", "未知") if visible_camera else "未知",
                "pose": "未知", "lip": "未知", "people": [],
            }
            if spk_ref:
                eff_vis.update({
                    "scene": vis.get("scene", "未知"), "pose": vis.get("pose", "未知"),
                    "lip": vis.get("lip", "未知"), "active_speaker": spk,
                })
        return {
            "cam_on": visible_camera,
            "_camera_generation": camera_generation if visible_camera else None,
            "people": people,
            "visual_present": visual_present,
            "registered_present": registered_present,
            "visible_people_count": len(people),
            "speaker_ref": spk_ref,
            "mutual_chat": bool(vis.get("mutual_chat", False)) if (cam_on and people) else False,
            "scene_card": scene_card,
            "observed_speech": observed_speech,
            "obs_mono": now_m if observed_speech else (self._last_vis_mono or self._last_voice_speaker_mono or now_m),
            "vis": eff_vis,
        }

    def _current_speaker_and_present(self, *, now_mono: Optional[float] = None) -> tuple[str, list[str], bool]:
        snap = self._get_valid_speaker_snapshot(now_mono=now_mono, allow_tracker_read=False)
        return snap["speaker_ref"], list(snap["registered_present"]), bool(snap["mutual_chat"])

    async def _select_typed_view_keyframe(self, summary: dict[str, Any]) -> list[str]:
        return await self.loop.run_in_executor(
            self.engine.vision_exec,
            lambda: self.visual_tracker.select_keyframes(
                max_kf=1, annotate_som=True, summary=summary, live_only=True,
                max_width=KEYFRAME_MAX_WIDTH, jpeg_quality=KEYFRAME_JPEG_QUALITY,
            ),
        )

    def _live_vision_presence(self, *, now_mono: Optional[float] = None) -> Optional[dict[str, Any]]:
        """Pull live 6-FPS visual presence + TTL-bounded 60s off-camera voiceprint speaker + compact SoM keyframe."""
        runtime_gen, session_gen = self._current_gen_pair()
        forget_gen = self._person_forget_state()[0]
        vis: Optional[dict[str, Any]] = None

        def observation_is_current() -> bool:
            return (
                not _runtime_unavailable(self.hub)
                and not self._session_dispatch_stale(runtime_gen, session_gen)
                and self._person_forget_state() == (forget_gen, 0)
                and (
                    vis is None or "_live_observation" not in vis
                    or self.visual_tracker.live_observation_is_current(vis["_live_observation"])
                )
            )

        if not observation_is_current():
            return None
        latest_kf = ""
        cam_on = bool(self.video_enabled)
        if cam_on:
            try:
                vis = self.visual_tracker.get_summary()
                if vis.get("cam_on", True):
                    kfs = self.visual_tracker.select_keyframes(
                        max_kf=1,
                        annotate_som=True,
                        summary=vis,
                        max_width=KEYFRAME_MAX_WIDTH,
                        jpeg_quality=KEYFRAME_JPEG_QUALITY,
                    )
                    if kfs:
                        latest_kf = kfs[-1]
            except Exception:
                vis = {}
        snap = self._get_valid_speaker_snapshot(now_mono=now_mono, vis_override=vis, allow_tracker_read=False)
        if not observation_is_current():
            return None
        return {
            "session_reset_gen": session_gen,
            "observation_is_current": observation_is_current,
            "cam_on": snap["cam_on"],
            "registered_present": snap["registered_present"],
            "visual_present": snap["visual_present"],
            "visible_people_count": snap["visible_people_count"],
            "speaker_ref": snap["speaker_ref"],
            "mutual_chat": snap["mutual_chat"],
            "latest_keyframe": latest_kf,
        }

    def _build_initial_qwen_instructions(self, has_visual: bool) -> str:
        return self._build_qwen_instructions(has_visual, speaker_snap=_QWEN_NO_SPEAKER_CONTEXT)

    def _check_qwen_turn_context(self, turn: TurnPlayback) -> None:
        super()._check_qwen_turn_context(turn)
        forget_gen = turn.person_forget_gen
        if forget_gen is not None and self._person_forget_state() != (forget_gen, 0):
            raise QwenTurnStale("Qwen turn speaker context expired")

    def _build_qwen_instructions(self, has_visual: bool, *, speaker_snap: dict[str, Any] | None = None) -> str:
        hw_hdr = self.hub.hw_bb.format_compact_header()
        cap_txt = self.hub.capability_summary_text()
        tsnap = getattr(self, "_turn_speaker_snap", None)
        tsnap_mono = float(getattr(self, "_turn_speaker_snap_mono", 0.0) or 0.0)
        if tsnap is not None and (
            self._person_forget_state() != (self._turn_speaker_snap_forget_gen, 0)
            or (tsnap_mono > 0.0 and time.monotonic() - tsnap_mono > self.SPEAKER_IDENTITY_TTL_S)
        ):
            tsnap = None
        snap = speaker_snap if speaker_snap is not None else (
            tsnap
            if tsnap is not None
            else self._get_valid_speaker_snapshot(allow_tracker_read=False)
        )
        if snap is speaker_snap and isinstance(speaker_snap, dict):
            obs_m_snap = float(speaker_snap.get("obs_mono") or 0.0)
            if obs_m_snap > 0.0 and (time.monotonic() - obs_m_snap) > self.SPEAKER_IDENTITY_TTL_S:
                snap = self._get_valid_speaker_snapshot(allow_tracker_read=False)
        spk_ref = snap["speaker_ref"]
        present = snap["registered_present"]
        scene_card = snap["scene_card"]
        mem_gen = self.hub.wg.get_memory_generation()
        mem_block = ""
        if speaker_snap is not _QWEN_NO_SPEAKER_CONTEXT:
            wc = self.hub.wg.build_working_card(
                speaker_person_id=spk_ref,
                present_person_ids=present,
                include_episodes=True,
                max_chars=700,
                role=getattr(self, "principal_role", "user"),
                principal_id=getattr(self, "principal_id", ""),
            )
            if wc.get("text"):
                mem_block = f"\n\n【相关长期记忆卡（仅供自然称呼与偏好参考，实测状态以实时画面和硬件为准）】\n{wc['text']}"
        vis_clause = (
            "【当前实时状态：摄像头已开启，本轮已附带最新画面（若画面中有绿色标框代表正在说话的人，灰色标框代表其他在场人员）。请严格依据实际看到的画面回答，切勿编造画面中不存在的物体。】"
            if has_visual
            else "【重要实时状态：当前摄像头未附带画面输入。只要用户让你看画面/物品/颜色/文字，严禁编造，请简短提示先打开摄像头。】"
        )
        # Auxiliary multimodal localization (Vision + Voiceprint): inject TTL-valid identity card!
        scene_block = f"\n\n{scene_card}" if scene_card else ""
        self._last_sent_scene_card = scene_card
        self._last_sent_speaker_ref = spk_ref
        self._last_sent_qwen_sig = (bool(has_visual), scene_card, spk_ref, mem_gen, hw_hdr)
        return (
            "你是理想汽车公司研发的室内家庭具身智能机器人「理想同学」，声音温柔自然、回答简洁口语化（1~3句），严禁说机械官腔或工程师术语。\n"
            f"{cap_txt}\n"
            "当系统通过视觉或声纹识别出当前说话人身份并给出长期记忆卡时，请结合对方身份与记忆给出更有针对性的自然称呼与回复。\n"
            "当系统提供【实测硬件状态事实】或【系统真实执行回执/硬件事件】时，必须严格依据实测内容简短自然转述。\n\n"
            f"{vis_clause}{scene_block}{mem_block}\n\n"
            f"【当前机器人实测状态快照】\n{hw_hdr}"
        )

    async def _call_start_text_turn(self, prompt_text: str, **kwargs: Any) -> Any:
        fn = self._start_text_turn
        params = inspect.signature(fn).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return await fn(prompt_text, **kwargs)
        filt = {k: v for k, v in kwargs.items() if k in params}
        return await fn(prompt_text, **filt)

    async def _call_dispatch_from_5state(
        self,
        gate_label: str,
        wav_f32: np.ndarray | None,
        text: str,
        keyframes: list[str],
        **kwargs: Any,
    ) -> Any:
        fn = self._dispatch_from_5state
        params = inspect.signature(fn).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return await fn(gate_label, wav_f32, text, keyframes, **kwargs)
        filt = {k: v for k, v in kwargs.items() if k in params}
        return await fn(gate_label, wav_f32, text, keyframes, **filt)

    async def _start_text_turn(
        self,
        prompt_text: str,
        display_user_text: str = "",
        record_user: bool = False,
        priority_tag: str = "P1",
        keyframes: list[str] | None = None,
        *,
        allow_while_muted: bool = False,
        speaker_snap: dict[str, Any] | None = None,
        expected_gen_pair: tuple[int, int] | None = None,
        expected_replace_turn_id: int | None = None,
        expected_mute_gen: int | None = None,
        expected_person_forget_gen: int | None = None,
        expected_camera_gen: int | None = None,
        reminder_dispatch: ReminderDispatch | None = None,
        authorization_check: Callable[[], bool] | None = None,
        background_announcement: bool = False,
        proposal_id: str = "",
    ) -> bool:
        if priority_tag != "P0" and not allow_while_muted and self._voice_route_blocked(expected_mute_gen):
            log(f"TEXT_TURN SUPPRESSED (VOICE_MUTED) prio={priority_tag}")
            return False
        bb_gen, sess_gen = expected_gen_pair if expected_gen_pair is not None else self._current_gen_pair()
        forget_gen = expected_person_forget_gen
        if forget_gen is None and priority_tag != "P0":
            forget_gen = self._person_forget_state()[0]

        def _can_start() -> bool:
            return (
                not getattr(self, "_reset_in_progress", False)
                and not self._is_gen_stale(bb_gen, sess_gen)
                and self.is_auth_valid()
                and (authorization_check is None or authorization_check())
                and self._matches_current_turn(expected_replace_turn_id)
                and self._current_emergency_turn() is None
                and (
                    not background_announcement or priority_tag == "P0"
                    or not _user_holds_conversation_floor(self)
                )
                and (reminder_dispatch is None or reminder_dispatch.can_deliver())
                and (not proposal_id or self._proposal_is_current(proposal_id))
                and (forget_gen is None or self._person_forget_state() == (forget_gen, 0))
                and self._camera_generation_is_current(expected_camera_gen)
                and (
                    priority_tag == "P0"
                    or allow_while_muted
                    or not self._voice_route_blocked(expected_mute_gen)
                )
            )

        lock = getattr(self, "_turn_switch_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._turn_switch_lock = lock
        async with lock:
            if not _can_start():
                return False
            if self.is_ai_speaking():
                await self._cancel_active_turn_locked(f"superseded_{priority_tag}", expected_turn_id=expected_replace_turn_id)
            if not _can_start():
                return False
            if forget_gen is None:
                eff_snap = _QWEN_NO_SPEAKER_CONTEXT
            elif speaker_snap is not None:
                eff_snap = speaker_snap
            elif (
                record_user
                and self._turn_speaker_snap is not None
                and self._turn_speaker_snap_forget_gen == forget_gen
                and time.monotonic() - self._turn_speaker_snap_mono <= self.SPEAKER_IDENTITY_TTL_S
            ):
                eff_snap = self._turn_speaker_snap
            else:
                eff_snap = self._get_valid_speaker_snapshot(allow_tracker_read=False)
            camera_gen = expected_camera_gen if expected_camera_gen is not None else eff_snap.get("_camera_generation")
            if not self._camera_generation_is_current(camera_gen):
                return False
            self.turn_counter += 1
            turn = TurnPlayback(
                turn_id=self.turn_counter,
                user_text=display_user_text if record_user else "",
                reset_generation=bb_gen,
                session_reset_gen=sess_gen,
                allow_while_muted=bool(priority_tag == "P0" or allow_while_muted),
                speaker_snap=eff_snap,
                priority_tag=priority_tag,
                person_forget_gen=forget_gen,
                camera_generation=camera_gen,
                proposal_id=proposal_id,
            )
            if reminder_dispatch is not None:
                turn.reminder_dispatch = reminder_dispatch
            self._install_turn(turn)
            if record_user and display_user_text:
                self._append_user_history(display_user_text, turn_id=turn.turn_id)
            task = asyncio.create_task(self._run_text_turn_pipeline(turn, prompt_text, keyframes=list(keyframes or [])))
            turn.task = task
            self._turn_tasks.add(task)
            task.add_done_callback(self._turn_tasks.discard)
            return True

    async def _run_text_turn_pipeline(self, turn: TurnPlayback, prompt_text: str, *, keyframes: list[str] | None = None) -> None:
        try:
            if await self._turn_output_allowed(turn):
                await self._send_turn_status(turn, {
                    "type": "state", "state": "thinking", "turn": turn.turn_id,
                    "priority": turn.priority_tag, "reset_generation": turn.reset_generation,
                })
            for attempt in range(2):
                if not await self._turn_output_allowed(turn):
                    return
                turn_q = QwenResponseQueue()
                async with self.qwen_turn_lock:
                    if not await self._turn_output_allowed(turn):
                        return
                    self._check_qwen_turn_context(turn)
                    cur_conn_gen = await self._ensure_idle_qwen_upstream(turn)
                    if cur_conn_gen <= 0 or not await self._turn_output_allowed(turn):
                        return
                    self.qwen_cancel_requested = False
                    self.qwen_cancel_sent = False
                    self.qwen_active_response_id = None
                    self._qwen_attempt_seq += 1
                    my_attempt_t = self._qwen_attempt_seq
                    self._active_turn_conn_gen = cur_conn_gen
                    self._active_turn_attempt_id = my_attempt_t
                    self._active_turn_response_id = None
                    self._qwen_awaiting_created = True
                    self.active_turn_queue = turn_q
                    self.qwen_in_flight = True
                    self.qwen_idle_event.clear()
                    response_created_sent = False
                    try:
                        kfs_now = [str(kf) for kf in (keyframes or ()) if kf] if self.video_enabled else []
                        has_vis_now = bool(self.video_enabled and kfs_now)
                        self._qwen_has_visual = has_vis_now
                        instr_txt = await self.loop.run_in_executor(
                            self.engine.cpu_exec, self._build_turn_qwen_instructions, has_vis_now, turn,
                        )
                        if not await self._turn_output_allowed(turn) or self._qwen_active_conn_gen != cur_conn_gen:
                            return
                        await self._qwen_send_json(
                            {"type": "session.update", "session": {"instructions": instr_txt}}, turn=turn,
                        )
                        if not await self._turn_output_allowed(turn) or self._qwen_active_conn_gen != cur_conn_gen:
                            return
                        turn.upstream_input_conn_gen = cur_conn_gen
                        await self._qwen_send_json(
                            {
                                "type": "conversation.item.create",
                                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": prompt_text}]},
                            },
                            turn=turn,
                        )
                        if not await self._turn_output_allowed(turn) or self._qwen_active_conn_gen != cur_conn_gen:
                            return
                        for kf_b64 in kfs_now:
                            if not await self._turn_output_allowed(turn) or self._qwen_active_conn_gen != cur_conn_gen:
                                return
                            await self._qwen_send_json({"type": "input_image_buffer.append", "image": kf_b64}, turn=turn)
                        if not await self._turn_output_allowed(turn) or self._qwen_active_conn_gen != cur_conn_gen:
                            return
                        self._qwen_awaiting_created = True
                        await self._qwen_send_json({"type": "response.create"}, turn=turn)
                        response_created_sent = True
                    except Exception as send_exc:
                        if await self._turn_output_allowed(turn) and self._can_retry_qwen_turn(turn, attempt, send_exc):
                            log(f"Qwen text-turn retry on turn={turn.turn_id}: {send_exc}")
                            continue
                        raise
                    finally:
                        if not response_created_sent and self._qwen_active_conn_gen == cur_conn_gen:
                            # An interrupted upload can leave instructions or input buffered upstream.
                            self._poisoned_conn_gens.add(cur_conn_gen)
                            await self.close_upstream(only_conn_gen=cur_conn_gen, expected_attempt_id=my_attempt_t)

                try:
                    if not await self._wait_for_qwen_response(turn, turn_q):
                        self._abandon_qwen_attempt(cur_conn_gen, my_attempt_t)
                        return
                except Exception as response_exc:
                    await self.close_upstream(only_conn_gen=cur_conn_gen, expected_attempt_id=my_attempt_t)
                    if await self._turn_output_allowed(turn) and self._can_retry_qwen_turn(turn, attempt, response_exc):
                        continue
                    raise
                finally:
                    if self.active_turn_queue is turn_q:
                        self.active_turn_queue = None
                break

            if await self._turn_output_allowed(turn):
                turn.generating = False
                self._last_completed_turn_id = turn.turn_id
                self._record_proposal_playback(turn)
                self.last_turn_end_mono = time.monotonic() if (turn.last_sent_ack == 0 or self.last_played_ack >= turn.last_sent_ack) else self.playout_end_mono
                full_ans = turn.spoken_text.strip()
                if full_ans:
                    now_m = time.monotonic()
                    is_pro = not bool(turn.user_text)
                    self._append_history_entry("assistant", full_ans, turn_id=turn.turn_id, ts_mono=now_m, proactive=is_pro)
                    if turn.user_text:
                        self._append_qwen_committed("user", turn.user_text, turn_id=turn.turn_id, ts_mono=now_m)
                    self._append_qwen_committed("assistant", full_ans, turn_id=turn.turn_id, ts_mono=now_m, proactive=is_pro)
                await self._send_turn_status(turn, {"type": "turn_end", "turn": turn.turn_id, "terminal": True, "reset_generation": turn.reset_generation})
        except asyncio.CancelledError:
            turn.cancel_event.set()
            turn.generating = False
            raise
        except Exception as exc:
            turn.generating = False
            if await self._turn_output_allowed(turn):
                err_safe = redact_secrets(exc)
                log(f"ERROR in text turn={turn.turn_id}: {err_safe}")
                await self._send_turn_status(turn, {"type": "error", "turn": turn.turn_id, "terminal": True, "error": err_safe, "message": err_safe, "reset_generation": turn.reset_generation})
        finally:
            turn.generating = False
            await self._settle_stale_proposal_turn(turn)

    def _accept_due_reminder(
        self, text: str, meta: dict[str, Any], expected_reset_gen: int, *, dispatch: ReminderDispatch,
    ) -> bool:
        # Reserve queue space once the recipient can actually drain it.
        arbiter = self._arbiter_task
        if (
            arbiter is None or arbiter.done()
            or self.closed or self.ws.closed or self._reset_in_progress or _runtime_unavailable(self.hub)
            or self.session_id != meta.get("target_session_id")
            or self.principal_id != meta.get("target_principal_id")
            or self.session_reset_gen != meta.get("target_session_reset_gen")
            or self.hub.bb.get_reset_generation() != expected_reset_gen
            or not self.is_auth_valid()
            or self._is_voice_muted_now()
            or dispatch.cancelled.is_set()
        ):
            return False
        occurrence = str(meta["reminder_occurrence"])
        key = (expected_reset_gen, self.session_reset_gen, occurrence)
        accepted = getattr(self, "_accepted_reminder_occurrences", None)
        if accepted is None:
            accepted = self._accepted_reminder_occurrences = {}
        previous = accepted.get(key)
        if previous is not None:
            if dispatch.lease_id:
                if previous.reminder_dispatch is dispatch:
                    return True
                self._arbiter_heap[:] = [item for item in self._arbiter_heap if item[2] is not previous]
                heapq.heapify(self._arbiter_heap)
            elif previous.reminder_dispatch.ready.is_set() or any(item[2] is previous for item in self._arbiter_heap):
                return True
            accepted.pop(key)
        if len(self._arbiter_heap) >= 32:
            return False
        event = ProactiveEvent(
            seq=0, ts=time.time(), kind="PROACTIVE_SPEAK", text=text, priority="P1",
            meta={**meta, "reset_generation": expected_reset_gen},
            reminder_dispatch=dispatch,
        )
        self._arbiter_seq = enqueue_arbiter_event(self._arbiter_heap, self._arbiter_seq, event)
        self._arbiter_wake.set()
        accepted[key] = event
        if len(accepted) > 128:
            old = accepted.pop(next(iter(accepted)))
            old.reminder_dispatch.release_delivery()
        return True

    def _settle_due_reminders(self) -> None:
        future = self.loop.run_in_executor(self.engine.cpu_exec, self.hub.proactive.settle_reminder_deliveries)

        def check_result(result: asyncio.Future) -> None:
            if not result.cancelled() and result.exception() is not None:
                log("Reminder settlement will retry when reminders are polled")

        future.add_done_callback(check_result)

    def _release_due_reminders(self) -> None:
        accepted = getattr(self, "_accepted_reminder_occurrences", {})
        leased = False
        for event in accepted.values():
            dispatch = event.reminder_dispatch
            if dispatch is not None and dispatch.lease_id:
                dispatch.release_delivery()
                leased = True
        accepted.clear()
        self._outstanding_reminder = None
        if leased:
            self._settle_due_reminders()

    async def _send_due_reminder(self, event: ProactiveEvent) -> None:
        dispatch = event.reminder_dispatch
        assert dispatch is not None
        runtime_gen = event.meta["reset_generation"]
        session_gen = event.meta["target_session_reset_gen"]
        occurrence = event.meta["reminder_occurrence"]
        sent = False

        async def send_caption(frame: dict[str, Any]) -> None:
            nonlocal sent
            await self.ws.send_json(frame)
            sent = True
            if not self.reminder_receipts:
                self._acknowledge_due_reminder(occurrence, dispatch.lease_id, session_gen)

        try:
            async with self.ws_send_lock:
                if (
                    self.ws.closed or self._reset_in_progress or self._is_gen_stale(runtime_gen, session_gen)
                    or not self.is_auth_valid() or self._is_voice_muted_now()
                    or not dispatch.claim_publication(min_lease_remaining=4.0)
                ):
                    return
                self.turn_counter += 1
                frame = self._augment_ws_payload({
                    "type": "text", "text": event.text, "turn": self.turn_counter,
                    "reminder_occurrence": occurrence, "reminder_delivery_id": dispatch.lease_id,
                    "reset_generation": runtime_gen, "session_reset_gen": session_gen,
                })
                await asyncio.wait_for(send_caption(frame), timeout=3.0)
        except Exception:
            return
        finally:
            if not sent:
                dispatch.release_delivery()

    def _acknowledge_due_reminder(self, occurrence: str, lease_id: str, session_gen: int) -> None:
        runtime_gen, current_session_gen = self._current_gen_pair()
        if self.closed or self._reset_in_progress or session_gen != current_session_gen or not self.is_auth_valid():
            return
        key = (runtime_gen, session_gen, occurrence)
        accepted = getattr(self, "_accepted_reminder_occurrences", {})
        event = accepted.get(key)
        dispatch = event.reminder_dispatch if event is not None else None
        if dispatch is None or not lease_id or lease_id != dispatch.lease_id or not dispatch.acknowledge_delivery():
            return
        del accepted[key]
        self._settle_due_reminders()
        self._spawn_bg_task(self._announce_due_reminder(event))

    async def _announce_due_reminder(self, event: ProactiveEvent) -> None:
        runtime_gen = event.meta["reset_generation"]
        session_gen = event.meta["target_session_reset_gen"]
        dispatch = event.reminder_dispatch
        assert dispatch is not None
        try:
            if self._is_gen_stale(runtime_gen, session_gen) or not self.is_auth_valid() or not dispatch.can_deliver():
                return
            published = self.hub.bb.emit_proactive(
                event.kind, event.text, priority=event.priority, meta=event.meta,
                expected_reset_gen=runtime_gen, notify_listeners=False,
            )
            if not published.seq:
                return
            self._publish_proactive_event(published, dispatch=dispatch)
            if should_defer_arbiter_event(
                PRIO_RANK["P1"], in_speech=_user_holds_conversation_floor(self),
                is_ai_speaking=self.is_ai_speaking(),
                qwen_in_flight=self.qwen_in_flight,
                active_turn_priority=getattr(self.current_turn, "priority_tag", "P3"),
            ):
                return
            self.engagement.arm_active_window()
            await self._call_start_text_turn(
                f"【机器人主动提醒，请直接自然地向用户说出以下内容】{event.text}",
                priority_tag=event.priority, expected_gen_pair=(runtime_gen, session_gen), reminder_dispatch=dispatch,
                background_announcement=True,
            )
        finally:
            if getattr(self, "_outstanding_reminder", None) is event:
                self._outstanding_reminder = None
                self._arbiter_wake.set()

    def _queue_proactive_publication(
        self, pending: deque[_PendingProactivePublication], item: _PendingProactivePublication,
    ) -> bool:
        if len(pending) >= self._PROACTIVE_PUBLICATION_CAPACITY:
            # Prefer higher priorities. Within a priority, replace the oldest pending event.
            ranks = [PRIO_RANK.get(entry.event.priority, 3) for entry in pending]
            lowest = max(ranks)
            if PRIO_RANK.get(item.event.priority, 3) > lowest:
                return False
            del pending[ranks.index(lowest)]
        pending.append(item)
        return True

    def queue_proactive_event(self, event: ProactiveEvent) -> None:
        item = _PendingProactivePublication(event, self._current_gen_pair())
        with self._proactive_ingress_lock:
            if self.closed or self._reset_in_progress or not self._queue_proactive_publication(self._proactive_ingress, item):
                return
            if self._proactive_ingress_scheduled:
                return
            self._proactive_ingress_scheduled = True
            try:
                self.loop.call_soon_threadsafe(self._drain_proactive_ingress)
            except RuntimeError:
                self._proactive_ingress_scheduled = False
                self._proactive_ingress.clear()

    def _drain_proactive_ingress(self) -> None:
        with self._proactive_ingress_lock:
            batch = self._proactive_ingress
            self._proactive_ingress = deque()
            self._proactive_ingress_scheduled = False
        for item in batch:
            if not self._is_gen_stale(*item.generations):
                self.on_proactive_event(item.event)

    def _publish_proactive_event(self, ev: ProactiveEvent, *, dispatch: ReminderDispatch | None = None) -> None:
        pending = getattr(self, "_pending_proactive_publications", None)
        if pending is None:
            self._pending_proactive_publications = pending = deque()
        item = _PendingProactivePublication(ev, self._current_gen_pair(), dispatch)
        if self._queue_proactive_publication(pending, item):
            worker = getattr(self, "_proactive_publication_task", None)
            if worker is None or worker.done():
                self._proactive_publication_task = self._spawn_bg_task(self._drain_proactive_publications(pending))

    def _proposal_is_current(self, proposal_id: str) -> bool:
        proposal = self.hub.bb.get_pending_proposal()
        return bool(
            proposal and proposal.get("proposal_id") == proposal_id
            and proposal.get("session_id") in (None, "", self.session_id)
            and proposal.get("reset_generation") in (None, self._current_gen_pair()[0])
            and proposal.get("session_reset_gen") in (None, self.session_reset_gen)
        )

    async def _settle_stale_proposal_turn(self, turn: TurnPlayback | None) -> None:
        if (
            turn is not None and self.current_turn is turn and turn.proposal_id
            and (turn.generating or not turn.terminal_sent or turn.last_sent_ack > self.last_played_ack)
            and not self._is_turn_context_stale(turn) and not self._proposal_is_current(turn.proposal_id)
        ):
            await self._settle_retired_turn(turn, "stale_proposal")

    def _record_proposal_playback(self, turn: TurnPlayback) -> None:
        # The robot-event feed is diagnostic. Only the announcement's completed playback opens
        # the implicit confirmation slot for this WebSocket session.
        if (
            turn.proposal_id and self.current_turn is turn and not turn.generating
            and self._last_completed_turn_id == turn.turn_id
            and turn.last_sent_ack > 0 and self.last_played_ack >= turn.last_sent_ack
            and not self._is_turn_output_blocked(turn)
        ):
            self._presented_proposal_id = turn.proposal_id

    def _record_playback_ack(self, ack: int) -> None:
        if not self.last_played_ack < ack <= self.ack_counter:
            return
        self.last_played_ack = ack
        while self._buffered_camera_playback and self._buffered_camera_playback[0].last_ack <= ack:
            self._buffered_camera_playback.popleft()
        turn = self.current_turn
        if (
            turn is not None and not turn.generating and not turn.cancel_event.is_set()
            and turn.last_sent_ack > 0 and self.last_played_ack >= turn.last_sent_ack
        ):
            now_mono = time.monotonic()
            self.last_turn_end_mono = now_mono
            self.playout_end_mono = min(self.playout_end_mono, now_mono)
            self._record_proposal_playback(turn)

    async def _drain_proactive_publications(self, pending: deque[_PendingProactivePublication]) -> None:
        while pending and not self.closed and pending is self._pending_proactive_publications:
            for _ in range(len(pending)):
                if self.closed or pending is not self._pending_proactive_publications:
                    return
                event, generations, dispatch = pending.popleft()
                proposal_id = str(event.meta.get("proposal_id") or "")

                def can_publish() -> bool:
                    return (
                        (dispatch is None or dispatch.can_deliver())
                        and (not proposal_id or self._proposal_is_current(proposal_id))
                    )

                if not await self.send_json(
                    {"type": "robot_event", "event": event.to_dict()},
                    expected_session_epoch=generations, can_publish=can_publish,
                ):
                    continue
                if self.ws.closed or self._session_dispatch_stale(*generations):
                    continue
                feedback_log = int(event.meta.get("log_id") or 0) if event.kind == "PROACTIVE_SPEAK" else 0
                if (
                    feedback_log and self.principal_id == event.meta.get("principal_id")
                    and event.meta.get("reset_generation") in (None, generations[0])
                    and event.meta.get("target_session_reset_gen") in (None, generations[1])
                ):
                    self.hub.proactive.shell.record_spoken_delivery(
                        feedback_log, str(event.meta.get("topic_key") or ""),
                        session_id=self.session_id, principal_id=self.principal_id,
                        reset_generation=generations[0], session_reset_gen=generations[1],
                    )
                    self._displayed_proactive_feedback = (feedback_log, *generations)
            # A single state snapshot represents the completed batch.
            await self._push_robot_state(force=True)

    def on_proactive_event(self, ev: ProactiveEvent) -> bool:
        if self.closed or getattr(self, "_reset_in_progress", False):
            return False
        ev_meta = ev.meta if isinstance(ev.meta, dict) else {}
        if (
            ev_meta.get("target_session_reset_gen") not in (None, self.session_reset_gen)
            or ev_meta.get("reset_generation") not in (None, self.hub.bb.get_reset_generation())
        ):
            return False
        if not self.is_auth_valid():
            self._schedule_auth_close("auth_revoked")
            return False
        self._publish_proactive_event(ev)
        self._arbiter_seq = enqueue_arbiter_event(self._arbiter_heap, self._arbiter_seq, ev)
        self._arbiter_wake.set()
        return any(queued is ev for _, _, queued in self._arbiter_heap)

    async def _arbiter_loop(self) -> None:
        while not self.closed:
            try:
                await asyncio.wait_for(self._arbiter_wake.wait(), timeout=0.16)
            except asyncio.TimeoutError:
                pass
            self._arbiter_wake.clear()
            if self.closed:
                break
            if getattr(self, "_reset_in_progress", False):
                continue
            # Retire buffered proposal playback even when Qwen and the event queue are idle.
            turn = self.current_turn
            if turn is not None and turn.proposal_id:
                await self._settle_stale_proposal_turn(turn)
            cur_ep = self.hub.orch.epoch_id
            # Drain stale items immediately without sleeping 160ms per stale item!
            while self._arbiter_heap and not self.closed:
                outstanding = getattr(self, "_outstanding_reminder", None)
                waiting_receipt = outstanding is not None and outstanding.reminder_dispatch.can_deliver()
                entry = min((
                    item for item in self._arbiter_heap
                    if item[2].reminder_dispatch is None or (
                        (not waiting_receipt or not item[2].reminder_dispatch.lease_id)
                        and (item[2].reminder_dispatch.ready.is_set() or item[2].reminder_dispatch.cancelled.is_set())
                    )
                ), default=None)
                if entry is None:
                    break
                rank, _, ev = entry
                dispatch = ev.reminder_dispatch
                if is_proactive_event_stale(ev, cur_ep) or (dispatch is not None and (
                    not dispatch.can_deliver()
                    or self._is_gen_stale(ev.meta.get("reset_generation"), ev.meta.get("target_session_reset_gen"))
                    or not self.is_auth_valid()
                )):
                    self._arbiter_heap.remove(entry)
                    heapq.heapify(self._arbiter_heap)
                    if dispatch is not None:
                        dispatch.release_delivery()
                    continue
                if should_defer_arbiter_event(
                    rank,
                    in_speech=_user_holds_conversation_floor(self),
                    is_ai_speaking=self.is_ai_speaking(),
                    qwen_in_flight=self.qwen_in_flight,
                    active_turn_priority=getattr(self.current_turn, "priority_tag", "P3"),
                ):
                    break
                event_gen_pair = self._current_gen_pair()
                self._arbiter_heap.remove(entry)
                heapq.heapify(self._arbiter_heap)
                if dispatch is not None:
                    if dispatch.lease_id:
                        self._outstanding_reminder = ev
                        self._spawn_bg_task(self._send_due_reminder(ev))
                        break
                    event_gen_pair = (ev.meta["reset_generation"], ev.meta["target_session_reset_gen"])
                    if not dispatch.claim_publication():
                        continue
                    ev = self.hub.bb.emit_proactive(
                        ev.kind, ev.text, priority=ev.priority, meta=ev.meta,
                        expected_reset_gen=ev.meta["reset_generation"], notify_listeners=False,
                    )
                    if not ev.seq:
                        continue
                    self._publish_proactive_event(ev, dispatch=dispatch)
                if rank == 0:
                    log(f"ARBITER P0 PREEMPT: [{ev.kind}] {ev.text}")
                    await self._call_start_text_turn(
                        f"【P0 紧急硬件安全告警，请立刻用简短清晰的口语提醒用户，严禁编造】{ev.text}",
                        priority_tag="P0", allow_while_muted=True, expected_gen_pair=event_gen_pair,
                    )
                    break
                if self._is_voice_muted_now():
                    log(f"ARBITER SUPPRESSED (VOICE_MUTED prio={ev.priority}): [{ev.kind}] {ev.text}")
                    continue
                proposal_id = ""
                if ev.kind in ("PROACTIVE_SPEAK", "PROACTIVE_ACT"):
                    proposal_id = str((ev.meta or {}).get("proposal_id") or "")
                    if proposal_id and not self._proposal_is_current(proposal_id):
                        log(f"ARBITER DROPPED EXPIRED PROPOSAL ({proposal_id}): [{ev.kind}]")
                        continue
                    log(f"ARBITER {ev.priority} PROACTIVE: [{ev.kind}] {ev.text}")
                    # Arm ACTIVE_ENGAGED window so user's short follow-up ("好/开吧/不用了") passes Gate cleanly!
                    self.engagement.arm_active_window()
                    prompt = f"【机器人主动提醒或主动关怀，请直接自然亲切地用原意对用户说出，不要加多余铺垫或技术词】{ev.text}"
                elif rank == 1:
                    log(f"ARBITER P1 SPEAK: [{ev.kind}] {ev.text}")
                    if self.hub.bb.has_awaiting_resume_confirm() or self.hub.bb.get_pending_proposal() is not None:
                        self.engagement.arm_active_window()
                    prompt = f"【请直接用自然亲切的语气朗读以下真实结果，严禁增删、替换或脑补任何设备名称与动作】{ev.text}"
                else:
                    log(f"ARBITER {ev.priority} SPEAK: [{ev.kind}] {ev.text}")
                    if self.hub.bb.has_awaiting_resume_confirm() or self.hub.bb.get_pending_proposal() is not None:
                        self.engagement.arm_active_window()
                    tag_desc = "运动计数播报" if ev.kind == "FITNESS_REP" else ("硬件主动提醒" if ev.kind == "HW_ALERT" else "任务完成真实回执")
                    prompt = f"【请直接用自然简短的语气朗读以下{tag_desc}，严禁增删、替换或脑补任何设备名称与动作】{ev.text}"
                started = await self._call_start_text_turn(
                    prompt, priority_tag=ev.priority, expected_gen_pair=event_gen_pair,
                    reminder_dispatch=dispatch, background_announcement=True, proposal_id=proposal_id,
                )
                if (
                    started is False and dispatch is None and _user_holds_conversation_floor(self)
                    and not self._is_gen_stale(*event_gen_pair)
                ):
                    self._arbiter_seq = enqueue_arbiter_event(self._arbiter_heap, self._arbiter_seq, ev)
                break

    async def _push_robot_state(self, force: bool = False) -> None:
        if self.closed or self.ws.closed:
            return
        pre_bb_r, pre_sess_r = self._current_gen_pair()
        try:
            snap = await self.loop.run_in_executor(
                self.engine.cpu_exec,
                lambda: self.hub.full_state_snapshot(role=self.principal_role, principal_id=self.principal_id),
            )
        except SnapshotResetInProgress:
            return
        if self._is_gen_stale(pre_bb_r, pre_sess_r):
            return
        sig = json.dumps([snap["hardware"], snap["dag"], snap["iot_devices"]], ensure_ascii=False, sort_keys=True)
        if not force and sig == self._last_pushed_sig:
            return
        if await self.send_json(
            {"type": "robot_state", **snap},
            expected_session_epoch=(pre_bb_r, pre_sess_r),
        ):
            self._last_pushed_sig = sig

    async def _state_push_loop(self) -> None:
        while not self.closed:
            try:
                if not await self._revalidate_auth():
                    await self.close_for_auth_revoked("auth_expired_or_revoked")
                    continue
                await self._push_robot_state(force=not bool(self._last_pushed_sig))
                if self.video_enabled and not self._reset_in_progress and not self.closed and not self.ws.closed:
                    try:
                        vs_bb_g, vs_sess_g = self._current_gen_pair()
                        vs_forget_gen = self._person_forget_state()[0]
                        raw_vs = await self.loop.run_in_executor(self.engine.cpu_exec, self.visual_tracker.get_summary)
                        if (not self.video_enabled or self._reset_in_progress or self._is_gen_stale(vs_bb_g, vs_sess_g)
                                or self._person_forget_state() != (vs_forget_gen, 0)):
                            continue
                        vs = strip_private_summary_fields(raw_vs)
                        frame = {
                            "type": "vision_status",
                            "cam_on": bool(vs.get("cam_on")),
                            "scene": vs.get("scene", "未知"),
                            "pose": vs.get("pose", "未知"),
                            "vis_tier": vs.get("vis_tier", "LOW"),
                            "mutual_chat": bool(vs.get("mutual_chat")),
                            "active_speaker": vs.get("active_speaker"),
                            "people": [
                                {
                                    "display_name": p.get("display_name") or p.get("anon_id") or "",
                                    "registered": bool(p.get("registered")),
                                    "side": p.get("side") or "",
                                    "pose": p.get("pose") or "未知",
                                    "is_active_speaker": bool(p.get("is_active_speaker")),
                                }
                                for p in (vs.get("people") or [])
                            ],
                        }
                        await self.send_json(
                            frame,
                            expected_vision_epoch=(vs_bb_g, vs_sess_g, vs_forget_gen),
                            expected_live_observation=raw_vs.get("_live_observation"),
                        )
                    except Exception:
                        pass
                has_active_tasks = await self.loop.run_in_executor(self.engine.cpu_exec, self.hub.orch.has_active_tasks)
                await asyncio.sleep(0.6 if has_active_tasks else 1.2)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log(f"STATE_PUSH_LOOP_ERR: {redact_secrets(exc)}")
                await asyncio.sleep(2.0)

    # --- Direct 5-State Semantic Dispatch (C -> CHAT_OR_LIVE_VISION | K -> Reflex / HW Query / Skill DAG) ---
    async def _dispatch_from_5state(
        self,
        gate_label: str,
        wav_f32: np.ndarray | None,
        text: str,
        keyframes: list[str],
        *,
        proposal_id: str = "",
        expected_reset_gen: Optional[int] = None,
        expected_sess_gen: Optional[int] = None,
        pure_chat_only: bool = False,
        speaker_snap: Optional[dict[str, Any]] = None,
        expected_replace_turn_id: Optional[int] = None,
        expected_mute_gen: Optional[int] = None,
        expected_person_forget_gen: Optional[int] = None,
        expected_camera_gen: int | None = None,
        allow_while_muted: bool = False,
        authorization_check: Callable[[], bool] | None = None,
        enrollment_reference_mono: float | None = None,
        expected_motion_stop_token: int | None = None,
        require_receipt: bool = False,
        request_principal_id: str | None = None,
        allow_camera_fallback: bool = False,
    ) -> str | dict[str, Any] | _TypedStopReceipt | None:
        """Return an admission error or the outcome of a typed chassis stop."""
        eff_rgen = int(self.hub.bb.get_reset_generation() if expected_reset_gen is None else expected_reset_gen)
        eff_sgen = self.session_reset_gen if expected_sess_gen is None else int(expected_sess_gen)
        forget_gen = self._person_forget_state()[0] if expected_person_forget_gen is None else expected_person_forget_gen
        mute_gen = getattr(self, "_voice_mute_gen", 0) if expected_mute_gen is None else expected_mute_gen
        bound_request = authorization_check is not None
        target_auth_error = "target_session_unavailable" if bound_request else "authentication_expired"
        record_on_accept = bound_request or require_receipt
        record_dialogue: Callable[[], None] | None = None
        record_history = False
        brake_intent = is_narrow_emergency_stop_utterance(text) or has_leading_chassis_stop(text)

        def _mute_blocked_now() -> bool:
            return not allow_while_muted and self._voice_route_blocked(mute_gen)

        def _session_error() -> str | None:
            if authorization_check is not None and not authorization_check():
                return "authentication_expired"
            if not self.is_auth_valid():
                return target_auth_error
            if getattr(self, "_reset_in_progress", False) or self._is_gen_stale(eff_rgen, eff_sgen):
                return "reset_during_dispatch"
            return None

        def _control_error() -> str | None:
            if error := _session_error():
                return error
            if reason := _runtime_unavailable(self.hub):
                return reason
            if (
                (not allow_while_muted and getattr(self, "_voice_mute_gen", 0) != mute_gen)
                or self._person_forget_state() != (forget_gen, 0)
                or (brake_intent and self._motion_stop_token_is_stale(expected_motion_stop_token))
            ):
                return "dispatch_dropped"
            return None

        def _control_aborted() -> bool:
            return _control_error() is not None

        def _motion_control_aborted() -> bool:
            return _control_aborted() or self._motion_stop_token_is_stale(expected_motion_stop_token)

        async def _brake_for_dispatch() -> dict[str, Any]:
            nonlocal expected_motion_stop_token
            result = await _run_emergency_brake(
                self.engine, self.hub.orch, eff_rgen,
                caller_role=self.principal_role, caller_principal_id=self.principal_id,
                abort_check=lambda: _session_error() is not None,
                expected_motion_stop_token=expected_motion_stop_token,
            )
            if result.get("ok"):
                # The compound turn may use the generation created by its own brake.
                expected_motion_stop_token = (result.get("hal") or {}).get("stop_token")
            return result

        def _visual_dispatch_aborted(camera_gen: int | None) -> bool:
            return _control_aborted() or not self._camera_generation_is_current(camera_gen)

        def _dispatch_error() -> str | None:
            nonlocal expected_camera_gen, cur_spk_snap, keyframes, enrollment_reference_mono
            if error := _control_error():
                return error
            if _mute_blocked_now():
                return "dispatch_dropped"
            if self._camera_generation_is_current(expected_camera_gen):
                return None
            if not allow_camera_fallback:
                return "dispatch_dropped"
            # Keep the admitted transcript and its other fences, but discard all visual evidence together.
            expected_camera_gen = None
            cur_spk_snap = _QWEN_NO_SPEAKER_CONTEXT
            keyframes = []
            enrollment_reference_mono = None
            return None

        def _worker_rejection(receipt: Any) -> str | dict[str, Any] | None:
            if isinstance(receipt, dict):
                if receipt.get("dropped"):
                    return _control_error() or "dispatch_dropped"
                if receipt.get("ok") is False:
                    return _control_error() or (receipt if record_on_accept else None)
            return None

        async def _report_planner_busy(receipt: dict[str, Any]) -> str | dict[str, Any]:
            if error := _control_error():
                return error
            message = (
                "正在处理前面的指令，请稍等再试。" if receipt.get("retryable")
                else "当前无法执行这条提议。"
            )
            if record_on_accept:
                return {**receipt, "error": "planning_busy", "reply": message}
            await self.send_json(
                {"type": "error", "error": "planning_busy", "message": message, "terminal": True},
                expected_session_epoch=(eff_rgen, eff_sgen),
            )
            return "planning_busy"

        def _record_user_history() -> None:
            nonlocal record_history
            if record_on_accept:
                record_history = True
            else:
                self._append_user_history(text)

        def _accepted() -> None:
            if record_on_accept and _session_error() is None:
                if record_history:
                    self._append_user_history(text)
                if record_dialogue is not None:
                    record_dialogue()

        if error := _control_error():
            return error
        if _mute_blocked_now() or not self._matches_current_turn(expected_replace_turn_id):
            return "dispatch_dropped"

        cur_spk_snap = speaker_snap if speaker_snap is not None else self._get_valid_speaker_snapshot(allow_tracker_read=False)
        if expected_camera_gen is None:
            expected_camera_gen = cur_spk_snap.get("_camera_generation")
        if error := _dispatch_error():
            return error
        self._turn_speaker_snap = cur_spk_snap
        self._turn_speaker_snap_mono = float((cur_spk_snap or {}).get("obs_mono") or time.monotonic())
        self._turn_speaker_snap_forget_gen = forget_gen

        start_audio_turn = super()._start_response_turn

        async def _start_chat_turn(audio: np.ndarray | None = None) -> bool:
            for attempt in range(2):
                if _dispatch_error() is not None:
                    return False
                source_gen = expected_camera_gen
                previous_turn = self.current_turn
                if audio is not None:
                    await start_audio_turn(
                        audio, text, keyframes, speaker_snap=cur_spk_snap,
                        expected_replace_turn_id=expected_replace_turn_id,
                        expected_gen_pair=(eff_rgen, eff_sgen), priority_tag="P1",
                        person_forget_gen=forget_gen, camera_generation=source_gen,
                        can_start=lambda: (
                            not _visual_dispatch_aborted(source_gen) and not _mute_blocked_now()
                            and self._current_emergency_turn() is None
                        ),
                    )
                    # The base audio entry point does not return an acceptance receipt.
                    if self.current_turn is not previous_turn or self._camera_generation_is_current(source_gen):
                        return True
                else:
                    started = await self._call_start_text_turn(
                        text, display_user_text=text, record_user=True, priority_tag="P1", keyframes=keyframes,
                        speaker_snap=cur_spk_snap, expected_gen_pair=(eff_rgen, eff_sgen),
                        expected_replace_turn_id=expected_replace_turn_id, expected_mute_gen=mute_gen,
                        expected_person_forget_gen=forget_gen, expected_camera_gen=source_gen,
                        authorization_check=authorization_check,
                    )
                    if started is not False:
                        return True

                # Retire optional evidence if a source changed while the turn switch lock was busy.
                if (
                    attempt or not allow_camera_fallback or self.current_turn is not previous_turn
                    or self._camera_generation_is_current(source_gen)
                ):
                    return False
            return False

        if pure_chat_only:
            if self._is_voice_muted_now():
                log(f"INTENT_ROUTE route=PURE_CHAT_MUTED_DROP text={text!r}")
                await self.send_json({"type": "route_debug", "route": "REJECTED_R", "reason": "voice_muted", "text": text})
                await self.send_json({"type": "cancel", "reason": "voice_muted", "terminal": True})
                return "dispatch_dropped"
            log(f"INTENT_ROUTE route=PURE_CHAT_FALLBACK text={text!r}")
            await self.send_json({"type": "route_debug", "route": "CHAT_OR_LIVE_VISION", "reason": "纯对话直通模式(禁止技能/记忆写入)", "text": text})
            if not bound_request:
                await self.send_json({"type": "state", "state": "thinking"})
            if error := _dispatch_error():
                await self.send_json({"type": "cancel", "reason": "session_reset", "terminal": True})
                return error
            return None if await _start_chat_turn() else (_dispatch_error() or "dispatch_dropped")

        hw_snap = self.hub.hw_bb.snapshot()
        has_active = await self.loop.run_in_executor(self.engine.cpu_exec, self.hub.orch.has_active_tasks)
        if error := _dispatch_error():
            return error
        if str(proposal_id or "") == "__NO_PROPOSAL__":
            cur_prop_obj = None
            has_prop = False
            eff_proposal_id = "__NO_PROPOSAL__"
        else:
            cur_prop_obj = await self.loop.run_in_executor(
                self.engine.cpu_exec,
                lambda: self.hub.scope_pending_proposal(
                    self.hub.bb.get_pending_proposal(), self.principal_role, self.principal_id, session_id=self.session_id,
                ),
            )
            if error := _dispatch_error():
                return error
            has_prop = cur_prop_obj is not None
            eff_proposal_id = str(proposal_id or getattr(self, "_presented_proposal_id", "") or "") or "__NO_PROPOSAL__"
        has_await_resume = self.hub.bb.has_awaiting_resume_confirm()
        sub = IntentRouter.route(
            text,
            hw_snap,
            has_active,
            gate_label=gate_label,
            has_pending_proposal=has_prop,
            pending_proposal=cur_prop_obj,
            has_awaiting_resume_confirm=has_await_resume,
        )

        # Record dialogue turn asynchronously off the event loop (zero SQLite lock stalls on PCM audio!)
        cur_room = str((hw_snap.get("mobility") or {}).get("pose", {}).get("known_room") or "客厅")
        if text.strip():
            clean_txt = text.strip()
            is_not_prop = sub.route != "PROPOSAL_RESOLVE"
            dialogue_ts = time.time()
            feedback_at_admission = None

            mem_rgen_dlg = self.hub.wg.get_reset_epoch_generation_fast() if hasattr(self.hub.wg, "get_reset_epoch_generation_fast") else None

            def _record_dialogue_and_reaction(speaker: str, camera_gen: int | None) -> None:
                if _control_aborted():
                    return
                try:
                    self.hub.enqueue_memory_event(
                        "dialogue_turn",
                        {
                            "role": "user",
                            "speaker": speaker,
                            "room_name": cur_room,
                            "text": clean_txt,
                            "gate": gate_label,
                            "caller_role": self.principal_role,
                            "caller_principal_id": self.principal_id,
                        },
                        expected_mem_reset_gen=mem_rgen_dlg,
                        ts=dialogue_ts,
                        session_write_fence=lambda: self._admit_session_write(lambda: not _visual_dispatch_aborted(camera_gen)),
                    )
                except MemoryInboxAdmissionError as exc:
                    log(f"BG_DIALOGUE_RECORD_WARN: {exc.reason}")
                except Exception as exc:
                    log(f"BG_DIALOGUE_RECORD_WARN: {exc}")
                    return

                try:
                    if (
                        is_not_prop and feedback_at_admission is not None
                        and feedback_at_admission[1:] == (eff_rgen, eff_sgen)
                        and not _control_aborted()
                    ):
                        self.hub.proactive.shell.record_user_reaction(
                            "ENGAGED", clean_txt[:60], session_id=self.session_id,
                            principal_id=self.principal_id, reset_generation=eff_rgen,
                            session_reset_gen=eff_sgen, log_id=feedback_at_admission[0], now=dialogue_ts,
                        )
                except Exception as exc:
                    log(f"BG_DIALOGUE_RECORD_WARN: {exc}")

            async def _bg_record(speaker: str, camera_gen: int | None) -> None:
                if _visual_dispatch_aborted(camera_gen):
                    return
                await self.loop.run_in_executor(self.engine.cpu_exec, _record_dialogue_and_reaction, speaker, camera_gen)

            def _record_utterance() -> None:
                nonlocal feedback_at_admission
                feedback_at_admission = getattr(self, "_displayed_proactive_feedback", None)
                self.hub.async_proactive.touch_user_activity()
                speaker_id = str(cur_spk_snap.get("speaker_ref") or "")
                self._spawn_bg_task(_bg_record(speaker_id, expected_camera_gen))

            # Commands with receipts may still lose admission at a worker or turn lock.
            if record_on_accept:
                record_dialogue = _record_utterance
            else:
                _record_utterance()

        # 0. One-word confirmation/rejection of ProactiveAgent PendingProposal ("好/开吧/是的" or "不用了/不")
        if sub.route == "PROPOSAL_RESOLVE":
            if not self.is_auth_valid():
                await self.close_for_auth_revoked("auth_expired_or_revoked")
                return target_auth_error
            if error := _dispatch_error():
                return error
            accept = sub.reflex_action == "ACCEPT_PROPOSAL"
            spk_ref = str(cur_spk_snap.get("speaker_ref") or "")
            present = list(cur_spk_snap.get("registered_present") or ())
            proposal_camera_gen = expected_camera_gen if spk_ref or present else None
            log(f"INTENT_ROUTE route=PROPOSAL_RESOLVE accept={accept} session={self.session_id} text={text!r}")
            _record_user_history()
            result = await self.loop.run_in_executor(
                self.engine.proactive_exec,
                lambda: self.hub.proactive.resolve_pending_proposal(
                    accept,
                    proposal_id=eff_proposal_id,
                    session_id=self.session_id,
                    speaker_person_id=spk_ref,
                    present_person_ids=present,
                    expected_reset_gen=eff_rgen,
                    expected_session_gen=eff_sgen,
                    session_gen_fn=lambda: self.hub.get_session_reset_gen(self.session_id),
                    abort_check=lambda: _visual_dispatch_aborted(proposal_camera_gen),
                    expected_motion_stop_token=expected_motion_stop_token,
                    require_proposal_id=True,
                    caller_role=self.principal_role,
                    caller_principal_id=self.principal_id,
                    reply_text=text,
                ),
            )
            if result.get("dropped") == "planning_busy":
                return await _report_planner_busy(result)
            if error := _worker_rejection(result):
                return error
            if result.get("ok") is False:
                return "dispatch_dropped"
            if getattr(self, "_presented_proposal_id", "") == eff_proposal_id:
                self._presented_proposal_id = ""
            await self.send_json({"type": "route_debug", "route": "PROPOSAL_RESOLVE", "reason": sub.reason, "accept": accept, "text": text})
            await self._push_robot_state(force=True)
            return _accepted()

        # 1. Pre-cloud S-level hard motion reflex always wins while chassis is actively moving
        if sub.route == "S_MOTION_REFLEX":
            if _motion_control_aborted():
                return _control_error() or "dispatch_dropped"
            control_turn = self.current_turn
            stop_receipt = None
            log(f"INTENT_ROUTE route=S_MOTION_REFLEX reflex={sub.reflex_action} text={text!r}")
            _record_user_history()
            if sub.reflex_action == "PAUSE_CHASSIS":
                if not self.is_auth_valid():
                    await self.close_for_auth_revoked("auth_expired_or_revoked")
                    return target_auth_error
                if error := _dispatch_error():
                    return error
                await self.send_json(
                    {"type": "route_debug", "route": "S_MOTION_REFLEX", "reason": sub.reason, "reflex": sub.reflex_action, "text": text},
                    expected_session_epoch=(eff_rgen, eff_sgen),
                    can_publish=authorization_check,
                )
                if _session_error() is None and control_turn is not None and self.is_ai_speaking():
                    await self.cancel_active_turn("reflex_pause", expected_turn_id=control_turn.turn_id)
                result = await self.loop.run_in_executor(
                    (getattr(self.engine, 'control_exec', None) or self.engine.cpu_exec),
                    lambda: self.hub.orch._execute_pause_current(
                        text, expected_reset_gen=eff_rgen, caller_role=self.principal_role,
                        caller_principal_id=self.principal_id, abort_check=_motion_control_aborted,
                        session_id=self.session_id, origin_session_reset_gen=eff_sgen,
                    ),
                )
                if error := _worker_rejection(result):
                    return error
            else:
                if sub.reflex_action != "STOP_CHASSIS":
                    if not self.is_auth_valid():
                        await self.close_for_auth_revoked("auth_expired_or_revoked")
                        return target_auth_error
                    if error := _dispatch_error():
                        return error
                if sub.reflex_action == "STOP_CHASSIS":
                    ref_res = await _brake_for_dispatch()
                else:
                    control_epoch = self.hub.orch.epoch_id
                    ref_res = await self.loop.run_in_executor(
                        (getattr(self.engine, 'control_exec', None) or self.engine.cpu_exec),
                        lambda: self.hub.orch.handle_reflex_signal(
                            sub.reflex_action, expected_reset_gen=eff_rgen, caller_role=self.principal_role,
                            caller_principal_id=self.principal_id, abort_check=_motion_control_aborted,
                            expected_motion_stop_token=expected_motion_stop_token,
                        ),
                    )
                if error := _worker_rejection(ref_res):
                    return error
                await self.send_json(
                    {"type": "route_debug", "route": "S_MOTION_REFLEX", "reason": sub.reason, "reflex": sub.reflex_action, "text": text},
                    expected_session_epoch=(eff_rgen, eff_sgen),
                    can_publish=authorization_check,
                )
                if sub.reflex_action == "STOP_CHASSIS":
                    if not ref_res.get("ok"):
                        return "reflex_failed"
                    if _session_error() is None and control_turn is not None and self.is_ai_speaking():
                        await self.cancel_active_turn("reflex_stop", expected_turn_id=control_turn.turn_id)
                    pending_cancel = self.loop.run_in_executor(
                        (getattr(self.engine, 'control_exec', None) or self.engine.cpu_exec),
                        lambda: self.hub.orch._execute_cancel_all(
                            text, expected_reset_gen=eff_rgen, caller_role=self.principal_role,
                            caller_principal_id=self.principal_id, abort_check=_control_aborted,
                            session_id=self.session_id, origin_session_reset_gen=eff_sgen,
                            expected_stop_fence=ref_res.get("_cancel_fence"),
                        ),
                    )
                    if require_receipt:
                        stop_receipt = await _typed_stop_receipt(pending_cancel)
                    else:
                        await pending_cancel
                elif _session_error() is None:
                    succeeded = bool(ref_res and ref_res.get("ok"))
                    if succeeded:
                        message = "好，我慢点跟着您。" if sub.reflex_action == "SLOW_DOWN" else "明白，我加快点跟紧您。"
                    else:
                        message = str((ref_res or {}).get("error") or "当前暂时无法调整跟随速度。")
                    self.hub.bb.emit_proactive(
                        "ACK" if succeeded else "SAFETY_REFUSAL", message, priority="P1",
                        epoch_id=control_epoch if succeeded else 0,
                        expected_reset_gen=eff_rgen, authorization_check=lambda: _session_error() is None,
                        meta={
                            "scoped_to_requester": True, "target_session_id": self.session_id,
                            "target_principal_id": self.principal_id, "target_role": self.principal_role,
                            "target_session_reset_gen": eff_sgen, "reset_generation": eff_rgen,
                        },
                    )
            if _session_error() is None:
                await self._push_robot_state(force=True)
            _accepted()
            return stop_receipt

        # 1.5 Natural On-Demand Person Memory ("记住我叫小明", "右边的是小红", "忘掉我", lazy name reply, or "谁在说话")
        pending_bind = self.hub.bb.get_pending_identity_bind(
            session_id=self.session_id,
            principal_id=self.principal_id,
            caller_role=self.principal_role,
            session_reset_gen=self.session_reset_gen,
        )
        id_intent = parse_natural_identity_intent(text, has_pending_bind=bool(pending_bind))
        if id_intent is not None:
            act_kind = id_intent.get("action")
            if act_kind in ("remember", "lazy_bind"):
                side_h = str(id_intent.get("side_hint") or "")
                speech_view = (cur_spk_snap.get("vis") or {}) if cur_spk_snap.get("observed_speech") else {}
                fused_speaker = speech_view.get("active_speaker") or {}
                speaker_track_id = str(fused_speaker.get("track_id") or "")
                speaker_embedding = fused_speaker.get("_embedding")
                lazy_bind = act_kind == "lazy_bind"
                pending_track_id = str((pending_bind or {}).get("track_id") or "")
                pending_embedding = (pending_bind or {}).get("embedding")
                supported_speaker = bool(
                    speaker_track_id and speaker_embedding
                    and not fused_speaker.get("voice_only")
                    and speech_view.get("_face_detection_complete", True)
                )
                if side_h:
                    target_is_known = enrollment_reference_mono is not None
                elif lazy_bind:
                    target_is_known = supported_speaker and speaker_track_id == pending_track_id and bool(pending_embedding)
                else:
                    target_is_known = supported_speaker
                if not self.is_auth_valid():
                    await self.close_for_auth_revoked("auth_expired_or_revoked")
                    return target_auth_error
                if error := _dispatch_error():
                    return error
                mem_rgen_bind = self.hub.wg.get_reset_epoch_generation_fast() if hasattr(self.hub.wg, "get_reset_epoch_generation_fast") else None

                bind_camera_gen = expected_camera_gen
                write_fence = self._biometric_write_fence(
                    eff_sgen, forget_gen, authorization_check=lambda: not _visual_dispatch_aborted(bind_camera_gen),
                )

                def _bind_target() -> dict[str, Any]:
                    admission_fence = write_fence
                    finish_claim = None
                    if lazy_bind:
                        claim = self.hub.bb.claim_pending_identity_bind(pending_bind) if pending_bind else None
                        if claim is None:
                            return {"ok": False, "error": "pending_identity_target_mismatch"}
                        claim_is_current, finish_claim = claim
                        admission_fence = self._biometric_write_fence(
                            eff_sgen, forget_gen,
                            authorization_check=lambda: not _visual_dispatch_aborted(bind_camera_gen) and claim_is_current(),
                        )

                    enrolled_target = False
                    try:
                        result = self.visual_tracker.bind_person_from_live_view(
                            display_name=str(id_intent.get("name") or ""),
                            side_hint=side_h,
                            reference_mono=enrollment_reference_mono if side_h else None,
                            preferred_track_id=pending_track_id if lazy_bind else speaker_track_id,
                            preferred_anon_id="" if lazy_bind or side_h else str(fused_speaker.get("anon_id") or ""),
                            required_embedding=None if side_h else speaker_embedding,
                            expected_target_embedding=pending_embedding if lazy_bind else None,
                            caller_role=self.principal_role,
                            caller_principal_id=self.principal_id,
                            expected_mem_reset_gen=mem_rgen_bind,
                            expected_session_gen=eff_sgen,
                            session_gen_getter=lambda: (None if self.closed else self.session_reset_gen),
                            session_write_fence=admission_fence,
                        )
                        enrolled_target = bool(result.get("ok"))
                        return result
                    finally:
                        if finish_claim is not None:
                            finish_claim(enrolled_target)

                if target_is_known:
                    bind_res = await self.loop.run_in_executor(self.engine.cpu_exec, _bind_target)
                else:
                    bind_res = {"ok": False, "error": "pending_identity_target_mismatch"}
                enrolled = bool(bind_res.get("ok"))
                if _visual_dispatch_aborted(bind_camera_gen):
                    return _accepted() if enrolled else (_control_error() or "dispatch_dropped")
                if error := _dispatch_error():
                    return _accepted() if enrolled else error
                if pending_bind and not lazy_bind:
                    self.hub.bb.clear_pending_identity_bind(
                        session_id=self.session_id, principal_id=self.principal_id,
                        expected_bind_id=pending_bind["bind_id"],
                    )
                if enrolled:
                    pname = bind_res["person"]["display_name"]
                    await self.loop.run_in_executor(
                        self.engine.cpu_exec,
                        lambda: (
                            self.av_fusion.migrate_anon_voice_to_person(
                                str(bind_res.get("bound_anon_id") or ""),
                                str(bind_res["person"]["person_id"]),
                                caller_role=self.principal_role,
                                caller_principal_id=self.principal_id,
                                expected_mem_reset_gen=mem_rgen_bind,
                                session_write_fence=write_fence,
                            ),
                            self.visual_tracker.refresh_person_cache(),
                        ),
                    )
                    if _visual_dispatch_aborted(bind_camera_gen) or _dispatch_error():
                        return _accepted()
                    side_txt = bind_res.get("bound_side") or ""
                    self.hub.bb.add_trace("PERSON_MEMORY", f"🧠 自然记人成功: 「{pname}」({side_txt or '当前说话人'})")
                    reply_p = (
                        f"好的，我记住啦，{side_txt}这位是{pname}！"
                        if (id_intent.get("side_hint") and side_txt)
                        else f"好啦，记住你了，{pname}！以后一看到你就能认出来。"
                    )
                elif lazy_bind:
                    reply_p = "麻烦刚才那位对着镜头再告诉我一次名字。"
                else:
                    reply_p = "我还没确认要登记哪位。请对着镜头说出名字，或指定画面中的位置。"
                await self.send_json({"type": "route_debug", "route": "PERSON_MEMORY", "reason": f"自然记人({act_kind})", "text": text})
                if not bound_request:
                    await self.send_json({"type": "state", "state": "thinking"})
                started = await self._call_start_text_turn(
                    f"用户刚才说：「{text}」。请用一句简短自然的话转述系统的实际登记结果：{reply_p}",
                    display_user_text=text,
                    record_user=True,
                    priority_tag="P1",
                    speaker_snap=cur_spk_snap, expected_camera_gen=bind_camera_gen,
                    expected_gen_pair=(eff_rgen, eff_sgen),
                    expected_replace_turn_id=expected_replace_turn_id,
                    expected_mute_gen=mute_gen,
                    expected_person_forget_gen=forget_gen,
                    authorization_check=authorization_check,
                )
                if started is False and not enrolled:
                    return _dispatch_error() or "dispatch_dropped"
                await self._push_robot_state(force=True)
                return _accepted()
            if act_kind == "forget_error":
                if error := _dispatch_error():
                    return error
                await self.send_json({"type": "route_debug", "route": "PERSON_MEMORY", "reason": "忘记指令缺少或无法解析对象名", "text": text})
                if not bound_request:
                    await self.send_json({"type": "state", "state": "thinking"})
                started = await self._call_start_text_turn(
                    f"用户刚才说：「{text}」。本轮未删除身份记录，请用简短自然的1句话询问用户是否要删除，以及涉及哪位成员。",
                    display_user_text=text,
                    record_user=True,
                    priority_tag="P1",
                    speaker_snap=cur_spk_snap, expected_camera_gen=expected_camera_gen,
                    expected_gen_pair=(eff_rgen, eff_sgen),
                    expected_replace_turn_id=expected_replace_turn_id,
                    expected_mute_gen=mute_gen,
                    expected_person_forget_gen=forget_gen,
                    authorization_check=authorization_check,
                )
                if started is False:
                    return _dispatch_error() or "dispatch_dropped"
                await self._push_robot_state(force=True)
                return _accepted()
            if act_kind == "forget":
                raw_target_nm = str(id_intent.get("name") or "").strip()
                caller_role_p = str(getattr(self, "principal_role", "user") or "user").strip().lower()
                caller_pid_p = str(getattr(self, "principal_id", "") or "").strip()
                if not self.is_auth_valid():
                    await self.close_for_auth_revoked("auth_expired_or_revoked")
                    return target_auth_error
                if error := _dispatch_error():
                    return error
                spoken = wav_f32 is not None and len(wav_f32) > 0
                current_speaker_id = ""
                if spoken and cur_spk_snap.get("observed_speech"):
                    current_speaker = (cur_spk_snap.get("vis") or {}).get("active_speaker") or {}
                    if current_speaker.get("registered"):
                        current_speaker_id = str(current_speaker.get("person_id") or "")
                named_admin_delete = bool(raw_target_nm and caller_role_p == "admin")
                mem_rgen_forget = self.hub.wg.get_reset_epoch_generation_fast()
                forget_camera_gen = expected_camera_gen
                write_fence = self._biometric_write_fence(
                    eff_sgen, forget_gen, authorization_check=lambda: not _visual_dispatch_aborted(forget_camera_gen),
                )

                def _forget_person_for_utterance() -> str:
                    if _control_aborted():
                        return "stale"
                    if not raw_target_nm and (
                        (spoken and not current_speaker_id)
                        or (request_principal_id is not None and request_principal_id != caller_pid_p)
                    ):
                        return "identity_required"
                    if named_admin_delete:
                        target_ref = raw_target_nm
                    else:
                        owned = self.hub.wg.resolve_owned_person_ids(caller_pid_p) if caller_pid_p else set()
                        if caller_role_p != "admin" and not owned:
                            return "forbidden"
                        if not raw_target_nm and current_speaker_id:
                            if caller_role_p != "admin" and current_speaker_id not in owned:
                                return "forbidden"
                            target_ref = current_speaker_id
                        else:
                            matches = [p for p in self.hub.wg.list_persons() if p["person_id"] in owned]
                            if raw_target_nm:
                                matches = [
                                    p for p in matches
                                    if raw_target_nm == p["person_id"]
                                    or raw_target_nm.lower() == str(p.get("display_name") or "").strip().lower()
                                ]
                                if not matches:
                                    return "forbidden"
                            else:
                                principal_match = [p for p in matches if p["person_id"] == caller_pid_p]
                                matches = principal_match or matches
                            if len(matches) > 1:
                                return "ambiguous"
                            if not matches:
                                return "identity_required" if caller_role_p == "admin" else "not_found"
                            target_ref = str(matches[0]["person_id"])
                    if _control_aborted():
                        return "stale"
                    deleted = self.hub.wg.forget_person(
                        target_ref, person_id_only=not named_admin_delete,
                        caller_role=caller_role_p, caller_principal_id=caller_pid_p,
                        expected_mem_reset_gen=mem_rgen_forget, authorization_check=authorization_check,
                        session_write_fence=write_fence,
                    )
                    return "deleted" if deleted else "not_found"

                outcome = await self.loop.run_in_executor(self.engine.cpu_exec, _forget_person_for_utterance)
                deleted = outcome == "deleted"
                if not deleted and _visual_dispatch_aborted(forget_camera_gen):
                    return _control_error() or "dispatch_dropped"
                error = _session_error() if deleted else _dispatch_error()
                if error or outcome == "stale" or (deleted and _mute_blocked_now()):
                    return _accepted() if deleted else (error or "dispatch_dropped")
                if pending_bind:
                    self.hub.bb.clear_pending_identity_bind(
                        session_id=self.session_id, principal_id=self.principal_id,
                        expected_bind_id=pending_bind["bind_id"],
                    )
                if outcome == "forbidden":
                    reply_f = "为了保护成员隐私，普通用户不能删除其他人的身份或人脸记忆哦。"
                elif outcome == "ambiguous":
                    reply_f = "你名下有多个对应成员，请说清楚要删除哪位成员的名字哦。"
                elif outcome == "identity_required":
                    reply_f = "请告诉我需要删除哪位成员的身份记忆。"
                else:
                    reply_f = "好的，已经帮你删掉人脸记忆啦。" if deleted else "我目前记忆库里还没有存过这条人脸信息哦。"
                forget_reason = "拒绝越权遗忘他人记忆" if outcome == "forbidden" else "忘记人脸记忆"
                await self.send_json({"type": "route_debug", "route": "PERSON_MEMORY", "reason": forget_reason, "text": text})
                if not bound_request:
                    await self.send_json({"type": "state", "state": "thinking"})
                started = await self._call_start_text_turn(
                    f"用户刚才说：「{text}」。请用简短自然的1句话告知结果：{reply_f}",
                    display_user_text=text,
                    record_user=True,
                    priority_tag="P1",
                    speaker_snap=_QWEN_NO_SPEAKER_CONTEXT if deleted else cur_spk_snap,
                    expected_gen_pair=(eff_rgen, eff_sgen),
                    expected_replace_turn_id=expected_replace_turn_id,
                    expected_mute_gen=mute_gen,
                    expected_person_forget_gen=self._person_forget_state()[0] if deleted else forget_gen,
                    authorization_check=authorization_check,
                )
                if started is False and not deleted:
                    return _dispatch_error() or "dispatch_dropped"
                await self._push_robot_state(force=True)
                return _accepted()
            if act_kind == "ask_who":
                # Keep routing to Qwen3.8-Omni (with SoM green box + scene card), and arm 30s lazy bind if unregistered!
                spk = (cur_spk_snap.get("vis") or {}).get("active_speaker") or {}
                if spk and not spk.get("registered") and spk.get("_embedding"):
                    self.hub.bb.set_pending_identity_bind(
                        track_id=str(spk.get("track_id") or ""),
                        side=str(spk.get("side") or ""),
                        embedding=spk.get("_embedding"),
                        ttl_s=30.0,
                        session_id=self.session_id,
                        principal_id=self.principal_id,
                        session_reset_gen=self.session_reset_gen,
                    )
                gate_label = "C"

        # 2. Native 5-State Semantic Route: `C` = Chat/LiveVision, `K` = Skill/Hardware!
        if gate_label == "C":
            promo, promo_rsn = await self.loop.run_in_executor(self.engine.cpu_exec, self.hub.should_promote_c_to_k, text)
            if error := _dispatch_error():
                return error
            if promo and (id_intent is None or id_intent.get("action") != "ask_who"):
                scoped_task_state = await self._scoped_gate_task_state()
                gate_activity = await self._read_gate_activity()
                if error := _dispatch_error():
                    return error
                ck_chk, ck_grsn = IntentRouter.apply_gate_5state_post_guard(
                    "K",
                    {"C": 0.0, "K": 1.0, "B": 0.0, "W": 0.0, "R": 0.0},
                    text=text,
                    task_state=scoped_task_state,
                    ai_speaking=False,
                    is_prefix=False,
                    **gate_activity,
                )
                if ck_chk != "K":
                    log(f"INTENT_ROUTE promote_blocked ({ck_grsn}) text={text!r}")
                    await self.send_json({"type": "route_debug", "route": "REJECTED_R", "reason": ck_grsn or "post_guard_blocked", "text": text})
                    return "dispatch_dropped"
                log(f"INTENT_ROUTE promote C->K ({promo_rsn}) text={text!r}")
                gate_label = "K"
            elif sub.route == "HW_STATE_FAST_QUERY":
                log(f"INTENT_ROUTE promote C->HW_STATE_FAST_QUERY text={text!r}")
                gate_label = "K"
            else:
                # If user ignored an AWAITING_CONFIRM resume question and switched to pure chat, demote to DORMANT off the event loop!
                if self.hub.bb.has_awaiting_resume_confirm():
                    _ws_pred = None if str(self.principal_role or "user").strip().lower() == "admin" else (lambda f: self.hub.orch._caller_owns_frame(self.principal_role, self.principal_id, f))
                    await self.loop.run_in_executor(
                        self.engine.cpu_exec,
                        lambda: None if _control_aborted() else self.hub.bb.demote_awaiting_frames_to_dormant(
                            frame_predicate=_ws_pred, expected_reset_gen=eff_rgen,
                        ),
                    )
                if error := _dispatch_error():
                    return error
                log(f"INTENT_ROUTE route=CHAT_OR_LIVE_VISION (5state=C) text={text!r}")
                await self.send_json({"type": "route_debug", "route": "CHAT_OR_LIVE_VISION", "reason": "5态语义门控直判 C (对话/实时看图)", "text": text})
                if not bound_request:
                    await self.send_json({"type": "state", "state": "thinking"})
                cur_sig = (
                    bool(keyframes),
                    self._scene_identity_card,
                    cur_spk_snap.get("speaker_ref", ""),
                    self.hub.wg.get_memory_generation_fast(),
                    self.hub.hw_bb.format_compact_header(),
                )
                if cur_sig != self._last_sent_qwen_sig:
                    # Force parent _run_turn_pipeline to push fresh session.update with latest visual/speaker/memory/hardware context!
                    self._qwen_has_visual = None
                if error := _dispatch_error():
                    return error
                audio = wav_f32 if wav_f32 is not None and len(wav_f32) > 0 else None
                if await _start_chat_turn(audio):
                    return _accepted()
                return _dispatch_error() or "dispatch_dropped"

        # gate_label == "K" -> distinguish <15ms read-only HW state query vs full Skill Orchestrator!
        if sub.route == "HW_STATE_FAST_QUERY":
            log(f"INTENT_ROUTE route=HW_STATE_FAST_QUERY (5state=K, domains={sub.hw_domains}) text={text!r}")
            await self.send_json({"type": "route_debug", "route": "HW_STATE_FAST_QUERY", "reason": f"5态语义门控 K -> 硬件黑板直查({sub.hw_domains})", "text": text})
            hw_now, facts = await self.loop.run_in_executor(
                self.engine.cpu_exec, self.hub.read_scoped_hardware_facts,
                sub.hw_domains, self.principal_role, self.principal_id,
            )
            if error := _dispatch_error():
                return error
            self.hub.hw_bb.update_snapshot(hw_now)
            self.hub.bb.add_trace("HW_FAST_QUERY", f"⚡ 硬件状态直查({sub.hw_domains}): 「{text}」")
            prompt = (
                f"用户刚才问：「{text}」\n"
                f"以下是机器人刚刚实测的真实硬件状态，请严格依据这些实测数据用简短自然的 1~2 句口语直接回答用户，严禁编造：\n{facts}"
            )
            if not bound_request:
                await self.send_json({"type": "state", "state": "thinking"})
            started = await self._call_start_text_turn(
                prompt, display_user_text=text, record_user=True, priority_tag="P1",
                speaker_snap=_QWEN_NO_SPEAKER_CONTEXT,
                expected_gen_pair=(eff_rgen, eff_sgen), expected_replace_turn_id=expected_replace_turn_id,
                expected_mute_gen=mute_gen, expected_person_forget_gen=forget_gen,
                authorization_check=authorization_check,
            )
            if started is False:
                return _dispatch_error() or "dispatch_dropped"
            await self._push_robot_state(force=True)
            return _accepted()

        log(f"INTENT_ROUTE route=EMBODIED_SKILL_DAG (5state=K) text={text!r}")
        _record_user_history()
        ctrl_ex_ws = getattr(self.engine, "control_exec", None) or self.engine.cpu_exec
        if sub.reflex_action == "STOP_CHASSIS":
            brake = await _brake_for_dispatch()
            if error := _worker_rejection(brake):
                return error
            if not brake.get("ok") or expected_motion_stop_token is None:
                return "dispatch_dropped"
        if not self.is_auth_valid():
            await self.close_for_auth_revoked("auth_expired_or_revoked")
            return target_auth_error
        if error := _dispatch_error():
            return error
        if sub.reflex_action in ("SLOW_DOWN", "SPEED_UP"):
            if _motion_control_aborted():
                return _control_error() or "dispatch_dropped"
            result = await self.loop.run_in_executor(
                ctrl_ex_ws,
                lambda: self.hub.orch.handle_reflex_signal(
                    sub.reflex_action, expected_reset_gen=eff_rgen, caller_role=self.principal_role,
                    caller_principal_id=self.principal_id, abort_check=_motion_control_aborted,
                    expected_motion_stop_token=expected_motion_stop_token,
                ),
            )
            if error := _worker_rejection(result):
                return error
            if _motion_control_aborted():
                return _control_error() or "dispatch_dropped"
        await self.send_json({"type": "route_debug", "route": "EMBODIED_SKILL_DAG", "reason": "5态语义门控直判 K (异步并发 Skill DAG)", "text": text})
        if self.is_ai_speaking():
            await self.cancel_active_turn("embodied_skill", expected_turn_id=expected_replace_turn_id)
        if not record_on_accept:
            await self.send_json({"type": "state", "state": "thinking"})
        if error := _dispatch_error():
            return error
        spk_ref = str(cur_spk_snap.get("speaker_ref") or "")
        present = list(cur_spk_snap.get("registered_present") or ())
        planner_camera_gen = expected_camera_gen if spk_ref or present else None
        result = await self.loop.run_in_executor(
            (getattr(self.engine, 'orch_exec', None) or self.engine.cpu_exec),
            lambda: self.hub.orch.handle_utterance(
                text,
                reflex_action=None if sub.reflex_action == "STOP_CHASSIS" else sub.reflex_action,
                async_mode=True,
                wait_ack_timeout=0.0,
                origin="user",
                speaker_person_id=spk_ref,
                present_person_ids=present,
                expected_reset_gen=eff_rgen,
                caller_role=self.principal_role,
                caller_principal_id=self.principal_id,
                session_id=self.session_id,
                origin_session_reset_gen=eff_sgen,
                abort_check=_control_aborted,
                expected_motion_stop_token=expected_motion_stop_token,
                speaker_context_stale=(
                    lambda: not self._camera_generation_is_current(planner_camera_gen)
                ) if planner_camera_gen is not None else None,
            ),
        )
        if isinstance(result, dict) and result.get("dropped") == "planning_busy":
            return await _report_planner_busy(result)
        if error := _worker_rejection(result):
            return error
        if record_on_accept and _session_error() is None:
            await self.send_json({"type": "state", "state": "thinking"})
        await self._push_robot_state(force=True)
        return _accepted()

    def _apply_vision_chat_guard(
        self,
        gate_label: str,
        gate_scores: dict[str, float],
        *,
        text: str,
        ai_speaking: bool,
        vis: dict[str, Any],
        meta: dict[str, Any],
    ) -> tuple[str, str]:
        spk = vis.get("active_speaker") or {}
        if bool(spk.get("registered")):
            return gate_label, ""
        if (
            gate_label == "C"
            and (not ai_speaking)
            and self.video_enabled
            and bool(vis.get("cam_on"))
            and (not WAKEWORD_RE.search(text))
        ):
            p_c_score = float(gate_scores.get("C", 0.0))
            if vis.get("scene") == "无人遮挡" and p_c_score < 0.96:
                meta["post_guard_reason"] = "R_NO_FACE_CHAT_GUARD"
                return "R", "R_NO_FACE_CHAT_GUARD"
            if (
                self.engagement.current_state() == "PASSIVE_BACKGROUND"
                and vis.get("pose") in ("侧向旁人", "背对")
                and p_c_score < 0.985
            ):
                meta["post_guard_reason"] = "R_OFF_AXIS_PASSIVE_CHAT_GUARD"
                return "R", "R_OFF_AXIS_PASSIVE_CHAT_GUARD"
        return gate_label, ""

    def _reject_conversational_burst(self) -> None:
        quiet_before_rejection = self.silence_ms
        self._reset_speech_burst()
        self.rejected_until_silence = quiet_before_rejection < base_srv.SILENCE_RESET_REJECT_MS
        self.silence_since_reject_ms = quiet_before_rejection if self.rejected_until_silence else 0

    def _observe_stop_only_audio(
        self, frame: np.ndarray, *, is_voiced: bool, capture_after_ms: int | None,
    ) -> None:
        """Capture separated stop candidates when ordinary speech dispatch cannot open a new burst."""
        capture = self._stop_only_capture
        if is_voiced:
            self._stop_only_voice_seq += 1
            if capture is None and capture_after_ms is not None and self._stop_only_quiet_ms >= capture_after_ms:
                capture = self._stop_only_capture = _StopOnlyCapture([], self.hub.hal.get_chassis_stop_token())
            self._stop_only_quiet_ms = 0
        else:
            self._stop_only_quiet_ms = min(base_srv.BARGE_SHORT_END_MS, self._stop_only_quiet_ms + 20)
        if capture is None:
            return
        frames = capture.frames
        if len(frames) >= self._STOP_ONLY_MAX_FRAMES:
            # Reject an overlong capture rather than transcribe a truncated sentence.
            self._stop_only_capture = None
            return
        frames.append(frame)
        if self._stop_only_quiet_ms < base_srv.BARGE_SHORT_END_MS:
            return
        self._stop_only_capture = None
        if len(frames) * 20 - self._stop_only_quiet_ms < base_srv.VAD_START_FRAMES * 20:
            return
        stop_token = capture.motion_stop_token
        if self._motion_stop_token_is_stale(stop_token) or not self.hub.hal.is_moving() or not self.is_auth_valid():
            return
        self._stop_only_next = _StopOnlyClip(
            np.concatenate(frames), self.burst_epoch, self._stop_only_voice_seq, self._current_gen_pair(), stop_token,
            self.current_turn.turn_id if self.current_turn else 0, self.is_ai_speaking(),
        )
        if self._stop_only_task is None or self._stop_only_task.done():
            self._stop_only_task = self._track_pending_task(asyncio.create_task(self._drain_stop_only_clips()))

    async def _drain_stop_only_clips(self) -> None:
        while self._stop_only_next is not None:
            clip = self._stop_only_next
            self._stop_only_next = None

            def capture_is_current() -> bool:
                return (
                    self.burst_epoch == clip.burst_epoch
                    and self._stop_only_voice_seq == clip.voice_sequence
                    and not self._session_dispatch_stale(*clip.generations)
                )

            if not capture_is_current():
                continue
            try:
                text, tags = await self.loop.run_in_executor(self.engine.fast_gpu_exec, self.engine.transcribe_sv, clip.wav)
            except Exception as exc:
                log(f"STOP_ONLY_ASR_FAILED: {type(exc).__name__}")
                continue
            await self._try_local_emergency_stop(
                clip.wav, text, tags, ai_speaking=clip.ai_speaking, epoch=clip.burst_epoch,
                expected_gen_pair=clip.generations, target_turn_id=clip.playback_turn_id,
                reset_burst_on_commit=True, capture_is_current=capture_is_current,
                expected_motion_stop_token=clip.motion_stop_token,
            )

    async def _try_local_emergency_stop(
        self,
        wav_f32: np.ndarray,
        text: str,
        tags: list[str],
        *,
        ai_speaking: bool,
        epoch: int,
        expected_gen_pair: tuple[int, int],
        target_turn_id: int | None,
        snap_voiced_seq: int | None = None,
        reset_burst_on_commit: bool = False,
        is_prefix_probe: bool = False,
        capture_is_current: Callable[[], bool] | None = None,
        expected_motion_stop_token: int | None = None,
    ) -> bool:
        snap_bb_gen, snap_sess_gen = expected_gen_pair

        def capture_stale() -> bool:
            return (
                self._session_dispatch_stale(snap_bb_gen, snap_sess_gen)
                or (snap_voiced_seq is not None and not self._is_burst_still_current(epoch, snap_voiced_seq))
                or (capture_is_current is not None and not capture_is_current())
            )

        # An active prefix may continue into a question. Let an end-of-phrase check recognize the stop.
        if is_prefix_probe or not is_narrow_emergency_stop_utterance(text) or capture_stale():
            return False

        read_stop_token = getattr(self.hub.hal, "get_chassis_stop_token", None)
        moving = getattr(self.hub.hal, "is_moving", None)
        stop_token = expected_motion_stop_token
        if stop_token is None and callable(read_stop_token):
            stop_token = read_stop_token()

        def admission_stale() -> bool:
            return (
                capture_stale()
                or self._motion_stop_token_is_stale(stop_token)
                or (callable(moving) and not moving())
            )

        if admission_stale():
            return False
        # Live motion can precede its appearance in the blackboard snapshot.
        hw_stop_snap = self.hub.hw_bb.snapshot()
        mob_mode_now = str(((hw_stop_snap.get("mobility") or {}).get("motion_mode") or "IDLE"))
        if mob_mode_now == "IDLE" and callable(moving):
            hw_stop_snap = dict(hw_stop_snap)
            mob_d = dict(hw_stop_snap.get("mobility") or {})
            mob_d["motion_mode"] = "NAV"
            hw_stop_snap["mobility"] = mob_d
        if not is_narrow_emergency_chassis_stop(text, hw_stop_snap):
            return False

        ac_stop = compute_acoustic_features(wav_f32)
        eff_rms_stop = g5.compensate_aec_loudness(ac_stop["active_rms_dbfs"], ai_speaking)
        if eff_rms_stop is None:
            eff_rms_stop = ac_stop["active_rms_dbfs"]
        passed_stop, _, stop_snr = evaluate_l1_acoustic_gate(
            active_rms_dbfs=ac_stop["active_rms_dbfs"],
            eff_active_rms_dbfs=eff_rms_stop,
            noise_floor_dbfs=self.noise_floor.get_floor_dbfs(),
            text=text,
            tags=tags,
            vis_summary={"cam_on": False, "scene": "未知", "pose": "未知", "lip": "未知"},
            engage_state="ACTIVE_ENGAGED",
            vision_veto_enabled=False,
        )
        if not passed_stop or admission_stale():
            return False
        brake = await _run_emergency_brake(
            self.engine, self.hub.orch, snap_bb_gen,
            caller_role=self.principal_role, caller_principal_id=self.principal_id,
            abort_check=admission_stale,
        )
        if brake.get("dropped"):
            return True
        if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch and not capture_stale():
            self._reset_speech_burst()
        if self.is_ai_speaking():
            await self.cancel_active_turn("reflex_stop", expected_turn_id=target_turn_id)
        if brake.get("ok"):
            await self.loop.run_in_executor(
                getattr(self.engine, "control_exec", None) or self.engine.cpu_exec,
                lambda: self.hub.orch._execute_cancel_all(
                    text, expected_reset_gen=snap_bb_gen, caller_role=self.principal_role,
                    caller_principal_id=self.principal_id, session_id=self.session_id,
                    origin_session_reset_gen=snap_sess_gen,
                    abort_check=lambda: self._is_gen_stale(snap_bb_gen, snap_sess_gen) or not self.is_auth_valid(),
                    expected_stop_fence=brake.get("_cancel_fence"),
                ),
            )
        stop_meta = {
            **ac_stop,
            "dur_s": round(len(wav_f32) / IN_RATE, 3),
            "snr_db": stop_snr,
            "probe": is_prefix_probe,
            "ai_speaking": ai_speaking,
            "task_state": compute_gate_task_state(hw_stop_snap),
            "voice_muted": self._is_voice_muted_now(),
            "scores": {"C": 0.0, "K": 1.0, "B": 0.0, "W": 0.0, "R": 0.0},
        }
        log(f"GATE_5STATE decision=K_EMERGENCY_CHASSIS_STOP muted={int(stop_meta['voice_muted'])} epoch={epoch} text={text!r}")
        await self._emit_gate_debug("K_EMERGENCY_CHASSIS_STOP", "K", text, stop_meta)
        await self._push_robot_state(force=True)
        return True

    async def _evaluate_and_route(
        self,
        wav_f32: np.ndarray,
        *,
        expected_gen_pair: tuple[int, int] | None = None,
        capture_fences: SpeechCaptureFences | None = None,
        **decision: Any,
    ) -> None:
        camera_gen = self._capture_camera_generation()
        context = {
            "expected_gen_pair": expected_gen_pair if expected_gen_pair is not None else self._current_gen_pair(),
            "capture_fences": capture_fences or self._capture_speech_fences(),
            "snap_forget_gen": self._person_forget_state()[0],
        }
        try:
            await self._evaluate_voice_turn(wav_f32, camera_gen=camera_gen, **context, **decision)
        except _RetryVoiceWithoutCamera as retry:
            # Preserve the original transcript and admission fences. A resumed camera belongs to later turns.
            decision["pre_sv"] = retry.transcript
            await self._evaluate_voice_turn(wav_f32, camera_gen=None, **context, **decision)

    async def _evaluate_voice_turn(
        self,
        wav_f32: np.ndarray,
        *,
        camera_gen: int | None,
        snap_forget_gen: int,
        expected_gen_pair: tuple[int, int],
        capture_fences: SpeechCaptureFences,
        is_prefix_probe: bool,
        ai_speaking: bool,
        epoch: int,
        delta_t_s: float | None,
        probe_step: int = 0,
        pre_sv: tuple[str, list[str], float | None] | None = None,
        barge_confirmed: bool = False,
        speech_start_mono: float | None = None,
        speech_end_mono: float | None = None,
        snap_voiced_seq: int | None = None,
        reset_burst_on_commit: bool = False,
        target_turn_id: int | None = None,
        pcm_start_mono: float | None = None,
    ) -> None:
        t0 = time.monotonic()
        snap_bb_gen, snap_sess_gen = expected_gen_pair
        self._is_voice_muted_now()
        snap_mute_gen = capture_fences.mute_generation
        voice_stop_token = capture_fences.motion_stop_token
        brake_intent = False
        use_camera = camera_gen is not None
        vision_epoch = (snap_bb_gen, snap_sess_gen, snap_forget_gen)
        eou_prob = None

        def _turn_stale() -> bool:
            return (
                self._session_dispatch_stale(snap_bb_gen, snap_sess_gen)
                or getattr(self, "_voice_mute_gen", 0) != snap_mute_gen
                or self._person_forget_state() != (snap_forget_gen, 0)
                or (brake_intent and self._motion_stop_token_is_stale(voice_stop_token))
            )

        def _decision_stale() -> bool:
            if _turn_stale():
                return True
            if self._camera_generation_is_current(camera_gen):
                return False
            if reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq):
                return True
            if is_prefix_probe and (not self.in_speech or self.burst_epoch != epoch):
                return True
            raise _RetryVoiceWithoutCamera((raw_text, tags, eou_prob))

        if self._is_gen_stale(snap_bb_gen, snap_sess_gen):
            return
        snap_proposal_id = capture_fences.proposal_id or "__NO_PROPOSAL__"
        if pre_sv is not None:
            text, tags, eou_prob = pre_sv
        else:
            text, tags = await self.loop.run_in_executor(self.engine.fast_gpu_exec, self.engine.transcribe_sv, wav_f32)
        if self._is_gen_stale(snap_bb_gen, snap_sess_gen):
            return
        raw_text = text
        narrow_stop = is_narrow_emergency_stop_utterance(text)
        if is_prefix_probe and narrow_stop:
            # Let the local end-of-phrase check finish the stop without conversational rejection.
            return
        brake_intent = not is_prefix_probe and (narrow_stop or has_leading_chassis_stop(text))
        if narrow_stop:
            if await self._try_local_emergency_stop(
                wav_f32, text, tags, ai_speaking=ai_speaking, epoch=epoch,
                expected_gen_pair=(snap_bb_gen, snap_sess_gen), target_turn_id=target_turn_id,
                snap_voiced_seq=snap_voiced_seq, reset_burst_on_commit=reset_burst_on_commit,
                expected_motion_stop_token=voice_stop_token,
            ):
                return
        if _decision_stale():
            if reset_burst_on_commit and self._is_burst_still_current(epoch, snap_voiced_seq):
                self._reset_speech_burst()
            return
        text = g5.normalize_gate_transcript(text)

        async def _classify_for_routing(
            classify: Callable[[], tuple[str, dict[str, float], float]],
            meta: dict[str, Any],
        ) -> tuple[str, dict[str, float], float] | None:
            try:
                return await self.loop.run_in_executor(self.engine.fast_gpu_exec, classify)
            except g5.GatePromptTooLong:
                if _decision_stale() or (reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq)):
                    return None
                if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
                    self._reset_speech_burst()
                await self._emit_gate_debug("R_UTTERANCE_TOO_LONG", "R", text, meta)
                return None

        if eou_prob is None:
            eou_prob = await self.loop.run_in_executor(self.engine.cpu_exec, self.engine.predict_eou, text)
        if _decision_stale():
            return
        task_state = await self._scoped_gate_task_state()
        if _decision_stale():
            return
        unmute_on_accept = False
        if self._is_voice_muted_now():
            if not text:
                if reset_burst_on_commit and self._is_burst_still_current(epoch, snap_voiced_seq):
                    self._reset_speech_burst()
                return
            has_wake = bool(WAKEWORD_RE.search(text))
            is_unmute = is_unmute_session_command(text)
            is_mute = is_mute_session_command(text)
            if is_prefix_probe:
                if (has_wake or is_unmute) and (not is_mute):
                    pass
                else:
                    return
            elif is_mute or ((not has_wake) and (not is_unmute)):
                if reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq):
                    return
                if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
                    self._reset_speech_burst()
                mute_meta = {
                    "dur_s": round(len(wav_f32) / IN_RATE, 3),
                    "eou_prob": round(eou_prob, 3),
                    "probe": False,
                    "ai_speaking": ai_speaking,
                    "delta_t_s": delta_t_s,
                    "task_state": task_state,
                    "voice_muted": True,
                }
                log(
                    f"GATE_5STATE decision=R_VOICE_MUTED task={task_state} ai_spk={int(bool(ai_speaking))} epoch={epoch} text={text!r}"
                )
                await self._emit_gate_debug("R_VOICE_MUTED", "R", text, mute_meta)
                self.last_gray_reject = None
                return
            elif is_unmute:
                passed_unm, unm_reason, unm_meta = await self.loop.run_in_executor(
                    self.engine.cpu_exec,
                    self._acoustic_vision_check,
                    wav_f32,
                    text,
                    tags,
                    ai_speaking,
                    speech_start_mono,
                    speech_end_mono,
                    False,
                    pcm_start_mono,
                    use_camera,
                )
                unm_meta["_vision_epoch"] = vision_epoch
                unm_meta["_camera_generation"] = camera_gen
                unm_vis_full = unm_meta.pop("_vis_full", {})
                unm_pending_w = unm_meta.pop("_pending_fusion_writes", [])
                if _decision_stale():
                    return
                if reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq):
                    return
                if not passed_unm:
                    if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
                        self._reset_speech_burst()
                    await self._emit_gate_debug(unm_reason, "R", text, unm_meta)
                    return
                if use_camera and unm_pending_w:
                    await self._commit_deferred_fusion_writes(
                        unm_pending_w, snap_bb_gen=snap_bb_gen, snap_sess_gen=snap_sess_gen,
                        snap_forget_gen=snap_forget_gen, expected_camera_gen=camera_gen,
                    )
                if _decision_stale() or (reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq)):
                    return
                if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
                    self._reset_speech_burst()
                if isinstance(unm_vis_full, dict) and unm_vis_full:
                    self._commit_visual_fusion_result(unm_vis_full, expected_person_forget_gen=snap_forget_gen)
                self._set_voice_muted(False)
                snap_mute_gen = self._voice_mute_gen
                await self.send_json({"type": "voice_mute_status", "muted": False})
                unmute_meta = {
                    "dur_s": round(len(wav_f32) / IN_RATE, 3),
                    "eou_prob": round(eou_prob, 3),
                    "probe": False,
                    "ai_speaking": ai_speaking,
                    "delta_t_s": delta_t_s,
                    "task_state": task_state,
                    "voice_muted": False,
                }
                log(
                    f"GATE_5STATE decision=C_VOICE_UNMUTED task={task_state} ai_spk={int(bool(ai_speaking))} epoch={epoch} text={text!r}"
                )
                await self._emit_gate_debug("C_VOICE_UNMUTED", "C", text, unmute_meta)
                if _turn_stale():
                    return
                speaker_snap = (
                    self._get_valid_speaker_snapshot(vis_override=unm_vis_full, observed_speech=True)
                    if self._camera_generation_is_current(camera_gen) else _QWEN_NO_SPEAKER_CONTEXT
                )
                await self._acknowledge_voice_unmute(
                    text, target_turn_id=target_turn_id, gen_pair=(snap_bb_gen, snap_sess_gen),
                    mute_gen=snap_mute_gen, forget_gen=snap_forget_gen, speaker_snap=speaker_snap,
                )
                return
            else:
                # Defer unmuting wakeword utterance until L1 + 5-State Gate + post-guards ACTUALLY accept it!
                unmute_on_accept = True

        if (not is_prefix_probe) and barge_confirmed:
            if not text:
                if reset_burst_on_commit and self._is_burst_still_current(epoch, snap_voiced_seq):
                    self._reset_speech_burst()
                return
            ac = compute_acoustic_features(wav_f32)
            eff_rms_bc = g5.compensate_aec_loudness(ac["active_rms_dbfs"], True)
            if eff_rms_bc is None:
                eff_rms_bc = ac["active_rms_dbfs"]

            vis_full_bc = await self.loop.run_in_executor(
                self.engine.cpu_exec,
                lambda: self._speech_visual_summary(
                    wav_f32,
                    hf_ratio=ac["hf_ratio"],
                    eff_rms_dbfs=eff_rms_bc,
                    snr_db=round(eff_rms_bc - self.noise_floor.get_floor_dbfs(), 2),
                    speech_start_mono=speech_start_mono,
                    speech_end_mono=speech_end_mono,
                    pcm_start_mono=pcm_start_mono,
                    use_camera=use_camera,
                ),
            )
            if _decision_stale():
                return
            if reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq):
                return
            bc_pending_w = vis_full_bc.pop("_pending_fusion_writes", []) if isinstance(vis_full_bc, dict) else []
            if use_camera and bc_pending_w:
                await self._commit_deferred_fusion_writes(
                    bc_pending_w, snap_bb_gen=snap_bb_gen, snap_sess_gen=snap_sess_gen,
                    snap_forget_gen=snap_forget_gen, expected_camera_gen=camera_gen,
                )
            if _decision_stale():
                return
            self._commit_visual_fusion_result(vis_full_bc, expected_person_forget_gen=snap_forget_gen)
            vis_sum = strip_private_summary_fields(vis_full_bc)
            meta_bc: dict[str, Any] = {
                **ac, "dur_s": round(len(wav_f32) / IN_RATE, 3), "eou_prob": round(eou_prob, 3),
                "probe": False, "ai_speaking": True, "delta_t_s": delta_t_s, "task_state": task_state,
                "vision": vis_sum, "_vision_epoch": vision_epoch, "_camera_generation": camera_gen,
            }
            mute_kind_bc = classify_mute_session_command(text)
            pure_stop_bc = is_pure_stop_command(text)
            can_stop_bc = await self._can_stop_conversation(text, mute_kind_bc, pure_stop=pure_stop_bc)
            if _decision_stale() or (reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq)):
                return
            if mute_kind_bc is not None and can_stop_bc:
                if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
                    self._reset_speech_burst()
                rolled = await self._enter_voice_mute(
                    mute_kind_bc, target_turn_id=target_turn_id, can_commit=lambda: not _turn_stale(),
                )
                if rolled is None:
                    return
                log(
                    f"GATE_5STATE decision=R_VOICE_MUTED_ENTER mode={mute_kind_bc} task={task_state} ai_spk=1 epoch={epoch} rolled_back={rolled} text={text!r}"
                )
                await self._emit_gate_debug("R_VOICE_MUTED_ENTER", "R", text, meta_bc)
                return
            if pure_stop_bc and can_stop_bc:
                if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
                    self._reset_speech_burst()
                rolled = await self._stop_conversational_playback(target_turn_id)
                if rolled is None:
                    return
                log(
                    f"GATE_5STATE decision=A_PURE_STOP_SILENT task={task_state} ai_spk=1 epoch={epoch} rolled_back={rolled} text={text!r}"
                )
                await self._emit_gate_debug("A_PURE_STOP_SILENT", "R", text, meta_bc)
                return
            # Run 5-state classifier to separate C vs K AND retract false prefix barge-ins on deterministic/overwhelming R!
            bc_hist = self._get_fresh_gate_history()
            gate_result = await _classify_for_routing(
                lambda: self.engine.classify_gate_5state(
                    text=text, ai_speaking=False, is_prefix=False, task_state=task_state,
                    delta_t_s=delta_t_s, eou_prob=eou_prob, loudness_dbfs=None,
                    hf_ratio=ac["hf_ratio"], dur_s=meta_bc["dur_s"], tags=tags,
                    recent_history=bc_hist, cam_on=bool(vis_sum.get("cam_on")),
                    scene=vis_sum["scene"], pose=vis_sum["pose"], lip=vis_sum["lip"],
                ),
                meta_bc,
            )
            if gate_result is None:
                return
            lbl_bc, sc_bc, cls_ms = gate_result
            gate_activity = await self._read_gate_activity()
            if _decision_stale():
                return
            if reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq):
                return
            lbl_bc, bc_guard_rsn = IntentRouter.apply_gate_5state_post_guard(
                lbl_bc,
                sc_bc,
                text=text,
                task_state=task_state,
                ai_speaking=True,
                is_prefix=False,
                **gate_activity,
            )
            if bc_guard_rsn:
                meta_bc["post_guard_reason"] = bc_guard_rsn
            meta_bc["scores"] = sc_bc
            meta_bc["cls_ms"] = cls_ms
            if (lbl_bc == "R" and bc_guard_rsn) or should_retract_barge_confirmed(
                lbl_bc,
                sc_bc,
                pose=vis_sum["pose"],
                lip=vis_sum["lip"],
                vision_veto_enabled=VISION_GATE_VETO,
                post_guard_reason=bc_guard_rsn,
            ) or (VISION_GATE_VETO and bool(vis_sum.get("mutual_chat")) and not WAKEWORD_RE.search(text)) or (lbl_bc not in ("C", "K")):
                if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
                    self._reset_speech_burst()
                self.engagement.record_outcome(
                    accepted=False,
                    mutual_chat=(bool(vis_sum.get("mutual_chat")) if VISION_GATE_VETO else False),
                )
                await self._emit_gate_debug("R_BARGE_RETRACT", "R", text, meta_bc)
                self.last_gray_reject = None
                return
            chosen_ck = lbl_bc
            kf_budget_bc = 2 if _VISUAL_QA_HINT_RE.search(text) else 1
            keyframes = (
                await self.loop.run_in_executor(
                    self.engine.vision_exec,
                    lambda: self.visual_tracker.select_keyframes(
                        speech_start_mono or self.barge_start_mono,
                        end_mono=speech_end_mono,
                        max_kf=kf_budget_bc,
                        annotate_som=True,
                        summary=vis_full_bc,
                        max_width=KEYFRAME_MAX_WIDTH,
                        jpeg_quality=KEYFRAME_JPEG_QUALITY,
                    ),
                )
                if (chosen_ck == "C" and use_camera)
                else []
            )
            if _decision_stale():
                return
            if reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq):
                return
            if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
                self._reset_speech_burst()
            self.engagement.record_outcome(accepted=True, mutual_chat=False)
            self.av_fusion.record_engaged_speaker(vis_full_bc)
            bc_spk_snap = self._get_valid_speaker_snapshot(vis_override=vis_full_bc, observed_speech=True)
            if unmute_on_accept:
                self._set_voice_muted(False)
                snap_mute_gen = self._voice_mute_gen
                await self.send_json({"type": "voice_mute_status", "muted": False})
            if self.is_ai_speaking():
                await self.cancel_active_turn("barge_in", expected_turn_id=target_turn_id)
            await self._emit_gate_debug(f"{chosen_ck}_BARGE_CONFIRMED", chosen_ck, text, meta_bc)
            if _turn_stale():
                return
            self.last_gray_reject = None
            await self.send_json({"type": "input_text", "text": text})
            await self._call_dispatch_from_5state(
                chosen_ck,
                wav_f32,
                text,
                keyframes,
                proposal_id=snap_proposal_id,
                expected_reset_gen=snap_bb_gen,
                expected_sess_gen=snap_sess_gen,
                speaker_snap=bc_spk_snap,
                expected_replace_turn_id=target_turn_id,
                expected_mute_gen=snap_mute_gen,
                expected_person_forget_gen=snap_forget_gen,
                expected_camera_gen=camera_gen,
                enrollment_reference_mono=speech_end_mono if use_camera else None,
                expected_motion_stop_token=voice_stop_token,
                allow_camera_fallback=not VISION_GATE_VETO,
            )
            return

        passed_l1, l1_reason, meta = await self.loop.run_in_executor(
            self.engine.cpu_exec,
            self._acoustic_vision_check,
            wav_f32,
            text,
            tags,
            ai_speaking,
            speech_start_mono,
            speech_end_mono,
            is_prefix_probe,
            pcm_start_mono,
            use_camera,
        )
        meta["_vision_epoch"] = vision_epoch
        meta["_camera_generation"] = camera_gen
        vis_full_raw = meta.pop("_vis_full", {})
        pending_fusion_writes = meta.pop("_pending_fusion_writes", [])
        if _decision_stale():
            return
        meta["eou_prob"] = round(eou_prob, 3)
        meta["probe"] = is_prefix_probe
        meta["ai_speaking"] = ai_speaking
        meta["delta_t_s"] = delta_t_s
        meta["task_state"] = task_state

        def _fmt_vis_log(v: dict[str, Any]) -> str:
            spk = v.get("active_speaker") or {}
            spk_tag = spk.get("display_name") or spk.get("anon_id") or "-"
            vm = v.get("voice_match") or {}
            return (
                f"cam={'on' if v.get('cam_on') else 'off'} "
                f"scene={v.get('scene', '?')} pose={v.get('pose', '?')} lip={v.get('lip', '?')} "
                f"tier={v.get('vis_tier', '?')} px={v.get('face_px', 0)} yaw_deg={v.get('yaw_deg')} "
                f"lip_act={v.get('lip_act')} mutual={int(bool(v.get('mutual_chat')))} "
                f"shift={int(bool(v.get('gaze_shift_to_robot')))} spk={spk_tag} "
                f"vp={vm.get('source', '-')} f0={vm.get('f0_hz')} dhf={v.get('acoustic_facing_hint', '-')} "
                f"sw={int(bool(v.get('speaker_switched')))} n_frames={v.get('n_recent', 0)} vis_reason={v.get('reason', '?')}"
            )

        if not passed_l1:
            meta["gate_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
            hard_l1 = l1_reason in {"R_FAR_FIELD_ABS", "R_FAR_FIELD_ADAPTIVE", "R_LOW_SNR", "R_PARALINGUISTIC"}
            if is_prefix_probe and (hard_l1 or probe_step >= 1) and self._is_burst_still_current(epoch, snap_voiced_seq) and self.in_speech and self.burst_epoch == epoch:
                self._reject_conversational_burst()
            if (not is_prefix_probe) and reset_burst_on_commit and self._is_burst_still_current(epoch, snap_voiced_seq):
                self._reset_speech_burst()
            if (not is_prefix_probe) and text:
                log(
                    f"GATE_L1_REJECT reason={l1_reason} ai_spk={int(bool(ai_speaking))} epoch={epoch} "
                    f"rms={meta.get('eff_active_rms_dbfs')} nf={meta.get('noise_floor_dbfs')} snr={meta.get('snr_db')} "
                    f"eng={meta.get('engage_state')} vis=({_fmt_vis_log(meta.get('vision') or {})}) text={text!r}"
                )
                await self._emit_gate_debug(l1_reason, "R", text, meta)
            return

        if reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq):
            return

        norm = normalize_for_backchannel(text)
        # Do NOT swallow short confirmations ("好"/"嗯"/"行") as backchannel when awaiting resume OR proactive proposal confirmation!
        if (
            ai_speaking
            and (not is_prefix_probe)
            and (not self.hub.bb.has_awaiting_resume_confirm())
            and (self.hub.bb.get_pending_proposal() is None)
            and meta["dur_s"] <= BACKCHANNEL_MAX_DUR_S
            and norm in BACKCHANNEL_SET
        ):
            if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
                self._reset_speech_burst()
            meta["gate_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
            log(
                f"GATE_B_FAST ai_spk=1 epoch={epoch} vis=({_fmt_vis_log(meta.get('vision') or {})}) text={text!r}"
            )
            await self._emit_gate_debug("B_FAST", "B", text, meta)
            return

        vis = meta["vision"]
        if (not is_prefix_probe):
            if use_camera and pending_fusion_writes:
                await self._commit_deferred_fusion_writes(
                    pending_fusion_writes, snap_bb_gen=snap_bb_gen, snap_sess_gen=snap_sess_gen,
                    snap_forget_gen=snap_forget_gen, expected_camera_gen=camera_gen,
                )
            if _decision_stale():
                return
            if reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq):
                return
            if isinstance(vis_full_raw, dict) and vis_full_raw:
                self._commit_visual_fusion_result(vis_full_raw, expected_person_forget_gen=snap_forget_gen)
            mute_kind = classify_mute_session_command(text)
            post_speech_stop = (
                (not ai_speaking)
                and (delta_t_s is not None)
                and (float(delta_t_s) <= POST_SPEECH_PURE_STOP_WINDOW_S)
                and bool(_POST_SPEECH_EXPLICIT_STOP_RE.search(strip_all_punct(text)))
            )
            pure_stop = (ai_speaking or post_speech_stop) and is_pure_stop_command(text)
            can_stop = await self._can_stop_conversation(text, mute_kind, pure_stop=pure_stop)
            if _decision_stale() or (reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq)):
                return
            if mute_kind is not None and can_stop:
                if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
                    self._reset_speech_burst()
                rolled = await self._enter_voice_mute(
                    mute_kind, target_turn_id=target_turn_id, can_commit=lambda: not _turn_stale(),
                )
                if rolled is None:
                    return
                log(
                    f"GATE_5STATE decision=R_VOICE_MUTED_ENTER mode={mute_kind} task={task_state} ai_spk={int(bool(ai_speaking))} epoch={epoch} rolled_back={rolled} text={text!r}"
                )
                await self._emit_gate_debug("R_VOICE_MUTED_ENTER", "R", text, meta)
                return
            if pure_stop and can_stop:
                if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
                    self._reset_speech_burst()
                rolled = await self._stop_conversational_playback(target_turn_id)
                if rolled is None:
                    return
                log(
                    f"GATE_5STATE decision=A_PURE_STOP_SILENT task={task_state} ai_spk={int(bool(ai_speaking))} epoch={epoch} rolled_back={rolled} text={text!r}"
                )
                await self._emit_gate_debug("A_PURE_STOP_SILENT", "R", text, meta)
                return

        vis_engaged = True if (not VISION_GATE_VETO) else ((vis.get("pose") != "侧向旁人") and (vis.get("lip") != "静止"))
        hyst_veto_reason = ""
        if is_prefix_probe and ai_speaking and vis_engaged and is_explicit_barge_prefix(text):
            gate_label = "K" if task_state != "无" else "C"
            gate_scores = {"C": 0.0 if gate_label == "K" else 1.0, "K": 1.0 if gate_label == "K" else 0.0, "B": 0.0, "W": 0.0, "R": 0.0}
            cls_ms = 0.0
            reason = f"{gate_label}_EXPLICIT_BARGE"
        else:
            gate_history = self._get_fresh_gate_history()
            if ai_speaking and self.current_turn is not None:
                cur_spoken = self.current_turn.spoken_text.strip()
                if cur_spoken and (
                    not gate_history
                    or gate_history[-1].get("role") != "assistant"
                    or gate_history[-1].get("content") != cur_spoken
                ):
                    gate_history.append({"role": "assistant", "content": cur_spoken})
            gate_result = await _classify_for_routing(
                lambda: self.engine.classify_gate_5state(
                    text=text,
                    ai_speaking=ai_speaking,
                    is_prefix=is_prefix_probe,
                    task_state=task_state,
                    delta_t_s=delta_t_s,
                    eou_prob=eou_prob,
                    loudness_dbfs=None,  # Strict loudness invariance!
                    hf_ratio=meta["hf_ratio"],
                    dur_s=meta["dur_s"],
                    tags=tags,
                    recent_history=gate_history,
                    cam_on=vis["cam_on"],
                    scene=vis["scene"],
                    pose=vis["pose"],
                    lip=vis["lip"],
                ),
                meta,
            )
            if gate_result is None:
                return
            gate_label, gate_scores, cls_ms = gate_result
            split_promoted = False
            if (not is_prefix_probe) and vis_engaged:
                gate_label, split_promoted = resolve_5state_split_mass(gate_label, gate_scores)
            reason = f"{gate_label}_5STATE_SPLIT_PROMOTE" if split_promoted else f"{gate_label}_5STATE_15B"
            if not is_prefix_probe:
                gate_label, hyst_reason, hyst_info = self.engagement.apply_policy(
                    gate_label,
                    gate_scores,
                    text=text,
                    vis_summary=vis,
                    ai_speaking=ai_speaking,
                    is_prefix=is_prefix_probe,
                    task_state=task_state,
                )
                meta["hysteresis"] = hyst_info
                if hyst_reason:
                    reason = hyst_reason
                    if gate_label == "R":
                        hyst_veto_reason = hyst_reason

        if _decision_stale():
            return
        if reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq):
            return

        post_guard_reason = ""
        if not is_prefix_probe:
            gate_activity = await self._read_gate_activity()
            if _decision_stale() or (reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq)):
                return
            gate_label, _pg_rsn = IntentRouter.apply_gate_5state_post_guard(
                gate_label,
                gate_scores,
                text=text,
                task_state=task_state,
                ai_speaking=ai_speaking,
                is_prefix=is_prefix_probe,
                **gate_activity,
            )
            post_guard_reason = _pg_rsn or (hyst_veto_reason if gate_label == "R" else "")
            if _pg_rsn:
                reason = _pg_rsn
                meta["post_guard_reason"] = _pg_rsn
            elif post_guard_reason:
                meta["post_guard_reason"] = post_guard_reason
            else:
                gate_label, vis_guard_rsn = self._apply_vision_chat_guard(
                    gate_label,
                    gate_scores,
                    text=text,
                    ai_speaking=ai_speaking,
                    vis=vis,
                    meta=meta,
                )
                if vis_guard_rsn:
                    reason = vis_guard_rsn
                    post_guard_reason = vis_guard_rsn

        meta["scores"] = gate_scores
        meta["cls_ms"] = cls_ms
        meta["gate_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
        p_accept = float(gate_scores.get("C", 0.0)) + float(gate_scores.get("K", 0.0))

        if is_prefix_probe:
            clean_pref = strip_all_punct(text)
            if gate_label in ("C", "K"):
                if probe_step == 0 and not reason.endswith("_EXPLICIT_BARGE") and (len(clean_pref) <= 3 or p_accept < 0.90):
                    return
                can_confirm_barge = bool(self.in_speech and self.burst_epoch == epoch)
                barge_t0 = self.burst_start_mono
                cancel_rsn = (
                    "pure_stop"
                    if await self._can_stop_conversation(
                        text, classify_mute_session_command(text), pure_stop=is_pure_stop_command(text),
                    )
                    else "barge_in"
                )
                async with self._turn_switch_lock:
                    if _decision_stale() or self._current_emergency_turn() is not None:
                        return
                    cancelled = await self._cancel_active_turn_locked(cancel_rsn, expected_turn_id=target_turn_id)
                if cancelled and can_confirm_barge and self.in_speech and self.burst_epoch == epoch:
                    self.barge_confirmed = True
                    self.barge_start_mono = barge_t0
                await self._emit_gate_debug(f"{reason}_PREFIX", gate_label, text, meta)
                return
            r_thr = PREFIX_R_CONF_STEP0 if probe_step == 0 else PREFIX_R_CONF_LATER
            if gate_label == "R" and gate_scores.get("R", 0.0) >= r_thr:
                if not self._is_burst_still_current(epoch, snap_voiced_seq):
                    return
                if self.in_speech and self.burst_epoch == epoch:
                    self._reject_conversational_burst()
                await self._emit_gate_debug("R_PREFIX_KILL", "R", text, meta)
                return
            return

        # Gray-zone retry escalation (P(C)+P(K) >= GRAY_RETRY_MIN_PA within 10s; skip explicitly post-guarded R)
        gray_promoted = False
        previous_gray_reject = self.last_gray_reject
        next_gray_reject = previous_gray_reject
        if (not ai_speaking) and gate_label == "R" and not post_guard_reason:
            norm_cur = strip_all_punct(text)
            engaged_vis = True if (not VISION_GATE_VETO) else ((vis.get("pose") != "侧向旁人") and (vis.get("lip") != "静止"))
            if engaged_vis and p_accept >= GRAY_RETRY_MIN_PA and len(norm_cur) >= 3:
                now_m = time.monotonic()
                if (
                    previous_gray_reject is not None
                    and (now_m - previous_gray_reject[0]) <= GRAY_RETRY_WINDOW_S
                    and is_similar_retry(previous_gray_reject[1], norm_cur)
                ):
                    gate_label = "K" if gate_scores.get("K", 0.0) >= gate_scores.get("C", 0.0) else "C"
                    reason = f"{gate_label}_GRAY_RETRY"
                    gray_promoted = True
                    next_gray_reject = None
                else:
                    next_gray_reject = (now_m, norm_cur, p_accept)

        # Enforce final hysteresis, post-guards & vision chat guard AFTER any GRAY_RETRY promotion! (A-P1-11)
        if gray_promoted:
            gate_label, hyst_after_rsn, _ = self.engagement.apply_policy(
                gate_label, gate_scores, text=text, vis_summary=vis,
                ai_speaking=ai_speaking, is_prefix=False, task_state=task_state,
            )
            if hyst_after_rsn:
                reason = hyst_after_rsn
                meta["post_guard_reason"] = hyst_after_rsn
        if gray_promoted and gate_label != "R":
            gate_activity = await self._read_gate_activity()
            if _decision_stale() or (reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq)):
                return
            gate_label, post_guard_after = IntentRouter.apply_gate_5state_post_guard(
                gate_label,
                gate_scores,
                text=text,
                task_state=task_state,
                ai_speaking=ai_speaking,
                is_prefix=False,
                **gate_activity,
            )
            if post_guard_after:
                reason = post_guard_after
                meta["post_guard_reason"] = post_guard_after
            else:
                gate_label, vis_guard_after = self._apply_vision_chat_guard(
                    gate_label,
                    gate_scores,
                    text=text,
                    ai_speaking=ai_speaking,
                    vis=vis,
                    meta=meta,
                )
                if vis_guard_after:
                    reason = vis_guard_after

        if gate_label in ("C", "K") and ai_speaking and is_pure_stop_command(text) and await self._can_silent_stop_without_blocking():
            if _decision_stale() or (reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq)):
                return
            if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
                self._reset_speech_burst()
            if await self._stop_conversational_playback(target_turn_id) is None:
                return
            await self._emit_gate_debug("A_PURE_STOP_SILENT", "R", text, meta)
            return

        kf_budget = 2 if _VISUAL_QA_HINT_RE.search(text) else 1
        eff_vis_full = vis_full_raw
        if not isinstance(eff_vis_full, dict) or not eff_vis_full:
            eff_vis_full = self._last_vis_full if use_camera else {}
        keyframes = (
            await self.loop.run_in_executor(
                self.engine.vision_exec,
                lambda: self.visual_tracker.select_keyframes(
                    speech_start_mono or self.burst_start_mono,
                    end_mono=speech_end_mono,
                    max_kf=kf_budget,
                    annotate_som=True,
                    summary=eff_vis_full,
                    max_width=KEYFRAME_MAX_WIDTH,
                    jpeg_quality=KEYFRAME_JPEG_QUALITY,
                ),
            )
            if (gate_label == "C" and use_camera)
            else []
        )
        if _decision_stale():
            return
        if reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq):
            return
        if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
            self._reset_speech_burst()
        if self.last_gray_reject is previous_gray_reject:
            self.last_gray_reject = next_gray_reject
        meta["n_keyframes"] = len(keyframes)
        new_eng_state = self.engagement.record_outcome(
            accepted=(gate_label in ("C", "K")),
            mutual_chat=(bool(vis.get("mutual_chat")) if VISION_GATE_VETO else False),
        )
        if gate_label in ("C", "K"):
            self.av_fusion.record_engaged_speaker(eff_vis_full)
        meta["engage_state"] = new_eng_state
        log(
            f"GATE_5STATE decision={reason} task={task_state} ai_spk={int(bool(ai_speaking))} epoch={epoch} "
            f"snr={meta.get('snr_db')} eng={new_eng_state} vis=({_fmt_vis_log(vis)}) text={text!r} scores={gate_scores} cls_ms={cls_ms}"
        )
        await self._emit_gate_debug(reason, gate_label, text, meta)
        if gate_label not in ("C", "K") or _turn_stale():
            return

        cur_spk_snap = (
            self._get_valid_speaker_snapshot(vis_override=eff_vis_full, observed_speech=True)
            if self._camera_generation_is_current(camera_gen) else _QWEN_NO_SPEAKER_CONTEXT
        )
        if unmute_on_accept:
            self._set_voice_muted(False)
            snap_mute_gen = self._voice_mute_gen
            await self.send_json({"type": "voice_mute_status", "muted": False})
        self.last_gray_reject = None
        await self.send_json({"type": "input_text", "text": text})
        await self._call_dispatch_from_5state(
            gate_label,
            wav_f32,
            text,
            keyframes,
            proposal_id=snap_proposal_id,
            expected_reset_gen=snap_bb_gen,
            expected_sess_gen=snap_sess_gen,
            speaker_snap=cur_spk_snap,
            expected_replace_turn_id=target_turn_id,
            expected_mute_gen=snap_mute_gen,
            expected_person_forget_gen=snap_forget_gen,
            expected_camera_gen=camera_gen,
            enrollment_reference_mono=speech_end_mono if use_camera else None,
            expected_motion_stop_token=voice_stop_token,
            allow_camera_fallback=not VISION_GATE_VETO,
        )

    async def _emit_gate_debug(self, decision: str, label: str, text: str, meta: dict[str, Any]) -> None:
        vision_epoch = meta.get("_vision_epoch")
        vision = (meta.get("vision") or {}) if vision_epoch is not None else {}
        frame = {
            "type": "gate_debug",
            "decision": decision,
            "label": label,
            "text": text,
            "scores": meta.get("scores") or {},
            "vision": vision,
            "task_state": meta.get("task_state", "无"),
            "rms_dbfs": meta.get("eff_active_rms_dbfs", meta.get("active_rms_dbfs")),
            "snr_db": meta.get("snr_db"),
            "engage_state": meta.get("engage_state"),
            "cls_ms": meta.get("cls_ms", 0.0),
            "silent_lip_shadow": bool(meta.get("silent_lip_shadow", False)),
            "ai_speaking": bool(meta.get("ai_speaking", False)),
            "probe": bool(meta.get("probe", False)),
        }
        try:
            if vision_epoch is not None:
                await self.send_json(
                    frame, expected_vision_epoch=vision_epoch,
                    expected_camera_gen=meta.get("_camera_generation"),
                )
            else:
                await self.send_json(frame)
        except Exception:
            pass


async def _publish_session_reset(
    session: EmbodiedDuplexSession,
    runtime_generation: int,
    state_version: int,
    session_generation: int,
    reset_op_id: str,
    error: str,
) -> None:
    if session.closed or session.session_reset_gen != session_generation:
        return
    reset_text_requests = getattr(session, "_reset_text_requests", ())
    session._reset_text_requests = []
    for request_id in reset_text_requests:
        if session.closed or session.session_reset_gen != session_generation:
            return
        try:
            await session._reject_undispatched_text(request_id, "reset_during_dispatch")
        except Exception:
            pass
    for message in (
        {"type": "voice_mute_status", "muted": False, "reset_generation": runtime_generation},
        {
            "type": "reset_ack",
            "ok": not error,
            "error": error,
            "reset_generation": runtime_generation,
            "session_reset_gen": session_generation,
            "state_version": state_version,
            "instance_id": session.hub.instance_id,
            "reset_op_id": str(reset_op_id or ""),
            "session_id": session.session_id,
        },
    ):
        if session.closed or session.session_reset_gen != session_generation:
            return
        try:
            await session.send_json(message)
        except Exception:
            pass


def create_embodied_app(engine: Embodied5StateEngine, hub: EmbodiedRuntimeHub) -> web.Application:
    PUBLIC_PATHS = {"/", "/favicon.ico", "/health", "/api/auth/login", "/api/auth/logout", "/api/auth/me"}
    ADMIN_EXACT_PATHS = {
        "/api/hw/inject",
        "/api/hw/patch",
        "/api/reset/full",
        "/api/persons/register",
        "/api/memory/event",
        "/api/proactive/pulse",
    }

    def _is_trusted_origin(req: web.Request, *, allow_referer: bool = False) -> bool:
        from urllib.parse import urlparse as _urlparse
        orig = str(req.headers.get("Origin") or "").strip()
        if not orig and allow_referer:
            orig = str(req.headers.get("Referer") or "").strip()
        if not orig:
            return False
        try:
            uo = _urlparse(orig)
            orig_netloc = uo.netloc.lower() if uo.scheme in ("http", "https") else ""
        except Exception:
            orig_netloc = ""
        if not orig_netloc:
            return False
        allowed_env = [x.strip().lower() for x in os.environ.get("ALLOWED_WS_ORIGINS", "").split(",") if x.strip()]
        if orig.lower() in allowed_env or orig_netloc in allowed_env:
            return True
        allowed_hosts: set[str] = set()
        host_hdr = str(req.headers.get("Host") or "").strip().lower()
        if host_hdr:
            allowed_hosts.add(host_hdr)
        if str(req.remote or "").strip() in ("127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1"):
            xfh = str(req.headers.get("X-Forwarded-Host") or "").strip().lower()
            if xfh:
                allowed_hosts.add(xfh.split(",", 1)[0].strip())
        return orig_netloc in allowed_hosts

    async def _authenticate_request(req: web.Request):
        if req.cookies.get(hub.auth.COOKIE_NAME):
            return await asyncio.to_thread(hub.auth.authenticate_request_with_meta, req)
        return hub.auth.authenticate_request_with_meta(req)

    def request_auth_check(req: web.Request) -> Callable[[], bool]:
        jti = str(req.get("auth_jti") or "")
        if not jti:
            return lambda: True
        cookie_role = req.get("auth_cookie_role") or req["auth_role"]
        claims = jti, req["auth_expires_at"], cookie_role, req["auth_cred_version"]
        return lambda: hub.auth.is_jti_active_cached(*claims)

    def request_auth_current(req: web.Request) -> bool:
        return request_auth_check(req)()

    async def confirm_request_authorization(req: web.Request) -> bool:
        if request_auth_current(req):
            return True
        active = await asyncio.to_thread(
            hub.auth.is_jti_active, req["auth_jti"], req["auth_expires_at"],
            req.get("auth_cookie_role") or req["auth_role"], req["auth_cred_version"],
        )
        return active and request_auth_current(req)

    def require_runtime_authority(auth_check: Callable[[], bool]) -> bool:
        if not auth_check():
            raise RequestAuthorizationExpired
        _require_runtime_ready()
        return True

    def authorize_operation(req: web.Request, operation):
        require_runtime_authority(request_auth_check(req))
        return operation()

    def mark_operation_receipt(
        req: web.Request, *, committed: bool = False, snapshot_pending: bool = False,
    ) -> None:
        if not req.get("operation_receipt", {}).get("committed"):
            state = "committed" if committed else "accepted"
            req["operation_receipt"] = {"ok": True, state: True}
        if snapshot_pending:
            req["operation_receipt"]["snapshot_pending"] = True

    def authorization_expired_response(req: web.Request, status: int = 200) -> web.Response:
        if receipt := req.get("operation_receipt"):
            return web.json_response({**receipt, "authentication_expired": True}, status=status)
        return web.json_response({"ok": False, "error": "authentication_expired"}, status=401)

    def with_browser_auth_scope(response: web.StreamResponse, scope: str) -> web.StreamResponse:
        if scope and not response.prepared:
            response.headers[BROWSER_AUTH_SCOPE_HEADER] = scope
            response.headers["Cache-Control"] = "no-store"
        return response

    @web.middleware
    async def auth_middleware(req: web.Request, handler):
        path = req.path
        if path in PUBLIC_PATHS or path.startswith("/assets/"):
            if path == "/api/auth/logout" and req.method.upper() not in ("GET", "HEAD", "OPTIONS") and req.cookies.get(hub.auth.COOKIE_NAME, ""):
                if not _is_trusted_origin(req):
                    return web.json_response({"ok": False, "error": "csrf_origin_forbidden", "message": "Cross-origin cookie request rejected"}, status=403)
            return await handler(req)
        principal_id, role, auth_meta = await _authenticate_request(req)
        auth_scope = str(auth_meta.get("browser_auth_scope") or "")
        if auth_meta.get("via_cookie"):
            if path == "/ws":
                if not _is_trusted_origin(req):
                    return web.json_response(
                        {"ok": False, "error": "forbidden_origin", "message": "Cross-origin WebSocket rejected"},
                        status=403,
                    )
            elif req.method.upper() not in ("GET", "HEAD", "OPTIONS"):
                if not _is_trusted_origin(req):
                    return web.json_response(
                        {"ok": False, "error": "csrf_origin_forbidden", "message": "Cross-origin cookie mutation rejected"},
                        status=403,
                    )
        if not principal_id or not role:
            if auth_scope:
                return with_browser_auth_scope(
                    web.json_response({"ok": False, "error": "browser_auth_scope_changed"}, status=409),
                    auth_scope,
                )
            return web.json_response(
                {"ok": False, "error": "unauthorized", "message": "Authentication required"},
                status=401,
            )
        is_admin_route = (
            path in ADMIN_EXACT_PATHS
            or (path.startswith("/api/persons/") and req.method.upper() in ("DELETE", "POST", "PUT"))
        )
        if is_admin_route and role != "admin":
            return web.json_response(
                {"ok": False, "error": "forbidden", "message": "Admin privilege required"},
                status=403,
            )
        req["principal_id"] = principal_id
        req["auth_role"] = role
        req["auth_jti"] = str(auth_meta.get("jti") or "")
        req["auth_expires_at"] = float(auth_meta.get("exp_ts") or 0.0)
        req["auth_cred_version"] = str(auth_meta.get("cver") or "")
        req["auth_cookie_role"] = str(auth_meta.get("cookie_role") or role)
        req["browser_auth_scope"] = auth_scope
        return with_browser_auth_scope(await handler(req), auth_scope)

    @web.middleware
    async def snapshot_middleware(req: web.Request, handler):
        try:
            response = await handler(req)
            if (
                isinstance(response, web.Response)
                and not response.prepared
                and not await confirm_request_authorization(req)
            ):
                return authorization_expired_response(req, response.status)
            return response
        except SnapshotResetInProgress:
            return web.json_response({"ok": False, "error": "reset_in_progress"}, status=503, headers={"Retry-After": "1"})
        except RequestAuthorizationExpired:
            if req.get("auth_jti") and not req.get("operation_receipt") and await confirm_request_authorization(req):
                return web.json_response(
                    {"ok": False, "error": "authorization_retry"}, status=503, headers={"Retry-After": "1"},
                )
            return authorization_expired_response(req)
        except RuntimeStopping:
            return web.json_response({"ok": False, "error": "server_shutting_down"}, status=503)

    app = web.Application(client_max_size=16 * 1024 * 1024, middlewares=[auth_middleware, snapshot_middleware])
    reset_lock = asyncio.Lock()
    ws_admission_lock = asyncio.Lock()
    # The executor owns this lock even if the HTTP request stops waiting for it.
    hardware_mutation_lock = threading.Lock()
    reset_operations: set[asyncio.Task] = set()
    classify_debug_sem = asyncio.Semaphore(1)
    classify_debug_waiters = 0

    def _require_runtime_ready() -> None:
        reason = _runtime_unavailable(hub)
        if reason == "server_shutting_down":
            raise RuntimeStopping
        if reason == "reset_in_progress":
            raise SnapshotResetInProgress

    async def index(_req: web.Request) -> web.StreamResponse:
        # Static shell only: never mint credentials for unauthenticated visitors.
        return web.FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-store"})

    async def api_auth_me(req: web.Request) -> web.Response:
        pid, role, auth_meta = await _authenticate_request(req)
        resp = web.json_response({"ok": True, "authenticated": bool(pid and role), "principal_id": pid or "", "role": role or ""})
        resp.headers["Cache-Control"] = "no-store"
        scope = str(auth_meta.get("browser_auth_scope") or "") if pid and role else ""
        return with_browser_auth_scope(resp, scope)

    async def api_auth_login(req: web.Request) -> web.Response:
        if str(req.content_type or "").strip().lower() != "application/json":
            return web.json_response({"ok": False, "error": "unsupported_media_type", "message": "Content-Type must be application/json"}, status=415)
        _sfs = str(req.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if _sfs and _sfs not in ("same-origin", "none"):
            return web.json_response({"ok": False, "error": "csrf_origin_forbidden", "message": "Cross-site login rejected"}, status=403)
        if (req.headers.get("Origin") or req.headers.get("Referer")) and (not _is_trusted_origin(req, allow_referer=True)):
            return web.json_response({"ok": False, "error": "csrf_origin_forbidden", "message": "Cross-origin login rejected"}, status=403)
        body, err_resp = await _parse_json_dict(req)
        if err_resp is not None:
            return err_resp
        assert body is not None
        token = str(body.get("token") or "").strip()
        if not token:
            return web.json_response({"ok": False, "error": "empty_token"}, status=401)
        if _secure_string_equal(token, hub.auth.admin_token):
            pid, role = "admin", "admin"
        elif _secure_string_equal(token, hub.auth.api_token):
            pid, role = "api_user", "user"
        else:
            return web.json_response({"ok": False, "error": "invalid_token"}, status=401)
        if hasattr(hub.auth, "is_revocation_store_healthy") and not await asyncio.get_running_loop().run_in_executor((getattr(engine, "control_exec", None) or engine.cpu_exec), hub.auth.is_revocation_store_healthy):
            return web.json_response({"ok": False, "error": "auth_store_unavailable"}, status=503)
        eff_pid, signed_ck = hub.auth.issue_session_cookie(principal_id=pid, role=role)
        resp = web.json_response({"ok": True, "principal_id": eff_pid, "role": role})
        is_https = req.scheme == "https" or str(req.headers.get("X-Forwarded-Proto") or "").lower() == "https"
        resp.set_cookie(
            hub.auth.COOKIE_NAME,
            signed_ck,
            httponly=True,
            samesite="Strict",
            secure=is_https,
            path="/",
            max_age=hub.auth.COOKIE_TTL_S,
        )
        return with_browser_auth_scope(resp, hub.auth.browser_auth_scope(signed_ck))

    async def api_auth_logout(req: web.Request) -> web.Response:
        ck = req.cookies.get(hub.auth.COOKIE_NAME, "")
        rev_jti = ""
        if ck:
            if not _is_trusted_origin(req):
                return web.json_response({"ok": False, "error": "csrf_origin_forbidden", "message": "Cross-origin cookie logout rejected"}, status=403)
            loop = asyncio.get_running_loop()
            ok_rev, rev_jti = await loop.run_in_executor((getattr(engine, "control_exec", None) or engine.cpu_exec), hub.auth.revoke_cookie_with_jti, ck)
            if (not ok_rev) and rev_jti == "storage_error":
                return web.json_response({"ok": False, "error": "revocation_storage_unavailable"}, status=503)
        if rev_jti:
            sessions = [
                sess for sess in engine.active_sessions
                if isinstance(sess, EmbodiedDuplexSession) and getattr(sess, "auth_jti", "") == rev_jti
            ]
            for sess in sessions:
                sess._schedule_auth_close("logged_out")
            retire = getattr(getattr(hub, "orch", None), "retire_session_follow", None)
            if retire is not None:
                await loop.run_in_executor(getattr(engine, "control_exec", None) or engine.cpu_exec, retire, "", rev_jti)
            await asyncio.gather(*(sess._retire_follow() for sess in sessions))
        resp = web.json_response({"ok": True})
        resp.del_cookie(hub.auth.COOKIE_NAME, path="/")
        return resp

    async def asset(req: web.Request) -> web.StreamResponse:
        name = req.match_info.get("name", "")
        if name not in {"app.js", "style.css", "audio-player.js", "capture-worklet.js"}:
            raise web.HTTPNotFound()
        return web.FileResponse(WEB_DIR / name, headers={"Cache-Control": "no-store"})

    async def health(_req: web.Request) -> web.Response:
        daemon_alive = bool(hub.memory_daemon.is_alive()) if hub.memory_daemon is not None else bool(getattr(hub, "_health_cached_daemon_alive", False))
        with hub._health_cache_lock:
            hub._health_cached_daemon_alive = daemon_alive
        mem_gen_cached = max(
            int(getattr(hub.wg, "_cached_generation", 0)),
            int(getattr(hub, "_health_cached_mem_gen", 0)),
        )
        return web.json_response(
            {
                "ok": True,
                "status": "ok",
                "service": "smart-duplex-embodied",
                "port": PORT,
                "instance_id": hub.instance_id,
                "build_tag": "v10-semantic-r3",
                "uptime_s": round(max(0.0, time.monotonic() - getattr(hub, "_started_mono", time.monotonic())), 1),
                "reset_generation": hub.bb.get_reset_generation_fast(),
                "memory_generation": mem_gen_cached,
                "memory_reset_generation": hub.wg.get_reset_epoch_generation_fast(),
                "memory_daemon_alive": daemon_alive,
                "daemon_alive": daemon_alive,
                "auth_enabled": True,
                "hal_backend": hub.hal.backend_name,
                "gpu_name": getattr(hub, "_cached_gpu_name", "cpu"),
                "free_vram_gb": getattr(hub, "_cached_free_vram_gb", 0.0),
            }
        )

    async def _parse_json_dict(req: web.Request) -> tuple[Optional[dict[str, Any]], Optional[web.Response]]:
        try:
            body = await req.json()
        except Exception:
            return None, web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        if not isinstance(body, dict):
            return None, web.json_response({"ok": False, "error": "json_body_must_be_object"}, status=400)
        return body, None

    async def api_state(req: web.Request) -> web.Response:
        loop = asyncio.get_running_loop()
        c_role = str(req.get("auth_role") or "user")
        c_pid = str(req.get("principal_id") or "")
        snap = await loop.run_in_executor(
            engine.cpu_exec, lambda: hub.full_state_snapshot(role=c_role, principal_id=c_pid)
        )
        return web.json_response({"ok": True, **snap})

    def hardware_reset_generation() -> int:
        blackboard = getattr(hub, "bb", None)
        return blackboard.get_reset_generation_fast() if blackboard is not None else 0

    async def apply_hardware_mutation(
        req: web.Request,
        expected_reset_gen: int,
        operation: Callable[[], dict[str, Any]],
    ) -> web.Response:
        auth_check = request_auth_check(req)

        def commit() -> dict[str, Any]:
            with hardware_mutation_lock:
                require_runtime_authority(auth_check)
                if hardware_reset_generation() != expected_reset_gen:
                    raise SnapshotResetInProgress
                return operation()

        res = await asyncio.get_running_loop().run_in_executor(engine.cpu_exec, commit)
        if res.get("ok"):
            mark_operation_receipt(req, committed=True)
        return web.json_response(res, status=200 if res.get("ok") else 400)

    async def api_hw_inject(req: web.Request) -> web.Response:
        _require_runtime_ready()
        expected_reset_gen = hardware_reset_generation()
        body, err_resp = await _parse_json_dict(req)
        if err_resp is not None:
            return err_resp
        assert body is not None
        preset = str(body.get("preset") or "").strip()
        params = body.get("params")
        if params is not None and not isinstance(params, dict):
            return web.json_response({"ok": False, "error": "invalid_hardware_params"}, status=400)
        return await apply_hardware_mutation(
            req, expected_reset_gen, lambda: hub.hal.inject_fault(preset, params or {}),
        )

    async def api_hw_patch(req: web.Request) -> web.Response:
        _require_runtime_ready()
        expected_reset_gen = hardware_reset_generation()
        body, err_resp = await _parse_json_dict(req)
        if err_resp is not None:
            return err_resp
        assert body is not None
        return await apply_hardware_mutation(req, expected_reset_gen, lambda: hub.hal.patch_hardware(body))

    async def api_utterance(req: web.Request) -> web.Response:
        body, err_resp = await _parse_json_dict(req)
        if err_resp is not None:
            return err_resp
        assert body is not None
        text = str(body.get("text") or "").strip()
        utterance_mono = time.monotonic()
        async_mode = bool(body.get("async_mode", True))
        req_session_id = str(body.get("session_id") or "").strip()
        req_proposal_id = str(body.get("proposal_id") or "").strip()
        respect_r = bool(body.get("respect_r", False))
        caller_principal = str(req.get("principal_id") or "")
        caller_role = str(req.get("auth_role") or "user")
        trusted_spk_id = str(body.get("speaker_person_id") or "").strip() if caller_role == "admin" else ""
        if not text:
            return web.json_response({"ok": False, "error": "empty text"}, status=400)

        loop = asyncio.get_running_loop()
        req_reset_gen = hub.bb.get_reset_generation()
        req_motion_stop_token = _current_chassis_stop_token(hub.hal)
        def _visible_proposal() -> Optional[dict[str, Any]]:
            return hub.scope_pending_proposal(
                hub.bb.get_pending_proposal(), caller_role, caller_principal, session_id=req_session_id,
            )

        # Strict session ownership check: NEVER hijack another user's first active WS!
        target_sess: Optional[EmbodiedDuplexSession] = None
        req_sess_gen: Optional[int] = None
        req_mute_gen: Optional[int] = None
        req_forget_gen: Optional[int] = None
        req_camera_gen: int | None = None
        req_presented_proposal_id = ""
        refresh_target_mute = None
        read_target_forget = None
        if req_session_id:
            target_sess = hub.get_session_by_id(req_session_id)
            if target_sess is None:
                return web.json_response({"ok": False, "error": "session_not_found"}, status=404)
            if caller_role != "admin" and target_sess.principal_id and target_sess.principal_id != caller_principal:
                return web.json_response({"ok": False, "error": "forbidden_session_mismatch"}, status=403)
            raw_sg = getattr(target_sess, "session_reset_gen", None)
            req_sess_gen = int(raw_sg) if raw_sg is not None else None
            if async_mode:
                req_presented_proposal_id = getattr(target_sess, "_presented_proposal_id", "")
                refresh_target_mute = getattr(target_sess, "_is_voice_muted_now", None)
                if refresh_target_mute is not None:
                    refresh_target_mute()
                req_mute_gen = getattr(target_sess, "_voice_mute_gen", None)
                read_target_forget = getattr(target_sess, "_person_forget_state", None)
                if read_target_forget is not None:
                    req_forget_gen = read_target_forget()[0]
                if capture_camera := getattr(target_sess, "_capture_camera_generation", None):
                    req_camera_gen = capture_camera()

        api_auth_check = request_auth_check(req)

        def _target_session_stale() -> bool:
            return (
                target_sess is not None
                and (
                    getattr(target_sess, "closed", False)
                    or getattr(target_sess, "_reset_in_progress", False)
                    or (req_sess_gen is not None and getattr(target_sess, "session_reset_gen", None) != req_sess_gen)
                )
            )

        def _emergency_abort() -> bool:
            return not api_auth_check() or _target_session_stale()

        def _dispatch_stale() -> bool:
            return _emergency_abort() or bool(_runtime_unavailable(hub))

        authorization_scope = str(req.get("auth_jti") or "")
        _api_abort = (
            LeaseAuthorization(authorization_scope, _dispatch_stale)
            if authorization_scope and not req_session_id else _dispatch_stale
        )

        def _api_motion_abort() -> bool:
            return _api_abort() or (
                req_motion_stop_token is not None
                and _current_chassis_stop_token(hub.hal) != req_motion_stop_token
            )

        def _require_ordinary_dispatch() -> None:
            if not api_auth_check():
                raise RequestAuthorizationExpired
            _require_runtime_ready()

        async def _scope_nested(obj: Any) -> Any:
            return await loop.run_in_executor(
                engine.cpu_exec, hub._scope_response_for_caller, obj, caller_role, caller_principal,
            )

        def _record_dispatch_result(result: Any, *, committed: bool = False) -> None:
            if isinstance(result, dict) and not result.get("dropped") and result.get("ok", True):
                mark_operation_receipt(req, committed=committed, snapshot_pending=True)
            else:
                _require_ordinary_dispatch()

        def _dispatch_conflict(reason: str) -> web.Response:
            return web.json_response({"ok": False, "dropped": reason}, status=409)

        async def _brake_for_request() -> dict[str, Any]:
            result = await _run_emergency_brake(
                engine, hub.orch, req_reset_gen, caller_role=caller_role, caller_principal_id=caller_principal,
                abort_check=_emergency_abort,
                expected_motion_stop_token=req_motion_stop_token,
            )
            if result.get("ok"):
                mark_operation_receipt(req, committed=True, snapshot_pending=True)
            elif not api_auth_check():
                raise RequestAuthorizationExpired
            return result

        def _cancel_after_emergency(brake: dict[str, Any]) -> dict[str, Any]:
            if not brake.get("ok"):
                return {"ok": False, "dropped": "reflex_failed"}
            return hub.orch._execute_cancel_all(
                text, expected_reset_gen=req_reset_gen, caller_role=caller_role,
                caller_principal_id=caller_principal, abort_check=_emergency_abort,
                session_id=req_session_id, origin_session_reset_gen=req_sess_gen,
                expected_stop_fence=brake.get("_cancel_fence"),
            )

        async def _public_brake(brake: dict[str, Any]) -> dict[str, Any]:
            receipt = {key: value for key, value in brake.items() if key != "_cancel_fence"}
            return await _scope_nested(receipt)

        hw_api_snap = hub.hw_bb.snapshot()
        if str(((hw_api_snap.get("mobility") or {}).get("motion_mode") or "IDLE")) == "IDLE" and hasattr(hub.hal, "is_moving") and hub.hal.is_moving():
            hw_api_snap = dict(hw_api_snap)
            mob_a = dict(hw_api_snap.get("mobility") or {})
            mob_a["motion_mode"] = "NAV"
            hw_api_snap["mobility"] = mob_a
        if is_narrow_emergency_chassis_stop(text, hw_api_snap):
            ctrl_ex_ap = getattr(engine, "control_exec", None) or engine.cpu_exec
            brake = await _brake_for_request()
            if reason := brake.get("dropped"):
                return _dispatch_conflict(reason)
            cancel = await loop.run_in_executor(ctrl_ex_ap, _cancel_after_emergency, brake)
            r_em = await _public_brake(brake)
            c_em = await _scope_nested(cancel)
            snap_em = await loop.run_in_executor(engine.cpu_exec, lambda: hub.state_after_utterance(role=caller_role, principal_id=caller_principal))
            ok_em = bool((r_em or {}).get("ok", True) and (c_em or {}).get("ok", True))
            return web.json_response({"ok": ok_em, "gate_5state": "K", "effective_gate": "K", "route": "S_MOTION_REFLEX", "reflex": r_em, "cancel": c_em, **snap_em})

        _require_ordinary_dispatch()
        if _target_session_stale():
            return _dispatch_conflict("reset_during_dispatch")
        observed_proposal = await loop.run_in_executor(engine.cpu_exec, _visible_proposal)
        seen_prop_id = req_proposal_id or str((observed_proposal or {}).get("proposal_id") or "") or "__NO_PROPOSAL__"
        tstate = await loop.run_in_executor(
            engine.cpu_exec, hub.current_gate_task_state, caller_role, caller_principal, req_session_id,
        )
        text = g5.normalize_gate_transcript(text)
        try:
            lbl5, sc5, cls_ms = await loop.run_in_executor(
                engine.fast_gpu_exec,
                lambda: engine.classify_gate_5state(
                    text=text, ai_speaking=False, is_prefix=False, task_state=tstate,
                    delta_t_s=2.0, eou_prob=0.95, loudness_dbfs=None, hf_ratio=0.03,
                    dur_s=2.0, tags=["NEUTRAL", "Speech"], recent_history=[],
                    cam_on=True, scene="单人", pose="正视", lip="同步",
                ),
            )
        except g5.GatePromptTooLong:
            return web.json_response({"ok": False, "error": "utterance_too_long"}, status=400)
        except ValueError:
            return web.json_response({"ok": False, "error": "invalid_gate_prompt"}, status=400)
        _require_ordinary_dispatch()
        gate_activity = await loop.run_in_executor(engine.cpu_exec, _gate_activity, hub)
        _require_ordinary_dispatch()
        if _target_session_stale():
            return _dispatch_conflict("reset_during_dispatch")
        def _guard_label(label: str) -> tuple[str, str]:
            return IntentRouter.apply_gate_5state_post_guard(
                label, sc5, text=text, task_state=tstate, ai_speaking=False, is_prefix=False, **gate_activity,
            )

        lbl5, guard_rsn_api = _guard_label(lbl5)

        async def _gate_rejected(reason: str) -> web.Response:
            snap = await loop.run_in_executor(
                engine.cpu_exec, lambda: hub.state_after_utterance(role=caller_role, principal_id=caller_principal),
            )
            return web.json_response({
                "ok": True, "gate_5state": lbl5, "effective_gate": "R", "scores": sc5,
                "cls_ms": cls_ms, "route": "REJECTED_R", "reason": reason, **snap,
            })

        # Deterministic post-guard R is always terminal even without respect_r!
        if (lbl5 == "R" and guard_rsn_api) or (respect_r and lbl5 == "R"):
            return await _gate_rejected(guard_rsn_api or "model_r")

        if hub.bb.get_reset_generation() != req_reset_gen:
            snap_r = await loop.run_in_executor(engine.cpu_exec, lambda: hub.state_after_utterance(role=caller_role, principal_id=caller_principal))
            return web.json_response({"ok": False, "dropped": "reset_during_classify", **snap_r}, status=409)

        chosen_ck = "K" if sc5.get("K", 0.0) >= sc5.get("C", 0.0) else "C"
        if chosen_ck != lbl5:
            chosen_ck, guard_reason = _guard_label(chosen_ck)
            if chosen_ck == "R":
                return await _gate_rejected(guard_reason)
        if chosen_ck == "C":
            promo, _ = await loop.run_in_executor(engine.cpu_exec, hub.should_promote_c_to_k, text)
            _require_ordinary_dispatch()
            if promo:
                chosen_ck, guard_reason = _guard_label("K")
                if chosen_ck == "R":
                    return await _gate_rejected(guard_reason)

        if target_sess is not None and async_mode:
            def _bound_text_stale() -> bool:
                if refresh_target_mute is not None:
                    refresh_target_mute()
                return (
                    (req_mute_gen is not None and target_sess._voice_mute_gen != req_mute_gen)
                    or (read_target_forget is not None and read_target_forget() != (req_forget_gen, 0))
                )

            if _bound_text_stale():
                return _dispatch_conflict("dispatch_dropped")
            bound_kfs: list[str] = []
            bound_view: dict[str, Any] = {}
            if req_camera_gen is not None and target_sess._camera_generation_is_current(req_camera_gen) and chosen_ck == "C":
                try:
                    bound_view = await loop.run_in_executor(
                        engine.cpu_exec,
                        lambda: target_sess.visual_tracker.get_summary(
                            caller_role=target_sess.principal_role, caller_principal_id=target_sess.principal_id,
                        ),
                    )
                    if target_sess._camera_generation_is_current(req_camera_gen):
                        bound_kfs = await target_sess._select_typed_view_keyframe(bound_view)
                except Exception:
                    bound_kfs = []
            _require_ordinary_dispatch()
            if hub.bb.get_reset_generation() != req_reset_gen or _target_session_stale():
                return _dispatch_conflict("reset_during_dispatch")
            if _bound_text_stale():
                return _dispatch_conflict("dispatch_dropped")
            bound_camera_gen = req_camera_gen
            bound_speaker_snap = None
            if (bound_camera_gen is not None and not target_sess._camera_generation_is_current(bound_camera_gen)) or (
                bound_camera_gen is None and bool(getattr(target_sess, "video_enabled", False))
            ):
                bound_camera_gen = None
                bound_kfs = []
                bound_speaker_snap = _QWEN_NO_SPEAKER_CONTEXT
            elif bound_kfs:
                bound_speaker_snap = target_sess._get_valid_speaker_snapshot(
                    vis_override=bound_view, allow_tracker_read=False,
                )
            dispatch_params = inspect.signature(target_sess._dispatch_from_5state).parameters
            accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in dispatch_params.values())
            dispatch_context = {
                "expected_reset_gen": req_reset_gen,
                "expected_sess_gen": req_sess_gen,
                "expected_mute_gen": req_mute_gen,
                "expected_person_forget_gen": req_forget_gen,
                "expected_camera_gen": bound_camera_gen,
                "speaker_snap": bound_speaker_snap,
                "authorization_check": api_auth_check,
                "enrollment_reference_mono": utterance_mono if bound_camera_gen is not None else None,
                "allow_camera_fallback": True,
                "request_principal_id": caller_principal,
                "expected_motion_stop_token": req_motion_stop_token,
            }
            _d_kw = {
                key: value for key, value in dispatch_context.items()
                if value is not None and (accepts_kwargs or key in dispatch_params)
            }
            _d_kw["proposal_id"] = (
                req_proposal_id or req_presented_proposal_id or "__NO_PROPOSAL__"
            )
            dispatch_error = await target_sess._dispatch_from_5state(
                chosen_ck,
                None,
                text,
                bound_kfs,
                **_d_kw,
            )
            if isinstance(dispatch_error, str) and dispatch_error:
                if dispatch_error == "authentication_expired":
                    raise RequestAuthorizationExpired
                _require_ordinary_dispatch()
                return _dispatch_conflict(dispatch_error)
            if isinstance(dispatch_error, dict):
                _require_ordinary_dispatch()
                if dispatch_error.get("dropped") == "planning_busy":
                    retryable = bool(dispatch_error.get("retryable"))
                    return web.json_response(
                        {"ok": False, "error": "planning_busy", "reply": dispatch_error["reply"], "retryable": retryable},
                        status=503,
                        headers={"Retry-After": "1"} if retryable else None,
                    )
                return web.json_response(
                    {
                        "ok": False,
                        "error": dispatch_error.get("error") or dispatch_error.get("mode") or "dispatch_refused",
                        "reply": dispatch_error.get("reply") or "",
                    },
                    status=403 if dispatch_error.get("forbidden") else 409,
                )
            mark_operation_receipt(req, snapshot_pending=True)
            if not _api_abort() and hub.bb.get_reset_generation() == req_reset_gen:
                await target_sess.send_json(
                    {"type": "input_text", "text": text, "reset_generation": req_reset_gen},
                    expected_session_epoch=(req_reset_gen, req_sess_gen) if req_sess_gen is not None else None,
                    can_publish=api_auth_check,
                )
            if _api_abort() or hub.bb.get_reset_generation() != req_reset_gen:
                snap = {"snapshot_pending": True}
            else:
                snap = await loop.run_in_executor(engine.cpu_exec, lambda: hub.state_after_utterance(role=caller_role, principal_id=caller_principal))
            return web.json_response({"ok": True, "gate_5state": lbl5, "effective_gate": chosen_ck, "scores": sc5, "cls_ms": cls_ms, "routed_via": "bound_ws_session", "session_id": target_sess.session_id, **snap})

        # Headless API execution (never touches any unbound WS session!)
        cur_prop_api = await loop.run_in_executor(engine.cpu_exec, _visible_proposal)
        has_active_tasks = await loop.run_in_executor(engine.cpu_exec, hub.orch.has_active_tasks)
        _require_ordinary_dispatch()
        if _target_session_stale():
            return _dispatch_conflict("reset_during_dispatch")
        sub = IntentRouter.route(
            text,
            hub.hw_bb.snapshot(),
            has_active_tasks,
            gate_label=chosen_ck,
            has_pending_proposal=(cur_prop_api is not None),
            pending_proposal=cur_prop_api,
            has_awaiting_resume_confirm=hub.bb.has_awaiting_resume_confirm(),
        )
        if sub.route == "PROPOSAL_RESOLVE":
            accept = sub.reflex_action == "ACCEPT_PROPOSAL"
            proposal_result = await loop.run_in_executor(
                engine.proactive_exec,
                authorize_operation, req,
                lambda: hub.proactive.resolve_pending_proposal(
                    accept,
                    proposal_id=seen_prop_id,
                    session_id=req_session_id,
                    speaker_person_id=trusted_spk_id,
                    expected_reset_gen=req_reset_gen,
                    expected_session_gen=req_sess_gen,
                    session_gen_fn=(lambda: hub.get_session_reset_gen(req_session_id)) if req_session_id else None,
                    abort_check=_api_abort,
                    expected_motion_stop_token=req_motion_stop_token,
                    require_proposal_id=True,
                    caller_role=caller_role,
                    caller_principal_id=caller_principal,
                    reply_text=text,
                ),
            )
            _record_dispatch_result(proposal_result)
            pres = await _scope_nested(proposal_result)
            snap = await loop.run_in_executor(engine.cpu_exec, lambda: hub.state_after_utterance(role=caller_role, principal_id=caller_principal))
            receipt = {
                "ok": bool(pres.get("ok", True)), "gate_5state": lbl5, "effective_gate": chosen_ck,
                "scores": sc5, "route": "PROPOSAL_RESOLVE", "proposal": pres, **snap,
            }
            if pres.get("dropped") == "planning_busy":
                retryable = bool(pres.get("retryable"))
                receipt.update(error="planning_busy", retryable=retryable)
                return web.json_response(receipt, status=503, headers={"Retry-After": "1"} if retryable else None)
            return web.json_response(receipt, status=200 if pres.get("ok") else 409)

        if sub.route == "S_MOTION_REFLEX":
            ctrl_ex = getattr(engine, "control_exec", None) or engine.cpu_exec
            if sub.reflex_action == "PAUSE_CHASSIS":
                pause_result = await loop.run_in_executor(
                    ctrl_ex, authorize_operation, req,
                    lambda: hub.orch._execute_pause_current(
                        text, expected_reset_gen=req_reset_gen,
                        caller_role=caller_role, caller_principal_id=caller_principal, abort_check=_api_motion_abort,
                        session_id=req_session_id, origin_session_reset_gen=req_sess_gen,
                    ),
                )
                _record_dispatch_result(pause_result, committed=True)
                p = await _scope_nested(pause_result)
                snap = await loop.run_in_executor(engine.cpu_exec, lambda: hub.state_after_utterance(role=caller_role, principal_id=caller_principal))
                ok_p = bool(p.get("ok", True)) if isinstance(p, dict) else True
                return web.json_response({"ok": ok_p, "error": (p.get("error") if isinstance(p, dict) else None), "reply": (p.get("reply") if isinstance(p, dict) else ""), "gate_5state": lbl5, "effective_gate": chosen_ck, "scores": sc5, "route": "S_MOTION_REFLEX", "pause": p, **snap})
            if sub.reflex_action == "STOP_CHASSIS":
                brake = await _brake_for_request()
                if reason := brake.get("dropped"):
                    return _dispatch_conflict(reason)
                cancel = await loop.run_in_executor(ctrl_ex, _cancel_after_emergency, brake)
                r = await _public_brake(brake)
                c = await _scope_nested(cancel)
                snap = await loop.run_in_executor(engine.cpu_exec, lambda: hub.state_after_utterance(role=caller_role, principal_id=caller_principal))
                ok_s = bool((r or {}).get("ok", True) and (c or {}).get("ok", True))
                return web.json_response({"ok": ok_s, "gate_5state": lbl5, "effective_gate": chosen_ck, "scores": sc5, "route": "S_MOTION_REFLEX", "reflex": r, "cancel": c, **snap})
            reflex_result = await loop.run_in_executor(
                ctrl_ex,
                lambda: hub.orch.handle_reflex_signal(
                    sub.reflex_action, expected_reset_gen=req_reset_gen, caller_role=caller_role,
                    caller_principal_id=caller_principal, abort_check=_api_abort,
                    expected_motion_stop_token=req_motion_stop_token,
                ),
            )
            _record_dispatch_result(reflex_result, committed=True)
            r = await _scope_nested(reflex_result)
            snap = await loop.run_in_executor(engine.cpu_exec, lambda: hub.state_after_utterance(role=caller_role, principal_id=caller_principal))
            ok_r = bool(r.get("ok", True)) if isinstance(r, dict) else True
            return web.json_response({"ok": ok_r, "error": (r.get("error") if isinstance(r, dict) else None), "gate_5state": lbl5, "effective_gate": chosen_ck, "scores": sc5, "route": "S_MOTION_REFLEX", "reflex": r, **snap})
        if sub.route == "HW_STATE_FAST_QUERY":
            hw_now, facts = await loop.run_in_executor(
                engine.cpu_exec, hub.read_scoped_hardware_facts, sub.hw_domains, caller_role, caller_principal,
            )
            _require_ordinary_dispatch()
            if hub.bb.get_reset_generation() != req_reset_gen or _target_session_stale():
                return _dispatch_conflict("reset_during_dispatch")
            hub.hw_bb.update_snapshot(hw_now)
            snap = await loop.run_in_executor(engine.cpu_exec, lambda: hub.state_after_utterance(role=caller_role, principal_id=caller_principal))
            return web.json_response({"ok": True, "gate_5state": lbl5, "effective_gate": chosen_ck, "scores": sc5, "route": "HW_STATE_FAST_QUERY", "domains": sub.hw_domains, "reply": facts, **snap})
        if chosen_ck == "C":
            if hub.bb.has_awaiting_resume_confirm():
                _api_pred = None if caller_role == "admin" else (lambda f: hub.orch._caller_owns_frame(caller_role, caller_principal, f))
                demoted = await loop.run_in_executor(
                    engine.cpu_exec,
                    authorize_operation, req,
                    lambda: hub.bb.demote_awaiting_frames_to_dormant(
                        frame_predicate=_api_pred, expected_reset_gen=req_reset_gen,
                    ),
                )
                if demoted:
                    mark_operation_receipt(req, committed=True, snapshot_pending=True)
            snap = await loop.run_in_executor(engine.cpu_exec, lambda: hub.state_after_utterance(role=caller_role, principal_id=caller_principal))
            return web.json_response({"ok": True, "gate_5state": lbl5, "effective_gate": chosen_ck, "scores": sc5, "route": "CHAT_OR_LIVE_VISION", "reply": "(快路径交由 Qwen3.8-Omni 实时视听回答)", **snap})
        motion_stop_token = req_motion_stop_token
        if sub.reflex_action == "STOP_CHASSIS":
            brake = await _brake_for_request()
            if not brake.get("ok"):
                return _dispatch_conflict(brake.get("dropped") or "reflex_failed")
            motion_stop_token = (brake.get("hal") or {}).get("stop_token")
            if motion_stop_token is None:
                return _dispatch_conflict("reflex_failed")
        res = await loop.run_in_executor(
            (getattr(engine, 'orch_exec', None) or engine.cpu_exec),
            lambda: hub.orch.handle_utterance(
                text,
                reflex_action=None if sub.reflex_action == "STOP_CHASSIS" else sub.reflex_action,
                async_mode=async_mode,
                origin="user",
                speaker_person_id=trusted_spk_id,
                expected_reset_gen=req_reset_gen,
                caller_role=caller_role,
                caller_principal_id=caller_principal,
                session_id=req_session_id,
                origin_session_reset_gen=req_sess_gen,
                abort_check=_api_abort,
                expected_motion_stop_token=motion_stop_token,
                **({"include_command_completion": True} if not async_mode else {}),
            ),
        )
        if isinstance(res, dict) and (reason := res.get("dropped")):
            failure = {"ok": False, "error": reason, "dropped": reason}
            receipt = req.get("operation_receipt", {})
            if receipt.get("committed"):
                failure = {**receipt, **failure}
                req["operation_receipt"] = failure
            elif reason == "planning_busy" and res.get("retryable") is True:
                return web.json_response(
                    {**failure, "retryable": True}, status=503, headers={"Retry-After": "1"},
                )
            return web.json_response(failure, status=409)
        _record_dispatch_result(res)

        res_scoped = await _scope_nested(res)
        final = res_scoped.get("final") if not async_mode and isinstance(res_scoped, dict) else None
        completion_failure: dict[str, Any] = {}
        terminal_reply = ""
        if isinstance(final, dict):
            outcome = res_scoped.pop("command_completion", final)
            # Wait failures take precedence over tool outcomes.
            if reason := final.get("dropped"):
                completion_failure = {"error": reason, "dropped": reason}
            elif final.get("superseded_by") is not None:
                completion_failure = {"error": "superseded", "superseded_by": final["superseded_by"]}
            elif final.get("cancelled") is True:
                completion_failure = {"error": "cancelled", "cancelled": True}
            elif final.get("timeout") is True:
                completion_failure = {"error": "completion_timeout", "timeout": True}
            else:
                terminal_reply = str(outcome.get("reply") or "").strip()
                nodes = [node for node in (outcome.get("nodes") or ()) if isinstance(node, dict)]
                failed_nodes = [node for node in nodes if node.get("status") in ("FAILED", "CANCELLED", "SKIPPED")]
                if failed_nodes or outcome.get("ok") is False:
                    completion_failure = {"error": "completion_failed"}
                    if any(node.get("status") == "DONE" and node.get("tool") != "suspend_goal_and_ask" for node in nodes):
                        completion_failure["partial"] = True
                    if any((node.get("result") or {}).get("needs_clarification") is True for node in failed_nodes):
                        completion_failure["needs_clarification"] = True
                    if not terminal_reply and failed_nodes:
                        terminal_reply = str(failed_nodes[0].get("error") or "").strip()
        if completion_failure:
            receipt = {**req.get("operation_receipt", {}), "ok": False, **completion_failure}
            req["operation_receipt"] = receipt
            payload = {**receipt, "result": res_scoped}
            if terminal_reply:
                payload["reply"] = terminal_reply
            return web.json_response(
                payload,
                status=504 if completion_failure.get("timeout") else 409,
            )

        top_reply = terminal_reply or (str(res_scoped.get("reply") or "").strip() if isinstance(res_scoped, dict) else "")
        top_ok = bool(res_scoped.get("ok", True)) if isinstance(res_scoped, dict) else True
        top_err = res_scoped.get("error") or res_scoped.get("dropped") if isinstance(res_scoped, dict) else None
        snap = await loop.run_in_executor(engine.cpu_exec, lambda: hub.state_after_utterance(role=caller_role, principal_id=caller_principal))
        return web.json_response({"ok": top_ok, "error": top_err, "gate_5state": lbl5, "effective_gate": chosen_ck, "scores": sc5, "route": "EMBODIED_SKILL_DAG", "reply": top_reply, "result": res_scoped, **snap})

    async def _perform_reset(
        req: web.Request,
        *,
        clear_persistent_memory: bool,
        clear_persons: bool = False,
        target_session_id: str = "",
        reset_op_id: str = "",
        explicit_scope: str = "session",
    ) -> web.Response:
        caller_role = str(req.get("auth_role") or "user")
        caller_pid = str(req.get("principal_id") or "")
        req_sid = str(target_session_id or "").strip()
        req_op = str(reset_op_id or "").strip()
        scope_l = str(explicit_scope or "session").strip().lower()

        loop = asyncio.get_running_loop()
        pending_reply: asyncio.Future[tuple[int, dict[str, Any]]] = loop.create_future()

        def reset_shared_runtime() -> dict[str, Any]:
            with hardware_mutation_lock:
                return hub.orch.reset_runtime(
                    clear_persistent_memory=clear_persistent_memory,
                    clear_persons=clear_persons,
                )

        async def _do_reset() -> tuple[int, dict[str, Any]]:
            async with reset_lock:
                if getattr(hub, "_runtime_stopping", False):
                    return 503, {"ok": False, "error": "server_shutting_down"}
                # A reset which passes admission must finish even if the HTTP caller disconnects.
                if not await confirm_request_authorization(req):
                    raise RequestAuthorizationExpired
                is_admin_r = caller_role == "admin"
                reset_shared = clear_persistent_memory or (is_admin_r and scope_l == "shared")
                if reset_shared:
                    async with ws_admission_lock:
                        if getattr(hub, "_runtime_stopping", False):
                            return 503, {"ok": False, "error": "server_shutting_down"}
                        if not request_auth_current(req):
                            raise RequestAuthorizationExpired
                        hub._shared_reset_in_progress = True
                try:
                    sessions = [s for s in engine.active_sessions if isinstance(s, EmbodiedDuplexSession)]
                    if not reset_shared:
                        if not req_sid:
                            return 400, {"ok": False, "error": "session_id_required"}
                        sessions = [s for s in sessions if s.session_id == req_sid]
                        if not sessions:
                            return 400, {"ok": False, "error": "session_not_found"}
                        if not is_admin_r and any(s.principal_id and not hub._principal_owns_id(caller_pid, s.principal_id) for s in sessions):
                            return 403, {"ok": False, "error": "forbidden_session_target"}

                    started_resets: list[tuple[EmbodiedDuplexSession, int, list[Any]]] = []
                    result: dict[str, Any] = {"ok": True}
                    reset_error = ""
                    shared_runtime_reset = False
                    try:
                        for sess in sessions:
                            op_sgen, op_tasks = sess.begin_session_reset()
                            started_resets.append((sess, op_sgen, op_tasks))
                        if reset_shared:
                            runtime_result = await loop.run_in_executor(
                                (getattr(engine, "control_exec", None) or engine.cpu_exec),
                                reset_shared_runtime,
                            )
                            if isinstance(runtime_result, dict) and runtime_result.get("ok") is True:
                                result = runtime_result
                                shared_runtime_reset = True
                                hub._prev_kf_thumb = None
                                await loop.run_in_executor(engine.proactive_exec, hub.async_proactive.reset)
                            else:
                                reset_error = "reset_failed"
                        hub.refresh_health_cache()
                    except Exception as exc:
                        reset_error = "reset_failed"
                        log(f"RESET_ERR: {redact_secrets(exc)}")

                    st_ver = hub.next_state_version()
                    r_gen = hub.bb.get_reset_generation()
                    result = {
                        **result,
                        "ok": not reset_error,
                        "scope": scope_l,
                        "shared_runtime_reset": shared_runtime_reset,
                        "persistent_memory_cleared": bool(result.get("persistent_memory_cleared")),
                        "state_version": st_ver,
                        "reset_generation": r_gen,
                        "instance_id": hub.instance_id,
                        "reset_op_id": req_op,
                        "session_id": req_sid,
                    }
                    if not reset_shared and len(started_resets) == 1:
                        result["session_reset_gen"] = started_resets[0][1]
                    if reset_error:
                        result["error"] = reset_error

                    if started_resets:
                        # Start the transport cleanup deadline after admitted database writes drain.
                        await asyncio.gather(
                            *(sess._wait_for_biometric_writes(op_sgen) for sess, op_sgen, _ in started_resets),
                            return_exceptions=True,
                        )

                        async def finish_sessions() -> list[Any]:
                            outcomes = await asyncio.gather(
                                *(
                                    sess.finish_session_reset(
                                        r_gen, st_ver, reset_op_id=req_op, reset_error=reset_error,
                                        expected_sgen=op_sgen, captured_tasks=op_tasks, publish_ack=not reset_shared,
                                    )
                                    for sess, op_sgen, op_tasks in started_resets
                                ),
                                return_exceptions=True,
                            )
                            if reset_shared:
                                ack_error = reset_error
                                if not ack_error and any(outcomes):
                                    ack_error = "session_reset_cleanup_failed"
                                hub._shared_reset_in_progress = False
                                await asyncio.gather(
                                    *(
                                        _publish_session_reset(sess, r_gen, st_ver, op_sgen, req_op, ack_error)
                                        for sess, op_sgen, _ in started_resets
                                    ),
                                    return_exceptions=True,
                                )
                            return outcomes

                        cleanup = asyncio.create_task(finish_sessions())
                        completed, _ = await asyncio.wait({cleanup}, timeout=4.0)
                        if not completed and not pending_reply.done():
                            pending_reply.set_result((503, {**result, "ok": False, "error": "session_reset_cleanup_pending"}))
                        settled = await cleanup
                        if not reset_error and any(settled):
                            return 503, {**result, "ok": False, "error": "session_reset_cleanup_failed"}
                    return (500 if reset_error else 200), result
                finally:
                    if reset_shared:
                        hub._shared_reset_in_progress = False

        def _reset_finished(task: asyncio.Task) -> None:
            reset_operations.discard(task)
            if not task.cancelled():
                task.exception()

        operation = asyncio.create_task(_do_reset())
        reset_operations.add(operation)
        operation.add_done_callback(_reset_finished)
        try:
            completed, _ = await asyncio.wait({operation, pending_reply}, return_when=asyncio.FIRST_COMPLETED)
            st_code, result = (operation if operation in completed else pending_reply).result()
            if result.get("ok"):
                mark_operation_receipt(req, committed=True)
            elif result.get("shared_runtime_reset") or "session_reset_gen" in result:
                req["operation_receipt"] = {
                    "ok": False, "committed": True, "error": result["error"],
                }
            return web.json_response(result, status=st_code)
        finally:
            pending_reply.cancel()

    async def api_reset(req: web.Request) -> web.Response:
        """Session-scoped reset (default): resets virtual HAL, tasks & active sessions while PRESERVING long-term memory."""
        scope = "session"
        confirm_wipe = False
        clear_persons = False
        req_sid = ""
        req_op = ""
        if req.can_read_body:
            raw_b = await req.read()
            if raw_b.strip():
                try:
                    body = json.loads(raw_b.decode("utf-8"))
                    if isinstance(body, dict):
                        scope = str(body.get("scope") or "session").strip().lower()
                        confirm_wipe = (body.get("confirm_wipe") is True)
                        clear_persons = (body.get("clear_persons") is True)
                        req_sid = str(body.get("session_id") or "").strip()
                        req_op = str(body.get("reset_op_id") or "").strip()
                except Exception:
                    return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        if scope not in ("session", "shared", "full"):
            return web.json_response({"ok": False, "error": "invalid_reset_scope"}, status=400)
        if scope == "shared":
            if req.get("auth_role") != "admin":
                return web.json_response({"ok": False, "error": "forbidden", "message": "Shared runtime reset requires admin privilege"}, status=403)
            return await _perform_reset(req, clear_persistent_memory=False, target_session_id=req_sid, reset_op_id=req_op, explicit_scope="shared")
        if scope == "full":
            if req.get("auth_role") != "admin":
                return web.json_response({"ok": False, "error": "forbidden", "message": "Full persistent wipe requires admin privilege"}, status=403)
            if not confirm_wipe:
                return web.json_response({"ok": False, "error": "confirm_wipe_required"}, status=400)
            return await _perform_reset(req, clear_persistent_memory=True, clear_persons=clear_persons, target_session_id=req_sid, reset_op_id=req_op, explicit_scope="full")
        if not req_sid:
            return web.json_response({"ok": False, "error": "session_id_required"}, status=400)
        return await _perform_reset(req, clear_persistent_memory=False, target_session_id=req_sid, reset_op_id=req_op, explicit_scope="session")

    async def api_reset_full(req: web.Request) -> web.Response:
        """Admin-only full persistent memory wipe (requires X-Admin-Token + confirm_wipe=true)."""
        body, err_resp = await _parse_json_dict(req)
        if err_resp is not None:
            return err_resp
        assert body is not None
        if body.get("confirm_wipe") is not True:
            return web.json_response({"ok": False, "error": "confirm_wipe_required"}, status=400)
        return await _perform_reset(
            req,
            clear_persistent_memory=True,
            clear_persons=(body.get("clear_persons") is True),
            target_session_id=str(body.get("session_id") or "").strip(),
            reset_op_id=str(body.get("reset_op_id") or "").strip(),
            explicit_scope="full",
        )

    async def classify_debug(req: web.Request) -> web.Response:
        nonlocal classify_debug_waiters
        body, err_resp = await _parse_json_dict(req)
        if err_resp is not None:
            return err_resp
        assert body is not None
        user_prompt = str(body.get("user_prompt") or "")
        if len(user_prompt) > 4096:
            return web.json_response({"ok": False, "error": "user_prompt exceeds 4096 chars"}, status=400)
        utt = str(body.get("utterance") or body.get("text") or "").strip()[:512]
        task_state_req = str(body.get("task_state") or "无")[:32]
        ai_speaking_req = bool(body.get("ai_speaking", False))
        is_prefix_req = bool(body.get("is_prefix", False))
        raw_hist = body.get("recent_history") or []
        if not isinstance(raw_hist, list):
            raw_hist = []
        capped_hist = [
            {"role": str(m.get("role") or "user")[:16], "content": str(m.get("content") or "")[:256]}
            for m in raw_hist[-12:]
            if isinstance(m, dict)
        ]
        if not user_prompt:
            if not utt:
                return web.json_response({"error": "missing user_prompt or utterance"}, status=400)
            vis = body.get("visual_meta")
            aud = body.get("audio_meta")
            if (vis is not None and not isinstance(vis, dict)) or (aud is not None and not isinstance(aud, dict)):
                return web.json_response({"ok": False, "error": "invalid_prompt_metadata"}, status=400)
            vis = vis or {}
            aud = aud or {}
            cam_on = bool(body.get("cam_on", True))
            try:
                n_people = max(0, min(64, int(vis.get("n_people", 1))))
                delta_v = float(body.get("delta_t_s", 2.0)) if body.get("delta_t_s", 2.0) is not None else None
                eou_v = float(body.get("eou_prob", 0.95))
                hf_v = float(aud.get("hf_ratio", 0.03))
                dur_v = float(aud.get("duration_s", 1.5))
            except (OverflowError, TypeError, ValueError):
                return web.json_response({"ok": False, "error": "invalid_numeric_field"}, status=400)
            if not all(value is None or math.isfinite(value) for value in (delta_v, eou_v, hf_v, dur_v)):
                return web.json_response({"ok": False, "error": "invalid_numeric_field"}, status=400)
            scene = str(vis.get("scene") or ("无人遮挡" if n_people <= 0 else ("单人" if n_people == 1 else "多人")))[:32]
            if scene not in g5.VALID_SCENES:
                scene = "无人遮挡" if n_people <= 0 else ("单人" if n_people == 1 else "多人")
            raw_tags = body.get("tags")
            capped_tags = [str(t or "")[:32] for t in raw_tags[:16] if str(t or "").strip()] if isinstance(raw_tags, list) else []
            if not capped_tags:
                capped_tags = ["NEUTRAL", "Speech"]
            # SSOT with production voice path: loudness_dbfs defaults to None ("未知") unless explicitly opted in!
            loud_val: float | None = None
            if bool(body.get("include_raw_loudness", False)):
                loud_val = aud.get("loudness_dbfs")
                if loud_val is None and isinstance(aud.get("loudness_str"), str) and aud["loudness_str"].endswith("dBFS"):
                    try:
                        loud_val = float(aud["loudness_str"].replace("dBFS", "").strip())
                    except ValueError:
                        loud_val = None
                elif loud_val is not None:
                    try:
                        loud_val = float(loud_val)
                    except OverflowError:
                        return web.json_response({"ok": False, "error": "invalid_numeric_field"}, status=400)
                    except (TypeError, ValueError):
                        loud_val = None
                if loud_val is not None and not math.isfinite(loud_val):
                    return web.json_response({"ok": False, "error": "invalid_numeric_field"}, status=400)
            user_prompt = g5.format_gate_5state_user_prompt(
                text=utt,
                ai_speaking=bool(body.get("ai_speaking", False)),
                is_prefix=bool(body.get("is_prefix", False)),
                task_state=task_state_req,
                delta_t_s=delta_v,
                eou_prob=eou_v,
                loudness_dbfs=loud_val,
                hf_ratio=hf_v,
                dur_s=dur_v,
                tags=capped_tags,
                recent_history=capped_hist,
                cam_on=cam_on,
                scene=scene,
                pose=str(vis.get("pose") or "正视")[:32],
                lip=str(vis.get("lip") or "同步")[:32],
            )
            if len(user_prompt) > 4096:
                return web.json_response({"ok": False, "error": "user_prompt exceeds 4096 chars"}, status=400)
        else:
            try:
                parsed = g5.parse_gate_5state_prompt(user_prompt)
            except ValueError:
                return web.json_response({"ok": False, "error": "invalid_user_prompt"}, status=400)
            utt = utt or str(parsed.get("text") or "")
            task_state_req = str(parsed.get("task_state") or task_state_req)
            if "ai_speaking" not in body and parsed.get("ai_speaking") is not None:
                ai_speaking_req = bool(parsed.get("ai_speaking"))
            if "is_prefix" not in body and parsed.get("is_prefix") is not None:
                is_prefix_req = bool(parsed.get("is_prefix"))
        valid_idx = g5.valid_indices_for_prompt(user_prompt)
        if classify_debug_waiters >= 8:
            return web.json_response({"ok": False, "error": "classify_debug_overloaded"}, status=429)
        auth_check = request_auth_check(req)
        deadline = time.monotonic() + _CLASSIFY_DEBUG_TIMEOUT_S
        classify_debug_waiters += 1
        acquire_slot = asyncio.create_task(classify_debug_sem.acquire())
        acquired = False
        try:
            ready, _ = await asyncio.wait({acquire_slot}, timeout=deadline - time.monotonic())
            if not ready:
                return web.json_response({"ok": False, "error": "classify_debug_queue_timeout"}, status=504)
            acquired = acquire_slot.result()
        finally:
            classify_debug_waiters -= 1
            # Cancellation can arrive after the semaphore grants the slot.
            if not acquired:
                if not acquire_slot.done():
                    acquire_slot.cancel()
                elif not acquire_slot.cancelled() and acquire_slot.result():
                    classify_debug_sem.release()

        def check_admission() -> None:
            if not auth_check():
                raise RequestAuthorizationExpired
            if time.monotonic() >= deadline:
                raise asyncio.TimeoutError

        def run_classification() -> tuple[str, dict[str, float], float]:
            check_admission()
            classify = engine.classify_user_prompt
            if "admission_deadline" in inspect.signature(classify).parameters:
                return classify(user_prompt, valid_idx, admission_deadline=deadline, authorization_check=auth_check)
            return classify(user_prompt, valid_idx)

        def release_slot(completed: asyncio.Future) -> None:
            classify_debug_sem.release()
            if not completed.cancelled():
                completed.exception()

        job = None
        try:
            check_admission()
            job = engine.fast_gpu_exec.submit(run_classification)
            completion = asyncio.wrap_future(job)
            completion.add_done_callback(release_slot)
            best, scores, cls_ms = await asyncio.wait_for(
                asyncio.shield(completion), timeout=deadline - time.monotonic(),
            )
        except asyncio.TimeoutError:
            return web.json_response({"ok": False, "error": "classify_debug_timeout"}, status=504)
        except ValueError:
            return web.json_response({"ok": False, "error": "invalid_user_prompt"}, status=400)
        finally:
            if job is None:
                classify_debug_sem.release()
            else:
                # Queued work can relinquish immediately. Running work retains the slot until it settles.
                job.cancel()
        raw_best = best
        is_pending_ts = task_state_req == "待确认中"
        is_active_ts = task_state_req not in ("无", "待确认中", "")
        best, guard_reason = IntentRouter.apply_gate_5state_post_guard(
            best,
            scores,
            text=utt,
            task_state=task_state_req,
            ai_speaking=ai_speaking_req,
            is_prefix=is_prefix_req,
            has_active_tasks=is_active_ts,
            has_active_leases=(task_state_req == "投影播放中"),
            has_resumable_frames=False,
        )
        # Also compute effective production route for full debug parity
        eff_route = best
        if best in ("C", "K") and utt:
            sub = IntentRouter.route(
                utt,
                hub.hw_bb.snapshot(),
                is_active_ts,
                gate_label=best,
                has_pending_proposal=is_pending_ts,
                has_awaiting_resume_confirm=False,
            )
            eff_route = sub.route
            if best == "C" and eff_route == "CHAT_OR_LIVE_VISION":
                promo, _ = IntentRouter.should_promote_c_to_k(
                    utt,
                    has_active_tasks=is_active_ts,
                    has_active_leases=(task_state_req == "投影播放中"),
                )
                if promo:
                    eff_route = "EMBODIED_SKILL_DAG"
        return web.json_response(
            {
                "decision": best,
                "label": best,
                "raw_label": raw_best,
                "guard_reason": guard_reason,
                "label_name": g5.LABEL_NAMES.get(best, best),
                "effective_route": eff_route,
                "scores": scores,
                "cls_ms": cls_ms,
                "gate": g5.SCHEMA_VERSION,
                "simulated_context": {
                    "task_state": task_state_req,
                    "has_active_tasks": is_active_ts,
                    "has_pending_proposal": is_pending_ts,
                    "has_awaiting_resume_confirm": False,
                    "approximated": True,
                },
                "user_prompt": user_prompt,
            }
        )

    max_emb_ws = max(1, int(os.environ.get("EMBODIED_MAX_WS_SESSIONS", "16")))

    reserved_ws_sessions = 0

    async def _close_unready_ws(ws: web.WebSocketResponse, reason: str) -> None:
        code = WSCloseCode.GOING_AWAY if getattr(hub, "_runtime_stopping", False) else WSCloseCode.TRY_AGAIN_LATER
        try:
            await asyncio.wait_for(ws.close(code=code, message=reason.encode("ascii"), drain=False), timeout=2.0)
        except (ConnectionError, asyncio.TimeoutError):
            pass

    async def ws_handler(req: web.Request) -> web.StreamResponse:
        nonlocal reserved_ws_sessions
        if reason := _runtime_unavailable(hub):
            return web.json_response({"ok": False, "error": reason}, status=503, headers={"Retry-After": "1"})
        if max(len(engine.active_sessions), reserved_ws_sessions) >= max_emb_ws:
            return web.json_response({"ok": False, "error": "server_busy"}, status=503)
        reserved_ws_sessions += 1
        try:
            return await _serve_embodied_ws(req)
        finally:
            reserved_ws_sessions -= 1

    async def _serve_embodied_ws(req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024, heartbeat=25.0)
        await ws.prepare(req)
        if reason := _runtime_unavailable(hub):
            await _close_unready_ws(ws, reason)
            return ws
        loop = asyncio.get_running_loop()
        video_q = str(req.query.get("video", "1")).strip().lower() in ("1", "true", "yes")
        principal_id = str(req.get("principal_id") or "")
        principal_role = str(req.get("auth_role") or "user")
        session = EmbodiedDuplexSession(
            ws,
            engine,
            hub,
            loop,
            video_enabled=video_q,
            principal_id=principal_id,
            principal_role=principal_role,
            auth_jti=str(req.get("auth_jti") or ""),
            auth_expires_at=float(req.get("auth_expires_at") or 0.0),
            auth_cred_version=str(req.get("auth_cred_version") or ""),
            reminder_receipts=req.query.get("reminder_receipts") == "1",
        )
        if not await session._revalidate_auth():
            await ws.close(code=4401, message=b"auth expired or revoked", drain=False)
            return ws
        text_workers: set[asyncio.Task] = set()
        try:
            ready_published = False
            async with ws_admission_lock:
                reason = _runtime_unavailable(hub)
                if not reason:
                    engine.active_sessions.add(session)
                    hub.register_session(session)
                    log(f"WS embodied 5-state session connected (sid={session.session_id} video={session.video_enabled})")
                    # Local media and control are ready independently of the upstream turn provider.
                    ready_published = await session.send_json(
                        {
                            "type": "ready",
                            "session_id": session.session_id,
                            "browser_auth_scope": str(req.get("browser_auth_scope") or ""),
                            "instance_id": hub.instance_id,
                            "reset_generation": hub.bb.get_reset_generation(),
                            "model": "smart-duplex-embodied-5state",
                            "schema_version": g5.SCHEMA_VERSION,
                            "backend": engine.qwen_model,
                            "voice": engine.qwen_voice,
                            "hal_backend": hub.hal.backend_name,
                            "input_rate": IN_RATE,
                            "output_rate": OUT_RATE,
                            "video": session.video_enabled,
                            "voice_muted": session._is_voice_muted_now(),
                            "session_reset_gen": session.session_reset_gen,
                            "input_chunk_ms": 20.0,
                        }
                    )
            if reason:
                await _close_unready_ws(ws, reason)
                return ws
            if not ready_published:
                if session._auth_close_task is not None:
                    await asyncio.wait({session._auth_close_task}, timeout=1.5)
                if not ws.closed:
                    await _close_unready_ws(ws, "ready_not_delivered")
                return ws
            session.start_background_loops()

            async def _text_receipt(
                request_id: int | None, runtime_gen: int, session_gen: int, *,
                text: str = "", error: str = "", message: str = "",
                stop_receipt: _TypedStopReceipt | None = None,
            ) -> None:
                if session._reset_in_progress or session._is_gen_stale(runtime_gen, session_gen):
                    return
                if error:
                    payload = {"type": "error", "error": error}
                    if message:
                        payload["message"] = message
                else:
                    payload = {"type": "input_text", "text": text}
                    if stop_receipt is not None:
                        payload["stop"] = {"brake_committed": True, "cancellation": stop_receipt.cancellation}
                if request_id is not None:
                    payload["request_id"] = request_id
                    payload["session_reset_gen"] = session_gen
                await session.send_json(payload, expected_session_epoch=(runtime_gen, session_gen))

            async def _handle_queued_text_item(
                utxt: str, request_unmute: bool, bb_gen_txt: int, sess_gen_txt: int,
                mute_gen_txt: int, forget_gen_txt: int, ws_pid: str, utterance_mono: float, request_id: int | None,
                motion_stop_token: int | None, camera_gen: int | None,
            ) -> None:
                utxt = g5.normalize_gate_transcript(utxt)

                async def reply(
                    error: str = "", message: str = "", *, stop_receipt: _TypedStopReceipt | None = None,
                ) -> None:
                    await _text_receipt(
                        request_id, bb_gen_txt, sess_gen_txt, text=utxt, error=error, message=message,
                        stop_receipt=stop_receipt,
                    )

                def _stale_text() -> bool:
                    return (
                        session._is_gen_stale(bb_gen_txt, sess_gen_txt)
                        or session._voice_mute_gen != mute_gen_txt
                        or session._person_forget_state() != (forget_gen_txt, 0)
                        or not session.is_auth_valid()
                    )

                was_muted = session._is_voice_muted_now()
                if _stale_text():
                    await reply("dispatch_dropped")
                    return
                mute_kind_txt = classify_mute_session_command(utxt)
                if mute_kind_txt is not None and await session._can_stop_conversation(utxt, mute_kind_txt):
                    rolled = await session._enter_voice_mute(
                        mute_kind_txt,
                        target_turn_id=None,
                        can_commit=lambda: not _stale_text() and not session._reset_in_progress,
                    )
                    if rolled is not None:
                        await session._emit_gate_debug("R_VOICE_MUTED_ENTER", "R", utxt, {"voice_muted": True, "mode": mute_kind_txt})
                        await reply()
                    else:
                        await reply("dispatch_dropped")
                    return
                if was_muted:
                    if is_unmute_session_command(utxt):
                        session._set_voice_muted(False)
                        mute_gen_txt = session._voice_mute_gen
                        await session.send_json({"type": "voice_mute_status", "muted": False})
                        await session._emit_gate_debug("C_VOICE_UNMUTED", "C", utxt, {"voice_muted": False})
                        if _stale_text():
                            await reply("dispatch_dropped")
                            return
                        await session._acknowledge_voice_unmute(
                            utxt, target_turn_id=None, gen_pair=(bb_gen_txt, sess_gen_txt),
                            mute_gen=mute_gen_txt, forget_gen=forget_gen_txt,
                        )
                        await reply()
                        return
                    if not WAKEWORD_RE.search(utxt) and not request_unmute:
                        await session._emit_gate_debug("R_VOICE_MUTED", "R", utxt, {"voice_muted": True})
                        await reply("voice_muted", "会话已静音，请先解除静音。")
                        return
                tstate = await session._scoped_gate_task_state()
                if _stale_text():
                    await reply("dispatch_dropped")
                    return
                spk_snap = _QWEN_NO_SPEAKER_CONTEXT
                text_kfs: list[str] = []

                def _discard_retired_video() -> None:
                    nonlocal camera_gen, spk_snap, text_kfs
                    if not session._camera_generation_is_current(camera_gen):
                        camera_gen = None
                        spk_snap = _QWEN_NO_SPEAKER_CONTEXT
                        text_kfs = []

                if camera_gen is None and not session.video_enabled:
                    spk_snap = session._get_valid_speaker_snapshot(allow_tracker_read=False)
                if camera_gen is not None and session._camera_generation_is_current(camera_gen):
                    vis_full = await loop.run_in_executor(
                        engine.cpu_exec,
                        lambda: session.visual_tracker.get_summary(
                            caller_role=session.principal_role, caller_principal_id=session.principal_id,
                        ),
                    )
                    if _stale_text():
                        await reply("dispatch_dropped")
                        return
                    if session._camera_generation_is_current(camera_gen):
                        vis_full = copy.deepcopy(vis_full)
                        if vis_full.get("people"):
                            session._commit_visual_fusion_result(
                                vis_full, expected_person_forget_gen=forget_gen_txt, observed_speech=False,
                            )
                        spk_snap = session._get_valid_speaker_snapshot(vis_override=vis_full, allow_tracker_read=False)
                        text_kfs = await session._select_typed_view_keyframe(vis_full)
                _discard_retired_video()
                vis_pub = strip_private_summary_fields(spk_snap.get("vis") or {})
                try:
                    lbl5, sc5, cls_ms = await loop.run_in_executor(
                        engine.fast_gpu_exec,
                        lambda: engine.classify_gate_5state(
                            text=utxt, ai_speaking=False, is_prefix=False, task_state=tstate,
                            delta_t_s=2.0, eou_prob=0.95, loudness_dbfs=None, hf_ratio=0.03,
                            dur_s=2.0, tags=["NEUTRAL", "Speech"], recent_history=session._get_fresh_gate_history(),
                            cam_on=bool(vis_pub.get("cam_on")), scene=str(vis_pub.get("scene") or "单人"),
                            pose=str(vis_pub.get("pose") or "正视"), lip=str(vis_pub.get("lip") or "同步"),
                        ),
                    )
                except g5.GatePromptTooLong:
                    await reply("utterance_too_long")
                    return
                except ValueError:
                    await reply("invalid_gate_prompt")
                    return
                if _stale_text():
                    await reply("dispatch_dropped")
                    return
                gate_activity = await session._read_gate_activity()
                if _stale_text():
                    await reply("dispatch_dropped")
                    return
                # The typed 5-state prompt omits visual fields. Keep its result and retire optional media.
                _discard_retired_video()
                vis_pub = strip_private_summary_fields(spk_snap.get("vis") or {})
                lbl5, _guard_rsn_txt = IntentRouter.apply_gate_5state_post_guard(
                    lbl5, sc5, text=utxt, task_state=tstate, ai_speaking=False, is_prefix=False,
                    **gate_activity,
                )
                debug_meta = {
                    "scores": sc5, "cls_ms": cls_ms, "task_state": tstate, "vision": vis_pub,
                    "_vision_epoch": (bb_gen_txt, sess_gen_txt, forget_gen_txt), "_camera_generation": camera_gen,
                }
                pure_chat_only = lbl5 == "R"
                if pure_chat_only:
                    if _guard_rsn_txt:
                        await session._emit_gate_debug(_guard_rsn_txt, "R", utxt, debug_meta)
                        await session.send_json({"type": "route_debug", "route": "REJECTED_R", "reason": _guard_rsn_txt, "text": utxt})
                        await reply("dispatch_rejected", "这条指令未被接受。")
                        return
                    if session._is_voice_muted_now():
                        await session._emit_gate_debug("R_VOICE_MUTED", "R", utxt, {"voice_muted": True})
                        await reply("voice_muted", "会话已静音，请先解除静音。")
                        return
                    chosen_ck = "C"
                    decision = "C_TEXT_PURE_CHAT"
                elif lbl5 in ("C", "K"):
                    committed_mute_gen = session._commit_text_gate_mute(mute_gen_txt, was_muted)
                    if committed_mute_gen is None:
                        await reply("dispatch_dropped")
                        return
                    mute_gen_txt = committed_mute_gen
                    if was_muted:
                        await session.send_json({"type": "voice_mute_status", "muted": False})
                    chosen_ck = "K" if (lbl5 == "K" or sc5.get("K", 0.0) >= sc5.get("C", 0.0)) else "C"
                    decision = f"{chosen_ck}_TEXT_5STATE"
                else:
                    await reply("dispatch_rejected", "这条指令未被接受。")
                    return

                await session._emit_gate_debug(decision, chosen_ck, utxt, debug_meta)
                if _stale_text():
                    await reply("dispatch_dropped")
                    return
                if session._current_emergency_turn() is not None:
                    await reply("emergency_playback_active", "紧急告警播报中，请稍后重试。")
                    return
                _discard_retired_video()
                dispatch_result = await session._dispatch_from_5state(
                    chosen_ck, None, utxt, text_kfs, proposal_id=ws_pid, expected_reset_gen=bb_gen_txt,
                    expected_sess_gen=sess_gen_txt, pure_chat_only=pure_chat_only, speaker_snap=spk_snap,
                    expected_mute_gen=mute_gen_txt, expected_person_forget_gen=forget_gen_txt,
                    expected_camera_gen=camera_gen,
                    enrollment_reference_mono=utterance_mono if camera_gen is not None else None,
                    expected_motion_stop_token=motion_stop_token,
                    require_receipt=True, allow_camera_fallback=True,
                )
                if isinstance(dispatch_result, _TypedStopReceipt):
                    await reply(stop_receipt=dispatch_result)
                elif isinstance(dispatch_result, dict):
                    reason = "planning_busy" if dispatch_result.get("dropped") == "planning_busy" else "dispatch_refused"
                    await reply(reason, str(dispatch_result.get("reply") or "这条指令未被接受。"))
                elif dispatch_result:
                    await reply(dispatch_result)
                else:
                    await reply()

            async def _text_worker_loop(text_queue: asyncio.Queue[_QueuedTextUtterance]) -> None:
                while not session.closed and session._text_queue is text_queue:
                    item = await text_queue.get()
                    try:
                        if session._text_queue is text_queue:
                            await _handle_queued_text_item(*item)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        log(f"WS_TEXT_WORKER_ERR: {redact_secrets(exc)}")
                        await _text_receipt(
                            item.request_id, item.runtime_generation, item.session_generation, error="dispatch_failed",
                        )
                    finally:
                        text_queue.task_done()

            def _get_text_queue() -> asyncio.Queue[_QueuedTextUtterance]:
                text_queue = getattr(session, "_text_queue", None)
                if text_queue is None:
                    text_queue = asyncio.Queue(maxsize=8)
                    session._text_queue = text_queue
                    worker = asyncio.create_task(_text_worker_loop(text_queue))
                    session._text_worker_task = worker
                    text_workers.add(worker)
                    worker.add_done_callback(text_workers.discard)
                return text_queue

            async for msg in ws:
                if not await session._revalidate_auth():
                    await session.close_for_auth_revoked("auth_expired_or_revoked")
                    if session.closed:
                        break
                    continue
                if msg.type == WSMsgType.BINARY:
                    raw_pcm = msg.data
                    pcm_sgen = None
                    if len(raw_pcm) >= 8 and raw_pcm[:4] == b"PCM1":
                        pcm_sgen = struct.unpack("<I", raw_pcm[4:8])[0]
                        raw_pcm = raw_pcm[8:]
                    if session._admit_media_generation(pcm_sgen) and raw_pcm:
                        await session.feed_pcm_bytes(raw_pcm)
                elif msg.type == WSMsgType.TEXT:
                    try:
                        payload = json.loads(msg.data)
                    except Exception:
                        continue
                    if not isinstance(payload, dict):
                        await session.send_json({"type": "error", "error": "invalid_json_object"})
                        continue
                    mtype = payload.get("type")
                    if mtype == "media_epoch":
                        me_sgen = payload.get("session_reset_gen")
                        if me_sgen is not None:
                            session._admit_media_generation(me_sgen)
                    elif mtype in ("camera_source_lost", "camera_source_paused", "camera_source_resumed"):
                        source_gen = payload.get("session_reset_gen")
                        if source_gen is not None and session._admit_media_generation(source_gen):
                            if mtype == "camera_source_resumed":
                                session._resume_video_source()
                            else:
                                session._retire_video_source(permanent=mtype == "camera_source_lost")
                    elif mtype == "video" and session.video_enabled:
                        if not session._admit_media_generation(payload.get("session_reset_gen")):
                            continue
                        data_b64 = str(payload.get("data") or "")
                        if data_b64:
                            try:
                                raw_jpg = base64.b64decode(data_b64, validate=True)
                                if len(raw_jpg) <= 420 * 1024 and raw_jpg.startswith(b"\xff\xd8"):
                                    session.schedule_video_frame(data_b64, raw_jpg)
                            except Exception:
                                pass
                    elif mtype == "text_utterance":
                        raw_request_id = payload.get("request_id")
                        request_id = raw_request_id if type(raw_request_id) is int and 0 < raw_request_id < 2**53 else None
                        if session._reset_in_progress or _runtime_unavailable(hub) == "reset_in_progress":
                            await session._reject_undispatched_text(request_id, "reset_in_progress")
                            continue
                        _msg_sgen = payload.get("session_reset_gen")
                        if _msg_sgen is not None:
                            try:
                                msg_sgen = int(_msg_sgen)
                            except (OverflowError, TypeError, ValueError):
                                await session._reject_undispatched_text(request_id, "invalid_session_reset_gen")
                                continue
                            if msg_sgen != session.session_reset_gen:
                                await session._reject_undispatched_text(request_id, "reset_during_dispatch")
                                continue
                        utxt = str(payload.get("text") or "").strip()
                        if utxt:
                            utterance_mono = time.monotonic()
                            bb_gen_txt, sess_gen_txt = session._current_gen_pair()
                            motion_stop_token = _current_chassis_stop_token(hub.hal)
                            if len(utxt) > 2048:
                                await _text_receipt(request_id, bb_gen_txt, sess_gen_txt, error="utterance_too_long")
                                continue
                            ws_pid = str(payload.get("proposal_id") or getattr(session, "_presented_proposal_id", "") or "").strip() or "__NO_PROPOSAL__"
                            hw_ws_snap = hub.hw_bb.snapshot()
                            if str(((hw_ws_snap.get("mobility") or {}).get("motion_mode") or "IDLE")) == "IDLE" and hasattr(hub.hal, "is_moving") and hub.hal.is_moving():
                                hw_ws_snap = dict(hw_ws_snap)
                                mob_w = dict(hw_ws_snap.get("mobility") or {})
                                mob_w["motion_mode"] = "NAV"
                                hw_ws_snap["mobility"] = mob_w
                            if is_narrow_emergency_chassis_stop(utxt, hw_ws_snap):
                                ctrl_ex_ws = getattr(engine, "control_exec", None) or engine.cpu_exec
                                brake = await _run_emergency_brake(
                                    engine, hub.orch, bb_gen_txt,
                                    caller_role=session.principal_role, caller_principal_id=session.principal_id,
                                    abort_check=lambda: session._session_dispatch_stale(bb_gen_txt, sess_gen_txt),
                                    expected_motion_stop_token=motion_stop_token,
                                )
                                if brake.get("dropped"):
                                    await _text_receipt(request_id, bb_gen_txt, sess_gen_txt, error=str(brake["dropped"]))
                                    continue
                                if not brake.get("ok"):
                                    await _text_receipt(request_id, bb_gen_txt, sess_gen_txt, error="reflex_failed")
                                    continue
                                if session.is_ai_speaking():
                                    await session.cancel_active_turn("reflex_stop")
                                pending_cancel = loop.run_in_executor(
                                    ctrl_ex_ws,
                                    lambda: hub.orch._execute_cancel_all(
                                        utxt, expected_reset_gen=bb_gen_txt, caller_role=session.principal_role,
                                        caller_principal_id=session.principal_id, session_id=session.session_id,
                                        origin_session_reset_gen=sess_gen_txt,
                                        abort_check=lambda: session._is_gen_stale(bb_gen_txt, sess_gen_txt) or not session.is_auth_valid(),
                                        expected_stop_fence=brake.get("_cancel_fence"),
                                    ),
                                )
                                stop_receipt = await _typed_stop_receipt(pending_cancel)
                                await session._emit_gate_debug("K_EMERGENCY_CHASSIS_STOP", "K", utxt, {"voice_muted": session._is_voice_muted_now()})
                                await session._push_robot_state(force=True)
                                await _text_receipt(request_id, bb_gen_txt, sess_gen_txt, text=utxt, stop_receipt=stop_receipt)
                                continue
                            try:
                                session._is_voice_muted_now()
                                _get_text_queue().put_nowait(_QueuedTextUtterance(
                                    text=utxt, request_unmute=payload.get("unmute") is True,
                                    runtime_generation=bb_gen_txt, session_generation=sess_gen_txt,
                                    mute_generation=session._voice_mute_gen, forget_generation=session._person_forget_state()[0],
                                    proposal_id=ws_pid, utterance_mono=utterance_mono, request_id=request_id,
                                    motion_stop_token=motion_stop_token,
                                    camera_generation=session._capture_camera_generation(),
                                ))
                            except asyncio.QueueFull:
                                await _text_receipt(request_id, bb_gen_txt, sess_gen_txt, error="text_queue_busy")
                                continue
                    elif mtype == "reminder_seen" and session.reminder_receipts:
                        occurrence = payload.get("reminder_occurrence")
                        lease_id = payload.get("reminder_delivery_id")
                        reset_gen = payload.get("session_reset_gen")
                        if isinstance(occurrence, str) and isinstance(lease_id, str) and type(reset_gen) is int:
                            session._acknowledge_due_reminder(occurrence, lease_id, reset_gen)
                    elif mtype == "played":
                        try:
                            session._record_playback_ack(int(payload.get("ack", 0)))
                        except (OverflowError, TypeError, ValueError):
                            pass
                    elif mtype == "stop":
                        await session.cancel_active_turn("client_stop")
                        break
                elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR):
                    break
        finally:
            session.closed = True
            mute_expiry_task = session._cancel_mute_expiry_task()
            session._text_queue = None
            session._text_worker_task = None
            for worker in text_workers:
                worker.cancel()
            try:
                hub.bb.clear_pending_identity_bind(session_id=session.session_id, principal_id=session.principal_id)
            except Exception:
                pass
            try:
                try:
                    await session._retire_follow()
                except Exception as exc:
                    log(f"SESSION_FOLLOW_RETIRE_ERR: {redact_secrets(exc)}")
                finally:
                    engine.active_sessions.discard(session)
                    hub.unregister_session(session)
                await session.stop_background_loops()
                if session.current_turn is not None:
                    session.current_turn.cancel_event.set()
                old_q, session.active_turn_queue = session.active_turn_queue, None
                if old_q is not None:
                    old_q.put_nowait({"type": "_turn_cancelled"})
                if session.pending_task and not session.pending_task.done():
                    session.pending_task.cancel()
                for tk in list(session._pending_tasks):
                    if not tk.done():
                        tk.cancel()
                wait_tasks = list({
                    *session._turn_tasks, *session._cancel_tasks, *session._vision_tasks,
                    *session._bg_tasks, *session._pending_tasks, *text_workers,
                })
                if mute_expiry_task is not None:
                    wait_tasks.append(mute_expiry_task)
                if session.pending_task and session.pending_task not in wait_tasks:
                    wait_tasks.append(session.pending_task)
                if wait_tasks:
                    try:
                        await asyncio.wait_for(asyncio.gather(*wait_tasks, return_exceptions=True), timeout=3.0)
                    except asyncio.TimeoutError:
                        for tk in wait_tasks:
                            if not tk.done():
                                tk.cancel()
                        await asyncio.gather(*wait_tasks, return_exceptions=True)
            finally:
                await session.close_upstream()
            engine.active_sessions.discard(session)
            log(f"WS embodied 5-state session disconnected (sid={session.session_id})")
        return ws

    async def api_persons(req: web.Request) -> web.Response:
        loop = asyncio.get_running_loop()
        c_role = str(req.get("auth_role") or "user")
        c_pid = str(req.get("principal_id") or "").strip()

        def list_visible_persons() -> list[dict[str, Any]]:
            if c_role != "admin" and not c_pid:
                return []
            persons = hub.wg.list_persons()
            if c_role == "admin":
                return persons
            return [person for person in persons if c_pid in (person.get("person_id"), person.get("owner_principal_id"))]

        persons, reset_gen, _, _ = await loop.run_in_executor(
            engine.cpu_exec, hub.capture_coherent_generations_and_read, list_visible_persons,
        )
        return web.json_response({
            "ok": True, "persons": persons, "instance_id": hub.instance_id, "reset_generation": reset_gen,
        })

    async def api_forget_person(req: web.Request) -> web.Response:
        key = req.match_info.get("key", "").strip()
        loop = asyncio.get_running_loop()
        auth_check = request_auth_check(req)
        require_runtime_authority(auth_check)
        mem_rgen_del = hub.wg.get_reset_epoch_generation_fast()
        ok_del = await loop.run_in_executor(
            engine.cpu_exec, lambda: hub.wg.forget_person(
                key, expected_mem_reset_gen=mem_rgen_del,
                authorization_check=lambda: require_runtime_authority(auth_check),
            ),
        ) if key else False
        if not ok_del and not auth_check():
            raise RequestAuthorizationExpired
        if ok_del:
            mark_operation_receipt(req, committed=True)
            if not auth_check():
                return authorization_expired_response(req)
        persons = await loop.run_in_executor(engine.cpu_exec, hub.wg.list_persons)
        return web.json_response({"ok": ok_del, "key": key, "persons": persons})

    def person_name_conflict_response(result: dict[str, Any]) -> web.Response:
        return web.json_response(
            {"ok": False, "code": "person_name_conflict", "error": result["error"], "name_collision": True},
            status=409,
        )

    async def api_register_person(req: web.Request) -> web.Response:
        body, err_resp = await _parse_json_dict(req)
        if err_resp is not None:
            return err_resp
        assert body is not None
        name = str(body.get("name") or "").strip()
        side_hint = str(body.get("side_hint") or "").strip()
        image_b64 = str(body.get("image_b64") or "").strip()
        if not name:
            return web.json_response({"ok": False, "error": "姓名不能为空"}, status=400)
        if "," in image_b64:
            image_b64 = image_b64.split(",", 1)[1]
        loop = asyncio.get_running_loop()
        auth_check = request_auth_check(req)
        require_runtime_authority(auth_check)

        # Path 1: Explicit JPEG frame uploaded from Web UI camera snapshot
        if image_b64:
            if side_hint and side_hint not in ("左", "中", "右"):
                return web.json_response({"ok": False, "error": "请选择画面的左侧、中间或右侧"}, status=400)
            mem_rgen_jpg = hub.wg.get_reset_epoch_generation_fast() if hasattr(hub.wg, "get_reset_epoch_generation_fast") else None
            forget_gen_jpg = hub.wg.get_person_forget_state()[0]
            try:
                raw_jpeg = base64.b64decode(image_b64)
                obs = await loop.run_in_executor(
                    engine.vision_exec, lambda: engine.vision.analyze_jpeg(raw_jpeg, force_reid=True)
                )
            except Exception as exc:
                return web.json_response({"ok": False, "error": f"图像解析失败: {exc}"}, status=400)
            if not has_complete_face_detections(obs):
                return web.json_response({"ok": False, "error": "画面中人脸过多，请缩小取景范围后重试"}, status=400)
            faces = obs.get("faces") or []
            if not faces:
                return web.json_response({"ok": False, "error": "画面中未检测到人脸，请正对摄像头后重试"}, status=400)
            if side_hint:
                img_w = int(obs.get("img_w") or 640)
                matches = [
                    face for face in faces if side_hint in _describe_frame_side(face["bbox"], img_w)
                ]
                if not matches:
                    return web.json_response({"ok": False, "error": "指定位置未检测到人脸，请重新取景"}, status=400)
                if len(matches) > 1:
                    return web.json_response({"ok": False, "error": "指定位置检测到多张人脸，请重新取景"}, status=400)
                target_f = matches[0]
            else:
                candidates = [face for face in faces if face.get("embedding")] or faces
                target_f = max(
                    candidates,
                    key=lambda face: (float(face.get("area") or 0.0), -(face["bbox"][0] + face["bbox"][2])),
                )
            emb = target_f.get("embedding")
            if not emb:
                return web.json_response(
                    {"ok": False, "error": f"人脸过小或偏转过大（face_px={target_f.get('face_px')}, yaw={target_f.get('yaw_deg')}°），请靠近并正视摄像头注册"},
                    status=400,
                )
            saved = await loop.run_in_executor(
                engine.cpu_exec,
                lambda: hub.wg.upsert_person(
                    display_name=name,
                    embedding=emb,
                    expected_mem_reset_gen=mem_rgen_jpg,
                    expected_person_forget_gen=forget_gen_jpg,
                    authorization_check=lambda: require_runtime_authority(auth_check),
                ),
            )
            if isinstance(saved, dict) and saved.get("aborted") == "authentication_expired":
                raise RequestAuthorizationExpired
            if saved and saved.get("name_collision"):
                return person_name_conflict_response(saved)
            if not saved or (isinstance(saved, dict) and (saved.get("aborted") or not saved.get("person_id"))):
                return web.json_response(
                    {"ok": False, "error": str((saved or {}).get("aborted") or "stale_memory_reset_generation")},
                    status=409,
                )
            mark_operation_receipt(req, committed=True)
            for sess in list(engine.active_sessions):
                try:
                    await loop.run_in_executor(engine.cpu_exec, sess.visual_tracker.refresh_person_cache)
                except Exception:
                    pass
            if not auth_check():
                return authorization_expired_response(req)
            persons = await loop.run_in_executor(engine.cpu_exec, hub.wg.list_persons)
            return web.json_response({
                "ok": True,
                "person": saved,
                "face_px": target_f.get("face_px"),
                "yaw_deg": target_f.get("yaw_deg"),
                "n_faces_detected": len(faces),
                "persons": persons,
            })

        # Path 2: Require explicit opt-in use_live_view=True and session_id to avoid cross-session silent binding
        use_live_view = body.get("use_live_view") is True
        target_sid = str(body.get("session_id") or "").strip()
        if (not use_live_view) or (not target_sid):
            return web.json_response({"ok": False, "error": "请重新抓拍照片，或显式指定 session_id 与 use_live_view=true 后再注册"}, status=400)
        c_role = str(req.get("auth_role") or "user")
        c_pid = str(req.get("principal_id") or "")
        target_sess = next((s for s in list(engine.active_sessions) if getattr(s, "session_id", "") == target_sid), None)
        if target_sess is None:
            return web.json_response({"ok": False, "error": "指定的会话不存在或已断开"}, status=400)
        if c_role != "admin" and getattr(target_sess, "principal_id", "") != c_pid:
            return web.json_response({"ok": False, "error": "forbidden_session_target"}, status=403)
        mem_rgen_reg = hub.wg.get_reset_epoch_generation_fast() if hasattr(hub.wg, "get_reset_epoch_generation_fast") else None
        sess_gen_reg = int(getattr(target_sess, "session_reset_gen", 0))
        forget_gen_reg = target_sess._person_forget_state()[0]
        live_fence = target_sess._biometric_write_fence(sess_gen_reg, forget_gen_reg)

        def admit_live_write() -> Optional[Callable[[], None]]:
            require_runtime_authority(auth_check)
            return live_fence()

        res = await loop.run_in_executor(
            engine.cpu_exec,
            lambda: target_sess.visual_tracker.bind_person_from_live_view(
                name,
                side_hint=side_hint,
                caller_role=c_role,
                caller_principal_id=c_pid,
                expected_mem_reset_gen=mem_rgen_reg,
                max_stale_s=3.0,
                expected_session_gen=sess_gen_reg,
                session_gen_getter=lambda: (None if getattr(target_sess, "closed", False) else getattr(target_sess, "session_reset_gen", None)),
                session_write_fence=admit_live_write,
            ),
        )
        if not res.get("ok") and not auth_check():
            raise RequestAuthorizationExpired
        if res.get("stale_session"):
            return web.json_response({"ok": False, "error": str(res.get("error") or "session_reset_during_bind")}, status=409)
        if res.get("name_collision"):
            return person_name_conflict_response(res)
        if res.get("ok"):
            mark_operation_receipt(req, committed=True)
            if not auth_check():
                return authorization_expired_response(req)
            persons = await loop.run_in_executor(engine.cpu_exec, hub.wg.list_persons)
            return web.json_response({
                "ok": True,
                "person": res.get("person"),
                "bound_side": res.get("bound_side"),
                "persons": persons,
            })
        return web.json_response({"ok": False, "error": str(res.get("error") or "当前指定会话中未检测到清晰人脸")}, status=400)

    async def api_memory(req: web.Request) -> web.Response:
        loop = asyncio.get_running_loop()
        c_role = str(req.get("auth_role") or "user")
        c_pid = str(req.get("principal_id") or "")
        snap = await loop.run_in_executor(
            engine.cpu_exec, lambda: hub.memory_state_snapshot(role=c_role, principal_id=c_pid)
        )
        return web.json_response(snap)

    async def api_memory_event(req: web.Request) -> web.Response:
        body, err_resp = await _parse_json_dict(req)
        if err_resp is not None:
            return err_resp
        assert body is not None
        ev_type = str(body.get("event_type") or "context_event")
        raw_pl = body.get("payload") if isinstance(body.get("payload"), dict) else {}
        payload = dict(raw_pl)
        c_role_ev = str(req.get("auth_role") or "user").strip().lower()
        c_pid_ev = str(req.get("principal_id") or "").strip()
        if c_role_ev != "admin":
            payload["caller_role"] = c_role_ev
            payload["caller_principal_id"] = c_pid_ev
        else:
            payload.setdefault("caller_role", c_role_ev)
            payload.setdefault("caller_principal_id", c_pid_ev)
        loop = asyncio.get_running_loop()
        mem_rgen_api = hub.wg.get_reset_epoch_generation_fast() if hasattr(hub.wg, "get_reset_epoch_generation_fast") else None
        auth_check = request_auth_check(req)

        def require_inbox_authority() -> bool:
            if not auth_check():
                raise RequestAuthorizationExpired
            _require_runtime_ready()
            return True

        def enqueue_authorized_event() -> tuple[int, int]:
            require_inbox_authority()
            event_id = hub.enqueue_memory_event(
                ev_type,
                payload,
                expected_mem_reset_gen=mem_rgen_api,
                authorization_check=require_inbox_authority,
            )
            return event_id, hub.wg.count_pending_inbox()

        try:
            ev_id, pend = await loop.run_in_executor(engine.cpu_exec, enqueue_authorized_event)
        except MemoryInboxAdmissionError as exc:
            status = 413 if exc.reason == "memory_event_too_large" else 429
            return web.json_response({"ok": False, "error": exc.reason, "event_id": 0}, status=status)
        if int(ev_id or 0) <= 0:
            return web.json_response(
                {"ok": False, "error": "stale_memory_reset_generation", "event_id": 0, "pending_inbox": pend},
                status=409,
            )
        mark_operation_receipt(req, committed=True)
        return web.json_response({"ok": True, "event_id": ev_id, "pending_inbox": pend})

    async def api_proactive_pulse(req: web.Request) -> web.Response:
        body, err_resp = await _parse_json_dict(req)
        if err_resp is not None:
            return err_resp
        assert body is not None
        c_role_pp = str(req.get("auth_role") or "user").strip().lower()
        c_pid_pp = str(req.get("principal_id") or "").strip()
        req_sid_pp = str(body.get("session_id") or "").strip()
        eff_owner_pp = str(body.get("owner_principal_id") or "") if c_role_pp == "admin" else c_pid_pp
        _require_runtime_ready()
        pulse_reset_gen = hub.bb.get_reset_generation_fast()
        pulse_session_gen = None
        if req_sid_pp:
            ts_pp = hub.get_session_by_id(req_sid_pp)
            if ts_pp is None:
                return web.json_response({"ok": False, "error": "session_not_found"}, status=404)
            if c_role_pp != "admin" and getattr(ts_pp, "principal_id", "") != c_pid_pp:
                return web.json_response({"ok": False, "error": "forbidden_session_mismatch"}, status=403)
            if ts_pp._reset_in_progress:
                return web.json_response({"ok": False, "error": "session_reset_before_pulse"}, status=409)
            pulse_session_gen = ts_pp.session_reset_gen
            eff_owner_pp = str(getattr(ts_pp, "principal_id", "") or eff_owner_pp)
        pulse = WakeupPulse(
            source=str(body.get("source") or "context_event"),
            summary=str(body.get("summary") or ""),
            image_b64=str(body.get("image_b64") or ""),
            extra=body.get("extra") if isinstance(body.get("extra"), dict) else {},
        )
        present = body.get("present_persons") if isinstance(body.get("present_persons"), list) else None
        in_speech = body["in_speech"] if "in_speech" in body else None
        is_ai_speaking = body["is_ai_speaking"] if "is_ai_speaking" in body else None
        mutual_chat = body["mutual_chat"] if "mutual_chat" in body else None
        auth_check = request_auth_check(req)
        res = await asyncio.get_running_loop().run_in_executor(
            engine.proactive_exec,
            authorize_operation, req,
            lambda: hub.async_proactive.trigger_pulse_sync(
                pulse,
                present_persons=present,
                speaker_person_id=(str(body.get("speaker_person_id") or "") if c_role_pp == "admin" else ""),
                owner_principal_id=eff_owner_pp,
                session_id=req_sid_pp,
                in_speech=in_speech,
                is_ai_speaking=is_ai_speaking,
                mutual_chat=mutual_chat,
                expected_reset_gen=pulse_reset_gen,
                expected_session_reset_gen=pulse_session_gen,
                authorization_check=auth_check,
                runtime_is_current=lambda: not _runtime_unavailable(hub),
            ),
        )
        result = res.get("result") or {}
        if result.get("action") == "DROPPED_AUTHORIZATION":
            raise RequestAuthorizationExpired
        if result.get("action") == "DROPPED_RESET":
            _require_runtime_ready()
            return web.json_response({**res, "ok": False, "error": result.get("reason")}, status=409)
        if result.get("action") in ("NOTE_ONLY", "SPOKEN", "EXECUTED", "DEFERRED"):
            mark_operation_receipt(req)
        return web.json_response({"ok": True, **res})

    revocation_task: asyncio.Task | None = None

    async def _refresh_cookie_revocations() -> None:
        while True:
            await asyncio.to_thread(hub.auth.is_revocation_store_healthy)
            with hub._sessions_lock:
                sessions = tuple(hub._sessions)
            for session in sessions:
                if isinstance(session, EmbodiedDuplexSession) and session.auth_jti and not session.is_auth_valid():
                    session._schedule_auth_close("auth_expired_or_revoked")
            await asyncio.sleep(hub.auth.REVOCATION_REFRESH_INTERVAL_S)

    async def _on_startup(_app: web.Application) -> None:
        nonlocal revocation_task
        hub.async_proactive.start()
        if hub.auth._rev_db_enabled:
            revocation_task = asyncio.create_task(_refresh_cookie_revocations())

    async def _on_shutdown(_app: web.Application) -> None:
        hub._runtime_stopping = True
        sockets = [
            sess.ws for sess in getattr(engine, "active_sessions", ())
            if isinstance(sess, EmbodiedDuplexSession) and not sess.closed and not sess.ws.closed
        ]

        async def quiesce_after_reset() -> None:
            quiesce = getattr(hub, "quiesce_runtime", None)
            if quiesce is not None:
                async with reset_lock:
                    await asyncio.to_thread(quiesce)

        await asyncio.gather(
            quiesce_after_reset(),
            *(_close_unready_ws(ws, "server_shutting_down") for ws in sockets),
            return_exceptions=True,
        )

    async def _on_cleanup(_app: web.Application) -> None:
        if reset_operations:
            await asyncio.gather(*reset_operations, return_exceptions=True)
        if revocation_task is not None:
            revocation_task.cancel()
            await asyncio.gather(revocation_task, return_exceptions=True)
        await asyncio.to_thread(hub.shutdown, engine=engine)

    app.on_startup.append(_on_startup)
    app.on_shutdown.append(_on_shutdown)
    app.on_cleanup.append(_on_cleanup)
    async def favicon(_req: web.Request) -> web.Response:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
            '<rect width="64" height="64" rx="16" fill="#0f766e"/>'
            '<circle cx="24" cy="28" r="5" fill="#ffffff"/>'
            '<circle cx="40" cy="28" r="5" fill="#ffffff"/>'
            '<path d="M22 42 Q32 50 42 42" stroke="#ffffff" stroke-width="4" fill="none" stroke-linecap="round"/>'
            '</svg>'
        )
        return web.Response(text=svg, content_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})

    app.router.add_get("/", index)
    app.router.add_get("/favicon.ico", favicon)
    app.router.add_get("/assets/{name}", asset)
    app.router.add_get("/health", health)
    app.router.add_get("/api/auth/me", api_auth_me)
    app.router.add_post("/api/auth/login", api_auth_login)
    app.router.add_post("/api/auth/logout", api_auth_logout)
    app.router.add_get("/api/state", api_state)
    app.router.add_get("/api/persons", api_persons)
    app.router.add_post("/api/persons/register", api_register_person)
    app.router.add_delete("/api/persons/{key}", api_forget_person)
    app.router.add_get("/api/memory", api_memory)
    app.router.add_post("/api/memory/event", api_memory_event)
    app.router.add_post("/api/proactive/pulse", api_proactive_pulse)
    app.router.add_post("/api/hw/inject", api_hw_inject)
    app.router.add_post("/api/hw/patch", api_hw_patch)
    app.router.add_post("/api/utterance", api_utterance)
    app.router.add_post("/api/reset", api_reset)
    app.router.add_post("/api/reset/full", api_reset_full)
    app.router.add_post("/classify_debug", classify_debug)
    app.router.add_get("/ws", ws_handler)
    return app


def main() -> None:
    engine = Embodied5StateEngine()
    hub = EmbodiedRuntimeHub()
    app = create_embodied_app(engine, hub)
    log(f"Starting smart-duplex-embodied 5-State server on http://{HOST}:{PORT}")
    web.run_app(app, host=HOST, port=PORT, access_log=None)


if __name__ == "__main__":
    main()
