#!/usr/bin/env python3
"""Open Smart Duplex Vision dialog with visual cues and Qwen3.8-Omni."""
from __future__ import annotations

import asyncio
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable

# STRICT GPU ISOLATION: GPU 1 ONLY. Never touch GPU 0.
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from aiohttp import ClientSession, ClientTimeout, WSMsgType, web
from funasr import AutoModel as FunASRAutoModel
import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from reject_gate_vision_schema import (
    GATE_LABELS,
    GATE_SYSTEM_PROMPT,
    QWEN_SYSTEM_PROMPT,
    SCHEMA_VERSION,
    compensate_aec_loudness,
    format_gate_vision_user_prompt,
    strip_all_punct,
    trim_user_prompt_to_budget,
    valid_indices_for_prompt,
)
from vision_perception import SessionVisualTracker, VisionPerceptionEngine

_LOCAL_ASSETS = Path(__file__).resolve().parent.parent / "assets"
ROOT = Path(os.environ.get("VOICE_LAB_ROOT", str(_LOCAL_ASSETS if _LOCAL_ASSETS.exists() else Path("/data0/rundong/voice-lab"))))
MODEL_ROOT = Path(os.environ.get("SMART_DUPLEX_MODEL_ROOT", str(_LOCAL_ASSETS / "models" if (_LOCAL_ASSETS / "models").exists() else ROOT / "models/smart-duplex")))
VISION_ROOT = Path(os.environ.get("SMART_DUPLEX_VISION_ROOT", str(ROOT / "smart_duplex_vision")))
VISION_ONNX_DIR = Path(os.environ.get("SMART_DUPLEX_VISION_ONNX_DIR", str(_LOCAL_ASSETS / "models/vision_onnx" if (_LOCAL_ASSETS / "models/vision_onnx").exists() else VISION_ROOT / "vision_onnx")))
GATE_MODEL_DIR = Path(
    os.environ.get("SMART_DUPLEX_VISION_GATE_DIR", str(VISION_ROOT / "models/Qwen2.5-1.5B-Reject-Vision-v2-Open"))
)
USE_LOUDNESS_IN_PROMPT = os.environ.get("SMART_DUPLEX_LOUDNESS_IN_PROMPT", "1").strip().lower() not in ("0", "false", "no")

QWEN_CONFIG_PATH = Path(
    os.environ.get("QWEN_REALTIME_CONFIG", str(ROOT / "configs/qwen-robot-realtime.json"))
)
DEFAULT_QWEN_MODEL = "qwen3.8-omni-flash-realtime"
DEFAULT_QWEN_VOICE = "Tina"
PLAYOUT_MAX_LEAD_S = 1.8
AUDIO_SLICE_BYTES = 9600  # 200 ms @ 24 kHz PCM16 mono
QWEN_RESPONSE_MAX_BYTES = 8 * 1024 * 1024
QWEN_RESPONSE_MAX_EVENTS = 8192
QWEN_RESPONSE_DEADLINE_S = 120.0
QWEN_RESPONSE_IDLE_S = 20.0
QWEN_SEND_TIMEOUT_S = 5.0
QWEN_CANCEL_GRACE_S = 3.0
HOST = os.environ.get("SMART_DUPLEX_VISION_HOST", "127.0.0.1")
PORT = int(os.environ.get("SMART_DUPLEX_VISION_PORT", "18016"))

IN_RATE = 16000
FRAME_SAMPLES = 320  # 20 ms
FRAME_BYTES = FRAME_SAMPLES * 2
PVAD_CHUNK = 160     # 10 ms
OUT_RATE = 24000

# Layer 1 speech and audio-level thresholds
VAD_ON_PROB = 0.45
VAD_OFF_PROB = 0.28
VAD_START_FRAMES = 5       # 100 ms active speech to enter burst
PRE_ROLL_FRAMES = 10       # 200 ms pre-roll
MAX_SPEECH_MS = 14000
ABS_FAR_FIELD_DBFS = -31.5
MIN_VALID_RMS_DBFS = -45.0

# Layer 2 & 4-state streaming thresholds
EOU_HIGH_PROB = 0.55
SILENCE_FAST_MS = 380
SILENCE_WAIT_MS = 820
BARGE_SHORT_END_MS = 240
PROBE_STEPS_MS = (720, 1320, 2000)
SILENCE_RESET_REJECT_MS = 780
BACKCHANNEL_MAX_DUR_S = 0.90

PREFIX_R_CONF_STEP0 = 0.93
PREFIX_R_CONF_LATER = 0.85

BACKCHANNEL_SET = {
    "嗯", "嗯嗯", "哦", "哦哦", "好", "好的", "行", "行吧", "好吧", "对", "对对",
    "是", "是的", "明白", "了解了", "收到", "哈哈", "呵呵", "啊", "唔", "额",
    "好嘞", "嗯对", "嗯好", "不错不错", "原来如此", "这样啊",
}

EXPLICIT_BARGE_CUES = (
    "停一下", "停一停", "等一下", "先停一下", "先别说", "打断一下", "先等一下",
    "暂停一下", "不用说了", "别说了", "别念了", "打住", "换个话题",
    "闭嘴", "你闭嘴", "不要说话", "不要讲", "别说话", "别插话",
    "安静点", "安静一下", "别出声", "不要再说",
)

# Pure stop-playback commands (stop AI speaking silently without triggering a redundant Qwen reply)
PURE_STOP_RE = re.compile(
    r"^(?:理想同学|小智)?(?:好了|行了|可以了|先|你|请|麻烦|赶紧|快)?(?:你|先|快|赶紧)?(?:不要|别|不用|暂停|停)(?:再)?(?:说话|讲话|出声|搭话|插话|开口|讲|说|念|播|聊|介绍)?(?:了|啦|吧|一下|一停|下|点|一会儿)?$"
    r"|^(?:理想同学|小智)?(?:好了|行了|先|你|请|麻烦|赶紧|快)?(?:打住|闭嘴|安静|停下|停|暂停|先停一下|停一下|停一停|停停停)(?:点|一下|一会儿|吧|了|啦)?(?:别再?说话了|不要再?说话了|别再?说了|别再?讲了|不要再?说了|不要再?讲了|不用再?说了|别插话了?)?$"
    r"|^(?:理想同学|小智)?(?:好了|行了|先|你)?(?:别再?说话了|不要再?说话了|不用再?说话了|别再?说了|不要再?说了|不要再?讲了|别再?讲了|别念了|别插话了?|不要插话了?|不用再?说了|不用再?讲了|闭嘴吧?|安静点|安静一下)$"
)
SHORT_COMPLETE_CMD_RE = re.compile(
    r"^(?:理想同学|小智)?(?:请|麻烦|帮我|给我)?(?:开灯|关灯|打开灯光|关闭灯光|关掉灯光|打开投影|关闭投影|关掉投影|开投影|关投影|暂停|继续|停止|大点声|小点声|声音大点|声音小点|调大音量|调小音量|静音|取消静音|上一页|下一页)$"
    r"|^(?:理想同学|小智)?(?:请|麻烦|帮我|给我)?把(?:客厅|卧室|书房|房间|屋里)?(?:的)?(?:吸顶灯|台灯|灯光|灯|投影|投影仪)(?:打开|关闭|关掉|关了)$"
    r"|^(?:理想同学|小智)?(?:请|麻烦|帮我|给我)?(?:打开|关闭|关掉)(?:客厅|卧室|书房|房间|屋里)(?:的)?(?:吸顶灯|台灯|灯光|灯)$"
    r"|^(?:我)?(?:觉得|感觉)(?:这里|这儿|屋里|房间|客厅|卧室|书房)(?:有)?(?:一点|点|点儿|太|有点)(?:暗|黑)(?:了)?$"
)
GRAY_RETRY_MIN_PA = 0.20
GRAY_RETRY_WINDOW_S = 10.0
QWEN_REPLAY_MAX_AGE_S = 300.0

MUTE_SESSION_FORBID_RE = re.compile(
    r"(?:灯|空调|投影|电视|窗帘|音乐|音量|播放|自动|提醒|跟随|闹钟|电影|天气|视频|如果|要是|帮我|给我|打开|关闭|关掉)"
)
TEMP_VOICE_MUTE_TTL_S = 300.0
MUTE_SESSION_EXPLICIT_RE = re.compile(
    r"^(?:理想同学|小智)?(?:请|麻烦|帮我|先)?(?:进入|开启|打开|切到|切换成)?(?:静音模式|免打扰(?:模式)?|勿扰(?:模式)?|闭麦(?:模式)?)(?:吧|了)?$"
)
MUTE_SESSION_RE = re.compile(
    r"^(?:理想同学|小智)?(?:请|麻烦|帮我|先)?(?:进入|开启|打开|切到|切换成)?(?:静音模式|免打扰(?:模式)?|勿扰(?:模式)?|闭麦(?:模式)?)(?:吧|了)?$"
    r"|^(?:理想同学|小智)?(?:你|请|麻烦|先)?(?:从现在开始|现在开始|接下来|一会儿|待会儿|以后|一直|暂时|先)?(?:都)?(?:不要|别|不用)(?:再)?(?:说话|讲话|出声|搭话|插话|开口)(?:了|啦|吧)?$"
    r"|^(?:理想同学|小智)?(?:你|请|麻烦|先)?(?:从现在开始|现在开始|接下来|以后|一直)(?:都)?(?:不要|别|不用)(?:再)?(?:说了|讲了)(?:啦|吧)?$"
    r"|^(?:理想同学|小智)?(?:你|请|麻烦|先)?(?:保持沉默|保持安静|先安静一会儿|安静一会儿|先闭嘴|你?给我?闭嘴|闭嘴吧?|别理我们了?|不要理我们了?|不用理我们了?)$"
)
UNMUTE_SESSION_RE = re.compile(
    r"^(?:理想同学|小智)?(?:现在)?(?:你可以|可以|恢复|继续|允许你?)(?:说话|讲话|开口|回答|回应|聊天|互动|发声)(?:了|吧)?$"
    r"|^(?:理想同学|小智)?(?:请|麻烦|帮我)?(?:退出|关闭|取消|解除)(?:静音模式|免打扰(?:模式)?|勿扰(?:模式)?|闭麦(?:模式)?)(?:吧|了)?$"
    r"|^(?:理想同学|小智)?(?:请|麻烦|帮我)?(?:恢复|开启|打开)(?:语音对话|语音响应|自动对话|对话模式)(?:吧|了)?$"
)


def is_pure_stop_command(text: str) -> bool:
    clean = strip_all_punct(text)
    clean = re.sub(r"^(?:呃|额|嗯|哎|唉|诶|啊|哦)+", "", clean)
    if not clean or len(clean) > 18:
        return False
    return bool(PURE_STOP_RE.match(clean))


def is_short_complete_command(text: str) -> bool:
    clean = strip_all_punct(text)
    if not clean or len(clean) > 18:
        return False
    return bool(SHORT_COMPLETE_CMD_RE.match(clean))


def classify_mute_session_command(text: str, *, explicit_only: bool = False) -> str | None:
    """Return 'temporary' | 'persistent' | None for voice/text mute mode commands."""
    clean = strip_all_punct(text)
    clean = re.sub(r"^(?:呃|额|嗯|哎|唉|诶|啊|哦)+", "", clean)
    if not clean or len(clean) > 28:
        return None
    is_temp = bool(re.search(r"(?:先安静一会儿|安静一会儿|暂时|一会儿|待会儿)", clean))
    if MUTE_SESSION_EXPLICIT_RE.match(clean):
        return "temporary" if is_temp else "persistent"
    if explicit_only or MUTE_SESSION_FORBID_RE.search(clean):
        return None
    if MUTE_SESSION_RE.match(clean):
        return "temporary" if is_temp else "persistent"
    return None


def is_mute_session_command(text: str) -> bool:
    return classify_mute_session_command(text) is not None


_BYSTANDER_BARGE_OPENERS_RE = re.compile(
    r"^(?:我们|大家|他们|你们|刚才|刚刚|昨天|明天|然后|所以|因为|不过|其实|有人|别人)"
)
_EXPLICIT_BARGE_ANCHOR_RE = re.compile(
    r"^(?:理想同学|小智)?(?:好了|行了|先|你|请|麻烦|喂)?(?:" + "|".join(re.escape(c) for c in EXPLICIT_BARGE_CUES) + r")"
)


def is_explicit_barge_prefix(text: str) -> bool:
    """Match genuine user barge-in cues without firing on narrative substrings like '我们等一下还要开会'."""
    clean = strip_all_punct(text)
    clean = re.sub(r"^(?:呃|额|嗯|哎|唉|诶|啊|哦)+", "", clean)
    if not clean or len(clean) > 20:
        return False
    if _BYSTANDER_BARGE_OPENERS_RE.match(clean):
        return False
    return bool(_EXPLICIT_BARGE_ANCHOR_RE.match(clean))


def is_unmute_session_command(text: str) -> bool:
    clean = strip_all_punct(text)
    clean = re.sub(r"^(?:呃|额|嗯|哎|唉|诶|啊|哦)+", "", clean)
    if not clean or len(clean) > 24:
        return False
    return bool(UNMUTE_SESSION_RE.match(clean))


def is_similar_retry(prev_norm: str, cur_norm: str) -> bool:
    if not prev_norm or not cur_norm:
        return False
    if prev_norm == cur_norm:
        return True
    if len(prev_norm) < 3 or len(cur_norm) < 3:
        return False
    from collections import Counter as _Ctr
    c1, c2 = _Ctr(prev_norm), _Ctr(cur_norm)
    inter = sum((c1 & c2).values())
    dice = (2.0 * inter) / (len(prev_norm) + len(cur_norm))
    return dice >= 0.75

# GATE_SYSTEM_PROMPT & QWEN_SYSTEM_PROMPT imported from shared reject_gate_vision_schema.py

def redact_secrets(text: Any) -> str:
    return re.sub(r"sk-[\w.\-]+", "[redacted]", str(text or ""))


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {redact_secrets(msg)}", flush=True)


def clean_sensevoice_text(raw: str) -> tuple[str, list[str]]:
    tags = re.findall(r"<\|([^|]+)\|>", raw or "")
    text = re.sub(r"<\|[^|]+\|>", "", raw or "").strip()
    return text, tags


def normalize_for_backchannel(text: str) -> str:
    return re.sub(r"[\s，。！？、,.!?~～]+", "", text or "")


def compute_acoustic_features(pcm_f32: np.ndarray) -> dict[str, float]:
    if len(pcm_f32) == 0:
        return {"rms_dbfs": -90.0, "active_rms_dbfs": -90.0, "hf_ratio": 0.0, "peak": 0.0}
    frame_len = 320
    n_frames = len(pcm_f32) // frame_len
    if n_frames >= 3:
        frames = pcm_f32[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        top_k = max(1, int(math.ceil(n_frames * 0.65)))
        active_rms = float(np.sqrt(np.mean(np.sort(frame_rms)[-top_k:] ** 2)))
    else:
        active_rms = float(np.sqrt(np.mean(pcm_f32 * pcm_f32) + 1e-12))
    overall_rms = float(np.sqrt(np.mean(pcm_f32 * pcm_f32) + 1e-12))

    n_fft = min(len(pcm_f32), IN_RATE * 2)
    seg = pcm_f32[:n_fft]
    win = np.hanning(len(seg)).astype(np.float32)
    spec = np.abs(np.fft.rfft(seg * win)) ** 2
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / IN_RATE)
    total_band = float(np.sum(spec[(freqs >= 80.0) & (freqs <= 7800.0)])) + 1e-12
    hf_band = float(np.sum(spec[(freqs >= 2100.0) & (freqs <= 7800.0)]))
    return {
        "rms_dbfs": round(20.0 * math.log10(max(overall_rms, 1e-9)), 2),
        "active_rms_dbfs": round(20.0 * math.log10(max(active_rms, 1e-9)), 2),
        "hf_ratio": round(hf_band / total_band, 5),
        "peak": round(float(np.max(np.abs(pcm_f32))), 4),
    }


def prepare_qwen_pcm16(pcm_f32: np.ndarray) -> bytes:
    """Trim outer dead air, normalize active RMS, and pad tail for Qwen Realtime."""
    arr = np.asarray(pcm_f32, dtype=np.float32)
    if len(arr) > 0:
        idx = np.where(np.abs(arr) > 0.003)[0]
        if len(idx) > 0:
            pad = int(0.08 * IN_RATE)
            arr = arr[max(0, int(idx[0]) - pad) : min(len(arr), int(idx[-1]) + 1 + pad)]
        rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
        target_amp = 10.0 ** (-19.0 / 20.0)
        gain = max(0.85, min(4.5, target_amp / max(rms, 1e-9)))
        arr = np.clip(arr * gain, -0.92, 0.92).astype(np.float32)
    pcm = np.round(arr * 32767.0).astype("<i2").tobytes()
    tail = b"\x00\x00" * int(0.14 * IN_RATE)
    out = pcm + tail
    min_bytes = int(0.26 * IN_RATE) * 2
    if len(out) < min_bytes:
        out += b"\x00" * (min_bytes - len(out))
    return out


class ModelEngine:
    """Thread-safe GPU/CPU Gatekeeper engine (1.5B Vision only) + CPU ONNX Vision + Qwen3.8-Omni."""

    def __init__(self) -> None:
        assert torch.cuda.is_available(), "CUDA must be available on GPU 1"
        assert torch.cuda.device_count() == 1, f"Expected 1 masked GPU, got {torch.cuda.device_count()}"
        gpu_name = torch.cuda.get_device_name(0)
        assert "SXM4" in gpu_name, f"Wrong GPU visible: {gpu_name}"
        torch.cuda.set_per_process_memory_fraction(0.24, 0)
        log(f"Initializing Vision ModelEngine on GPU 1: {gpu_name}")
        sys.setswitchinterval(0.0005)

        self.gate_lock = threading.Lock()
        self.sv_lock = threading.Lock()
        self.gate_stream = torch.cuda.Stream(priority=-1)
        self.sv_stream = torch.cuda.Stream(priority=-1)

        self.td_lock = threading.Lock()
        self.fast_gpu_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vis-gpu")
        self.cpu_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vis-cpu")
        self.vision_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vis-onnx")

        pvad_dir = MODEL_ROOT / "FireRedChat-pvad"
        self.pvad_model_path = str(pvad_dir / "pvad.onnx")
        td_dir = MODEL_ROOT / "FireRedChat-turn-detector"
        self.td_tok = AutoTokenizer.from_pretrained(
            str(td_dir / "tokenizer"), local_files_only=True, truncation_side="left"
        )
        self.td_sess = ort.InferenceSession(
            str(td_dir / "chinese_best_model_q8.onnx"),
            providers=["CPUExecutionProvider"],
        )

        log("Loading CPU ONNX VisionPerceptionEngine...")
        self.vision = VisionPerceptionEngine(VISION_ONNX_DIR, det_input_size=320, num_threads=2)

        log("Loading SenseVoiceSmall on CUDA...")
        self.sv_model = FunASRAutoModel(
            model=str(MODEL_ROOT / "SenseVoiceSmall"),
            disable_update=True,
            disable_pbar=True,
            disable_log=True,
            device="cuda:0",
        )

        log(f"Loading Vision Open v2 Gate model ({SCHEMA_VERSION}) from {GATE_MODEL_DIR}...")
        assert GATE_MODEL_DIR.exists(), f"Missing Vision 1.5B Gate model dir: {GATE_MODEL_DIR}"
        self.gate_tok = AutoTokenizer.from_pretrained(str(GATE_MODEL_DIR), local_files_only=True)
        self.gate_model = AutoModelForCausalLM.from_pretrained(
            str(GATE_MODEL_DIR),
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="cuda:0",
        ).eval()
        self.gate_ids = [self.gate_tok.encode(ch, add_special_tokens=False)[0] for ch in GATE_LABELS]
        self.gate_id_tensor = torch.tensor(self.gate_ids, dtype=torch.long, device="cuda:0")

        self.gate_buckets = (640, 768)
        self.gate_pad_id = (
            self.gate_tok.pad_token_id
            if self.gate_tok.pad_token_id is not None
            else self.gate_tok.eos_token_id
        )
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
                        input_ids=s_ids,
                        attention_mask=s_mask4d,
                        position_ids=s_pos,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                self.gate_stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(g, stream=self.gate_stream):
                g_out = self.gate_model(
                    input_ids=s_ids,
                    attention_mask=s_mask4d,
                    position_ids=s_pos,
                    use_cache=False,
                    logits_to_keep=1,
                )
                g_logits4 = g_out.logits[0, -1, self.gate_id_tensor].float()
            self.gate_stream.synchronize()
            self._gate_graphs[b_len] = {
                "ids": s_ids,
                "pos": s_pos,
                "mask4d": s_mask4d,
                "causal_tri": c_tri,
                "graph": g,
                "logits4": g_logits4,
            }
        log(f"Captured bucketed static CUDA Graphs {self.gate_buckets} for Vision 1.5B Gate model.")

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
        assert self.qwen_api_key, f"Missing Qwen Realtime API key in {QWEN_CONFIG_PATH} or DASHSCOPE_API_KEY"
        self.qwen_system_prompt = QWEN_SYSTEM_PROMPT
        self.active_sessions: set[DuplexSession] = set()
        self._warmup()

    def _warmup(self) -> None:
        _ = self.predict_eou("测试一下")
        _ = self.transcribe_sv(np.zeros(IN_RATE // 2, dtype=np.float32))
        _ = self.classify_gate(
            text="你帮我看看这盒药怎么吃",
            ai_speaking=False,
            is_prefix=False,
            delta_t_s=None,
            eou_prob=0.95,
            loudness_dbfs=None,
            hf_ratio=0.04,
            dur_s=1.4,
            tags=["NEUTRAL", "Speech"],
            recent_history=[],
            cam_on=True,
            scene="无人遮挡",
            pose="未知",
            lip="未知",
        )
        free_gb = torch.cuda.mem_get_info(0)[0] / (1024**3)
        log(f"Vision ModelEngine ready (backend={self.qwen_model}, voice={self.qwen_voice}), GPU 1 free VRAM: {free_gb:.2f} GiB")

    def new_pvad_session(self) -> ort.InferenceSession:
        return ort.InferenceSession(self.pvad_model_path, providers=["CPUExecutionProvider"])

    def predict_eou(self, text: str) -> float:
        clean = strip_all_punct(text)
        if not clean:
            return 0.0
        with self.td_lock:
            enc = self.td_tok(
                clean,
                return_tensors="np",
                max_length=128,
                padding="max_length",
                truncation=True,
                add_special_tokens=False,
            )
            logits = self.td_sess.run(
                None,
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                },
            )[0]
        exps = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = exps / np.sum(exps, axis=-1, keepdims=True)
        return float(probs.flatten()[-1])

    def transcribe_sv(self, pcm_f32: np.ndarray) -> tuple[str, list[str]]:
        if len(pcm_f32) < 800:
            return "", []
        with self.sv_lock, torch.cuda.stream(self.sv_stream), torch.inference_mode():
            res = self.sv_model.generate(
                input=np.asarray(pcm_f32, dtype=np.float32),
                language="zh",
                use_itn=True,
                batch_size_s=60,
            )
            self.sv_stream.synchronize()
        raw = res[0].get("text", "") if res else ""
        return clean_sensevoice_text(raw)

    def classify_user_prompt(
        self,
        user_prompt: str,
        valid_idx: tuple[int, ...],
    ) -> tuple[str, dict[str, float], float]:
        t0 = time.perf_counter()
        _, ids_list, _ = trim_user_prompt_to_budget(
            self.gate_tok,
            user_prompt,
            max_prompt_tokens=760,
            system_prompt=GATE_SYSTEM_PROMPT,
        )
        seq_len = len(ids_list)
        bucket_len = next((b for b in self.gate_buckets if seq_len <= b), None)
        with self.gate_lock, torch.cuda.stream(self.gate_stream), torch.inference_mode():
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
                logits4 = entry["logits4"].clone()
            else:
                ids_gpu = torch.tensor([ids_list], dtype=torch.long, device="cuda:0")
                out = self.gate_model(input_ids=ids_gpu, use_cache=False, logits_to_keep=1)
                logits4 = out.logits[0, -1, self.gate_id_tensor].float()
            mask = torch.full_like(logits4, -1e9)
            for idx in valid_idx:
                mask[idx] = logits4[idx]
            probs_cpu = torch.softmax(mask, dim=0).cpu().tolist()
            self.gate_stream.synchronize()

        cls_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        scores = {
            lbl: (round(probs_cpu[i], 4) if i in valid_idx else 0.0)
            for i, lbl in enumerate(GATE_LABELS)
        }
        best = max((GATE_LABELS[i] for i in valid_idx), key=lambda k: scores[k])
        return best, scores, cls_ms

    def classify_gate(
        self,
        *,
        text: str,
        ai_speaking: bool,
        is_prefix: bool,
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
        user_prompt = format_gate_vision_user_prompt(
            text=text,
            ai_speaking=ai_speaking,
            is_prefix=is_prefix,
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
        if is_prefix and ai_speaking:
            valid_idx = (0, 1, 2, 3)
        elif ai_speaking:
            valid_idx = (0, 1, 3)
        else:
            valid_idx = (0, 3)
        return self.classify_user_prompt(user_prompt, valid_idx)


class QwenResponseLimitError(RuntimeError):
    """The provider's response exceeded a local resource limit."""


class QwenTurnStale(RuntimeError):
    """The turn lost permission to send its captured context."""


class QwenResponseQueue(asyncio.Queue[dict[str, Any]]):
    """Limit total upstream response data and signal overflow outside the queue."""

    def __init__(self) -> None:
        super().__init__()
        self.overflow = asyncio.get_running_loop().create_future()
        self._received_bytes = 0
        self._received_events = 0
        self._terminal_received = False

    def offer(self, event: dict[str, Any], wire_data: str, *, terminal: bool = False) -> bool:
        if self._terminal_received or self.overflow.done():
            return True
        size = len(wire_data) if wire_data.isascii() else len(wire_data.encode("utf-8"))
        if (
            self._received_bytes + size > QWEN_RESPONSE_MAX_BYTES
            or self._received_events >= QWEN_RESPONSE_MAX_EVENTS
        ):
            self.overflow.set_result(None)
            return False
        self._received_bytes += size
        self._received_events += 1
        self._terminal_received = terminal
        self.put_nowait(event)
        return True


@dataclasses.dataclass
class TurnPlayback:
    turn_id: int
    user_text: str = ""
    cancel_event: threading.Event = dataclasses.field(default_factory=threading.Event)
    task: asyncio.Task | None = None
    spoken_text: str = ""
    generating: bool = True
    last_sent_ack: int = 0
    reset_generation: int = 0
    session_reset_gen: int = 0
    allow_while_muted: bool = False
    speaker_snap: dict[str, Any] | None = None
    priority_tag: str = "P3"
    person_forget_gen: int | None = None
    upstream_input_conn_gen: int = 0
    camera_generation: int | None = None
    proposal_id: str = ""
    terminal_sent: bool = False


@dataclasses.dataclass(frozen=True)
class SpeechCaptureFences:
    mute_generation: int
    motion_stop_token: int | None
    proposal_id: str = ""


class DuplexSession:
    """Per-call state machine for speech detection, visual cues, and duplex dialog."""

    closed: bool = False
    session_reset_gen: int = 0
    _qwen_conn_gen: int = 0
    _qwen_active_conn_gen: int = 0
    _active_turn_conn_gen: int = 0
    _active_turn_attempt_id: int = 0
    _active_turn_response_id: str | None = None
    _qwen_context_dirty: bool = False
    _last_rolled_back_turn_id: int = 0
    _last_completed_turn_id: int = 0
    _last_cancelled_turn_id: int = 0
    _qwen_has_visual: bool | None = None
    current_turn: TurnPlayback | None = None
    pending_task: asyncio.Task | None = None
    active_turn_queue: asyncio.Queue[dict[str, Any]] | None = None
    last_gray_reject: tuple[float, str, float] | None = None
    playout_end_mono: float = 0.0
    last_turn_end_mono: float | None = None
    visual_tracker: Any = None
    _speech_capture_fences: SpeechCaptureFences | None = None

    def __init__(
        self,
        ws: web.WebSocketResponse,
        engine: ModelEngine,
        loop: asyncio.AbstractEventLoop,
        video_enabled: bool = False,
    ) -> None:
        self.ws = ws
        self.engine = engine
        self.loop = loop
        self.video_enabled = bool(video_enabled)
        self.closed = False

        self.pvad_sess = engine.new_pvad_session()
        self._reset_pvad_state()
        # The speech detector requires an embedding-shaped input; zeros leave it unconditioned.
        self.vad_no_speaker = np.zeros((1, 192), dtype=np.float32)

        self.pcm_leftover = bytearray()
        self.pre_roll: deque[np.ndarray] = deque(maxlen=PRE_ROLL_FRAMES)
        self.pre_roll_ts: deque[float] = deque(maxlen=PRE_ROLL_FRAMES)
        self._video_reid_seq: int = 0
        self.active_run_frames = 0
        self.in_speech = False
        self.barge_confirmed = False
        self.burst_started_during_ai = False
        self.rejected_until_silence = False
        self.burst_epoch = 0
        self.burst_voiced_seq = 0
        self.burst_start_mono = 0.0
        self.burst_pcm_start_mono = 0.0
        self.burst_last_voiced_mono = 0.0
        self.barge_start_mono = 0.0
        self.burst_delta_t_s: float | None = None
        self.speech_frames: list[np.ndarray] = []
        self.silence_ms = 0
        self.silence_since_reject_ms = 0
        self.eot_checked_once = False
        self.short_eot_checked = False
        self.probe_step_idx = 0
        self.pending_task: asyncio.Task | None = None
        self._pending_tasks: set[asyncio.Task] = set()
        self.session_reset_gen: int = 0

        self.visual_tracker = SessionVisualTracker(max_frames=24)
        self.last_gray_reject: tuple[float, str, float] | None = None
        self.history: list[dict[str, str]] = []
        self.turn_counter = 0
        self.ack_counter = 0
        self.last_played_ack = 0
        self.playout_end_mono = 0.0
        self.last_turn_end_mono: float | None = None
        self.current_turn: TurnPlayback | None = None
        self.ws_send_lock = asyncio.Lock()

        self.qwen_sess: ClientSession | None = None
        self.qwen_ws: Any = None
        self.qwen_rx_task: asyncio.Task | None = None
        self.qwen_send_lock = asyncio.Lock()
        self.qwen_turn_lock = asyncio.Lock()
        self._turn_switch_lock = asyncio.Lock()
        self._qwen_conn_lock = asyncio.Lock()
        self._qwen_conn_gen: int = 0
        self._qwen_active_conn_gen: int = 0
        self._active_turn_conn_gen: int = 0
        self._active_turn_attempt_id: int = 0
        self._qwen_attempt_seq: int = 0
        self._poisoned_conn_gens: set[int] = set()
        self._pcm_budget_tokens: float = 3.0
        self._pcm_budget_mono: float = time.monotonic()
        self._active_turn_response_id: str | None = None
        self._qwen_awaiting_created: bool = False
        self._retired_response_ids: set[str] = set()
        self._qwen_context_dirty: bool = False
        self.qwen_in_flight = False
        self.qwen_idle_event = asyncio.Event()
        self.qwen_idle_event.set()
        self.qwen_active_response_id: str | None = None
        self.qwen_cancel_requested = False
        self.qwen_cancel_sent = False
        self._qwen_has_visual: bool = self.video_enabled
        self.active_turn_queue: asyncio.Queue[dict[str, Any]] | None = None
        self.qwen_committed_history: list[dict[str, Any]] = []
        self._last_rolled_back_turn_id: int = 0
        self._last_completed_turn_id: int = 0
        self._last_cancelled_turn_id: int = 0
        self._cancel_tasks: set[asyncio.Task] = set()
        self._turn_tasks: set[asyncio.Task] = set()
        self._vision_tasks: set[asyncio.Task] = set()

    def schedule_video_frame(self, b64_jpeg: str, raw_jpeg: bytes) -> None:
        if (not self.video_enabled) or self.closed:
            return
        ts = time.monotonic()
        sess_gen = self.session_reset_gen
        tracker = self.visual_tracker
        get_tracker_gen = getattr(tracker, "get_generation", None)
        tracker_gen = get_tracker_gen() if get_tracker_gen is not None else None
        sem = getattr(self.engine, "_vision_sem", None)
        if sem is None:
            sem = asyncio.Semaphore(4)
            setattr(self.engine, "_vision_sem", sem)

        async def _proc() -> None:
            if sem.locked():
                return
            self._video_reid_seq += 1
            reid_seq_v = self._video_reid_seq
            def _analyze_seq():
                try:
                    return self.engine.vision.analyze_jpeg(raw_jpeg, session_frame_seq=reid_seq_v)
                except TypeError:
                    return self.engine.vision.analyze_jpeg(raw_jpeg)
            try:
                async with sem:
                    obs = await self.loop.run_in_executor(
                        self.engine.vision_exec, _analyze_seq
                    )
                if self.closed or self.session_reset_gen != sess_gen:
                    return
                if tracker_gen is None:
                    tracker.push_frame(ts, b64_jpeg, obs)
                else:
                    tracker.push_frame(ts, b64_jpeg, obs, expected_generation=tracker_gen)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log(f"Vision frame analyze notice: {exc}")

        if len(self._vision_tasks) < 3:
            tk = asyncio.create_task(_proc())
            self._vision_tasks.add(tk)
            tk.add_done_callback(self._vision_tasks.discard)

    async def _qwen_send_json(self, payload: dict[str, Any], *, turn: TurnPlayback | None = None) -> None:
        async with self.qwen_send_lock:
            ws_up = self.qwen_ws
            if ws_up is None or ws_up.closed:
                raise ConnectionError("Qwen upstream WebSocket is not connected")

            async def _send_current() -> None:
                if turn is not None:
                    if not await self._turn_output_allowed(turn):
                        raise QwenTurnStale("Qwen turn output is blocked")
                    self._check_qwen_turn_context(turn)
                if self.qwen_ws is not ws_up or ws_up.closed:
                    raise ConnectionError("Qwen upstream WebSocket changed before send")
                await ws_up.send_json(payload)

            await asyncio.wait_for(_send_current(), timeout=QWEN_SEND_TIMEOUT_S)

    async def _request_qwen_cancel(self, expected_conn_gen: int, expected_attempt_id: int) -> None:
        try:
            async with self.qwen_send_lock:
                ws_up = self.qwen_ws
                if (
                    self._qwen_active_conn_gen != expected_conn_gen
                    or self._active_turn_attempt_id != expected_attempt_id
                ):
                    return
                if (
                    self.qwen_in_flight
                    and self.qwen_cancel_requested
                    and not self.qwen_cancel_sent
                    and self.qwen_active_response_id is not None
                    and ws_up is not None
                    and not ws_up.closed
                ):
                    self.qwen_cancel_sent = True
                    await asyncio.wait_for(
                        ws_up.send_json({"type": "response.cancel"}), timeout=QWEN_SEND_TIMEOUT_S,
                    )
        except Exception as exc:
            log(f"Qwen cancel request notice: {exc}")

    def _abandon_qwen_attempt(self, conn_gen: int, attempt_id: int) -> None:
        if (
            self.closed or not self.qwen_in_flight or self.qwen_cancel_requested
            or conn_gen <= 0 or conn_gen != self._qwen_active_conn_gen
            or conn_gen != self._active_turn_conn_gen or attempt_id != self._active_turn_attempt_id
        ):
            return
        self.qwen_cancel_requested = True
        task = asyncio.create_task(self._finish_qwen_cancellation(conn_gen, attempt_id))
        self._cancel_tasks.add(task)
        task.add_done_callback(self._cancel_tasks.discard)

    async def _finish_qwen_cancellation(self, conn_gen: int, attempt_id: int) -> None:
        # A local turn can be done while the provider remains busy on a live socket.
        async def _cancel_and_wait() -> None:
            await self._request_qwen_cancel(conn_gen, attempt_id)
            await self.qwen_idle_event.wait()

        try:
            await asyncio.wait_for(_cancel_and_wait(), timeout=QWEN_CANCEL_GRACE_S)
        except asyncio.TimeoutError:
            async with self._qwen_conn_lock:
                if (
                    conn_gen == self._qwen_active_conn_gen and attempt_id == self._active_turn_attempt_id
                    and self.qwen_in_flight and self.qwen_cancel_requested
                ):
                    await self._close_upstream_locked(only_conn_gen=conn_gen, expected_attempt_id=attempt_id)

    def _current_gen_pair(self) -> tuple[int, int]:
        return 0, self.session_reset_gen

    def _is_turn_stale(self, turn: TurnPlayback) -> bool:
        return bool(
            self.closed
            or turn.cancel_event.is_set()
            or turn.session_reset_gen != self.session_reset_gen
        )

    def _is_turn_context_stale(self, turn: TurnPlayback) -> bool:
        return self._is_turn_stale(turn)

    def _append_history_entry(
        self,
        role: str,
        content: str,
        *,
        turn_id: int | None = None,
        ts_mono: float | None = None,
        proactive: bool = False,
    ) -> None:
        u = str(content or "").strip()
        if not u:
            return
        ts = time.monotonic() if ts_mono is None else float(ts_mono)
        item: dict[str, Any] = {"role": str(role), "content": u, "ts_mono": ts}
        if turn_id is not None:
            item["turn_id"] = int(turn_id)
        if proactive:
            item["proactive"] = True
        self.history.append(item)
        if len(self.history) > 40:
            self.history = self.history[-40:]

    def _append_qwen_committed(
        self,
        role: str,
        content: str,
        *,
        turn_id: int | None = None,
        ts_mono: float | None = None,
        proactive: bool = False,
    ) -> None:
        u = str(content or "").strip()
        if not u:
            return
        ts = time.monotonic() if ts_mono is None else float(ts_mono)
        item: dict[str, Any] = {"role": str(role), "content": u, "ts_mono": ts}
        if turn_id is not None:
            item["turn_id"] = int(turn_id)
        if proactive:
            item["proactive"] = True
        self.qwen_committed_history.append(item)
        if len(self.qwen_committed_history) > 24:
            self.qwen_committed_history = self.qwen_committed_history[-24:]

    def _select_qwen_replay_items(self, now_mono: float | None = None, max_items: int = 12) -> list[dict[str, Any]]:
        now_m = time.monotonic() if now_mono is None else float(now_mono)
        fresh: list[dict[str, Any]] = []
        for item in self.qwen_committed_history:
            if not isinstance(item, dict):
                continue
            ts_m = item.get("ts_mono")
            if ts_m is not None and (now_m - float(ts_m)) > QWEN_REPLAY_MAX_AGE_S:
                continue
            if not str(item.get("content") or "").strip():
                continue
            fresh.append(item)
        units: list[list[dict[str, Any]]] = []
        i = 0
        while i < len(fresh):
            cur = fresh[i]
            role = str(cur.get("role") or "user")
            if role == "user":
                if (i + 1) < len(fresh) and str(fresh[i + 1].get("role") or "") == "assistant":
                    u_tid = cur.get("turn_id")
                    a_tid = fresh[i + 1].get("turn_id")
                    if u_tid is None or a_tid is None or u_tid == a_tid:
                        units.append([cur, fresh[i + 1]])
                        i += 2
                        continue
                i += 1
            elif bool(cur.get("proactive")):
                units.append([cur])
                i += 1
            else:
                i += 1
        sel_rev: list[list[dict[str, Any]]] = []
        cnt = 0
        for unit in reversed(units):
            if cnt + len(unit) > max_items:
                break
            sel_rev.append(unit)
            cnt += len(unit)
        out: list[dict[str, Any]] = []
        for unit in reversed(sel_rev):
            out.extend(unit)
        return out

    def _queue_qwen_response(
        self,
        queue: asyncio.Queue[dict[str, Any]],
        event: dict[str, Any],
        wire_data: str,
        conn_gen: int,
        *,
        terminal: bool = False,
    ) -> None:
        if not isinstance(queue, QwenResponseQueue):
            queue.put_nowait(event)
        elif not queue.offer(event, wire_data, terminal=terminal):
            self._poisoned_conn_gens.add(conn_gen)

    async def _qwen_rx_loop(self, ws_up: Any, conn_gen: int | None = None) -> None:
        eff_gen = self._qwen_active_conn_gen if conn_gen is None else int(conn_gen)
        try:
            async for msg in ws_up:
                if self.closed or eff_gen != self._qwen_active_conn_gen:
                    break
                if msg.type == WSMsgType.TEXT:
                    try:
                        ev = json.loads(msg.data)
                    except Exception:
                        continue
                    if not isinstance(ev, dict):
                        continue
                    tp = ev.get("type", "")
                    ev_rid = ev.get("response_id") or ((ev.get("response") or {}).get("id") if isinstance(ev.get("response"), dict) else None)
                    if tp == "error":
                        if eff_gen != self._qwen_active_conn_gen:
                            continue
                        err = ev.get("error") or {}
                        code = err.get("code", "") if isinstance(err, dict) else ""
                        if code == "response_cancel_not_active":
                            awaiting_created = bool(getattr(self, "_qwen_awaiting_created", False))
                            if eff_gen == self._active_turn_conn_gen and self.qwen_cancel_requested and not awaiting_created:
                                self.qwen_in_flight = False
                                self.qwen_active_response_id = None
                                self._active_turn_response_id = None
                                self.qwen_cancel_requested = False
                                self.qwen_cancel_sent = False
                                self.qwen_idle_event.set()
                            continue
                        err_msg = redact_secrets(err.get("message", err) if isinstance(err, dict) else err)
                        q = self.active_turn_queue if eff_gen == self._active_turn_conn_gen else None
                        if eff_gen == self._active_turn_conn_gen:
                            self.qwen_in_flight = False
                            self._qwen_awaiting_created = False
                            self.qwen_active_response_id = None
                            self._active_turn_response_id = None
                            self.qwen_cancel_requested = False
                            self.qwen_cancel_sent = False
                            self.qwen_idle_event.set()
                        if q is not None:
                            if isinstance(q, QwenResponseQueue):
                                self._poisoned_conn_gens.add(eff_gen)
                            self._queue_qwen_response(
                                q, {"type": "_qwen_error", "error": err_msg}, msg.data, eff_gen, terminal=True,
                            )
                    elif tp == "response.created":
                        if eff_gen != self._qwen_active_conn_gen:
                            continue
                        rid = (ev.get("response") or {}).get("id")
                        retired_ids = getattr(self, "_retired_response_ids", None)
                        if eff_gen == self._active_turn_conn_gen:
                            self._qwen_awaiting_created = False
                        if eff_gen == self._active_turn_conn_gen and self.qwen_in_flight:
                            self.qwen_active_response_id = rid
                            self._active_turn_response_id = rid
                            if self.qwen_cancel_requested and not self.qwen_cancel_sent:
                                tk = asyncio.create_task(self._request_qwen_cancel(eff_gen, self._active_turn_attempt_id))
                                self._cancel_tasks.add(tk)
                                tk.add_done_callback(self._cancel_tasks.discard)
                        elif rid and retired_ids is not None:
                            if len(retired_ids) > 64:
                                retired_ids.clear()
                            retired_ids.add(str(rid))
                    elif tp in ("response.audio_transcript.delta", "response.audio.delta", "response.audio_transcript.done"):
                        if eff_gen != self._active_turn_conn_gen:
                            continue
                        if getattr(self, "_qwen_awaiting_created", False):
                            continue
                        retired_ids = getattr(self, "_retired_response_ids", ())
                        if ev_rid is not None and str(ev_rid) in retired_ids:
                            continue
                        if ev_rid is not None and self._active_turn_response_id is None:
                            continue
                        if ev_rid is not None and self._active_turn_response_id is not None and ev_rid != self._active_turn_response_id:
                            continue
                        q = self.active_turn_queue
                        if (not self.qwen_cancel_requested) and q is not None:
                            self._queue_qwen_response(q, ev, msg.data, eff_gen)
                    elif tp == "response.done":
                        if eff_gen != self._qwen_active_conn_gen:
                            continue
                        retired_ids = getattr(self, "_retired_response_ids", None)
                        if ev_rid is not None and retired_ids is not None and str(ev_rid) in retired_ids and ev_rid != self._active_turn_response_id:
                            retired_ids.discard(str(ev_rid))
                            continue
                        if getattr(self, "_qwen_awaiting_created", False):
                            continue
                        if eff_gen != self._active_turn_conn_gen:
                            continue
                        if ev_rid is not None and self._active_turn_response_id is None:
                            continue
                        if ev_rid is not None and self._active_turn_response_id is not None and ev_rid != self._active_turn_response_id:
                            continue
                        q = self.active_turn_queue
                        was_cancelled = self.qwen_cancel_requested
                        self.qwen_in_flight = False
                        self._qwen_awaiting_created = False
                        self.qwen_active_response_id = None
                        self._active_turn_response_id = None
                        self.qwen_cancel_requested = False
                        self.qwen_cancel_sent = False
                        self.qwen_idle_event.set()
                        if (not was_cancelled) and q is not None:
                            response = ev.get("response")
                            if isinstance(q, QwenResponseQueue) and isinstance(response, dict):
                                status = str(response.get("status") or "completed").lower()
                                if status in ("failed", "cancelled", "incomplete"):
                                    self._poisoned_conn_gens.add(eff_gen)
                            self._queue_qwen_response(q, ev, msg.data, eff_gen, terminal=True)
                elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR):
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log(f"Qwen upstream rx loop error: {exc}")
        finally:
            if eff_gen == self._qwen_active_conn_gen or self._qwen_active_conn_gen == 0:
                self.qwen_in_flight = False
                self.qwen_active_response_id = None
                self._active_turn_response_id = None
                self.qwen_cancel_requested = False
                self.qwen_cancel_sent = False
                self.qwen_idle_event.set()
                q = self.active_turn_queue
                if q is not None:
                    q.put_nowait({"type": "_ws_closed"})

    def _build_qwen_instructions(
        self, has_visual: bool, *, speaker_snap: dict[str, Any] | None = None,
    ) -> str:
        if has_visual:
            return (
                self.engine.qwen_system_prompt
                + "\n\n【当前实时状态：摄像头已开启，本轮已附带最新画面。请严格依据实际看到的画面回答，切勿编造画面中不存在的物体。】"
            )
        return (
            self.engine.qwen_system_prompt
            + "\n\n【重要实时状态：当前摄像头已关闭，你没有任何视频或图片输入，完全看不到用户或周围画面。只要用户让你看画面、看手里拿的东西、辨认颜色或物体，严禁编造或猜测任何内容，必须简短明确回复「我现在看不到画面，请先打开摄像头」。】"
        )

    def _build_initial_qwen_instructions(self, has_visual: bool) -> str:
        return self._build_qwen_instructions(has_visual)

    def _check_qwen_turn_context(self, turn: TurnPlayback) -> None:
        if self._is_turn_context_stale(turn):
            raise QwenTurnStale("Qwen turn is no longer current")

    def _build_turn_qwen_instructions(self, has_visual: bool, turn: TurnPlayback) -> str:
        self._check_qwen_turn_context(turn)
        instructions = self._build_qwen_instructions(has_visual, speaker_snap=turn.speaker_snap)
        self._check_qwen_turn_context(turn)
        return instructions

    async def _close_upstream_locked(self, *, only_conn_gen: int | None = None, expected_attempt_id: int | None = None) -> None:
        if only_conn_gen is not None and self._qwen_active_conn_gen != only_conn_gen:
            return
        if expected_attempt_id is not None and self._active_turn_attempt_id not in (0, expected_attempt_id):
            return
        ws_up = self.qwen_ws
        rx_task = self.qwen_rx_task
        sess = self.qwen_sess
        old_q = self.active_turn_queue
        self._qwen_active_conn_gen = 0
        self._active_turn_conn_gen = 0
        self._active_turn_response_id = None
        self._qwen_awaiting_created = False
        if only_conn_gen is not None:
            self._poisoned_conn_gens.discard(int(only_conn_gen))
        else:
            self._poisoned_conn_gens.clear()
        if hasattr(self, "_retired_response_ids"):
            self._retired_response_ids.clear()
        self.qwen_ws = None
        self.qwen_rx_task = None
        self.qwen_sess = None
        self.active_turn_queue = None
        self.qwen_in_flight = False
        self.qwen_active_response_id = None
        self.qwen_cancel_requested = False
        self.qwen_cancel_sent = False
        self.qwen_idle_event.set()
        if old_q is not None:
            old_q.put_nowait({"type": "_ws_closed"})

        try:
            if ws_up is not None and not ws_up.closed:
                try:
                    await asyncio.wait_for(ws_up.close(), timeout=2.0)
                except Exception:
                    pass
        finally:
            try:
                if rx_task is not None:
                    if not rx_task.done():
                        rx_task.cancel()
                    try:
                        await asyncio.wait_for(rx_task, timeout=2.0)
                    except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                        pass
            finally:
                if sess is not None:
                    try:
                        await sess.close()
                    except Exception:
                        pass

    async def _open_upstream_locked(
        self,
        *,
        expected_sess_gen: int | None = None,
        expected_turn: TurnPlayback | None = None,
    ) -> int:
        def _generation_current() -> bool:
            return not self.closed and (expected_sess_gen is None or self.session_reset_gen == expected_sess_gen)

        async def _connection_allowed() -> bool:
            if not _generation_current():
                return False
            if expected_turn is not None and not await self._turn_output_allowed(expected_turn):
                return False
            return _generation_current()

        if not await _connection_allowed():
            return 0

        await self._close_upstream_locked()
        if not await _connection_allowed():
            return 0

        t0 = time.perf_counter()
        local_sess = ClientSession(timeout=ClientTimeout(total=None, connect=10, sock_read=None))
        local_ws: Any = None
        published = False
        try:
            async def _connect_and_handshake() -> tuple[Any, bool, int]:
                nonlocal local_ws
                headers = {
                    "Authorization": f"Bearer {self.engine.qwen_api_key}",
                    "x-dashscope-dataInspection": "disable",
                }
                local_ws = await asyncio.wait_for(
                    local_sess.ws_connect(
                        self.engine.qwen_url, headers=headers, max_msg_size=16 * 1024 * 1024, heartbeat=20.0
                    ),
                    timeout=12.0,
                )

                async def _recv_until(desired: str, timeout_s: float = 10.0) -> dict[str, Any]:
                    deadline = time.monotonic() + timeout_s
                    while True:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise TimeoutError(f"Qwen upstream init timeout waiting for {desired}")
                        ev = await asyncio.wait_for(local_ws.receive_json(), timeout=rem)
                        tp = ev.get("type")
                        if tp == "error":
                            raise RuntimeError(f"Qwen upstream init error: {redact_secrets(ev.get('error', ev))}")
                        if tp == desired:
                            return ev

                created = await _recv_until("session.created", timeout_s=10.0)
                srv_m = (created.get("session") or {}).get("model")
                has_vi = bool(self.video_enabled)
                exec_pool = getattr(self.engine, "cpu_exec", None)
                instr_init = await self.loop.run_in_executor(exec_pool, self._build_initial_qwen_instructions, has_vi)
                if not await _connection_allowed():
                    return srv_m, has_vi, -1
                await local_ws.send_json(
                    {
                        "type": "session.update",
                        "session": {
                            "modalities": ["text", "audio"],
                            "instructions": instr_init,
                            "audio": {
                                "input": {"format": {"type": "pcm", "sample_rate": IN_RATE}},
                                "output": {
                                    "voice": self.engine.qwen_voice,
                                    "format": {"type": "pcm", "sample_rate": OUT_RATE},
                                },
                            },
                            "turn_detection": None,
                            "input_audio_transcription": {"model": "qwen3-asr-flash-realtime"},
                            "temperature": 0.6,
                        },
                    }
                )
                await _recv_until("session.updated", timeout_s=10.0)

                replay_items = self._select_qwen_replay_items(now_mono=time.monotonic(), max_items=12)
                rest_n = 0
                for item in replay_items:
                    if not await _connection_allowed():
                        return srv_m, has_vi, -1
                    role = item.get("role", "user")
                    content = str(item.get("content") or "").strip()
                    if not content:
                        continue
                    c_type = "input_text" if role == "user" else "output_text"
                    await local_ws.send_json(
                        {
                            "type": "conversation.item.create",
                            "item": {
                                "type": "message",
                                "role": role,
                                "content": [{"type": c_type, "text": content}],
                            },
                        }
                    )
                    await _recv_until("conversation.item.created", timeout_s=8.0)
                    rest_n += 1
                return srv_m, has_vi, rest_n

            srv_model, has_vis_init, restored = await asyncio.wait_for(_connect_and_handshake(), timeout=25.0)
            if restored < 0:
                return 0

            if not await _connection_allowed():
                return 0

            self._qwen_conn_gen += 1
            conn_gen = self._qwen_conn_gen
            self._qwen_active_conn_gen = conn_gen
            self._qwen_has_visual = has_vis_init
            self._qwen_context_dirty = False
            self._qwen_awaiting_created = False
            if hasattr(self, "_retired_response_ids"):
                self._retired_response_ids.clear()
            self.qwen_in_flight = False
            self.qwen_active_response_id = None
            self._active_turn_conn_gen = 0
            self._active_turn_response_id = None
            self.qwen_cancel_requested = False
            self.qwen_cancel_sent = False
            self.qwen_idle_event.set()
            self.qwen_sess = local_sess
            self.qwen_ws = local_ws
            self.qwen_rx_task = asyncio.create_task(self._qwen_rx_loop(local_ws, conn_gen))
            published = True
            log(
                f"Qwen upstream ready in {(time.perf_counter()-t0)*1000:.1f}ms "
                f"(conn_gen={conn_gen}, model={srv_model or self.engine.qwen_model}, voice={self.engine.qwen_voice}, restored={restored})"
            )
            return conn_gen
        finally:
            if not published:
                if local_ws is not None and not local_ws.closed:
                    try:
                        await asyncio.wait_for(local_ws.close(), timeout=2.0)
                    except Exception:
                        pass
                try:
                    await local_sess.close()
                except Exception:
                    pass

    async def open_upstream(
        self,
        *,
        expected_sess_gen: int | None = None,
        expected_turn: TurnPlayback | None = None,
    ) -> int:
        async with self._qwen_conn_lock:
            return await self._open_upstream_locked(
                expected_sess_gen=expected_sess_gen,
                expected_turn=expected_turn,
            )

    async def close_upstream(self, *, only_conn_gen: int | None = None, expected_attempt_id: int | None = None) -> None:
        async with self._qwen_conn_lock:
            await self._close_upstream_locked(only_conn_gen=only_conn_gen, expected_attempt_id=expected_attempt_id)

    async def ensure_upstream(self, *, expected_turn: TurnPlayback | None = None) -> int:
        async with self._qwen_conn_lock:
            if self.closed:
                return 0
            if expected_turn is not None and not await self._turn_output_allowed(expected_turn):
                return 0
            rx_alive = (self.qwen_rx_task is not None) and (not self.qwen_rx_task.done())
            needs_reconnect = (
                self.qwen_ws is None
                or self.qwen_ws.closed
                or (not rx_alive)
                or self._qwen_context_dirty
                or (self._qwen_active_conn_gen in self._poisoned_conn_gens)
            )
            if needs_reconnect:
                log("Reconnecting Qwen upstream...")
                return await self._open_upstream_locked(expected_turn=expected_turn)
            return self._qwen_active_conn_gen

    async def _ensure_idle_qwen_upstream(self, turn: TurnPlayback) -> int:
        conn_gen = await self.ensure_upstream(expected_turn=turn)
        if conn_gen <= 0 or not await self._turn_output_allowed(turn):
            return 0
        if self.qwen_in_flight:
            try:
                await asyncio.wait_for(self.qwen_idle_event.wait(), timeout=QWEN_CANCEL_GRACE_S)
            except asyncio.TimeoutError:
                log(f"Qwen cancel wait timed out before turn={turn.turn_id}; reconnecting")
                await self.close_upstream(only_conn_gen=conn_gen)
                return await self.open_upstream(expected_turn=turn)
            return await self.ensure_upstream(expected_turn=turn)
        return conn_gen

    def is_ai_speaking(self) -> bool:
        t = self.current_turn
        if t is None or t.cancel_event.is_set():
            return False
        now = time.monotonic()
        if t.generating:
            return True
        if t.last_sent_ack > 0 and self.last_played_ack >= t.last_sent_ack:
            return False
        return now < self.playout_end_mono

    def _compute_delta_t(self, ai_speaking: bool) -> float | None:
        if ai_speaking:
            return 0.0
        ref = self.last_turn_end_mono
        if ref is not None and self.playout_end_mono > 0.0 and time.monotonic() >= self.playout_end_mono:
            ref = max(ref, self.playout_end_mono)
        if ref is None:
            return None
        return round(max(0.0, time.monotonic() - ref), 2)

    def _track_pending_task(self, tk: asyncio.Task) -> asyncio.Task:
        self._pending_tasks.add(tk)
        tk.add_done_callback(self._pending_tasks.discard)
        return tk

    def _is_burst_still_current(self, epoch: int, snap_voiced_seq: int | None) -> bool:
        if snap_voiced_seq is None:
            return True
        return bool(
            self.in_speech
            and self.burst_epoch == epoch
            and self.burst_voiced_seq == snap_voiced_seq
        )

    def _augment_ws_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        return payload

    async def send_json(self, payload: dict[str, Any]) -> None:
        if self.closed or self.ws.closed:
            return
        async with self.ws_send_lock:
            if not self.ws.closed:
                await asyncio.wait_for(self.ws.send_json(payload), timeout=5.0)

    def _capture_speech_fences(self) -> SpeechCaptureFences | None:
        """Embodied sessions attach control generations when speech starts."""
        return None

    def _reset_speech_burst(self) -> None:
        self._speech_capture_fences = None
        self.in_speech = False
        self.barge_confirmed = False
        self.burst_started_during_ai = False
        self.active_run_frames = 0
        self.speech_frames.clear()
        self.pre_roll.clear()
        self.pre_roll_ts.clear()
        self.burst_pcm_start_mono = 0.0
        self.silence_ms = 0
        self.eot_checked_once = False
        self.short_eot_checked = False
        self.probe_step_idx = 0

    def _reset_pvad_state(self) -> None:
        self.mel_buf = np.zeros((1, 80, 15), dtype=np.float32)
        self.gru_buf = np.zeros((2, 1, 256), dtype=np.float32)

    async def cancel_active_turn(self, reason: str, *, expected_turn_id: int | None = None) -> bool:
        lock = getattr(self, "_turn_switch_lock", None)
        if lock is not None:
            async with lock:
                return await self._cancel_active_turn_locked(reason, expected_turn_id=expected_turn_id)
        return await self._cancel_active_turn_locked(reason, expected_turn_id=expected_turn_id)

    async def _cancel_active_turn_locked(self, reason: str, *, expected_turn_id: int | None = None) -> bool:
        t = self.current_turn
        if expected_turn_id is not None and (t is None or t.turn_id != expected_turn_id):
            return False
        # The browser can still be playing a retired turn after the server's playout estimate.
        pending_retired_audio = (
            t is not None and t.last_sent_ack > self.last_played_ack
            and (
                (reason == "stale_proposal" and bool(t.proposal_id))
                or (reason == "camera_source_lost" and t.camera_generation is not None)
            )
        )
        if t is not None and not t.cancel_event.is_set() and (t.generating or self.is_ai_speaking() or pending_retired_audio):
            replay_required = (
                t.generating and t.upstream_input_conn_gen > 0
                and t.upstream_input_conn_gen == self._qwen_active_conn_gen
            )
            t.cancel_event.set()
            t.generating = False
            self._last_cancelled_turn_id = t.turn_id
            old_q, self.active_turn_queue = self.active_turn_queue, None
            if old_q is not None:
                old_q.put_nowait({"type": "_turn_cancelled"})
            silent_stop = reason in (
                "pure_stop", "mute_session", "false_trigger_stop", "session_reset", "person_forgotten",
                "camera_source_lost", "stale_proposal",
            )
            now_m = time.monotonic()
            self.playout_end_mono = 0.0
            self.last_turn_end_mono = None if silent_stop else now_m
            if silent_stop or replay_required:
                # The provider can finish before local playback drains. Rebuild from the locally committed transcript.
                self._qwen_context_dirty = True
            self._abandon_qwen_attempt(self._qwen_active_conn_gen, self._active_turn_attempt_id)
            cancel_gen_pair = self._current_gen_pair()
            log(f"CANCEL_TURN turn={t.turn_id} reason={reason} spoken_len={len(t.spoken_text)} silent_stop={silent_stop}")
            await self._send_cancelled_turn(t, reason)
            cur_gp = self._current_gen_pair()
            gen_valid = (
                (not self.closed)
                and cur_gp == cancel_gen_pair
                and (int(t.reset_generation), int(t.session_reset_gen)) == cur_gp
            )
            partial = t.spoken_text.strip()
            if gen_valid and (not silent_stop) and partial and (not self.history or self.history[-1]["role"] == "user"):
                ans_txt = partial + "（被打断）"
                self._append_history_entry("assistant", ans_txt, turn_id=t.turn_id, ts_mono=now_m)
                if t.user_text:
                    self._append_qwen_committed("user", t.user_text, turn_id=t.turn_id, ts_mono=now_m)
                self._append_qwen_committed("assistant", ans_txt, turn_id=t.turn_id, ts_mono=now_m)
            return True
        return False

    async def _send_cancelled_turn(self, turn: TurnPlayback, reason: str) -> None:
        await self.send_json({
            "type": "cancel", "reason": reason, "source": "model", "turn": turn.turn_id,
            "terminal": True, "reset_generation": turn.reset_generation,
        })

    def _pvad_step(self, frame_f32: np.ndarray) -> float:
        p1 = self._pvad_10ms(frame_f32[:PVAD_CHUNK])
        p2 = self._pvad_10ms(frame_f32[PVAD_CHUNK:])
        return max(p1, p2)

    def _pvad_10ms(self, chunk160: np.ndarray) -> float:
        inp = chunk160.reshape(1, PVAD_CHUNK).astype(np.float32)
        outs = self.pvad_sess.run(
            None,
            {
                "input_audio": inp,
                "spkemb": self.vad_no_speaker,
                "mel_buffer": self.mel_buf,
                "gru_buffer": self.gru_buf,
            },
        )
        self.mel_buf = outs[2]
        self.gru_buf = outs[3]
        return float(outs[1][0][0])

    async def feed_pcm_bytes(self, raw_bytes: bytes) -> None:
        if self.closed or not raw_bytes:
            return
        max_b = IN_RATE * 2 * 2
        if len(raw_bytes) > max_b:
            raw_bytes = raw_bytes[-max_b:]
        dur_s = max(0.0, len(raw_bytes) / float(2 * IN_RATE))
        now_m = time.monotonic()
        tokens = min(3.0, float(getattr(self, "_pcm_budget_tokens", 3.0)) + max(0.0, now_m - float(getattr(self, "_pcm_budget_mono", now_m))) * 2.5)
        self._pcm_budget_mono = now_m
        if dur_s > 0.0 and tokens < dur_s:
            self._pcm_budget_tokens = tokens
            return
        self._pcm_budget_tokens = max(0.0, tokens - dur_s)
        self.pcm_leftover.extend(raw_bytes)
        if len(self.pcm_leftover) > 512 * 1024:
            del self.pcm_leftover[:-512 * 1024]
        n_proc = 0
        while len(self.pcm_leftover) >= FRAME_BYTES and not self.closed:
            frame_bytes = bytes(self.pcm_leftover[:FRAME_BYTES])
            del self.pcm_leftover[:FRAME_BYTES]
            await self._process_frame_20ms(frame_bytes)
            n_proc += 1
            if n_proc % 5 == 0:
                await asyncio.sleep(0)

    async def _process_frame_20ms(self, frame_bytes: bytes) -> None:
        pcm_i16 = np.frombuffer(frame_bytes, dtype="<i2")
        frame_f32 = pcm_i16.astype(np.float32) / 32768.0
        vad_prob = self._pvad_step(frame_f32)
        frame_rms = float(np.sqrt(np.mean(frame_f32 * frame_f32) + 1e-12))
        frame_db = 20.0 * math.log10(max(frame_rms, 1e-9))

        is_voiced = vad_prob >= (VAD_OFF_PROB if self.in_speech else VAD_ON_PROB) and frame_db > -52.0

        observe_stop = getattr(self, "_observe_stop_only_audio", None)
        if observe_stop is not None:
            if self.rejected_until_silence:
                capture_after_ms = VAD_START_FRAMES * 20
            else:
                capture_after_ms = BARGE_SHORT_END_MS if self.in_speech or self._task_running() else None
            observe_stop(frame_f32, is_voiced=is_voiced, capture_after_ms=capture_after_ms)

        if self.rejected_until_silence:
            if not is_voiced:
                self.silence_since_reject_ms += 20
                if self.silence_since_reject_ms >= SILENCE_RESET_REJECT_MS:
                    self.rejected_until_silence = False
                    self.silence_since_reject_ms = 0
            else:
                self.silence_since_reject_ms = 0
            self.pre_roll.append(frame_f32)
            self.pre_roll_ts.append(time.monotonic())
            return

        if not self.in_speech:
            now_fr_m = time.monotonic()
            self.pre_roll.append(frame_f32)
            self.pre_roll_ts.append(now_fr_m)
            if is_voiced:
                if self.active_run_frames == 0:
                    self._speech_capture_fences = self._capture_speech_fences()
                self.active_run_frames += 1
                if self.active_run_frames >= VAD_START_FRAMES:
                    ai_now = self.is_ai_speaking()
                    self.in_speech = True
                    self.barge_confirmed = False
                    self.burst_started_during_ai = ai_now
                    self.burst_epoch += 1
                    self.burst_start_mono = now_fr_m
                    self.burst_pcm_start_mono = float(self.pre_roll_ts[0]) if self.pre_roll_ts else now_fr_m
                    self.burst_last_voiced_mono = self.burst_start_mono
                    self.barge_start_mono = self.burst_start_mono
                    self.burst_delta_t_s = self._compute_delta_t(ai_now)
                    self.speech_frames = list(self.pre_roll)
                    self.pre_roll.clear()
                    self.pre_roll_ts.clear()
                    self.silence_ms = 0
                    self.eot_checked_once = False
                    self.short_eot_checked = False
                    self.probe_step_idx = 0
            else:
                self.active_run_frames = 0
                self._speech_capture_fences = None
                if hasattr(self, "_after_vad_non_speech"):
                    self._after_vad_non_speech(frame_f32)
            return

        self.speech_frames.append(frame_f32)
        if is_voiced:
            self.burst_voiced_seq += 1
            self.burst_last_voiced_mono = time.monotonic()
            self.silence_ms = 0
            self.eot_checked_once = False
            self.short_eot_checked = False
        else:
            self.silence_ms += 20

        dur_ms = len(self.speech_frames) * 20
        speech_dur_ms = max(0, (len(self.speech_frames) - PRE_ROLL_FRAMES) * 20)
        ai_speaking = self.is_ai_speaking()
        dt_snap = self.burst_delta_t_s

        sp_start = self.burst_start_mono
        sp_pcm_start = self.burst_pcm_start_mono or self.burst_start_mono
        sp_end = max(self.burst_start_mono, self.burst_last_voiced_mono)
        capture_fences = self._speech_capture_fences

        if dur_ms >= MAX_SPEECH_MS:
            live_pend = [t for t in self._pending_tasks if not t.done()]
            if len(live_pend) >= 2:
                self._reset_speech_burst()
                return
            snap = np.concatenate(self.speech_frames)
            epoch = self.burst_epoch
            barge_was_conf = self.barge_confirmed
            eff_ai = ai_speaking or self.burst_started_during_ai
            self._reset_speech_burst()
            self._launch_eval(
                snap,
                is_prefix_probe=False,
                ai_speaking=eff_ai,
                epoch=epoch,
                delta_t_s=dt_snap,
                barge_confirmed=barge_was_conf,
                speech_start_mono=sp_start,
                speech_end_mono=sp_end,
                pcm_start_mono=sp_pcm_start,
                capture_fences=capture_fences,
            )
            return

        if ai_speaking and not self.barge_confirmed:
            if (
                self.probe_step_idx == 0
                and speech_dur_ms < PROBE_STEPS_MS[0]
                and self.silence_ms >= BARGE_SHORT_END_MS
                and not self.short_eot_checked
                and not self._task_running()
            ):
                self.short_eot_checked = True
                snap = np.concatenate(self.speech_frames)
                epoch = self.burst_epoch
                self._launch_short_barge_check(snap, epoch, dt_snap, sp_start, sp_end)
                return

            if (
                self.probe_step_idx >= 1
                and self.silence_ms >= SILENCE_FAST_MS
                and not self.eot_checked_once
                and not self._task_running()
            ):
                self.eot_checked_once = True
                snap = np.concatenate(self.speech_frames)
                epoch = self.burst_epoch
                self._launch_eot_or_finalize(snap, epoch, dt_snap, sp_start, sp_end)
                return

            if self.silence_ms >= SILENCE_WAIT_MS and not self._task_running():
                snap = np.concatenate(self.speech_frames)
                epoch = self.burst_epoch
                barge_was_conf = self.barge_confirmed
                eff_ai = ai_speaking or self.burst_started_during_ai
                eff_pcm_s = self.burst_pcm_start_mono or sp_start
                self._reset_speech_burst()
                self._launch_eval(
                    snap,
                    is_prefix_probe=False,
                    ai_speaking=eff_ai,
                    epoch=epoch,
                    delta_t_s=dt_snap,
                    barge_confirmed=barge_was_conf,
                    speech_start_mono=sp_start,
                    speech_end_mono=sp_end,
                    pcm_start_mono=eff_pcm_s,
                    capture_fences=capture_fences,
                )
                return

            if (
                self.probe_step_idx < len(PROBE_STEPS_MS)
                and speech_dur_ms >= PROBE_STEPS_MS[self.probe_step_idx]
                and self.silence_ms < 200
                and not self._task_running()
            ):
                step_idx = self.probe_step_idx
                self.probe_step_idx += 1
                snap = np.concatenate(self.speech_frames)
                epoch = self.burst_epoch
                self._launch_eval(
                    snap,
                    is_prefix_probe=True,
                    ai_speaking=True,
                    epoch=epoch,
                    delta_t_s=dt_snap,
                    probe_step=step_idx,
                    speech_start_mono=sp_start,
                    speech_end_mono=sp_end,
                )
            return

        if self.silence_ms >= SILENCE_FAST_MS and not self.eot_checked_once and not self._task_running():
            self.eot_checked_once = True
            snap = np.concatenate(self.speech_frames)
            epoch = self.burst_epoch
            self._launch_eot_or_finalize(snap, epoch, dt_snap, sp_start, sp_end)
            return

        if self.silence_ms >= SILENCE_WAIT_MS and not self._task_running():
            snap = np.concatenate(self.speech_frames)
            epoch = self.burst_epoch
            barge_was_conf = self.barge_confirmed
            eff_ai = self.is_ai_speaking() or self.burst_started_during_ai
            eff_pcm_s = self.burst_pcm_start_mono or sp_start
            self._reset_speech_burst()
            self._launch_eval(
                snap,
                is_prefix_probe=False,
                ai_speaking=eff_ai,
                epoch=epoch,
                delta_t_s=dt_snap,
                barge_confirmed=barge_was_conf,
                speech_start_mono=sp_start,
                speech_end_mono=sp_end,
                pcm_start_mono=eff_pcm_s,
                capture_fences=capture_fences,
            )

    def _task_running(self) -> bool:
        return self.pending_task is not None and not self.pending_task.done()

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
        expected_motion_stop_token: int | None = None,
    ) -> bool:
        """Embodied sessions may route an admitted local stop before conversational EOU."""
        return False

    def _launch_short_barge_check(
        self, wav_f32: np.ndarray, epoch: int, delta_t_s: float | None, sp_start: float, sp_end: float
    ) -> None:
        snap_voiced_seq = self.burst_voiced_seq
        snap_gen_pair = self._current_gen_pair()
        snap_turn_id = self.current_turn.turn_id if self.current_turn else 0
        eff_pcm_start = self.burst_pcm_start_mono or sp_start
        capture_fences = self._speech_capture_fences or self._capture_speech_fences()

        async def _check():
            text, tags = await self.loop.run_in_executor(
                self.engine.fast_gpu_exec, self.engine.transcribe_sv, wav_f32
            )
            if self._is_burst_still_current(epoch, snap_voiced_seq) and await self._try_local_emergency_stop(
                wav_f32, text, tags, ai_speaking=self.is_ai_speaking() or self.burst_started_during_ai,
                epoch=epoch, expected_gen_pair=snap_gen_pair, target_turn_id=snap_turn_id,
                snap_voiced_seq=snap_voiced_seq, reset_burst_on_commit=True,
                expected_motion_stop_token=capture_fences.motion_stop_token if capture_fences else None,
            ):
                return
            eou_prob = await self.loop.run_in_executor(
                self.engine.cpu_exec, self.engine.predict_eou, text
            )
            if not self._is_burst_still_current(epoch, snap_voiced_seq):
                log(f"SHORT_BARGE_ABORT_CONT epoch={epoch} text={text!r}; user resumed speaking")
                return
            norm = normalize_for_backchannel(text)
            has_barge_cue = is_explicit_barge_prefix(text)
            if not text or (norm in BACKCHANNEL_SET) or has_barge_cue or eou_prob >= EOU_HIGH_PROB:
                barge_was_conf = self.barge_confirmed if self.burst_epoch == epoch else False
                eff_ai = self.is_ai_speaking() or (self.burst_started_during_ai if self.burst_epoch == epoch else False)
                await self._evaluate_and_route(
                    wav_f32,
                    is_prefix_probe=False,
                    ai_speaking=eff_ai,
                    epoch=epoch,
                    delta_t_s=delta_t_s,
                    pre_sv=(text, tags, eou_prob),
                    barge_confirmed=barge_was_conf,
                    speech_start_mono=sp_start,
                    speech_end_mono=sp_end,
                    snap_voiced_seq=snap_voiced_seq,
                    reset_burst_on_commit=True,
                    expected_gen_pair=snap_gen_pair,
                    target_turn_id=snap_turn_id,
                    pcm_start_mono=eff_pcm_start,
                    capture_fences=capture_fences,
                )
            else:
                log(f"SHORT_WAIT epoch={epoch} text={text!r} eou={eou_prob:.3f}; keep buffering")

        self.pending_task = self._track_pending_task(asyncio.create_task(_check()))

    def _launch_eot_or_finalize(
        self, wav_f32: np.ndarray, epoch: int, delta_t_s: float | None, sp_start: float, sp_end: float
    ) -> None:
        snap_voiced_seq = self.burst_voiced_seq
        snap_gen_pair = self._current_gen_pair()
        snap_turn_id = self.current_turn.turn_id if self.current_turn else 0
        eff_pcm_start = self.burst_pcm_start_mono or sp_start
        capture_fences = self._speech_capture_fences or self._capture_speech_fences()

        async def _check():
            text, tags = await self.loop.run_in_executor(
                self.engine.fast_gpu_exec, self.engine.transcribe_sv, wav_f32
            )
            if self._is_burst_still_current(epoch, snap_voiced_seq) and await self._try_local_emergency_stop(
                wav_f32, text, tags, ai_speaking=self.is_ai_speaking() or self.burst_started_during_ai,
                epoch=epoch, expected_gen_pair=snap_gen_pair, target_turn_id=snap_turn_id,
                snap_voiced_seq=snap_voiced_seq, reset_burst_on_commit=True,
                expected_motion_stop_token=capture_fences.motion_stop_token if capture_fences else None,
            ):
                return
            eou_prob = await self.loop.run_in_executor(
                self.engine.cpu_exec, self.engine.predict_eou, text
            )
            if not self._is_burst_still_current(epoch, snap_voiced_seq):
                log(f"EOT_ABORT_CONT epoch={epoch} text={text!r}; user resumed speaking")
                return
            norm = normalize_for_backchannel(text)
            is_short_word = (len(wav_f32) / IN_RATE <= BACKCHANNEL_MAX_DUR_S) and (norm in BACKCHANNEL_SET)
            barge_was_conf_now = self.barge_confirmed if self.burst_epoch == epoch else False
            fast_short_cmd = (eou_prob >= 0.25) and is_short_complete_command(text)
            if eou_prob >= EOU_HIGH_PROB or is_short_word or fast_short_cmd or not text or (barge_was_conf_now and is_pure_stop_command(text)):
                barge_was_conf = barge_was_conf_now
                eff_ai = self.is_ai_speaking() or (self.burst_started_during_ai if self.burst_epoch == epoch else False)
                await self._evaluate_and_route(
                    wav_f32,
                    is_prefix_probe=False,
                    ai_speaking=eff_ai,
                    epoch=epoch,
                    delta_t_s=delta_t_s,
                    pre_sv=(text, tags, eou_prob),
                    barge_confirmed=barge_was_conf,
                    speech_start_mono=sp_start,
                    speech_end_mono=sp_end,
                    snap_voiced_seq=snap_voiced_seq,
                    reset_burst_on_commit=True,
                    expected_gen_pair=snap_gen_pair,
                    target_turn_id=snap_turn_id,
                    pcm_start_mono=eff_pcm_start,
                    capture_fences=capture_fences,
                )
            else:
                log(f"EOT_WAIT epoch={epoch} text={text!r} eou_prob={eou_prob:.3f} (< {EOU_HIGH_PROB}); waiting up to {SILENCE_WAIT_MS}ms")

        self.pending_task = self._track_pending_task(asyncio.create_task(_check()))

    def _launch_eval(
        self,
        wav_f32: np.ndarray,
        *,
        is_prefix_probe: bool,
        ai_speaking: bool,
        epoch: int,
        delta_t_s: float | None,
        probe_step: int = 0,
        barge_confirmed: bool = False,
        speech_start_mono: float | None = None,
        speech_end_mono: float | None = None,
        pcm_start_mono: float | None = None,
        capture_fences: SpeechCaptureFences | None = None,
    ) -> None:
        live_pend = [t for t in self._pending_tasks if not t.done()]
        if len(live_pend) >= 2:
            return
        capture_fences = capture_fences or self._speech_capture_fences or self._capture_speech_fences()
        snap_voiced_seq = self.burst_voiced_seq if is_prefix_probe else None
        snap_gen_pair = self._current_gen_pair()
        snap_turn_id = self.current_turn.turn_id if self.current_turn else 0
        eval_sem = getattr(self.engine, "_asr_eval_sem", None)
        if eval_sem is None:
            eval_sem = asyncio.Semaphore(6)
            setattr(self.engine, "_asr_eval_sem", eval_sem)
        eff_pcm_start = pcm_start_mono if pcm_start_mono is not None else (self.burst_pcm_start_mono or speech_start_mono)

        async def _run():
            async with eval_sem:
                await self._evaluate_and_route(
                    wav_f32,
                    is_prefix_probe=is_prefix_probe,
                    ai_speaking=ai_speaking,
                    epoch=epoch,
                    delta_t_s=delta_t_s,
                    probe_step=probe_step,
                    barge_confirmed=barge_confirmed,
                    speech_start_mono=speech_start_mono,
                    speech_end_mono=speech_end_mono,
                    snap_voiced_seq=snap_voiced_seq,
                    reset_burst_on_commit=False,
                    expected_gen_pair=snap_gen_pair,
                    target_turn_id=snap_turn_id,
                    pcm_start_mono=eff_pcm_start,
                    capture_fences=capture_fences,
                )

        self.pending_task = self._track_pending_task(asyncio.create_task(_run()))

    def _acoustic_vision_check(
        self,
        wav_f32: np.ndarray,
        text: str,
        tags: list[str],
        ai_speaking: bool,
        speech_start_mono: float | None = None,
        speech_end_mono: float | None = None,
    ) -> tuple[bool, str, dict[str, Any]]:
        ac = compute_acoustic_features(wav_f32)
        dur_s = len(wav_f32) / IN_RATE
        eff_active_rms = compensate_aec_loudness(ac["active_rms_dbfs"], ai_speaking)
        assert eff_active_rms is not None

        if self.video_enabled:
            vis_sum = self.visual_tracker.get_summary(start_mono=speech_start_mono, end_mono=speech_end_mono)
        else:
            vis_sum = {
                "scene": "未知", "pose": "未知", "lip": "未知", "n_recent": 0,
                "stale": False, "reason": "cam_off", "all_faces_static": False,
            }

        wake_override = ("小智" in text) or any(cue in text for cue in EXPLICIT_BARGE_CUES)
        # Shadow-only diagnostic for all-visible-faces static lip (never hard-blocks off-camera humans)
        silent_lip_shadow = bool(self.video_enabled and (not wake_override) and vis_sum.get("all_faces_static", False))

        meta: dict[str, Any] = {
            **ac,
            "eff_active_rms_dbfs": eff_active_rms,
            "dur_s": round(dur_s, 3),
            "tags": tags,
            "vision": {
                "cam_on": self.video_enabled,
                "scene": vis_sum["scene"],
                "pose": vis_sum["pose"],
                "lip": vis_sum["lip"],
                "n_recent": vis_sum.get("n_recent", 0),
                "reason": vis_sum.get("reason", ""),
                "stale": bool(vis_sum.get("stale", False)),
                "yaw": vis_sum.get("yaw"),
                "max_abs_yaw": vis_sum.get("max_abs_yaw"),
                "lip_act": vis_sum.get("lip_act"),
                "n_lip": vis_sum.get("n_lip", 0),
            },
            "silent_lip_shadow": silent_lip_shadow,
        }

        if ac["active_rms_dbfs"] < MIN_VALID_RMS_DBFS:
            return False, "R_SILENT", meta
        if eff_active_rms < ABS_FAR_FIELD_DBFS:
            return False, "R_FAR_FIELD_ABS", meta
        non_speech_tags = {"Laughter", "Cough", "Applause", "Sneeze", "Cry", "BGM", "NOSPEECH"}
        if not text and any(t in non_speech_tags for t in tags):
            return False, "R_PARALINGUISTIC", meta
        if not text:
            return False, "R_EMPTY_ASR", meta

        return True, "PASS_L1", meta

    async def _emit_gate_debug(self, decision: str, label: str, text: str, meta: dict[str, Any]) -> None:
        try:
            await self.send_json(
                {
                    "type": "gate_debug",
                    "decision": decision,
                    "label": label,
                    "text": text,
                    "scores": meta.get("scores") or {},
                    "vision": meta.get("vision") or {},
                    "rms_dbfs": meta.get("eff_active_rms_dbfs", meta.get("active_rms_dbfs")),
                    "cls_ms": meta.get("cls_ms", 0.0),
                    "silent_lip_shadow": bool(meta.get("silent_lip_shadow", False)),
                    "ai_speaking": bool(meta.get("ai_speaking", False)),
                    "probe": bool(meta.get("probe", False)),
                }
            )
        except Exception:
            pass

    async def _evaluate_and_route(
        self,
        wav_f32: np.ndarray,
        *,
        is_prefix_probe: bool,
        ai_speaking: bool,
        epoch: int,
        delta_t_s: float | None,
        probe_step: int = 0,
        pre_sv: tuple[str, list[str], float] | None = None,
        barge_confirmed: bool = False,
        speech_start_mono: float | None = None,
        speech_end_mono: float | None = None,
        snap_voiced_seq: int | None = None,
        reset_burst_on_commit: bool = False,
        expected_gen_pair: tuple[int, int] | None = None,
        target_turn_id: int | None = None,
        pcm_start_mono: float | None = None,
        capture_fences: SpeechCaptureFences | None = None,
    ) -> None:
        t0 = time.monotonic()
        self._active_eval_pcm_start_mono = pcm_start_mono if pcm_start_mono is not None else speech_start_mono
        if expected_gen_pair is not None and expected_gen_pair != self._current_gen_pair():
            return
        if pre_sv is not None:
            text, tags, eou_prob = pre_sv
        else:
            text, tags = await self.loop.run_in_executor(
                self.engine.fast_gpu_exec, self.engine.transcribe_sv, wav_f32
            )
            eou_prob = await self.loop.run_in_executor(
                self.engine.cpu_exec, self.engine.predict_eou, text
            )
        if expected_gen_pair is not None and expected_gen_pair != self._current_gen_pair():
            return

        if (not is_prefix_probe) and barge_confirmed:
            if reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq):
                return
            if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
                self._reset_speech_burst()
            if not text:
                log(f"GATE_DECISION decision=R_EMPTY_AFTER_BARGE epoch={epoch} text=''")
                return
            ac = compute_acoustic_features(wav_f32)
            meta_bc: dict[str, Any] = {
                **ac,
                "dur_s": round(len(wav_f32) / IN_RATE, 3),
                "eou_prob": round(eou_prob, 3),
                "probe": False,
                "ai_speaking": True,
                "delta_t_s": delta_t_s,
                "cls_ms": 0.0,
                "gate_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }
            if is_pure_stop_command(text):
                meta_bc["n_keyframes"] = 0
                log(f"GATE_DECISION decision=A_PURE_STOP_SILENT epoch={epoch} text={text!r} meta={meta_bc}")
                if self.is_ai_speaking():
                    await self.cancel_active_turn("barge_in", expected_turn_id=target_turn_id)
                await self._emit_gate_debug("A_PURE_STOP_SILENT", "A", text, meta_bc)
                self.last_gray_reject = None
                return
            keyframes = self.visual_tracker.select_keyframes(speech_start_mono or self.barge_start_mono, end_mono=speech_end_mono, max_kf=2) if self.video_enabled else []
            meta_bc["n_keyframes"] = len(keyframes)
            log(f"GATE_DECISION decision=A_BARGE_CONFIRMED epoch={epoch} text={text!r} meta={meta_bc}")
            if self.is_ai_speaking():
                await self.cancel_active_turn("barge_in", expected_turn_id=target_turn_id)
            await self._emit_gate_debug("A_BARGE_CONFIRMED", "A", text, meta_bc)
            self.last_gray_reject = None
            await self.send_json({"type": "state", "state": "thinking"})
            await self.send_json({"type": "input_text", "text": text})
            await self._start_response_turn(
                wav_f32, text, keyframes, expected_replace_turn_id=target_turn_id, expected_gen_pair=expected_gen_pair,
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
        )
        if expected_gen_pair is not None and expected_gen_pair != self._current_gen_pair():
            return
        meta["eou_prob"] = round(eou_prob, 3)
        meta["probe"] = is_prefix_probe
        meta["probe_step"] = probe_step if is_prefix_probe else None
        meta["ai_speaking"] = ai_speaking
        meta["delta_t_s"] = delta_t_s

        if not passed_l1:
            meta["gate_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
            hard_l1_reject = l1_reason in {
                "R_FAR_FIELD_ABS",
                "R_PARALINGUISTIC",
            }
            if is_prefix_probe and (hard_l1_reject or probe_step >= 1) and self._is_burst_still_current(epoch, snap_voiced_seq) and self.in_speech and self.burst_epoch == epoch:
                self._reset_speech_burst()
                self.rejected_until_silence = True
                self.silence_since_reject_ms = 0
            if (not is_prefix_probe) and reset_burst_on_commit and self._is_burst_still_current(epoch, snap_voiced_seq):
                self._reset_speech_burst()
            log(f"GATE_DECISION decision={l1_reason} epoch={epoch} text={text!r} meta={meta}")
            if (not is_prefix_probe) and text:
                await self._emit_gate_debug(l1_reason, "R", text, meta)
            return

        norm = normalize_for_backchannel(text)
        if ai_speaking and (not is_prefix_probe) and meta["dur_s"] <= BACKCHANNEL_MAX_DUR_S and norm in BACKCHANNEL_SET:
            if reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq):
                return
            if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
                self._reset_speech_burst()
            meta["gate_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
            log(f"GATE_DECISION decision=B_FAST epoch={epoch} text={text!r} meta={meta}")
            await self._emit_gate_debug("B_FAST", "B", text, meta)
            return

        vis = meta["vision"]
        if is_prefix_probe and ai_speaking and is_explicit_barge_prefix(text):
            gate_label = "A"
            gate_scores = {"A": 1.0, "B": 0.0, "W": 0.0, "R": 0.0}
            cls_ms = 0.0
            reason = "A_EXPLICIT_BARGE"
        else:
            now_gh = time.monotonic()
            fresh_gh = [
                it for it in self.history[-12:]
                if isinstance(it, dict) and (it.get("ts_mono") is None or (now_gh - float(it["ts_mono"])) <= 300.0)
            ]
            gate_history = fresh_gh[-6:] if (not fresh_gh or (fresh_gh[-1].get("ts_mono") is None or (now_gh - float(fresh_gh[-1]["ts_mono"])) <= 180.0)) else []
            if ai_speaking and self.current_turn is not None:
                cur_spoken = self.current_turn.spoken_text.strip()
                if cur_spoken and (not gate_history or gate_history[-1].get("role") == "user"):
                    gate_history.append({"role": "assistant", "content": cur_spoken})
            gate_label, gate_scores, cls_ms = await self.loop.run_in_executor(
                self.engine.fast_gpu_exec,
                lambda: self.engine.classify_gate(
                    text=text,
                    ai_speaking=ai_speaking,
                    is_prefix=is_prefix_probe,
                    delta_t_s=delta_t_s,
                    eou_prob=eou_prob,
                    loudness_dbfs=(meta["eff_active_rms_dbfs"] if USE_LOUDNESS_IN_PROMPT else None),
                    hf_ratio=meta["hf_ratio"],
                    dur_s=meta["dur_s"],
                    tags=tags,
                    recent_history=gate_history,
                    cam_on=vis["cam_on"],
                    scene=vis["scene"],
                    pose=vis["pose"],
                    lip=vis["lip"],
                ),
            )
            reason = f"{gate_label}_VISION_15B"

        meta["scores"] = gate_scores
        meta["cls_ms"] = cls_ms
        meta["gate_ms"] = round((time.monotonic() - t0) * 1000.0, 1)

        if is_prefix_probe:
            clean_pref = strip_all_punct(text)
            if gate_label == "A":
                if (
                    probe_step == 0
                    and reason == "A_VISION_15B"
                    and (
                        len(clean_pref) <= 3
                        or gate_scores.get("A", 0.0) < 0.90
                        or bool(
                            re.search(
                                r"^(?:没事|没事儿|不用管|先不用)|把它放|放在|放那|放这|放桌|放门|去拿|递给|拿给|^(?:对|嗯|你看)?[，,、 ]*(?:他|它)现在",
                                text,
                            )
                        )
                    )
                ):
                    log(f"GATE_DECISION decision=W_STEP0_GUARD epoch={epoch} text={text!r} meta={meta}")
                    return
                if expected_gen_pair is not None and expected_gen_pair != self._current_gen_pair():
                    return
                can_confirm_barge = bool(self.in_speech and self.burst_epoch == epoch)
                barge_t0 = self.burst_start_mono
                log(f"GATE_DECISION decision={reason}_PREFIX epoch={epoch} text={text!r} meta={meta}")
                cancelled = await self.cancel_active_turn("barge_in", expected_turn_id=target_turn_id)
                if cancelled and can_confirm_barge and self.in_speech and self.burst_epoch == epoch:
                    self.barge_confirmed = True
                    self.barge_start_mono = barge_t0
                await self._emit_gate_debug(f"{reason}_PREFIX", "A", text, meta)
                return

            r_thr = PREFIX_R_CONF_STEP0 if probe_step == 0 else PREFIX_R_CONF_LATER
            ambig_step0_opener = (
                probe_step == 0
                and len(clean_pref) <= 4
                and bool(
                    re.match(
                        r"^(?:算了|没事|不对|等会|其实|那个|我想|你能|请给|给我|你给|你帮|帮我|请问)",
                        clean_pref,
                    )
                )
            )
            if gate_label == "R" and gate_scores.get("R", 0.0) >= r_thr and (not ambig_step0_opener):
                if not self._is_burst_still_current(epoch, snap_voiced_seq):
                    log(f"GATE_DECISION decision=R_PREFIX_STALE_DROP epoch={epoch} text={text!r}")
                    return
                if self.in_speech and self.burst_epoch == epoch:
                    self._reset_speech_burst()
                    self.rejected_until_silence = True
                    self.silence_since_reject_ms = 0
                log(f"GATE_DECISION decision=R_PREFIX_KILL epoch={epoch} text={text!r} meta={meta}")
                await self._emit_gate_debug("R_PREFIX_KILL", "R", text, meta)
                return

            log(f"GATE_DECISION decision={gate_label}_WAIT_KEEP epoch={epoch} text={text!r} meta={meta}")
            return

        # Full-utterance final routing
        # Gray-zone same-session retry escalation: if user repeats a borderline (0.20<=P(A)<0.50)
        # utterance within 10s while facing/unknown (never on 侧向旁人 or 静止 lip), accept it!
        if (not ai_speaking) and gate_label == "R":
            p_a = float(gate_scores.get("A", 0.0))
            norm_cur = strip_all_punct(text)
            engaged_vis = (vis.get("pose") != "侧向旁人") and (vis.get("lip") != "静止")
            if engaged_vis and GRAY_RETRY_MIN_PA <= p_a < 0.50 and len(norm_cur) >= 3:
                now_m = time.monotonic()
                if (
                    self.last_gray_reject is not None
                    and (now_m - self.last_gray_reject[0]) <= GRAY_RETRY_WINDOW_S
                    and is_similar_retry(self.last_gray_reject[1], norm_cur)
                ):
                    gate_label = "A"
                    reason = "A_GRAY_RETRY"
                    meta["gray_retry_prev_pa"] = self.last_gray_reject[2]
                    self.last_gray_reject = None
                else:
                    self.last_gray_reject = (now_m, norm_cur, p_a)

        if expected_gen_pair is not None and expected_gen_pair != self._current_gen_pair():
            return
        if reset_burst_on_commit and not self._is_burst_still_current(epoch, snap_voiced_seq):
            return
        if reset_burst_on_commit and self.in_speech and self.burst_epoch == epoch:
            self._reset_speech_burst()

        if gate_label == "A" and ai_speaking and is_pure_stop_command(text):
            meta["n_keyframes"] = 0
            log(f"GATE_DECISION decision=A_PURE_STOP_SILENT epoch={epoch} text={text!r} meta={meta}")
            if self.is_ai_speaking():
                await self.cancel_active_turn("pure_stop", expected_turn_id=target_turn_id)
            await self._emit_gate_debug("A_PURE_STOP_SILENT", "A", text, meta)
            self.last_gray_reject = None
            return

        keyframes = self.visual_tracker.select_keyframes(speech_start_mono or self.burst_start_mono, end_mono=speech_end_mono, max_kf=2) if (gate_label == "A" and self.video_enabled) else []
        meta["n_keyframes"] = len(keyframes)
        log(f"GATE_DECISION decision={reason} epoch={epoch} text={text!r} meta={meta}")
        await self._emit_gate_debug(reason, gate_label, text, meta)
        if gate_label != "A":
            return

        self.last_gray_reject = None
        if self.is_ai_speaking():
            await self.cancel_active_turn("barge_in", expected_turn_id=target_turn_id)

        await self.send_json({"type": "state", "state": "thinking"})
        await self.send_json({"type": "input_text", "text": text})
        await self._start_response_turn(
            wav_f32, text, keyframes, expected_replace_turn_id=target_turn_id, expected_gen_pair=expected_gen_pair,
        )

    def _is_turn_output_blocked(self, turn: TurnPlayback) -> bool:
        return self._is_turn_stale(turn)

    async def _turn_output_allowed(self, turn: TurnPlayback) -> bool:
        return not self._is_turn_output_blocked(turn)

    async def _send_turn_status(self, turn: TurnPlayback, payload: dict[str, Any]) -> None:
        await self.send_json(payload)

    def _matches_current_turn(self, expected_turn_id: int | None) -> bool:
        current_id = self.current_turn.turn_id if self.current_turn is not None else 0
        return expected_turn_id is None or current_id == expected_turn_id

    def _install_turn(self, turn: TurnPlayback) -> None:
        self.current_turn = turn

    async def _start_response_turn(
        self,
        wav_f32: np.ndarray,
        user_text: str,
        keyframes: list[str],
        *,
        speaker_snap: dict[str, Any] | None = None,
        expected_replace_turn_id: int | None = None,
        expected_gen_pair: tuple[int, int] | None = None,
        priority_tag: str = "P3",
        person_forget_gen: int | None = None,
        camera_generation: int | None = None,
        can_start: Callable[[], bool] | None = None,
    ) -> None:
        lock = getattr(self, "_turn_switch_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._turn_switch_lock = lock
        gen_pair = expected_gen_pair if expected_gen_pair is not None else self._current_gen_pair()
        async with lock:
            if self.closed or gen_pair != self._current_gen_pair() or not self._matches_current_turn(expected_replace_turn_id):
                return
            if can_start is not None and not can_start():
                return
            if self.is_ai_speaking():
                await self._cancel_active_turn_locked("superseded", expected_turn_id=expected_replace_turn_id)
            if self.closed or gen_pair != self._current_gen_pair() or (can_start is not None and not can_start()):
                return

            self.turn_counter += 1
            bb_gen, sess_gen = gen_pair
            turn = TurnPlayback(
                turn_id=self.turn_counter,
                user_text=user_text,
                reset_generation=bb_gen,
                session_reset_gen=sess_gen,
                speaker_snap=speaker_snap,
                priority_tag=priority_tag,
                person_forget_gen=person_forget_gen,
                camera_generation=camera_generation,
            )
            self._install_turn(turn)
            self._append_history_entry("user", user_text, turn_id=turn.turn_id)
            task = asyncio.create_task(self._run_turn_pipeline(turn, wav_f32, user_text, keyframes))
            turn.task = task
            self._turn_tasks.add(task)
            task.add_done_callback(self._turn_tasks.discard)

    async def _publish_turn_frame(
        self, turn: TurnPlayback, make_payload: Callable[[], dict[str, Any]],
    ) -> bool:
        async with self.ws_send_lock:
            async def _publish_current() -> bool:
                if self.ws.closed or not await self._turn_output_allowed(turn) or self.ws.closed:
                    return False
                await self.ws.send_json(self._augment_ws_payload(make_payload()))
                return True

            try:
                return await asyncio.wait_for(_publish_current(), timeout=3.0)
            except Exception:
                try:
                    await asyncio.wait_for(self.ws.close(), timeout=0.5)
                except Exception:
                    pass
                return False

    async def _send_turn_text(self, turn: TurnPlayback, txt_piece: str) -> bool:
        if not txt_piece:
            return False

        def _make_payload() -> dict[str, Any]:
            turn.spoken_text += txt_piece
            return {
                "type": "text", "text": txt_piece, "turn": turn.turn_id,
                "priority": turn.priority_tag, "reset_generation": turn.reset_generation,
            }

        return await self._publish_turn_frame(turn, _make_payload)

    async def _emit_qwen_pcm(self, turn: TurnPlayback, seq: int, pcm_bytes: bytes) -> tuple[int, bool]:
        for off in range(0, len(pcm_bytes), AUDIO_SLICE_BYTES):
            chunk = pcm_bytes[off : off + AUDIO_SLICE_BYTES]
            if not chunk:
                continue
            while (self.playout_end_mono - time.monotonic()) > PLAYOUT_MAX_LEAD_S:
                if not await self._turn_output_allowed(turn):
                    return seq, False
                await asyncio.sleep(0.04)
            b64 = base64.b64encode(chunk).decode("ascii")

            def _make_payload() -> dict[str, Any]:
                nonlocal seq
                seq += 1
                self.ack_counter += 1
                ack = self.ack_counter
                turn.last_sent_ack = ack
                dur_s = len(chunk) / (2.0 * OUT_RATE)
                self.playout_end_mono = max(time.monotonic(), self.playout_end_mono) + dur_s
                return {
                    "type": "audio", "data": b64, "rate": OUT_RATE,
                    "text": "", "turn": turn.turn_id, "priority": turn.priority_tag,
                    "seq": seq, "ack": ack, "turn_policy": "append",
                    "reset_generation": turn.reset_generation,
                }

            if not await self._publish_turn_frame(turn, _make_payload):
                return seq, False
        return seq, True

    async def _consume_qwen_response(self, turn: TurnPlayback, queue: QwenResponseQueue) -> bool:
        seq = 0
        while await self._turn_output_allowed(turn):
            try:
                event = await asyncio.wait_for(queue.get(), timeout=QWEN_RESPONSE_IDLE_S)
            except asyncio.TimeoutError as exc:
                raise asyncio.TimeoutError("Qwen response stopped before the turn completed") from exc
            if event.get("type") == "_turn_cancelled" or not await self._turn_output_allowed(turn):
                return False
            kind = event.get("type")
            if kind in ("_ws_closed", "_qwen_error"):
                raise RuntimeError(f"Qwen upstream error: {event.get('error') or 'connection closed'}")
            if kind == "response.audio_transcript.delta":
                delta = str(event.get("delta") or "")
                if delta and not await self._send_turn_text(turn, delta):
                    return False
            elif kind == "response.audio.delta":
                pcm = base64.b64decode(event.get("delta", "") or "")
                if pcm:
                    seq, emitted = await self._emit_qwen_pcm(turn, seq, pcm)
                    if not emitted:
                        return False
            elif kind == "response.audio_transcript.done":
                transcript = str(event.get("transcript") or "").strip()
                if transcript and not turn.spoken_text and not await self._send_turn_text(turn, transcript):
                    return False
            elif kind == "response.done":
                response = event.get("response") or {}
                status = str(response.get("status") or "completed").lower()
                if status in ("failed", "cancelled", "incomplete"):
                    detail = redact_secrets((response.get("status_details") or {}).get("error") or response)
                    raise RuntimeError(f"Qwen response {status}: {detail}")
                return True
        return False

    async def _wait_for_qwen_response(self, turn: TurnPlayback, queue: QwenResponseQueue) -> bool:
        reader = asyncio.create_task(self._consume_qwen_response(turn, queue))
        try:
            done, _ = await asyncio.wait(
                (reader, queue.overflow), timeout=QWEN_RESPONSE_DEADLINE_S,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if queue.overflow in done:
                raise QwenResponseLimitError("Qwen response exceeded the local data limit")
            if reader not in done:
                raise QwenResponseLimitError("Qwen response exceeded the local time limit")
            return reader.result()
        finally:
            if not reader.done():
                reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    def _can_retry_qwen_turn(self, turn: TurnPlayback, attempt: int, error: Exception) -> bool:
        return (
            attempt == 0
            and not isinstance(error, (QwenResponseLimitError, QwenTurnStale))
            and turn.last_sent_ack == 0
            and not turn.spoken_text.strip()
            and not self._is_turn_output_blocked(turn)
        )

    async def _run_turn_pipeline(self, turn: TurnPlayback, wav_f32: np.ndarray, user_text: str, keyframes: list[str]) -> None:
        try:
            pcm_in = prepare_qwen_pcm16(wav_f32)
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
                    my_attempt = self._qwen_attempt_seq
                    self._active_turn_conn_gen = cur_conn_gen
                    self._active_turn_attempt_id = my_attempt
                    self._active_turn_response_id = None
                    self._qwen_awaiting_created = True
                    self.active_turn_queue = turn_q
                    self.qwen_in_flight = True
                    self.qwen_idle_event.clear()

                    response_created_sent = False
                    turn.upstream_input_conn_gen = cur_conn_gen
                    try:
                        for off in range(0, len(pcm_in), 3200):
                            if not await self._turn_output_allowed(turn):
                                return
                            await self._qwen_send_json(
                                {
                                    "type": "input_audio_buffer.append",
                                    "audio": base64.b64encode(pcm_in[off : off + 3200]).decode("ascii"),
                                },
                                turn=turn,
                            )
                        for kf_b64 in (keyframes if self.video_enabled else ()):
                            await self._qwen_send_json(
                                {"type": "input_image_buffer.append", "image": kf_b64}, turn=turn,
                            )
                        if not await self._turn_output_allowed(turn):
                            return
                        await self._qwen_send_json({"type": "input_audio_buffer.commit"}, turn=turn)
                        has_vis_now = bool(self.video_enabled and keyframes)
                        if has_vis_now != self._qwen_has_visual or turn.speaker_snap is not None:
                            self._qwen_has_visual = has_vis_now
                            exec_pool = getattr(self.engine, "cpu_exec", None)
                            instr_turn = await self.loop.run_in_executor(
                                exec_pool, self._build_turn_qwen_instructions, has_vis_now, turn,
                            )
                            if not await self._turn_output_allowed(turn) or self._qwen_active_conn_gen != cur_conn_gen:
                                return
                            await self._qwen_send_json(
                                {
                                    "type": "session.update",
                                    "session": {"instructions": instr_turn},
                                },
                                turn=turn,
                            )
                        if not await self._turn_output_allowed(turn) or self._qwen_active_conn_gen != cur_conn_gen:
                            return
                        self._qwen_awaiting_created = True
                        await self._qwen_send_json({"type": "response.create"}, turn=turn)
                        response_created_sent = True
                    except Exception as send_exc:
                        if await self._turn_output_allowed(turn) and self._can_retry_qwen_turn(turn, attempt, send_exc):
                            log(f"Qwen send retry on turn={turn.turn_id}: {send_exc}")
                            continue
                        raise
                    finally:
                        if not response_created_sent and self._qwen_active_conn_gen == cur_conn_gen:
                            # A partial upload may remain buffered. Retire the generation before reuse.
                            self._poisoned_conn_gens.add(cur_conn_gen)
                            await self.close_upstream(only_conn_gen=cur_conn_gen, expected_attempt_id=my_attempt)

                try:
                    if not await self._wait_for_qwen_response(turn, turn_q):
                        self._abandon_qwen_attempt(cur_conn_gen, my_attempt)
                        return
                except Exception as response_exc:
                    await self.close_upstream(only_conn_gen=cur_conn_gen, expected_attempt_id=my_attempt)
                    if await self._turn_output_allowed(turn) and self._can_retry_qwen_turn(turn, attempt, response_exc):
                        log(f"Qwen response retry on turn={turn.turn_id}: {response_exc}")
                        continue
                    raise
                finally:
                    if self.active_turn_queue is turn_q:
                        self.active_turn_queue = None
                break

            if await self._turn_output_allowed(turn):
                turn.generating = False
                self._last_completed_turn_id = turn.turn_id
                if turn.last_sent_ack == 0 or self.last_played_ack >= turn.last_sent_ack:
                    self.last_turn_end_mono = time.monotonic()
                else:
                    self.last_turn_end_mono = self.playout_end_mono
                full_ans = turn.spoken_text.strip()
                if full_ans:
                    now_m = time.monotonic()
                    self._append_history_entry("assistant", full_ans, turn_id=turn.turn_id, ts_mono=now_m)
                    if turn.user_text:
                        self._append_qwen_committed("user", turn.user_text, turn_id=turn.turn_id, ts_mono=now_m)
                    self._append_qwen_committed("assistant", full_ans, turn_id=turn.turn_id, ts_mono=now_m)
                await self._send_turn_status(turn, {"type": "turn_end", "turn": turn.turn_id, "terminal": True, "reset_generation": turn.reset_generation})
        except asyncio.CancelledError:
            turn.cancel_event.set()
            turn.generating = False
            raise
        except Exception as exc:
            turn.generating = False
            if await self._turn_output_allowed(turn):
                err_safe = redact_secrets(exc)
                log(f"ERROR in turn={turn.turn_id}: {err_safe}")
                await self._send_turn_status(turn, {"type": "error", "turn": turn.turn_id, "terminal": True, "error": err_safe, "message": err_safe, "reset_generation": turn.reset_generation})
        finally:
            turn.generating = False


def create_app(engine: ModelEngine) -> web.Application:
    import hmac
    import secrets
    allow_unauth = os.environ.get("VISION_ALLOW_UNAUTH_LOCAL", "").strip().lower() in ("1", "true", "yes")
    if allow_unauth and HOST.strip().lower() not in ("127.0.0.1", "localhost", "::1"):
        raise RuntimeError(f"VISION_ALLOW_UNAUTH_LOCAL refused for non-loopback host: {HOST}")
    api_token = os.environ.get("VISION_API_TOKEN", "").strip()
    if not api_token:
        api_token = secrets.token_urlsafe(32)

    @web.middleware
    async def auth_middleware(req: web.Request, handler):
        is_local_peer = str(req.remote or "").strip() in ("127.0.0.1", "::1") and not any(
            req.headers.get(h) for h in ("X-Forwarded-For", "Forwarded", "X-Real-IP")
        )
        if req.path == "/health" or (allow_unauth and is_local_peer):
            return await handler(req)
        hdr = req.headers.get("Authorization", "")
        cand = hdr[7:].strip() if hdr.startswith("Bearer ") else (req.headers.get("X-API-Token", "") or req.query.get("token", "")).strip()
        if (not cand) or (not hmac.compare_digest(cand, api_token)):
            return web.json_response({"ok": False, "error": "unauthorized"}, status=401)
        return await handler(req)

    app = web.Application(client_max_size=16 * 1024 * 1024, middlewares=[auth_middleware])

    async def health(_req: web.Request) -> web.Response:
        free_gb = round(torch.cuda.mem_get_info(0)[0] / (1024**3), 2)
        return web.json_response(
            {
                "ok": True,
                "service": "smart-duplex-vision",
                "backend": engine.qwen_model,
                "voice": engine.qwen_voice,
                "active_sessions": len(engine.active_sessions),
                "gpu_name": torch.cuda.get_device_name(0),
                "gate_model": GATE_MODEL_DIR.name,
                "schema_version": SCHEMA_VERSION,
                "vision_onnx": ["det_500m", "2d106det"],
                "interaction_mode": "open",
                "multi_face_tracking": True,
                "silent_lip_mode": "shadow",
                "loudness_in_prompt": USE_LOUDNESS_IN_PROMPT,
                "free_vram_gb": free_gb,
            }
        )

    max_debug_inflight = max(1, int(os.environ.get("VISION_MAX_DEBUG_INFLIGHT", "2")))
    debug_inflight = [0]

    async def classify_debug(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"error": "invalid json"}, status=400)
        user_prompt = str(body.get("user_prompt") or "")
        if not user_prompt or len(user_prompt) > 8192:
            return web.json_response({"error": "invalid user_prompt"}, status=400)
        if debug_inflight[0] >= max_debug_inflight:
            return web.json_response({"ok": False, "error": "classify_debug_busy"}, status=429)
        if "ai_speaking" in body and body["ai_speaking"] is not None:
            ai_speaking = bool(body["ai_speaking"])
            is_prefix = bool(body.get("is_prefix", False))
            if is_prefix and ai_speaking:
                valid_idx = (0, 1, 2, 3)
            elif ai_speaking:
                valid_idx = (0, 1, 3)
            else:
                valid_idx = (0, 3)
        else:
            valid_idx = valid_indices_for_prompt(user_prompt)
        loop = asyncio.get_running_loop()
        debug_inflight[0] += 1
        try:
            inference = loop.run_in_executor(
                engine.fast_gpu_exec,
                lambda: engine.classify_user_prompt(user_prompt, valid_idx),
            )
        except BaseException:
            debug_inflight[0] -= 1
            raise

        def _release_inference_slot(done: asyncio.Future) -> None:
            debug_inflight[0] -= 1
            if not done.cancelled():
                done.exception()

        inference.add_done_callback(_release_inference_slot)
        try:
            best, scores, cls_ms = await asyncio.wait_for(asyncio.shield(inference), timeout=10.0)
        except asyncio.TimeoutError:
            return web.json_response({"ok": False, "error": "classify_debug_timeout"}, status=504)
        return web.json_response({"label": best, "scores": scores, "cls_ms": cls_ms, "gate": "vision-1.5b"})

    max_ws_sessions = max(1, int(os.environ.get("VISION_MAX_WS_SESSIONS", "16")))

    async def ws_handler(req: web.Request) -> web.WebSocketResponse:
        if len(engine.active_sessions) >= max_ws_sessions:
            return web.json_response({"ok": False, "error": "server_busy"}, status=503)
        ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024, heartbeat=25.0)
        await ws.prepare(req)
        loop = asyncio.get_running_loop()
        video_q = str(req.query.get("video", "0")).strip().lower() in ("1", "true", "yes")
        session = DuplexSession(ws, engine, loop, video_enabled=video_q)
        engine.active_sessions.add(session)
        log(f"WS vision session connected (video={session.video_enabled})")
        try:
            try:
                async def _watch_down_close_vis() -> None:
                    while not ws.closed and not (req.transport is not None and req.transport.is_closing()):
                        try:
                            m_pre = await ws.receive(timeout=0.15)
                            if m_pre.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR):
                                break
                        except asyncio.TimeoutError:
                            continue
                    raise ConnectionResetError("downstream WS closed during upstream init")

                t_open_v = asyncio.create_task(session.open_upstream())
                t_watch_v = asyncio.create_task(_watch_down_close_vis())
                done_uv, pend_uv = await asyncio.wait({t_open_v, t_watch_v}, return_when=asyncio.FIRST_COMPLETED)
                for ptv in pend_uv:
                    ptv.cancel()
                await asyncio.gather(*pend_uv, return_exceptions=True)
                for dtv in done_uv:
                    dtv.result()
            except BaseException as exc:
                if isinstance(exc, Exception):
                    err_safe = redact_secrets(exc)
                    log(f"ERROR opening Qwen upstream session: {err_safe}")
                    err_msg = f"Qwen upstream unavailable: {err_safe}"
                    try:
                        await session.send_json({"type": "error", "error": err_msg, "message": err_msg})
                    except Exception:
                        pass
                    try:
                        await ws.close()
                    except Exception:
                        pass
                    return ws
                raise

            await session.send_json(
                {
                    "type": "ready",
                    "model": "smart-duplex-vision",
                    "backend": engine.qwen_model,
                    "voice": engine.qwen_voice,
                    "gate_variant": SCHEMA_VERSION,
                    "input_rate": IN_RATE,
                    "output_rate": OUT_RATE,
                    "video": session.video_enabled,
                    "interaction_mode": "open",
                    "input_chunk_ms": 20.0,
                    "native_only": True,
                    "playback_start_buffer_ms": 180,
                    "playback_min_lead_ms": 0,
                    "playback_rebuffer_ms": 0,
                }
            )
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    await session.feed_pcm_bytes(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    try:
                        payload = json.loads(msg.data)
                    except Exception:
                        continue
                    if not isinstance(payload, dict):
                        continue
                    mtype = payload.get("type")
                    if mtype == "video":
                        if session.video_enabled:
                            data_b64 = str(payload.get("data") or "")
                            if data_b64:
                                try:
                                    raw_jpg = base64.b64decode(data_b64, validate=True)
                                    if len(raw_jpg) <= 260 * 1024 and raw_jpg.startswith(b"\xff\xd8"):
                                        session.schedule_video_frame(data_b64, raw_jpg)
                                except Exception:
                                    pass
                    elif mtype == "played":
                        try:
                            session.last_played_ack = max(session.last_played_ack, int(payload.get("ack", 0)))
                            t = session.current_turn
                            if (
                                t is not None
                                and not t.generating
                                and not t.cancel_event.is_set()
                                and t.last_sent_ack > 0
                                and session.last_played_ack >= t.last_sent_ack
                            ):
                                now_m = time.monotonic()
                                session.last_turn_end_mono = now_m
                                session.playout_end_mono = min(session.playout_end_mono, now_m)
                        except (TypeError, ValueError):
                            pass
                    elif mtype == "stop":
                        await session.cancel_active_turn("client_stop")
                        break
                elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR):
                    break
        finally:
            session.closed = True
            engine.active_sessions.discard(session)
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
            wait_tasks = list({*session._turn_tasks, *session._cancel_tasks, *session._vision_tasks, *session._pending_tasks})
            if session.pending_task and session.pending_task not in wait_tasks:
                wait_tasks.append(session.pending_task)
            if wait_tasks:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*wait_tasks, return_exceptions=True),
                        timeout=3.0,
                    )
                except asyncio.TimeoutError:
                    for tk in wait_tasks:
                        if not tk.done():
                            tk.cancel()
                    await asyncio.gather(*wait_tasks, return_exceptions=True)
            await session.close_upstream()
            engine.active_sessions.discard(session)
            log("WS vision session disconnected")
        return ws

    app.router.add_get("/health", health)
    app.router.add_post("/classify_debug", classify_debug)
    app.router.add_get("/ws", ws_handler)
    return app


def main() -> None:
    engine = ModelEngine()
    app = create_app(engine)
    log(f"Starting smart-duplex-vision HTTP/WS server on http://{HOST}:{PORT}")
    web.run_app(app, host=HOST, port=PORT, access_log=None)


if __name__ == "__main__":
    main()
