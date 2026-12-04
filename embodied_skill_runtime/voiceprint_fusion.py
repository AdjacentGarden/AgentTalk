"""P0 Visual-Supervised Voiceprint (CAM++), F0 Pitch, Sliding-Window De-Overlapping,
Short-Utterance Stitching, Bayesian Audio-Visual ASD Fusion & Personal Δhf_ratio Orientation.

Pure-stdlib importable (numpy/torchaudio/onnxruntime are optional at import time) so
lightweight CI hosts run all fusion logic deterministically while A800 loads the real
`/data0/rundong/voice-lab/models/lychee/token2wav/campplus.onnx` (CPU ~10-15ms, 0 GPU VRAM).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import statistics
import threading
import time
from typing import Any, Callable, Optional, Sequence

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover
    ort = None  # type: ignore

try:
    import torch
    import torchaudio
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    torchaudio = None  # type: ignore

from .world_memory import SessionWriteFence, WorldGraphStore, _cosine_vec, _l2_normalize_vec


DEFAULT_CAMPPLUS_PATH = Path(os.environ.get("CAMPPLUS_ONNX_PATH", str(Path(__file__).resolve().parent.parent / "models/voiceprint/campplus.onnx")))
_MIN_ENROLLMENT_VOICE_SIMILARITY = 0.44
_COMPETING_VOICE_SIMILARITY = 0.48
_COMPETING_VOICE_MARGIN = 0.06


def _to_float_list(pcm: Sequence[float] | Any) -> list[float]:
    if np is not None and isinstance(pcm, np.ndarray):
        return pcm.astype(np.float32).ravel().tolist()
    return [float(x) for x in pcm]


def extract_voiced_core(
    pcm_f32: Sequence[float] | Any,
    *,
    sr: int = 16000,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
    min_abs_rms: float = 0.008,
    rel_p90_ratio: float = 0.22,
) -> tuple[Any, float, list[tuple[float, float]]]:
    """Strip leading/trailing silence & dead pauses, keeping active voiced speech frames.

    Returns `(voiced_pcm, voiced_dur_s, active_intervals_s)`.
    """
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    hop_len = max(1, int(sr * hop_ms / 1000.0))

    if np is not None:
        arr = np.asarray(pcm_f32, dtype=np.float32).ravel()
        n = len(arr)
        if n < frame_len:
            return arr, round(n / float(sr), 3), []
        n_frames = 1 + (n - frame_len) // hop_len
        rms_vals = np.empty(n_frames, dtype=np.float32)
        for i in range(n_frames):
            seg = arr[i * hop_len : i * hop_len + frame_len]
            rms_vals[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        p90 = float(np.percentile(rms_vals, 90)) if n_frames >= 3 else float(np.max(rms_vals))
        thr = max(float(min_abs_rms), float(rel_p90_ratio) * p90)
        keep_mask = rms_vals >= thr
        if not np.any(keep_mask):
            return np.zeros(0, dtype=np.float32), 0.0, []
        # Bridge tiny 1-frame (<20ms) stop-consonant dips so phonemes stay natural
        for i in range(1, n_frames - 1):
            if (not keep_mask[i]) and keep_mask[i - 1] and keep_mask[i + 1]:
                keep_mask[i] = True

        # Build contiguous intervals and extract exact non-overlapping sample slices
        intervals: list[tuple[float, float]] = []
        slices: list[np.ndarray] = []
        i = 0
        while i < n_frames:
            if not keep_mask[i]:
                i += 1
                continue
            j = i
            while j < n_frames and keep_mask[j]:
                j += 1
            s_idx = i * hop_len
            e_idx = min(n, (j - 1) * hop_len + frame_len)
            intervals.append((round(s_idx / float(sr), 3), round(e_idx / float(sr), 3)))
            slices.append(arr[s_idx:e_idx])
            i = j
        voiced = np.concatenate(slices) if slices else np.zeros(0, dtype=np.float32)
        return voiced, round(len(voiced) / float(sr), 3), intervals

    # Pure-Python fallback
    arr_l = _to_float_list(pcm_f32)
    n = len(arr_l)
    if n < frame_len:
        return arr_l, round(n / float(sr), 3), []
    n_frames = 1 + (n - frame_len) // hop_len
    rms_l: list[float] = []
    for i in range(n_frames):
        seg = arr_l[i * hop_len : i * hop_len + frame_len]
        rms_l.append(math.sqrt(sum(x * x for x in seg) / frame_len + 1e-12))
    sorted_r = sorted(rms_l)
    p90 = sorted_r[int(0.90 * (len(sorted_r) - 1))]
    thr = max(float(min_abs_rms), float(rel_p90_ratio) * p90)
    keep = [r >= thr for r in rms_l]
    for i in range(1, n_frames - 1):
        if (not keep[i]) and keep[i - 1] and keep[i + 1]:
            keep[i] = True
    intervals_l: list[tuple[float, float]] = []
    out_samples: list[float] = []
    i = 0
    while i < n_frames:
        if not keep[i]:
            i += 1
            continue
        j = i
        while j < n_frames and keep[j]:
            j += 1
        s_idx = i * hop_len
        e_idx = min(n, (j - 1) * hop_len + frame_len)
        intervals_l.append((round(s_idx / float(sr), 3), round(e_idx / float(sr), 3)))
        out_samples.extend(arr_l[s_idx:e_idx])
        i = j
    return out_samples, round(len(out_samples) / float(sr), 3), intervals_l


def estimate_pitch_f0_hz(
    pcm_f32: Sequence[float] | Any,
    *,
    sr: int = 16000,
    fmin_hz: float = 65.0,
    fmax_hz: float = 420.0,
) -> Optional[float]:
    """Fast autocorrelation pitch F0 estimator (~1ms) accurate even on 0.3s short utterances."""
    frame_len = max(256, int(sr * 0.032))  # 32ms -> 512 samples
    hop_len = max(128, int(sr * 0.016))    # 16ms
    min_lag = max(2, int(sr / float(fmax_hz)))
    max_lag = min(frame_len - 2, int(sr / float(fmin_hz)))
    if min_lag >= max_lag:
        return None

    f0_samples: list[float] = []
    if np is not None:
        arr = np.asarray(pcm_f32, dtype=np.float32).ravel()
        if len(arr) < frame_len:
            return None
        n_frames = 1 + (len(arr) - frame_len) // hop_len
        # Cap at 60 frames (~1s evenly sampled) for sub-2ms latency even on 10s utterances
        step = max(1, n_frames // 60)
        for i in range(0, n_frames, step):
            seg = arr[i * hop_len : i * hop_len + frame_len]
            seg = seg - float(np.mean(seg))
            energy = float(np.dot(seg, seg))
            if energy < 1e-4:
                continue
            # Fast FFT autocorrelation
            nfft = 1 << (2 * frame_len - 1).bit_length()
            spec = np.fft.rfft(seg, n=nfft)
            acf = np.fft.irfft(spec * np.conj(spec), n=nfft)[: max_lag + 1]
            if acf[0] <= 1e-9:
                continue
            acf_norm = acf / acf[0]
            window = acf_norm[min_lag : max_lag + 1]
            best_rel = int(np.argmax(window))
            best_val = float(window[best_rel])
            if best_val >= 0.45:
                lag = min_lag + best_rel
                # Parabolic interpolation around peak
                if min_lag < lag < max_lag:
                    y0, y1, y2 = float(acf_norm[lag - 1]), float(acf_norm[lag]), float(acf_norm[lag + 1])
                    denom = 2.0 * (y0 - 2.0 * y1 + y2)
                    if abs(denom) > 1e-9:
                        lag = lag + max(-0.5, min(0.5, (y0 - y2) / denom))
                f0 = float(sr) / float(lag)
                if fmin_hz <= f0 <= fmax_hz:
                    f0_samples.append(f0)
    else:
        arr_l = _to_float_list(pcm_f32)
        if len(arr_l) < frame_len:
            return None
        n_frames = 1 + (len(arr_l) - frame_len) // hop_len
        step = max(1, n_frames // 20)
        for i in range(0, n_frames, step):
            seg = arr_l[i * hop_len : i * hop_len + frame_len]
            mean_s = sum(seg) / frame_len
            seg = [x - mean_s for x in seg]
            e0 = sum(x * x for x in seg)
            if e0 < 1e-4:
                continue
            best_lag = -1
            best_corr = 0.0
            for lag in range(min_lag, max_lag + 1):
                c = sum(seg[k] * seg[k + lag] for k in range(frame_len - lag)) / e0
                if c > best_corr:
                    best_corr = c
                    best_lag = lag
            if best_lag > 0 and best_corr >= 0.45:
                f0 = float(sr) / float(best_lag)
                if fmin_hz <= f0 <= fmax_hz:
                    f0_samples.append(f0)

    if len(f0_samples) < 2:
        return None
    return round(float(statistics.median(f0_samples)), 1)


def _compute_kaldi_fbank80(pcm_f32: Any, sr: int = 16000) -> Any:
    """Compute 80-dim utterance-mean-normalized Kaldi FBank [1, T, 80] matching campplus.onnx."""
    if np is None:
        raise RuntimeError("numpy is required for FBank feature extraction")
    arr = np.asarray(pcm_f32, dtype=np.float32).ravel()
    if len(arr) < int(sr * 0.15):
        return None
    if torch is not None and torchaudio is not None:
        wav_t = torch.from_numpy(arr).unsqueeze(0)
        feat = torchaudio.compliance.kaldi.fbank(
            wav_t,
            num_mel_bins=80,
            sample_frequency=float(sr),
            frame_length=25.0,
            frame_shift=10.0,
            dither=0.0,
        )
        feat = feat - feat.mean(dim=0, keepdim=True)
        return feat.unsqueeze(0).numpy().astype(np.float32)

    # Pure-NumPy 80-bin log-Mel fallback (only used if torchaudio is absent)
    frame_len = int(sr * 0.025)
    hop_len = int(sr * 0.010)
    nfft = 512
    n_frames = max(0, 1 + (len(arr) - frame_len) // hop_len)
    if n_frames < 5:
        return None
    win = np.hanning(frame_len).astype(np.float32)
    frames = np.stack([arr[i * hop_len : i * hop_len + frame_len] * win for i in range(n_frames)], axis=0)
    pow_spec = (np.abs(np.fft.rfft(frames, n=nfft)) ** 2).astype(np.float32)
    # Build 80-bin Mel filterbank (20Hz .. sr/2)
    def _hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)
    def _mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    mels = np.linspace(_hz_to_mel(20.0), _hz_to_mel(sr * 0.5), 82)
    bins = np.floor((nfft + 1) * np.array([_mel_to_hz(float(m)) for m in mels]) / sr).astype(int)
    fb = np.zeros((80, nfft // 2 + 1), dtype=np.float32)
    for m in range(1, 81):
        l, c, r = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if c > l:
            fb[m - 1, l:c] = np.linspace(0.0, 1.0, c - l, endpoint=False)
        if r > c:
            fb[m - 1, c:r] = np.linspace(1.0, 0.0, r - c, endpoint=False)
    mel_e = np.log(np.maximum(pow_spec @ fb.T, 1e-10))
    mel_e = mel_e - np.mean(mel_e, axis=0, keepdims=True)
    return mel_e[None, :, :].astype(np.float32)


class VoiceprintEngine:
    """CPU ONNX 3D-Speaker CAM++ voiceprint extractor (0 GPU VRAM, ~10-15ms per utterance)."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_CAMPPLUS_PATH,
        *,
        num_threads: int = 2,
        embed_fn: Optional[Callable[[Any, int], Optional[list[float]]]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self._embed_fn = embed_fn
        self._sess = None
        self._in_name = "input"
        self._lock = threading.Lock()

        if embed_fn is None and ort is not None and np is not None and self.model_path.exists():
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.intra_op_num_threads = int(num_threads)
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sess = ort.InferenceSession(
                str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"]
            )
            self._in_name = self._sess.get_inputs()[0].name
            # Warmup
            dummy = np.zeros((1, 80, 80), dtype=np.float32)
            _ = self._sess.run(None, {self._in_name: dummy})

    @property
    def available(self) -> bool:
        return self._embed_fn is not None or self._sess is not None

    def extract_embedding(
        self,
        pcm_f32: Sequence[float] | Any,
        *,
        sr: int = 16000,
        apply_vad_trim: bool = True,
    ) -> dict[str, Any]:
        """Extract 192-dim L2-normalized CAM++ embedding + voiced duration + F0 pitch."""
        t0 = time.perf_counter()
        if apply_vad_trim:
            voiced, voiced_dur, intervals = extract_voiced_core(pcm_f32, sr=sr)
        else:
            voiced = pcm_f32
            voiced_dur = round(len(pcm_f32) / float(sr), 3)
            intervals = [(0.0, voiced_dur)] if voiced_dur > 0 else []

        f0_hz = estimate_pitch_f0_hz(voiced, sr=sr) if voiced_dur >= 0.22 else None
        emb: Optional[list[float]] = None

        if voiced_dur >= 0.35 and self.available:
            if self._embed_fn is not None:
                raw = self._embed_fn(voiced, sr)
                emb = _l2_normalize_vec(raw) if raw else None
            elif self._sess is not None:
                try:
                    feat = _compute_kaldi_fbank80(voiced, sr=sr)
                    if feat is not None and feat.shape[1] >= 15:
                        with self._lock:
                            out = self._sess.run(None, {self._in_name: np.ascontiguousarray(feat)})[0][0]
                        emb = _l2_normalize_vec(out.tolist())
                except Exception:
                    emb = None

        return {
            "embedding": emb,
            "voiced_pcm": voiced,
            "voiced_dur_s": voiced_dur,
            "f0_hz": f0_hz,
            "intervals": intervals,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def extract_deoverlapped_slices(
    pcm_f32: Sequence[float] | Any,
    *,
    sr: int = 16000,
    speech_start_mono: float,
    lip_timeline: list[dict[str, Any]],
    win_s: float = 0.55,
    hop_s: float = 0.25,
) -> dict[str, Any]:
    """0.55s sliding-window lip-aligned de-overlapping for partial overlap speech.

    `lip_timeline` items: `{"ts": float, "active_ids": list[str]}` (per visual frame).
    Returns:
      - `solo_audio_by_track`: `{track_id: concatenated_non_overlap_pcm}`
      - `solo_dur_by_track`: `{track_id: total_solo_seconds}`
      - `overlap_ratio`: fraction of active windows where >=2 mouths were simultaneously moving
    """
    n_samples = len(pcm_f32)
    total_dur = n_samples / float(sr)
    if total_dur < 0.35 or not lip_timeline:
        return {"solo_audio_by_track": {}, "solo_dur_by_track": {}, "overlap_ratio": 0.0, "covered_wins": 0, "total_wins": 0, "coverage_ratio": 0.0, "distinct_active_tids": []}

    win_n = int(win_s * sr)
    hop_n = max(1, int(hop_s * sr))
    n_wins = max(1, 1 + max(0, n_samples - win_n) // hop_n)
    timeline = sorted(
        ((float(frame["ts"]), tuple(map(str, frame.get("active_ids") or ()))) for frame in lip_timeline),
        key=lambda frame: frame[0],
    )

    solo_ranges: dict[str, list[tuple[int, int]]] = {}
    overlap_wins = 0
    active_wins = 0
    total_wins = 0
    covered_wins = 0
    distinct_active_tids: set[str] = set()

    for w in range(n_wins):
        s_i = w * hop_n
        e_i = min(n_samples, s_i + win_n)
        if (e_i - s_i) < int(0.30 * sr):
            continue
        total_wins += 1
        t0 = float(speech_start_mono) + s_i / float(sr)
        t1 = float(speech_start_mono) + e_i / float(sr)
        frames_in = [(ts, tids) for ts, tids in timeline if (t0 - 0.10) <= ts <= (t1 + 0.10)]
        if not frames_in:
            continue
        counts: dict[str, int] = {}
        for _, tids in frames_in:
            for tid in set(tids):
                counts[tid] = counts.get(tid, 0) + 1
                distinct_active_tids.add(tid)
        if not counts:
            continue
        covered_wins += 1
        active_wins += 1
        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        simultaneous = any(t0 <= ts <= t1 and len(tids) > 1 for ts, tids in frames_in)
        if simultaneous or (len(ranked) >= 2 and ranked[1][1] >= max(1, int(0.5 * ranked[0][1]))):
            overlap_wins += 1
            continue
        sole_tid = ranked[0][0]
        solo_ranges.setdefault(sole_tid, []).append((s_i, e_i))

    # Exclude observed overlap from all solo claims. Bound each mixed observation by
    # its neighboring frames and at most one analysis hop on either side.
    boundaries: dict[int, list[tuple[Optional[str], int]]] = {}
    hop_duration = hop_n / float(sr)
    for i, (ts, tids) in enumerate(timeline):
        if len(tids) < 2:
            continue
        left = max(ts - hop_duration, timeline[i - 1][0]) if i > 0 else ts - hop_duration
        right = min(ts + hop_duration, timeline[i + 1][0]) if i + 1 < len(timeline) else ts + hop_duration
        start = max(0, math.floor((left - speech_start_mono) * sr))
        end = min(n_samples, math.ceil((right - speech_start_mono) * sr))
        if start < end:
            boundaries.setdefault(start, []).append((None, 1))
            boundaries.setdefault(end, []).append((None, -1))

    # Overlapping solo claims by different tracks are also ambiguous.
    for tid, ranges in solo_ranges.items():
        for start, end in ranges:
            boundaries.setdefault(start, []).append((tid, 1))
            boundaries.setdefault(end, []).append((tid, -1))
    active: dict[Optional[str], int] = {}
    exclusive_ranges: dict[str, list[tuple[int, int]]] = {}
    previous = 0
    for sample, changes in sorted(boundaries.items()):
        claimant = next(iter(active)) if len(active) == 1 else None
        if previous < sample and claimant is not None:
            ranges = exclusive_ranges.setdefault(claimant, [])
            if ranges and ranges[-1][1] == previous:
                ranges[-1] = (ranges[-1][0], sample)
            else:
                ranges.append((previous, sample))
        for tid, delta in changes:
            count = active.get(tid, 0) + delta
            if count:
                active[tid] = count
            else:
                del active[tid]
        previous = sample

    solo_audio: dict[str, Any] = {}
    solo_dur: dict[str, float] = {}
    numpy_pcm = np is not None and isinstance(pcm_f32, np.ndarray)
    pcm = pcm_f32 if numpy_pcm else _to_float_list(pcm_f32)
    for tid, ranges in exclusive_ranges.items():
        if numpy_pcm:
            cat = np.concatenate([pcm[start:end] for start, end in ranges])
        else:
            cat = []
            for start, end in ranges:
                cat.extend(pcm[start:end])
        solo_audio[tid] = cat
        solo_dur[tid] = round(len(cat) / float(sr), 3)

    return {
        "solo_audio_by_track": solo_audio,
        "solo_dur_by_track": solo_dur,
        "overlap_ratio": round(overlap_wins / float(max(active_wins, 1)), 3),
        "covered_wins": covered_wins,
        "total_wins": total_wins,
        "coverage_ratio": round(covered_wins / float(max(total_wins, 1)), 3),
        "distinct_active_tids": sorted(distinct_active_tids),
    }


class ShortUtteranceStitcher:
    """Accumulates short visually-locked solo speech snippets per speaker (15s TTL)
    until >= 1.5s of clean voiced audio is collected, then yields a stitched virtual long utterance!
    """

    def __init__(self, *, target_dur_s: float = 1.5, ttl_s: float = 15.0, sr: int = 16000) -> None:
        self.target_dur_s = float(target_dur_s)
        self.ttl_s = float(ttl_s)
        self.sr = int(sr)
        self._buffers: dict[str, list[tuple[float, Any]]] = {}
        self._lock = threading.Lock()

    def push_and_maybe_stitch(
        self,
        speaker_key: str,
        voiced_pcm: Any,
        *,
        now_mono: Optional[float] = None,
    ) -> Optional[Any]:
        key = str(speaker_key or "").strip()
        if not key or len(voiced_pcm) < int(0.25 * self.sr):
            return None
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            buf = self._buffers.get(key, [])
            cutoff = now - self.ttl_s
            buf = [(ts, seg) for ts, seg in buf if ts >= cutoff]
            buf.append((now, voiced_pcm))
            total_len = sum(len(seg) for _, seg in buf)
            if total_len >= int(self.target_dur_s * self.sr):
                if np is not None and any(isinstance(seg, np.ndarray) for _, seg in buf):
                    stitched = np.concatenate([np.asarray(seg, dtype=np.float32).ravel() for _, seg in buf])
                else:
                    stitched = []
                    for _, seg in buf:
                        stitched.extend(_to_float_list(seg))
                self._buffers.pop(key, None)
                return stitched
            self._buffers[key] = buf[-6:]
            if len(self._buffers) > 24:
                oldest = min(self._buffers.items(), key=lambda kv: kv[1][-1][0] if kv[1] else 0.0)[0]
                self._buffers.pop(oldest, None)
            return None

    def clear(self, speaker_key: Optional[str] = None) -> None:
        with self._lock:
            if speaker_key is None:
                self._buffers.clear()
            else:
                self._buffers.pop(str(speaker_key), None)


class AudioVisualIdentityFusion:
    """Combines Visual Tracker V2 + CAM++ Voiceprint + F0 Pitch + Personal Δhf_ratio Baseline.

    Key properties:
      - Zero mandatory pre-registration: builds anonymous session voiceprints automatically
        whenever visual ASD locks a solo speaker, and migrates them cleanly when user gives a name.
      - Closed-set Bayesian Log-Odds Fusion: resolves short utterances and 2-person lip ambiguity
        by fusing visual lip activity + in-view voiceprint + F0 pitch compatibility.
      - Overlap resilience: runs 0.55s lip-aligned sliding windows when overlap is detected so
        partial overlaps still enroll clean solo slices without poisoning templates.
      - Personal Δhf_ratio acoustic orientation: subtracts individual vocal timbre to detect
        mouth-away vs mouth-frontal direct sound even when far-field vision degrades to LOW!
    """

    def __init__(
        self,
        *,
        wg: Optional[WorldGraphStore] = None,
        vp_engine: Optional[VoiceprintEngine] = None,
        sr: int = 16000,
    ) -> None:
        self.wg = wg
        self.vp_engine = vp_engine
        self.sr = int(sr)
        self.stitcher = ShortUtteranceStitcher(target_dur_s=1.5, ttl_s=15.0, sr=sr)
        self._lock = threading.Lock()
        # Session anonymous acoustic store: anon_id -> {voice_centroids, f0_mean, f0_var, hf_frontal, rms_frontal, acoustic_samples}
        self._anon_voice: dict[str, dict[str, Any]] = {}
        self._last_engaged_speaker_key: str = ""
        self._last_engaged_speaker_name: str = ""
        self._session_gen: int = 0

    def _update_anon_voice_locked(
        self,
        anon_id: str,
        *,
        voice_emb: Optional[list[float]] = None,
        f0_hz: Optional[float] = None,
        frontal_hf: Optional[float] = None,
        frontal_rms: Optional[float] = None,
    ) -> None:
        if not anon_id:
            return
        now_m = time.monotonic()
        stale_keys = [k for k, v in self._anon_voice.items() if (now_m - float(v.get("last_ts") or 0.0)) > 1800.0]
        for k in stale_keys:
            self._anon_voice.pop(k, None)
        rec = self._anon_voice.setdefault(
            anon_id,
            {"voice_centroids": [], "f0_mean": 0.0, "f0_var": 225.0, "hf_frontal": 0.0, "rms_frontal": 0.0, "acoustic_samples": 0, "last_ts": now_m},
        )
        rec["last_ts"] = now_m
        while len(self._anon_voice) > 24:
            oldest_k = min(self._anon_voice.items(), key=lambda kv: float(kv[1].get("last_ts") or 0.0))[0]
            if oldest_k == anon_id and len(self._anon_voice) > 1:
                break
            self._anon_voice.pop(oldest_k, None)
        if voice_emb:
            rec["voice_centroids"] = WorldGraphStore._merge_centroids(
                rec["voice_centroids"], voice_emb, max_centroids=5, merge_cos=0.80, ema_alpha=0.22
            )
        if f0_hz is not None and 55.0 <= f0_hz <= 480.0:
            if rec["f0_mean"] <= 0.0:
                rec["f0_mean"] = f0_hz
                rec["f0_var"] = 225.0
            else:
                diff = f0_hz - rec["f0_mean"]
                rec["f0_mean"] = 0.78 * rec["f0_mean"] + 0.22 * f0_hz
                rec["f0_var"] = max(64.0, min(2500.0, 0.78 * rec["f0_var"] + 0.22 * diff * diff))
        if frontal_hf is not None and 0.0 < frontal_hf < 1.0:
            if rec["hf_frontal"] <= 0.0 or rec["acoustic_samples"] == 0:
                rec["hf_frontal"] = frontal_hf
            else:
                rec["hf_frontal"] = 0.78 * rec["hf_frontal"] + 0.22 * frontal_hf
            rec["acoustic_samples"] += 1
            if frontal_rms is not None and -60.0 <= frontal_rms <= 0.0:
                rec["rms_frontal"] = frontal_rms if rec["rms_frontal"] == 0.0 else (0.78 * rec["rms_frontal"] + 0.22 * frontal_rms)

    def evict_anon_voice(self, anon_id: str) -> None:
        if not anon_id:
            return
        with self._lock:
            self._anon_voice.pop(str(anon_id), None)
            self.stitcher.clear(str(anon_id))

    def evict_forgotten_persons(self, person_ids: Sequence[str], anon_ids: set[str]) -> None:
        keys = set(person_ids) | anon_ids
        with self._lock:
            self._session_gen += 1
            for key in keys:
                self._anon_voice.pop(key, None)
                self.stitcher.clear(key)
            if self._last_engaged_speaker_key in keys:
                self._last_engaged_speaker_key = ""
                self._last_engaged_speaker_name = ""

    def get_anon_voice_profile(self, anon_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            rec = self._anon_voice.get(str(anon_id or ""))
            return dict(rec) if rec else None

    def migrate_anon_voice_to_person(
        self,
        anon_id: str,
        person_id: str,
        *,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_mem_reset_gen: Optional[int] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> bool:
        """Consume anonymous voiceprints when the subject is explicitly registered."""
        if self.wg is None or not anon_id or anon_id.startswith("unemb_") or not person_id:
            return False
        with self._lock:
            rec = self._anon_voice.pop(anon_id, None)
            self.stitcher.clear(anon_id)
            self._session_gen += 1
        if not rec:
            return False
        centroids = list(rec.get("voice_centroids") or [])
        f0 = rec["f0_mean"] if rec["f0_mean"] > 0.0 else None
        frontal_hf = rec["hf_frontal"] if rec["acoustic_samples"] > 0 else None
        frontal_rms = rec["rms_frontal"] if rec["acoustic_samples"] > 0 else None
        if not centroids and (f0 is not None or frontal_hf is not None):
            centroids = [None]
        wrote = False
        for centroid in centroids:
            updated = self._enroll_voice_for_person(
                {"person_id": person_id},
                centroid, f0, frontal_hf, frontal_rms,
                caller_role=caller_role,
                caller_principal_id=caller_principal_id,
                expected_mem_reset_gen=expected_mem_reset_gen,
                session_write_fence=session_write_fence,
            )
            wrote = wrote or updated
        return wrote

    def _voice_evidence_is_consistent(
        self,
        person_id: str,
        sample: Optional[list[float]],
        caller_role: str,
        caller_principal_id: str,
    ) -> bool:
        """Use embedding similarity alone for automatic enrollment into a durable profile."""
        if not person_id or self.wg is None:
            return True
        profile = self.wg.get_person_acoustic_profile(person_id)
        if not profile:
            return False
        has_template = bool(profile.get("voice_centroid_count"))
        if not sample:
            return not has_template
        if not all(math.isfinite(value) for value in sample):
            return False
        visible_ids = None
        if str(caller_role or "admin").strip().lower() != "admin":
            visible_ids = sorted(self.wg.resolve_owned_person_ids(caller_principal_id))
            if person_id not in visible_ids:
                return False
        scores = self.wg.score_voice_candidates(sample, candidate_person_ids=visible_ids)
        target_similarity = next((item["voice_sim"] for item in scores if item["person_id"] == person_id), None)
        if has_template and (target_similarity is None or target_similarity < _MIN_ENROLLMENT_VOICE_SIMILARITY):
            return False
        if scores and scores[0]["person_id"] != person_id:
            competitor_similarity = scores[0]["voice_sim"]
            if competitor_similarity >= _COMPETING_VOICE_SIMILARITY and (
                target_similarity is None or competitor_similarity - target_similarity >= _COMPETING_VOICE_MARGIN
            ):
                return False
        return True

    def _score_in_view_person(
        self,
        person: dict[str, Any],
        voice_emb: Optional[list[float]],
        f0_hz: Optional[float],
        dur_s: float,
    ) -> tuple[Optional[float], Optional[float], Optional[dict[str, Any]]]:
        """Return `(combined_acoustic_score, voice_sim, acoustic_profile)` for one in-view person."""
        pid = str(person.get("person_id") or "")
        aid = str(person.get("anon_id") or person.get("track_id") or "")
        if pid and self.wg is not None:
            scored = self.wg.score_voice_candidates(
                voice_emb, f0_hz=f0_hz, candidate_person_ids=[pid], dur_s=dur_s
            )
            prof = self.wg.get_person_acoustic_profile(pid)
            if scored:
                return scored[0]["combined_score"], scored[0]["voice_sim"], prof
            return None, None, prof

        rec = self.get_anon_voice_profile(aid)
        if not rec:
            return None, None, None
        f0_w = 0.22 if dur_s < 1.2 else 0.12
        v_cents = rec.get("voice_centroids") or []
        v_sim = max((_cosine_vec(voice_emb, c) for c in v_cents), default=None) if (voice_emb and v_cents) else None
        p_f0 = float(rec.get("f0_mean") or 0.0)
        p_var = max(144.0, float(rec.get("f0_var") or 225.0))
        f0_compat = None
        if f0_hz is not None and 55.0 <= f0_hz <= 480.0 and p_f0 > 0.0:
            z2 = ((f0_hz - p_f0) ** 2) / (2.0 * max(p_var, 400.0))
            f0_compat = 2.0 * math.exp(-min(z2, 8.0)) - 1.0
        if v_sim is None and f0_compat is None:
            return None, None, rec
        if v_sim is not None and f0_compat is not None:
            comb = (1.0 - f0_w) * v_sim + f0_w * f0_compat
        elif v_sim is not None:
            comb = v_sim
        else:
            comb = 0.35 * float(f0_compat)
        return round(float(comb), 4), (round(float(v_sim), 4) if v_sim is not None else None), rec

    @staticmethod
    def _evaluate_personal_hf_orientation(
        profile: Optional[dict[str, Any]],
        cur_hf_ratio: Optional[float],
    ) -> tuple[str, Optional[float], Optional[float]]:
        """Compare utterance hf_ratio against this speaker's personal frontal DRR baseline.

        Returns `(hint: 'frontal'|'off_axis'|'neutral', delta_hf, rel_hf)`.
        """
        if not profile or cur_hf_ratio is None or float(cur_hf_ratio) <= 0.0:
            return "neutral", None, None
        n_ac = int(profile.get("acoustic_samples") or 0)
        base_hf = float(profile.get("hf_ratio_frontal") or profile.get("hf_frontal") or 0.0)
        if n_ac < 2 or base_hf <= 1e-4:
            return "neutral", None, None
        delta = round(float(cur_hf_ratio) - base_hf, 5)
        rel = round(float(cur_hf_ratio) / base_hf, 3)
        if rel <= 0.62:
            return "off_axis", delta, rel
        if rel >= 0.88:
            return "frontal", delta, rel
        return "neutral", delta, rel

    def fuse_utterance(
        self,
        *,
        pcm_f32: Sequence[float] | Any,
        vis_summary: dict[str, Any],
        hf_ratio: Optional[float] = None,
        eff_rms_dbfs: Optional[float] = None,
        snr_db: float = 15.0,
        speech_start_mono: Optional[float] = None,
        pcm_start_mono: Optional[float] = None,
        lip_timeline: Optional[list[dict[str, Any]]] = None,
        now_mono: Optional[float] = None,
        apply_writes: bool = True,
        caller_role: str = "admin",
        caller_principal_id: str = "",
    ) -> dict[str, Any]:
        """Run full P0 audio-visual fusion, sliding-window de-overlap, stitching, and personal Δhf_ratio check.

        Returns enriched copy of `vis_summary` with:
          - Upgraded `active_speaker` & `pose` / `lip` when voiceprint arbitrates multi-face ambiguity or off-camera
          - `voice_match`: diagnostic dict (`voiced_dur_s`, `f0_hz`, `source`, `voice_sim`, `overlap_ratio`, `stitched_enrolled`)
          - `acoustic_facing_hint`: `'frontal' | 'off_axis' | 'neutral'`
          - `delta_hf_ratio` / `rel_hf_ratio`
          - `speaker_switched`: bool (True if speaker differs from last active-engaged speaker!)
          - Refreshed `scene_card` reflecting voice-locked speaker!
        """
        from .visual_perception_v2 import format_scene_identity_card

        with self._lock:
            snap_sgen = self._session_gen
        out = dict(vis_summary)
        people = [dict(p) for p in (vis_summary.get("people") or [])]
        out["people"] = people
        pending_writes: list[tuple[Any, ...]] = []
        complete_face_detections = bool(vis_summary.get("_face_detection_complete", True))

        def _record_or_apply_enroll(
            person_obj: dict[str, Any],
            emb_arg: Optional[list[float]],
            f0_arg: Optional[float],
            fhf_arg: Optional[float],
            frms_arg: Optional[float],
            *,
            evidence_embedding: Optional[list[float]] = None,
        ) -> bool:
            if apply_writes:
                return self._enroll_voice_for_person(
                    person_obj, emb_arg, f0_arg, fhf_arg, frms_arg,
                    caller_role=caller_role, caller_principal_id=caller_principal_id,
                    expected_session_gen=snap_sgen, evidence_embedding=evidence_embedding,
                )
            if not _can_use_sample(person_obj, emb_arg):
                return False
            pending_writes.append(("enroll", dict(person_obj), list(emb_arg) if emb_arg is not None else None, f0_arg, fhf_arg, frms_arg, snap_sgen))
            return True

        def _can_use_sample(person_obj: dict[str, Any], sample: Optional[list[float]]) -> bool:
            return self._voice_evidence_is_consistent(
                str(person_obj.get("person_id") or ""), sample, caller_role, caller_principal_id,
            )

        def _record_or_apply_stitch(
            person_obj: dict[str, Any], speaker_key: str, pcm: Any, embedding: Optional[list[float]],
            f0: Optional[float] = None, frontal_hf: Optional[float] = None, frontal_rms: Optional[float] = None,
        ) -> bool:
            if not apply_writes:
                pending_writes.append((
                    "stitch", speaker_key, pcm.copy(), now_mono, dict(person_obj),
                    f0, frontal_hf, frontal_rms, snap_sgen, embedding,
                ))
                return False

            with self._lock:
                stitched = (
                    self.stitcher.push_and_maybe_stitch(speaker_key, pcm, now_mono=now_mono)
                    if self._session_gen == snap_sgen else None
                )
            if stitched is not None:
                result = self.vp_engine.extract_embedding(stitched, sr=self.sr, apply_vad_trim=False)
                if result["embedding"]:
                    return _record_or_apply_enroll(
                        person_obj, result["embedding"], result["f0_hz"] or f0, frontal_hf, frontal_rms,
                    )
            elif f0 is not None or frontal_hf is not None:
                _record_or_apply_enroll(person_obj, None, f0, frontal_hf, frontal_rms, evidence_embedding=embedding)
            return False

        # 1. Extract VAD-trimmed voiced core, F0 pitch, and CAM++ voiceprint embedding
        if self.vp_engine is not None:
            vp = self.vp_engine.extract_embedding(pcm_f32, sr=self.sr, apply_vad_trim=True)
        else:
            voiced, vdur, intervals = extract_voiced_core(pcm_f32, sr=self.sr)
            vp = {
                "embedding": None,
                "voiced_pcm": voiced,
                "voiced_dur_s": vdur,
                "f0_hz": estimate_pitch_f0_hz(voiced, sr=self.sr) if vdur >= 0.22 else None,
                "intervals": intervals,
                "ms": 0.0,
            }

        v_emb = vp["embedding"]
        voiced_pcm = vp["voiced_pcm"]
        voiced_dur = float(vp["voiced_dur_s"])
        f0_hz = vp["f0_hz"]

        # 2. Check sliding-window de-overlapping when multi-person lip timeline is available
        overlap_ratio = 0.0
        deov_res: Optional[dict[str, Any]] = None
        deov_enrolled_ids: list[str] = []
        deov_short_samples: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        deov_clk = pcm_start_mono if pcm_start_mono is not None else speech_start_mono
        if lip_timeline and deov_clk is not None and len(people) >= 1:
            deov_res = extract_deoverlapped_slices(
                pcm_f32,
                sr=self.sr,
                speech_start_mono=deov_clk,
                lip_timeline=lip_timeline,
            )
            overlap_ratio = float(deov_res["overlap_ratio"])
            if (
                complete_face_detections and len(people) >= 2 and overlap_ratio > 0.0
                and self.vp_engine is not None and snr_db >= 10.0
            ):
                deov = deov_res
                # Enroll clean non-overlapping solo slices per track without polluting with overlap audio!
                by_tid = {str(p.get("track_id") or p.get("anon_id") or ""): p for p in people}
                for tid, s_pcm in deov["solo_audio_by_track"].items():
                    s_dur = float(deov["solo_dur_by_track"].get(tid, 0.0))
                    p_obj = by_tid.get(tid)
                    if not p_obj or s_dur < 0.45:
                        continue
                    sub_vp = self.vp_engine.extract_embedding(s_pcm, sr=self.sr, apply_vad_trim=True)
                    if sub_vp["voiced_dur_s"] >= 1.1 and sub_vp["embedding"]:
                        if _record_or_apply_enroll(p_obj, sub_vp["embedding"], sub_vp["f0_hz"], None, None):
                            deov_enrolled_ids.append(tid)
                    elif sub_vp["voiced_dur_s"] >= 0.35 and _can_use_sample(p_obj, sub_vp["embedding"]):
                        deov_short_samples[tid] = (p_obj, sub_vp)

        # 3. Closed-set In-View Bayesian Audio-Visual Fusion (handles short utterances & multi-face ambiguity!)
        chosen_idx: Optional[int] = None
        for idx, p in enumerate(people):
            if p.get("is_active_speaker"):
                chosen_idx = idx
                break

        fusion_source = "visual_only"
        chosen_voice_sim: Optional[float] = None
        chosen_profile: Optional[dict[str, Any]] = None
        off_camera_match: Optional[dict[str, Any]] = None

        if len(people) >= 1 and (v_emb is not None or f0_hz is not None) and overlap_ratio < 0.55:
            # Score every in-view person acoustically + fuse with visual lip activity via log-odds
            ac_weight = 0.45 if voiced_dur < 1.2 else 0.72
            cand_scores: list[tuple[float, int, Optional[float], Optional[float], Optional[dict[str, Any]]]] = []
            for idx, p in enumerate(people):
                ac_sc, v_sim, prof = self._score_in_view_person(p, v_emb, f0_hz, voiced_dur)
                lip_act = float(p.get("lip_act") or 0.0)
                vis_score = min(1.0, lip_act / 1.5) if p.get("vis_tier") != "LOW" else 0.0
                if ac_sc is not None:
                    # Smooth Bayesian-style combination: both visual & acoustic evidence reinforce each other
                    joint = (1.0 - ac_weight) * vis_score + ac_weight * max(0.0, ac_sc)
                    if p.get("is_active_speaker") and ac_sc >= 0.35:
                        joint += 0.15
                else:
                    joint = vis_score
                cand_scores.append((joint, idx, ac_sc, v_sim, prof))

            cand_scores.sort(key=lambda x: x[0], reverse=True)
            best_entry = cand_scores[0]
            best_joint, best_idx, best_ac, best_vsim, best_prof = best_entry
            second_joint = cand_scores[1][0] if len(cand_scores) >= 2 else 0.0
            second_ac = cand_scores[1][2] if len(cand_scores) >= 2 else None

            if chosen_idx is None:
                # Visual ASD was ambiguous (both smiling / LOW far-field / occluded mouth): let voiceprint arbitrate!
                ac_margin = (best_ac - (second_ac if second_ac is not None else 0.0)) if best_ac is not None else 0.0
                min_ac_thr = 0.38 if len(people) >= 2 else 0.44
                if best_ac is not None and best_ac >= min_ac_thr and (len(people) == 1 or (best_joint - second_joint) >= 0.08 or ac_margin >= 0.08):
                    chosen_idx = best_idx
                    fusion_source = "voice_arbitrated_in_view"
                    chosen_voice_sim = best_vsim
                    chosen_profile = best_prof
                    # Promote the voice-locked speaker & their 3D pose!
                    for idx, p in enumerate(people):
                        p["is_active_speaker"] = (idx == chosen_idx)
                        p["som_label"] = f"SPEAKER #{idx + 1}" if idx == chosen_idx else f"PEER #{idx + 1}"
                    spk_p = people[chosen_idx]
                    out["active_speaker"] = dict(spk_p)
                    if not out.get("mutual_chat") and spk_p.get("pose") and spk_p.get("pose") != "未知":
                        out["pose"] = spk_p["pose"]
                    out["reason"] = "voice_arbitrated_speaker"
            else:
                # Visual already picked a speaker: check if voiceprint confirms (or strongly contradicts on low-confidence visual)
                selected_entry = next(c for c in cand_scores if c[1] == chosen_idx)
                _, _, selected_ac, chosen_voice_sim, chosen_profile = selected_entry
                if selected_ac is not None and selected_ac >= 0.35 and chosen_voice_sim is not None:
                    fusion_source = "av_confirmed"
                # If visual was LOW tier or single-face fallback without lip-sync, and another in-view person strongly wins acoustically
                if (
                    best_idx != chosen_idx
                    and best_ac is not None
                    and best_ac >= 0.55
                    and (selected_ac is None or (best_ac - selected_ac) >= 0.22)
                    and (people[chosen_idx].get("vis_tier") == "LOW" or people[chosen_idx].get("lip") != "同步")
                ):
                    selected_entry = best_entry
                    _, chosen_idx, selected_ac, chosen_voice_sim, chosen_profile = selected_entry
                    fusion_source = "voice_override_weak_visual"
                    for idx, p in enumerate(people):
                        p["is_active_speaker"] = (idx == chosen_idx)
                        p["som_label"] = f"SPEAKER #{idx + 1}" if idx == chosen_idx else f"PEER #{idx + 1}"
                    spk_p = people[chosen_idx]
                    out["active_speaker"] = dict(spk_p)
                    if not out.get("mutual_chat") and spk_p.get("pose") and spk_p.get("pose") != "未知":
                        out["pose"] = spk_p["pose"]
                    out["reason"] = "voice_override_speaker"

                # P1-3: If the visually picked candidate has a WEAK visual cue (silent lip / LOW tier / non-sync)
                # and does NOT strongly match acoustically, allow high-confidence open-set off-camera voiceprint
                # to arbitrate so a silent bystander in frame NEVER hijacks an off-camera registered speaker!
                cur_chosen_p = people[chosen_idx] if chosen_idx is not None else None
                weak_visual_candidate = bool(
                    cur_chosen_p is not None
                    and (
                        cur_chosen_p.get("lip") == "静止"
                        or cur_chosen_p.get("vis_tier") == "LOW"
                        or (cur_chosen_p.get("lip") != "同步" and (selected_ac is None or selected_ac < 0.38))
                    )
                )
                is_adm_v = str(caller_role or "admin").strip().lower() == "admin"
                owned_v_cands = None
                if not is_adm_v and self.wg is not None and hasattr(self.wg, "resolve_owned_person_ids"):
                    owned_v_cands = list(self.wg.resolve_owned_person_ids(caller_principal_id) or ())
                if (
                    weak_visual_candidate
                    and self.wg is not None
                    and v_emb is not None
                    and voiced_dur >= 0.70
                    and overlap_ratio < 0.35
                    and (owned_v_cands is None or len(owned_v_cands) > 0)
                ):
                    matched_oc, sc_oc, _ = self.wg.match_person_by_voice(
                        v_emb, f0_hz=f0_hz, candidate_person_ids=owned_v_cands, threshold=0.48, margin=0.06, dur_s=voiced_dur
                    )
                    cur_pid = str((cur_chosen_p or {}).get("person_id") or "")
                    if (
                        matched_oc is not None
                        and str(matched_oc.get("person_id") or "") != cur_pid
                        and float(sc_oc) >= 0.50
                        and (selected_ac is None or float(sc_oc) >= float(selected_ac) + 0.15)
                    ):
                        # Demote silent-lip in-frame bystander(s) and promote high-confidence off-camera speaker!
                        for idx, p in enumerate(people):
                            p["is_active_speaker"] = False
                            p["som_label"] = f"PEER #{idx + 1}"
                        chosen_idx = None
                        off_camera_match = matched_oc
                        chosen_voice_sim = matched_oc.get("voice_sim")
                        chosen_profile = self.wg.get_person_acoustic_profile(matched_oc["person_id"])
                        fusion_source = "voice_off_camera_override_static_bystander"
                        out["reason"] = "voice_off_camera_override"
                        out["active_speaker"] = {
                            "slot_idx": 0,
                            "track_id": matched_oc["person_id"],
                            "anon_id": "",
                            "person_id": matched_oc["person_id"],
                            "display_name": matched_oc["display_name"],
                            "registered": True,
                            "side": "镜头外/未露正脸",
                            "pose": "未知",
                            "lip": "未知",
                            "is_active_speaker": True,
                            "voice_only": True,
                        }

        # A visible face without synchronized lips or acoustic confirmation establishes presence only.
        if chosen_idx is not None and fusion_source == "visual_only":
            candidate = people[chosen_idx]
            if candidate.get("lip") != "同步" or candidate.get("vis_tier") == "LOW":
                candidate["is_active_speaker"] = False
                candidate["som_label"] = f"PEER #{chosen_idx + 1}"
                chosen_idx = None
                chosen_voice_sim = None
                chosen_profile = None
                out["active_speaker"] = None
                out["reason"] = "speaker_not_confirmed"

        # 4. Open-set voiceprint fallback when off-camera / cam_off / no face matched in view
        is_adm_vf = str(caller_role or "admin").strip().lower() == "admin"
        owned_vf_cands = None
        if not is_adm_vf and self.wg is not None and hasattr(self.wg, "resolve_owned_person_ids"):
            owned_vf_cands = list(self.wg.resolve_owned_person_ids(caller_principal_id) or ())
        if chosen_idx is None and off_camera_match is None and self.wg is not None and v_emb is not None and voiced_dur >= 0.85 and overlap_ratio < 0.35 and (owned_vf_cands is None or len(owned_vf_cands) > 0):
            matched_v, sc_v, _ = self.wg.match_person_by_voice(
                v_emb, f0_hz=f0_hz, candidate_person_ids=owned_vf_cands, threshold=0.48, margin=0.06, dur_s=voiced_dur
            )
            if matched_v is not None:
                off_camera_match = matched_v
                chosen_voice_sim = matched_v.get("voice_sim")
                chosen_profile = self.wg.get_person_acoustic_profile(matched_v["person_id"])
                fusion_source = "voice_off_camera_match"
                out["active_speaker"] = {
                    "slot_idx": 0,
                    "track_id": matched_v["person_id"],
                    "anon_id": "",
                    "person_id": matched_v["person_id"],
                    "display_name": matched_v["display_name"],
                    "registered": True,
                    "side": "镜头外/未露正脸",
                    "pose": "未知",
                    "lip": "未知",
                    "is_active_speaker": True,
                    "voice_only": True,
                }

        # 5. Personal Δhf_ratio acoustic orientation cue (voiceprint feeds back into "To Me"!)
        ac_hint, delta_hf, rel_hf = self._evaluate_personal_hf_orientation(chosen_profile, hf_ratio)
        out["acoustic_facing_hint"] = ac_hint
        out["delta_hf_ratio"] = delta_hf
        out["rel_hf_ratio"] = rel_hf

        # 6. Silent visual-supervised voiceprint enrollment (+ short-utterance stitching)
        stitched_enrolled = False
        direct_enrolled = False
        active_spk = out.get("active_speaker")
        target_tid = str((active_spk or {}).get("track_id") or (active_spk or {}).get("anon_id") or "")
        vis_clean_solo = (
            complete_face_detections
            and chosen_idx is not None
            and overlap_ratio < 0.15
            and target_tid not in deov_enrolled_ids
            and snr_db >= 10.0
            and out.get("reason") in ("single_face", "unique_active_speaker", "dominant_active_speaker")
            and (active_spk or {}).get("lip") == "同步"
        )
        if vis_clean_solo and active_spk is not None and not active_spk.get("is_fallback_anon") and (active_spk.get("person_id") or str(active_spk.get("anon_id") or "")):
            is_frontal_clean = (
                out.get("pose") == "正视"
                and not out.get("mutual_chat")
                and out.get("vis_tier") in ("HIGH", "MEDIUM")
            )
            f_hf = hf_ratio if is_frontal_clean else None
            f_rms = eff_rms_dbfs if is_frontal_clean else None
            spk_key = str(active_spk.get("person_id") or active_spk.get("anon_id") or active_spk.get("track_id") or "")

            en_emb, en_f0, en_vp_pcm, en_dur = v_emb, f0_hz, voiced_pcm, voiced_dur
            # A supplied but empty timeline provides no speech-aligned support.
            safe_to_enroll = lip_timeline is None or deov_res is not None
            if deov_res is not None:
                solo_pcm = (deov_res.get("solo_audio_by_track") or {}).get(target_tid)
                distinct_tids = list(deov_res.get("distinct_active_tids") or ())
                cov_r = float(deov_res.get("coverage_ratio") or 0.0)
                if solo_pcm is None or len(solo_pcm) < int(0.30 * self.sr):
                    safe_to_enroll = False
                elif overlap_ratio > 0.0 or len(distinct_tids) > 1 or cov_r < 0.85 or len(solo_pcm) < int(0.85 * len(pcm_f32)):
                    if self.vp_engine is not None:
                        prior = deov_short_samples.get(target_tid)
                        sv = prior[1] if prior else self.vp_engine.extract_embedding(solo_pcm, sr=self.sr, apply_vad_trim=True)
                        en_emb = sv.get("embedding")
                        en_f0 = sv.get("f0_hz")
                        en_vp_pcm = sv.get("voiced_pcm")
                        en_dur = float(sv.get("voiced_dur_s") or 0.0)
                        f_hf = f_rms = None
                    else:
                        safe_to_enroll = False
            elif len(pcm_f32) > int(3.8 * self.sr):
                safe_to_enroll = False

            if safe_to_enroll and en_dur >= 1.20 and en_emb is not None:
                direct_enrolled = _record_or_apply_enroll(active_spk, en_emb, en_f0, f_hf, f_rms)
            elif (
                safe_to_enroll and 0.30 <= en_dur < 1.20 and self.vp_engine is not None
                and spk_key and en_vp_pcm is not None and _can_use_sample(active_spk, en_emb)
            ):
                # Both passes see the same solo PCM. Keep its richer primary metadata once.
                deov_short_samples.pop(target_tid, None)
                stitched_enrolled = _record_or_apply_stitch(active_spk, spk_key, en_vp_pcm, en_emb, en_f0, f_hf, f_rms)

        for tid, (person, sample) in deov_short_samples.items():
            speaker_key = str(person.get("person_id") or person.get("anon_id") or tid)
            if _record_or_apply_stitch(person, speaker_key, sample["voiced_pcm"], sample["embedding"]):
                deov_enrolled_ids.append(tid)

        # 7. Speaker-switch detection against last engaged speaker (anti-bystander-hijack in ACTIVE_ENGAGED)
        cur_spk_key = ""
        if active_spk:
            cur_spk_key = str(active_spk.get("person_id") or active_spk.get("anon_id") or active_spk.get("track_id") or "")
        with self._lock:
            prev_key = self._last_engaged_speaker_key
        speaker_switched = bool(prev_key and cur_spk_key and cur_spk_key != prev_key)
        out["speaker_switched"] = speaker_switched
        out["resolved_speaker_key"] = cur_spk_key

        # Refresh scene_card so Qwen3.8-Omni knows voice-locked or off-camera speakers too!
        if off_camera_match is not None:
            out["scene_card"] = (
                f"[当前实时声纹与说话人状态] 镜头外/未露正脸，但通过声纹识别出当前说话人为已注册用户「{off_camera_match['display_name']}」。\n"
                f"回答指引：若用户询问“现在是谁在跟你说话/我是谁”，可直接自然称呼「{off_camera_match['display_name']}」。"
            )
        else:
            out["scene_card"] = format_scene_identity_card(out)

        out["voice_match"] = {
            "source": fusion_source,
            "voiced_dur_s": voiced_dur,
            "f0_hz": f0_hz,
            "voice_sim": chosen_voice_sim,
            "overlap_ratio": overlap_ratio,
            "direct_enrolled": direct_enrolled,
            "stitched_enrolled": stitched_enrolled,
            "deov_enrolled": deov_enrolled_ids,
            "acoustic_facing_hint": ac_hint,
            "delta_hf_ratio": delta_hf,
            "rel_hf_ratio": rel_hf,
            "speaker_switched": speaker_switched,
            "ms": vp["ms"],
        }
        out["_pending_fusion_writes"] = pending_writes if not apply_writes else []
        return out

    def _is_write_fenced(self, expected_mem_reset_gen: Optional[int], stale_check: Optional[Any]) -> bool:
        if stale_check is not None:
            try:
                if stale_check():
                    return True
            except Exception:
                return True
        if expected_mem_reset_gen is not None and self.wg is not None and hasattr(self.wg, "get_reset_epoch_generation_fast"):
            try:
                if int(self.wg.get_reset_epoch_generation_fast()) != int(expected_mem_reset_gen):
                    return True
            except Exception:
                return True
        return False

    def commit_fusion_writes(
        self,
        pending_writes: Optional[Sequence[Any]],
        *,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_mem_reset_gen: Optional[int] = None,
        stale_check: Optional[Any] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
    ) -> int:
        if not pending_writes or self._is_write_fenced(expected_mem_reset_gen, stale_check):
            return 0
        committed = 0
        for item in pending_writes:
            if self._is_write_fenced(expected_mem_reset_gen, stale_check):
                break
            if isinstance(item, tuple) and len(item) >= 8 and item[0] == "stitch":
                _, st_k, pcm_v, ts_m, p_obj, f0_v, fhf_v, frms_v = item[:8]
                item_sgen = int(item[8]) if len(item) >= 9 and item[8] is not None else None
                evidence_embedding = item[9] if len(item) >= 10 else None
                if not self._voice_evidence_is_consistent(
                    str(p_obj.get("person_id") or ""), evidence_embedding, caller_role, caller_principal_id,
                ):
                    continue
                stitched = None
                with self._lock:
                    if self._is_write_fenced(expected_mem_reset_gen, stale_check) or (item_sgen is not None and self._session_gen != item_sgen):
                        continue
                    stitched = self.stitcher.push_and_maybe_stitch(st_k, pcm_v, now_mono=ts_m)
                if stitched is not None and self.vp_engine is not None:
                    st_vp = self.vp_engine.extract_embedding(stitched, sr=self.sr, apply_vad_trim=False)
                    if self._is_write_fenced(expected_mem_reset_gen, stale_check):
                        break
                    if item_sgen is not None:
                        with self._lock:
                            if self._session_gen != item_sgen:
                                continue
                    if st_vp["embedding"]:
                        if self._enroll_voice_for_person(p_obj, st_vp["embedding"], st_vp["f0_hz"] or f0_v, fhf_v, frms_v, caller_role=caller_role, caller_principal_id=caller_principal_id, expected_mem_reset_gen=expected_mem_reset_gen, stale_check=stale_check, session_write_fence=session_write_fence, expected_session_gen=item_sgen):
                            committed += 1
                elif f0_v is not None or fhf_v is not None:
                    if self._enroll_voice_for_person(
                        p_obj, None, f0_v, fhf_v, frms_v,
                        caller_role=caller_role, caller_principal_id=caller_principal_id,
                        expected_mem_reset_gen=expected_mem_reset_gen, stale_check=stale_check,
                        session_write_fence=session_write_fence, expected_session_gen=item_sgen,
                        evidence_embedding=evidence_embedding,
                    ):
                        committed += 1
            elif isinstance(item, tuple) and len(item) == 7 and item[0] == "enroll":
                _, p_i, e_i, f0_i, fhf_i, frms_i, sgen_i = item
                if self._enroll_voice_for_person(
                    p_i, e_i, f0_i, fhf_i, frms_i,
                    caller_role=caller_role, caller_principal_id=caller_principal_id,
                    expected_mem_reset_gen=expected_mem_reset_gen, stale_check=stale_check,
                    expected_session_gen=sgen_i, session_write_fence=session_write_fence,
                ):
                    committed += 1
            elif isinstance(item, tuple) and len(item) == 5:
                if self._enroll_voice_for_person(
                    item[0], item[1], item[2], item[3], item[4],
                    caller_role=caller_role,
                    caller_principal_id=caller_principal_id,
                    expected_mem_reset_gen=expected_mem_reset_gen,
                    stale_check=stale_check,
                    session_write_fence=session_write_fence,
                ):
                    committed += 1
        return committed

    def _enroll_voice_for_person(
        self,
        person: dict[str, Any],
        voice_emb: Optional[list[float]],
        f0_hz: Optional[float],
        frontal_hf: Optional[float],
        frontal_rms: Optional[float],
        *,
        caller_role: str = "admin",
        caller_principal_id: str = "",
        expected_mem_reset_gen: Optional[int] = None,
        stale_check: Optional[Any] = None,
        session_write_fence: Optional[SessionWriteFence] = None,
        expected_session_gen: Optional[int] = None,
        evidence_embedding: Optional[list[float]] = None,
    ) -> bool:
        if self._is_write_fenced(expected_mem_reset_gen, stale_check):
            return False
        if person.get("is_fallback_anon"):
            return False
        pid = str(person.get("person_id") or "")
        aid = str(person.get("anon_id") or person.get("track_id") or "")
        if aid.startswith("unemb_"):
            aid = ""
        if pid and self.wg is not None:
            def _admit_registered_write() -> Optional[Callable[[], None]]:
                # Compare with the current profile inside the write transaction. The store lock is reentrant.
                if not self._voice_evidence_is_consistent(
                    pid, voice_emb or evidence_embedding, caller_role, caller_principal_id,
                ):
                    return None
                if expected_session_gen is not None and self._session_gen != int(expected_session_gen):
                    return None
                if session_write_fence is not None:
                    return session_write_fence()
                return lambda: None

            return bool(
                self.wg.update_person_voiceprint(
                    pid,
                    voice_emb,
                    f0_hz=f0_hz,
                    frontal_hf_ratio=frontal_hf,
                    frontal_rms_dbfs=frontal_rms,
                    caller_role=caller_role,
                    caller_principal_id=caller_principal_id,
                    expected_mem_reset_gen=expected_mem_reset_gen,
                    session_write_fence=_admit_registered_write,
                )
            )
        elif aid:
            with self._lock:
                if self._is_write_fenced(expected_mem_reset_gen, stale_check) or (expected_session_gen is not None and self._session_gen != int(expected_session_gen)):
                    return False
                self._update_anon_voice_locked(
                    aid,
                    voice_emb=voice_emb,
                    f0_hz=f0_hz,
                    frontal_hf=frontal_hf,
                    frontal_rms=frontal_rms,
                )
            return True
        return False

    def record_engaged_speaker(self, summary: dict[str, Any]) -> None:
        key = str(summary.get("resolved_speaker_key") or "")
        spk = summary.get("active_speaker") or {}
        if not key and spk:
            key = str(spk.get("person_id") or spk.get("anon_id") or spk.get("track_id") or "")
        if key:
            with self._lock:
                self._last_engaged_speaker_key = key
                self._last_engaged_speaker_name = str(spk.get("display_name") or spk.get("anon_id") or "")

    def reset_session(self) -> None:
        with self._lock:
            self._session_gen += 1
            self.stitcher.clear()
            self._anon_voice.clear()
            self._last_engaged_speaker_key = ""
            self._last_engaged_speaker_name = ""
