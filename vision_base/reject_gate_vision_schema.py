#!/usr/bin/env python3
"""Single-source-of-truth schema, prompt formatting, budget-safe truncation,
candidate-label rules, and Wilson CI helpers for Smart Duplex Vision Open v2.

Hard invariants:
  - Zero biometric registration or speaker/face locking (no voiceprint or relative-anchor dB slots).
  - Unified across dataset builder, trainer, offline benchmark, and live :18016 server.
  - `A` means the utterance is addressed to the assistant (including visual questions when camera is off;
    the downstream assistant then prompts the user to enable the camera).
  - `W` is only valid when `ai_speaking=True` and `is_prefix=True`; `B` is only valid when `ai_speaking=True`.
"""
from __future__ import annotations

import math
import re
from typing import Any, Iterable

SCHEMA_VERSION = "vision-open-v2"
GATE_LABELS = ("A", "B", "W", "R")
BOT_NAME = "小智"

VALID_CAM_STATES = (False, True)
VALID_SCENES = ("无人遮挡", "单人", "多人")
VALID_POSES = ("正视", "低头微偏", "侧向旁人", "未知")
VALID_LIPS = ("同步", "静止", "未知")

GATE_SYSTEM_PROMPT = (
    "你是全双工多模态语音助手「小智」的前端语义与视觉寻址分类器（开放多人模式，不识别也不锁定个人身份）。\n"
    "多人可以随时自由轮流与小智对话，每段发言均按当前语义、上下文与辅助线索独立判断。\n"
    "结合AI播报状态、流式切片、距上轮秒数Δt、句末完整度EoU、通用声学特征（响度、高频比、时长）、"
    "SenseVoice副语言标签、视觉辅助线索（摄像头开关、画面人数、当前开口人朝向、唇动状态）、"
    "近期对话和实时转写，仅输出单个大写字母：\n"
    "- A：明确对助手说话，包括直接提问、追问、接续上文、打断、换话题、多人轮流发问以及看图/看物请求"
    "（即使「摄像头=关闭」时向助手问画面内容，也输出A接话再提示开启摄像头；"
    "画外真人说话、人物遮挡或多人同框导致「朝向=未知」「唇动=未知」时，只要语义与语境表明对助手说，正常输出A）；\n"
    "- B：仅在「AI正在播报」时的简短附和反馈（如嗯嗯/好的/哈哈/原来如此），无需打断；\n"
    "- W：仅在「AI正在播报」且「流式前缀(未停顿)」中语义未完或意图尚不明朗，继续等待；\n"
    "- R：明确对旁人说话（含大角度「朝向=侧向旁人」且未呼叫小智的同伴交流）、向旁人第三人称评论助手、"
    "接打电话、自言自语、电视/视频外放干扰、纯环境/非语音噪声，或未呼叫小智的身边日常物理请托。"
)

QWEN_SYSTEM_PROMPT = (
    "你是自然、亲切、口语化的中文全双工多模态语音助手「小智」。"
    "多人可以随时轮流和你对话，请自然承接每个人的问题，不要凭声音或外表猜测谁是主人或推断个人身份。"
    "请用自然流畅、富有感染力的日常口语与用户交流，不要使用列表编号或书面套话："
    "1. 当本轮附带摄像头画面且用户询问眼前物品、穿搭、文字、报错或屏幕内容时，直接结合看到的画面给出准确简明的口语回答；"
    "2. 当本轮未附带摄像头画面（用户关闭了视频或没有画面）但用户询问眼前物体、屏幕、穿搭或你看到了什么时，严禁猜测或编造画面，请用一句自然简短的话提示用户打开摄像头再看；"
    "3. 对于算术、常识、简单确认或简短追问，用一两句话准确利落地作答；"
    "4. 对于讲故事、讲笑话或开放性介绍，展开3到4句紧凑生动的口语讲述（约10到16秒语音），不要过度冗长；"
    "5. 当用户打断并要求换话题时立即顺畅切换；当用户简短肯定你上一轮提议时直接展开；"
    "6. 若用户呼叫你做目前不支持的实体操作（如开门、搬东西、订外卖或控制家电），礼貌简短说明自己目前只支持语音和看图交流。"
)

_PUNCT_RE = re.compile(r"[\s，。！？、；：“”‘’\"'（）()《》【】\[\].,!?;:~～…\-]+")
_TRAILING_PREFIX_PUNCT_RE = re.compile(r"[。！？.!?…]+$")
_BOILERPLATE_SV_TAGS = {"zh", "en", "yue", "ja", "ko", "withitn", "woitn", "itn"}

_PROMPT_STRUCTURE_RE = re.compile(
    r"^状态: (?:AI正在播报|待机空闲) \| 切片: (?:流式前缀\(未停顿\)|句末完整句) \| 距上轮Δt: [^\n]+ \| 句末完整度EoU: \d+\.\d{2}\n"
    r"声学特征: 响度=(?:[+-]?\d+\.\d+dBFS|未知) \| 高频比=\d+\.\d{4} \| 时长=\d+\.\d{2}s\n"
    r"副语言标签: [^\n]+\n"
    r"视觉特征: (?:摄像头=关闭|摄像头=开启 \| 画面=(?:无人遮挡|单人|多人) \| 朝向=(?:正视|低头微偏|侧向旁人|未知) \| 唇动=(?:同步|静止|未知))\n"
    r"最近对话:\n[\s\S]+\n"
    r"实时转写: 「[\s\S]*」\n"
    r"请输出单字符分类 \(A/B/W/R\):$"
)


def strip_all_punct(text: str) -> str:
    """Remove punctuation and whitespace for EoU detector & normalized duplicate checks."""
    return _PUNCT_RE.sub("", text or "").lower()


def clean_prefix_text(text: str, is_prefix: bool) -> str:
    """Strip SenseVoice auto-appended terminal punctuation on incomplete streaming prefixes."""
    s = (text or "").strip()
    if is_prefix:
        s = _TRAILING_PREFIX_PUNCT_RE.sub("", s).strip()
    return s


def compensate_aec_loudness(active_rms_dbfs: float | None, ai_speaking: bool) -> float | None:
    """Apply objective WebRTC AEC amplitude compensation without any per-speaker anchor."""
    if active_rms_dbfs is None:
        return None
    val = float(active_rms_dbfs) + (5.0 if ai_speaking else 0.0)
    return round(max(-60.0, min(0.0, val)), 1)


def extract_relevant_sv_tags(tags: Iterable[str]) -> str:
    kept = [str(t).strip() for t in tags if str(t).strip() and str(t).strip().lower() not in _BOILERPLATE_SV_TAGS]
    return ", ".join(kept) if kept else "NEUTRAL, Speech"


def clip_history(recent_history: list[dict[str, str]], max_msgs: int = 6, max_chars: int = 72) -> str:
    lines: list[str] = []
    slice_hist = recent_history[-max_msgs:] if max_msgs > 0 else []
    for item in slice_hist:
        role = item.get("role", "user")
        role_zh = "用户" if role == "user" else "助手"
        content = re.sub(r"\s+", " ", str(item.get("content", "")).strip())
        if len(content) > max_chars:
            if content.endswith(("？", "?")):
                head_len = max(12, max_chars - 30)
                tail_len = max(10, max_chars - head_len - 1)
                content = content[:head_len] + "…" + content[-tail_len:]
            else:
                content = content[: max_chars - 1] + "…"
        if content:
            lines.append(f"{role_zh}: {content}")
    return "\n".join(lines) if lines else "（暂无历史对话）"


def format_visual_line(cam_on: bool, scene: str = "未知", pose: str = "未知", lip: str = "未知") -> str:
    """Format canonical visual feature line while enforcing physical state invariants."""
    if not cam_on:
        return "视觉特征: 摄像头=关闭"
    if scene not in VALID_SCENES:
        raise ValueError(f"Invalid visual scene {scene!r}; expected one of {VALID_SCENES}")
    if scene == "无人遮挡":
        pose = "未知"
        lip = "未知"
    if pose not in VALID_POSES:
        raise ValueError(f"Invalid visual pose {pose!r}; expected one of {VALID_POSES}")
    if lip not in VALID_LIPS:
        raise ValueError(f"Invalid visual lip {lip!r}; expected one of {VALID_LIPS}")
    return f"视觉特征: 摄像头=开启 | 画面={scene} | 朝向={pose} | 唇动={lip}"


def format_gate_vision_user_prompt(
    *,
    text: str,
    ai_speaking: bool,
    is_prefix: bool,
    delta_t_s: float | None,
    eou_prob: float,
    loudness_dbfs: float | None,
    hf_ratio: float,
    dur_s: float,
    tags: Iterable[str],
    recent_history: list[dict[str, str]],
    cam_on: bool = False,
    scene: str = "未知",
    pose: str = "未知",
    lip: str = "未知",
    max_history_msgs: int = 6,
    max_history_chars: int = 72,
    apply_aec_comp: bool = True,
) -> str:
    """Build identical Open Vision v2 classifier user prompt across data, eval, and live inference."""
    if is_prefix and not ai_speaking:
        raise ValueError("Invalid state: is_prefix=True is only defined when ai_speaking=True")
    eff_loud = compensate_aec_loudness(loudness_dbfs, ai_speaking) if apply_aec_comp else (
        None if loudness_dbfs is None else round(float(loudness_dbfs), 1)
    )
    loud_str = f"{eff_loud:.1f}dBFS" if eff_loud is not None else "未知"
    dt_str = "首轮(无前序)" if delta_t_s is None else f"{max(0.0, float(delta_t_s)):.1f}s"
    sv_tags_str = extract_relevant_sv_tags(tags)
    visual_line = format_visual_line(cam_on=cam_on, scene=scene, pose=pose, lip=lip)
    hist_str = clip_history(recent_history, max_msgs=max_history_msgs, max_chars=max_history_chars)
    display_text = clean_prefix_text(text, is_prefix=is_prefix)
    state_str = "AI正在播报" if ai_speaking else "待机空闲"
    slice_str = "流式前缀(未停顿)" if is_prefix else "句末完整句"

    prompt = (
        f"状态: {state_str} | 切片: {slice_str} | 距上轮Δt: {dt_str} | 句末完整度EoU: {float(eou_prob):.2f}\n"
        f"声学特征: 响度={loud_str} | 高频比={float(hf_ratio):.4f} | 时长={float(dur_s):.2f}s\n"
        f"副语言标签: {sv_tags_str}\n"
        f"{visual_line}\n"
        f"最近对话:\n{hist_str}\n"
        f"实时转写: 「{display_text}」\n"
        "请输出单字符分类 (A/B/W/R):"
    )
    return prompt


def assert_valid_vision_prompt(user_prompt: str) -> None:
    """Validate that an Open Vision v2 user prompt matches the canonical layout."""
    if not _PROMPT_STRUCTURE_RE.match(user_prompt):
        raise ValueError(f"Invalid vision open v2 prompt structure:\n{user_prompt[:320]}")
    if "摄像头=开启" in user_prompt and "画面=无人遮挡" in user_prompt:
        if "朝向=未知 | 唇动=未知" not in user_prompt:
            raise ValueError(f"无人遮挡 must enforce 朝向=未知 | 唇动=未知:\n{user_prompt[:320]}")


def valid_indices_for_prompt(user_prompt: str) -> tuple[int, ...]:
    """Infer legal candidate class indices strictly from prompt state header."""
    head = user_prompt.splitlines()[0] if user_prompt else ""
    if "AI正在播报" in head:
        if "流式前缀" in head:
            return (0, 1, 2, 3)  # A, B, W, R
        return (0, 1, 3)         # A, B, R
    return (0, 3)                # A, R


def valid_labels_for_prompt(user_prompt: str) -> tuple[str, ...]:
    return tuple(GATE_LABELS[i] for i in valid_indices_for_prompt(user_prompt))


def assert_valid_state_label(user_prompt: str, label: str) -> None:
    allowed = valid_labels_for_prompt(user_prompt)
    if label not in allowed:
        head = user_prompt.splitlines()[0] if user_prompt else ""
        raise ValueError(f"Label {label!r} illegal for state {head!r}; allowed={allowed}")


def encode_gate_prompt_ids(
    tokenizer: Any,
    user_prompt: str,
    *,
    system_prompt: str = GATE_SYSTEM_PROMPT,
) -> list[int]:
    """Render full ChatML prompt with assistant generation marker using the shared tokenizer."""
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(prompt_str, add_special_tokens=False)


def parse_history_from_user_prompt(user_prompt: str) -> list[dict[str, str]]:
    """Extract structured recent_history list back from a formatted user_prompt."""
    m = re.search(r"最近对话:\n([\s\S]+?)\n实时转写: 「", user_prompt)
    if not m:
        return []
    block = m.group(1).strip()
    if block == "（暂无历史对话）":
        return []
    out: list[dict[str, str]] = []
    for ln in block.splitlines():
        ln = ln.strip()
        if ln.startswith("用户:"):
            out.append({"role": "user", "content": ln[3:].strip()})
        elif ln.startswith("助手:"):
            out.append({"role": "assistant", "content": ln[3:].strip()})
    return out


def trim_user_prompt_to_budget(
    tokenizer: Any,
    user_prompt: str,
    *,
    max_prompt_tokens: int = 760,
    system_prompt: str = GATE_SYSTEM_PROMPT,
) -> tuple[str, list[int], bool]:
    """Fit full ChatML prompt into max_prompt_tokens by trimming oldest history turns FIRST.

    Hard guarantee: NEVER truncates `实时转写` or the assistant start marker.
    Returns (fitted_user_prompt, token_ids, was_trimmed).
    """
    ids = encode_gate_prompt_ids(tokenizer, user_prompt, system_prompt=system_prompt)
    if len(ids) <= max_prompt_tokens:
        return user_prompt, ids, False

    m = re.search(r"^(?P<head>[\s\S]*?最近对话:\n)(?P<hist>[\s\S]+?)(?P<tail>\n实时转写: 「[\s\S]*)$", user_prompt)
    if not m:
        raise ValueError("Cannot safely trim prompt without canonical 最近对话 / 实时转写 anchors")

    head, tail = m.group("head"), m.group("tail")
    hist_items = parse_history_from_user_prompt(user_prompt)

    # 1. Drop oldest turns one by one
    for keep_n in range(len(hist_items) - 1, -1, -1):
        new_hist = clip_history(hist_items, max_msgs=keep_n, max_chars=72)
        cand = f"{head}{new_hist}{tail}"
        c_ids = encode_gate_prompt_ids(tokenizer, cand, system_prompt=system_prompt)
        if len(c_ids) <= max_prompt_tokens:
            assert_valid_vision_prompt(cand)
            return cand, c_ids, True

    # 2. If still over budget even with empty history (extremely long ASR transcript),
    # keep the tail of the transcript while preserving the exact prompt suffix and start marker.
    m_t = re.search(r"^\n实时转写: 「([\s\S]*)」\n请输出单字符分类 \(A/B/W/R\):$", tail)
    if not m_t:
        raise ValueError("Malformed tail during budget trim")
    transcript = m_t.group(1)
    for keep_chars in (160, 120, 90, 64):
        trimmed_t = transcript[-keep_chars:] if len(transcript) > keep_chars else transcript
        cand = f"{head}（暂无历史对话）\n实时转写: 「{trimmed_t}」\n请输出单字符分类 (A/B/W/R):"
        c_ids = encode_gate_prompt_ids(tokenizer, cand, system_prompt=system_prompt)
        if len(c_ids) <= max_prompt_tokens:
            assert_valid_vision_prompt(cand)
            return cand, c_ids, True

    raise ValueError(f"Prompt still exceeds max_prompt_tokens={max_prompt_tokens} after history+transcript trim")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (point_estimate, low, high) 95% Wilson score interval (NIST TN 2119)."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)
