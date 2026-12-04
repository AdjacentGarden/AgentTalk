"""Canonical 5-State Pure-Semantic Embodied Gate Schema (`embodied-semantic-5state-lixiang-v4`).

Pure semantic addressing + Fast-Chat (C) vs Embodied-Skill/Hardware (K) routing in a single
~18ms static CUDA-Graph forward pass over 5 labels:
  C - Fast Chat / Live Visual QA / Speaker Identity QA & Person Memory (Qwen3.8-Omni)
  K - Embodied Skill / Smart Home / Navigation / PPT / Photo / Weather / Hardware / Autonomy
  B - Backchannel during AI speaking (do not interrupt)
  W - Incomplete streaming prefix during AI speaking (wait for more words)
  R - Reject (bystander chat, 3rd-person commentary, phone, self-talk, TV/broadcast,
      idle 1~4 char filler / disfluency / ASR fragment)

Hard invariants:
  - ZERO visual fields (`视觉特征:`, `朝向=`, `唇动=`, `画面=`) in Gate prompt so off-screen,
    back-turned, and side-facing users can command the robot naturally without forced wakewords.
  - ZERO voiceprint (`声纹=`) or relative-anchor (`音量差=`) fields in Gate prompt.
  - Strictly loudness-invariant (training & runtime pass `响度=未知` by default).
  - Zero real-person identifiers (`LJX` / `ljx` / `林嘉欣`), legacy `小智`, or API keys (`sk-`).
  - Supports all 7 Li Xiang task states:
      `无 | 导航移动中 | 跟随中 | 健身计数中 | 投影播放中 | 硬件告警中 | 待确认中`
"""
from __future__ import annotations

import math
import re
from typing import Any, Iterable

SCHEMA_VERSION = "embodied-semantic-5state-lixiang-v4"
GATE_LABELS = ("C", "K", "B", "W", "R")
PROMPT_FOOTER = "请输出单字符分类 (C/K/B/W/R):"

BOT_NAME = "理想同学"
LABEL_NAMES = {"C": "A_CHAT", "K": "A_SKILL", "B": "B_BACKCHANNEL", "W": "W_WAIT", "R": "R_REJECT"}
VALID_SCENES = ("无人遮挡", "单人", "多人", "未知")
VALID_POSES = ("正视", "低头微偏", "侧向旁人", "未知")
VALID_LIPS = ("同步", "静止", "未知")

VALID_TASK_STATES = (
    "无",
    "导航移动中",
    "跟随中",
    "健身计数中",
    "投影播放中",
    "硬件告警中",
    "待确认中",
)
ACTIVE_TASK_STATES = tuple(s for s in VALID_TASK_STATES if s != "无")

GATE_SYSTEM_PROMPT = (
    "你是室内机器人「理想同学」全双工纯语义门控，仅输出单字符(C/K/B/W/R)，不依赖视觉朝向或是否在镜头内：\n"
    "C=快对话/闲聊百科/实时画面问答(手里拿的/穿搭/报错/几人)/身份与认人记忆(谁在跟你说话/我是谁/记住我叫XX/忘掉我)；\n"
    "K=具身技能与硬件(导航跟随/灯光家电/寻宠投食/拍照录像/投影PPT翻页/健身计数/提醒天气/电量锁轮自检急停/能力边界拒答)，"
    "含热改(改成4个/声音小点继续)、局部取消(猫别找了电影继续放/只停导航)、暂停恢复放弃、"
    "自主授权撤销(以后书房暗了自动开灯)、记忆查改忘(钥匙放哪了/忘掉健身偏好)；"
    "明确对机器人表达的无动词环境诉求(屋里好暗/太黑了看不清)判K；\n"
    "B=播报期附和；W=播报期未完前缀；R=拒识(明显对旁人喊话或旁人聊天/第三人称谈论机器人/打电话与外卖/"
    "自言自语/电视广播外放/闲时1~4字语气词口癖或ASR断片如哦嗯啊行吧目前来说测是)；\n"
    "待确认中=机器人刚提议或追问恢复(要不要开灯/要继续导航吗)，简短确认拒绝"
    "(好/开吧/行/继续/不用了/算了/先别开)判K(闲聊提议可C)，严禁判B；普通播报无提议时同类短附和才判B。"
)

SENSITIVE_RESIDUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("real_name_ljx", re.compile(r"ljx", re.IGNORECASE)),
    ("real_name_linjiaxin", re.compile(r"林嘉欣")),
    ("legacy_wakeword_xiaozhi", re.compile(r"小智")),
    ("voiceprint_field", re.compile(r"声纹\s*=")),
    ("relative_loudness_field", re.compile(r"音量差\s*=")),
    ("visual_feature_line", re.compile(r"视觉特征\s*:")),
    ("visual_pose_field", re.compile(r"朝向\s*=")),
    ("visual_lip_field", re.compile(r"唇动\s*=")),
    ("api_key_sk", re.compile(r"(?<![A-Za-z0-9])sk-")),
)

_PRIVATE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_.-]+")
_PROMPT_FIELD_REPLACEMENTS = {
    "legacy_wakeword_xiaozhi": BOT_NAME,
    "voiceprint_field": "声纹为",
    "relative_loudness_field": "音量差为",
    "visual_feature_line": "视觉特征为",
    "visual_pose_field": "朝向为",
    "visual_lip_field": "唇动为",
}

_PUNCT_RE = re.compile(r"[\s，。！？、；：\"'“”‘’（）()\[\]【】,.!?;:·—\-~…]+")


class GatePromptTooLong(ValueError):
    """The gate prompt exceeds the size supported by the local classifier."""


def _normalize_prompt_field(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", value).strip()
    cleaned = _PRIVATE_TOKEN_RE.sub("（已隐藏）", cleaned)
    for kind, pattern in SENSITIVE_RESIDUE_PATTERNS:
        cleaned = pattern.sub(_PROMPT_FIELD_REPLACEMENTS.get(kind, "（已隐藏）"), cleaned)
    return cleaned


def normalize_gate_transcript(text: str) -> str:
    """Return the transcript used for both gate classification and routing."""
    return _normalize_prompt_field(str(text or ""))


def strip_all_punct(text: str) -> str:
    return _PUNCT_RE.sub("", (text or "").strip()).lower()


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def find_sensitive_residues(text: str) -> list[tuple[str, str]]:
    if not text:
        return []
    hits: list[tuple[str, str]] = []
    for kind, pat in SENSITIVE_RESIDUE_PATTERNS:
        for m in pat.finditer(text):
            hits.append((kind, m.group(0)))
    return hits


_TASK_STATE_EXACT_ALIASES: dict[str, str] = {
    "": "无",
    "无": "无",
    "none": "无",
    "null": "无",
    "idle": "无",
    "空闲": "无",
    "待机": "无",
    "无任务": "无",
    "静止": "无",
    "导航移动中": "导航移动中",
    "导航中": "导航移动中",
    "移动中": "导航移动中",
    "导航": "导航移动中",
    "nav": "导航移动中",
    "navigating": "导航移动中",
    "跟随中": "跟随中",
    "跟随": "跟随中",
    "follow": "跟随中",
    "following": "跟随中",
    "健身计数中": "健身计数中",
    "健身中": "健身计数中",
    "计数中": "健身计数中",
    "健身": "健身计数中",
    "workout": "健身计数中",
    "counting": "健身计数中",
    "投影播放中": "投影播放中",
    "投影中": "投影播放中",
    "播放中": "投影播放中",
    "投影": "投影播放中",
    "projection": "投影播放中",
    "projecting": "投影播放中",
    "硬件告警中": "硬件告警中",
    "告警中": "硬件告警中",
    "告警": "硬件告警中",
    "硬件告警": "硬件告警中",
    "alarm": "硬件告警中",
    "warning": "硬件告警中",
    "待确认中": "待确认中",
    "待确认": "待确认中",
    "确认中": "待确认中",
    "pending": "待确认中",
    "pending_proposal": "待确认中",
    "awaiting_confirm": "待确认中",
}

_TASK_STATE_SUBSTR_ALIASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("待确认", "确认中", "pending", "proposal", "awaiting"), "待确认中"),
    (("硬件告警", "告警", "alarm", "warning"), "硬件告警中"),
    (("导航", "移动中", "navigat", "moving"), "导航移动中"),
    (("跟随", "follow"), "跟随中"),
    (("健身", "计数", "workout", "counting", "exercise"), "健身计数中"),
    (("投影", "播放中", "project", "presentation", "ppt"), "投影播放中"),
)


def normalize_task_state(task_state: Any) -> str:
    if task_state is None:
        return "无"
    raw = str(task_state).strip()
    if not raw:
        return "无"
    if raw in VALID_TASK_STATES:
        return raw
    low = raw.lower().replace(" ", "").replace("-", "_")
    if low in _TASK_STATE_EXACT_ALIASES:
        return _TASK_STATE_EXACT_ALIASES[low]
    for keys, canon in _TASK_STATE_SUBSTR_ALIASES:
        if any(k in low for k in keys):
            return canon
    return "无"


def is_active_task_state(task_state: Any) -> bool:
    return normalize_task_state(task_state) != "无"


def compensate_aec_loudness(loudness_dbfs: float | None, ai_speaking: bool) -> float | None:
    if loudness_dbfs is None:
        return None
    val = float(loudness_dbfs)
    if ai_speaking:
        val += 3.5
    return round(val, 1)


def clip_history(
    history: list[dict[str, str]] | None,
    *,
    max_msgs: int = 6,
    max_chars: int = 72,
) -> str:
    if not history or max_msgs <= 0:
        return "（暂无历史对话）"
    lines: list[str] = []
    for m in list(history)[-max_msgs:]:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "user")
        prefix = "用户" if role == "user" else "助手"
        raw_c = str(m.get("content", ""))[: max(max_chars * 4, 256)]
        content = _normalize_prompt_field(raw_c)
        if len(content) > max_chars:
            content = content[: max_chars - 1] + "…"
        if content:
            lines.append(f"{prefix}: {content}")
    return "\n".join(lines) if lines else "（暂无历史对话）"


def format_gate_5state_user_prompt(
    *,
    text: str,
    ai_speaking: bool,
    is_prefix: bool,
    task_state: str = "无",
    delta_t_s: float | None,
    eou_prob: float,
    loudness_dbfs: float | None,
    hf_ratio: float,
    dur_s: float,
    tags: Iterable[str] | None,
    recent_history: list[dict[str, str]] | None,
    cam_on: bool = False,  # Ignored in pure-semantic v4 (kept for signature compatibility)
    scene: str = "未知",    # Ignored in pure-semantic v4
    pose: str = "未知",     # Ignored in pure-semantic v4
    lip: str = "未知",      # Ignored in pure-semantic v4
    apply_aec_comp: bool = False,
) -> str:
    del cam_on, scene, pose, lip
    state_str = "AI正在播报" if ai_speaking else "AI静默倾听"
    stage_str = "流式前缀" if is_prefix else "完整句"
    tstate = normalize_task_state(task_state)
    dt_str = "首轮(无前序)" if delta_t_s is None else f"{max(0.0, float(delta_t_s)):.1f}s"
    eou_str = f"{max(0.0, min(1.0, float(eou_prob))):.2f}"

    loud_val = compensate_aec_loudness(loudness_dbfs, ai_speaking) if apply_aec_comp else loudness_dbfs
    loud_str = "未知" if loud_val is None else f"{float(loud_val):.1f}dBFS"
    hf_str = f"{max(0.0, min(1.0, float(hf_ratio))):.4f}"
    dur_str = f"{max(0.05, float(dur_s)):.2f}s"

    tag_list = [_normalize_prompt_field(str(tag)) for tag in (tags or ())]
    tags_str = ", ".join(tag for tag in tag_list if tag) or "无"

    hist_block = clip_history(recent_history)
    clean_text = normalize_gate_transcript(text)

    return (
        f"交互状态: {state_str} | 阶段: {stage_str} | 任务态: {tstate} | 距上轮Δt: {dt_str} | EoU: {eou_str}\n"
        f"声学特征: 响度={loud_str} | 高频比={hf_str} | 时长={dur_str}\n"
        f"副语言标签: {tags_str}\n"
        f"最近对话:\n{hist_block}\n"
        f"实时转写: 「{clean_text}」\n"
        f"{PROMPT_FOOTER}"
    )


def parse_history_from_user_prompt(user_prompt: str) -> list[dict[str, str]]:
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


def parse_gate_5state_prompt(user_prompt: str) -> dict[str, Any]:
    if not user_prompt:
        raise ValueError("Empty prompt")
    lines = user_prompt.splitlines()
    head = lines[0] if lines else ""

    m_txt = re.search(r"实时转写: 「([\s\S]*?)」\n" + re.escape(PROMPT_FOOTER), user_prompt)
    if not m_txt:
        raise ValueError("Missing 实时转写 anchor")
    text = m_txt.group(1)

    m_task = re.search(r"任务态:\s*([^|]+)", head)
    task_state = normalize_task_state(m_task.group(1).strip() if m_task else "无")

    m_dt = re.search(r"距上轮Δt:\s*([^|]+)", head)
    dt_raw = m_dt.group(1).strip() if m_dt else "首轮(无前序)"
    if "首轮" in dt_raw:
        delta_t_s: float | None = None
    else:
        try:
            delta_t_s = float(re.sub(r"[^\d.]", "", dt_raw) or "0.0")
        except ValueError:
            delta_t_s = None

    m_eou = re.search(r"EoU:\s*([0-9.]+)", head)
    eou_prob = float(m_eou.group(1)) if m_eou else 0.0

    ac_line = lines[1] if len(lines) > 1 else ""
    m_loud = re.search(r"响度=([^|\n]+)", ac_line)
    loudness_raw = m_loud.group(1).strip() if m_loud else "未知"
    loudness_unknown = loudness_raw == "未知"
    m_hf = re.search(r"高频比=([0-9.]+)", ac_line)
    hf_ratio = float(m_hf.group(1)) if m_hf else 0.0
    m_dur = re.search(r"时长=([0-9.]+)s", ac_line)
    dur_s = float(m_dur.group(1)) if m_dur else 0.0

    tags_line = next((l for l in lines if l.startswith("副语言标签:")), "副语言标签: 无")
    tags = [t.strip() for t in tags_line.split(":", 1)[1].split(",") if t.strip() and t.strip() != "无"]

    return {
        "ai_speaking": "AI正在播报" in head,
        "is_prefix": "流式前缀" in head,
        "task_state": task_state,
        "delta_t_s": delta_t_s,
        "eou_prob": eou_prob,
        "loudness_raw": loudness_raw,
        "loudness_unknown": loudness_unknown,
        "hf_ratio": hf_ratio,
        "dur_s": dur_s,
        "tags": tags,
        "cam_on": False,
        "scene": "未知",
        "pose": "未知",
        "lip": "未知",
        "history": parse_history_from_user_prompt(user_prompt),
        "text": text,
    }


def assert_valid_prompt(user_prompt: str) -> None:
    if not user_prompt or "实时转写: 「" not in user_prompt:
        raise ValueError("Missing 实时转写 anchor")
    residues = find_sensitive_residues(user_prompt)
    if residues:
        kinds = sorted({k for k, _ in residues})
        raise ValueError(f"Forbidden sensitive/visual residue in prompt: {kinds}")
    if not user_prompt.endswith(PROMPT_FOOTER):
        raise ValueError("Malformed prompt footer")


def valid_indices_for_prompt(user_prompt: str) -> tuple[int, ...]:
    head = user_prompt.splitlines()[0] if user_prompt else ""
    if "AI正在播报" in head:
        if "流式前缀" in head:
            return (0, 1, 2, 3, 4)  # C, K, B, W, R
        return (0, 1, 2, 4)         # C, K, B, R
    return (0, 1, 4)                # C, K, R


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
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(prompt_str, add_special_tokens=False)


def trim_user_prompt_to_budget(
    tokenizer: Any,
    user_prompt: str,
    *,
    max_prompt_tokens: int = 768,
    system_prompt: str = GATE_SYSTEM_PROMPT,
) -> tuple[str, list[int], bool]:
    if len(user_prompt) > 4096:
        raise GatePromptTooLong("user_prompt exceeds max length (4096 chars)")
    assert_valid_prompt(user_prompt)
    ids = encode_gate_prompt_ids(tokenizer, user_prompt, system_prompt=system_prompt)
    if len(ids) <= max_prompt_tokens:
        return user_prompt, ids, False

    m = re.search(r"^(?P<head>[\s\S]*?最近对话:\n)(?P<hist>[\s\S]+?)(?P<tail>\n实时转写: 「[\s\S]*)$", user_prompt)
    if not m:
        raise ValueError("Cannot trim prompt without 最近对话 / 实时转写 anchors")

    head, tail = m.group("head"), m.group("tail")
    hist_items = parse_history_from_user_prompt(user_prompt)[-6:]

    for keep_n in (4, 2, 1, 0):
        if keep_n >= len(hist_items) and keep_n != 0:
            continue
        new_hist = clip_history(hist_items, max_msgs=keep_n, max_chars=72)
        cand = f"{head}{new_hist}{tail}"
        c_ids = encode_gate_prompt_ids(tokenizer, cand, system_prompt=system_prompt)
        if len(c_ids) <= max_prompt_tokens:
            assert_valid_prompt(cand)
            return cand, c_ids, True

    raise GatePromptTooLong(f"Prompt still exceeds max_prompt_tokens={max_prompt_tokens}")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


# ---------------------------------------------------------------------------
# Focus-slice classification (reused by trainer & evaluator; pure semantic!)
# ---------------------------------------------------------------------------
V3_FOCUS_GROUPS: dict[str, tuple[str, ...]] = {
    "proactive_confirm_reject": ("confirm_proposal", "decline_proposal", "confirm_resume", "decline_resume", "proposal_", "pending_confirm"),
    "ppt": ("b_ppt_control", "ur_v9_ppt"),
    "modify_in_place": ("b_modify_in_place", "ur_v9_modify"),
    "partial_cancel": ("b_partial_cancel", "ur_v9_partial_cancel"),
    "autonomy": ("b_autonomy_manage", "ur_v9_autonomy"),
    "memory": ("b_memory_interaction", "ur_v9_memory"),
    "pause_resume": ("b_pause_resume_abandon", "ur_v9_pause_resume"),
    "implicit_k": ("b_implicit_semantics", "imk3_implicit", "ur_v9_implicit_k"),
    "short_idle_r": ("idle_ultrashort_tics_r", "idle_post_dialogue_residue_r", "ur_idle_tic_redline"),
    "homophone": ("asr_homophone_pos", "skill_homophone_safety", "ur_asr_homophone"),
    "matched_task_pairs": ("matched_task_pairs",),
    "matched_triplets": ("matched_triplets",),
    "early_barge_in": ("barge_prefix_early", "ur_barge_prefix_k", "ur_barge_prefix_c"),
    "bystander_semantic_r": ("bystander", "multi_peer_r", "third_person", "silent_lip_tv_r", "phone_delivery", "selftalk"),
}

V3_CORE_FOCUS_TAGS: tuple[str, ...] = (
    "proactive_confirm_reject",
    "ppt",
    "modify_in_place",
    "partial_cancel",
    "autonomy",
    "memory",
    "pause_resume",
    "implicit_k",
    "short_idle_r",
    "homophone",
    "early_barge_in",
    "bystander_semantic_r",
)

V3_NEW_SKILL_TAGS: tuple[str, ...] = (
    "ppt",
    "modify_in_place",
    "partial_cancel",
    "autonomy",
    "memory",
    "pause_resume",
    "implicit_k",
)

_PPT_TEXT_RE = re.compile(
    r"PPT|幻灯片|下一页|上一页|往后翻|往前翻|翻页|第[一二三四五六七八九十\d]+页|第\s*\d+\s*页|"
    r"回到第一页|现在第几页|关闭\s*PPT",
    re.IGNORECASE,
)
_MODIFY_TEXT_RE = re.compile(
    r"改成|调成|加到|减到|少做|多做|换个片子|换一部|慢一点|快一点|声音(?:调|小|大)|音量(?:调|小|大)|"
    r"先别开灯直接放"
)
_PARTIAL_CANCEL_TEXT_RE = re.compile(r"别找了|别去了|先别开灯|只停|别关|只导航|继续放|只开灯|别开投影")
_AUTONOMY_TEXT_RE = re.compile(r"授权|自动开灯|自动关灯|自动权限|撤销.{0,6}授权|允许你自动|以后.{0,8}自动")
_MEMORY_TEXT_RE = re.compile(r"记住|忘掉|忘记|删除.{0,8}记录|查一下我的|放哪了|平时在哪|常在哪个房间|禁区记录|提醒")
_PAUSE_TEXT_RE = re.compile(r"暂停|继续刚才|接着放|接着来|先停一下|不做了|放弃|恢复.{0,6}(?:继续|导航|任务)")
_IMPLICIT_TEXT_RE = re.compile(r"好暗|太黑|看不清|刺眼|好闷|有点暗|太亮|好热|好冷|有点闷")
_DEVICE_VERB_RE = re.compile(r"打开|关闭|开灯|关灯|开一下|关一下|调亮|调暗|调低|调高|投影|导航|播放|暂停|继续|停")
_HOMOPHONE_TEXT_RE = re.compile(r"礼想|李想|理响|投石机|前设|后设|继承人|指金|扶卧撑")


def _row_text(row: dict[str, Any]) -> str:
    text = row.get("text")
    if isinstance(text, str) and text:
        return text
    up = row.get("user_prompt")
    if isinstance(up, str):
        try:
            return str(parse_gate_5state_prompt(up)["text"])
        except ValueError:
            return ""
    return ""


def v3_focus_tags(row: dict[str, Any]) -> frozenset[str]:
    slice_l = str(row.get("slice", "") or row.get("suite", "") or "").lower()
    text = _row_text(row)
    nchars = len(strip_all_punct(text))
    ts = normalize_task_state(row.get("task_state"))
    label = str(row.get("label", "") or "")
    ai = to_bool(row.get("ai_speaking", False))
    is_prefix = to_bool(row.get("is_prefix", False))
    pair_id = str(row.get("pair_id", "") or "").lower()

    tags: set[str] = set()
    for tag, keys in V3_FOCUS_GROUPS.items():
        if any(k in slice_l for k in keys):
            tags.add(tag)

    if ts == "待确认中":
        tags.add("proactive_confirm_reject")
    if _PPT_TEXT_RE.search(text):
        tags.add("ppt")
    if ts != "无" and _MODIFY_TEXT_RE.search(text):
        tags.add("modify_in_place")
    if ts != "无" and _PARTIAL_CANCEL_TEXT_RE.search(text):
        tags.add("partial_cancel")
    if _AUTONOMY_TEXT_RE.search(text):
        tags.add("autonomy")
    if _MEMORY_TEXT_RE.search(text):
        tags.add("memory")
    if _PAUSE_TEXT_RE.search(text):
        tags.add("pause_resume")
    if ts == "无" and label == "K" and not ai and _IMPLICIT_TEXT_RE.search(text) and not _DEVICE_VERB_RE.search(text):
        tags.add("implicit_k")
    if _HOMOPHONE_TEXT_RE.search(text):
        tags.add("homophone")
    if (not ai) and label == "R" and nchars <= 4:
        tags.add("short_idle_r")
    if pair_id.startswith("mtp") or "task_pair" in pair_id or "matched_task" in pair_id:
        tags.add("matched_task_pairs")
    if pair_id.startswith("trip_") or pair_id.startswith("vc_") or "triplet" in pair_id:
        tags.add("matched_triplets")
    if ai and is_prefix and label in ("C", "K"):
        tags.add("early_barge_in")

    return frozenset(tags)


__all__ = [
    "SCHEMA_VERSION",
    "GATE_LABELS",
    "PROMPT_FOOTER",
    "BOT_NAME",
    "LABEL_NAMES",
    "VALID_SCENES",
    "VALID_POSES",
    "VALID_LIPS",
    "GatePromptTooLong",
    "normalize_gate_transcript",
    "VALID_TASK_STATES",
    "ACTIVE_TASK_STATES",
    "GATE_SYSTEM_PROMPT",
    "SENSITIVE_RESIDUE_PATTERNS",
    "V3_FOCUS_GROUPS",
    "V3_CORE_FOCUS_TAGS",
    "V3_NEW_SKILL_TAGS",
    "strip_all_punct",
    "to_bool",
    "find_sensitive_residues",
    "normalize_task_state",
    "is_active_task_state",
    "compensate_aec_loudness",
    "clip_history",
    "format_gate_5state_user_prompt",
    "parse_history_from_user_prompt",
    "parse_gate_5state_prompt",
    "assert_valid_prompt",
    "valid_indices_for_prompt",
    "valid_labels_for_prompt",
    "assert_valid_state_label",
    "encode_gate_prompt_ids",
    "trim_user_prompt_to_budget",
    "wilson_ci",
    "v3_focus_tags",
]
