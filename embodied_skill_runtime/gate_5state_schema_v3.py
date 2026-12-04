"""Canonical 5-State Embodied Vision Gate Schema (`embodied-vision-5state-lixiang-v3`).

Unifies the addressing gate + Fast-Chat (C) vs Embodied-Skill/Hardware (K) routing into a
single ~19ms static CUDA-Graph forward pass over 5 labels:
  C - Fast Chat / Live Visual QA / Speaker Identity QA & Person Memory (Qwen3.8-Omni)
  K - Embodied Skill / Smart Home / Navigation / PPT / Photo / Weather / Hardware / Autonomy
  B - Backchannel during AI speaking (do not interrupt)
  W - Incomplete streaming prefix during AI speaking (wait for more words)
  R - Reject (bystander chat, continuous multi-person chat, 3rd-person, phone, self-talk,
      TV/static, idle 1~4 char filler / disfluency / VAD fragment)

Hard invariants:
  - Zero voiceprint (`声纹=`) or relative-anchor (`音量差=`) fields in Gate prompt.
  - Strictly loudness-invariant (training & runtime pass `响度=未知` by default).
  - Zero real-person identifiers (`LJX` / `ljx` / `林嘉欣`) and zero API keys (`sk-`).
  - Supports 7 Li Xiang task states:
      `无 | 导航移动中 | 跟随中 | 健身计数中 | 投影播放中 | 硬件告警中 | 待确认中`
    where `待确认中` means the robot just issued a proactive proposal (35s PendingProposal)
    or an AWAITING_CONFIRM task-resume question.
  - Explicitly models far-field degraded visual regimes (`MEDIUM`: pose!=未知, lip=未知;
    `LOW`: pose=未知, lip=未知).

All v2 public interfaces are kept byte-for-byte compatible:
  format_gate_5state_user_prompt / valid_labels_for_prompt / valid_indices_for_prompt /
  assert_valid_prompt / assert_valid_state_label / normalize_task_state /
  trim_user_prompt_to_budget / wilson_ci / encode_gate_prompt_ids / clip_history.
"""
from __future__ import annotations

import math
import re
from typing import Any, Iterable

SCHEMA_VERSION = "embodied-vision-5state-lixiang-v3"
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
    "你是室内机器人「理想同学」全双工视听门控，仅输出单字符(C/K/B/W/R)：\n"
    "C=快对话/实时画面问答(手里拿的/穿搭/报错/几人)/身份与认人记忆(谁在跟你说话/我是谁/记住我叫XX/忘掉我)；\n"
    "K=具身技能硬件(导航跟随/灯光家电/寻宠投食/拍照录像/投影PPT翻页/健身计数/提醒天气/电量锁轮自检急停/能力边界拒答)，"
    "含热改(改成4个/声音小点继续)、局部取消(猫别找了电影继续放/只停导航)、暂停恢复放弃、"
    "自主授权撤销(以后书房暗了自动开灯)、记忆查改忘(钥匙放哪了/忘掉健身偏好)；"
    "正视且明确对机器人说的无动词环境诉求(屋里好暗/太黑了看不清)判K；\n"
    "B=播报期附和；W=播报期未完前缀；R=拒识(旁人聊天/第三人称/电话/自言自语/静音唇动/"
    "闲时1~4字语气词口癖或ASR断片如哦嗯啊行吧目前来说测是)；\n"
    "待确认中=机器人刚提议或追问恢复(要不要开灯/要继续导航吗)，简短确认拒绝"
    "(好/开吧/行/继续/不用了/算了/先别开)判K(闲聊提议可C)，严禁判B；普通播报无提议时同类短附和才判B。\n"
    "视觉：正视+同步(含长静默突转提问)积极响应；侧向旁人或静止无唤醒词判R(含刚聊完转头与旁人说)；"
    "中距(唇动=未知)按朝向判；远距(朝向=未知且唇动=未知)多人防插话(闲聊/模糊问句判R，"
    "仅唤醒词或明确身份/控制判C/K)，单人清晰指令判C/K。"
)

# ---------------------------------------------------------------------------
# Privacy / safety residue guards (shared by schema assertions, training & audit)
# ---------------------------------------------------------------------------
SENSITIVE_RESIDUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("real_name_ljx", re.compile(r"ljx", re.IGNORECASE)),
    ("real_name_linjiaxin", re.compile(r"林嘉欣")),
    ("legacy_wakeword_xiaozhi", re.compile(r"小智")),
    ("voiceprint_field", re.compile(r"声纹\s*=")),
    ("relative_loudness_field", re.compile(r"音量差\s*=")),
    ("api_key_sk", re.compile(r"(?<![A-Za-z0-9])sk-")),
)

_PUNCT_RE = re.compile(r"[\s，。！？、；：\"'“”‘’（）()\[\]【】,.!?;:·—\-~…]+")


def strip_all_punct(text: str) -> str:
    return _PUNCT_RE.sub("", (text or "").strip()).lower()


def to_bool(value: Any) -> bool:
    """Tolerant bool coercion for JSON/CSV rows (``"false"`` must stay False)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def find_sensitive_residues(text: str) -> list[tuple[str, str]]:
    """Return ``[(kind, matched_text), ...]`` for every forbidden residue found."""
    if not text:
        return []
    hits: list[tuple[str, str]] = []
    for kind, pat in SENSITIVE_RESIDUE_PATTERNS:
        for m in pat.finditer(text):
            hits.append((kind, m.group(0)))
    return hits


# ---------------------------------------------------------------------------
# Task-state normalization (v3: 7 states + tolerant aliases)
# ---------------------------------------------------------------------------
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

# Ordered substring fallbacks (most specific first; `无` is never a substring key).
_TASK_STATE_SUBSTR_ALIASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("待确认", "确认中", "pending", "proposal", "awaiting"), "待确认中"),
    (("硬件告警", "告警", "alarm", "warning"), "硬件告警中"),
    (("导航", "移动中", "navigat", "moving"), "导航移动中"),
    (("跟随", "follow"), "跟随中"),
    (("健身", "计数", "workout", "counting", "exercise"), "健身计数中"),
    (("投影", "播放中", "project", "presentation", "ppt"), "投影播放中"),
)


def normalize_task_state(task_state: Any) -> str:
    """Normalize any task-state spelling to one of :data:`VALID_TASK_STATES`.

    Unknown / missing values collapse to ``"无"`` (never raises), preserving the
    v2 behaviour where an out-of-vocabulary state is treated as idle.
    """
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


# ---------------------------------------------------------------------------
# Prompt rendering / parsing
# ---------------------------------------------------------------------------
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
    if not history:
        return "（暂无历史对话）"
    lines: list[str] = []
    for m in history[-max_msgs:]:
        role = m.get("role", "user")
        prefix = "用户" if role == "user" else "助手"
        content = re.sub(r"\s+", " ", str(m.get("content", ""))).strip()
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
    cam_on: bool = False,
    scene: str = "未知",
    pose: str = "未知",
    lip: str = "未知",
    apply_aec_comp: bool = False,
) -> str:
    state_str = "AI正在播报" if ai_speaking else "AI静默倾听"
    stage_str = "流式前缀" if is_prefix else "完整句"
    tstate = normalize_task_state(task_state)
    dt_str = "首轮(无前序)" if delta_t_s is None else f"{max(0.0, float(delta_t_s)):.1f}s"
    eou_str = f"{max(0.0, min(1.0, float(eou_prob))):.2f}"

    loud_val = compensate_aec_loudness(loudness_dbfs, ai_speaking) if apply_aec_comp else loudness_dbfs
    loud_str = "未知" if loud_val is None else f"{float(loud_val):.1f}dBFS"
    hf_str = f"{max(0.0, min(1.0, float(hf_ratio))):.4f}"
    dur_str = f"{max(0.05, float(dur_s)):.2f}s"

    tag_list = [str(t).strip() for t in (tags or []) if str(t).strip()]
    tags_str = ", ".join(tag_list) if tag_list else "无"

    if cam_on:
        vis_str = f"摄像头=开启 | 画面={scene} | 朝向={pose} | 唇动={lip}"
    else:
        vis_str = "摄像头=关闭"

    hist_block = clip_history(recent_history)
    clean_text = re.sub(r"\s+", " ", str(text or "")).strip()

    return (
        f"交互状态: {state_str} | 阶段: {stage_str} | 任务态: {tstate} | 距上轮Δt: {dt_str} | EoU: {eou_str}\n"
        f"声学特征: 响度={loud_str} | 高频比={hf_str} | 时长={dur_str}\n"
        f"副语言标签: {tags_str}\n"
        f"视觉特征: {vis_str}\n"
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
    """Parse a rendered gate prompt back into structured fields.

    Raises ``ValueError`` if the mandatory anchors are missing. This is the
    canonical parser used by the audit script (and is useful for debugging).
    """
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

    vis_line = next((l for l in lines if l.startswith("视觉特征:")), "")
    cam_on = "摄像头=开启" in vis_line
    scene = pose = lip = "未知"
    if cam_on:
        m_sc = re.search(r"画面=([^|\s]+)", vis_line)
        m_ps = re.search(r"朝向=([^|\s]+)", vis_line)
        m_lp = re.search(r"唇动=([^|\s]+)", vis_line)
        if m_sc:
            scene = m_sc.group(1).strip()
        if m_ps:
            pose = m_ps.group(1).strip()
        if m_lp:
            lip = m_lp.group(1).strip()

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
        "cam_on": cam_on,
        "scene": scene,
        "pose": pose,
        "lip": lip,
        "history": parse_history_from_user_prompt(user_prompt),
        "text": text,
    }


def assert_valid_prompt(user_prompt: str) -> None:
    if not user_prompt or "实时转写: 「" not in user_prompt:
        raise ValueError("Missing 实时转写 anchor")
    residues = find_sensitive_residues(user_prompt)
    if residues:
        kinds = sorted({k for k, _ in residues})
        raise ValueError(f"Forbidden sensitive residue in prompt: {kinds}")
    if "声纹=" in user_prompt or "音量差=" in user_prompt:
        raise ValueError("Forbidden legacy voiceprint/rel_db field in prompt")
    if not user_prompt.endswith(PROMPT_FOOTER):
        raise ValueError("Malformed prompt footer")


def valid_indices_for_prompt(user_prompt: str) -> tuple[int, ...]:
    """Candidate indices in GATE_LABELS = ('C', 'K', 'B', 'W', 'R')."""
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
    max_prompt_tokens: int = 832,
    system_prompt: str = GATE_SYSTEM_PROMPT,
) -> tuple[str, list[int], bool]:
    ids = encode_gate_prompt_ids(tokenizer, user_prompt, system_prompt=system_prompt)
    if len(ids) <= max_prompt_tokens:
        return user_prompt, ids, False

    m = re.search(r"^(?P<head>[\s\S]*?最近对话:\n)(?P<hist>[\s\S]+?)(?P<tail>\n实时转写: 「[\s\S]*)$", user_prompt)
    if not m:
        raise ValueError("Cannot trim prompt without 最近对话 / 实时转写 anchors")

    head, tail = m.group("head"), m.group("tail")
    hist_items = parse_history_from_user_prompt(user_prompt)

    for keep_n in range(len(hist_items) - 1, -1, -1):
        new_hist = clip_history(hist_items, max_msgs=keep_n, max_chars=72)
        cand = f"{head}{new_hist}{tail}"
        c_ids = encode_gate_prompt_ids(tokenizer, cand, system_prompt=system_prompt)
        if len(c_ids) <= max_prompt_tokens:
            assert_valid_prompt(cand)
            return cand, c_ids, True

    m_t = re.search(r"^\n实时转写: 「([\s\S]*)」\n" + re.escape(PROMPT_FOOTER) + r"$", tail)
    if not m_t:
        raise ValueError("Malformed tail during trim")
    transcript = m_t.group(1)
    for keep_chars in (160, 120, 90, 64):
        trimmed_t = transcript[-keep_chars:] if len(transcript) > keep_chars else transcript
        cand = f"{head}（暂无历史对话）\n实时转写: 「{trimmed_t}」\n{PROMPT_FOOTER}"
        c_ids = encode_gate_prompt_ids(tokenizer, cand, system_prompt=system_prompt)
        if len(c_ids) <= max_prompt_tokens:
            assert_valid_prompt(cand)
            return cand, c_ids, True

    raise ValueError(f"Prompt still exceeds max_prompt_tokens={max_prompt_tokens}")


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
# v3 slice taxonomy (shared by build / train / audit)
# ---------------------------------------------------------------------------
# Slice-name keyword groups. Matching is case-insensitive substring matching so
# shard builders can freely prefix/suffix names (e.g. ``shard3_ppt_flip_k``).
V3_FOCUS_GROUPS: dict[str, tuple[str, ...]] = {
    "proactive_confirm_reject": (
        "proactive", "confirm", "pending", "proposal", "resume_confirm", "待确认", "提议", "抢答",
    ),
    "ppt": ("ppt", "slide", "presentation", "翻页", "放映"),
    "modify_in_place": ("modify", "hot_modify", "in_place", "in-place", "task_modify", "热改", "局部改"),
    "partial_cancel": ("partial", "local_cancel", "局部取消", "部分取消"),
    "autonomy": ("autonomy", "authoriz", "授权", "自主"),
    "memory": ("memory", "remember", "forget", "记忆", "mem_"),
    "pause_resume": ("pause", "resume", "breakpoint", "断点", "暂停", "恢复", "abandon", "放弃"),
    "implicit_k": ("implicit", "no_verb", "no-verb", "nov_", "ambient", "隐式", "环境诉求"),
    "short_idle_r": (
        "short_idle", "idle_noise", "vad_frag", "filler", "disfluen", "语气词", "口癖", "断片", "noise",
    ),
    "homophone": ("homophone", "asr_noise", "asr_error", "同音", "错字"),
    "matched_task_pairs": ("matched_task", "task_pair", "task-state_pair", "mtp_", "mtp"),
    "matched_triplets": ("triplet", "trip_", "vc_", "visual_contrast"),
    "visual_multi": (
        "multi", "visual", "vision", "far_field", "medium", "identity", "bystander", "cam", "多人", "视觉",
    ),
    "early_barge_in": ("early", "prefix_ck", "barge_in_ck", "early_interrupt"),
}

V3_CORE_FOCUS_TAGS = (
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
    "matched_task_pairs",
    "matched_triplets",
)

V3_NEW_SKILL_TAGS = ("ppt", "modify_in_place", "partial_cancel", "autonomy", "memory", "pause_resume")

_PPT_TEXT_RE = re.compile(
    r"PPT|ppt|幻灯片|放映|下一页|上一页|往后翻|往前翻|翻页|第[一二三四五六七八九十\d]+页|第\s*\d+\s*页|"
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
    """Classify a dataset row into v3 focus slices.

    Combines (a) slice-name keyword matching, (b) structural features
    (task_state / ai_speaking / label / text length) and (c) text regex
    fallbacks. Returns an empty set for generic v2 rows.
    """
    slice_l = str(row.get("slice", "") or "").lower()
    text = _row_text(row)
    text_l = text.lower()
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

    # Structural / text fallbacks ------------------------------------------------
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
    if (
        ts == "无"
        and label == "K"
        and not ai
        and _IMPLICIT_TEXT_RE.search(text)
        and not _DEVICE_VERB_RE.search(text)
    ):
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
    if text_l and ts == "无" and label in ("C", "K", "R") and ("多人" in slice_l or "multi" in slice_l):
        tags.add("visual_multi")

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
