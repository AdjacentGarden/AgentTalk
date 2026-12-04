"""Isolated Asynchronous Memory Maintenance Process (`AsyncMemoryDaemon`).

Runs completely outside the real-time voice/vision/orchestrator process (via `spawn`
multiprocessing) so LLM semantic consolidation, conflict arbitration, and episode
compaction cause ZERO GIL or latency jitter on full-duplex audio/vision.

4-Stage Pipeline:
  - Stage 1: Edge debouncer & session aggregator (pure Python, 0 LLM cost)
  - Stage 2: Deterministic hard-fact direct updater (0 hallucination)
  - Stage 3: Micro-batched DeepSeek-Flash semantic consolidator (Typed Memory Patches)
             with clean offline deterministic fallback for CI/no-key environments
  - Stage 4: Periodic compaction, tombstone expiry & candidate decay
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import pathlib
import datetime
import queue
import re
import threading
import time
from typing import Any, Optional, Sequence

from .deepseek_client import DeepSeekFlashClient
from .world_memory import WorldGraphStore


def _daemon_log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _safe_float_val(val: Any, default: float) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _parse_source_event_id(value: Any) -> int:
    if type(value) is int:
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            pass
    return 0


_TASK_RECEIPT_FACTS = {
    "fitness_counter": ("健身计数", "", ("exercise", "count", "target_count")),
    "inspect_pet_here": ("宠物观察", "", ("pet_name", "pet_detected", "found")),
    "iot_set_device": ("智能设备操作", "", ("display_name", "power")),
    "media_player": ("媒体播放操作", "media", ("title", "state")),
    "navigate_to_room": ("室内导航", "", ()),
    "presentation_control": ("演示文稿操作", "presentation", ("title", "state", "page", "total_pages")),
}
_TASK_SUMMARY_LIMIT = 480


def _task_receipt_for_consolidation(
    event: dict[str, Any], payload: dict[str, Any], receipt: dict[str, Any], tool: str,
) -> Optional[dict[str, Any]]:
    ok = bool(payload.get("ok"))
    room = str(payload.get("room_name") or receipt.get("room") or "").strip()[:80]
    raw_summary = payload.get("summary")
    summary = raw_summary.strip()[:_TASK_SUMMARY_LIMIT] if isinstance(raw_summary, str) else ""
    if not summary and ok and receipt and tool in _TASK_RECEIPT_FACTS:
        label, group, fields = _TASK_RECEIPT_FACTS[tool]
        source = receipt.get(group) if group else receipt
        details = []
        if isinstance(source, dict):
            for key in fields:
                value = source.get(key)
                if type(value) in (str, int, bool):
                    details.append(f"{key}={str(value).strip()[:80]}")
        heading = f"{room} · {label}已完成" if room else f"{label}已完成"
        summary = " · ".join([heading, *details])[:_TASK_SUMMARY_LIMIT]
    if not summary:
        return None
    # Include the producer's ownership context and verified facts without the raw tool receipt.
    semantic_payload = {
        "tool": tool[:80],
        "ok": ok,
        "room_name": room,
        "scene": str(payload.get("scene") or "")[:80],
        "summary": summary,
    }
    for key in ("caller_role", "caller_principal_id", "speaker_person_id", "speaker", "person_id"):
        if isinstance(value := payload.get(key), str) and value:
            semantic_payload[key] = value
    return {**event, "payload": semantic_payload}


MEMORY_CONSOLIDATOR_SYSTEM_PROMPT = """你是家庭具身智能机器人的后台异步记忆维护引擎。
你的职责是从一批【上下文对话、实时自主感知观察、任务真实回执、外部查询结果】中，提炼真正值得长期记住或更新的结构化事实，输出严格 JSON。

严格遵守以下铁律：
1. 你只能产出记忆补丁（Memory Patches），绝不能修改机器人技能、工具或安全权限。
2. 严禁把“临时一次性的安排”（如“今天去客厅投一下”）写成长期默认偏好（is_explicit_default 必须为 false）；只有用户明确说“以后都/默认/记住”时 is_explicit_default 才为 true。
3. 严禁把执行失败的结果写成成功偏好或成功经历。
4. 严禁臆造没有出现在输入事件中的信息；如果没有值得更新的长期记忆，patches 输出空数组 []。
5. 严禁把用户的“忘掉/忘记/删除/取消某偏好、记忆或自动规则”指令本身写成保留旧内容的新 episode 或 scene_preference；遗忘与撤销由治理引擎直接清理。
6. 每条补丁必须包含 source_event_id，填写直接支撑这条变化的输入事件的原始整数 id。其他事件只提供上下文。
7. 只输出合法 JSON 对象，不要输出任何 markdown 围栏或多余解释，格式如下：
{
  "patches": [
    {"op": "UPSERT_PERSON_ATTR", "source_event_id": 123, "person": "姓名或ID", "key": "属性名", "value": "属性值", "category": "preference|health|schedule|habit|relation", "is_explicit": false, "confidence": 0.85},
    {"op": "SET_PERSON_ROLE", "source_event_id": 123, "person": "姓名或ID", "role": "owner|family|guest|member"},
    {"op": "UPSERT_PET", "source_event_id": 123, "name": "宠物名", "species": "猫|狗|pet", "breed": "", "appearance": "", "favorite_spots": [], "forbidden_zones": [], "care_rules": {}, "is_explicit": false},
    {"op": "RECORD_PET_FED", "source_event_id": 123, "name": "宠物名"},
    {"op": "UPSERT_OBJECT", "source_event_id": 123, "object_name": "物品名", "room_name": "房间名", "spot_detail": "具体位置", "is_explicit": false},
    {"op": "PROPOSE_SCENE_PREF", "source_event_id": 123, "scene": "projection|fitness|lighting|pet_care|welcome", "owner_scope": "global或人名", "key": "default_location|default_content|habit", "value": "值", "room_name": "", "is_explicit_default": false},
    {"op": "ADD_EPISODE", "source_event_id": 123, "summary": "精炼客观事实摘要", "kind": "dialogue|observation|task", "room_name": "", "actors": [], "pets": [], "importance": 0.6}
  ],
  "wakeup_hint": {
    "worth_proactive_check": false,
    "reason": "仅当出现值得 ProactiveAgent 自主审视的新变化/冲突/未闭环事项时填简短客观说明"
  }
}"""


_EXPLICIT_MEMORY_REQUEST = re.compile(
    r"^(?:(?:理想同学|小智)[，,\s]*)?(?:(?:请|帮我)[，,\s]*)*"
    r"(?:记住|记一下|记着|以后|今后|默认)"
)
_EXPLICIT_ENGLISH_OBJECT_LOCATION = re.compile(
    r"(?:please\s+)?remember\s+(?:that\s+)?(?:the\s+)?"
    r"(?P<object>[a-z][a-z0-9 -]{0,39}?)\s+(?:is|are)\s+(?:now\s+)?in\s+(?:the\s+)?"
    r"(?P<room>[a-z][a-z0-9 -]{0,59}?)\s*[.!]?",
    re.IGNORECASE,
)
_PET_FEEDING_REPORT = re.compile(r"刚喂(?:过|完)|喂过了|已经喂了|刚给[^，。！？!?]+喂完")
_PET_FEEDING_NEGATION = re.compile(r"没有|没|未曾|尚未|并未|从未|还未|不曾|不是|不要|别")
_EXPLICIT_PATCH_FIELDS = {
    "UPSERT_PERSON_ATTR": ("person", "key", "value", "category"),
    "UPSERT_PET": ("name", "species", "breed", "appearance", "favorite_spots", "forbidden_zones", "care_rules"),
    "UPSERT_OBJECT": ("object_name", "room_name", "spot_detail"),
    "PROPOSE_SCENE_PREF": ("scene", "owner_scope", "key", "value", "room_name"),
}


_EXPLICIT_PATCH_DEFAULTS: dict[str, dict[str, Any]] = {
    "UPSERT_PET": {
        "breed": "", "appearance": "", "favorite_spots": [], "forbidden_zones": [], "care_rules": {},
    },
    "UPSERT_OBJECT": {"spot_detail": ""},
}


def _has_explicit_patch_evidence(
    patch: dict[str, Any], evidence: Sequence[dict[str, Any]],
) -> bool:
    """Grant explicit authority only to a typed value corroborated by its source event."""
    operation = str(patch.get("op") or "").strip().upper()
    fields = _EXPLICIT_PATCH_FIELDS.get(operation)
    flag = "is_explicit_default" if operation == "PROPOSE_SCENE_PREF" else "is_explicit"
    if fields is None or patch.get(flag) is not True:
        return False
    defaults = _EXPLICIT_PATCH_DEFAULTS.get(operation, {})
    return any(
        candidate["op"] == operation and candidate.get(flag) is True
        and all(
            patch.get(field, defaults.get(field)) == candidate.get(field, defaults.get(field))
            for field in fields
        )
        for candidate in evidence
    )


def _confirmed_pet_feeding_clauses(dialogue: str) -> list[str]:
    reports: list[str] = []
    for clause in re.findall(r"[^，,。！？!?；;]+[。！？!?]?", dialogue):
        if clause.rstrip(" 。！!").endswith(("?", "？", "吗", "么")):
            continue
        report = _PET_FEEDING_REPORT.search(clause)
        if report and not _PET_FEEDING_NEGATION.search(clause[:report.start()]):
            reports.append(clause.casefold())
    return reports


def _deterministic_extract_patches(events: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], Optional[dict[str, Any]]]:
    """Zero-LLM offline semantic extractor fallback for CI / unconfigured API key."""
    patches: list[dict[str, Any]] = []
    wakeup: Optional[dict[str, Any]] = None

    for ev in events:
        etype = str(ev.get("event_type") or "")
        payload = ev.get("payload") or {}
        ev_id = int(ev.get("id") or 0)
        ev_ts = _safe_float_val(ev.get("ts"), time.time())
        ev_role = str(payload.get("caller_role") or ("user" if ("caller_role" in payload or "caller_principal_id" in payload) else "admin"))
        ev_pid = str(payload.get("caller_principal_id") or "")

        def _add_p(item: dict[str, Any]) -> None:
            item["_source_event_id"] = ev_id
            item["_source_event_ts"] = ev_ts
            item["_caller_role"] = ev_role
            item["_caller_principal_id"] = ev_pid
            patches.append(item)

        if etype == "dialogue_turn":
            role = str(payload.get("role") or "user")
            text = str(payload.get("text") or "").strip()
            speaker = str(payload.get("speaker") or payload.get("person_id") or "").strip()
            room = str(payload.get("room_name") or "").strip()
            if role != "user" or not text:
                continue

            is_explicit = bool(
                _EXPLICIT_MEMORY_REQUEST.match(text)
                and not re.search(r"(?:别|不要|不用|无需)\s*(?:再\s*)?(?:记住|记一下|记着)|[？?]$", text)
            )

            # Health / fitness constraint
            m_health = re.search(r"(膝盖[^，。！？]{1,12}|腰[^，。！？]{1,10}(?:不好|疼|痛)|对[^，。！？]{1,8}过敏)", text)
            if m_health and speaker:
                _add_p(
                    {
                        "op": "UPSERT_PERSON_ATTR",
                        "person": speaker,
                        "key": "健康约束",
                        "value": m_health.group(1),
                        "category": "health",
                        "is_explicit": is_explicit,
                        "confidence": 0.88 if is_explicit else 0.72,
                    }
                )
                _add_p(
                    {
                        "op": "ADD_EPISODE",
                        "summary": f"{speaker}提到{m_health.group(1)}",
                        "kind": "dialogue",
                        "room_name": room,
                        "actors": [speaker],
                        "importance": 0.75,
                    }
                )

            # Fitness preference
            m_fit = re.search(r"(喜欢|平时|习惯|通常|以后都?).{0,4}(俯卧撑|深蹲|引体向上)(?:做?(\d+|[一二两三四五六七八九十]+)个)?", text)
            if m_fit and speaker:
                val = m_fit.group(2) + (f"{m_fit.group(3)}个" if m_fit.group(3) else "")
                _add_p(
                    {
                        "op": "UPSERT_PERSON_ATTR",
                        "person": speaker,
                        "key": "运动偏好",
                        "value": val,
                        "category": "preference",
                        "is_explicit": is_explicit,
                        "confidence": 0.9 if is_explicit else 0.75,
                    }
                )

            # Pet profile introduction: "豆豆是我的橘猫" / "我家猫叫豆豆"
            m_pet = re.search(r"([\u4e00-\u9fffA-Za-z]{1,6})是我(?:家)?的?([\u4e00-\u9fff]{0,4}(?:猫|狗))", text)
            if not m_pet:
                m_pet2 = re.search(r"我(?:家)?(?:养了[一只条]?|的)?([\u4e00-\u9fff]{0,4}(?:猫|狗))叫([\u4e00-\u9fffA-Za-z]{1,6})", text)
                if m_pet2:
                    pet_name, breed = m_pet2.group(2), m_pet2.group(1)
                else:
                    pet_name, breed = "", ""
            else:
                pet_name, breed = m_pet.group(1), m_pet.group(2)
            if pet_name:
                species = "猫" if "猫" in breed else ("狗" if "狗" in breed else "pet")
                care: dict[str, Any] = {}
                m_food = re.search(r"(?:只吃|爱吃|吃)([\u4e00-\u9fff]{2,8})", text)
                if m_food:
                    care["food"] = m_food.group(1)
                m_feed_t = re.search(r"(每天[\u4e00-\u9fff0-9:：点半]{2,8})喂", text)
                if m_feed_t:
                    care["feed_schedule"] = m_feed_t.group(1)
                forb = []
                m_forb = re.search(r"(?:别让它去|不能去|禁区是?)([\u4e00-\u9fff]{2,8})", text)
                if m_forb:
                    forb.append(m_forb.group(1))
                _add_p(
                    {
                        "op": "UPSERT_PET",
                        "name": pet_name,
                        "species": species,
                        "breed": breed,
                        "care_rules": care,
                        "forbidden_zones": forb,
                        "is_explicit": True,
                    }
                )

            if _confirmed_pet_feeding_clauses(text):
                # Resolve the named pet against the live catalog inside the write transaction.
                _add_p({"op": "RECORD_PET_FED", "record_episode": True})

            # Object location: "钥匙放在客厅玄关" / "药盒在餐桌上"
            m_obj = re.search(r"(钥匙|眼镜|药盒|遥控器|护照|耳机|充电器)(?:常|平时|一般)?(?:放在|在)(客厅|卧室|书房|玄关|餐桌|走廊)([\u4e00-\u9fff]{0,8})", text)
            m_obj_english = _EXPLICIT_ENGLISH_OBJECT_LOCATION.fullmatch(text)
            if m_obj:
                _add_p(
                    {
                        "op": "UPSERT_OBJECT",
                        "object_name": m_obj.group(1),
                        "room_name": m_obj.group(2),
                        "spot_detail": m_obj.group(3),
                        "is_explicit": is_explicit or ("常" in text or "平时" in text),
                    }
                )
            elif m_obj_english:
                _add_p({
                    "op": "UPSERT_OBJECT",
                    "object_name": m_obj_english.group("object"),
                    "room_name": m_obj_english.group("room"),
                    "spot_detail": "",
                    "is_explicit": True,
                })

            # Explicit projection default: "以后投影都在书房" / "默认在客厅白墙投影"
            m_proj = re.search(r"(?:以后|默认).{0,6}(?:投影|放电影|放PPT).{0,4}(?:在|去)(客厅白墙|客厅|书房|卧室)", text)
            if not m_proj:
                m_proj = re.search(r"(?:以后|默认).{0,4}(?:在|去)(客厅白墙|客厅|书房|卧室).{0,4}(?:投影|放电影|放PPT)", text)
            if (
                m_proj and is_explicit
                and not re.search(r"不要|不用|不必|不能|别|不再|不在|不去|不投影", m_proj.group())
            ):
                _add_p(
                    {
                        "op": "PROPOSE_SCENE_PREF",
                        "scene": "projection",
                        "owner_scope": speaker or "global",
                        "key": "default_location",
                        "value": m_proj.group(1),
                        "room_name": m_proj.group(1),
                        "is_explicit_default": True,
                    }
                )

        elif etype == "task_receipt":
            summary = str(payload.get("summary") or "").strip()
            speaker = str(payload.get("speaker_person_id") or payload.get("speaker") or "").strip()
            if summary and payload.get("ok"):
                _add_p({
                    "op": "ADD_EPISODE",
                    "summary": summary,
                    "kind": "task",
                    "room_name": str(payload.get("room_name") or ""),
                    "actors": [speaker] if speaker else [],
                    "importance": 0.65,
                })

        elif etype == "external_query_result":
            topic = str(payload.get("topic") or "info")
            summary = str(payload.get("summary") or "").strip()
            if summary:
                _add_p(
                    {
                        "op": "ADD_EPISODE",
                        "summary": f"外部查询[{topic}]: {summary}",
                        "kind": "observation",
                        "importance": 0.65,
                    }
                )
                if any(k in summary for k in ("雨", "暴雨", "拥堵", "延误", "预警", "降温")):
                    wakeup = {"worth_proactive_check": True, "reason": f"外部查询结果出现显著变化: {summary[:80]}"}

        elif etype == "vision_caption":
            summary = str(payload.get("summary") or "").strip()
            room = str(payload.get("room_name") or "").strip()
            if summary:
                _add_p(
                    {
                        "op": "ADD_EPISODE",
                        "summary": summary,
                        "kind": "observation",
                        "room_name": room,
                        "importance": 0.55,
                    }
                )

    return patches, wakeup


class AsyncMemoryProcessor:
    """Core 4-stage memory processor (runs inside isolated child process or in-process tests)."""

    def __init__(
        self,
        wg: WorldGraphStore,
        llm: Optional[DeepSeekFlashClient] = None,
        *,
        person_debounce_s: float = 20.0,
        return_gap_s: float = 1800.0,
        use_llm: bool = True,
    ) -> None:
        self.wg = wg
        self.llm = llm
        self.person_debounce_s = float(person_debounce_s)
        self.return_gap_s = float(return_gap_s)
        self.use_llm = bool(use_llm)
        self._last_person_seen_cache: dict[tuple[str, str], float] = {}
        self.stats: dict[str, int] = {
            "batches": 0,
            "events_processed": 0,
            "stage2_writes": 0,
            "stage3_llm_calls": 0,
            "stage3_fallback_calls": 0,
            "patches_applied": 0,
            "tombstone_blocked": 0,
            "conflicts_detected": 0,
            "compactions": 0,
            "wal_checkpoint_errors": 0,
            "stale_generation_aborts": 0,
        }

    def process_pending_batch(self, *, limit: int = 30) -> dict[str, Any]:
        """Drain up to `limit` pending inbox events atomically guarded by reset generation."""
        batch_gen, events = self.wg.fetch_pending_inbox_with_reset_gen(limit=limit)
        if not events:
            return {"processed": 0, "insights": []}

        self.stats["batches"] += 1
        event_ids = [int(e["id"]) for e in events]
        semantic_events: list[dict[str, Any]] = []
        batch_pet_sightings: list[tuple[str, str, str, float, int]] = []
        batch_forget_entries: dict[int, dict[str, Any]] = {}
        explicit_remember_turns: dict[int, tuple[str, str, str, str, str, float]] = {}

        # Pre-scan in memory so Stage 3 LLM runs OUTSIDE the SQLite write transaction.
        prep_failed_ids: list[int] = []
        failed_id_set: set[int] = set()
        for ev in events:
          ev_id_p = int(ev.get("id") or 0)
          try:
            etype = str(ev.get("event_type") or "")
            payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
            if etype == "pet_sighting":
                pname = str(payload.get("pet_name") or "豆豆").strip()
                room = str(payload.get("room_name") or "客厅").strip()
                summary = str(payload.get("summary") or f"在{room}看到{pname}")
                batch_pet_sightings.append((pname, room, summary, _safe_float_val(ev.get("ts"), time.time()), ev_id_p))
            elif etype == "task_receipt":
                tool = str(payload.get("tool") or "")
                receipt = payload.get("receipt") if isinstance(payload.get("receipt"), dict) else {}
                if tool in ("memory_forget", "forget_memory") or (
                    tool == "autonomy_grant_manage" and bool(receipt.get("revoked"))
                ):
                    continue
                semantic_receipt = _task_receipt_for_consolidation(ev, payload, receipt, tool)
                if semantic_receipt is not None:
                    semantic_events.append(semantic_receipt)
            elif etype == "dialogue_turn":
                if str(payload.get("gate") or "A") == "R":
                    continue
                d_role = str(payload.get("role") or "user")
                d_text = str(payload.get("text") or "").strip()
                d_room = str(payload.get("room_name") or "").strip()
                d_speaker = str(payload.get("speaker") or payload.get("speaker_person_id") or "").strip()
                if d_role == "user" and d_text and not re.search(r"(人脸|刷脸|我是谁|我的身份|认出我|认识我)", d_text):
                    is_forget_cmd = bool(
                        re.search(
                            r"^(?:理想同学[，,]?|小智[，,]?)?(?:帮我|请)?(?:忘掉|忘记|别再?记(?:着|住)?|不要再?记(?:着|住)?|删掉|删除|清除).{1,28}",
                            d_text,
                        )
                    )
                    is_revoke_cmd = bool(
                        re.search(
                            r"^(?:理想同学[，,]?|小智[，,]?)?(?:帮我|请)?(?:撤销|取消).{0,16}(?:自动|授权)",
                            d_text,
                        )
                    )
                    if is_revoke_cmd:
                        continue
                    ev_crole = ("admin" if str(payload.get("caller_role") or "").strip().lower() == "admin" else "user")
                    ev_cpid = str(payload.get("caller_principal_id") or "")
                    if is_forget_cmd:
                        batch_forget_entries[ev_id_p] = {
                            "ts": _safe_float_val(ev.get("ts"), time.time()),
                            "text": d_text,
                            "speaker": d_speaker,
                            "caller_role": ev_crole,
                            "caller_principal_id": ev_cpid,
                            "kws": [k.lower() for k in (self.wg.extract_forget_keywords(d_text) or []) if k],
                        }
                        continue
                    if not re.search(r"(记住我叫|我叫|我的名字|忘掉|忘记|删掉|删除|清除|取消|撤销)", d_text):
                        m_rem = re.search(r"^(?:理想同学[，,]?|小智[，,]?)?(?:帮我|请)?(?:记住|记一下|记着)(?:我|我们|家里)?(.{2,36})", d_text)
                        if m_rem:
                            subj = m_rem.group(1).strip(" ，。！？,.!?“”\"'「」『』")
                            if len(subj) >= 2:
                                explicit_remember_turns[ev_id_p] = (
                                    subj, d_room or "客厅", d_speaker, ev_crole, ev_cpid,
                                    _safe_float_val(ev.get("ts"), time.time()),
                                )
                semantic_events.append(ev)
            elif etype in ("vision_caption", "external_query_result", "context_event"):
                semantic_events.append(ev)
          except Exception:
            if ev_id_p > 0 and ev_id_p not in failed_id_set:
                failed_id_set.add(ev_id_p)
                prep_failed_ids.append(ev_id_p)

        if failed_id_set:
            events = [e for e in events if int(e.get("id") or 0) not in failed_id_set]
            event_ids = [int(e["id"]) for e in events]

        def _forget_entry_matches_event(
            fe: dict[str, Any],
            *,
            target_speaker: str,
            target_role: str,
            target_principal_id: str,
            target_ts: float,
        ) -> bool:
            if target_ts > fe["ts"]:
                return False
            fe_role = str(fe.get("caller_role") or "user").strip().lower()
            fe_pid = str(fe.get("caller_principal_id") or "").strip()
            tr_role = str(target_role or "user").strip().lower()
            tr_pid = str(target_principal_id or "").strip()
            if fe_role != "admin" or tr_role != "admin":
                if (not fe_pid) or (not tr_pid) or (fe_pid != tr_pid):
                    return False
            es = str(fe.get("speaker") or "").strip()
            ts = str(target_speaker or "").strip()
            if es and ts:
                return es == ts
            if es and not ts:
                return bool(fe_pid and fe_pid == tr_pid)
            if (not es) and ts:
                return bool(fe_pid and fe_pid == tr_pid) or len(self.wg.list_persons()) <= 1
            return (fe_role == "admin" and tr_role == "admin") or bool(fe_pid and fe_pid == tr_pid)

        if batch_forget_entries and semantic_events:
            filtered_sem: list[dict[str, Any]] = []
            for e in semantic_events:
                pl = e.get("payload") if isinstance(e.get("payload"), dict) else {}
                ev_spk = str(pl.get("speaker") or pl.get("speaker_person_id") or pl.get("person_id") or "").strip()
                ev_role = ("admin" if str(pl.get("caller_role") or "").strip().lower() == "admin" else "user")
                ev_pid = str(pl.get("caller_principal_id") or "")
                ev_ts = _safe_float_val(e.get("ts"), time.time())
                pl_blob = json.dumps(pl, ensure_ascii=False).lower()
                blocked = any(
                    _forget_entry_matches_event(fe, target_speaker=ev_spk, target_role=ev_role, target_principal_id=ev_pid, target_ts=ev_ts)
                    and any(kw in pl_blob for kw in fe["kws"])
                    for fe in batch_forget_entries.values()
                )
                if not blocked:
                    filtered_sem.append(e)
            semantic_events = filtered_sem

        patches: list[dict[str, Any]] = []
        wakeup_hints: list[tuple[str, str, dict[str, Any], list[int]]] = []
        if semantic_events:
            grouped_sem: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
            for s_ev in semantic_events:
                s_pl = s_ev.get("payload") if isinstance(s_ev.get("payload"), dict) else {}
                s_role = ("admin" if str(s_pl.get("caller_role") or "").strip().lower() == "admin" else "user")
                s_pid = str(s_pl.get("caller_principal_id") or "")
                retry_id = int(s_ev["id"]) if s_ev.get("retry_count", 0) else 0
                grouped_sem.setdefault((s_role, s_pid, retry_id), []).append(s_ev)

            good_sem: list[dict[str, Any]] = []
            for (grp_role, grp_pid, _), grp_evs in grouped_sem.items():
                grp_min_ts = min((_safe_float_val(e.get("ts"), 0.0) for e in grp_evs), default=time.time()) or time.time()
                ev_ts_by_id = {int(e.get("id") or 0): _safe_float_val(e.get("ts"), grp_min_ts) for e in grp_evs if int(e.get("id") or 0) > 0}
                grp_eid = min(ev_ts_by_id.keys()) if ev_ts_by_id else 0
                grp_eids_all = sorted(ev_ts_by_id.keys())
                try:
                    p_grp, w_grp = self._consolidate_semantic_batch(grp_evs, caller_role=grp_role, caller_principal_id=grp_pid)
                    for item_p in p_grp:
                        if isinstance(item_p, dict):
                            raw_sid = item_p.get("_source_event_id") or item_p.get("source_event_id")
                            src_eid = _parse_source_event_id(raw_sid)
                            clean_p = {k: v for k, v in item_p.items() if not str(k).startswith("_")}
                            clean_p["_caller_role"] = grp_role
                            clean_p["_caller_principal_id"] = grp_pid
                            if src_eid in ev_ts_by_id:
                                clean_p["_source_event_ts"] = ev_ts_by_id[src_eid]
                                clean_p["_source_event_id"] = src_eid
                                clean_p["_source_event_ids"] = [src_eid]
                            else:
                                # Preserve earliest timestamp across grouped events so older pre-forget events cannot inherit a newer ts
                                clean_p["_source_event_ts"] = grp_min_ts
                                clean_p["_source_event_id"] = grp_eid
                                clean_p["_source_event_ids"] = grp_eids_all
                            patches.append(clean_p)
                    if w_grp and w_grp.get("worth_proactive_check"):
                        wakeup_hints.append((grp_role, grp_pid, w_grp, grp_eids_all))
                    good_sem.extend(grp_evs)
                except Exception:
                    for s_ev in grp_evs:
                        s_id = int(s_ev.get("id") or 0)
                        s_ts = _safe_float_val(s_ev.get("ts"), time.time())
                        try:
                            p_one, w_one = self._consolidate_semantic_batch([s_ev], caller_role=grp_role, caller_principal_id=grp_pid)
                            for item_p in p_one:
                                if isinstance(item_p, dict):
                                    clean_p = {k: v for k, v in item_p.items() if not str(k).startswith("_")}
                                    clean_p["_caller_role"] = grp_role
                                    clean_p["_caller_principal_id"] = grp_pid
                                    clean_p["_source_event_ts"] = s_ts
                                    clean_p["_source_event_id"] = s_id
                                    clean_p["_source_event_ids"] = [s_id]
                                    patches.append(clean_p)
                            if w_one and w_one.get("worth_proactive_check"):
                                wakeup_hints.append((grp_role, grp_pid, w_one, [s_id]))
                            good_sem.append(s_ev)
                        except Exception:
                            if s_id > 0:
                                prep_failed_ids.append(s_id)
            semantic_events = good_sem
            if prep_failed_ids:
                pf_set = set(prep_failed_ids)
                events = [e for e in events if int(e.get("id") or 0) not in pf_set]
                event_ids = [int(e["id"]) for e in events]

        if prep_failed_ids:
            try:
                self.wg.record_inbox_failure(prep_failed_ids, error="semantic_prep_error")
            except Exception:
                pass
        if not event_ids:
            return {"processed": 0, "insights": [], "prep_failed": len(prep_failed_ids)}

        events_by_id = {int(event["id"]): event for event in events}
        # The model can suggest a patch. Only independent parsing of its actual
        # source dialogue can corroborate a promotion to explicit authority.
        source_patches, _ = _deterministic_extract_patches([
            event for event in semantic_events
            if event["event_type"] == "dialogue_turn" and isinstance(event.get("payload"), dict)
        ])
        explicit_evidence: dict[int, list[dict[str, Any]]] = {}
        for source_patch in source_patches:
            explicit_evidence.setdefault(source_patch["_source_event_id"], []).append(source_patch)

        failed_in_tx: set[int] = set()
        rejected_pet_event_ids: set[int] = set()
        seen_cache = (
            dict(self._last_person_seen_cache)
            if getattr(self, "_last_seen_cache_rgen", None) == batch_gen else {}
        )

        def _apply_event(ev: dict[str, Any], local_insights: list[dict[str, Any]]) -> None:
            ev_id = int(ev["id"])
            self.stats["events_processed"] += 1
            etype = str(ev.get("event_type") or "")
            payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
            ev_ts = _safe_float_val(ev.get("ts"), time.time())

            if etype == "vision_person_seen":
                person_ref = str(payload.get("person_id") or payload.get("display_name") or "").strip()
                room = str(payload.get("room_name") or "客厅").strip()
                if not person_ref:
                    return
                prof = self.wg.get_person_profile(person_ref, include_owner=True)
                if not prof:
                    return
                canon_pid = str(prof.get("person_id") or person_ref)
                dkey = (canon_pid, room)
                prev_cache = seen_cache.get(dkey, 0.0)
                if prof.get("last_room") == room and (ev_ts - prev_cache) < self.person_debounce_s:
                    return
                if not self.wg.update_person_last_room(canon_pid, room, ts=ev_ts):
                    return
                max_age = max(self.person_debounce_s * 4.0, 600.0)
                if len(seen_cache) >= 256:
                    stale_ks = [k for k, ts_v in seen_cache.items() if (ev_ts - ts_v) > max_age]
                    for sk in stale_ks:
                        seen_cache.pop(sk, None)
                    while len(seen_cache) >= 256:
                        seen_cache.pop(next(iter(seen_cache)))
                seen_cache[dkey] = ev_ts

                prev_seen = _safe_float_val(prof.get("last_seen_at"), 0.0)
                self.stats["stage2_writes"] += 1
                profile_owner = str(prof["owner_principal_id"]).strip()
                observer_pid = str(payload.get("caller_principal_id") or "").strip()
                observation_session = str(payload.get("session_id") or "").strip()
                vps_owner_pid = profile_owner or observer_pid
                vps_owner_role = ("admin" if str(payload.get("caller_role") or "").strip().lower() == "admin" else "user")
                if prev_seen > 0 and (ev_ts - prev_seen) >= self.return_gap_s:
                    name = str(prof.get("display_name") or canon_pid)
                    self.wg.add_episode(
                        f"{name}回到{room}（距上次见面超过{int((ev_ts - prev_seen)//60)}分钟）",
                        kind="observation",
                        room_name=room,
                        actors=[canon_pid if profile_owner else name],
                        importance=0.7,
                        ts=ev_ts,
                        source_event_ts=ev_ts,
                        owner_principal_id=vps_owner_pid,
                    )
                    if observation_session and (
                        not observer_pid or type(payload.get("session_reset_gen")) is not int
                        or (profile_owner and profile_owner != observer_pid)
                        or (not profile_owner and vps_owner_role != "admin" and canon_pid != observer_pid)
                    ):
                        return
                    local_insights.append(
                        {
                            "source": "memory_daemon",
                            "kind": "person_returned",
                            "owner_role": vps_owner_role,
                            "owner_principal_id": vps_owner_pid,
                            "person_id": canon_pid,
                            "session_id": observation_session,
                            "session_reset_gen": payload.get("session_reset_gen"),
                            "person": name,
                            "room_name": room,
                            "reason": f"{name}刚回到{room}",
                            "ts": ev_ts,
                        }
                    )
            elif etype == "pet_sighting":
                pname = str(payload.get("pet_name") or "豆豆").strip()
                room = str(payload.get("room_name") or "客厅").strip()
                summary = str(payload.get("summary") or f"在{room}看到{pname}")
                s_res = self.wg.record_pet_sighting(
                    pname, room, summary=summary,
                    confidence=_safe_float_val(payload.get("confidence"), 0.9),
                    ts=ev_ts,
                )
                if s_res.get("ok"):
                    self.wg.add_episode(summary, kind="observation", room_name=room, pets=[pname], importance=0.65, ts=ev_ts, source_event_ts=ev_ts)
                    self.stats["stage2_writes"] += 1
                elif s_res.get("rejected") == "tombstoned":
                    rejected_pet_event_ids.add(ev_id)
                    self.stats["tombstone_blocked"] += 1
            elif etype == "task_receipt":
                tool = str(payload.get("tool") or "")
                ok = bool(payload.get("ok", False))
                scene = str(payload.get("scene") or "")
                r_role = str(payload.get("caller_role") or "").strip().lower()
                r_pid = str(payload.get("caller_principal_id") or "").strip()
                speaker = str(payload.get("speaker_person_id") or payload.get("speaker") or "").strip()
                receipt = payload.get("receipt") if isinstance(payload.get("receipt"), dict) else {}
                room = str(payload.get("room_name") or receipt.get("room") or receipt.get("room_name") or "").strip()
                if not ok and tool == "navigate_to_room" and room and "drift" in str(receipt.get("error") or "").lower():
                    if self.wg.mark_room_stale(room, event_ts=ev_ts):
                        self.stats["stage2_writes"] += 1
                if ok and tool == "inspect_pet_here" and receipt.get("pet_detected", receipt.get("found")):
                    pname = str(receipt.get("pet_name") or "豆豆")
                    sighting = self.wg.record_pet_sighting(
                        pname, room or "客厅", summary=str(receipt.get("detail") or f"在{room}找到{pname}"), ts=ev_ts,
                    )
                    if sighting.get("rejected") == "tombstoned":
                        rejected_pet_event_ids.add(ev_id)
                        self.stats["tombstone_blocked"] += 1
                        return
                    self.stats["stage2_writes"] += 1
                if ok and scene:
                    eff_scope = r_pid or speaker or ("_admin_internal" if r_role == "admin" else "")
                    if eff_scope:
                        written = self.wg.record_scene_session(
                            scene,
                            {"tool": tool, "receipt": receipt},
                            owner_scope=eff_scope,
                            room_name=room,
                            event_ts=ev_ts,
                        )
                        if written.get("ok"):
                            self.stats["stage2_writes"] += 1
            elif etype == "proactive_note":
                summary = str(payload.get("summary") or "").strip()
                room = str(payload.get("room_name") or "").strip()
                if summary:
                    self.wg.add_episode(
                        summary,
                        kind="observation",
                        room_name=room,
                        actors=payload.get("actors") if isinstance(payload.get("actors"), list) else [],
                        pets=payload.get("pets") if isinstance(payload.get("pets"), list) else [],
                        importance=_safe_float_val(payload.get("importance"), 0.6),
                        source="realtime_observation",
                        ts=ev_ts,
                        source_event_ts=ev_ts,
                        owner_principal_id=str(payload.get("caller_principal_id") or payload.get("owner_principal_id") or ""),
                    )
                    self.stats["stage2_writes"] += 1
            elif ev_id in batch_forget_entries:
                fe = batch_forget_entries[ev_id]
                self.wg.forget_matching_memory_by_text(
                    fe["text"],
                    speaker_person_id=fe["speaker"],
                    reason="user_forget",
                    caller_role=fe["caller_role"],
                    caller_principal_id=fe["caller_principal_id"],
                    trusted_only_speaker=True,
                    allow_single_person_fallback=False,
                    forget_before_ts=fe["ts"],
                )
                self.stats["stage2_writes"] += 1

        def _apply_patch(patch: dict[str, Any], local_insights: list[dict[str, Any]]) -> None:
            source_id = patch["_source_event_id"]
            source_event = events_by_id[source_id]
            source = source_event.get("payload")
            source = source if isinstance(source, dict) else {}
            user_dialogue = source_event["event_type"] == "dialogue_turn" and source.get("role", "user") == "user"
            res = self._apply_typed_patch(
                patch,
                default_speaker=str(source.get("speaker") or source.get("speaker_person_id") or source.get("person_id") or "").strip(),
                default_room=str(source.get("room_name") or "").strip(),
                source_dialogue=str(source.get("text") or "").strip() if user_dialogue else "",
                explicit_evidence=(
                    len(patch["_source_event_ids"]) == 1
                    and _has_explicit_patch_evidence(patch, explicit_evidence.get(source_id, ()))
                ),
            )
            if res.get("ok"):
                self.stats["patches_applied"] += 1
            elif res.get("rejected") == "tombstoned":
                self.stats["tombstone_blocked"] += 1
            elif res.get("conflict"):
                self.stats["conflicts_detected"] += 1
                conf_role = str(patch.get("_caller_role") or "user").strip().lower()
                conf_pid = str(patch.get("_caller_principal_id") or "").strip()
                conf_person_id = str(res.get("person_id") or "").strip()
                if (not conf_pid) and conf_person_id:
                    try:
                        pr_row = self.wg._conn.execute(
                            "SELECT owner_principal_id FROM person_memory WHERE person_id = ?",
                            (conf_person_id,),
                        ).fetchone()
                        if pr_row and str(pr_row["owner_principal_id"] or "").strip():
                            conf_pid = str(pr_row["owner_principal_id"]).strip()
                            conf_role = "user"
                    except Exception:
                        pass
                conf_topic = str(res.get("attr_key") or res.get("pref_key") or res.get("object_name") or "个人记忆")
                local_insights.append(
                    {
                        "source": "memory_daemon",
                        "kind": "memory_conflict",
                        "owner_role": conf_role,
                        "owner_principal_id": conf_pid,
                        "person_id": conf_person_id,
                        "detail": res,
                        "reason": f"检测到记忆冲突待确认: {conf_topic}",
                        "ts": time.time(),
                    }
                )

        def _apply_remember(remember: tuple[str, str, str, str, str, float]) -> None:
            subj, rm, rem_spk, rem_role, rem_pid, rem_ts = remember
            s_low = subj.lower()
            if any(
                _forget_entry_matches_event(fe, target_speaker=rem_spk, target_role=rem_role, target_principal_id=rem_pid, target_ts=rem_ts)
                and any(kw in s_low for kw in fe["kws"])
                for fe in batch_forget_entries.values()
            ):
                return
            recent_eps = self.wg.list_recent_episodes(
                limit=12,
                allowed_owner_principals=([rem_pid] if (rem_role != "admin" and rem_pid) else None),
                allowed_actors=([rem_pid, rem_spk] if rem_role != "admin" else None),
            )
            eff_actor = rem_spk or (rem_pid if rem_role != "admin" else "")
            if eff_actor:
                spk_parts: list[str] = []
                if rem_spk:
                    try:
                        for attr in self.wg.list_person_attributes(rem_spk, include_candidates=False):
                            spk_parts.append(f"{attr.get('attr_key', '')} {attr.get('attr_value', '')}")
                    except Exception:
                        pass
                for e in recent_eps:
                    acts = [str(a) for a in (e.get("actors") or [])]
                    if eff_actor in acts or (rem_pid and str(e.get("owner_principal_id") or "") == rem_pid):
                        spk_parts.append(str(e.get("summary") or ""))
                if s_low in " ".join(spk_parts).lower():
                    return
            elif rem_role == "admin":
                wc_txt = str((self.wg.build_working_card(include_episodes=True, role="admin") or {}).get("text") or "")
                if s_low in " ".join([wc_txt] + [str(e.get("summary") or "") for e in recent_eps]).lower():
                    return
            else:
                return
            actors_l = [eff_actor] if eff_actor else ["用户"]
            self.wg.add_episode(
                f"{eff_actor or '用户'}在{rm}明确要求记住：{subj}",
                kind="dialogue",
                room_name=rm,
                actors=actors_l,
                importance=0.78,
                source="user_explicit",
                ts=rem_ts,
                source_event_ts=rem_ts,
                owner_principal_id=rem_pid,
            )
            self.stats["stage2_writes"] += 1


        # A coalesced patch depends on its whole source group for rollback and acknowledgement.
        unit_for_event = {event_id: event_id for event_id in event_ids}
        for patch in patches:
            source_ids = patch["_source_event_ids"]
            if len(source_ids) > 1:
                for event_id in source_ids:
                    unit_for_event[event_id] = source_ids[0]
        unit_events: dict[int, list[dict[str, Any]]] = {}
        for ev in sorted(events, key=lambda event: (event["ts"], event["id"])):
            unit_events.setdefault(unit_for_event[ev["id"]], []).append(ev)
        unit_patches: dict[int, list[dict[str, Any]]] = {}
        for patch in patches:
            unit_patches.setdefault(unit_for_event[patch["_source_event_id"]], []).append(patch)

        def _apply_atomic_batch(live_event_ids: Optional[set[int]] = None) -> dict[str, Any]:
            local_insights: list[dict[str, Any]] = []
            applied_ids: list[int] = []
            apply_counters = ("events_processed", "stage2_writes", "patches_applied", "tombstone_blocked", "conflicts_detected")
            for unit_id, evs in unit_events.items():
                unit_ids = [int(ev["id"]) for ev in evs]
                if live_event_ids is not None and any(eid not in live_event_ids for eid in unit_ids):
                    continue
                unit_insights: list[dict[str, Any]] = []
                seen_before = dict(seen_cache)
                stats_before = {key: self.stats[key] for key in apply_counters}
                failed_ids = unit_ids
                self.wg._conn.execute("SAVEPOINT memory_event")
                try:
                    for ev in evs:
                        failed_ids = [int(ev["id"])]
                        _apply_event(ev, unit_insights)
                    for patch in unit_patches.get(unit_id, ()):
                        failed_ids = patch["_source_event_ids"]
                        if rejected_pet_event_ids.isdisjoint(failed_ids):
                            _apply_patch(patch, unit_insights)
                    for eid in unit_ids:
                        if eid in explicit_remember_turns:
                            failed_ids = [eid]
                            _apply_remember(explicit_remember_turns[eid])
                    self.wg._conn.execute("RELEASE SAVEPOINT memory_event")
                except Exception:
                    self.wg._conn.execute("ROLLBACK TO SAVEPOINT memory_event")
                    self.wg._conn.execute("RELEASE SAVEPOINT memory_event")
                    failed_in_tx.update(failed_ids)
                    seen_cache.clear()
                    seen_cache.update(seen_before)
                    self.stats.update(stats_before)
                else:
                    applied_ids.extend(unit_ids)
                    local_insights.extend(unit_insights)

            applied = set(applied_ids) - rejected_pet_event_ids
            active_hints = [
                (role, pid, hint) for role, pid, hint, source_ids in wakeup_hints
                if applied.issuperset(source_ids)
            ]
            for wh_role, wh_pid, wh_obj in active_hints[:4]:
                local_insights.append(
                    {
                        "source": "memory_daemon",
                        "kind": "semantic_update",
                        "owner_role": str(wh_role or "user").strip().lower(),
                        "owner_principal_id": str(wh_pid or "").strip(),
                        "reason": str(wh_obj.get("reason") or "记忆更新了值得关注的新信息"),
                        "ts": time.time(),
                    }
                )

            for pname, room, summary, ev_ts, ps_eid in batch_pet_sightings:
                if ps_eid not in applied:
                    continue
                pet = self.wg.get_pet(pname)
                if (
                    pet and pet["last_seen_at"] == ev_ts and pet["last_room"] == room
                    and any(z and z in f"{room} {summary}" for z in (pet.get("forbidden_zones") or []))
                ):
                    local_insights.append(
                        {
                            "source": "memory_daemon",
                            "kind": "pet_forbidden_zone",
                            "pet": pname,
                            "room_name": room,
                            "reason": f"检测到宠物{pname}进入关注禁区: {summary}",
                            "ts": ev_ts,
                        }
                    )
            return {"processed": len(applied_ids), "insights": local_insights, "_ack_ids": applied_ids}

        tx_res = self.wg.commit_memory_daemon_batch(
            expected_reset_gen=batch_gen,
            event_ids=event_ids,
            apply_fn=_apply_atomic_batch,
            worker_note=f"s2={self.stats['stage2_writes']},s3={len(semantic_events)}",
        )
        if tx_res.get("ok"):
            self._last_person_seen_cache = seen_cache
            self._last_seen_cache_rgen = batch_gen
            if failed_in_tx:
                try:
                    self.wg.record_inbox_failure(sorted(failed_in_tx), error="event_savepoint_rollback")
                except Exception:
                    pass

        if tx_res.get("aborted") == "memory_generation_changed":
            self.stats["stale_generation_aborts"] += 1
            return {"processed": 0, "insights": [], "aborted": "memory_generation_changed"}

        cgen = int(tx_res.get("content_memory_gen") or 0)
        rgen = int(tx_res.get("reset_epoch_gen") or batch_gen)
        final_insights = []
        for ins in (tx_res.get("insights") or []):
            if isinstance(ins, dict):
                ins["reset_epoch_gen"] = rgen
                ins["content_memory_gen"] = cgen
                final_insights.append(ins)
        return {"processed": int(tx_res.get("processed") or 0), "batch_events": len(event_ids), "insights": final_insights, "content_memory_gen": cgen, "reset_epoch_gen": rgen}

    def _consolidate_semantic_batch(
        self,
        semantic_events: Sequence[dict[str, Any]],
        *,
        caller_role: str = "admin",
        caller_principal_id: str = "",
    ) -> tuple[list[dict[str, Any]], Optional[dict[str, Any]]]:
        if self.use_llm and self.llm is not None and self.llm.configured:
            self.stats["stage3_llm_calls"] += 1
            wc = self.wg.build_working_card(
                include_episodes=True,
                max_chars=900,
                role=caller_role,
                principal_id=caller_principal_id,
            )
            user_prompt = (
                f"当前已有记忆摘要:\n{wc['text'] or '（空）'}\n\n"
                f"待处理的新增事件批次 ({len(semantic_events)} 条):\n"
                f"{json.dumps(list(semantic_events), ensure_ascii=False)}\n\n"
                "请输出 JSON 补丁："
            )
            parsed, _, meta = self.llm.chat_json(
                MEMORY_CONSOLIDATOR_SYSTEM_PROMPT,
                user_prompt,
                reasoning_effort="low",
                max_tokens=2048,
                temperature=0.0,
                timeout=30.0,
            )
            if meta.get("ok") and isinstance(parsed, dict):
                raw_patches = parsed.get("patches")
                patches: list[dict[str, Any]] = []
                event_ids = {int(event["id"]) for event in semantic_events}
                single_event_id = next(iter(event_ids)) if len(event_ids) == 1 else None
                for patch in raw_patches if isinstance(raw_patches, list) else ():
                    if not isinstance(patch, dict):
                        continue
                    source_id = _parse_source_event_id(patch.get("source_event_id"))
                    if source_id not in event_ids:
                        if single_event_id is None:
                            # The caller retries one event at a time before any writes or acknowledgements.
                            raise ValueError("semantic patch has no source event in its batch")
                        source_id = single_event_id
                    clean_patch = {k: v for k, v in patch.items() if not k.startswith("_") and k != "source_event_id"}
                    clean_patch["_source_event_id"] = source_id
                    patches.append(clean_patch)
                wh = parsed.get("wakeup_hint") if isinstance(parsed.get("wakeup_hint"), dict) else None
                return patches, wh

        self.stats["stage3_fallback_calls"] += 1
        return _deterministic_extract_patches(semantic_events)

    def _normalize_person_ref(self, raw_person: str, default_speaker: str = "") -> tuple[str, bool]:
        """Resolve a name or speaker and indicate when it was inferred from the current owner."""
        person_ref = str(raw_person or "").strip()
        generic = {"", "主人", "用户", "我", "本人", "owner", "user", "me"}
        if person_ref.lower() not in generic:
            return person_ref, False
        if default_speaker and default_speaker not in generic:
            return default_speaker, False
        owner_id = self.wg.get_primary_owner_ref()
        return (owner_id, True) if owner_id else ("", False)

    def _resolve_fed_pet(self, dialogue: str) -> Optional[dict[str, Any]]:
        reports = _confirmed_pet_feeding_clauses(dialogue)
        if not reports:
            return None
        matches = []
        for pet in self.wg.list_pets():
            name = pet["name"].casefold()
            if not name:
                continue
            name_pattern = re.compile(r"(?<![a-z0-9_])" + re.escape(name) + r"(?![a-z0-9_])")
            if any(name_pattern.search(report) for report in reports):
                matches.append(pet)
        return matches[0] if len(matches) == 1 else None

    def _apply_typed_patch(
        self,
        patch: dict[str, Any],
        *,
        default_speaker: str = "",
        default_room: str = "",
        source_dialogue: str = "",
        event_ts: Optional[float] = None,
        explicit_evidence: bool = False,
    ) -> dict[str, Any]:
        op = str(patch.get("op") or "").strip().upper()
        is_explicit = explicit_evidence and patch.get("is_explicit") is True
        source = "user_explicit" if is_explicit else "async_inferred"
        patch_role = str(patch.get("_caller_role") or "admin").strip().lower()
        patch_pid = str(patch.get("_caller_principal_id") or "").strip()
        patch_ts = _safe_float_val(patch.get("_source_event_ts"), event_ts) if (patch.get("_source_event_ts") is not None or event_ts is not None) else None

        if op == "UPSERT_PERSON_ATTR":
            person_ref, inferred_owner = self._normalize_person_ref(
                str(patch.get("person") or ""), default_speaker=default_speaker,
            )
            if not person_ref:
                if patch_role != "admin":
                    return {"ok": False, "rejected": "forbidden_principal"}
                key = str(patch.get("key") or "").strip()
                val = str(patch.get("value") or "").strip()
                cat = str(patch.get("category") or "preference").strip().lower()
                if val and (is_explicit or cat in ("preference", "health", "habit", "schedule")):
                    if not is_explicit and key and self.wg.is_tombstoned("person_attribute", "owner", key):
                        return {"ok": False, "rejected": "tombstoned"}
                    action = "明确要求记住" if is_explicit else "提到"
                    eid = self.wg.add_episode(
                        f"用户{action}个人{key or '偏好'}：{val}",
                        kind="dialogue",
                        room_name=default_room or "客厅",
                        actors=["用户"],
                        importance=0.8,
                        source=source,
                        source_event_ts=patch_ts,
                        owner_principal_id=patch_pid,
                    )
                    return {"ok": bool(eid), "episode_id": eid, "fallback_from": "unresolved_generic_person"}
                return {"ok": False, "skipped": "unresolved_generic_person"}
            if patch_role != "admin":
                owned = self.wg.resolve_owned_person_ids(patch_pid) if patch_pid else set()
                prof_chk = self.wg.get_person_profile(person_ref)
                target_chk = str((prof_chk or {}).get("person_id") or person_ref)
                if not owned or target_chk not in owned:
                    return {"ok": False, "rejected": "forbidden_principal"}
            return self.wg.upsert_person_attribute(
                person_ref,
                str(patch.get("key") or ""),
                str(patch.get("value") or ""),
                category=str(patch.get("category") or "preference"),
                source=source,
                confidence=_safe_float_val(patch.get("confidence"), (0.92 if is_explicit else 0.72)),
                create_person_if_missing=re.fullmatch(r"(?:per_[0-9a-f]{8}|p_[0-9a-f]{10})", person_ref, re.I) is None,
                event_ts=patch_ts,
                caller_role=patch_role,
                caller_principal_id=patch_pid,
                require_profile_at_event=inferred_owner,
            )
        if op == "SET_PERSON_ROLE":
            if patch_role != "admin":
                return {"ok": False, "rejected": "forbidden_role_mutation"}
            person_ref, _ = self._normalize_person_ref(
                str(patch.get("person") or ""), default_speaker=default_speaker,
            )
            if not person_ref:
                return {"ok": False, "skipped": "unresolved_generic_person"}
            ok = self.wg.set_person_role(person_ref, str(patch.get("role") or "member"), event_ts=patch_ts)
            return {"ok": ok, "op": op}
        if op == "UPSERT_PET":
            return self.wg.upsert_pet(
                str(patch.get("name") or ""),
                species=str(patch.get("species") or ""),
                breed=str(patch.get("breed") or ""),
                appearance=str(patch.get("appearance") or ""),
                favorite_spots=patch.get("favorite_spots") if isinstance(patch.get("favorite_spots"), list) else None,
                forbidden_zones=patch.get("forbidden_zones") if isinstance(patch.get("forbidden_zones"), list) else None,
                care_rules=patch.get("care_rules") if isinstance(patch.get("care_rules"), dict) else None,
                source=source,
                event_ts=patch_ts,
            )
        if op == "RECORD_PET_FED":
            pet = self._resolve_fed_pet(source_dialogue)
            if pet is None:
                return {"ok": False, "skipped": "unresolved_pet"}
            ok = self.wg.record_pet_fed(pet["pet_id"], ts=patch_ts)
            if ok and patch.get("record_episode") is True:
                self.wg.add_episode(
                    f"{default_speaker or '用户'}已喂食{pet['name']}",
                    kind="dialogue",
                    room_name=default_room,
                    actors=[default_speaker] if default_speaker else [],
                    pets=[pet["name"]],
                    importance=0.7,
                    source=source,
                    ts=patch_ts,
                    source_event_ts=patch_ts,
                    owner_principal_id=patch_pid,
                )
            return {"ok": ok, "op": op}
        if op == "UPSERT_OBJECT":
            return self.wg.upsert_object_location(
                str(patch.get("object_name") or ""),
                str(patch.get("room_name") or ""),
                spot_detail=str(patch.get("spot_detail") or ""),
                source=source,
                event_ts=patch_ts,
            )
        if op == "PROPOSE_SCENE_PREF":
            is_exp_def = explicit_evidence and patch.get("is_explicit_default") is True
            if patch_role != "admin":
                if not patch_pid:
                    return {"ok": False, "rejected": "forbidden_principal"}
                norm_scope = patch_pid
            else:
                raw_scope = str(patch.get("owner_scope") or "global").strip()
                if raw_scope.lower() == "global":
                    norm_scope = "global"
                else:
                    person_ref, _ = self._normalize_person_ref(raw_scope, default_speaker=default_speaker)
                    norm_scope = person_ref or "global"
            return self.wg.upsert_scene_preference(
                str(patch.get("scene") or ""),
                str(patch.get("key") or ""),
                patch.get("value"),
                owner_scope=norm_scope,
                room_name=str(patch.get("room_name") or ""),
                source="user_explicit" if is_exp_def else "async_inferred",
                verified=is_exp_def,
                is_explicit_default=is_exp_def,
                event_ts=patch_ts,
            )
        if op == "ADD_EPISODE":
            eid = self.wg.add_episode(
                str(patch.get("summary") or ""),
                kind=str(patch.get("kind") or "dialogue"),
                room_name=str(patch.get("room_name") or ""),
                actors=patch.get("actors") if isinstance(patch.get("actors"), list) else (),
                pets=patch.get("pets") if isinstance(patch.get("pets"), list) else (),
                importance=_safe_float_val(patch.get("importance"), 0.55),
                source=source,
                source_event_ts=patch_ts,
                owner_principal_id=patch_pid,
            )
            return {"ok": bool(eid), "episode_id": eid}
        return {"ok": False, "error": f"unknown_op:{op}"}

    def run_maintenance_cycle(self) -> dict[str, int]:
        """Stage 4: Periodic compaction, expired tombstone cleanup, processed inbox pruning & WAL checkpoint."""
        self.stats["compactions"] += 1
        tomb_removed = self.wg.prune_expired_tombstones()
        ep_removed = self.wg.compact_old_episodes(max_raw_keep=80, min_age_s=3600.0)
        inbox_removed = self.wg.prune_processed_inbox(older_than_s=86400.0)
        wal_cp = self.wg.checkpoint_wal("PASSIVE")
        return {
            "tombstones_pruned": tomb_removed,
            "episodes_compacted": ep_removed,
            "inbox_pruned": inbox_removed,
            "wal_checkpointed_frames": int(wal_cp.get("checkpointed_frames", 0)),
        }


def _memory_daemon_worker_main(
    db_path_str: str,
    wake_q: Any,
    insight_q: Any,
    stop_evt: Any,
    config: dict[str, Any],
    shared_content_gen: Any = None,
) -> None:
    """Top-level spawn-safe entry point for the isolated AsyncMemoryDaemon OS process."""
    wg = WorldGraphStore(pathlib.Path(db_path_str))
    if shared_content_gen is not None:
        wg.attach_shared_content_gen(shared_content_gen, worker=True)
    use_llm = bool(config.get("use_llm", True))
    llm: Optional[DeepSeekFlashClient] = None
    if use_llm:
        llm = DeepSeekFlashClient(
            api_key=str(config.get("api_key") or ""),
            base_url=str(config.get("base_url") or ""),
            model=str(config.get("model") or ""),
            key_file=str(config.get("key_file") or ""),
            default_reasoning_effort=str(config.get("reasoning_effort") or "low"),
        )
    proc = AsyncMemoryProcessor(
        wg,
        llm=llm,
        person_debounce_s=float(config.get("person_debounce_s", 20.0)),
        return_gap_s=float(config.get("return_gap_s", 1800.0)),
        use_llm=use_llm,
    )
    poll_s = max(0.05, float(config.get("poll_interval_s", 0.4)))
    maint_interval_s = max(5.0, float(config.get("maintenance_interval_s", 600.0)))
    last_maint = time.monotonic()
    last_wal_cp = last_maint
    processed_since_wal_cp = 0

    try:
        while not stop_evt.is_set():
            try:
                _ = wake_q.get(timeout=poll_s)
                # Coalesce burst wakeups cleanly
                while True:
                    try:
                        wake_q.get_nowait()
                    except queue.Empty:
                        break
            except queue.Empty:
                pass
            except Exception:
                break

            if stop_evt.is_set():
                break

            try:
                res = proc.process_pending_batch(limit=40)
                processed_since_wal_cp += int(res.get("processed", 0))
                for ins in res.get("insights") or []:
                    try:
                        insight_q.put_nowait(ins)
                    except Exception:
                        pass
            except Exception:
                # Crash-isolate any transient error inside the daemon loop
                pass

            now_m = time.monotonic()
            if processed_since_wal_cp >= 50 or (now_m - last_wal_cp) >= 120.0:
                processed_since_wal_cp = 0
                last_wal_cp = now_m
                try:
                    cp_res = wg.checkpoint_wal("PASSIVE")
                    busy_f = int(cp_res.get("busy", 0))
                    inc_f = int(cp_res.get("incomplete_frames", 0))
                    if busy_f > 0 or inc_f > 0:
                        _daemon_log(f"[MemoryDaemon] WAL checkpoint incomplete={cp_res}")
                    wg.record_daemon_wal_stats({"errors": int(proc.stats.get("wal_checkpoint_errors", 0)), "busy_frames": busy_f, "incomplete_frames": inc_f})
                except Exception as cp_exc:
                    proc.stats["wal_checkpoint_errors"] += 1
                    try:
                        wg.record_daemon_wal_stats({"errors": int(proc.stats["wal_checkpoint_errors"]), "busy_frames": 0, "incomplete_frames": 0})
                    except Exception:
                        pass
                    _daemon_log(f"[MemoryDaemon] WAL checkpoint error: {cp_exc}")
            if (now_m - last_maint) >= maint_interval_s:
                last_maint = now_m
                last_wal_cp = now_m
                processed_since_wal_cp = 0
                try:
                    proc.run_maintenance_cycle()
                except Exception:
                    proc.stats["wal_checkpoint_errors"] += 1
    finally:
        try:
            wg.checkpoint_wal("PASSIVE")
        except Exception:
            pass
        wg.close()


class AsyncMemoryDaemon:
    """Controller managing the isolated OS child process for asynchronous memory maintenance."""

    def __init__(
        self,
        db_path: str | pathlib.Path,
        *,
        use_llm: bool = True,
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        key_file: str = "",
        reasoning_effort: str = "low",
        poll_interval_s: float = 0.25,
        maintenance_interval_s: float = 600.0,
        person_debounce_s: float = 20.0,
        return_gap_s: float = 1800.0,
    ) -> None:
        self.db_path = pathlib.Path(db_path)
        self._config = {
            "use_llm": bool(use_llm),
            "api_key": api_key,
            "base_url": base_url,
            "model": model,
            "key_file": key_file,
            "reasoning_effort": reasoning_effort,
            "poll_interval_s": float(poll_interval_s),
            "maintenance_interval_s": float(maintenance_interval_s),
            "person_debounce_s": float(person_debounce_s),
            "return_gap_s": float(return_gap_s),
        }
        self._ctx = mp.get_context("spawn")
        self._wake_q: Any = None
        self._insight_q: Any = None
        self._stop_evt: Any = None
        self._proc: Optional[mp.Process] = None
        self._started: bool = False
        self._stopping: bool = False
        self._last_restart_mono: float = 0.0
        self._lifecycle_lock = threading.Lock()
        self.shared_content_gen = self._ctx.RawArray("q", (0, 0))
        self._bound_wg: Any = None

    def _reap_locked(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.is_alive():
                    self._proc.terminate()
                self._proc.join(timeout=1.5)
            except Exception:
                pass
            self._proc = None
        for q in (self._wake_q, self._insight_q):
            if q is not None:
                try:
                    q.close()
                    q.join_thread()
                except Exception:
                    pass
        self._wake_q = None
        self._insight_q = None

    def _start_locked(self) -> int:
        if self._proc is not None and self._proc.is_alive():
            return int(self._proc.pid or 0)
        self._reap_locked()
        self._stopping = False
        self._started = True
        prev_cgen = max(self.shared_content_gen)
        if self._bound_wg is not None and hasattr(self._bound_wg, "get_memory_generation_fast"):
            prev_cgen = max(prev_cgen, int(self._bound_wg.get_memory_generation_fast()))
        self.shared_content_gen = self._ctx.RawArray("q", (prev_cgen, 0))
        if self._bound_wg is not None and hasattr(self._bound_wg, "attach_shared_content_gen"):
            self._bound_wg.attach_shared_content_gen(self.shared_content_gen)
        self._wake_q = self._ctx.Queue(maxsize=256)
        self._insight_q = self._ctx.Queue(maxsize=256)
        self._stop_evt = self._ctx.Event()
        self._proc = self._ctx.Process(
            target=_memory_daemon_worker_main,
            args=(str(self.db_path), self._wake_q, self._insight_q, self._stop_evt, dict(self._config), self.shared_content_gen),
            name="embodied-async-memory-daemon",
            daemon=True,
        )
        self._proc.start()
        return int(self._proc.pid or 0)

    def _ensure_alive_locked(self) -> None:
        if self._started and (not self._stopping) and not (self._proc is not None and self._proc.is_alive()):
            now_m = time.monotonic()
            if (now_m - self._last_restart_mono) >= 10.0:
                self._last_restart_mono = now_m
                _daemon_log("[MemoryDaemon] Worker exited unexpectedly; restarting...")
                try:
                    self._start_locked()
                except Exception as exc:
                    _daemon_log(f"[MemoryDaemon] Restart failed: {exc}")

    def bind_world_graph(self, wg: Any) -> None:
        with self._lifecycle_lock:
            previous = self._bound_wg
            if previous is wg:
                return
            if previous is not None and hasattr(previous, "attach_shared_content_gen"):
                previous.attach_shared_content_gen(None)
            if wg is not None and hasattr(wg, "attach_shared_content_gen"):
                wg.attach_shared_content_gen(self.shared_content_gen)
            self._bound_wg = wg

    def start(self) -> int:
        with self._lifecycle_lock:
            return self._start_locked()

    def is_alive(self) -> bool:
        with self._lifecycle_lock:
            return bool(self._proc is not None and self._proc.is_alive())

    @property
    def pid(self) -> int:
        with self._lifecycle_lock:
            return int(self._proc.pid or 0) if self._proc is not None else 0

    def notify(self) -> None:
        with self._lifecycle_lock:
            self._ensure_alive_locked()
            wake_q = self._wake_q
        if wake_q is None:
            return
        try:
            wake_q.put_nowait(1)
        except Exception:
            pass

    def drain_insights(self, max_items: int = 32) -> list[dict[str, Any]]:
        with self._lifecycle_lock:
            self._ensure_alive_locked()
            iq = self._insight_q
        if iq is None:
            return []
        out: list[dict[str, Any]] = []
        for _ in range(max_items):
            try:
                item = iq.get_nowait()
                if isinstance(item, dict):
                    out.append(item)
            except queue.Empty:
                break
            except Exception:
                break
        return out

    def wait_until_idle(self, wg: WorldGraphStore, *, timeout_s: float = 5.0) -> bool:
        """Wait until all queued inbox rows are processed by the background process."""
        self.notify()
        deadline = time.monotonic() + max(0.2, float(timeout_s))
        while time.monotonic() < deadline:
            if wg.count_pending_inbox() == 0:
                time.sleep(0.06)
                return True
            time.sleep(0.05)
        return wg.count_pending_inbox() == 0

    def stop(self, timeout_s: float = 4.0) -> None:
        with self._lifecycle_lock:
            self._stopping = True
            if self._stop_evt is not None:
                try:
                    self._stop_evt.set()
                except Exception:
                    pass
            if self._wake_q is not None:
                try:
                    self._wake_q.put_nowait(1)
                except Exception:
                    pass
            if self._proc is not None:
                try:
                    self._proc.join(timeout=timeout_s)
                    if self._proc.is_alive():
                        self._proc.terminate()
                        self._proc.join(timeout=1.5)
                except Exception:
                    pass
            self._reap_locked()
