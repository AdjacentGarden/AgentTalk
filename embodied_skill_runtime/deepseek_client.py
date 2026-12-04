"""Lean Multimodal DeepSeek-Flash Client (OpenAI-compatible /v1/chat/completions).

Used by:
  - AsyncMemoryDaemon (Stage 3 semantic extraction, conflict merge, compaction)
  - ProactiveAgent (multimodal text+image autonomous proactive deliberation)

Verified on A800 against `https://api.deepseek.com/v1/chat/completions` with `deepseek-flash`:
  - Supports `input_modalities: ["text", "image"]`, 1M context, and prefix prompt caching.
  - Explicitly passes `reasoning_effort="low"` by default (~0.56s JSON latency) so default
    `high` reasoning never starves `max_tokens`.
  - Reads credentials ONLY from explicit arg, `DEEPSEEK_API_KEY` env var, or key file path
    (`DEEPSEEK_API_KEY_FILE` / `/data0/rundong/user_state/codex/deepseek-api-key`).
"""
from __future__ import annotations

import http.client
import json
import os
import pathlib
import re
import ssl
import threading
import time
import urllib.parse
from typing import Any, Optional, Sequence


DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
DEFAULT_DEEPSEEK_KEY_FILE = "/data0/rundong/user_state/codex/deepseek-api-key"

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _redact_text(text: Any) -> str:
    s = str(text or "")
    s = re.sub(r"sk-[A-Za-z0-9._-]{6,}", "<REDACTED_KEY>", s)
    s = re.sub(r"Bearer\s+\S+", "Bearer <REDACTED>", s, flags=re.IGNORECASE)
    return s


def parse_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    """Robustly extract the first JSON object from model output."""
    text = (raw_text or "").strip()
    if not text:
        return None
    # Direct parse
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Fenced block
    m = _CODE_FENCE_RE.search(text)
    if m:
        inner = m.group(1).strip()
        try:
            obj = json.loads(inner)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Brace scan
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : idx + 1])
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        break
    return None


class DeepSeekFlashClient:
    """Thread-safe, stdlib-only multimodal client for DeepSeek-Flash."""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        key_file: str = "",
        default_reasoning_effort: str = "low",
    ) -> None:
        self._lock = threading.RLock()
        self.base_url = (
            base_url
            or os.environ.get("DEEPSEEK_BASE_URL", "")
            or DEFAULT_DEEPSEEK_BASE_URL
        ).rstrip("/")
        self.model = (
            model
            or os.environ.get("DEEPSEEK_FLASH_MODEL", "")
            or DEFAULT_DEEPSEEK_MODEL
        ).strip()
        self.default_reasoning_effort = (
            os.environ.get("DEEPSEEK_REASONING_EFFORT", "")
            or default_reasoning_effort
            or "low"
        ).strip().lower()
        self._key_file = (
            key_file
            or os.environ.get("DEEPSEEK_API_KEY_FILE", "")
            or DEFAULT_DEEPSEEK_KEY_FILE
        ).strip()
        self._api_key = (api_key or os.environ.get("DEEPSEEK_API_KEY", "")).strip()
        self._ssl_ctx = ssl.create_default_context()
        self._load_key_from_file_if_needed()

    def _load_key_from_file_if_needed(self) -> None:
        if self._api_key or not self._key_file:
            return
        try:
            p = pathlib.Path(self._key_file)
            if p.is_file():
                val = p.read_text(encoding="utf-8").strip()
                if val:
                    self._api_key = val
        except Exception:
            pass

    @property
    def configured(self) -> bool:
        with self._lock:
            self._load_key_from_file_if_needed()
            return bool(self._api_key)

    def _open_conn(self, timeout: float) -> tuple[http.client.HTTPConnection, str]:
        parsed = urllib.parse.urlparse(self.base_url)
        host = parsed.hostname or "api.deepseek.com"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        base_path = (parsed.path or "").rstrip("/")
        if base_path.endswith("/chat/completions"):
            path = base_path
        elif base_path.endswith("/v1"):
            path = f"{base_path}/chat/completions"
        elif base_path:
            path = f"{base_path}/v1/chat/completions"
        else:
            path = "/v1/chat/completions"
        if parsed.scheme == "http":
            conn: http.client.HTTPConnection = http.client.HTTPConnection(host, port, timeout=timeout)
        else:
            conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=self._ssl_ctx)
        return conn, path

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str = "",
        reasoning_effort: Optional[str] = None,
        max_tokens: int = 768,
        temperature: float = 0.0,
        timeout: float = 25.0,
    ) -> tuple[str, dict[str, Any]]:
        """Send chat/completions request and return `(content, meta)`."""
        with self._lock:
            self._load_key_from_file_if_needed()
            key = self._api_key
        use_model = (model or self.model).strip()
        if not key:
            return "", {"ok": False, "error": "missing_deepseek_api_key", "model": use_model}

        effort = (self.default_reasoning_effort if reasoning_effort is None else str(reasoning_effort)).strip().lower()
        payload: dict[str, Any] = {
            "model": use_model,
            "messages": messages,
            "max_tokens": max(64, int(max_tokens)),
            "temperature": float(temperature),
        }
        if effort in ("none", "off", "disabled"):
            payload["thinking"] = {"type": "disabled"}
        elif effort in ("low", "high", "max"):
            payload["reasoning_effort"] = effort

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "Connection": "close",
        }
        t0 = time.monotonic()
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn, path = self._open_conn(timeout=timeout)
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            dt = round(time.monotonic() - t0, 3)
            if resp.status >= 400:
                return "", {
                    "ok": False,
                    "status": resp.status,
                    "error": _redact_text(f"HTTP {resp.status}: {raw[:260]}"),
                    "model": use_model,
                    "latency_s": dt,
                }
            data = json.loads(raw)
            msg = ((data.get("choices") or [{}])[0]).get("message") or {}
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
            content_str = str(content or "").strip()
            usage = data.get("usage") or {}
            return content_str, {
                "ok": True,
                "model": str(data.get("model") or use_model),
                "latency_s": dt,
                "reasoning_len": len(str(msg.get("reasoning_content") or "")),
                "usage": usage,
                "cache_hit_tokens": int(usage.get("prompt_cache_hit_tokens") or 0),
            }
        except Exception as exc:
            return "", {
                "ok": False,
                "error": _redact_text(exc),
                "model": use_model,
                "latency_s": round(time.monotonic() - t0, 3),
            }
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def chat_json(
        self,
        system_prompt: str,
        user_text: str,
        *,
        images_b64: Optional[Sequence[str]] = None,
        image_mime: str = "image/jpeg",
        reasoning_effort: Optional[str] = None,
        max_tokens: int = 900,
        temperature: float = 0.0,
        timeout: float = 25.0,
    ) -> tuple[Optional[dict[str, Any]], str, dict[str, Any]]:
        """Multimodal JSON helper supporting optional base64 images."""
        if images_b64:
            content_parts: list[dict[str, Any]] = []
            for b64 in images_b64:
                clean_b64 = str(b64 or "").strip()
                if not clean_b64:
                    continue
                if clean_b64.startswith("data:"):
                    url = clean_b64
                else:
                    url = f"data:{image_mime};base64,{clean_b64}"
                content_parts.append({"type": "image_url", "image_url": {"url": url}})
            content_parts.append({"type": "text", "text": user_text})
            user_msg: dict[str, Any] = {"role": "user", "content": content_parts}
        else:
            user_msg = {"role": "user", "content": user_text}

        messages = [
            {"role": "system", "content": system_prompt},
            user_msg,
        ]
        raw, meta = self.chat(
            messages,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
        )
        if not meta.get("ok"):
            return None, raw, meta
        parsed = parse_json_object(raw)
        if parsed is None:
            meta = {**meta, "ok": False, "error": "invalid_json_response"}
        return parsed, raw, meta
