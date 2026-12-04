"""Lean Hardened Cloud Planner LLM Client (MaaS + DashScope compatible-mode SSE streaming).

Reuses A800's existing `/data0/rundong/voice-lab/configs/qwen-robot-realtime.json` API key,
supports fast `qwen3.5-omni-flash` (~320ms) streaming NDJSON planning and `qwen3.8-omni-flash`
escalation planning with clean timeout & fallback handling.
"""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import pathlib
import socket
import ssl
import threading
import time
import urllib.parse
from typing import Any, Callable, Optional


DEFAULT_CONFIG_PATH = str(Path(__file__).resolve().parent.parent / "configs/qwen-robot-realtime.json")
DEFAULT_BASE_PRIMARY = "https://llm-vbknjfpop6x81rf1.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
DEFAULT_BASE_BACKUP = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MAX_BLOCKING_PLANNER_REQUESTS = 2


class CloudPlannerClient:
    """OpenAI-compatible chat + SSE streaming NDJSON client for Plane B planning."""

    def __init__(
        self,
        api_key: str = "",
        config_path: str = DEFAULT_CONFIG_PATH,
        primary_base_url: str = DEFAULT_BASE_PRIMARY,
        backup_base_url: str = DEFAULT_BASE_BACKUP,
        fast_model: str = "qwen3.5-omni-flash",
        escalation_model: str = "qwen3.8-omni-flash",
    ) -> None:
        self._lock = threading.RLock()
        self._blocking_slots = threading.BoundedSemaphore(MAX_BLOCKING_PLANNER_REQUESTS)
        self.primary_base_url = os.environ.get("EMBODIED_PLANNER_BASE_URL", primary_base_url).rstrip("/")
        self.backup_base_url = os.environ.get("EMBODIED_PLANNER_BACKUP_URL", backup_base_url).rstrip("/")
        self.fast_model = os.environ.get("EMBODIED_PLANNER_FAST_MODEL", fast_model)
        self.escalation_model = os.environ.get("EMBODIED_PLANNER_THINK_MODEL", escalation_model)
        self._api_key = (api_key or os.environ.get("CLOUD_OMNI_API_KEY", "")).strip()
        self._ssl_ctx = ssl.create_default_context()

        if not self._api_key and config_path and pathlib.Path(config_path).exists():
            try:
                cfg = json.loads(pathlib.Path(config_path).read_text(encoding="utf-8"))
                self._api_key = str(cfg.get("api_key", "")).strip()
            except Exception:
                pass

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    def _model_for_role(self, role: str) -> str:
        if role in ("escalation_planner", "complex_planner", "react_loop"):
            return self.escalation_model
        return self.fast_model

    def _open_conn(self, base_url: str, timeout: float) -> tuple[http.client.HTTPConnection, str]:
        parsed = urllib.parse.urlparse(base_url)
        host = parsed.hostname or ""
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        path = (parsed.path or "").rstrip("/") + "/chat/completions"
        if parsed.scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                host, port, timeout=timeout, context=self._ssl_ctx
            )
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
        return conn, path

    def _endpoints(self) -> list[str]:
        eps: list[str] = []
        for base in (self.primary_base_url, self.backup_base_url):
            b = (base or "").strip()
            if b and b not in eps:
                eps.append(b)
        return eps

    @staticmethod
    def _watch_socket(
        request_socket: Callable[[], Optional[socket.socket]],
        should_interrupt: Callable[[], bool],
        finished: threading.Event,
        *,
        name: str,
    ) -> threading.Thread:
        def interrupt_socket() -> None:
            while not finished.wait(0.05):
                if not should_interrupt():
                    continue
                sock = request_socket()
                if sock is None:
                    continue
                try:
                    # Wake the caller without touching its response buffer or SSL state.
                    socket.socket.shutdown(sock, socket.SHUT_RDWR)
                except OSError:
                    pass
                return

        watcher = threading.Thread(target=interrupt_socket, name=name, daemon=True)
        watcher.start()
        return watcher

    def chat(
        self,
        messages: list[dict[str, Any]],
        role: str = "fast",
        max_tokens: int = 420,
        temperature: float = 0.0,
        timeout: float = 20.0,
        *,
        should_abort: Optional[Callable[[], bool]] = None,
    ) -> tuple[str, dict[str, Any]]:
        """Bound outstanding non-streaming planner I/O and fail fast at capacity.

        The cancellation check may run on the socket watcher thread.
        """
        model = self._model_for_role(role)
        if not self._api_key:
            return "", {"ok": False, "error": "missing_api_key", "model": model}
        if should_abort is not None and should_abort():
            return "", {"ok": False, "aborted": True, "model": model}
        if not self._blocking_slots.acquire(blocking=False):
            return "", {"ok": False, "error": "planning_busy", "model": model}
        try:
            return self._chat_with_deadline(messages, model, max_tokens, temperature, timeout, should_abort)
        finally:
            self._blocking_slots.release()

    def _chat_with_deadline(
        self, messages: list[dict[str, Any]], model: str, max_tokens: int, temperature: float,
        timeout: float, should_abort: Optional[Callable[[], bool]],
    ) -> tuple[str, dict[str, Any]]:
        t0 = time.monotonic()
        deadline = t0 + timeout
        body = json.dumps(
            {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature},
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
            "Connection": "close",
        }
        last_err = ""
        abort_requested = threading.Event()

        def interrupted() -> dict[str, Any]:
            if not abort_requested.is_set() and should_abort is not None and should_abort():
                abort_requested.set()
            if abort_requested.is_set():
                return {"aborted": True}
            if time.monotonic() >= deadline:
                return {"error": "planner_wall_clock_timeout"}
            return {}

        for base in self._endpoints():
            conn = None
            resp = None
            request_socket = None
            finished = threading.Event()
            watcher = None
            try:
                interruption = interrupted()
                if interruption:
                    break
                conn, path = self._open_conn(base, timeout=max(0.001, deadline - time.monotonic()))
                if isinstance(conn, http.client.HTTPConnection):
                    watcher = self._watch_socket(
                        lambda: request_socket or conn.sock, lambda: bool(interrupted()),
                        finished, name="planner-chat-cancel",
                    )
                conn.request("POST", path, body=body, headers=headers)
                # With Connection: close, getresponse() may transfer ownership away from conn.sock.
                request_socket = getattr(conn, "sock", None)
                if interrupted():
                    break
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", errors="replace")
                if interrupted():
                    break
                if resp.status >= 400:
                    last_err = f"HTTP {resp.status}: {raw[:200]}"
                    continue
                data = json.loads(raw)
                txt = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
                if isinstance(txt, list):
                    txt = "".join(str(p.get("text", "")) for p in txt if isinstance(p, dict))
                return str(txt or "").strip(), {
                    "ok": True,
                    "model": model,
                    "endpoint": base,
                    "latency_s": round(time.monotonic() - t0, 3),
                }
            except Exception as exc:
                last_err = str(exc)
            finally:
                finished.set()
                if watcher is not None:
                    watcher.join()
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
        failure = interrupted() or {"error": last_err or "planner_failed"}
        return "", {"ok": False, **failure, "model": model, "latency_s": round(time.monotonic() - t0, 3)}

    def chat_stream_lines(
        self,
        messages: list[dict[str, Any]],
        on_line: Callable[[str], None],
        role: str = "streaming_planner",
        max_tokens: int = 520,
        temperature: float = 0.0,
        timeout: float = 25.0,
        should_abort: Optional[Callable[[], bool]] = None,
    ) -> tuple[str, dict[str, Any]]:
        """Stream SSE chunks and invoke `on_line(line)` on every complete NDJSON line."""
        if not self._api_key:
            return "", {"ok": False, "error": "missing_api_key", "model": self._model_for_role(role)}
        model = self._model_for_role(role)
        t0 = time.monotonic()
        body = json.dumps(
            {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": True,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "text/event-stream",
            "Connection": "close",
        }
        last_err = ""
        emitted_any = False
        abort_requested = threading.Event()

        def aborted() -> bool:
            if not abort_requested.is_set() and should_abort is not None and should_abort():
                abort_requested.set()
            return abort_requested.is_set()

        def aborted_result(chunks: list[str]) -> tuple[str, dict[str, Any]]:
            return "".join(chunks), {
                "ok": False,
                "aborted": True,
                "model": model,
                "latency_s": round(time.monotonic() - t0, 3),
            }

        def _safe_emit(line: str) -> None:
            nonlocal emitted_any
            try:
                on_line(line)
                emitted_any = True
            except Exception:
                # Isolate callback errors so they do not masquerade as network errors
                emitted_any = True

        for base in self._endpoints():
            conn = None
            resp = None
            stream_socket: Optional[socket.socket] = None
            request_finished = threading.Event()
            watcher = None
            full_buf: list[str] = []
            line_buf = ""
            saw_done = False
            try:
                if aborted():
                    return aborted_result(full_buf)
                conn, path = self._open_conn(base, timeout=timeout)
                if should_abort is not None and isinstance(conn, http.client.HTTPConnection):
                    watcher = self._watch_socket(
                        lambda: stream_socket or conn.sock, aborted, request_finished, name="planner-stream-cancel",
                    )
                conn.request("POST", path, body=body, headers=headers)
                # getresponse() can detach conn.sock when the response owns a closing connection.
                stream_socket = getattr(conn, "sock", None)
                if aborted():
                    return aborted_result(full_buf)
                resp = conn.getresponse()
                if resp.status >= 400:
                    raw = resp.read().decode("utf-8", errors="replace")
                    if aborted():
                        return aborted_result(full_buf)
                    last_err = f"HTTP {resp.status}: {raw[:200]}"
                    continue

                while True:
                    if aborted():
                        return aborted_result(full_buf)
                    if (time.monotonic() - t0) > timeout:
                        raise TimeoutError(f"stream_wall_clock_timeout({timeout}s)")
                    raw_line = resp.readline()
                    if aborted():
                        return aborted_result(full_buf)
                    if not raw_line:
                        break
                    s = raw_line.decode("utf-8", errors="replace").strip()
                    if not s or not s.startswith("data:"):
                        continue
                    payload_s = s[5:].strip()
                    if payload_s == "[DONE]":
                        saw_done = True
                        break
                    try:
                        chunk = json.loads(payload_s)
                    except Exception:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = (choices[0].get("delta") or {}).get("content")
                    if choices[0].get("finish_reason"):
                        saw_done = True
                    if not delta:
                        continue
                    if isinstance(delta, list):
                        piece = "".join(str(p.get("text", "")) for p in delta if isinstance(p, dict))
                    else:
                        piece = str(delta)
                    if not piece:
                        continue
                    full_buf.append(piece)
                    line_buf += piece
                    while "\n" in line_buf:
                        one, line_buf = line_buf.split("\n", 1)
                        one = one.strip()
                        if one:
                            _safe_emit(one)

                if aborted():
                    return aborted_result(full_buf)
                rem = line_buf.strip()
                if rem:
                    _safe_emit(rem)

                if saw_done:
                    return "".join(full_buf), {
                        "ok": True,
                        "model": model,
                        "endpoint": base,
                        "latency_s": round(time.monotonic() - t0, 3),
                    }
                if emitted_any:
                    return "".join(full_buf), {
                        "ok": False,
                        "mid_stream_abort": True,
                        "error": "stream_truncated_without_done",
                        "model": model,
                        "latency_s": round(time.monotonic() - t0, 3),
                    }
                last_err = "empty_stream_without_done"
            except Exception as exc:
                if abort_requested.is_set():
                    return aborted_result(full_buf)
                last_err = str(exc)
                if emitted_any:
                    return "".join(full_buf), {
                        "ok": False,
                        "mid_stream_abort": True,
                        "error": last_err,
                        "model": model,
                        "latency_s": round(time.monotonic() - t0, 3),
                    }
            finally:
                request_finished.set()
                if watcher is not None:
                    watcher.join()
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

        return "", {"ok": False, "error": last_err or "stream_failed", "model": model, "latency_s": round(time.monotonic() - t0, 3)}
