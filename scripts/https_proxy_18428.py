#!/usr/bin/env python3
"""Lightweight standalone HTTPS/WSS reverse proxy for :18028."""
from __future__ import annotations

import asyncio
import datetime
import os
import ssl
import time
import uuid
from pathlib import Path

from aiohttp import (
    ClientSession,
    ClientTimeout,
    ClientWebSocketResponse,
    DummyCookieJar,
    TCPConnector,
    WSCloseCode,
    WSMsgType,
    WSServerHandshakeError,
    web,
)
from multidict import CIMultiDict

LISTEN_HOST = os.environ.get("EMBODIED_HTTPS_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("EMBODIED_HTTPS_PORT", "18428"))
UPSTREAM_HTTP = os.environ.get("EMBODIED_UPSTREAM_HTTP", "http://127.0.0.1:18028").rstrip("/")
UPSTREAM_WS = UPSTREAM_HTTP.replace("http://", "ws://", 1).replace("https://", "wss://", 1)
CERT_DIR = Path(os.environ.get("VOICE_LAB_CERT_DIR", "/data0/rundong/voice-lab/certs"))
ALLOW_INSECURE_UPSTREAM_TLS = os.environ.get("ALLOW_INSECURE_UPSTREAM_TLS", "").strip() == "1"
UPSTREAM_CA_FILE = os.environ.get("UPSTREAM_CA_FILE", "").strip() or None
WS_MAX_MSG_SIZE = 8 * 1024 * 1024
WS_HANDSHAKE_TIMEOUT_S = 15.0
PROXY_MAX_INFLIGHT_WS = 32
_INFLIGHT_WS = 0


class ProxyWebSockets:
    def __init__(self) -> None:
        self.active: set[tuple[web.WebSocketResponse, ClientWebSocketResponse]] = set()
        self.closing = False


PROXY_WEBSOCKETS = web.AppKey("proxy_websockets", ProxyWebSockets)


def _upstream_ssl(target_url: str) -> ssl.SSLContext | bool | None:
    if not str(target_url).startswith(("https://", "wss://")):
        return None
    if ALLOW_INSECURE_UPSTREAM_TLS:
        return False
    return ssl.create_default_context(cafile=UPSTREAM_CA_FILE)

PROXY_BODY_READ_TIMEOUT_S = max(5.0, float(os.environ.get("PROXY_BODY_READ_TIMEOUT_S", "30.0")))
PROXY_DOWNSTREAM_WRITE_TIMEOUT_S = max(2.0, float(os.environ.get("PROXY_DOWNSTREAM_WRITE_TIMEOUT_S", "15.0")))
PROXY_MAX_INBOUND_BYTES_TOTAL = max(16 * 1024 * 1024, int(os.environ.get("PROXY_MAX_INBOUND_BYTES_TOTAL", str(128 * 1024 * 1024))))
PROXY_MAX_INFLIGHT_HTTP = max(8, int(os.environ.get("PROXY_MAX_INFLIGHT_HTTP", "64")))
_INBOUND_SEM = asyncio.Semaphore(PROXY_MAX_INFLIGHT_HTTP)
_INBOUND_BYTES_ACTIVE = 0

HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def _proxy_log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _req_id(req: web.Request) -> str:
    rid = str(req.headers.get("X-Request-Id") or "").strip()
    return rid[:32] if rid else uuid.uuid4().hex[:10]


def _valid_close_code(code: int | None, *, default: int = 1011) -> int:
    if code is None:
        return default
    if 1000 <= code <= 4999 and code not in (1004, 1005, 1006, 1015):
        return int(code)
    return 1011


async def _close_websocket_pair(
    client: web.WebSocketResponse,
    upstream: ClientWebSocketResponse,
    *,
    client_code: int,
    upstream_code: int,
) -> None:
    await asyncio.gather(
        asyncio.wait_for(client.close(code=client_code), timeout=2.0),
        asyncio.wait_for(upstream.close(code=upstream_code), timeout=2.0),
        return_exceptions=True,
    )


async def proxy_ws(req: web.Request) -> web.StreamResponse:
    sockets = req.app.get(PROXY_WEBSOCKETS)
    rid = _req_id(req)
    t0 = time.monotonic()
    target = UPSTREAM_WS + str(req.rel_url)
    headers = {
        k: v
        for k, v in req.headers.items()
        if k.lower()
        not in HOP_HEADERS | {"host", "sec-websocket-key", "sec-websocket-version", "sec-websocket-extensions", "sec-websocket-protocol"}
    }
    headers["Host"] = req.host
    headers["X-Forwarded-Proto"] = req.scheme
    headers["X-Forwarded-Host"] = req.host
    headers["X-Request-Id"] = rid
    protocols = [x.strip() for x in req.headers.get("Sec-WebSocket-Protocol", "").split(",") if x.strip()]

    session: ClientSession = req.app["ws_session"]
    try:
        upstream = await asyncio.wait_for(
            session.ws_connect(
                target,
                headers=headers,
                protocols=protocols,
                max_msg_size=WS_MAX_MSG_SIZE,
                heartbeat=20,
                ssl=_upstream_ssl(target),
            ),
            timeout=WS_HANDSHAKE_TIMEOUT_S,
        )
    except Exception as exc:
        _proxy_log(f"WS_CONNECT_ERR rid={rid} path={req.path} err={type(exc).__name__}")
        status = getattr(exc, "status", 502)
        if not isinstance(status, int) or status < 400 or status > 599:
            status = 502
        response_headers = {}
        if status in (429, 503) and isinstance(exc, WSServerHandshakeError) and exc.headers is not None:
            if retry_after := exc.headers.get("Retry-After"):
                response_headers["Retry-After"] = retry_after
        return web.json_response(
            {"ok": False, "error": "Upstream WS unavailable", "request_id": rid},
            status=status,
            headers=response_headers,
        )

    selected = (upstream.protocol,) if upstream.protocol is not None else ()
    client = web.WebSocketResponse(protocols=selected, max_msg_size=WS_MAX_MSG_SIZE, heartbeat=20)
    close_reason = "normal"
    t_c2u: asyncio.Task | None = None
    t_u2c: asyncio.Task | None = None
    pair = client, upstream
    try:
        if sockets is not None and sockets.closing:
            return web.json_response({"ok": False, "error": "proxy_shutting_down"}, status=503)
        await asyncio.wait_for(client.prepare(req), timeout=WS_HANDSHAKE_TIMEOUT_S)
        if sockets is not None:
            sockets.active.add(pair)
            if sockets.closing:
                return client
        _proxy_log(f"WS_OPEN rid={rid} path={req.path}")

        async def relay(src, dst, label: str) -> None:
            nonlocal close_reason
            async for msg in src:
                if msg.type == WSMsgType.TEXT:
                    await asyncio.wait_for(dst.send_str(msg.data), timeout=PROXY_DOWNSTREAM_WRITE_TIMEOUT_S)
                elif msg.type == WSMsgType.BINARY:
                    await asyncio.wait_for(dst.send_bytes(msg.data), timeout=PROXY_DOWNSTREAM_WRITE_TIMEOUT_S)
                elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                    close_reason = f"{label}:{msg.type.name}"
                    break

        t_c2u = asyncio.create_task(relay(client, upstream, "client"))
        t_u2c = asyncio.create_task(relay(upstream, client, "upstream"))
        done, pending = await asyncio.wait([t_c2u, t_u2c], return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        results = await asyncio.gather(*done, *pending, return_exceptions=True)
        for r_exc in results:
            if isinstance(r_exc, Exception) and not isinstance(r_exc, asyncio.CancelledError):
                close_reason = f"err:{type(r_exc).__name__}"
    except asyncio.CancelledError:
        close_reason = "cancelled"
        raise
    except Exception as exc:
        close_reason = f"prep_or_relay:{type(exc).__name__}"
    finally:
        relay_tasks = [t for t in (t_c2u, t_u2c) if t is not None and not t.done()]
        for t in relay_tasks:
            t.cancel()
        if relay_tasks:
            await asyncio.gather(*relay_tasks, return_exceptions=True)
        if sockets is not None and sockets.closing:
            close_reason = "shutdown"
            client_code = upstream_code = WSCloseCode.GOING_AWAY
        else:
            client_code = _valid_close_code(upstream.close_code)
            upstream_code = _valid_close_code(client.close_code)
        try:
            await _close_websocket_pair(client, upstream, client_code=client_code, upstream_code=upstream_code)
        finally:
            if sockets is not None:
                sockets.active.discard(pair)
        _proxy_log(
            f"WS_CLOSE rid={rid} path={req.path} reason={close_reason} "
            f"c_code={client.close_code} u_code={upstream.close_code} dur_s={time.monotonic()-t0:.2f}"
        )
    return client


async def proxy_http(req: web.Request) -> web.StreamResponse:
    if req.headers.get("Upgrade", "").lower() == "websocket":
        global _INFLIGHT_WS
        sockets = req.app.get(PROXY_WEBSOCKETS)
        if sockets is not None and sockets.closing:
            return web.json_response({"ok": False, "error": "proxy_shutting_down"}, status=503)
        if not web.WebSocketResponse().can_prepare(req).ok:
            return web.json_response({"ok": False, "error": "invalid_websocket_handshake"}, status=400)
        if _INFLIGHT_WS >= PROXY_MAX_INFLIGHT_WS:
            return web.json_response({"ok": False, "error": "proxy_ws_busy"}, status=429)
        _INFLIGHT_WS += 1
        try:
            return await proxy_ws(req)
        finally:
            _INFLIGHT_WS -= 1

    rid = _req_id(req)
    t0 = time.monotonic()
    target = UPSTREAM_HTTP + str(req.rel_url)
    headers = {
        k: v
        for k, v in req.headers.items()
        if k.lower() not in HOP_HEADERS | {"host", "content-length", "content-encoding"}
    }
    headers["Host"] = req.host
    headers["X-Forwarded-Proto"] = req.scheme
    headers["X-Forwarded-Host"] = req.host
    headers["X-Request-Id"] = rid

    global _INBOUND_BYTES_ACTIVE
    if _INBOUND_SEM.locked() and getattr(_INBOUND_SEM, "_value", 1) <= 0:
        return web.json_response({"ok": False, "error": "proxy_busy", "request_id": rid}, status=429)
    max_req_b = 64 * 1024 * 1024
    chunks_in: list[bytes] = []
    reserved = 0
    body = b""
    session: ClientSession = req.app["http_session"]
    resp: web.StreamResponse | None = None
    prepared = False
    try:
        async with _INBOUND_SEM:
            try:
                deadline = time.monotonic() + PROXY_BODY_READ_TIMEOUT_S
                while True:
                    rem_t = deadline - time.monotonic()
                    if rem_t <= 0:
                        raise asyncio.TimeoutError("inbound body read deadline")
                    chunk_in = await asyncio.wait_for(req.content.read(65536), timeout=rem_t)
                    if not chunk_in:
                        break
                    clen = len(chunk_in)
                    if (reserved + clen) > max_req_b or (_INBOUND_BYTES_ACTIVE + clen) > PROXY_MAX_INBOUND_BYTES_TOTAL:
                        return web.json_response({"ok": False, "error": "payload_too_large_or_budget_exceeded", "request_id": rid}, status=413)
                    _INBOUND_BYTES_ACTIVE += clen
                    reserved += clen
                    chunks_in.append(chunk_in)
                body = b"".join(chunks_in)
                chunks_in.clear()
            except asyncio.TimeoutError:
                return web.json_response({"ok": False, "error": "inbound_body_timeout", "request_id": rid}, status=408)
            async with session.request(
                req.method, target, headers=headers, data=body, allow_redirects=False, ssl=_upstream_ssl(target)
            ) as upstream:
                up_has_te = any(k.lower() == "transfer-encoding" for k in upstream.headers.keys())
                skip_resp = HOP_HEADERS | ({"content-length"} if up_has_te else set())
                resp_headers = CIMultiDict(
                    (k, v) for k, v in upstream.headers.items() if k.lower() not in skip_resp
                )
                resp_headers["X-Request-Id"] = rid
                resp = web.StreamResponse(status=upstream.status, headers=resp_headers)
                w_deadline = time.monotonic() + PROXY_DOWNSTREAM_WRITE_TIMEOUT_S
                await asyncio.wait_for(resp.prepare(req), timeout=max(0.2, w_deadline - time.monotonic()))
                prepared = True
                chunks = upstream.content.iter_chunked(65536)
                while True:
                    rem_w = w_deadline - time.monotonic()
                    if rem_w <= 0:
                        raise asyncio.TimeoutError("downstream response deadline")
                    try:
                        chunk = await asyncio.wait_for(anext(chunks), timeout=rem_w)
                    except StopAsyncIteration:
                        break
                    rem_w = w_deadline - time.monotonic()
                    if rem_w <= 0:
                        raise asyncio.TimeoutError("downstream write deadline")
                    await asyncio.wait_for(resp.write(chunk), timeout=rem_w)
                rem_w = w_deadline - time.monotonic()
                if rem_w <= 0:
                    raise asyncio.TimeoutError("downstream eof deadline")
                await asyncio.wait_for(resp.write_eof(), timeout=rem_w)
                if upstream.status >= 400 or req.path not in ("/api/state", "/health"):
                    _proxy_log(f"HTTP rid={rid} {req.method} {req.path} status={upstream.status} ms={(time.monotonic()-t0)*1000:.1f}")
                return resp
    except asyncio.TimeoutError:
        _proxy_log(f"HTTP_TIMEOUT rid={rid} {req.method} {req.path} prepared={prepared} ms={(time.monotonic()-t0)*1000:.1f}")
        if prepared and resp is not None:
            try:
                resp.force_close()
            except Exception:
                pass
            if req.transport is not None:
                try:
                    req.transport.abort()
                except Exception:
                    pass
            return resp
        return web.json_response({"ok": False, "error": "Upstream HTTP timeout", "request_id": rid}, status=504)
    except Exception as exc:
        _proxy_log(f"HTTP_ERR rid={rid} {req.method} {req.path} prepared={prepared} err={type(exc).__name__}")
        if prepared and resp is not None:
            try:
                resp.force_close()
            except Exception:
                pass
            if req.transport is not None:
                try:
                    req.transport.abort()
                except Exception:
                    pass
            return resp
        return web.json_response({"ok": False, "error": "Upstream HTTP unavailable", "request_id": rid}, status=502)


    finally:
        _INBOUND_BYTES_ACTIVE = max(0, _INBOUND_BYTES_ACTIVE - reserved)
        body = b""
async def session_ctx(app: web.Application):
    async with (
        ClientSession(
            trust_env=False,
            auto_decompress=False,
            cookie_jar=DummyCookieJar(),
            timeout=ClientTimeout(total=90, sock_connect=10, sock_read=60),
            connector=TCPConnector(limit=64),
        ) as http_sess,
        ClientSession(
            trust_env=False,
            auto_decompress=False,
            cookie_jar=DummyCookieJar(),
            timeout=ClientTimeout(total=None, sock_connect=10),
            connector=TCPConnector(limit=PROXY_MAX_INFLIGHT_WS),
        ) as ws_sess,
    ):
        app["http_session"] = http_sess
        app["ws_session"] = ws_sess
        yield


async def _on_proxy_shutdown(app: web.Application) -> None:
    sockets = app[PROXY_WEBSOCKETS]
    sockets.closing = True
    await asyncio.gather(
        *(
            _close_websocket_pair(
                client, upstream, client_code=WSCloseCode.GOING_AWAY, upstream_code=WSCloseCode.GOING_AWAY,
            )
            for client, upstream in tuple(sockets.active)
        ),
        return_exceptions=True,
    )


def create_proxy_app() -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app[PROXY_WEBSOCKETS] = ProxyWebSockets()
    app.cleanup_ctx.append(session_ctx)
    app.on_shutdown.append(_on_proxy_shutdown)
    app.router.add_route("*", "/{path:.*}", proxy_http)
    return app


def main() -> None:
    ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_ctx.load_cert_chain(CERT_DIR / "cert.pem", CERT_DIR / "key.pem")
    web.run_app(
        create_proxy_app(), host=LISTEN_HOST, port=LISTEN_PORT, ssl_context=ssl_ctx, access_log=None,
        handle_signals=True,
        print=lambda _: print(
            f"Embodied HTTPS proxy ready: https://{LISTEN_HOST}:{LISTEN_PORT} -> {UPSTREAM_HTTP}", flush=True,
        ),
    )


if __name__ == "__main__":
    main()
