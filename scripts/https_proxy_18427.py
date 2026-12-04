#!/usr/bin/env python3
"""Lightweight standalone HTTPS/WSS reverse proxy for :18027 (smart_duplex_embodied_v7).

Listens on 0.0.0.0:18427 (TLS via /data0/rundong/voice-lab/certs/{cert,key}.pem)
and forwards HTTP + WebSocket (TEXT & BINARY PCM frames) to http://127.0.0.1:18027.
"""
from __future__ import annotations

import asyncio
import os
import ssl
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, TCPConnector, WSMsgType, web

LISTEN_HOST = os.environ.get("EMBODIED_HTTPS_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("EMBODIED_HTTPS_PORT", "18427"))
UPSTREAM_HTTP = os.environ.get("EMBODIED_UPSTREAM_HTTP", "http://127.0.0.1:18027").rstrip("/")
UPSTREAM_WS = UPSTREAM_HTTP.replace("http://", "ws://", 1).replace("https://", "wss://", 1)
CERT_DIR = Path(os.environ.get("VOICE_LAB_CERT_DIR", "/data0/rundong/voice-lab/certs"))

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


async def proxy_ws(req: web.Request) -> web.StreamResponse:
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
    protocols = [x.strip() for x in req.headers.get("Sec-WebSocket-Protocol", "").split(",") if x.strip()]

    session: ClientSession = req.app["session"]
    try:
        upstream = await session.ws_connect(
            target,
            headers=headers,
            protocols=protocols,
            max_msg_size=64 * 1024 * 1024,
            heartbeat=20,
            ssl=False,
        )
    except Exception as exc:
        return web.json_response({"ok": False, "error": f"Upstream WS unavailable: {exc}"}, status=502)

    client = web.WebSocketResponse(protocols=protocols, max_msg_size=64 * 1024 * 1024, heartbeat=20)
    await client.prepare(req)

    async def relay(src, dst) -> None:
        async for msg in src:
            if msg.type == WSMsgType.TEXT:
                await dst.send_str(msg.data)
            elif msg.type == WSMsgType.BINARY:
                await dst.send_bytes(msg.data)
            elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                break

    t_c2u = asyncio.create_task(relay(client, upstream))
    t_u2c = asyncio.create_task(relay(upstream, client))
    try:
        done, pending = await asyncio.wait([t_c2u, t_u2c], return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        await asyncio.gather(*done, *pending, return_exceptions=True)
    finally:
        await upstream.close()
        await client.close()
    return client


async def proxy_http(req: web.Request) -> web.StreamResponse:
    if req.headers.get("Upgrade", "").lower() == "websocket":
        return await proxy_ws(req)

    target = UPSTREAM_HTTP + str(req.rel_url)
    headers = {k: v for k, v in req.headers.items() if k.lower() not in HOP_HEADERS | {"host"}}
    headers["Host"] = req.host
    headers["X-Forwarded-Proto"] = req.scheme
    headers["X-Forwarded-Host"] = req.host

    body = await req.read()
    session: ClientSession = req.app["session"]
    try:
        async with session.request(
            req.method, target, headers=headers, data=body, allow_redirects=False, ssl=False
        ) as upstream:
            resp_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP_HEADERS}
            resp = web.StreamResponse(status=upstream.status, headers=resp_headers)
            await resp.prepare(req)
            async for chunk in upstream.content.iter_chunked(65536):
                await resp.write(chunk)
            await resp.write_eof()
            return resp
    except Exception as exc:
        return web.json_response({"ok": False, "error": f"Upstream HTTP unavailable: {exc}"}, status=502)


async def session_ctx(app: web.Application):
    async with ClientSession(
        trust_env=False,
        auto_decompress=False,
        timeout=ClientTimeout(total=None, sock_connect=10),
        connector=TCPConnector(limit=64),
    ) as sess:
        app["session"] = sess
        yield


async def main() -> None:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.cleanup_ctx.append(session_ctx)
    app.router.add_route("*", "/{path:.*}", proxy_http)

    ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_ctx.load_cert_chain(CERT_DIR / "cert.pem", CERT_DIR / "key.pem")

    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, LISTEN_HOST, LISTEN_PORT, ssl_context=ssl_ctx)
    await site.start()
    print(f"Embodied HTTPS proxy ready: https://{LISTEN_HOST}:{LISTEN_PORT} -> {UPSTREAM_HTTP}", flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
