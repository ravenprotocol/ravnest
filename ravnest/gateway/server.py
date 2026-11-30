"""
ravnest.gateway.server — HTTP gateway for the Ravnest mesh.

Routes
------
  POST /chat          generate|agent (returns {ok, text, model, …})
  POST /query         data source query (returns {ok, chunks, …})
  POST /rag           retrieval-augmented generation
  POST /pipeline      user-defined multi-step pipeline
  POST /v1/chat/completions  OpenAI-compatible endpoint
  GET  /health        liveness + per-backend health
  GET  /nodes         list all registered backends
  GET  /              info page

All POST endpoints accept JSON bodies that are forwarded as GatewayRequest
fields.  Unknown keys are silently ignored.

Streaming
---------
Server-sent events (SSE) are returned when the request body contains
``"stream": true``.  Each event is a JSON-encoded delta: ``data: {...}\n\n``.

Authentication
--------------
Pass ``api_keys`` to require a valid key on all non-public endpoints.
Clients authenticate with either header::

    Authorization: Bearer <key>
    X-API-Key: <key>

Public endpoints (no key required): ``GET /``, ``GET /health``.
All POST endpoints and ``GET /nodes`` require authentication when
``api_keys`` is set.

Usage
-----
    from ravnest.gateway import GatewayServer, Orchestrator
    from ravnest.compute.ollama_backend import OllamaBackend

    orch = Orchestrator()
    orch.add_local_compute(OllamaBackend("llama3.2"))

    # No auth
    server = GatewayServer(orchestrator=orch, port=8080)

    # With API key(s)
    server = GatewayServer(orchestrator=orch, port=8080,
                           api_keys=["sk-secret1", "sk-secret2"])
    server.run()          # blocking
    # or: await server.arun()
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import List, Optional, Set

from .base         import GatewayRequest, GatewayResponse
from .orchestrator import Orchestrator

logger = logging.getLogger(__name__)

_AIOHTTP_MISSING = False
try:
    from aiohttp import web
except (ImportError, ModuleNotFoundError):
    _AIOHTTP_MISSING = True


class GatewayServer:
    """
    Aiohttp-based HTTP gateway server.

    Args:
        orchestrator: An :class:`Orchestrator` instance (required).
        host:         Bind address (default ``0.0.0.0``).
        port:         Bind port (default ``8080``).
        cors:         If True, add permissive CORS headers to all responses.
        log_level:    Python logging level string (default ``"INFO"``).
    """

    def __init__(
        self,
        orchestrator: Orchestrator,
        host:         str                    = "0.0.0.0",
        port:         int                    = 8080,
        cors:         bool                   = True,
        log_level:    str                    = "INFO",
        api_keys:     Optional[List[str]]    = None,
    ):
        """
        Args:
            orchestrator: An :class:`Orchestrator` instance (required).
            host:         Bind address (default ``0.0.0.0``).
            port:         Bind port (default ``8080``).
            cors:         If True, add permissive CORS headers to all responses.
            log_level:    Python logging level string (default ``"INFO"``).
            api_keys:     Accepted API keys.  When set, all non-public endpoints
                          require ``Authorization: Bearer <key>`` or
                          ``X-API-Key: <key>``.  Pass ``None`` (default) to
                          disable authentication entirely.
        """
        if _AIOHTTP_MISSING:
            raise ImportError("aiohttp is required for GatewayServer: pip install aiohttp")

        self._orch      = orchestrator
        self._host      = host
        self._port      = port
        self._cors      = cors
        self._api_keys: Optional[Set[str]] = (
            set(api_keys) if api_keys else None
        )
        logging.basicConfig(level=getattr(logging, log_level.upper(), logging.INFO))

    # ── public ────────────────────────────────────────────────────────────

    def run(self):
        """Start the server (blocking)."""
        asyncio.run(self.arun())

    async def arun(self):
        """Start the server (async entry-point)."""
        from aiohttp import web
        app = self._build_app()
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, self._host, self._port)
        await site.start()
        logger.info("[GatewayServer] listening on http://%s:%s", self._host, self._port)
        try:
            while True:
                await asyncio.sleep(3600)
        except (asyncio.CancelledError, KeyboardInterrupt):
            logger.info("[GatewayServer] shutting down")
        finally:
            await runner.cleanup()

    # ── app builder ────────────────────────────────────────────────────────

    def _build_app(self):
        from aiohttp import web
        app = web.Application()
        app.router.add_get("/",                           self._handle_root)
        app.router.add_get("/health",                     self._handle_health)
        app.router.add_get("/nodes",                      self._handle_nodes)
        app.router.add_post("/chat",                      self._handle_chat)
        app.router.add_post("/query",                     self._handle_query)
        app.router.add_post("/rag",                       self._handle_rag)
        app.router.add_post("/pipeline",                  self._handle_pipeline)
        app.router.add_post("/stream",                    self._handle_stream_chat)
        app.router.add_post("/v1/chat/completions",       self._handle_openai_compat)
        # Auth must run before CORS so preflights (OPTIONS) pass through,
        # but protected routes are checked before any handler fires.
        if self._api_keys is not None:
            app.middlewares.append(self._auth_middleware)
        if self._cors:
            app.middlewares.append(self._cors_middleware)
        return app

    # ── route handlers ────────────────────────────────────────────────────

    async def _handle_root(self, request):
        from aiohttp import web
        info = {
            "service": "Ravnest Gateway",
            "version": "0.1.0",
            "endpoints": ["/chat", "/stream", "/query", "/rag", "/pipeline",
                          "/v1/chat/completions", "/health", "/nodes"],
        }
        return web.json_response(info)

    async def _handle_health(self, request):
        from aiohttp import web
        t0 = time.perf_counter()
        backends = await self._orch.health_all()
        all_ok   = all(v.get("healthy", False) for v in backends.values())
        body = {
            "ok":          all_ok,
            "latency_ms":  round((time.perf_counter() - t0) * 1000, 2),
            "backends":    backends,
        }
        status = 200 if all_ok or not backends else 207
        return web.json_response(body, status=status)

    async def _handle_nodes(self, request):
        from aiohttp import web
        nodes = self._orch.list_backends()
        return web.json_response({"ok": True, "nodes": nodes})

    async def _handle_chat(self, request):
        return await self._dispatch(request, default_mode="generate")

    async def _handle_query(self, request):
        return await self._dispatch(request, default_mode="query")

    async def _handle_rag(self, request):
        return await self._dispatch(request, default_mode="rag")

    async def _handle_pipeline(self, request):
        return await self._dispatch(request, default_mode="pipeline")

    async def _handle_openai_compat(self, request):
        """
        OpenAI-compatible ``POST /v1/chat/completions`` endpoint.

        Accepts the OpenAI request schema and returns an OpenAI-style response
        so that any OpenAI SDK client can point at this gateway without changes.
        """
        from aiohttp import web
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        # Map OpenAI fields → GatewayRequest
        greq = GatewayRequest(
            messages    = body.get("messages", []),
            model       = body.get("model"),
            max_tokens  = body.get("max_tokens", 512),
            temperature = body.get("temperature", 0.7),
            top_p       = body.get("top_p", 1.0),
            stop        = body.get("stop"),
            stream      = body.get("stream", False),
            mode        = "generate",
        )
        if greq.stream:
            return await self._openai_stream(greq, request)

        resp = await self._orch.ahandle(greq)

        if not resp.ok:
            return web.json_response(
                {"error": {"message": resp.error, "type": "gateway_error"}},
                status=500,
            )

        # Shape into OpenAI response schema
        openai_resp = {
            "id":      f"chatcmpl-{greq.request_id[:8]}",
            "object":  "chat.completion",
            "created": int(time.time()),
            "model":   resp.model or (greq.model or "unknown"),
            "choices": [
                {
                    "index":         0,
                    "message":       {"role": "assistant", "content": resp.text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens":     resp.usage.get("prompt_tokens", 0),
                "completion_tokens": resp.usage.get("completion_tokens", 0),
                "total_tokens":      resp.usage.get("total_tokens", 0),
            },
        }
        return web.json_response(openai_resp)

    # ── shared dispatch ───────────────────────────────────────────────────

    async def _dispatch(self, request, default_mode: str):
        from aiohttp import web
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        if "mode" not in body:
            body["mode"] = default_mode

        try:
            greq = GatewayRequest.from_dict(body)
        except Exception as exc:
            return web.json_response({"error": f"Bad request: {exc}"}, status=400)

        if greq.stream:
            return await self._dispatch_stream(greq, request)

        resp = await self._orch.ahandle(greq)
        status = 200 if resp.ok else 500
        return web.json_response(resp.to_dict(), status=status)

    async def _dispatch_stream(self, greq: GatewayRequest, request):
        """
        SSE streaming response for requests with ``stream=True``.

        Emits Server-Sent Events::

            data: {"token": "<text>"}\n\n
            ...
            data: [DONE]\n\n
        """
        from aiohttp import web

        response = web.StreamResponse(headers={
            "Content-Type":  "text/event-stream",
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        })
        await response.prepare(request)

        async def _sse(obj) -> None:
            line = "data: " + json.dumps(obj) + "\n\n"
            await response.write(line.encode())

        try:
            async for token in self._orch.ahandle_stream(greq):
                await _sse({"token": token})
        except Exception as exc:
            logger.exception("[GatewayServer] stream error")
            await _sse({"error": str(exc)})

        await response.write(b"data: [DONE]\n\n")
        try:
            await response.write_eof()
        except Exception:
            pass
        return response

    async def _handle_stream_chat(self, request):
        """
        POST /stream — dedicated streaming endpoint (always streams).

        Equivalent to POST /chat with ``"stream": true`` in the body,
        but clients that prefer a fixed URL can use this directly.
        """
        from aiohttp import web
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        body["stream"] = True
        if "mode" not in body:
            body["mode"] = "generate"
        try:
            greq = GatewayRequest.from_dict(body)
        except Exception as exc:
            return web.json_response({"error": f"Bad request: {exc}"}, status=400)

        return await self._dispatch_stream(greq, request)

    async def _openai_stream(self, greq: GatewayRequest, request):
        """SSE streaming in OpenAI delta format for /v1/chat/completions."""
        from aiohttp import web

        cmpl_id = f"chatcmpl-{greq.request_id[:8]}"
        created = int(time.time())
        model   = greq.model or "unknown"

        response = web.StreamResponse(headers={
            "Content-Type":      "text/event-stream",
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no",
        })
        await response.prepare(request)

        async def _sse(obj) -> None:
            await response.write(("data: " + json.dumps(obj) + "\n\n").encode())

        # OpenAI-style: first chunk has role delta, subsequent have content delta
        await _sse({
            "id": cmpl_id, "object": "chat.completion.chunk",
            "created": created, "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant"},
                         "finish_reason": None}],
        })

        try:
            async for token in self._orch.ahandle_stream(greq):
                await _sse({
                    "id": cmpl_id, "object": "chat.completion.chunk",
                    "created": created, "model": model,
                    "choices": [{"index": 0,
                                 "delta": {"content": token},
                                 "finish_reason": None}],
                })
        except Exception as exc:
            logger.exception("[GatewayServer] OpenAI stream error")
            await _sse({"error": {"message": str(exc), "type": "gateway_error"}})

        # Final chunk with finish_reason=stop
        await _sse({
            "id": cmpl_id, "object": "chat.completion.chunk",
            "created": created, "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        })
        await response.write(b"data: [DONE]\n\n")
        try:
            await response.write_eof()
        except Exception:
            pass
        return response

    # ── Auth middleware ────────────────────────────────────────────────────

    # Endpoints that never require a key (health probes, info page).
    _PUBLIC_PATHS = frozenset({"/", "/health"})

    async def _auth_middleware(self, request, handler):
        """
        Reject requests that do not carry a valid API key.

        Accepted header forms::

            Authorization: Bearer <key>
            X-API-Key: <key>

        Public paths (``/``, ``/health``) bypass the check so that load
        balancer health probes and info pages remain accessible.
        OPTIONS requests are always passed through (CORS preflight).
        """
        from aiohttp import web

        if request.method == "OPTIONS" or request.path in self._PUBLIC_PATHS:
            return await handler(request)

        key = self._extract_key(request)
        if key is None or key not in self._api_keys:
            logger.warning(
                "[auth] 401 %s %s — %s",
                request.method, request.path,
                "missing key" if key is None else "invalid key",
            )
            return web.json_response(
                {
                    "ok":      False,
                    "error":   "Unauthorized",
                    "message": (
                        "Provide a valid API key via "
                        "'Authorization: Bearer <key>' or 'X-API-Key: <key>'"
                    ),
                },
                status=401,
                headers={"WWW-Authenticate": "Bearer"},
            )

        return await handler(request)

    @staticmethod
    def _extract_key(request) -> Optional[str]:
        """Return the API key from the request headers, or None."""
        auth = request.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            return auth[len("Bearer "):]
        return request.headers.get("X-API-Key") or None

    # ── CORS middleware ────────────────────────────────────────────────────

    async def _cors_middleware(self, request, handler):
        from aiohttp import web
        if request.method == "OPTIONS":
            return web.Response(
                status=204,
                headers={
                    "Access-Control-Allow-Origin":  "*",
                    "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
                    "Access-Control-Allow-Headers": "Content-Type,Authorization",
                },
            )
        response = await handler(request)
        response.headers["Access-Control-Allow-Origin"] = "*"
        return response
