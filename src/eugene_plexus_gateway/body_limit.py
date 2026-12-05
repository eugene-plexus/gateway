"""Bound the JSON body before parsing, including chunked requests."""

from __future__ import annotations

from typing import Any

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_BODY_BYTES = 16 * 1024 * 1024


class InferenceBodyLimit:
    """`paths` are bounded at `MAX_BODY_BYTES`; `limits` names a path with a
    limit of its own (P3b: an audio upload is bigger than any JSON body).

    When `default_limit` is set, every HTTP request whose path is not in
    `exclude_paths` and does not start with any prefix in `exclude_prefixes`
    is bounded (TD-4: app-level body caps on `control` and non-proxy `agent`
    routes, with optional `prefix_limits` for route families like `/oidc/`).
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        paths: set[str] | None = None,
        driver: bool = False,
        limits: dict[str, int] | None = None,
        default_limit: int | None = None,
        prefix_limits: dict[str, int] | None = None,
        exclude_paths: set[str] | None = None,
        exclude_prefixes: tuple[str, ...] = (),
    ) -> None:
        self.app = app
        self.paths = set(paths) if paths is not None else set()
        self.driver = driver
        self.limits = limits or {}
        self.default_limit = default_limit
        self.prefix_limits = prefix_limits or {}
        self.exclude_paths = exclude_paths or set()
        self.exclude_prefixes = exclude_prefixes

    def _limit_for(self, path: str | None) -> int | None:
        if path is None:
            return None
        if path in self.exclude_paths or any(path.startswith(p) for p in self.exclude_prefixes):
            return None
        if path in self.limits:
            return self.limits[path]
        for prefix, limit in self.prefix_limits.items():
            if path.startswith(prefix):
                return limit
        if path in self.paths:
            return MAX_BODY_BYTES
        return self.default_limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path")
        limit = self._limit_for(path) if scope["type"] == "http" else None
        if limit is None:
            await self.app(scope, receive, send)
            return
        body = bytearray()
        for key, value in scope.get("headers", []):
            if key == b"content-length" and value.isdigit():
                significant = value.lstrip(b"0")
                if len(significant) <= 10 and int(significant or b"0") <= limit:
                    continue
                await self._refuse(scope, receive, send, limit)
                return
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunk = event.get("body", b"")
            if len(body) + len(chunk) > limit:
                await self._refuse(scope, receive, send, limit)
                return
            body.extend(chunk)
            if not event.get("more_body", False):
                break
        delivered = False

        async def replay() -> Message:
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)

    async def _refuse(self, scope: Scope, receive: Receive, send: Send, limit: int) -> None:
        # The documented number for the shared limit, whatever a test patches
        # the byte count to; a path's own limit is named from its bytes.
        path = scope.get("path")
        if (
            path in self.limits
            or any(isinstance(path, str) and path.startswith(p) for p in self.prefix_limits)
            or (self.default_limit is not None and path not in self.paths)
        ):
            if limit >= 1024 * 1024 and limit % (1024 * 1024) == 0:
                size = f"{limit // (1024 * 1024)} MiB"
            elif limit >= 1024 and limit % 1024 == 0:
                size = f"{limit // 1024} KiB"
            else:
                size = f"{limit} bytes"
        else:
            size = "16 MiB"
        message = f"body: exceeds the {size} request limit; resize or remove attachments."
        payload: dict[str, Any]
        if self.driver:
            payload = {
                "detail": {
                    "title": "Request too large",
                    "status": 413,
                    "detail": message,
                }
            }
        elif scope["path"] == "/v1/messages":
            payload = {
                "type": "error",
                "error": {"type": "request_too_large", "message": message},
            }
        else:
            payload = {
                "error": {
                    "type": "invalid_request_error",
                    "param": "body",
                    "message": message,
                }
            }
        await JSONResponse(payload, status_code=413)(scope, receive, send)
