"""Check an owner route's credential before any byte of its body is read (gateway#23).

FastAPI reads and parses a route's body before it runs the route's
dependencies, and the credential check on the config and admin routes is a
router dependency (`app.py`). So an unauthenticated caller could make the
gateway buffer and parse a body as large as the server takes on
`PATCH /v1/config`, `POST /v1/config/test`, `POST /v1/runtimes/switch` and
`POST /v1/admin/drivers/probe`, and got a 422 for it, not a 401.

This middleware runs the route's own credential dependency first, from the
headers alone, and answers its refusal in the same words, so the body of an
unauthenticated request is never read. The dependency still runs again
inside the route: this is an earlier answer, not a second policy. Then the
body is bounded at `limit` (the vendored `InferenceBodyLimit`, in the Problem
envelope the routes' other refusals take), so even an operator's body is
small. One class holds both, so the limit can never run before the check.

Only body-taking methods are checked here (POST, PUT, PATCH, DELETE). A read
has no body to buffer, and `operations.operations_read` tells some reads
apart by the route the router matched, which no middleware has yet.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from fastapi import HTTPException
from fastapi.exception_handlers import http_exception_handler
from fastapi.routing import APIRoute, APIRouter
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .body_limit import InferenceBodyLimit
from .dependencies import _bearer_scheme

#: The methods whose requests may carry a body.
BODY_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

#: A credential dependency: `(request, credentials)`, raising `HTTPException`
#: to refuse (`require_operator`, `require_operator_or_local_agent`, ...).
Gate = Callable[..., Any]


def gates_for(routers: Iterable[tuple[APIRouter, Gate]]) -> dict[tuple[str, str], Gate]:
    """`(method, path) -> gate` for every body-taking route of each router,
    with the dependency the router is mounted with. A route added to one of
    these routers is covered without a list to remember."""
    found: dict[tuple[str, str], Gate] = {}
    for router, gate in routers:
        for route in router.routes:
            if isinstance(route, APIRoute):
                for method in (route.methods or set()) & BODY_METHODS:
                    found[(method, route.path)] = gate
    return found


async def _unread() -> Message:
    # A credential check that asked for the body would defeat the point.
    raise RuntimeError("the credential check may not read the request body")


class CredentialFirst:
    """Answer an owner route's 401 (or 403) before its body is read, then
    bound the body at `limit` bytes."""

    def __init__(self, app: ASGIApp, *, gates: Mapping[tuple[str, str], Gate], limit: int) -> None:
        self.app = app
        self.gates = dict(gates)
        self.limit = limit
        # `driver=True` is the `{"detail": {title, status, detail}}` envelope.
        self.bounded = InferenceBodyLimit(
            app, limits={path: limit for _, path in self.gates}, driver=True
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        gate = self.gates.get((scope["method"].upper(), scope["path"]))
        if gate is None:
            await self.app(scope, receive, send)
            return
        request = Request(scope, _unread)
        try:
            creds = await _bearer_scheme(request)
            checked = gate(request, creds)
            if inspect.isawaitable(checked):
                await checked
        except HTTPException as refused:
            answer = await http_exception_handler(request, refused)
            await answer(scope, receive, send)
            return
        await self.bounded(scope, receive, send)
