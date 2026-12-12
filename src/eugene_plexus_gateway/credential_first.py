"""Check a route's credential before any byte of its body is read (gateway#23, #24).

`CredentialFirst` guards the owner routes (config, admin) and bounds their bodies;
`FrontDoorFirst` runs each public door's own check (`front_door_checks`) before the
body limits read a byte. What follows is the owner half; the front half is the same
idea with each door's own check and words.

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

A request is matched as the router matches it: each route's own compiled
`path_regex` against the path without the `root_path` (`get_route_path`).
The review of gateway#23 sent `PATCH /v1/config%0A`: uvicorn decodes it to
`/v1/config\n`, `^/v1/config$` matches it (`$` matches before a trailing
newline), and a look-up of the exact path missed it, so a 40 MiB body was
read with no credential and no limit.

Only body-taking methods are checked here (POST, PUT, PATCH, DELETE). A read
has no body to buffer, and `operations.operations_read` tells some reads
apart by the route the router matched, which no middleware has yet.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException
from fastapi.exception_handlers import http_exception_handler
from fastapi.routing import APIRoute, APIRouter
from starlette._utils import get_route_path
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import BaseRoute
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .body_limit import InferenceBodyLimit
from .dependencies import _bearer_scheme

#: The methods whose requests may carry a body.
BODY_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

#: A credential dependency: `(request, credentials)`, raising `HTTPException`
#: to refuse (`require_operator`, `require_operator_or_local_agent`, ...).
Gate = Callable[..., Any]


@dataclass(frozen=True)
class OwnerRoute:
    """One body-taking method of one owner route, and the credential it takes."""

    method: str
    path: str
    #: The route's own compiled pattern, which the router matches with.
    regex: re.Pattern[str]
    gate: Gate


def routes_of(routes: Iterable[BaseRoute]) -> Iterator[APIRoute]:
    """Every `APIRoute` of a router, in the order the router tries them, including those of
    routers it includes. Every router here is mounted without a prefix, so a route's own
    `path_regex` is the one the app matches with; a prefix would make it wrong, so it is
    refused rather than guessed at."""
    for route in routes:
        if isinstance(route, APIRoute):
            yield route
        elif (included := getattr(route, "original_router", None)) is not None:
            context = getattr(route, "include_context", None)
            if getattr(context, "prefix", "") != "":
                raise ValueError("a router included with a prefix cannot be matched here")
            yield from routes_of(included.routes)


def gates_for(routers: Iterable[tuple[APIRouter, Gate]]) -> list[OwnerRoute]:
    """Every body-taking route of each router, with the dependency the router is
    mounted with. A route added to one of these routers is covered without a list
    to remember."""
    found: list[OwnerRoute] = []
    for router, gate in routers:
        for route in routes_of(router.routes):
            for method in sorted((route.methods or set()) & BODY_METHODS):
                found.append(OwnerRoute(method, route.path, route.path_regex, gate))
    return found


async def _unread() -> Message:
    # A credential check that asked for the body would defeat the point.
    raise RuntimeError("the credential check may not read the request body")


class CredentialFirst:
    """Answer an owner route's 401 (or 403) before its body is read, then
    bound the body at `limit` bytes."""

    def __init__(self, app: ASGIApp, *, gates: Iterable[OwnerRoute], limit: int) -> None:
        self.app = app
        self.gates = list(gates)
        self.limit = limit
        # Only gated requests reach it, so every one is bounded, whatever its path
        # spelling. `driver=True` is the `{"detail": {title, status, detail}}` envelope.
        self.bounded = InferenceBodyLimit(app, default_limit=limit, driver=True)

    def gate_for(self, scope: Scope) -> Gate | None:
        """The credential check for this request, matched as the router matches it."""
        method = scope["method"].upper()
        path = get_route_path(scope)
        for owner in self.gates:
            if owner.method == method and owner.regex.match(path):
                return owner.gate
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        gate = self.gate_for(scope)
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


#: A public door's own check: its refusal, or None to let the request on.
Check = Callable[[Request], Awaitable[Response | None]]


@dataclass(frozen=True)
class DoorRoute:
    """One body-taking method of one public door, and the door's own credential check."""

    method: str
    path: str
    regex: re.Pattern[str]
    check: Check


def doors_for(
    routers: Iterable[APIRouter], check_for: Callable[[APIRoute], Check | None]
) -> list[DoorRoute]:
    """Every body-taking route of the routers, in the app's order, with its door's check;
    a route `check_for` has none for is left out (`test_front_door_credential_first.py`
    then requires that it reads no body before it checks its caller)."""
    found: list[DoorRoute] = []
    for router in routers:
        for route in routes_of(router.routes):
            check = check_for(route)
            if check is None:
                continue
            for method in sorted((route.methods or set()) & BODY_METHODS):
                found.append(DoorRoute(method, route.path, route.path_regex, check))
    return found


class FrontDoorFirst:
    """Run a public door's own credential check before the body limits read its body
    (gateway#24), and answer its refusal in the door's own shape. The door checks
    again, and admits, once the request reaches it."""

    def __init__(self, app: ASGIApp, *, doors: Iterable[DoorRoute]) -> None:
        self.app = app
        self.doors = list(doors)

    def check_for(self, scope: Scope) -> Check | None:
        """The check of the door the router would serve this request at; for a body sent
        to a door's path with another method (which the router refuses 405), that door's
        check still, since a body limit reads by path (`POST /v1/cachedContents/`, whose
        door takes PATCH, was read up to 1 MiB before the 405)."""
        method = scope["method"].upper()
        if method not in BODY_METHODS:
            return None
        path = get_route_path(scope)
        for door in self.doors:
            if door.method == method and door.regex.match(path):
                return door.check
        for door in self.doors:
            if door.regex.match(path):
                return door.check
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        check = self.check_for(scope) if scope["type"] == "http" else None
        if check is not None:
            refused = await check(Request(scope, _unread))
            if refused is not None:
                await refused(scope, receive, send)
                return
        await self.app(scope, receive, send)
