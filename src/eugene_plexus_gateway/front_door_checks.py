"""Each public door's own credential check, run from the headers before its body is read.

gateway#24. The body limits (`InferenceBodyLimit`, `GeminiBodyLimit`,
`FilesBodyLimit`) buffer a whole body, up to 16-36 MiB, and only then does a door
check who is asking; `/v1/embeddings` and `/v1/systemone` also parsed it (a 422 to a
caller with no key). `credential_first.FrontDoorFirst` runs the check here first.

Each check is the door's own, and answers in the door's own shape, so a refusal
reads exactly as it did when the door gave it:

* the doors that declare `require_authorized`: that dependency, FastAPI's `detail`;
* the Anthropic doors: `anthropic.authorize`, its 403 (never 401: Claude Code
  retries a 401 without bound);
* the Responses doors: `responses.authorize`, OpenAI's envelope;
* the Gemini doors: `gemini.authorize`, Google's envelope, and the key may be
  `?key=` (moved aside by `QueryKeyRedaction`, which runs before this);
* the Files doors and Gemini's Files and cachedContents: `files_door.check_caller`,
  each in its own envelope. A Gemini upload chunk carries no key: its signed address
  is its credential, and `FilesBodyLimit` checks that before it reads a byte.

**Only a refusal of the credential (401, 403) is answered here.** Anything else (the
key policy unavailable, a 503) is left to the door, which answers it in its own way
(the count doors say "cannot count", not 503). **Nothing here admits**: admission
(rate, concurrency, budgets) still runs once, in the door; these checks have no
request context yet, so they set none.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import HTTPException
from fastapi.exception_handlers import http_exception_handler
from fastapi.routing import APIRoute
from starlette.requests import Request
from starlette.responses import Response

from . import files_door, gemini, gemini_files
from .dependencies import _bearer_scheme, require_authorized

#: A door's check: its refusal, or None to let the request on to the door.
Check = Callable[[Request], Awaitable[Response | None]]

#: The statuses that refuse a credential; anything else is the door's to answer.
REFUSALS = frozenset({401, 403})

_DOORS = "eugene_plexus_gateway.routes.doors."

#: The Files doors' methods that hand a Gemini key to Gemini's handlers (`files_door`:
#: list, retrieve, delete).
_HANDED_TO_GEMINI = frozenset({"GET", "DELETE"})


async def _dependency(request: Request) -> Response | None:
    try:
        await require_authorized(request, await _bearer_scheme(request))
    except HTTPException as refused:
        if refused.status_code in REFUSALS:
            return await http_exception_handler(request, refused)
    return None


async def _anthropic(request: Request) -> Response | None:
    from . import anthropic

    try:
        await anthropic.authorize(request)
    except anthropic.Refusal as refused:
        if refused.status in REFUSALS:
            return refused.response()
    return None


async def _responses(request: Request) -> Response | None:
    from . import responses

    try:
        await responses.authorize(request)
    except responses.Refusal as refused:
        if refused.status in REFUSALS:
            return refused.response()
    return None


async def _gemini(request: Request) -> Response | None:
    try:
        denied = await gemini.authorize(request)
    except HTTPException as refused:  # a path `gemini.is_request` does not know
        if refused.status_code in REFUSALS:
            return await http_exception_handler(request, refused)
        return None
    return denied if denied is not None and denied.status_code in REFUSALS else None


async def _files(request: Request) -> Response | None:
    if request.method.upper() in _HANDED_TO_GEMINI and gemini.has_key(request.scope):
        # The Files doors hand a request that carries a Gemini key to Gemini's handlers on
        # their GETs and DELETE only; a POST is answered with the door's own Bearer.
        return await _gemini_files(request)
    anthropic = files_door.is_anthropic(request)
    try:
        await files_door.check_caller(request, anthropic=anthropic)
    except files_door.DoorRefusal as refused:
        if refused.status in REFUSALS:
            return files_door.error_response(anthropic, refused)
    return None


async def _gemini_files(request: Request) -> Response | None:
    if gemini_files.is_chunk(request.scope):
        return None
    try:
        await gemini_files.check_caller(request)
    except files_door.DoorRefusal as refused:
        if refused.status in REFUSALS:
            return gemini_files.refusal_response(refused)
    return None


def check_for(route: APIRoute) -> Check | None:
    """The credential check of the door `route` is, or None for a door that has none
    here (the stored-response doors check their caller before they read a body)."""
    if require_authorized in [d.call for d in route.dependant.dependencies]:
        return _dependency
    module = route.endpoint.__module__
    by_module: dict[str, Check] = {
        _DOORS + "anthropic": _anthropic,
        _DOORS + "responses": _responses,
        _DOORS + "gemini": _gemini,
        files_door.__name__: _files,
        gemini_files.__name__: _gemini_files,
        "eugene_plexus_gateway.gemini_caches": _gemini_files,
    }
    return by_module.get(module)
