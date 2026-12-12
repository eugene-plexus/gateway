"""Eugene's own MCP server at the gateway's `/mcp` (row 79).

Design: `specs/docs/design/rows/row-79.md`; calls R79-C1 (the gateway's `/mcp`, not a
component of its own) and R79-C2 (what a key may see), both default built. An agent such
as Antigravity, Gemini CLI or Claude Code adds `/mcp` once with a client key, and can then
list the models that key may use and hand work to one of them:

* `list_models` and `model_status` read;
* `ask_model` sends a prompt to a named model and returns its whole answer;
* `embed` returns embeddings from a named model.

**One front door, not a second one.** The route (`routes/doors/mcp.py`) declares
`require_authorized`, so `FrontDoorFirst` checks the credential from the headers before a
byte of the body is read, on every spelling the router serves, and `DoorBodyLimit` bounds
the body at `BODY_BYTES`. The tools then do nothing a key could not do through the OpenAI
door, because they ARE the OpenAI door: each one is a request to `GET /v1/models`,
`POST /v1/chat/completions` or `POST /v1/embeddings`, made in this process through the
whole app (`call_door`), with the caller's own credential. The routing table, the key's
model policy, its rate, concurrency and budget, the gateway's parameters and the metrics
all run exactly as for a client of those doors, because nothing here re-implements them.
A refusal is the door's status and words, passed on.

**What a key sees** (R79-C2): models, their state and context length, what they serve,
and the serving machine's label. Never an address, a path, another key, a person or a
setting: an engine's last failure is passed on with addresses and folders cut out
(`plain_failure`).

**Stateless** (the official MCP SDK's Streamable HTTP, the series Workbench pins): no
session is held, so a restart loses nothing and two gateways share nothing. Answers are
`text/event-stream`, so `ask_model` can send the answer's text as it arrives in
`notifications/progress` to a client that asked for progress; the result is still whole.
Logs carry the tool, the status and the time, never a prompt or an answer.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import anyio
import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from pydantic import ValidationError
from starlette.types import Message, Receive, Scope, Send

from . import __version__
from ._generated.models import (
    McpAskModelArguments,
    McpAskModelResult,
    McpEmbedArguments,
    McpEmbedResult,
    McpMachine,
    McpModel,
    McpModelList,
    McpModelState,
    McpModelStatus,
    McpModelStatusArguments,
    McpToolError,
    McpUsage,
)
from .routing import COMING_UP, RoutingTable

log = logging.getLogger(__name__)

PATH = "/mcp"
#: The most one request to `/mcp` may carry. A prompt with its files is text.
BODY_BYTES = 1024 * 1024

#: The caller's headers a door call carries: the credential, a person's sign-in, the
#: band it asked for, its trace, and what it is. Nothing else of the outer request
#: reaches a door (not `X-Eugene-App-Operation`, not a Gemini key).
CARRIED = frozenset(
    {
        b"authorization",
        b"x-eugene-person-token",
        b"x-eugene-band",
        b"traceparent",
        b"tracestate",
        b"user-agent",
        b"host",
    }
)

FAILED = (
    "The gateway could not do that because of a problem on its side. Its log says what; "
    "try again in a moment."
)
#: Most characters of an engine's failure `model_status` passes on.
MAX_FAILURE_CHARS = 400


# --------------------------------------------------------------------------- #
# A door, called in this process
# --------------------------------------------------------------------------- #


@dataclass
class DoorAnswer:
    """What a door answered: its status, its headers (lower-case names) and its body."""

    status: int
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""

    def json(self) -> Any:
        try:
            return json.loads(self.body)
        except ValueError:
            return None


async def call_door(
    outer: Scope,
    method: str,
    path: str,
    payload: Any = None,
    *,
    on_body: Callable[[bytes], Awaitable[None]] | None = None,
) -> DoorAnswer:
    """Send one request to this gateway's own `path`, through every middleware and the
    door itself, as the caller of `outer` with its credential (`CARRIED`).

    The app is `outer["app"]`, the whole FastAPI app: the request meets the early
    credential check, the body limit, client admission, the drain and the door, exactly
    as one from the network does. `on_body` sees each piece of the answer as the door
    sends it (a stream)."""
    app = outer["app"]
    body = b"" if payload is None else json.dumps(payload).encode("utf-8")
    headers = [(k, v) for k, v in outer.get("headers", ()) if k.lower() in CARRIED]
    if payload is not None:
        headers += [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ]
    scope: Scope = {
        "type": "http",
        "asgi": dict(outer.get("asgi") or {"version": "3.0"}),
        "http_version": outer.get("http_version", "1.1"),
        "method": method,
        "scheme": outer.get("scheme", "http"),
        "path": path,
        "raw_path": path.encode("utf-8"),
        "root_path": outer.get("root_path", ""),
        "query_string": b"",
        "headers": headers,
        "client": outer.get("client"),
        "server": outer.get("server"),
        "state": dict(outer.get("state") or {}),
        "extensions": {},
    }
    delivered = False
    gone = anyio.Event()

    async def receive() -> Message:
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        # The caller stays connected for as long as this call runs: a door that
        # watches for a disconnect waits here, and is cancelled with the call.
        await gone.wait()
        return {"type": "http.disconnect"}

    answer = DoorAnswer(status=500)
    started = False
    pieces: list[bytes] = []

    async def send(message: Message) -> None:
        nonlocal started
        if message["type"] == "http.response.start":
            started = True
            answer.status = int(message["status"])
            answer.headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in message.get("headers", ())
            }
        elif message["type"] == "http.response.body":
            piece = message.get("body", b"")
            if piece:
                pieces.append(piece)
                if watcher is not None and not gone.is_set():
                    try:
                        await watcher(piece)
                    except Exception as exc:
                        # Progress is a courtesy: a caller that cannot take it any more
                        # still gets the answer, and the door is never failed by it.
                        log.debug("mcp: progress stopped: %s", type(exc).__name__)
                        stop_watching()

    watcher = on_body

    def stop_watching() -> None:
        nonlocal watcher
        watcher = None

    # The door runs in its own task. The MCP SDK cancels the caller's task group when
    # the caller of /mcp goes away (or its own deadline passes), and an anyio cancel
    # scope cancels again at every await: a door awaited here directly would be
    # cancelled inside its own cleanup, and the key's lease and the drain's count would
    # never be given back. So the door is awaited through a shield; on cancellation it
    # sees its caller disconnect, as a client of its own would, and ends its own way
    # (it stops the backend, gives the lease back and records the request) out of the
    # SDK's reach. Then the cancellation goes on.
    door = asyncio.ensure_future(app(scope, receive, send))
    try:
        try:
            await asyncio.shield(door)
        except asyncio.CancelledError:
            gone.set()
            stop_watching()
            with anyio.CancelScope(shield=True):
                await asyncio.wait({door})
            if not door.cancelled() and door.exception() is not None:
                log.debug("mcp: %s %s ended with %s", method, path, type(door.exception()).__name__)
            raise
    except Exception as exc:
        # The app answers its own failures with a 500 and then raises them on; the
        # answer it sent stands, and one it never sent is a 500 here.
        log.warning("mcp: %s %s failed in the gateway: %s", method, path, type(exc).__name__)
        if not started:
            answer.status = 500
    finally:
        gone.set()
    answer.body = b"".join(pieces)
    return answer


# --------------------------------------------------------------------------- #
# What a tool answers
# --------------------------------------------------------------------------- #


class ToolFailed(Exception):
    """A tool that did not run, with the door's status and words (`McpToolError`)."""

    def __init__(self, error: McpToolError) -> None:
        super().__init__(error.message)
        self.error = error


def _retry_after(headers: dict[str, str]) -> int | None:
    value = headers.get("retry-after", "")
    return int(value) if value.isdigit() and len(value) <= 9 else None


def refusal_of(answer: DoorAnswer) -> McpToolError:
    """A door's refusal as `McpToolError`: its status, its `error.type` and `error.code`,
    its words and its `Retry-After`. The OpenAI envelope, or the front door's `Problem`."""
    said = answer.json()
    kind = code = None
    message: str | None = None
    if isinstance(said, dict):
        error = said.get("error")
        detail = said.get("detail")
        if isinstance(error, dict):
            message = error.get("message") if isinstance(error.get("message"), str) else None
            kind = error.get("type") if isinstance(error.get("type"), str) else None
            code = error.get("code") if isinstance(error.get("code"), str) else None
        elif isinstance(detail, dict):
            words = detail.get("detail") or detail.get("title")
            message = words if isinstance(words, str) else None
        elif isinstance(detail, str):
            message = detail
    return McpToolError(
        status=answer.status,
        type=kind,
        code=code,
        message=message or f"The gateway answered {answer.status} and said nothing more.",
        retryAfterSeconds=_retry_after(answer.headers),
    )


def _refused(status: int, message: str) -> ToolFailed:
    return ToolFailed(McpToolError(status=status, message=message))


def _arguments[T](model: type[T], arguments: dict[str, Any]) -> T:
    """The tool's arguments, checked against the contract's own schema; a refusal names
    the argument and what is wrong with it."""
    try:
        return model.model_validate(arguments)  # type: ignore[attr-defined, no-any-return]
    except ValidationError as exc:
        errors = exc.errors()
        # A value that may be one of two shapes (`embed`'s `input`: a text or a list of
        # texts) fails once per shape: name the failure of the shape it has, not the
        # other shape's "should be a valid string", and never a generated class's name.
        first = next((e for e in errors if not str(e.get("type", "")).endswith("_type")), errors[0])
        loc = [str(p) for p in first.get("loc", ()) if not re.fullmatch(r"Mcp\w+", str(p))]
        where = ".".join(loc) or "arguments"
        raise _refused(400, f"`{where}`: {first.get('msg', 'is not valid')}.") from None


# An address (`scheme://...`, an IPv4 or IPv6 address with or without a port, a
# `name:port`), a secret (`key=...`, `token: ...`) and a folder (a Windows drive, a UNC
# share, or an absolute POSIX path with a folder in it).
_URL = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s'\"<>()]+", re.IGNORECASE)
_IP = re.compile(
    r"\[[0-9a-f:.%]+\](?::\d+)?"
    r"|\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b"
    r"|(?<![\w:.])(?:(?:[0-9a-f]{1,4}:){7}[0-9a-f]{1,4}"
    r"|(?:[0-9a-f]{1,4}:)*[0-9a-f]{0,4}::(?:[0-9a-f]{1,4}:)*[0-9a-f]{0,4})(?:%\w+)?(?![\w:])",
    re.IGNORECASE,
)
_HOST_PORT = re.compile(r"(?<![\w.-])(?:[a-z0-9-]+\.)*[a-z0-9-]*[a-z][a-z0-9-]*:\d{2,5}\b", re.I)
# A source file and its line (`ggml.c:1234`, `llama.cpp:80`) is the engine's own words.
_SOURCE_LINE = re.compile(r"\.(?:c|cc|cpp|cu|h|hpp|m|mm|py|rs|go|metal):\d+$", re.IGNORECASE)
_SECRET = re.compile(
    r"\b[\w-]*(?:key|token|secret|password|passwd|auth\w*)\b\s*[=:]\s*\S+", re.IGNORECASE
)
_PATH = re.compile(
    r"(?:(?<![\w])[A-Za-z]:[\\/]|\\\\|(?<![\w.])/)(?:[^\s'\"<>|\\/]+[\\/])+([^\s'\"<>|\\/]*)"
)
# A host name with no port, by the suffixes home and office networks use.
_HOST = re.compile(
    r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:local|lan|home|internal|intranet|corp|localdomain"
    r"|arpa|ts\.net|com|net|org|io|dev|cloud)\b",
    re.IGNORECASE,
)
_MARK = "\x00"
#: What a key is told when the engine's words were all addresses and folders.
FAILURE_ELSEWHERE = (
    "The engine failed, and its words name addresses or folders on the machine. "
    "Read them on the machine's page in the console."
)


def _host_port(match: re.Match[str]) -> str:
    return match.group(0) if _SOURCE_LINE.search(match.group(0)) else "(an address)"


def plain_failure(text: str | None) -> str | None:
    """An engine's failure in its own words, with every address and secret cut out and
    every path cut to its last part (a file's name says what failed; its folder says
    nothing a key may know), on one line, at most `MAX_FAILURE_CHARS`.

    What the cuts cannot read for sure (a path with a space in it, a host name, an
    address in a form they do not know) is not passed on: the words stop before the
    first `\\`, `/`, `name:port`, address or host name left. When nothing worth reading
    is left, `FAILURE_ELSEWHERE` points at the console."""
    if not text:
        return None
    out = _URL.sub("(an address)", text.replace(_MARK, ""))
    out = _SECRET.sub("(hidden)", out)
    out = _IP.sub("(an address)", out)
    out = _HOST_PORT.sub(_host_port, out)
    # Each path cut is marked where it starts: a path that goes on past a space leaves a
    # separator behind it, and then the words stop where that path began.
    # A file's name (`x.gguf`) is kept; a last part with no extension is a folder's.
    out = _PATH.sub(lambda m: _MARK + (m.group(1) if "." in m.group(1) else "(a folder)"), out)
    out = " ".join(out.split())
    left = [m.start() for m in (re.search(r"[\\/]", out), _HOST.search(out), _IP.search(out)) if m]
    left += [m.start() for m in _HOST_PORT.finditer(out) if not _SOURCE_LINE.search(m.group(0))]
    if left:
        first = min(left)
        began = out.rfind(_MARK, 0, first)
        cut = out[:began] if began >= 0 else out[:first]
        if began < 0:
            cut = cut[: cut.rfind(" ")] if " " in cut else ""
        out = cut.rstrip(" :;,(\"'")
    out = out.replace(_MARK, "")
    if len(re.sub(r"\((?:an address|a folder|hidden)\)|[^A-Za-z]", "", out)) < 3:
        return FAILURE_ELSEWHERE
    if len(out) > MAX_FAILURE_CHARS:
        out = out[: MAX_FAILURE_CHARS - 1].rstrip() + "…"
    return out


# --------------------------------------------------------------------------- #
# The tools
# --------------------------------------------------------------------------- #


def _empty_schema() -> dict[str, Any]:
    return {"type": "object", "properties": {}, "additionalProperties": False}


_MODEL_ARG = {
    "type": "string",
    "minLength": 1,
    "maxLength": 512,
    "description": "A model's id, as list_models gives it.",
}

TOOLS: dict[str, types.Tool] = {
    "list_models": types.Tool(
        name="list_models",
        title="List my models",
        description=(
            "The models of this Eugene Plexus install that this key may use, with each one's "
            "state (ready, asleep, loading or unavailable), its context length in tokens, what "
            "it serves (chat for ask_model, embeddings for embed) and whether it is local (it "
            "runs on a machine of this install, so what is sent to it stays there)."
        ),
        input_schema=_empty_schema(),
        annotations=types.ToolAnnotations(read_only_hint=True, open_world_hint=False),
    ),
    "model_status": types.Tool(
        name="model_status",
        title="One model in detail",
        description=(
            "One model this key may use, in detail: which machines serve it, whether it is "
            "loaded there, and the engine's own words for its latest failure."
        ),
        input_schema={
            "type": "object",
            "properties": {"model": _MODEL_ARG},
            "required": ["model"],
        },
        annotations=types.ToolAnnotations(read_only_hint=True, open_world_hint=False),
    ),
    "ask_model": types.Tool(
        name="ask_model",
        title="Ask one of my models",
        description=(
            "Send a prompt to one of this install's models and get its whole answer. Use it to "
            "hand work to a model of the person's own: long summaries, bulk rewrites, and "
            "private material that should stay on their machines (choose a model whose local "
            "is true). Files go as text, each under its name. The key's limits apply: a model "
            "it may not use, a rate limit or a spent budget is refused in the gateway's words."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "model": _MODEL_ARG,
                "prompt": {"type": "string", "minLength": 1},
                "system": {"type": "string", "description": "System text, sent first."},
                "files": {
                    "type": "array",
                    "maxItems": 20,
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "minLength": 1, "maxLength": 256},
                            "text": {"type": "string"},
                        },
                        "required": ["name", "text"],
                    },
                },
                "max_tokens": {"type": "integer", "minimum": 1},
                "temperature": {"type": "number", "minimum": 0, "maximum": 2},
            },
            "required": ["model", "prompt"],
        },
        # Not read-only: it spends the key's budget, and may send the words to a cloud
        # model. Not idempotent: each call is charged. Clients ask the person first.
        annotations=types.ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        ),
    ),
    "embed": types.Tool(
        name="embed",
        title="Embeddings from one of my models",
        description=(
            "Embeddings (vectors) for one text or up to 256 texts, from one of this install's "
            "models that serves embeddings, in the order given."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "model": _MODEL_ARG,
                "input": {
                    "anyOf": [
                        {"type": "string", "minLength": 1},
                        {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 256,
                            "items": {"type": "string", "minLength": 1},
                        },
                    ]
                },
            },
            "required": ["model", "input"],
        },
        # Not read-only: it spends the key's budget, and may send the words to a cloud
        # model. Not idempotent: each call is charged. Clients ask the person first.
        annotations=types.ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        ),
    ),
}


def _table(outer: Scope) -> RoutingTable | None:
    return getattr(outer["app"].state, "routing", None)


def _listed_backends(table: RoutingTable | None, entry: dict[str, Any]) -> list[Any]:
    """The backends `GET /v1/models` listed this model with for the caller: its
    `x_eugene_plexus.drivers`, which the door restricted to the caller's policy."""
    if table is None:
        return []
    drivers = set((entry.get("x_eugene_plexus") or {}).get("drivers") or [])
    return [b for b in table.resolve(str(entry["id"])).backends() if b.name in drivers]


def _state(table: RoutingTable | None, entry: dict[str, Any]) -> McpModelState:
    routing = entry.get("x_eugene_plexus") or {}
    if (routing.get("ready_backends") or 0) > 0:
        return McpModelState.ready
    for backend in _listed_backends(table, entry):
        runtime = backend.runtime
        if runtime is not None and (runtime.status in COMING_UP or runtime.restarting):
            return McpModelState.loading
    if routing.get("on_demand"):
        return McpModelState.asleep
    return McpModelState.unavailable


def _model(table: RoutingTable | None, entry: dict[str, Any]) -> McpModel:
    routing = entry.get("x_eugene_plexus") or {}
    context = routing.get("context_length")
    return McpModel(
        id=str(entry["id"]),
        state=_state(table, entry),
        contextLength=context if isinstance(context, int) and context > 0 else None,
        serves=[str(s) for s in routing.get("surfaces") or []],
        local=routing.get("locality") == "local",
    )


class Tools:
    """What each tool does, for the caller of one request to `/mcp` (`outer`)."""

    async def listed(self, outer: Scope) -> list[dict[str, Any]]:
        """`GET /v1/models` as the caller: the models its key may use, as that door
        filters them (its allowed models, its group's, local only)."""
        answer = await call_door(outer, "GET", "/v1/models")
        if answer.status != 200:
            raise ToolFailed(refusal_of(answer))
        said = answer.json()
        data = said.get("data") if isinstance(said, dict) else None
        return [m for m in data or [] if isinstance(m, dict) and isinstance(m.get("id"), str)]

    async def list_models(self, outer: Scope, arguments: dict[str, Any], **_: Any) -> Any:
        table = _table(outer)
        return McpModelList(models=[_model(table, m) for m in await self.listed(outer)])

    async def model_status(self, outer: Scope, arguments: dict[str, Any], **_: Any) -> Any:
        asked = _arguments(McpModelStatusArguments, arguments)
        entry = next((m for m in await self.listed(outer) if m["id"] == asked.model), None)
        if entry is None:
            # The same answer for a model that does not exist and one this key may not
            # use, as `GET /v1/models/{model}` gives: a key learns nothing of the others.
            raise _refused(
                404,
                f"There is no model {asked.model!r} that this key may use. "
                "list_models names the ones it may.",
            )
        table = _table(outer)
        model = _model(table, entry)
        machines: list[McpMachine] = []
        failure: str | None = None
        for backend in _listed_backends(table, entry):
            runtime = backend.runtime
            machine = McpMachine(
                machine=table.machine_label(backend.node) if table is not None else "",
                state=str(runtime.status or "unknown") if runtime is not None else "ready",
                loaded=bool(backend.eligible),
            )
            if machine not in machines:
                machines.append(machine)
            if failure is None and runtime is not None:
                failure = plain_failure(runtime.last_error)
        return McpModelStatus(
            id=model.id,
            state=model.state,
            contextLength=model.contextLength,
            serves=model.serves,
            local=model.local,
            machines=machines,
            lastFailure=failure,
        )

    async def ask_model(
        self,
        outer: Scope,
        arguments: dict[str, Any],
        *,
        progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> Any:
        asked = _arguments(McpAskModelArguments, arguments)
        prompt = asked.prompt
        for file in asked.files or []:
            prompt += f"\n\n--- {file.name} ---\n{file.text}"
        messages: list[dict[str, Any]] = []
        if asked.system:
            messages.append({"role": "system", "content": asked.system})
        messages.append({"role": "user", "content": prompt})
        request: dict[str, Any] = {"model": asked.model, "messages": messages}
        if asked.max_tokens is not None:
            request["max_tokens"] = asked.max_tokens
        if asked.temperature is not None:
            request["temperature"] = asked.temperature
        if progress is None:
            answer = await call_door(outer, "POST", "/v1/chat/completions", request)
            said = answer.json()
            if answer.status != 200 or not isinstance(said, dict):
                raise ToolFailed(refusal_of(answer))
            choice = (said.get("choices") or [{}])[0]
            usage = said.get("usage") or None
            return McpAskModelResult(
                model=str(said.get("model") or asked.model),
                text=str((choice.get("message") or {}).get("content") or ""),
                finishReason=choice.get("finish_reason"),
                usage=_usage(usage, "completion_tokens"),
            )
        return await self._ask_streamed(outer, {**request, "stream": True}, asked, progress)

    async def _ask_streamed(
        self,
        outer: Scope,
        request: dict[str, Any],
        asked: McpAskModelArguments,
        progress: Callable[[str], Awaitable[None]],
    ) -> Any:
        """The chat door's stream, its text sent on as progress as it arrives."""
        request["stream_options"] = {"include_usage": True}
        text: list[str] = []
        pending = ""
        found: dict[str, Any] = {"model": None, "finish": None, "usage": None, "error": None}

        async def on_body(piece: bytes) -> None:
            nonlocal pending
            pending += piece.decode("utf-8", "replace")
            while "\n\n" in pending:
                event, pending = pending.split("\n\n", 1)
                for line in event.splitlines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    if isinstance(chunk.get("error"), dict):
                        found["error"] = chunk["error"]
                        continue
                    found["model"] = chunk.get("model") or found["model"]
                    if chunk.get("usage"):
                        found["usage"] = chunk["usage"]
                    for choice in chunk.get("choices") or []:
                        if choice.get("finish_reason"):
                            found["finish"] = choice["finish_reason"]
                        words = (choice.get("delta") or {}).get("content")
                        if isinstance(words, str) and words:
                            text.append(words)
                            await progress(words)

        answer = await call_door(outer, "POST", "/v1/chat/completions", request, on_body=on_body)
        if answer.status != 200:
            raise ToolFailed(refusal_of(answer))
        if found["error"] is not None:
            error = found["error"]
            raise ToolFailed(
                McpToolError(
                    status=502,
                    type=error.get("type") if isinstance(error.get("type"), str) else None,
                    code=error.get("code") if isinstance(error.get("code"), str) else None,
                    message=str(error.get("message") or "The answer ended with an error."),
                )
            )
        return McpAskModelResult(
            model=str(found["model"] or asked.model),
            text="".join(text),
            finishReason=found["finish"],
            usage=_usage(found["usage"], "completion_tokens"),
        )

    async def embed(self, outer: Scope, arguments: dict[str, Any], **_: Any) -> Any:
        asked = _arguments(McpEmbedArguments, arguments)
        given = asked.input.root
        texts = given if isinstance(given, str) else [item.root for item in given]
        request = {"model": asked.model, "input": texts, "encoding_format": "float"}
        answer = await call_door(outer, "POST", "/v1/embeddings", request)
        said = answer.json()
        if answer.status != 200 or not isinstance(said, dict):
            raise ToolFailed(refusal_of(answer))
        rows = sorted(said.get("data") or [], key=lambda row: row.get("index", 0))
        vectors = [[float(x) for x in row.get("embedding") or []] for row in rows]
        return McpEmbedResult(
            model=str(said.get("model") or asked.model),
            dimensions=len(vectors[0]) if vectors else 0,
            embeddings=vectors,
            usage=_usage(said.get("usage"), None),
        )


def _usage(usage: Any, completion: str | None) -> McpUsage | None:
    if not isinstance(usage, dict):
        return None
    prompt = usage.get("prompt_tokens")
    done = usage.get(completion) if completion else None
    return McpUsage(
        promptTokens=prompt if isinstance(prompt, int) else None,
        completionTokens=done if isinstance(done, int) else None,
    )


def _render(name: str, result: Any) -> str:
    """The text half of a tool's answer, for a client that reads only text."""
    if name == "ask_model":
        return str(result.text)
    if name == "list_models":
        if not result.models:
            return "This key may use no model here now."
        return "\n".join(
            f"- {m.id}: {m.state.value}"
            + (f", {m.contextLength:,} tokens" if m.contextLength else "")
            + (f", serves {', '.join(m.serves)}" if m.serves else "")
            + (", local" if m.local else "")
            for m in result.models
        )
    return json.dumps(result.model_dump(mode="json", exclude_none=True), ensure_ascii=False)


# --------------------------------------------------------------------------- #
# The MCP server
# --------------------------------------------------------------------------- #

#: Where the route puts the caller's own request scope for the tools.
OUTER = "eugene.mcp.outer"


def _outer_of(ctx: Any) -> Scope:
    request = getattr(ctx, "request", None)
    scope = getattr(request, "scope", None) or {}
    outer = scope.get(OUTER)
    if not isinstance(outer, dict):
        raise _refused(500, FAILED)
    return outer


def _progress_of(ctx: Any) -> Callable[[str], Awaitable[None]] | None:
    """A sender of the answer's text as progress, when the call asked for progress."""
    meta = getattr(ctx, "meta", None) or {}
    token = meta.get("progress_token") if isinstance(meta, dict) else None
    if token is None and isinstance(meta, dict):
        token = meta.get("progressToken")
    session = getattr(ctx, "session", None)
    if token is None or session is None:
        return None
    sent = 0

    async def progress(words: str) -> None:
        nonlocal sent
        sent += len(words)
        await session.report_progress(float(sent), None, words)

    return progress


def make_server(tools: Tools) -> Server[Any]:
    async def list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=list(TOOLS.values()))

    async def call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        name = params.name
        started = time.perf_counter()
        try:
            outer = _outer_of(ctx)
            if name not in TOOLS:
                raise _refused(404, f"There is no tool named {name!r} here.")
            handler = getattr(tools, name)
            kwargs = {"progress": _progress_of(ctx)} if name == "ask_model" else {}
            result = await handler(outer, dict(params.arguments or {}), **kwargs)
        except ToolFailed as failed:
            log.info(
                "mcp: %s refused %d in %.0f ms",
                name,
                failed.error.status,
                (time.perf_counter() - started) * 1000,
            )
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=failed.error.message)],
                structured_content=failed.error.model_dump(mode="json"),
                is_error=True,
            )
        except Exception as exc:
            # The SDK would send an exception's own text, which can name paths.
            log.warning("mcp: %s failed: %s", name, type(exc).__name__)
            error = McpToolError(status=500, message=FAILED)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=FAILED)],
                structured_content=error.model_dump(mode="json"),
                is_error=True,
            )
        log.info("mcp: %s answered in %.0f ms", name, (time.perf_counter() - started) * 1000)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=_render(name, result))],
            structured_content=result.model_dump(mode="json"),
        )

    return Server(
        "eugene-plexus",
        version=__version__,
        title="Eugene Plexus: my models",
        instructions=(
            "Lists the models of this Eugene Plexus install that your key may use, and asks "
            "them. Use ask_model to hand work to one: long summaries, bulk rewrites, and "
            "private material that should stay on the person's machines (choose a model "
            "whose local is true). It reads and asks; it changes nothing."
        ),
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


class McpDoor:
    """The MCP session manager behind `/mcp`, run for the gateway's lifetime."""

    def __init__(self) -> None:
        # At DEBUG, sse-starlette logs every piece of every answer it streams: a model's
        # words, and a person's prompt in its progress. They are not the gateway's to
        # log, whatever level the operator chose for the rest.
        for name in ("sse_starlette", "sse_starlette.sse"):
            quiet = logging.getLogger(name)
            if quiet.level < logging.INFO:
                quiet.setLevel(logging.INFO)
        self.tools = Tools()
        self.server = make_server(self.tools)
        self.manager: StreamableHTTPSessionManager | None = None

    @asynccontextmanager
    async def running(self) -> AsyncIterator[None]:
        manager = StreamableHTTPSessionManager(app=self.server, stateless=True)
        async with manager.run():
            self.manager = manager
            try:
                yield
            finally:
                self.manager = None

    async def serve(self, scope: Scope, receive: Receive, send: Send) -> None:
        """One request to `/mcp`, its credential already checked by the route."""
        manager = self.manager
        if manager is None:
            raise RuntimeError("the MCP door is not running")
        await manager.handle_request({**scope, OUTER: scope}, receive, send)
