"""Shared infrastructure for gateway inference doors.

State accessors, recording, errors, routing, readiness, truncation checks,
and driver failure mapping.
"""

from __future__ import annotations

import logging
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from dataclasses import field as dc_field
from datetime import UTC, datetime
from typing import Any

import httpx
from fastapi import Depends, Request
from fastapi.responses import JSONResponse

from ... import (
    admission,
    anthropic,
    chat_contract,
    fair_queue,
    image_doors,
    moderation_door,
    remote_mcp,
    rerank_door,
    responses,
    server_tools,
    video_doors,
)
from ..._generated.models import (
    BackendKind,
    ChatCompletionRequest,
    CompletionRoutingInfo,
    OutputCap,
    SpeechRequest,
    SystemOneRequest,
)
from ...capabilities import calls_tools, tools_refused
from ...config import ConfigStore
from ...dependencies import require_authorized
from ...disconnect import ClientGone
from ...driver_client import (
    DriverClient,
    DriverError,
    RepetitionStopped,
    capacity_refused,
    credential_refused_next_step,
)
from ...lifecycle import LifecycleManager, WakeResult
from ...metrics import AttemptRow, CandidateRow, MetricsStore, RequestRow, ToolExecutionRow
from ...routing import Resolution, RoutingTable

log = logging.getLogger("eugene_plexus_gateway.routes.inference")

# Operator OR service token: a UI playground and another component
# (a Discord connector, say) are both legitimate callers of the front
# door. Config and admin stay operator-only.
_auth = [Depends(require_authorized)]


def _timeout_seconds(store: ConfigStore | None) -> float:
    """What the operator's own knob says, for a message that names it."""
    if store is None:
        return 600.0
    try:
        return float(store.get("requestTimeoutSeconds") or 600)
    except (TypeError, ValueError):
        return 600.0


def _routing(request: Request) -> RoutingTable | None:
    return getattr(request.app.state, "routing", None)


def _lifecycle(request: Request) -> LifecycleManager | None:
    return getattr(request.app.state, "lifecycle", None)


def _store(request: Request) -> ConfigStore | None:
    return getattr(request.app.state, "config_store", None)


def _metrics(request: Request) -> MetricsStore | None:
    return getattr(request.app.state, "metrics", None)


@dataclass(slots=True)
class _Recording:
    """The per-request facts settled before the backend call.

    One value rather than nine keyword arguments threaded through the
    route and into the streaming generator. Everything here is known by
    the time a backend is chosen; what `_record` adds afterwards is only
    what the response taught us.
    """

    metrics: MetricsStore | None
    started: float
    waited_ms: int = 0
    swapped_in: bool = False
    routing_ms: int | None = None
    refreshed: bool = False
    strategy: str | None = None
    candidates: list[CandidateRow] = dc_field(default_factory=list)
    streamed: bool = False
    #: Which key placed it (gateway#19): `chain`, `client`, `session`, `start`.
    affinity_key: str | None = None


def _affinity_kind(key: str | None, session: str | None) -> str | None:
    """The kind of key `affinity.key_for` made, from its own prefix: `c:` a
    stored conversation's or a chain's first response, `k:` the caller's
    `prompt_cache_key` or (when `session` was given) Claude Code's session id,
    `f:` the hash of the conversation's opening words. Never the key itself."""
    if not key:
        return None
    if key.startswith("c:"):
        return "chain"
    if key.startswith("k:"):
        return "session" if session else "client"
    return "start"


def _door_path() -> str | None:
    context = admission.current.get()
    return str(context.scope.get("path")) if context is not None else None


def _trace_parent() -> str | None:
    """The caller's `traceparent`, for a span that continues its trace."""
    context = admission.current.get()
    if context is None:
        return None
    for name, value in context.scope.get("headers", ()):
        if name == b"traceparent":
            return str(value.decode("latin-1"))[:128]
    return None


def _record(
    rec: _Recording,
    body: ChatCompletionRequest
    | SpeechRequest
    | chat_contract.TranscriptionAsk
    | image_doors.ImageAsk
    | video_doors.VideoAsk
    | moderation_door.ModerationAsk
    | rerank_door.RerankAsk
    | SystemOneRequest,
    tries: list[AttemptRow],
    *,
    served_model: str | None = None,
    tier: int | None = None,
    usage: Any = None,
    backend_ms: int | None = None,
    door: str | None = None,
    characters: int | None = None,
    audio_seconds: float | None = None,
    images: int | None = None,
    video_seconds: int | None = None,
    client: Any = None,
) -> None:
    """Join the per-attempt rows to the facts only this route holds.

    The hooks see every attempt and its own elapsed time; the route sees
    the requested model, the wake cost, the token counts and which tier
    answered. Neither is sufficient alone, which is why the two row
    shapes exist rather than one.

    Called on the failure paths as well as the success path, deliberately:
    a request that exhausted every backend is the most interesting row in
    the table, and recording only successes would make a failing backend
    look like an idle one.

    Never raises. An instrumentation bug must not turn a served
    completion into a 500.
    """
    _note_usage(served_model, any(a.served for a in tries), usage)
    if rec.metrics is None:
        return
    try:
        served = next((a for a in tries if a.served), None)
        # The driver's own measurement belongs to the attempt that
        # produced it, and only the serving attempt has one — a failed
        # attempt returned an exception, not a response with a latency
        # on it.
        if served is not None and backend_ms is not None:
            served.backend_ms = backend_ms
        # Keep the candidate list only when there was a decision to
        # make. One eligible backend and nothing rejected is not an
        # audit trail, it is a row per request saying "the only option
        # was chosen".
        considered = rec.candidates
        if len(considered) < 2 and all(c.eligible for c in considered):
            considered = []
        context = admission.current.get()
        # P8: every model call after the first went to one pinned backend,
        # so it is a turn of one answer and not a backend tried -- counted
        # as an attempt it would read as a cascade in every rollup.
        searched = client if isinstance(client, server_tools.SearchingClient) else None
        extra_turns = max(0, searched.turns - 1) if searched is not None else 0
        rec.metrics.record(
            RequestRow(
                started_at=datetime.now(UTC),
                # A moderation's model is settled before it is recorded (P6-1).
                requested_model=body.model or "",
                served_model=served_model,
                attempts=max(1, len(tries) - extra_turns),
                tier=tier if served is not None else None,
                total_ms=int((time.perf_counter() - rec.started) * 1000),
                waited_ms=rec.waited_ms,
                swapped_in=rec.swapped_in,
                streamed=rec.streamed,
                # The images doors' usage says input/output tokens (P4).
                prompt_tokens=getattr(usage, "promptTokens", getattr(usage, "inputTokens", None)),
                completion_tokens=getattr(
                    usage, "completionTokens", getattr(usage, "outputTokens", None)
                ),
                outcome="served" if served is not None else "error",
                tries=list(tries),
                routing_ms=rec.routing_ms,
                refreshed=rec.refreshed,
                strategy=rec.strategy,
                candidates=considered,
                client_key_id=context.key_id if context else None,
                client_key_name=context.key_name if context else None,
                person_id=context.person_id if context else None,
                app_client_id=context.app_client_id if context else None,
                request_id=context.id if context else None,
                elapsed_ms=int((time.perf_counter() - context.started) * 1000) if context else None,
                door=door,
                characters=characters,
                audio_seconds=audio_seconds,
                images=images,
                video_seconds=video_seconds,
                tool_executions=_tool_rows(searched),
                cached_tokens=getattr(usage, "cachedPromptTokens", None),
                affinity=getattr(getattr(client, "_inner", client), "affinity", None),
                # Row 11: the line it waited in, and what the wait did to it.
                queued_ms=context.queued_ms if context else None,
                band=context.band if context else None,
                tier_moves=getattr(getattr(client, "_inner", client), "tier_moves", None),
                outran_reserve=getattr(getattr(client, "_inner", client), "outran_reserve", None),
                affinity_key=rec.affinity_key,
                path=_door_path(),
                trace_parent=_trace_parent(),
            )
        )
        if (context := admission.current.get()) is not None:
            context.recorded = True
    except Exception:
        log.debug("could not record request metrics", exc_info=True)


def _note_usage(served_model: str | None, served: bool, usage: Any) -> None:
    """Row 40: tell the request's admission what it used, for the root that
    counts it at release. Only a served request counts; a failed one used
    nothing the caller is charged for."""
    context = admission.current.get()
    if context is None or not served:
        return
    try:
        context.used(
            served_model,
            getattr(usage, "promptTokens", getattr(usage, "inputTokens", None)),
            getattr(usage, "completionTokens", getattr(usage, "outputTokens", None)),
        )
    except Exception:
        log.debug("could not note request usage", exc_info=True)


def _tool_rows(searched: server_tools.SearchingClient | None) -> list[ToolExecutionRow]:
    """One metrics row per server-run tool call (P8, P8e), in the order they
    ran. No query and no prompt text, by A5's rule."""
    if searched is None:
        return []
    rows: list[ToolExecutionRow] = []
    for kind, value in searched.transcript:
        if kind == "search":
            rows.append(
                ToolExecutionRow(
                    tool=server_tools.WEB_SEARCH,
                    driver=value.driver,
                    node=value.node,
                    provider=value.provider,
                    version=value.version,
                    outcome=value.outcome,
                    results=len(value.results) if value.outcome == "ok" else None,
                    elapsed_ms=value.elapsed_ms,
                )
            )
        elif kind == "image":
            rows.append(
                ToolExecutionRow(
                    tool=server_tools.IMAGE_GENERATION,
                    driver=value.driver,
                    node=value.node,
                    provider=value.model,
                    version=value.version,
                    outcome=value.outcome,
                    results=1 if value.outcome == "ok" else None,
                    elapsed_ms=value.elapsed_ms,
                )
            )
        elif kind == "mcp":
            # The caller's server, tool and arguments are its own words: the
            # row says that a call ran, where, and how it went (row 59b).
            rows.append(
                ToolExecutionRow(
                    tool=remote_mcp.MCP,
                    driver=value.driver,
                    node=value.node,
                    outcome="ok" if value.outcome == "ok" else value.outcome,
                    elapsed_ms=value.elapsed_ms,
                )
            )
    return rows


def _error(
    *,
    code: int,
    message: str,
    error_type: str,
    param: str | None = None,
    error_code: str | None = None,
) -> JSONResponse:
    """OpenAI's error envelope, not RFC 7807.

    Returned as a plain JSONResponse rather than raised as an
    HTTPException because FastAPI would wrap the latter in its own
    `{"detail": ...}`, which is precisely the shape an OpenAI SDK cannot
    read.
    """
    body: dict[str, Any] = {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": error_code,
        }
    }
    return JSONResponse(status_code=code, content=body)


@dataclass(frozen=True)
class _Failure:
    """A refusal decided once and rendered per door.

    R4 put a second front door on the same routing. The refusals it
    shares -- no such model, the wrong surface, nothing ready, a
    toolless backend -- have to *say* the same thing on both and be
    *shaped* differently on each, because an OpenAI SDK and an Anthropic
    SDK each parse their own envelope and report anything else as a
    generic failure.

    So the decision and its wording live here and each door renders it.
    The alternative -- a second copy of these messages inside the
    Anthropic translator -- is how two surfaces start disagreeing about
    what the install is doing, which is the failure this project has
    already had between a contract and its implementation more than
    once.
    """

    code: int
    message: str
    error_type: str
    param: str | None = None
    retry_after: str | None = None
    #: The backend refused a prompt too long for the model's context, and
    #: the two numbers when it named both: the Anthropic door words this as
    #: Claude Code's `prompt is too long`, the one wording it compacts on.
    context_overflow: bool = False
    prompt_tokens: int | None = None
    context_tokens: int | None = None
    #: The queue's `QueueRefusalCode` (row 11), for `X-Eugene-Refusal-Reason`.
    refusal: str | None = None
    #: The error's `code` on the OpenAI door when it is not a queue refusal
    #: (row 37: `model_not_allowed`).
    error_code: str | None = None

    def _named(self, response: JSONResponse) -> JSONResponse:
        if self.retry_after:
            response.headers["Retry-After"] = self.retry_after
        if self.refusal:
            response.headers[admission.REASON_HEADER] = self.refusal
        return response

    def anthropic_message(self) -> str:
        if not self.context_overflow:
            return self.message
        return anthropic.prompt_too_long(self.prompt_tokens, self.context_tokens, self.message)

    def openai_error_code(self) -> str | None:
        code = self.refusal or self.error_code
        if (
            code is None
            and self.error_type != responses.OVERLOADED
            and responses.is_context_overflow(self.message)
        ):
            return "context_length_exceeded"
        return code

    def as_openai(self) -> JSONResponse:
        response = _error(
            code=self.code,
            message=self.message,
            error_type=self.error_type,
            param=self.param,
            error_code=self.openai_error_code(),
        )
        return self._named(response)

    def as_responses(self) -> JSONResponse:
        # A 404 becomes a 400 on this door too, on its own measurement:
        # Codex retries a 404 five times before it shows the message.
        response = responses.error_response(
            responses.status_for(self.code),
            self.message,
            error_type=self.error_type,
            param=self.param,
            code=self.error_code or responses.error_code(self.code, self.message, self.error_type),
        )
        return self._named(response)

    def as_anthropic(self) -> JSONResponse:
        # `status_for` moves exactly one code, and it moves on a
        # measurement: a 404's body is discarded by Claude Code and
        # replaced with a generic message blaming the model, which
        # would throw away the available-model list and the
        # sealed-control-root diagnosis.
        status = anthropic.status_for(self.code)
        response = anthropic.error_response(status, self.anthropic_message())
        return self._named(response)


def _control_root_hint(table: RoutingTable | None) -> str:
    """The sentence this 404 never said: whether the gateway could see
    past this host at all.

    A control root sealed after a container restart left every surface
    reporting healthy and this response naming two healthy places
    (2026-09-12). The routing table knows where it looked and what it
    got; say it. Nothing to add when the root answered -- then the
    problem really is on the agents.
    """
    if table is None:
        return ""
    root = table.control_root()
    if root.source == "none":
        return (
            " Only this host's agent was read: it is not enrolled and runs no control "
            "root, so there is no other node to look at (set controlUrl to override)."
        )
    if not root.reachable:
        return (
            f" The control root at {root.url} did not answer on the last refresh"
            f" ({root.error or 'no node list'}), so only the previously known agents were read."
        )
    return ""


def _outside_group(model: str, table: RoutingTable, role: Any, allowed: Any) -> _Failure | None:
    """Row 37: the refusal that names the person's group, when their groups'
    models are why nothing could serve `model`; None otherwise.

    A model one of their groups leaves out is a 403 (`model_not_allowed`)
    naming that group. A role whose models are all outside their lists is a
    404 naming the role, so a member knows to ask the owner rather than wait
    for a backend."""
    from ...model_patterns import MAX_MODEL_NAME, ModelScope

    if not isinstance(allowed, ModelScope) or len(model) > MAX_MODEL_NAME:
        return None
    if role is None:
        group = allowed.excluded_by(model)
        if group is None:
            return None
        return _Failure(
            code=403,
            message=(
                f"Your group {group} does not include {model}. Ask the owner, or choose "
                "another model."
            ),
            error_type="permission_error",
            param="model",
            error_code="model_not_allowed",
        )
    targets = [tier.target for tier in table.resolve(model).tiers if tier.target != model]
    if not targets or any(allowed.permits(target) for target in targets):
        return None
    label = "Reads pages" if role.role.value == "reads-pages" else role.label
    return _Failure(
        code=404,
        message=f"No model your groups allow has the role {label}.",
        error_type="model_not_found",
        param="model",
    )


def _no_such_model(model: str, table: RoutingTable | None) -> _Failure:
    from ...model_patterns import permits
    from ...model_roles import role_info

    role = role_info(model)
    context = admission.current.get()
    if context is not None and table is not None:
        refusal = _outside_group(model, table, role, context.allowed_models)
        if refusal is not None:
            return refusal
    unassigned_role = role is not None and (
        table is None or (not table.resolve(model).configured and not table.serves(model))
    )
    if (
        context is not None
        and context.key_id is not None
        and not (unassigned_role and permits(context.allowed_models, model))
    ):
        return _Failure(
            code=404,
            message="The requested model is unavailable or not permitted.",
            error_type="model_not_found",
        )
    if role is not None:
        label = "Reads pages" if role.role.value == "reads-pages" else role.label
        assigned = (
            [tier.target for tier in table.resolve(model).tiers if tier.target != model]
            if table is not None
            else []
        )
        message = (
            f"No reachable driver lists the models assigned to the role {label}: "
            f"{', '.join(assigned)}. Check their backends and Routing > Model roles. /routing/roles"
            if assigned
            else f"No model has the role {label}. Give one that role under "
            "Routing > Model roles. /routing/roles"
        )
        return _Failure(
            code=404,
            message=message,
            error_type="model_not_found",
            param="model",
        )
    adapter = table.adapter_refusal(model) if table is not None else None
    if adapter is not None:
        # Row 61: an adapter no runtime holds, with the runtimes that could.
        return _Failure(code=404, message=adapter, error_type="model_not_found", param="model")
    known = table.known_models() if table is not None else []
    if known:
        hint = f" Available models: {', '.join(known)}."
    else:
        hint = (
            " No models are currently routable. Check the agent's "
            "GET /v1/runtimes for an engine in `ready` state, and that an "
            "inference-driver in GET /v1/components is pointed at its url."
        ) + _control_root_hint(table)
    return _Failure(
        code=404,
        message=f"The model {model!r} does not exist.{hint}",
        error_type="invalid_request_error",
        param="model",
    )


def _any_backend_carries_tools(resolution: Resolution) -> bool:
    """Whether anything serving this model can carry tool definitions.

    Deliberately `any` and not the `all` that `GET /v1/models` reports.
    The two answer different questions: `/v1/models` advertises what a
    caller can *rely* on across every replica, and this decides whether
    to refuse a request outright. Refusing when one capable backend
    exists would fail a request that would have worked.

    **Only a driver's `toolCalling: false` is a reason to refuse**
    (2026-10-12): a backend that says nothing is taken to call tools
    (`calls_tools`), so a model on an engine nobody has measured is asked,
    not refused for it. A model that does not chat is not one that calls
    tools, and is refused as the wrong door before this is asked
    (`_wrong_surface`).
    """
    return any(calls_tools(b.model) for b in resolution.backends())


def _tools_unsupported(model: str, backends: int = 1) -> _Failure:
    """400, in OpenAI's envelope so a harness's SDK raises properly.

    The alternative -- dropping `tools` and answering -- is the failure
    this whole milestone exists to prevent: a harness cannot tell "the
    model chose not to call anything" from "nobody ever offered it the
    tools", so it retries, re-prompts, and loops. That is the reported
    symptom this project set out to fix, and producing it ourselves
    while claiming to route around it would be worse than not shipping
    tools at all.
    """
    return _Failure(
        code=400,
        message=tools_refused(model, backends),
        error_type="invalid_request_error",
        param="tools",
    )


def _no_door_yet(model: str, surfaces: Sequence[str], *, wanted: str) -> _Failure:
    """400 for a model whose only uses have no door here yet (P1-4).

    An account's speech, image or video model is on its driver's list and
    off `GET /v1/models` until its door is built. Named for what it is
    rather than passed down to fail as whatever the provider says about a
    chat request to a text-to-speech model.
    """
    return _Failure(
        code=400,
        message=(
            f"The model {model!r} serves {', '.join(surfaces)}, which this gateway has no "
            f"door for yet, and not {wanted}. It is not listed on GET /v1/models until it has."
        ),
        error_type="invalid_request_error",
        param="model",
    )


#: The door each surface is served at, so a refusal names the right one.
_DOORS = {
    "chat": "/v1/chat/completions",
    "embeddings": "/v1/embeddings",
    "decisions": "/v1/systemone",
    "speech": "/v1/audio/speech",
    "transcription": "/v1/audio/transcriptions",
    "translation": "/v1/audio/translations",
    "image": "/v1/images/generations",
    "video": "/v1/videos",
    "moderation": "/v1/moderations",
    "completion": "/v1/completions",
    "rerank": "/v1/rerank",
}


def _wrong_surface(model: str, surfaces: Sequence[str], *, wanted: str, instead: str) -> _Failure:
    """400 when a model was sent to a surface it does not serve.

    Named rather than generic, because the alternative is what happened
    before this existed: the request went down to the backend and came
    back as `"nomic-embed-text" does not support chat` or, worse, an
    embedding-shaped nothing. The caller could not tell whether they had
    picked the wrong model or hit a broken install.

    **The doors named are the model's own** (P3b): each caller used to
    pass one door, the right one while there were two surfaces, and with
    five a speech model at the chat door was sent to `/v1/embeddings`.
    `instead` is kept for a surface with no door here.
    """
    doors = [_DOORS[s] for s in surfaces if s in _DOORS and s != wanted]
    return _Failure(
        code=400,
        message=(
            f"The model {model!r} serves {', '.join(surfaces)} and not {wanted}. "
            f"Send this request to {' or '.join(doors) or instead} instead. "
            "GET /v1/models reports x_eugene_plexus.surfaces per model."
        ),
        error_type="invalid_request_error",
        param="model",
    )


def _wrong_first_target(resolution: Resolution, wanted: str) -> _Failure | None:
    """Single-model doors never cascade to another model in an alias."""
    if not resolution.configured or not resolution.tiers:
        return None
    first = resolution.tiers[0]
    surfaces = sorted(
        {s for b in first.backends if b.public_id == first.target for s in b.surfaces}
    )
    if not surfaces or wanted in surfaces:
        # No report means unavailable, not proof that this model cannot serve
        # the surface. Keep the existing retryable 503 in that case.
        return None
    return _Failure(
        code=400,
        message=(
            f"The alias {resolution.model!r} uses its first target {first.target!r} "
            f"for {wanted}, but that model serves {', '.join(surfaces)} and not {wanted}. "
            "Choose a model or first target that serves this request."
        ),
        error_type="invalid_request_error",
        param="model",
    )


def _swap_wait_seconds(request: Request) -> float:
    store = _store(request)
    value = store.get("swapWaitSeconds") if store is not None else None
    return float(value) if isinstance(value, int | float) and value > 0 else 120.0


def _effective_swap_wait_seconds(request: Request) -> float:
    """Resolve `_swap_wait_seconds` via the `routes.inference` facade when
    monkeypatched there by callers/tests, falling back to this module."""
    facade = sys.modules.get("eugene_plexus_gateway.routes.inference")
    fn = getattr(facade, "_swap_wait_seconds", _swap_wait_seconds)
    return float(fn(request))


async def _await_starting(
    request: Request, table: RoutingTable, facts: Any
) -> tuple[str | None, int]:
    """Wait in line for a runtime that is coming up, up to `swapWaitSeconds`: one
    poll of the routing table each second, shared by every request that meets it
    (`fair_queue.FairQueue.starting`). In line, so both bounds count it and a stop
    refuses it `shutting_down` (row 11 review, blocker 4). Answers the runtime's
    last status and the wait."""
    began = time.perf_counter()

    async def poll() -> str | None:
        await table.refresh_if_stale(1.0)
        now = next((r for r in table.runtimes() if r.key == facts.key), None)
        if now is None:
            return None
        # Row 13: draining to restart on a new build is coming up, as is the
        # stop between the drain and the start.
        if now.restarting or (now.status == "stopped" and facts.restarting):
            return "starting"
        return now.status

    seat = fair_queue.Seat(runtime=facts.key, model=facts.alias or facts.name, node=facts.node)
    context = admission.current.get()
    entry = (
        context.entry(seats=[seat], model=facts.alias or facts.name)
        if context is not None
        else fair_queue.Entry(seats=[seat], model=facts.alias or facts.name)
    )
    try:
        status = await fair_queue.of(table).wait_for_start(
            entry, facts.key, poll, _effective_swap_wait_seconds(request)
        )
    except fair_queue.Refused as exc:
        raise admission.refused(exc.refusal) from None
    return status, int((time.perf_counter() - began) * 1000)


def _still_starting(request: Request, facts: Any) -> _Failure:
    """503: the runtime is still starting after `swapWaitSeconds`."""
    refusal = fair_queue.still_starting(
        fair_queue.runtime_words(facts.alias or facts.name, facts.node),
        _effective_swap_wait_seconds(request),
    )
    admission.refused(refusal)  # kept on the request, for its row
    return _Failure(
        code=refusal.status,
        message=refusal.words,
        error_type="service_unavailable",
        retry_after=str(refusal.retry),
        refusal=refusal.code,
    )


def _paused_detail(resolution: Resolution) -> str | None:
    """When every stopped runtime serving this model reports `stopReason:
    paused`, name the pause and how to resume it (gateway#21)."""
    stopped = [
        b.runtime
        for b in resolution.backends()
        if b.runtime is not None and b.runtime.status == "stopped"
    ]
    if not stopped or not all(r.stop_reason == "paused" for r in stopped):
        return None
    nodes = sorted({r.node or "this machine" for r in stopped})
    return f"Models on {', '.join(nodes)} are paused. Resume them in Eugene's console."


def _not_ready(resolution: Resolution, wake: WakeResult | None) -> _Failure:
    """503: something serves this model and none of it can take a request
    right now. Retryable, so deliberately not a 502."""
    states = sorted(
        {
            f"{b.runtime.name}={b.runtime.status}"
            for b in resolution.backends()
            if b.runtime is not None and b.runtime.status
        }
    )
    paused = _paused_detail(resolution) if wake is None or wake.runtime is None else None
    detail = (
        paused
        if paused is not None
        else (wake.message if wake is not None else "; ".join(states) or "no backend is ready")
    )
    return _Failure(
        code=503,
        message=(
            f"No backend serving {resolution.model!r} is ready: {admission.as_sentence(detail)} "
            f"Runtimes: {', '.join(states) if states else 'none reported'}."
        ),
        error_type="service_unavailable",
    )


def _serve_failure(
    e: Exception, body: ChatCompletionRequest, store: ConfigStore | None
) -> _Failure:
    """One backend failure, classified once for both front doors.

    R2.5's distinction is the load-bearing one and it is preserved here
    rather than restated: a **deadline that fired** is 504 and is not a
    cascade, because the engine is almost certainly still computing this
    prompt and the next replica would take the same time on the same
    input. A connect timeout is a dead host and cascades like any other
    transport error, which is why it never reaches this function as a
    `TimeoutException`.
    """
    if isinstance(e, ClientGone):
        return _Failure(
            code=499,
            message="The client disconnected; the backend call was cancelled.",
            error_type="client_disconnected",
        )
    if isinstance(e, DriverError):
        return _driver_failure(e)
    if isinstance(e, httpx.TimeoutException):
        return _Failure(
            code=504,
            message=(
                f"No backend serving {body.model!r} answered within the gateway's "
                f"requestTimeoutSeconds ({_timeout_seconds(store):g}s). The backend was "
                f"most likely still working rather than broken -- a large model on CPU, "
                f"or a partial offload, can take minutes. Raise that setting under "
                f"Config -> Gateway -> Routing. ({type(e).__name__})"
            ),
            error_type="timeout",
        )
    return _Failure(
        code=502,
        message=(
            f"A backend serving {body.model!r} failed ({type(e).__name__}). "
            "Work may have occurred; an uncertain outcome is not replayed automatically. "
            f"The engine may have stopped — check GET /v1/runtimes on the agent."
        ),
        error_type="upstream_error",
    )


# A prompt whose reported token count falls below one token per this
# many characters did not arrive intact. **Chosen to be far below any
# real tokenizer**, because the cost of the two errors is not
# symmetrical: a false positive accuses a healthy backend, while the
# condition itself is so gross when it happens that no tight bound is
# needed to see it. Measured on this hardware: 66,389 characters came
# back as 86 prompt tokens -- one token per 772 characters. English
# prose runs about 4, and the most token-efficient real input anyone
# sends (long runs of whitespace) does not reach 20.
#
# Note this is NOT the inverse of an estimator. `chars/4` was measured
# to underestimate a real prompt by 19.4% (16,568 against 20,560), which
# makes it unsafe for deciding whether something will *fit*. Deciding
# whether something *arrived* is a different question with a much wider
# margin, and it is the only one asked here.
_TRUNCATION_CHARS_PER_TOKEN = 20

# Below this the ratio stops meaning anything: no context window in use
# anywhere is small enough for a prompt this size to be truncated, and
# short inputs are where token density varies most.
_TRUNCATION_MIN_CHARS = 1000

# The second test, where the window that applied is known (2026-10-03): the
# backend reported a prompt filling at least this share of its window while
# the characters sent, at four to a token, exceed the whole window. The
# ratio alone cannot see a cut that keeps a near-full window -- Ollama's
# default is a 4,096-token window on a card under 23 GiB, and it keeps the
# newest turns and drops the middle, so a prompt cut to 4k went unflagged
# below about 82,000 characters (upstream drift audit). Four to a token
# overestimates a real tokenizer's count (`chars/4` measured 19.4% low), so
# a prompt that genuinely fits is not accused; near-full is what a cut
# looks like, since the backend keeps as much as fits.
_TRUNCATION_NEAR_FULL = 0.9

_TRUNCATION_ESTIMATE_CHARS_PER_TOKEN = 4


def _prompt_chars(body: ChatCompletionRequest) -> int:
    """How much text we handed the backend.

    Counts message content only. Tool definitions and the chat template
    add tokens we do not count here, which makes this an **under**count
    of what was really sent -- and therefore biases the detector toward
    silence rather than toward false accusation, which is the direction
    to be wrong in.
    """
    total = 0
    for message in body.messages or []:
        content = getattr(message, "content", None)
        if isinstance(content, str):
            total += len(content)
    return total


def _prompt_truncated(
    body: ChatCompletionRequest, usage: Any, window: int | None = None
) -> bool | None:
    """Did the backend silently drop input?

    The failure this catches: a server that fits an over-long prompt into
    its window by discarding the middle of the conversation and answering
    anyway, with a 200 and no flag of its own. Ollama does this --
    verified with canaries, where the system message and the last turn
    survived and the first and middle did not. A coding harness sends
    file contents and gets a confident answer about code the model never
    received, which is indistinguishable from the model being wrong.

    `None` means not evaluated, and is a different claim from `False`:
    a backend that reports no usage cannot be checked at all, and a
    prompt below the floor is too small for the ratio to mean anything.

    Detected after the fact on purpose. Predicting it would need a
    tokenizer we do not have for the backends that do it -- Ollama
    exposes none -- while this needs nothing but the number the backend
    already returns.

    Two tests, either of which is a truncation: the ratio, and -- when
    `window`, the window that applied, is known -- a near-full window
    holding a prompt whose characters it could not (see
    `_TRUNCATION_NEAR_FULL`).
    """
    reported = getattr(usage, "promptTokens", None)
    if not isinstance(reported, int) or reported <= 0:
        return None
    chars = _prompt_chars(body)
    if chars < _TRUNCATION_MIN_CHARS:
        return None
    return reported * _TRUNCATION_CHARS_PER_TOKEN < chars or _cut_to_window(reported, chars, window)


def _cut_to_window(reported: int, chars: int, window: int | None) -> bool:
    return (
        isinstance(window, int)
        and window > 0
        and reported >= _TRUNCATION_NEAR_FULL * window
        and chars / _TRUNCATION_ESTIMATE_CHARS_PER_TOKEN > window
    )


def _served_window(client: Any, table: RoutingTable | None, model: str) -> int | None:
    """The context window of the backend that answered (see `_routing_info`)."""
    if table is None:
        return None
    served_by = getattr(client, "served_by", None) or getattr(client, "name", model)
    return table.context_length_for(model, served_by, getattr(client, "served_by_node", None))


def _warn_if_truncated(
    truncated: bool | None,
    body: ChatCompletionRequest,
    usage: Any,
    driver: str | None,
    window: int | None = None,
) -> None:
    """Say it in the log too, because the flag rides a field most clients
    drop. An operator chasing "the model keeps ignoring my files" needs
    this line to exist somewhere they will look."""
    if not truncated:
        return
    reported = getattr(usage, "promptTokens", None)
    chars = _prompt_chars(body)
    if isinstance(reported, int) and reported * _TRUNCATION_CHARS_PER_TOKEN >= chars:
        # The window test fired, not the ratio: what survived is a full
        # window, not a scrap, so "most of the prompt" would overstate it.
        log.warning(
            "backend %r reported %s prompt tokens for %d characters of input, a full %s-token "
            "window: it kept what fit, dropped the rest, and answered anyway. The answer is "
            "about what survived. Raise the backend's context window, or send less.",
            driver,
            reported,
            chars,
            window,
        )
        return
    log.warning(
        "backend %r reported consuming only %s prompt tokens for %d characters of input: "
        "it discarded most of the prompt and answered anyway. The answer is about what "
        "survived. Raise the backend's context window, or send less.",
        driver,
        reported,
        chars,
    )


def _routing_info(
    client: DriverClient,
    table: RoutingTable,
    model: str,
    started: float,
    *,
    waited_ms: int = 0,
    swapped_in: bool = False,
    prompt_truncated: bool | None = None,
    output_cap: OutputCap | None = None,
    reported_model: str | None = None,
) -> CompletionRoutingInfo:
    """Which backend actually served this, and whether failover fired.

    Not part of OpenAI's schema; clients ignore unknown fields. It exists
    because the failure mode of a routing layer is opacity — with several
    backends behind one name, an operator seeing a slow or odd response
    needs to know which one answered without going to the logs.
    `attempts > 1` is the visible evidence the cascade ran; `tier > 1`
    says a later target answered; `swapped_in` is the visible cost of
    idle unload, next to the request that paid it.
    """
    # `served_by` is the backend that actually answered, which after a
    # cascade is not the primary. Both client kinds expose it.
    served_by = getattr(client, "served_by", None) or getattr(client, "name", model)
    # Which machine's driver answered. Two machines running one model
    # give two drivers with one name, so a lookup by name alone answered
    # about whichever sorted first (R1.6, review §6.1 #8).
    served_node = getattr(client, "served_by_node", None)
    attempts = getattr(client, "attempts", 1)
    tier = getattr(client, "tier", 1)
    served_backend = next(
        (
            b
            for b in table.backends_for(model)
            if b.name == served_by and (served_node is None or b.node == served_node)
        ),
        None,
    )
    runtime = served_backend.runtime if served_backend is not None else None
    return CompletionRoutingInfo(
        driver=served_by,
        # The serving driver's node is the root registry's machine name.
        # Cloud and CLI drivers have a node too, but no supervised runtime.
        runtime=runtime.name if runtime is not None else None,
        node=served_backend.node if served_backend is not None and runtime is not None else None,
        # The two contracts generate their own BackendKind; cross via its value.
        backend=BackendKind(served_backend.info.backend.value) if served_backend else None,
        latency_ms=int((time.perf_counter() - started) * 1000),
        attempts=attempts if isinstance(attempts, int) and attempts >= 1 else 1,
        tier=tier if isinstance(tier, int) and tier >= 1 else 1,
        swapped_in=swapped_in,
        waited_ms=waited_ms,
        # The window that applied to *this* request, which is not the
        # smallest across every backend serving the name -- that is what
        # `GET /v1/models` reports, and it is the right number there and
        # the wrong one here.
        context_length=table.context_length_for(model, served_by, served_node),
        prompt_truncated=prompt_truncated,
        web_searches=_searches_run(client),
        search_suggestions=_search_suggestions(client),
        output_cap=output_cap,
        reported_model=reported_model,
    )


def _search_suggestions(client: Any) -> list[str] | None:
    """The Search Suggestions HTML of each search this install ran, in run
    order, verbatim (GS4); None when no search had any. Handed to the caller
    and nowhere else: not the model, not the metrics row, not a log."""
    if not isinstance(client, server_tools.SearchingClient):
        return None
    found = [
        e.search_suggestions
        for e in client.executions
        if e.outcome == "ok" and e.search_suggestions
    ]
    return found or None


def _searches_run(client: Any) -> int | None:
    """How many searches this install ran for the request (P8), or None."""
    if not isinstance(client, server_tools.SearchingClient):
        return None
    ran = sum(1 for e in client.executions if e.outcome != "over_limit")
    return ran or None


def _driver_failure(e: DriverError) -> _Failure:
    from ...driver_client import retry_disposition

    failure = _driver_failure_status(e)
    # The driver's own detail already says it when the outcome is unknown;
    # saying it twice in one message was measured live (2026-09-28).
    if retry_disposition(e) == "indeterminate" and "Outcome unknown" not in failure.message:
        failure = replace(
            failure,
            message=failure.message
            + " Outcome unknown: work may have occurred; no automatic replay.",
        )
    delay = e.problem.retryAfterSeconds if e.problem is not None else None
    if delay is not None and math.isfinite(delay):
        failure = replace(failure, retry_after=str(math.ceil(delay)))
    return failure


def _driver_failure_status(e: DriverError) -> _Failure:
    """Map a driver failure onto the status the client should act on.

    The split matters operationally. A 4xx from the backend is a request
    or config bug that the next backend would hit identically, so it does
    not cascade and comes back as a 400. A 503 means something serves
    this model but isn't ready — usually an engine still loading — and is
    worth retrying, which is why it is not folded into the 502 that means
    "the cascade ran and every backend lost".
    """
    if isinstance(e, RepetitionStopped):
        return _Failure(code=422, message=str(e), error_type="repetition_detected")
    upstream = e.status_code
    detail = e.problem.detail if e.problem is not None and e.problem.detail else str(e)
    sentence = admission.as_sentence(detail)

    if e.problem is not None and str(e.problem.type or "").endswith("#backend-credential-refused"):
        # **The hop past the driver, since 2026-09-28.** The provider
        # behind this driver refused the driver's OWN key -- a 401, a 402
        # with no credit, a 403 that is not about the content. Measured
        # live against OpenRouter, it arrived as the caller's 400. Same
        # answer as a driver refusing the gateway's credential below, for
        # the same reason: the request was fine and the install is not.
        # The driver does not know its own name, so the name and URL are
        # added here; its detail already says what failed and what to do.
        return _Failure(
            code=502,
            message=(
                f"The driver {e.driver_name!r} at {e.driver_url} could not use its provider: "
                f"{sentence} That driver's key is under Config -> {e.driver_name}."
            ),
            error_type="upstream_auth_error",
        )
    if upstream == 504:
        # The driver's own deadline fired. Not folded into the 502,
        # because 502 is what the cascade says when every backend was
        # tried and lost -- and this one was deliberately NOT retried
        # elsewhere (R2.5): the next replica would take the same time
        # to compute the same prompt. The caller is told what to turn.
        return _Failure(
            code=504,
            message=(
                f"A backend was still working when the deadline passed: {sentence} "
                f"It was not retried on another backend, because another backend would "
                f"take the same time on the same prompt. Raise requestTimeoutSeconds on "
                f"the gateway (Config -> Gateway -> Routing) if this model needs longer."
            ),
            error_type="timeout",
        )
    if capacity_refused(e):
        # CB3: every replica tried was full of other requests' prompts.
        # Load, so the client is told to retry -- and never that the
        # context is full (Codex stops on `context_length_exceeded`) or
        # that an engine is loading (measured: both, on the 8B shape).
        return _Failure(
            code=503,
            message=(
                f"Every replica of this model that was tried had no room for this request "
                f"now: {sentence} Retry the request. If this happens often, give the model "
                f"more context or another replica."
            ),
            error_type=responses.OVERLOADED,
        )
    if upstream == 503:
        # One full stop after the driver's detail, whichever way it ended: its own words
        # often end in one (a problem's detail, and the "Outcome unknown ... occurred."
        # that `DriverError` adds), and a second made "occurred.. If an engine".
        return _Failure(
            code=503,
            message=(
                f"A backend serving this model is not ready yet: {admission.as_sentence(detail)} "
                f"If an engine is still loading its weights this will clear on its own."
            ),
            error_type="service_unavailable",
        )
    if upstream in (401, 403):
        # **Not the caller's 400, since 2026-09-19.** Everything else in
        # the 4xx range here means the BACKEND refused the request --
        # a prompt longer than the context window, overwhelmingly --
        # which is the caller's to fix. These two mean the DRIVER
        # refused us: the gateway's own `service:gateway` token was
        # rejected, which is what a rotated signing key on one node
        # looks like from here. The request was correct and the install
        # is not, so reporting it as `invalid_request_error` sent a
        # harness to re-read a prompt that never had a problem, and
        # gave the operator no hint that a credential was involved.
        #
        # 502 and not 401: a 401 from this door is about the CALLER's
        # bearer, and there is exactly one thing worse than blaming the
        # caller's prompt, which is blaming their key. R4 measured what
        # a 401 costs on the other door -- an unbounded silent retry
        # loop -- and that is reason enough not to reuse the status for
        # something the caller cannot act on either.
        return _Failure(
            code=502,
            message=(
                f"The driver {e.driver_name!r} at {e.driver_url} refused the gateway's "
                f"credential (HTTP {upstream}): {sentence} Nothing is wrong with this "
                f"request. {credential_refused_next_step([f'driver {e.driver_name!r}'])}"
            ),
            error_type="upstream_auth_error",
        )
    if 400 <= upstream < 500:
        overflow = responses.is_context_overflow(detail)
        prompt_tokens, context_tokens = (
            responses.overflow_numbers(detail) if overflow else (None, None)
        )
        return _Failure(
            code=400,
            message=f"The backend rejected the request: {detail}",
            error_type="invalid_request_error",
            context_overflow=overflow,
            prompt_tokens=prompt_tokens,
            context_tokens=context_tokens,
            error_code="context_length_exceeded" if overflow else None,
        )
    return _Failure(
        code=502,
        message=f"Every backend serving this model failed. Last error: {detail}",
        error_type="upstream_error",
    )
