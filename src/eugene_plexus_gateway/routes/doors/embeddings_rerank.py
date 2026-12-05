"""Embeddings, Moderations, Rerank, and SystemOne API doors."""

from __future__ import annotations

import base64
import struct
import time
import uuid
from dataclasses import replace
from typing import Any

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse

from ... import admission, anthropic, decisions, moderation_door, rerank_door
from ..._generated.driver_models import DecisionQuestion as DriverDecisionQuestion
from ..._generated.driver_models import DecisionRequest as DriverDecisionRequest
from ..._generated.driver_models import Document as DriverRerankDocument
from ..._generated.driver_models import (
    EmbedRequest,
    ModerateRequest,
    RerankPassagesRequest,
    RerankPassagesResponse,
)
from ..._generated.driver_models import Text as DriverModerationText
from ..._generated.driver_models import Usage as DriverUsage
from ..._generated.models import (
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingUsage,
    Object,
    Object1,
    SystemOneAnswer,
    SystemOneRequest,
    SystemOneResponse,
    SystemOneUsage,
)
from ...disconnect import ClientGone, serve_while_connected
from ...driver_client import DriverError, TieredClient
from ...images import max_images
from ...routing import RoutingTable, collect_attempts
from ._shared import (
    _auth,
    _driver_failure,
    _error,
    _Failure,
    _metrics,
    _no_door_yet,
    _no_such_model,
    _not_ready,
    _record,
    _Recording,
    _routing,
    _routing_info,
    _store,
    _timeout_seconds,
    _wrong_first_target,
    _wrong_surface,
)

router = APIRouter(tags=["inference"])


def _encode_embedding(vector: list[float], encoding_format: str | None) -> list[float] | str:
    """Floats, or the base64 the OpenAI SDKs ask for by default.

    **Done here rather than passed to the backend**, because backends
    differ on whether they implement `encoding_format` and a caller
    should not be able to tell which one answered. Little-endian
    `float32` then base64 -- verified byte-for-byte against a real
    backend's own base64 output rather than inferred from OpenAI's
    documentation, so an SDK that decodes it gets the same numbers it
    would get from OpenAI.
    """
    if encoding_format != "base64":
        return vector
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")


# --------------------------------------------------------------------------- #
# /v1/embeddings
# --------------------------------------------------------------------------- #

#: What an embeddings request may carry that this door accepts and does not
#: act on (MR0), in the order they are named. The driver's `EmbedRequest` has
#: no field for either, so neither reaches a backend, and this layer does not
#: emulate `dimensions`: a truncated vector is a wrong answer that looks like
#: a right one. Each one the caller sent is named on
#: `x-eugene-plexus-ignored-settings`, as the other doors name theirs. Until
#: MR0 the contract said `dimensions` was "passed through" and both were
#: dropped without a word. When a driver can honour one, it leaves this list.
_EMBEDDING_IGNORED = ("dimensions", "user")


def _ignored_embedding_settings(body: EmbeddingRequest) -> list[str]:
    """The settings this request carries that the answer does not honour.

    A JSON `null` is "not sent", as on the Anthropic door: only a value is named.
    """
    return [name for name in _EMBEDDING_IGNORED if getattr(body, name, None) is not None]


@router.post("/v1/embeddings", dependencies=_auth)
async def create_embedding(request: Request, body: EmbeddingRequest, response: Response) -> Any:
    """Text in, vectors out.

    **The one place in this gateway where a slot does not cascade.**
    `pick_embedding` hands back a client over replicas of one model (the
    slot's first) and nothing else, so a `modelSlots` fallback to a different
    target cannot run here. Vectors from two models occupy different
    spaces; substituting one for the other writes noise into the
    caller's vector store with a 200 and no marker, and the damage
    outlives the request. Same trade as M10's commit point: give up a
    retry rather than return a wrong answer that looks right.

    `dimensions` reaches the driver, and Gemini applies it natively (row 58).
    The driver's ignored-settings header survives replica failover. `user`
    remains ignored and named; no layer truncates or pads vectors.
    """
    # The generated model discards extra fields. Inspect the original object
    # so an unsupported hint cannot silently change the caller's meaning.
    raw = await request.json()
    unknown = sorted(set(raw) - EmbeddingRequest.model_fields.keys())
    if unknown:
        return _error(
            code=400,
            message=f"Unknown embeddings field(s): {', '.join(unknown)}.",
            error_type="invalid_request_error",
            param=unknown[0],
        )
    await admission.authorize(request, body.model)
    table = _routing(request)
    if table is None:
        return _error(
            code=503,
            message="The gateway is starting up or in safe mode; no routing table exists yet.",
            error_type="service_unavailable",
        )

    resolution = await admission.permitted(table.resolve(body.model))
    if not resolution.has_backends():
        return _no_such_model(body.model, table).as_openai()

    if mismatch := _wrong_first_target(resolution, "embeddings"):
        return mismatch.as_openai()
    surfaces = resolution.surfaces()
    if surfaces and "embeddings" not in surfaces:
        return _wrong_surface(
            body.model, surfaces, wanted="embeddings", instead="/v1/chat/completions"
        ).as_openai()
    if not surfaces and (reported := resolution.reported_surfaces()):
        return _no_door_yet(body.model, reported, wanted="embeddings").as_openai()

    # `oneOf: [string, array]` generates `str | Input`, where `Input` is
    # a RootModel wrapping the list -- so the array case needs `.root`
    # rather than iterating the model, which yields its fields.
    #
    # **No validation here, deliberately.** A hand-written check for
    # "non-empty list of strings" was written, then measured to be
    # unreachable: the schema types `input` as string-or-array-of-string
    # with `minItems: 1`, so a token array and an empty batch are both
    # rejected as 422 before this function runs. Keeping the check would
    # have meant shipping a branch that cannot fire, with a test
    # asserting that it does -- which is this project's most familiar
    # mistake, one layer in.
    inputs: list[str] = (
        [body.input] if isinstance(body.input, str) else list(getattr(body.input, "root", []))
    )

    client = table.pick_embedding(resolution)
    if client is None and await table.refresh_if_stale():
        resolution = await admission.permitted(table.resolve(body.model))
        client = table.pick_embedding(resolution)
    if client is None:
        # Deliberately NOT a wake. Idle-unload and start-on-demand are
        # chat-path lifecycle; an embeddings request that woke a runtime
        # would be the first thing in this gateway to do so, and doing
        # it silently here rather than designing it is how surfaces
        # drift apart.
        return _not_ready(resolution, None).as_openai()

    if isinstance(client, TieredClient):
        client.authorize_attempt = admission.before_attempt
    started = time.perf_counter()
    try:
        result = await serve_while_connected(
            request,
            client.embed(
                EmbedRequest(
                    input=inputs,
                    dimensions=body.dimensions,
                    localOnly=admission.local_only(),
                    requestId=str(admission.request_id()) if admission.request_id() else None,
                )
            ),
            what="an embeddings request",
        )
    except ClientGone:
        return _error(
            code=499,
            message="The client disconnected; the backend call was cancelled.",
            error_type="client_disconnected",
        )
    except DriverError as e:
        return _driver_failure(e).as_openai()
    except httpx.TimeoutException as e:
        return _error(
            code=504,
            message=(
                f"No backend serving {body.model!r} answered within the gateway's "
                f"requestTimeoutSeconds ({_timeout_seconds(_store(request)):g}s). It was not "
                f"retried on a replica, because a replica would take the same time on the "
                f"same input. ({type(e).__name__})"
            ),
            error_type="timeout",
        )
    except httpx.HTTPError as e:
        return _error(
            code=502,
            message=(
                f"A backend serving {body.model!r} failed ({type(e).__name__}). "
                "Work may have occurred; an uncertain outcome is not replayed automatically. "
                f"The cascade never reached a different model -- see the contract."
            ),
            error_type="upstream_error",
        )

    # The generated default is the literal string "float", not the enum
    # member -- datamodel-code-generator emits the schema default
    # verbatim -- so an unset field has no `.value`.
    context = admission.current.get()
    if context is not None:
        context.embedding_result = result
    # On a served answer only: a refusal or a failure served nothing the
    # caller could have been misled about.
    ignored = _ignored_embedding_settings(body)
    if result.backend == "gemini_api" and "dimensions" in ignored:
        ignored.remove("dimensions")
    observed = getattr(result, "ignored_settings", None)
    if observed is not None:
        ignored = [name for name in ignored if name != "dimensions"]
        ignored.extend(name for name in observed if name not in ignored)
    if ignored:
        response.headers["x-eugene-plexus-ignored-settings"] = ", ".join(ignored)
    fmt = getattr(body.encoding_format, "value", body.encoding_format) or "float"
    usage = None
    if result.usage is not None:
        usage = EmbeddingUsage(
            prompt_tokens=result.usage.promptTokens,
            total_tokens=result.usage.totalTokens,
        )
    return EmbeddingResponse(
        object=Object.list,
        data=[
            EmbeddingData(object=Object1.embedding, index=i, embedding=_encode_embedding(v, fmt))
            for i, v in enumerate(result.embeddings)
        ],
        model=result.modelId or body.model,
        usage=usage,
        x_eugene_plexus=_routing_info(client, table, body.model, started),
    )


# --------------------------------------------------------------------------- #
# /v1/moderations
# --------------------------------------------------------------------------- #


async def _models_serving(request: Request, table: RoutingTable, surface: str) -> list[str]:
    """Every model with this surface that this key may use: what a request
    that left `model` out is choosing among (moderation, P6-1; rerank, MR6).

    One function for both, so the two doors cannot disagree about which models
    count. The key's allowlist and local-only policy narrow the list exactly as
    they narrow `GET /v1/models`, which is where this reads it from."""
    await admission.authorize(request)
    context = admission.current.get()
    return [
        m.id
        for m in table.as_model_list(
            context.allowed_models if context else None, local_only=admission.local_only()
        )
        # A slot alias is not another model: `verdicts -> [omni]` would
        # otherwise make every install with a moderation slot "several".
        if table.serves(m.id)
        and m.x_eugene_plexus is not None
        and surface in [getattr(s, "value", s) for s in m.x_eugene_plexus.surfaces or []]
    ]


async def _moderation_model(request: Request, table: RoutingTable) -> str | _Failure:
    """The model a request that left `model` out is for (P6-1): the one
    model with the moderation surface this key may use, or a 400 naming
    the choices. The OpenAI SDK leaves it out, and OpenAI then uses
    `omni-moderation-latest`; here that is whichever one the install has."""
    choices = await _models_serving(request, table, "moderation")
    if len(choices) == 1:
        return choices[0]
    return _Failure(
        code=400,
        message=(
            "model: required here, since this install has no moderation model you may use."
            if not choices
            else "model: required here, since this install has several moderation models: "
            + ", ".join(choices)
            + "."
        ),
        error_type="invalid_request_error",
        param="model",
    )


@router.post("/v1/moderations", dependencies=_auth)
async def create_moderation(request: Request) -> Any:
    """Text or an image in, a verdict out (P6, 2026-09-28), OpenAI's shape.

    **Same model only** (P6-2): `pick_moderation` hands back replicas of the
    slot's first model and nothing else, as embeddings do: a verdict is its
    model's own categories and thresholds, so a different model's is a
    different policy.
    """
    try:
        raw = await request.json()
    except ValueError:
        return _error(
            code=400,
            message="body: must be JSON.",
            error_type="invalid_request_error",
            param="body",
        )
    try:
        ask = moderation_door.parse(raw, max_images=max_images(_store(request)))
    except moderation_door.Refusal as exc:
        return _error(
            code=400, message=exc.message, error_type="invalid_request_error", param=exc.field
        )
    table = _routing(request)
    if table is None:
        return _error(
            code=503,
            message="The gateway is starting up or in safe mode; no routing table exists yet.",
            error_type="service_unavailable",
        )
    if ask.model is None:
        chosen = await _moderation_model(request, table)
        if isinstance(chosen, _Failure):
            return chosen.as_openai()
        ask = replace(ask, model=chosen)
    model = ask.model or ""
    await admission.authorize(request, model)
    resolution = await admission.permitted(table.resolve(model))
    if not resolution.has_backends():
        return _no_such_model(model, table).as_openai()
    if mismatch := _wrong_first_target(resolution, "moderation"):
        return mismatch.as_openai()
    surfaces = resolution.surfaces()
    if surfaces and "moderation" not in surfaces:
        return _wrong_surface(
            model, surfaces, wanted="moderation", instead="/v1/chat/completions"
        ).as_openai()
    if not surfaces and (reported := resolution.reported_surfaces()):
        return _no_door_yet(model, reported, wanted="moderation").as_openai()
    client = table.pick_moderation(resolution)
    if client is None and await table.refresh_if_stale():
        resolution = await admission.permitted(table.resolve(model))
        client = table.pick_moderation(resolution)
    if client is None:
        # No wake, as for embeddings and speech.
        return _not_ready(resolution, None).as_openai()
    if isinstance(client, TieredClient):
        client.authorize_attempt = admission.before_attempt

    rec = _Recording(metrics=_metrics(request), started=time.perf_counter())
    with collect_attempts() as tries:

        def record(served: bool = False) -> None:
            _record(
                rec,
                ask,
                tries,
                served_model=getattr(client, "served_model", None) if served else None,
                tier=getattr(client, "tier", 1) if served else None,
                door="moderation",
            )

        try:
            result = await serve_while_connected(
                request,
                client.moderate(
                    ModerateRequest(
                        texts=[DriverModerationText(t) for t in ask.texts] if ask.texts else None,
                        parts=ask.parts,
                        localOnly=admission.local_only(),
                        requestId=admission.request_id(),
                    )
                ),
                what="a moderation",
            )
        except ClientGone:
            record()
            return _error(
                code=499,
                message="The client disconnected; the backend call was cancelled.",
                error_type="client_disconnected",
            )
        except DriverError as e:
            record()
            return _driver_failure(e).as_openai()
        except httpx.TimeoutException as e:
            record()
            return _error(
                code=504,
                message=(
                    f"No backend serving {model!r} moderated within the gateway's "
                    f"requestTimeoutSeconds ({_timeout_seconds(_store(request)):g}s). "
                    f"({type(e).__name__})"
                ),
                error_type="timeout",
            )
        except httpx.HTTPError as e:
            record()
            return _error(
                code=502,
                message=f"A backend serving {model!r} failed ({type(e).__name__}).",
                error_type="upstream_error",
            )
        record(served=True)
    return JSONResponse(
        content={
            "id": result.id or f"modr-{uuid.uuid4().hex[:24]}",
            "model": getattr(client, "served_model", None) or model,
            "results": result.results,
        }
    )


# --------------------------------------------------------------------------- #
# /v1/rerank
# --------------------------------------------------------------------------- #


async def _rerank_model(request: Request, table: RoutingTable) -> str | _Failure:
    """The model a request that left `model` out is for (MR6): the one model
    with the rerank surface this key may use, as TEI's clients expect (they
    send none, and a result sorter is something a person sets up once).

    None is a 404 that says no result sorter is served to this key; several is
    a 400 naming them, as moderation's is (P6-1)."""
    choices = await _models_serving(request, table, "rerank")
    if len(choices) == 1:
        return choices[0]
    if not choices:
        return _Failure(
            code=404,
            message=(
                "model: left out, and no result sorter (a model that serves rerank) is served "
                "to this key. Start or install one, or use a key that may use one: "
                "GET /v1/models reports x_eugene_plexus.surfaces per model."
            ),
            error_type="model_not_found",
            param="model",
        )
    return _Failure(
        code=400,
        message=(
            "model: required here, since this key may use several result sorters: "
            + ", ".join(choices)
            + "."
        ),
        error_type="invalid_request_error",
        param="model",
    )


def _ignored_header(ask: rerank_door.RerankAsk) -> dict[str, str]:
    """`x-eugene-plexus-ignored-settings`, naming what this request carried and
    the answer does not honour; absent when it carried none."""
    return {"x-eugene-plexus-ignored-settings": ", ".join(ask.ignored)} if ask.ignored else {}


@router.post("/v1/rerank", dependencies=_auth)
async def create_rerank(request: Request) -> Any:
    """Passages sorted by how well they answer a question (MR6, 2026-10-12):
    Jina's, Cohere's and TEI's bodies, one door.

    **Same model only**, as embeddings: `pick_rerank` hands back replicas of the
    slot's first model and nothing else. Two sorters' scores are not on one
    scale, so a `modelSlots` fallback to a different target is not run: a caller
    sorting by them would be mixing scales behind a 200.

    **The answer follows the request's shape.** `documents` is answered as
    `RerankResponse`; `texts`, TEI's, as the bare array TEI answers. What
    `llama-server` does not do is done here: it answers `return_documents` with
    no documents and refuses objects (measured on b10948 and b11552), so the
    driver is sent text and the passage is put back from the request.

    **An empty list is answered with no results and reaches no model**, once
    the model it names has resolved: an unknown model is still a 404, and a
    model that is not a sorter is still a 400.

    **Nothing here wakes a runtime**, as for embeddings: start-on-demand is
    chat-path lifecycle.
    """
    try:
        raw = await request.json()
    except ValueError:
        return _error(
            code=400,
            message="body: must be JSON.",
            error_type="invalid_request_error",
            param="body",
        )
    try:
        ask = rerank_door.parse(raw)
    except rerank_door.Refusal as exc:
        return _error(
            code=400, message=exc.message, error_type="invalid_request_error", param=exc.field
        )
    table = _routing(request)
    if table is None:
        return _error(
            code=503,
            message="The gateway is starting up or in safe mode; no routing table exists yet.",
            error_type="service_unavailable",
        )
    if ask.model is None:
        chosen = await _rerank_model(request, table)
        if isinstance(chosen, _Failure):
            return chosen.as_openai()
        ask = replace(ask, model=chosen)
    model = ask.model or ""
    await admission.authorize(request, model)
    resolution = await admission.permitted(table.resolve(model))
    if not resolution.has_backends():
        return _no_such_model(model, table).as_openai()
    if mismatch := _wrong_first_target(resolution, "rerank"):
        return mismatch.as_openai()
    surfaces = resolution.surfaces()
    if surfaces and "rerank" not in surfaces:
        return _wrong_surface(
            model, surfaces, wanted="rerank", instead="/v1/chat/completions"
        ).as_openai()
    if not surfaces and (reported := resolution.reported_surfaces()):
        return _no_door_yet(model, reported, wanted="rerank").as_openai()

    if not ask.passages:
        # Nothing to score, so nothing is sent and no row is made: the
        # middleware's fallback would record it as an error (no backend
        # served it), and a sort that took no time would pull this model's
        # latency down. The answer names the model that would have scored.
        if (context := admission.current.get()) is not None:
            context.recorded = True
        named = resolution.tiers[0].target if resolution.tiers else model
        return JSONResponse(
            content=[] if ask.shape == "texts" else rerank_door.envelope([], model=named),
            headers=_ignored_header(ask),
        )

    client = table.pick_rerank(resolution)
    if client is None and await table.refresh_if_stale():
        resolution = await admission.permitted(table.resolve(model))
        client = table.pick_rerank(resolution)
    if client is None:
        # No wake, as for embeddings.
        return _not_ready(resolution, None).as_openai()
    if isinstance(client, TieredClient):
        client.authorize_attempt = admission.before_attempt

    rec = _Recording(metrics=_metrics(request), started=time.perf_counter())
    with collect_attempts() as tries:

        def record(answered: RerankPassagesResponse | None = None) -> None:
            said = answered.usage if answered is not None else None
            # A sort reads tokens and writes none: the row says 0 completion
            # tokens, as the embeddings row does, so it is not counted as a
            # request whose usage is incomplete.
            usage = (
                DriverUsage(
                    promptTokens=said.promptTokens,
                    completionTokens=0,
                    totalTokens=said.totalTokens,
                )
                if said is not None
                else None
            )
            _record(
                rec,
                ask,
                tries,
                served_model=getattr(client, "served_model", None)
                if answered is not None
                else None,
                tier=getattr(client, "tier", 1) if answered is not None else None,
                usage=usage,
                backend_ms=answered.latencyMs if answered is not None else None,
                door="rerank",
            )

        try:
            result = await serve_while_connected(
                request,
                client.rerank(
                    RerankPassagesRequest(
                        query=ask.query,
                        documents=[DriverRerankDocument(p) for p in ask.passages],
                        # Never more than there are: "all of them" is what a
                        # larger number means, and no backend need be asked.
                        topN=None if ask.top_n is None else min(ask.top_n, len(ask.passages)),
                        localOnly=admission.local_only(),
                        requestId=str(admission.request_id()) if admission.request_id() else None,
                    )
                ),
                what="a rerank",
            )
        except ClientGone:
            record()
            return _error(
                code=499,
                message="The client disconnected; the backend call was cancelled.",
                error_type="client_disconnected",
            )
        except DriverError as e:
            record()
            return _driver_failure(e).as_openai()
        except httpx.TimeoutException as e:
            record()
            return _error(
                code=504,
                message=(
                    f"No backend serving {model!r} answered within the gateway's "
                    f"requestTimeoutSeconds ({_timeout_seconds(_store(request)):g}s). It was not "
                    f"retried on a replica, because a replica would take the same time on the "
                    f"same input. ({type(e).__name__})"
                ),
                error_type="timeout",
            )
        except httpx.HTTPError as e:
            record()
            return _error(
                code=502,
                message=(
                    f"A backend serving {model!r} failed ({type(e).__name__}). "
                    "The cascade never reached a different model: two sorters' scores are not "
                    "comparable."
                ),
                error_type="upstream_error",
            )
        record(result)

    scored = rerank_door.results(ask, result.results)
    routing = _routing_info(client, table, model, rec.started)
    headers = _ignored_header(ask)
    if ask.shape == "texts":
        # TEI's answer is a bare array, with nowhere to say what served it, so
        # that rides the headers, as it does on the doors whose body cannot
        # carry it (U4).
        return JSONResponse(
            content=scored, headers={**headers, **anthropic.envelope_headers(routing)}
        )
    return JSONResponse(
        content=rerank_door.envelope(
            scored,
            model=result.modelId or getattr(client, "served_model", None) or model,
            usage=rerank_door.usage_of(result.usage),
            routing=routing.model_dump(mode="json", exclude_none=True),
        ),
        headers=headers,
    )


# --------------------------------------------------------------------------- #
# /v1/systemone
# --------------------------------------------------------------------------- #


@router.post("/v1/systemone", dependencies=_auth)
async def create_decision(request: Request, body: SystemOneRequest) -> Any:
    """One state, named typed questions, structured answers — the pinned
    TypeSafe shape, verbatim, so a TypeSafe client changes its base URL
    and nothing else.

    Shares the embeddings route's structural rule (a single-model tier;
    a decision answered by a different model is a different decision)
    and adds two of its own. **Bounds run before any backend work**, on
    the RAW question objects, because pydantic sheds the unknown fields
    the protocol says to refuse. And **a departed caller frees
    nothing**: the backend cannot shed work (Kev holds one request at a
    time), so the call deliberately runs to completion without
    `serve_while_connected` — capacity stays occupied until the work the
    caller abandoned actually ends, which is what stops the next request
    from being over-admitted onto a busy single slot.
    """
    await admission.authorize(request, body.model)
    table = _routing(request)
    if table is None:
        return _error(
            code=503,
            message="The gateway is starting up or in safe mode; no routing table exists yet.",
            error_type="service_unavailable",
        )

    resolution = await admission.permitted(table.resolve(body.model))
    if not resolution.has_backends():
        return _no_such_model(body.model, table).as_openai()

    if mismatch := _wrong_first_target(resolution, "decisions"):
        return mismatch.as_openai()
    surfaces = resolution.surfaces()
    if surfaces and "decisions" not in surfaces:
        return _wrong_surface(
            body.model, surfaces, wanted="decisions", instead="/v1/chat/completions"
        ).as_openai()
    if not surfaces and (reported := resolution.reported_surfaces()):
        return _no_door_yet(body.model, reported, wanted="decisions").as_openai()

    raw = await request.json()
    store = _store(request)
    max_questions = 32
    if store is not None:
        try:
            max_questions = int(store.get("decisionMaxQuestions") or 32)
        except (TypeError, ValueError):
            max_questions = 32
    violations = decisions.protocol_violations(raw.get("questions"), max_questions=max_questions)
    if violations:
        # TypeSafe's own status for a malformed question, so a TypeSafe
        # client's error handling works unchanged.
        return _error(
            code=422,
            message="; ".join(violations),
            error_type="invalid_request_error",
            param="questions",
        )

    client = table.pick_decision(resolution)
    if client is None and await table.refresh_if_stale():
        resolution = await admission.permitted(table.resolve(body.model))
        client = table.pick_decision(resolution)
    if client is None:
        # Either nothing eligible, or everything eligible is at its
        # advertised concurrency ceiling. The second is a 503 with
        # retry semantics, never a queue: queued work on a single-slot
        # backend is invisible over-admission.
        if table.deciders(resolution):
            return _error(
                code=503,
                message=(
                    f"Every backend serving {body.model!r} is at its decision "
                    "concurrency ceiling right now. Retry shortly; requests are "
                    "deliberately not queued on a backend that cannot shed work."
                ),
                error_type="service_unavailable",
            )
        return _not_ready(resolution, None).as_openai()

    if isinstance(client, TieredClient):
        client.authorize_attempt = admission.before_attempt
    started = time.perf_counter()
    driver_request = DriverDecisionRequest(
        state=body.state,
        questions={
            name: DriverDecisionQuestion.model_validate(q.model_dump(exclude_none=True))
            for name, q in body.questions.items()
        },
        localOnly=admission.local_only(),
        requestId=str(admission.request_id()) if admission.request_id() else None,
    )
    # B2-MET: a decision is a request row like any other, on success and on
    # failure, so a failing decision backend is not an idle one.
    rec = _Recording(metrics=_metrics(request), started=started, strategy=table.placement())
    with collect_attempts() as tries:
        try:
            result = await client.decide(driver_request)
        except DriverError as e:
            _record(rec, body, tries, door="decisions")
            return _driver_failure(e).as_openai()
        except httpx.TimeoutException as e:
            _record(rec, body, tries, door="decisions")
            return _error(
                code=504,
                message=(
                    f"No backend serving {body.model!r} answered within the gateway's "
                    f"requestTimeoutSeconds ({_timeout_seconds(_store(request)):g}s). It was "
                    f"not retried on another backend: a timeout after possible execution "
                    f"never justifies silently sending the same decision to a different "
                    f"model, and the outcome is uncertain rather than failed. "
                    f"({type(e).__name__})"
                ),
                error_type="timeout",
            )
        except httpx.HTTPError as e:
            _record(rec, body, tries, door="decisions")
            return _error(
                code=502,
                message=(
                    f"A backend serving {body.model!r} failed ({type(e).__name__}). "
                    "Work may have occurred; an uncertain outcome is not replayed "
                    "automatically, and the cascade never reached a different model."
                ),
                error_type="upstream_error",
            )
        _record(
            rec,
            body,
            tries,
            served_model=getattr(client, "served_model", None),
            tier=getattr(client, "tier", 1),
            usage=result.usage,
            door="decisions",
        )

    usage = None
    if result.usage is not None:
        usage = SystemOneUsage(
            input_tokens=result.usage.promptTokens,
            output_tokens=result.usage.completionTokens,
        )
    response = SystemOneResponse(
        model=result.modelId or body.model,
        answers={
            name: SystemOneAnswer.model_validate(a.model_dump(exclude_none=True))
            for name, a in result.answers.items()
        },
        usage=usage,
        x_eugene_plexus=_routing_info(
            client, table, body.model, started, reported_model=result.reportedModel
        ),
    )
    # exclude_none: a TypeSafe answer carries exactly its kind's fields
    # -- a noul with five nulls beside it is not the pinned shape, and an
    # SDK that switches on the object's keys would trip over them.
    return JSONResponse(response.model_dump(mode="json", exclude_none=True))
