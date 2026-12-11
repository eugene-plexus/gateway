"""Model catalog (/v1/models, /v1beta/models) and Gemini generateContent/countTokens API doors."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from ... import (
    admission,
    anthropic,
    gemini,
    gemini_caches,
    gemini_files,
    ignored_settings,
    server_tools,
)
from ..._generated.driver_models import EmbedRequest, GenerateResponse
from ..._generated.models import (
    ChatCompletionRequest,
    ModelList,
    ModelListInfo,
    WebSearchAvailability,
)
from ...disconnect import ClientGone, serve_while_connected
from ...driver_client import DriverError, TieredClient
from ...images import max_images
from ...routing import collect_attempts
from ._prepare import _counted, _prepare, _Serving
from ._shared import (
    _driver_failure,
    _error,
    _Failure,
    _no_door_yet,
    _no_such_model,
    _not_ready,
    _record,
    _routing,
    _routing_info,
    _serve_failure,
    _store,
    _timeout_seconds,
    _wrong_first_target,
    _wrong_surface,
)

router = APIRouter(tags=["inference"])


@router.get("/v1beta/models")
@router.get("/v1/models", response_model=ModelList)
async def list_models(request: Request) -> Any:
    if denied := await gemini.authorize(request):
        return denied
    await admission.authorize(request)
    context = admission.current.get()
    table = _routing(request)
    # C3: whether a search can run for this key here, in the words a
    # refused request would carry, so a client can say so before it asks.
    reason = server_tools.why_not(table, context)
    if table is None and getattr(request.app.state, "safe_mode", False):
        reason = "this gateway is in safe mode, which routes nothing and runs no search"
    info = ModelListInfo(web_search=WebSearchAvailability(available=reason is None, reason=reason))
    listed = (
        table.as_model_list(
            context.allowed_models if context else None, local_only=admission.local_only()
        )
        if table is not None
        else []
    )
    try:
        listed, next_token = gemini.page(request, listed)
    except gemini.Refusal as exc:
        if gemini.is_request(request.scope):
            return gemini.error_response(400, exc.message)
        return _error(code=400, message=exc.message, error_type="invalid_request_error")
    projection = [gemini.project(m) for m in listed]
    for model, projected in zip(listed, projection, strict=True):
        for name, value in projected.model_dump(exclude_none=True).items():
            setattr(model, name, value)
    if request.url.path.startswith("/v1beta/"):
        return JSONResponse(
            {
                "models": [m.model_dump(exclude_none=True) for m in projection],
                **({"nextPageToken": next_token} if next_token else {}),
            }
        )
    return ModelList(
        object="list",
        data=listed,
        models=projection,
        nextPageToken=next_token,
        x_eugene_plexus=info,
    )


@router.get("/v1beta/models/{model:path}")
@router.get("/v1/models/{model:path}")
async def retrieve_model(request: Request, model: str) -> Any:
    """One model, exactly as `GET /v1/models` lists it for this caller (P6).

    The id takes the rest of the path, because an account's ids carry
    slashes (`openrouter/anthropic/claude-opus-5.5`). A model this key may
    not use is the same 404 as one that does not exist, so a scoped key
    learns nothing of what it cannot reach.
    """
    if denied := await gemini.authorize(request):
        return denied
    await admission.authorize(request)
    context = admission.current.get()
    table = _routing(request)
    listed = (
        table.as_model_list(
            context.allowed_models if context else None, local_only=admission.local_only()
        )
        if table is not None
        else []
    )
    found = next((m for m in listed if m.id == model), None)
    if found is None and table is not None and gemini.is_request(request.scope):
        resolved = gemini.resolve(model, table, _store(request))
        target = next((m for m in listed if m.id == resolved), None)
        if target is not None and (model != resolved or request.url.path.startswith("/v1beta/")):
            found = target.model_copy(update={"id": model})
    if found is None:
        if gemini.is_request(request.scope):
            return gemini.error_response(404, f"model {model!r}: no permitted backend serves it.")
        return _no_such_model(model, table).as_openai()
    # Serialised as the list serialises it, so the two are the same object.
    projection = gemini.project(found)
    if request.url.path.startswith("/v1beta/"):
        return JSONResponse(content=projection.model_dump(exclude_none=True))
    return JSONResponse(
        content={**found.model_dump(mode="json"), **projection.model_dump(exclude_none=True)}
    )


def _gemini_failure(failure: _Failure) -> JSONResponse:
    result = gemini.error_response(failure.code, failure.message)
    result.headers.update(
        {
            k: v
            for k, v in failure.as_openai().headers.items()
            if k not in {"content-length", "content-type"}
        }
    )
    return result


@router.post("/v1beta/models/{model:path}:generateContent")
@router.post("/v1/models/{model:path}:generateContent")
@router.post("/v1beta/models/{model:path}:streamGenerateContent")
@router.post("/v1/models/{model:path}:streamGenerateContent")
@router.post("/v1beta/models/{model:path}:countTokens")
@router.post("/v1/models/{model:path}:countTokens")
async def create_gemini_content(request: Request, model: str) -> Any:
    if denied := await gemini.authorize(request):
        return denied
    try:
        raw = await request.json()
    except (ValueError, UnicodeDecodeError):
        return gemini.error_response(400, "body: must be valid JSON.")
    method = request.url.path.rsplit(":", 1)[-1]
    stream = method == "streamGenerateContent"
    if stream and request.query_params.get("alt") != "sse":
        return gemini.error_response(400, "alt: streamGenerateContent requires alt=sse.")
    target = gemini.resolve(model, _routing(request), _store(request))
    if method == "countTokens" and isinstance(raw, dict):
        if set(raw) - {"contents", "generateContentRequest"}:
            return gemini.error_response(
                400,
                "countTokens: unknown field(s): "
                + ", ".join(sorted(set(raw) - {"contents", "generateContentRequest"})),
            )
        nested = raw.get("generateContentRequest")
        if nested is not None:
            if not isinstance(nested, dict):
                return gemini.error_response(400, "generateContentRequest: must be an object.")
            if nested.get("model") is not None and not isinstance(nested["model"], str):
                return gemini.error_response(400, "generateContentRequest.model: must be a string.")
            if (
                nested.get("model")
                and gemini.resolve(nested["model"], _routing(request), _store(request)) != target
            ):
                return gemini.error_response(
                    400, "generateContentRequest.model: differs from the URL model."
                )
            if "contents" in raw and raw["contents"] != nested.get("contents"):
                return gemini.error_response(
                    400, "contents: conflicts with generateContentRequest.contents."
                )
            raw = nested
    # Row 78: the files the request names, from the caller's own, as the caller numbered its
    # contents; then the cache it names, whose contents come first.
    resolved = await gemini_files.resolve_file_data(request, raw)
    if isinstance(resolved, Response):
        return resolved
    raw = await gemini_caches.apply(
        request, resolved, target, table=_routing(request), store=_store(request)
    )
    if isinstance(raw, Response):
        return raw
    try:
        body, ignored, thoughts = gemini.translate(
            raw, target, stream=stream, max_images=max_images(_store(request))
        )
    except gemini.Refusal as exc:
        return gemini.error_response(400, gemini_caches.reindex(request, exc.message))
    if method == "countTokens":
        counted = await _counted(request, body)
        if counted.failure:
            return _gemini_failure(counted.failure)
        if counted.rejected or counted.reason:
            return gemini.error_response(400, f"countTokens: {counted.rejected or counted.reason}")
        return JSONResponse({"totalTokens": counted.tokens}, headers=counted.headers)
    plan = (
        server_tools.plan_from_chat(body.web_search_options, has_tools=bool(body.tools))
        if body.web_search_options is not None
        else None
    )
    if plan is not None:
        plan.when_blocked = "refuse"
    prepared = await _prepare(request, body, surface="chat", instead="/v1/embeddings", search=plan)
    if isinstance(prepared, _Failure):
        return _gemini_failure(prepared)
    own = {"x-eugene-plexus-ignored-settings": ", ".join(ignored)} if ignored else {}
    if stream:

        def headers_for_stream() -> dict[str, str]:
            return {
                **anthropic.envelope_headers(
                    _routing_info(
                        prepared.client,
                        prepared.table,
                        body.model,
                        prepared.started,
                        waited_ms=prepared.waited_ms,
                        swapped_in=prepared.swapped_in,
                    )
                ),
                **ignored_settings.added_to(own, prepared.not_honoured_by_answer(), "gemini"),
                "x-eugene-plexus-model": getattr(prepared.client, "served_model", None)
                or body.model,
            }

        return gemini.StreamResponse(_stream_gemini(body, prepared, thoughts), headers_for_stream)
    with collect_attempts() as tries:
        try:
            response = await serve_while_connected(
                request, prepared.client.generate(prepared.generate), what="a Gemini message"
            )
        except (ClientGone, DriverError, httpx.HTTPError) as exc:
            _record(prepared.rec, body, tries)
            return _gemini_failure(_serve_failure(exc, body, _store(request)))
        _record(
            prepared.rec,
            body,
            tries,
            served_model=response.modelId or body.model,
            tier=getattr(prepared.client, "tier", 1),
            usage=response.usage,
            backend_ms=response.latencyMs,
            client=prepared.client,
        )
        try:
            content = gemini.response_of(response, body.model, thoughts)
        except gemini.Refusal as exc:
            return gemini.error_response(502, exc.message)
        routing = _routing_info(
            prepared.client,
            prepared.table,
            body.model,
            prepared.started,
            waited_ms=prepared.waited_ms,
            swapped_in=prepared.swapped_in,
        )
        headers = {
            **anthropic.envelope_headers(routing),
            **ignored_settings.added_to(own, prepared.not_honoured_by_answer(), "gemini"),
            "x-eugene-plexus-model": response.modelId or body.model,
        }
        return JSONResponse(content, headers=headers)


async def _stream_gemini(
    body: ChatCompletionRequest, prepared: _Serving, thoughts: bool
) -> AsyncIterator[str]:
    def frame(content: dict[str, Any]) -> str:
        return "data: " + json.dumps(content) + "\n\n"

    with collect_attempts() as tries:
        response: GenerateResponse | None = None
        try:
            async for event in prepared.client.stream(prepared.generate):
                if event.done:
                    response = event.result
                    continue
                parts: list[dict[str, Any]] = []
                if event.text:
                    parts.append({"text": event.text})
                if event.reasoning and thoughts:
                    parts.append({"text": event.reasoning, "thought": True})
                if parts:
                    # Tool fragments are JSON strings, while Gemini requires objects.
                    # Emit complete calls once, from the driver's terminal result.
                    served = getattr(prepared.client, "served_model", None) or body.model
                    yield frame(
                        {
                            "candidates": [
                                {"index": 0, "content": {"role": "model", "parts": parts}}
                            ],
                            "modelVersion": served,
                        }
                    )
        except (DriverError, httpx.HTTPError) as exc:
            _record(prepared.rec, body, tries)
            failure = _serve_failure(exc, body, None)
            detail = (
                f"{failure.message} Observed cause: {exc}."
                if isinstance(exc, httpx.HTTPError)
                else failure.message
            )
            yield frame(gemini.error_body(failure.code, detail))
            return
        _record(
            prepared.rec,
            body,
            tries,
            served_model=response.modelId if response else None,
            tier=getattr(prepared.client, "tier", 1),
            usage=response.usage if response else None,
            backend_ms=response.latencyMs if response else None,
            client=prepared.client,
        )
        if response is None:
            yield frame(
                gemini.error_body(
                    502, "The backend stream ended without a done result; the answer is partial."
                )
            )
            return
        try:
            yield frame(gemini.response_of(response, body.model, thoughts, text=False))
        except gemini.Refusal as exc:
            yield frame(gemini.error_body(502, exc.message))


@router.post("/v1beta/models/{model:path}:embedContent")
@router.post("/v1/models/{model:path}:embedContent")
@router.post("/v1beta/models/{model:path}:batchEmbedContents")
@router.post("/v1/models/{model:path}:batchEmbedContents")
async def create_gemini_embeddings(request: Request, model: str) -> Any:
    """Native Gemini embeddings (`:embedContent` and `:batchEmbedContents`, row 78).

    Shares the gateway's same-model-only `pick_embedding` path so a Gemini
    embeddings call never cascades across vector spaces.
    """
    if denied := await gemini.authorize(request):
        return denied
    try:
        raw = await request.json()
    except (ValueError, UnicodeDecodeError):
        return gemini.error_response(400, "body: must be valid JSON.")
    method = request.url.path.rsplit(":", 1)[-1]
    is_batch = method == "batchEmbedContents"
    table = _routing(request)
    target = gemini.resolve(model, table, _store(request), default_role="role:embeddings")
    try:
        if is_batch:
            inputs, dimensions, ignored = gemini.translate_batch_embed(
                raw, url_target=target, table=table, store=_store(request)
            )
        else:
            inputs, dimensions, ignored = gemini.translate_embed(
                raw, url_target=target, table=table, store=_store(request)
            )
    except gemini.Refusal as exc:
        return gemini.error_response(400, exc.message)

    await admission.authorize(request, target)
    if table is None:
        return gemini.error_response(
            503, "The gateway is starting up or in safe mode; no routing table exists yet."
        )
    resolution = await admission.permitted(table.resolve(target))
    if not resolution.has_backends():
        return _gemini_failure(_no_such_model(target, table))
    if mismatch := _wrong_first_target(resolution, "embeddings"):
        return _gemini_failure(mismatch)
    surfaces = resolution.surfaces()
    if surfaces and "embeddings" not in surfaces:
        return _gemini_failure(
            _wrong_surface(target, surfaces, wanted="embeddings", instead=":generateContent")
        )
    if not surfaces and (reported := resolution.reported_surfaces()):
        return _gemini_failure(_no_door_yet(target, reported, wanted="embeddings"))

    client = table.pick_embedding(resolution)
    if client is None and await table.refresh_if_stale():
        resolution = await admission.permitted(table.resolve(target))
        client = table.pick_embedding(resolution)
    if client is None:
        return _gemini_failure(_not_ready(resolution, None))

    if isinstance(client, TieredClient):
        client.authorize_attempt = admission.before_attempt
    try:
        result = await serve_while_connected(
            request,
            client.embed(
                EmbedRequest(
                    input=inputs,
                    dimensions=dimensions,
                    localOnly=admission.local_only(),
                    requestId=str(admission.request_id()) if admission.request_id() else None,
                )
            ),
            what="a Gemini embeddings request",
        )
    except ClientGone:
        return gemini.error_response(
            499, "The client disconnected; the backend call was cancelled."
        )
    except DriverError as exc:
        return _gemini_failure(_driver_failure(exc))
    except httpx.TimeoutException as exc:
        timeout_s = _timeout_seconds(_store(request))
        return gemini.error_response(
            504,
            f"No backend serving {target!r} answered within the gateway's "
            f"requestTimeoutSeconds ({timeout_s:g}s). ({type(exc).__name__})",
        )
    except httpx.HTTPError as exc:
        return gemini.error_response(
            502, f"A backend serving {target!r} failed ({type(exc).__name__})."
        )

    context = admission.current.get()
    if context is not None:
        context.embedding_result = result
    effective_ignored = list(ignored)
    if dimensions is not None:
        observed = getattr(result, "ignored_settings", None)
        if observed is not None:
            if "dimensions" in observed and "outputDimensionality" not in effective_ignored:
                effective_ignored.append("outputDimensionality")
        elif result.backend != "gemini_api" and "outputDimensionality" not in effective_ignored:
            effective_ignored.append("outputDimensionality")
    headers: dict[str, str] = {"x-eugene-plexus-model": result.modelId or target}
    if effective_ignored:
        headers["x-eugene-plexus-ignored-settings"] = ", ".join(effective_ignored)
    if is_batch:
        return JSONResponse(
            {"embeddings": [{"values": vec} for vec in result.embeddings]}, headers=headers
        )
    return JSONResponse({"embedding": {"values": result.embeddings[0]}}, headers=headers)
