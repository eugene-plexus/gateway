"""OpenAI Responses (/v1/responses, /v1/responses/compact, /v1/responses/input_tokens) doors."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from ... import (
    admission,
    anthropic,
    chat_contract,
    compaction,
    files_door,
    ignored_settings,
    responses,
    server_tools,
    stored_responses,
)
from ..._generated.driver_models import GenerateResponse
from ..._generated.models import ChatCompletionMessage, ChatCompletionRequest
from ..._generated.models import Role2 as Role1
from ...config import ConfigStore
from ...disconnect import ClientGone, serve_while_connected
from ...driver_client import DriverError
from ...images import max_images
from ...routing import collect_attempts
from ._prepare import _cannot_count_in_openai_words, _counted, _prepare, _Serving
from ._shared import (
    _Failure,
    _prompt_truncated,
    _record,
    _routing_info,
    _serve_failure,
    _served_window,
    _store,
    _warn_if_truncated,
    log,
)

router = APIRouter(tags=["inference"])


async def _stream_responses(
    body: ChatCompletionRequest,
    prepared: _Serving,
    translated: responses.Translated,
    response_id: str,
    store: ConfigStore | None,
    plan: stored_responses.Plan | None = None,
) -> AsyncIterator[str]:
    """The stream, its answer kept (row 54) before its last event, and kept with
    what was sent when the client leaves first."""
    translator = responses.StreamTranslator(
        response_id,
        body.model,
        echo=translated.echo,
        include_reasoning=translated.include_reasoning,
        namespaces=translated.namespaces,
        client_tools=translated.client_tools,
    )
    ended = False
    try:
        async for chunk in _respond_stream(body, prepared, translator, store, plan):
            yield chunk
        ended = True
    finally:
        if not ended and plan is not None and plan.writes:
            # The client left: what was sent is kept, unless the last event's keeping
            # already began (one keeping per answer, `stored_responses.finalize`).
            stored_responses.finalize(plan, translator.partial())


async def _end_responses(
    translator: responses.StreamTranslator,
    closed: tuple[list[str], dict[str, Any]],
    plan: stored_responses.Plan | None,
) -> AsyncIterator[str]:
    """The last events, then the answer kept, then the event that ends the stream."""
    events, response = closed
    for chunk in events:
        yield chunk
    if plan is not None:
        await stored_responses.finish(plan, response)
    yield translator.terminal(response)


async def _respond_stream(
    body: ChatCompletionRequest,
    prepared: _Serving,
    translator: responses.StreamTranslator,
    store: ConfigStore | None,
    plan: stored_responses.Plan | None,
) -> AsyncIterator[str]:
    """The driver's stream as the Responses event stream.

    A sibling of `_stream_anthropic`, sharing the same `client.stream`, the
    same commit point and the same `_record`, with one difference that was
    measured into it: **the stream opens before the first token**, and says
    `response.in_progress` every ten seconds until output arrives. Codex
    drops a stream that is silent for five minutes -- before its first
    event too -- and starts the whole request again, which on a slow
    prefill is a loop that never finishes (record §5).
    """
    for chunk in translator.start():
        yield chunk
    with collect_attempts() as tries:
        response: GenerateResponse | None = None
        try:
            async for event in responses.with_keepalive(
                prepared.client.stream(prepared.generate), responses.KEEPALIVE_SECONDS
            ):
                if event is None:
                    yield translator.keepalive()
                    continue
                if event.done:
                    # Captured, NOT broken out of -- see `_stream_completion`.
                    response = event.result
                    continue
                if event.search is not None:
                    for chunk in translator.search(event.search):
                        yield chunk
                    continue
                if event.image is not None:
                    for chunk in translator.image(event.image):
                        yield chunk
                    continue
                if event.mcp is not None:
                    for chunk in translator.mcp(event.mcp):
                        yield chunk
                    continue
                if event.tool_calls:
                    for chunk in translator.tool_fragments(event.tool_calls):
                        yield chunk
                    continue
                if event.reasoning:
                    for chunk in translator.reasoning(event.reasoning):
                        yield chunk
                    continue
                if event.text:
                    for chunk in translator.text(event.text):
                        yield chunk
        except responses.Refusal as refusal:
            _record(prepared.rec, body, tries)
            async for chunk in _end_responses(
                translator, translator.close_failed(refusal.message, code="server_error"), plan
            ):
                yield chunk
            return
        except (DriverError, httpx.HTTPError) as e:
            log.warning("responses stream for %r failed: %s", body.model, e)
            _record(prepared.rec, body, tries)
            failure = _serve_failure(e, body, store)
            closed = translator.close_failed(
                failure.message,
                code=responses.stream_error_code(failure.code, failure.message, failure.error_type),
            )
            async for chunk in _end_responses(translator, closed, plan):
                yield chunk
            return

        if response is None:
            # A truncation, not a completion. `server_error`, which Codex
            # retries: the backend broke, and another attempt may be served
            # by another backend.
            log.warning("driver stream for %r ended without a done event", body.model)
            _record(prepared.rec, body, tries)
            closed = translator.close_failed(
                "The backend stopped before it finished. What arrived above is partial.",
                code="server_error",
            )
            async for chunk in _end_responses(translator, closed, plan):
                yield chunk
            return

        served_model = response.modelId or body.model
        _record(
            prepared.rec,
            body,
            tries,
            served_model=served_model,
            tier=getattr(prepared.client, "tier", 1),
            usage=response.usage,
            backend_ms=response.latencyMs,
            client=prepared.client,
        )
        window = _served_window(prepared.client, prepared.table, body.model)
        truncated = _prompt_truncated(body, response.usage, window)
        _warn_if_truncated(
            truncated, body, response.usage, getattr(prepared.client, "served_by", None), window
        )
        try:
            closed = translator.close(
                model=served_model, finish=response.finishReason, usage=response.usage
            )
        except responses.Refusal as refusal:
            closed = translator.close_failed(refusal.message, code="server_error")
        async for chunk in _end_responses(translator, closed, plan):
            yield chunk


def _compaction_sealer(request: Request) -> compaction.Sealer:
    settings = request.app.state.settings
    return compaction.Sealer(settings.config_file.resolve().parent / "compaction.key")


@router.post("/v1/responses/compact")
async def compact_response(request: Request) -> Any:
    """Summarize through the shared routing and admission path, then seal the result."""
    try:
        await responses.authorize(request)
        try:
            raw = await request.json()
        except (ValueError, UnicodeDecodeError):
            raise responses.Refusal("body: must be valid JSON.", param="body") from None
        if not isinstance(raw, dict):
            raise responses.Refusal("body: must be a JSON object.", param="body")
        for name in raw:
            if name not in {"model", "input", "instructions", "previous_response_id"}:
                field = chat_contract._field_name(name)
                raise responses.Refusal(f"{field}: unsupported setting.", param=field)
        # Row 54: a stored response's chain comes first; nothing compacted is kept.
        raw, _plan = await stored_responses.prepare(
            request, raw, response_id=responses.new_id(admission.request_id()), keeps=False
        )
        resolved = await files_door.resolve_file_ids(request, raw, door="responses")
        if isinstance(resolved, Response):
            return resolved
        raw = resolved
        sealer = _compaction_sealer(request)
        translated = await run_in_threadpool(
            lambda: responses.translate_request(
                raw, max_images=max_images(_store(request)), sealer=sealer
            )
        )
        # Check the key before asking a model to do work. Failure leaves config reachable.
        await run_in_threadpool(sealer.cipher)
    except responses.Refusal as refusal:
        return refusal.response()
    except compaction.KeyUnavailable as exc:
        return responses.error_response(503, str(exc), error_type="server_error")
    body = translated.request
    body.messages.append(ChatCompletionMessage(role=Role1.developer, content=compaction.PROMPT))
    body.max_tokens = compaction.BUDGET
    store = _store(request)
    prepared = await _prepare(
        request, body, surface="chat", instead="/v1/embeddings", install_max_tokens=False
    )
    if isinstance(prepared, _Failure):
        return prepared.as_responses()
    with collect_attempts() as tries:
        try:
            response = await serve_while_connected(
                request, prepared.client.generate(prepared.generate), what="a compaction"
            )
        except (ClientGone, DriverError, httpx.HTTPError) as exc:
            _record(prepared.rec, body, tries)
            return _serve_failure(exc, body, store).as_responses()
        _record(
            prepared.rec,
            body,
            tries,
            served_model=response.modelId or body.model,
            usage=response.usage,
            backend_ms=response.latencyMs,
            client=prepared.client,
        )
        if response.finishReason != "stop" or not response.content or response.toolCalls:
            return responses.error_response(
                502,
                "The backend did not complete a compaction summary "
                f"(finish reason: {response.finishReason}); send the conversation instead.",
                error_type="server_error",
            )
        summary = response.content
        if response.usage is None:
            return responses.error_response(
                502,
                "The backend did not report token usage for compaction; "
                "send the conversation instead.",
                error_type="server_error",
            )
        try:
            encrypted = await run_in_threadpool(lambda: sealer.seal(summary))
        except compaction.KeyUnavailable as exc:
            return responses.error_response(503, str(exc), error_type="server_error")
    return JSONResponse(
        content={
            "id": "cmp_" + uuid.uuid4().hex,
            "object": "response.compaction",
            "created_at": int(time.time()),
            "output": [
                {
                    "id": "cmp_" + uuid.uuid4().hex,
                    "type": "compaction",
                    "encrypted_content": encrypted,
                }
            ],
            "usage": responses.usage_block(response.usage),
        },
        headers=ignored_settings.added_to({}, prepared.not_honoured_by_answer(), "responses"),
    )


@router.post("/v1/responses/input_tokens")
async def count_response_input_tokens(request: Request) -> Any:
    """OpenAI's `/v1/responses/input_tokens` (P2c): the body translated as
    `/v1/responses` translates it and counted by the backend, the way
    `/v1/messages/count_tokens` counts. A count it cannot give is a 400
    saying why; OpenRouter has no such endpoint (measured)."""
    try:
        await responses.authorize(request)
    except responses.Refusal as refusal:
        if refusal.status >= 500:
            # The key policy cannot be read: a count that cannot be given, as on the
            # Messages door's count.
            return _cannot_count_in_openai_words(None, refusal.message)
        return refusal.response()
    try:
        raw = await request.json()
    except (ValueError, UnicodeDecodeError):
        return responses.error_response(400, "body: must be valid JSON.", param="body")
    if not isinstance(raw, dict):
        return responses.error_response(400, "body: must be a JSON object.", param="body")
    try:
        # Row 54: a stored chain or conversation is counted with the input; nothing is kept.
        raw, _plan = await stored_responses.prepare(
            request, raw, response_id=responses.new_id(admission.request_id()), keeps=False
        )
    except responses.Refusal as refusal:
        return refusal.response()
    resolved = await files_door.resolve_file_ids(request, raw, door="responses")
    if isinstance(resolved, Response):
        return resolved
    raw = resolved
    raw = {k: v for k, v in raw.items() if k != "stream"}
    try:
        translated = await run_in_threadpool(
            lambda: responses.translate_request(
                raw, max_images=max_images(_store(request)), sealer=_compaction_sealer(request)
            )
        )
    except responses.Refusal as refusal:
        return refusal.response()
    body = translated.request
    counted = await _counted(request, body)
    if counted.failure is not None:
        return counted.failure.as_responses()
    if counted.rejected is not None:
        return responses.error_response(
            400, f"The backend rejected this request: {counted.rejected}", param="input"
        )
    if counted.reason is not None:
        return _cannot_count_in_openai_words(body.model, counted.reason)
    return JSONResponse(content={"object": "response.input_tokens", "input_tokens": counted.tokens})


@router.post("/v1/responses")
async def create_response(request: Request) -> Any:
    """OpenAI's Responses API, translated onto the shared path.

    **Auth and the body are handled here rather than declared**, for the
    reasons `/v1/messages` gives: the shared dependency's refusal is a
    `problem+json` inside FastAPI's `detail`, and a declared body's
    validation failure is FastAPI's 422 -- neither is the envelope an
    OpenAI client reads its message from.
    """
    try:
        await responses.authorize(request)
    except responses.Refusal as refusal:
        return refusal.response()
    try:
        raw = await request.json()
    except (ValueError, UnicodeDecodeError):
        return responses.error_response(400, "body: must be valid JSON.", param="body")
    if not isinstance(raw, dict):
        return responses.error_response(400, "body: must be a JSON object.", param="body")
    response_id = responses.new_id(admission.request_id())
    try:
        # Row 54: the conversation so far, read from the store, comes before the
        # input; and whether the answer is kept, and for whom.
        raw, plan = await stored_responses.prepare(request, raw, response_id=response_id)
    except responses.Refusal as refusal:
        return refusal.response()
    resolved = await files_door.resolve_file_ids(request, raw, door="responses")
    if isinstance(resolved, Response):
        return resolved
    raw = resolved

    store = _store(request)
    try:
        translated = await run_in_threadpool(
            lambda: responses.translate_request(
                raw, max_images=max_images(store), sealer=_compaction_sealer(request)
            )
        )
    except responses.Refusal as refusal:
        return refusal.response()
    translated.ignored.extend(plan.ignored)
    plan.echo(translated.echo)
    body = translated.request

    # P8: `web_search` runs when a search can run here, and is removed and
    # named, with the reason, when it cannot -- as it always was before.
    if translated.search is not None:
        translated.search.when_blocked = "skip"
    prepared = await _prepare(
        request,
        body,
        surface="chat",
        instead="/v1/embeddings",
        install_max_tokens=False,
        search=translated.search,
        image=translated.image,
        mcp=translated.mcp,
    )
    if isinstance(prepared, _Failure):
        return prepared.as_responses()
    if prepared.search_blocked is not None:
        translated.skip_search(prepared.search_blocked)
    elif translated.search is not None:
        translated.run_search()
    # The hints this door dropped come first, then what the backend that serves does
    # not honour of what the caller sent: the first attempt's backend on a stream
    # (its head is on the wire before any is asked), the one that served on a whole
    # answer (named after the call).
    own = translated.headers()

    if body.stream:
        return StreamingResponse(
            _stream_responses(body, prepared, translated, response_id, store, plan),
            media_type="text/event-stream",
            headers=ignored_settings.added_to(own, prepared.not_honoured, "responses"),
        )

    created_at = int(time.time())
    with collect_attempts() as tries:
        try:
            response = await serve_while_connected(
                request, prepared.client.generate(prepared.generate), what="a response"
            )
        except (ClientGone, DriverError, httpx.HTTPError) as e:
            _record(prepared.rec, body, tries)
            return _serve_failure(e, body, store).as_responses()

        served_model = response.modelId or body.model
        window = _served_window(prepared.client, prepared.table, body.model)
        truncated = _prompt_truncated(body, response.usage, window)
        _warn_if_truncated(
            truncated, body, response.usage, getattr(prepared.client, "served_by", None), window
        )
        _record(
            prepared.rec,
            body,
            tries,
            served_model=served_model,
            tier=getattr(prepared.client, "tier", 1),
            usage=response.usage,
            backend_ms=response.latencyMs,
            client=prepared.client,
        )
        status, details = responses.status_of(response.finishReason)
        searched = (
            prepared.client
            if isinstance(prepared.client, server_tools.SearchingClient)
            and prepared.client.ran_tools
            else None
        )
        output = (
            responses.transcript_items(
                searched.transcript,
                tool_calls=response.toolCalls,
                include_reasoning=translated.include_reasoning,
                status=status,
                namespaces=translated.namespaces,
            )
            if searched is not None
            else responses.output_items(
                content=response.content,
                tool_calls=response.toolCalls,
                reasoning=response.reasoning,
                include_reasoning=translated.include_reasoning,
                status=status,
                namespaces=translated.namespaces,
            )
        )
        try:
            output = responses.client_tool_items(output, translated.client_tools)
        except responses.Refusal as refusal:
            return refusal.response()
        answer = responses.response_object(
            response_id=response_id,
            created_at=created_at,
            model=served_model,
            status=status,
            output=output,
            echo=translated.echo,
            usage=response.usage,
            incomplete_details=details,
        )
        # Kept before it is sent, so the client's next request finds it (row 54).
        if plan.writes and not await stored_responses.finish(plan, answer) and plan.keep:
            translated.ignored.append("store")
            own = translated.headers()
        return JSONResponse(
            content=answer,
            headers={
                **ignored_settings.added_to(own, prepared.not_honoured_by_answer(), "responses"),
                **anthropic.envelope_headers(
                    _routing_info(
                        prepared.client,
                        prepared.table,
                        body.model,
                        prepared.started,
                        waited_ms=prepared.waited_ms,
                        swapped_in=prepared.swapped_in,
                        prompt_truncated=truncated,
                    )
                ),
            },
        )
