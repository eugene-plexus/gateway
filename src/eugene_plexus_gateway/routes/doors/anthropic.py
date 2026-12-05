"""Anthropic Messages (/v1/messages) and token-count (/v1/messages/count_tokens) doors."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from ... import anthropic, files_door, ignored_settings, server_tools
from ..._generated.driver_models import GenerateResponse
from ..._generated.models import ChatCompletionRequest
from ...disconnect import ClientGone, serve_while_connected
from ...driver_client import DriverError, RepetitionStopped, capacity_refused
from ...images import max_images
from ...routing import collect_attempts
from ._prepare import _cannot_count, _counted, _prepare, _Serving
from ._shared import (
    _driver_failure,
    _Failure,
    _prompt_truncated,
    _record,
    _routing_info,
    _searches_run,
    _serve_failure,
    _served_window,
    _store,
    _warn_if_truncated,
    log,
)

router = APIRouter(tags=["inference"])


async def _stream_anthropic(
    body: ChatCompletionRequest,
    prepared: _Serving,
    *,
    model: str,
    display: str | None = None,
) -> AsyncIterator[str]:
    """The driver's stream as Anthropic's typed events.

    Deliberately a sibling of `_stream_completion` rather than a wrapper
    around it: that one emits OpenAI SSE text, and re-parsing our own
    output to re-frame it would put a serializer and a parser between
    the backend and the client for no gain. What the two share is the
    thing that matters -- the same `client.stream`, the same commit
    point, the same `_record` -- and they share it by construction
    because both are handed the same `_Serving`.
    """
    translator = anthropic.StreamTranslator(model, display=display)
    with collect_attempts() as tries:
        response: GenerateResponse | None = None
        try:
            async for event in prepared.client.stream(prepared.generate):
                if event.done:
                    # Captured, NOT broken out of -- see
                    # `_stream_completion`. Abandoning the generator at
                    # its yield loses the attempt bookkeeping entirely,
                    # which is R1.4's finding and cost every streamed
                    # request its metrics row.
                    response = event.result
                    continue
                if not translator.started:
                    # On the first DRIVER event, never on acceptance:
                    # `message_start` names the model, and until the
                    # first token the cascade can still change which
                    # backend answers.
                    yield translator.start()
                if event.search is not None:
                    for chunk in translator.search(event.search):
                        yield chunk
                    continue
                if event.tool_calls:
                    for chunk in translator.tool_fragments(event.tool_calls):
                        yield chunk
                    continue
                if event.reasoning:
                    # A `thinking` block when the request enabled one, and
                    # nothing otherwise -- but `message_start` above has
                    # gone out either way, because reasoning is output and
                    # the cascade is committed from its first fragment.
                    for chunk in translator.thinking(event.reasoning):
                        yield chunk
                    continue
                if event.text:
                    for chunk in translator.text(event.text):
                        yield chunk
        except (DriverError, httpx.HTTPError) as e:
            log.warning("anthropic stream for %r failed: %s", body.model, e)
            _record(prepared.rec, body, tries)
            if not translator.started:
                yield translator.start()
            # A full pool is Anthropic's `overloaded_error`, which Claude
            # Code retries (CB3). A prompt too long for the context is an
            # `invalid_request_error` in the words Claude Code compacts on:
            # its SDK raises a streamed `error` event with the event's text
            # as the message, which is what it reads. Anything else stays
            # `api_error`.
            failure = _driver_failure(e) if isinstance(e, DriverError) else None
            if failure is not None and failure.context_overflow:
                message, kind = failure.anthropic_message(), "invalid_request_error"
            else:
                message = str(e) or type(e).__name__
                kind = (
                    "invalid_request_error"
                    if isinstance(e, RepetitionStopped)
                    else "overloaded_error"
                    if capacity_refused(e)
                    else "api_error"
                )
            for chunk in translator.failed(message, kind=kind):
                yield chunk
            return

        if not translator.started:
            # A backend that produced no tokens at all still owes the
            # client a well-formed stream, or its state machine hangs
            # waiting for a `message_start` that never comes.
            yield translator.start(response.modelId if response is not None else None)

        if response is None:
            # The driver ended without a `done` event: a truncation, not
            # a completion. There is no Anthropic stop reason for "the
            # backend broke mid-stream", so the stream says so as an
            # error event rather than inventing one -- the same call
            # `_stream_completion` makes, in this wire's vocabulary.
            log.warning("driver stream for %r ended without a done event", body.model)
            _record(prepared.rec, body, tries)
            for chunk in translator.failed(
                "The backend stopped before it finished. What arrived above is partial."
            ):
                yield chunk
            return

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
        window = _served_window(prepared.client, prepared.table, body.model)
        truncated = _prompt_truncated(body, response.usage, window)
        _warn_if_truncated(
            truncated, body, response.usage, getattr(prepared.client, "served_by", None), window
        )
        for chunk in translator.finish(
            reason=anthropic.stop_reason(response.finishReason),
            usage=response.usage,
            stop_sequence=response.stopSequence,
        ):
            yield chunk


@router.post("/v1/messages")
async def create_anthropic_message(request: Request) -> Any:
    """Anthropic's Messages API, translated onto the shared path.

    **Auth is done in the body of this function rather than as a
    `dependencies=` entry, and that is not an oversight.** This door
    accepts a second header (`x-api-key`) and answers **403** where the
    rest of the gateway answers 401, and neither is expressible through
    the shared `HTTPBearer` dependency: it reads only `Authorization`,
    and a raised `HTTPException` is wrapped by FastAPI in its own
    `{"detail": ...}`, which is exactly the shape an Anthropic SDK
    cannot read. A credential error the client cannot parse is a
    credential error it retries.

    **The body is read raw rather than declared as a parameter**, for
    the same family of reason: a declared model hands a validation
    failure to FastAPI, which answers 422 in its own envelope, and the
    contract says a missing `max_tokens` is a 400 naming the field.
    `anthropic.translate_request` validates against the generated model
    and turns a failure into our own shape.
    """
    try:
        await anthropic.authorize(request)
    except anthropic.Refusal as refusal:
        return refusal.response()

    try:
        raw = await request.json()
    except Exception:
        return anthropic.error_response(400, "The request body is not valid JSON.")
    if not isinstance(raw, dict):
        return anthropic.error_response(400, "The request body must be a JSON object.")
    resolved = await files_door.resolve_file_ids(request, raw, door="messages")
    if isinstance(resolved, Response):
        return resolved
    raw = resolved

    try:
        body = anthropic.translate_request(raw, max_images=max_images(_store(request)))
    except anthropic.Refusal as refusal:
        return refusal.response()
    # PC4: Claude Code names its session; the balancer keeps it on one replica.
    request.state.affinity_key = anthropic.session_of(raw)
    # PC6: the client's `cache_control`, as a hint for the backend that can carry it.
    request.state.cache_control = anthropic.cache_hint(raw)

    # P8: a `web_search_<date>` server tool runs here or is refused with the
    # reason. Refused rather than dropped: Claude Code's WebSearch request
    # exists only to search, and answering it without one invents results.
    plan = anthropic.search_plan(raw)
    if plan is not None:
        plan.when_blocked = "refuse"
    headers = anthropic.compatibility_headers(raw)
    if plan is not None and plan.ignored:
        named = headers.get("x-eugene-plexus-ignored-settings")
        headers["x-eugene-plexus-ignored-settings"] = ", ".join(
            [*([named] if named else []), *plan.ignored]
        )

    prepared = await _prepare(request, body, surface="chat", instead="/v1/embeddings", search=plan)
    if isinstance(prepared, _Failure):
        return prepared.as_anthropic()
    # The hints this door dropped come first, then what the backend that serves
    # does not honour of what the caller sent, in this door's words (`tool_choice`,
    # `tool_choice.disable_parallel_tool_use`). A stream's head goes out before any
    # backend is asked, so it is the first attempt's backend; a whole answer is
    # named after the call, from the backend that served it.
    own = headers

    if body.stream:
        # The generator runs AFTER this function returns, so the
        # attempt-collection scope has to live inside it.
        return StreamingResponse(
            _stream_anthropic(
                body, prepared, model=body.model, display=anthropic.thinking_display(raw)
            ),
            media_type="text/event-stream",
            headers=ignored_settings.added_to(
                _less_carried_cache(own, prepared),
                anthropic.backend_ignored(prepared.not_honoured, raw),
                "messages",
            ),
        )

    store = _store(request)
    with collect_attempts() as tries:
        try:
            response = await serve_while_connected(
                request, prepared.client.generate(prepared.generate), what="an Anthropic message"
            )
        except (ClientGone, DriverError, httpx.HTTPError) as e:
            _record(prepared.rec, body, tries)
            return _serve_failure(e, body, store).as_anthropic()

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
        searched = (
            prepared.client if isinstance(prepared.client, server_tools.SearchingClient) else None
        )
        return JSONResponse(
            content=anthropic.message_response(
                model=served_model,
                content=response.content,
                tool_calls=response.toolCalls,
                finish=response.finishReason,
                usage=response.usage,
                reasoning=response.reasoning,
                display=anthropic.thinking_display(raw),
                stop_sequence=response.stopSequence,
                transcript=searched.transcript if searched is not None else None,
                web_searches=_searches_run(prepared.client) or 0,
            ),
            headers={
                **ignored_settings.added_to(
                    _less_carried_cache(own, prepared, answered=True),
                    anthropic.backend_ignored(prepared.not_honoured_by_answer(), raw),
                    "messages",
                ),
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


def _less_carried_cache(
    headers: dict[str, str], prepared: _Serving, *, answered: bool = False
) -> dict[str, str]:
    """The door's own ignored-settings, without `cache_control` when the backend that
    serves carried the client's mark (PC6): it was not ignored. Said only for a backend
    that did not carry it, so the header never claims a drop that did not happen."""
    named = headers.get(ignored_settings.HEADER)
    if named is None or not prepared.carries_cache_control(answered=answered):
        return headers
    kept = [n for n in (part.strip() for part in named.split(",")) if n and n != "cache_control"]
    out = {k: v for k, v in headers.items() if k != ignored_settings.HEADER}
    if kept:
        out[ignored_settings.HEADER] = ", ".join(kept)
    return out


@router.post("/v1/messages/count_tokens")
async def count_anthropic_message_tokens(request: Request) -> Any:
    """Anthropic's `count_tokens`, answered by the backend that would serve.

    Claude Code's `/context` sends 13-14 of these, and against a 404 it
    counts by generating -- a real one-token request per category, each
    a full prefill (measured). So the body is translated as a message
    is, and a **ready** backend of the tier that would serve counts it
    with its own template and tokenizer; nothing is generated, nothing
    is woken, nothing is recorded.

    **A key check, not an admission.** Fourteen counts at once would
    take fourteen of a key's concurrent reservations and fourteen of its
    requests a minute, for a command that runs no inference; the key is
    still verified and its model scope and `localOnly` still apply.
    """
    try:
        await anthropic.authorize(request)
    except anthropic.Refusal as refusal:
        if refusal.status >= 500:
            # The key policy cannot be read: a count that cannot be given, and not a 503
            # that `/context` would retry (a key refused is still that refusal).
            return _cannot_count(None, refusal.message)
        return refusal.response()
    try:
        raw = await request.json()
    except Exception:
        return anthropic.error_response(400, "The request body is not valid JSON.")
    if not isinstance(raw, dict):
        return anthropic.error_response(400, "The request body must be a JSON object.")
    resolved = await files_door.resolve_file_ids(request, raw, door="messages")
    if isinstance(resolved, Response):
        return resolved
    raw = resolved
    try:
        body = anthropic.translate_count_request(raw, max_images=max_images(_store(request)))
    except anthropic.Refusal as refusal:
        return refusal.response()

    counted = await _counted(request, body)
    if counted.failure is not None:
        return counted.failure.as_anthropic()
    if counted.rejected is not None:
        return anthropic.error_response(
            400, f"The backend rejected this request: {counted.rejected}"
        )
    if counted.reason is not None:
        return _cannot_count(body.model, counted.reason)
    return JSONResponse(content={"input_tokens": counted.tokens})
