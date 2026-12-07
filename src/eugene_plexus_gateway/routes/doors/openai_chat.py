"""OpenAI Chat Completions (/v1/chat/completions) and legacy Completions (/v1/completions) doors."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from ... import chat_contract, completion_door, files_door, ignored_settings, server_tools
from ..._generated.driver_models import GenerateRequest, GenerateResponse
from ..._generated.models import (
    AudioOutputFormat,
    ChatAnnotation,
    ChatCompletionAudio,
    ChatCompletionAudioDelta,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatLogprobs,
    CompletionRoutingInfo,
    CompletionTokensDetails,
    CompletionUsage,
    Delta,
    FunctionCallDelta,
    OutputCap,
    PromptTokensDetails,
    StreamProgress,
    ToolCall,
    ToolCallDelta,
)
from ..._generated.models import FinishReason1 as FinishReason
from ..._generated.models import FunctionCallModel as FunctionCall
from ..._generated.models import Phase as StreamPhase
from ..._generated.models import Role2 as Role1
from ..._generated.models import Role3 as Role2
from ..._generated.models import Stage as StreamStage
from ...disconnect import ClientGone, serve_while_connected
from ...driver_client import DriverClient, DriverError, RepetitionStopped
from ...images import max_images
from ...routing import RoutingTable, collect_attempts
from ._prepare import _prepare, _Serving
from ._shared import (
    _auth,
    _driver_failure,
    _error,
    _Failure,
    _prompt_truncated,
    _record,
    _Recording,
    _routing_info,
    _served_window,
    _store,
    _timeout_seconds,
    _warn_if_truncated,
    log,
)

router = APIRouter(tags=["inference"])


def _stream_error_code(e: Exception) -> str | None:
    """Machine-readable `error.code` for an SSE error frame on the OpenAI doors (gateway#18)."""
    if isinstance(e, RepetitionStopped):
        return "repetition_detected"
    if isinstance(e, DriverError):
        return _driver_failure(e).openai_error_code()
    return None


@router.post(
    "/v1/chat/completions", dependencies=_auth, openapi_extra=chat_contract.request_body_schema()
)
async def create_chat_completion(request: Request) -> Any:
    try:
        raw = await request.json()
    except (ValueError, UnicodeDecodeError):
        return _error(
            code=400,
            message="body: must be valid JSON.",
            error_type="invalid_request_error",
            param="body",
        )
    resolved = await files_door.resolve_file_ids(request, raw, door="chat")
    if isinstance(resolved, Response):
        return resolved
    raw = resolved
    try:
        body = await run_in_threadpool(
            lambda: chat_contract.parse_request(raw, max_images=max_images(_store(request)))
        )
    except chat_contract.Refusal as exc:
        return _error(
            code=400, message=exc.message, error_type="invalid_request_error", param=exc.field
        )
    plan = (
        server_tools.plan_from_chat(body.web_search_options, has_tools=bool(body.tools))
        if body.web_search_options is not None
        else None
    )
    prepared = await _prepare(request, body, surface="chat", instead="/v1/embeddings", search=plan)
    if isinstance(prepared, _Failure):
        return prepared.as_openai()
    client = prepared.client
    table = prepared.table
    generate = prepared.generate
    rec = prepared.rec
    started = prepared.started
    waited_ms = prepared.waited_ms
    swapped_in = prepared.swapped_in
    store = _store(request)

    if body.stream:
        # The generator runs AFTER this function returns, so its
        # collection scope has to live inside it — a `with` block here
        # would be closed before the first attempt was made. The stream
        # records itself.
        return StreamingResponse(
            _stream_completion(
                body, generate, client, table, started, rec=rec, output_cap=prepared.output_cap
            ),
            media_type="text/event-stream",
            # What the backend the first attempt goes to does not honour, of what
            # this caller sent: the head is on the wire before any backend has
            # been asked (`_Serving.not_honoured`).
            headers=ignored_settings.added_to({}, prepared.not_honoured, "chat"),
        )

    with collect_attempts() as tries:
        try:
            response = await serve_while_connected(
                request, client.generate(generate), what="a chat completion"
            )
        except ClientGone:
            # The tab closed, or the SDK's own deadline fired and it is
            # already retrying. The backend call is cancelled by now, so
            # the engine is free rather than computing an answer into a
            # closed socket. Still recorded: a run that nobody read is a
            # real cost, and hiding it from /v1/metrics would hide the
            # one signal that says "your clients are giving up on you".
            _record(rec, body, tries)
            return _error(
                code=499,
                message="The client disconnected; the backend call was cancelled.",
                error_type="client_disconnected",
            )
        except DriverError as e:
            _record(rec, body, tries)
            return _driver_failure(e).as_openai()
        except httpx.TimeoutException as e:
            # **Not the cascade's 502, and not a cascade at all.** This
            # is our own read deadline onto the driver: the engine is
            # almost certainly still computing. Cascading recomputes the
            # prompt on every replica and every tier and reports a total
            # failure at the sum of the deadlines, which is what R2.5
            # removed. Say the one thing that helps instead.
            _record(rec, body, tries)
            return _error(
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
        except httpx.HTTPError as e:
            _record(rec, body, tries)
            return _error(
                code=502,
                message=(
                    f"A backend serving {body.model!r} failed ({type(e).__name__}). "
                    "Work may have occurred; an uncertain outcome is not replayed automatically. "
                    f"The engine may have stopped — check GET /v1/runtimes on the agent."
                ),
                error_type="upstream_error",
            )

        result = _to_chat_completion(
            body,
            response,
            client,
            table,
            started,
            waited_ms=waited_ms,
            swapped_in=swapped_in,
            output_cap=prepared.output_cap(client),
        )
        _record(
            rec,
            body,
            tries,
            served_model=result.model,
            tier=getattr(client, "tier", 1),
            usage=response.usage,
            backend_ms=response.latencyMs,
            client=client,
        )
        # A whole answer is named after the call, from the backend that served it:
        # a failover in it moves the answer to another listing.
        return JSONResponse(
            content=_completion_body(result),
            headers=ignored_settings.added_to({}, prepared.not_honoured_by_answer(), "chat"),
        )


# --------------------------------------------------------------------------- #
# /v1/completions
# --------------------------------------------------------------------------- #


def _text_completion(
    response_id: str, created: int, model: str, choices: list[dict[str, Any]], **extra: Any
) -> dict[str, Any]:
    return {
        "id": response_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": choices,
        **extra,
    }


def _completion_routing(prepared: _Serving, model: str) -> dict[str, Any]:
    """What served a completion, for the answer and a stream's finishing
    frame. Missing until the playground's browser run looked for it (U7)."""
    return _routing_info(
        prepared.client,
        prepared.table,
        model,
        prepared.started,
        waited_ms=prepared.waited_ms,
        swapped_in=prepared.swapped_in,
    ).model_dump(mode="json", exclude_none=True)


def _completion_usage(usage: Any) -> dict[str, Any] | None:
    if usage is None or (usage.promptTokens is None and usage.completionTokens is None):
        return None
    prompt, completion = usage.promptTokens or 0, usage.completionTokens or 0
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": usage.totalTokens if usage.totalTokens is not None else prompt + completion,
    }


def _completion_finish(reason: Any) -> str:
    """OpenAI's two words for a legacy completion: `length` when the budget
    ran out, `stop` for every other end."""
    return "length" if getattr(reason, "value", reason) == "length" else "stop"


@router.post("/v1/completions", dependencies=_auth)
async def create_completion(request: Request) -> Any:
    """OpenAI's legacy completions (P6, 2026-09-28): a prompt continued as
    written, or filled in the middle with `suffix`.

    **A translation at the edge**, as the Messages and Responses doors are:
    `completion_door` turns the sampling fields into a chat-shaped request
    so `_prepare` serves it unchanged (tiers, wake, commit point, the row),
    and the prompt reaches the driver as `completion`. Only a model with
    the `completion` surface is picked, in every tier, and a suffix only a
    model that fills in the middle.
    """
    try:
        raw = await request.json()
    except (ValueError, UnicodeDecodeError):
        return _error(
            code=400,
            message="body: must be valid JSON.",
            error_type="invalid_request_error",
            param="body",
        )
    try:
        ask = completion_door.parse(raw, max_images=max_images(_store(request)))
    except completion_door.Refusal as exc:
        return _error(
            code=400, message=exc.message, error_type="invalid_request_error", param=exc.field
        )
    body = ask.body
    prepared = await _prepare(
        request, body, surface="completion", instead="/v1/chat/completions", completion=ask.prompt
    )
    if isinstance(prepared, _Failure):
        return prepared.as_openai()
    response_id = f"cmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    if ask.stream:
        return StreamingResponse(
            _stream_text_completion(
                body,
                prepared,
                response_id=response_id,
                created=created,
                include_usage=ask.include_usage,
            ),
            media_type="text/event-stream",
        )
    with collect_attempts() as tries:
        try:
            response = await serve_while_connected(
                request, prepared.client.generate(prepared.generate), what="a completion"
            )
        except ClientGone:
            _record(prepared.rec, body, tries, door="completion")
            return _error(
                code=499,
                message="The client disconnected; the backend call was cancelled.",
                error_type="client_disconnected",
            )
        except DriverError as e:
            _record(prepared.rec, body, tries, door="completion")
            return _driver_failure(e).as_openai()
        except httpx.TimeoutException as e:
            _record(prepared.rec, body, tries, door="completion")
            return _error(
                code=504,
                message=(
                    f"No backend serving {body.model!r} answered within the gateway's "
                    f"requestTimeoutSeconds ({_timeout_seconds(_store(request)):g}s). "
                    f"({type(e).__name__})"
                ),
                error_type="timeout",
            )
        except httpx.HTTPError as e:
            _record(prepared.rec, body, tries, door="completion")
            return _error(
                code=502,
                message=f"A backend serving {body.model!r} failed ({type(e).__name__}).",
                error_type="upstream_error",
            )
        served_model = getattr(prepared.client, "served_model", None) or body.model
        _record(
            prepared.rec,
            body,
            tries,
            served_model=served_model,
            tier=getattr(prepared.client, "tier", 1),
            usage=response.usage,
            backend_ms=response.latencyMs,
            door="completion",
        )
    content: dict[str, Any] = _text_completion(
        response_id,
        created,
        served_model,
        [
            {
                "text": response.content or "",
                "index": 0,
                "logprobs": None,
                "finish_reason": _completion_finish(response.finishReason),
            }
        ],
    )
    usage = _completion_usage(response.usage)
    if usage is not None:
        content["usage"] = usage
    content["x_eugene_plexus"] = _completion_routing(prepared, body.model)
    return JSONResponse(content=content)


async def _stream_text_completion(
    body: ChatCompletionRequest,
    prepared: _Serving,
    *,
    response_id: str,
    created: int,
    include_usage: bool,
) -> AsyncIterator[str]:
    """The driver's stream as OpenAI's `text_completion` chunks (P6).

    A sibling of `_stream_completion`, as `_stream_anthropic` is: the same
    `client.stream`, the same commit point at the first token, the same
    `_record`, a different frame.
    """

    def frame(payload: dict[str, Any]) -> str:
        return "data: " + json.dumps(payload) + "\n\n"

    model = body.model
    with collect_attempts() as tries:
        response: GenerateResponse | None = None
        try:
            async for event in prepared.client.stream(prepared.generate):
                if event.done:
                    # Captured, not broken out of: abandoning the generator
                    # loses the attempt bookkeeping (R1.4).
                    response = event.result
                    continue
                if event.text:
                    yield frame(
                        _text_completion(
                            response_id,
                            created,
                            getattr(prepared.client, "served_model", None) or model,
                            [
                                {
                                    "text": event.text,
                                    "index": 0,
                                    "logprobs": None,
                                    "finish_reason": None,
                                }
                            ],
                        )
                    )
        except (DriverError, httpx.HTTPError) as e:
            log.warning("streaming text completion for %r failed: %s", model, e)
            _record(prepared.rec, body, tries, door="completion")
            yield frame(
                {
                    **(
                        {"finish_reason": "repetition_detected"}
                        if isinstance(e, RepetitionStopped)
                        else {}
                    ),
                    "error": {
                        "message": str(e),
                        "type": "repetition_detected"
                        if isinstance(e, RepetitionStopped)
                        else "upstream_error",
                        "param": None,
                        "code": _stream_error_code(e),
                    },
                }
            )
            yield "data: [DONE]\n\n"
            return
        if response is None:
            log.warning("driver stream for %r ended without a done event", model)
            _record(prepared.rec, body, tries, door="completion")
            yield frame(
                {
                    "error": {
                        "message": "The backend stopped before it finished. What "
                        "arrived above is partial.",
                        "type": "upstream_error",
                        "param": None,
                        "code": None,
                    }
                }
            )
            yield "data: [DONE]\n\n"
            return
        served_model = response.modelId or getattr(prepared.client, "served_model", None) or model
        _record(
            prepared.rec,
            body,
            tries,
            served_model=served_model,
            tier=getattr(prepared.client, "tier", 1),
            usage=response.usage,
            backend_ms=response.latencyMs,
            door="completion",
        )
        yield frame(
            _text_completion(
                response_id,
                created,
                served_model,
                [
                    {
                        "text": "",
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": _completion_finish(response.finishReason),
                    }
                ],
                x_eugene_plexus=_completion_routing(prepared, model),
            )
        )
        usage = _completion_usage(response.usage)
        if include_usage and usage is not None:
            yield frame(_text_completion(response_id, created, served_model, [], usage=usage))
        yield "data: [DONE]\n\n"


def _openai_usage(usage: Any) -> CompletionUsage | None:
    """The driver's usage in OpenAI's names, both paths.

    The two detail objects appear only when the backend reported them --
    llama.cpp and vLLM report cached prompt tokens, vLLM reasoning
    tokens -- and are never estimated: a zero would claim the backend
    counted and found none.
    """
    if usage is None:
        return None
    cached = getattr(usage, "cachedPromptTokens", None)
    reasoning = getattr(usage, "reasoningTokens", None)
    return CompletionUsage(
        prompt_tokens=usage.promptTokens,
        completion_tokens=usage.completionTokens,
        total_tokens=usage.totalTokens,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=cached)
        if cached is not None
        else None,
        completion_tokens_details=CompletionTokensDetails(reasoning_tokens=reasoning)
        if reasoning is not None
        else None,
    )


def _completion_body(result: ChatCompletionResponse) -> dict[str, Any]:
    """The batch response as JSON, with fields that say nothing left out.

    FastAPI serialises a returned model with every `None` as `null`, and
    this response relies on that elsewhere -- `x_eugene_plexus` promises
    null rather than absent for its unset fields. Three new fields must
    not inherit it: `reasoning_content` on a model that did not reason,
    and the two usage details a backend did not report. A reply from a
    non-reasoning model is byte-for-byte what it was before they existed.
    """
    payload = result.model_dump(mode="json", by_alias=True)
    for choice in payload.get("choices") or []:
        message = choice.get("message") or {}
        if message.get("reasoning_content") is None:
            message.pop("reasoning_content", None)
    usage = payload.get("usage")
    if isinstance(usage, dict):
        for key in ("prompt_tokens_details", "completion_tokens_details"):
            if usage.get(key) is None:
                usage.pop(key, None)
    return payload


def _to_openai_tool_calls(calls: Any) -> list[ToolCall] | None:
    """The driver's tool calls in OpenAI's shape, for a client SDK."""
    if not calls:
        return None
    return [
        ToolCall(
            id=c.id,
            type="function",
            function=FunctionCall(name=c.function.name, arguments=c.function.arguments),
        )
        for c in calls
    ]


def _to_openai_tool_call_deltas(fragments: list[dict[str, Any]]) -> list[ToolCallDelta]:
    """Driver fragments re-framed as OpenAI deltas.

    The two wires use the same field names here, so this is a validate
    rather than a translation -- but it stays explicit, because the one
    field the gateway must not lose is `index`: it is what lets a client
    reassemble two interleaved calls, and a fragment that arrived
    without one would silently merge them into a third call that was
    never made.
    """
    out: list[ToolCallDelta] = []
    for position, fragment in enumerate(fragments):
        data = dict(fragment)
        if not isinstance(data.get("index"), int):
            data["index"] = position
        out.append(ToolCallDelta.model_validate(data))
    return out


_FINISH_BY_DRIVER_REASON = {
    "stop": FinishReason.stop,
    "stop_sequence": FinishReason.stop,
    "length": FinishReason.length,
    # The value that makes an agent loop terminate correctly. A caller
    # that sees `stop` here stops; one that sees `tool_calls` dispatches
    # and comes back. Getting this wrong does not look like an error --
    # it looks like a model that answered instead of using its tools.
    "tool_calls": FinishReason.tool_calls,
    # `content_filter` is OpenAI's OWN value, so this is a pass-through
    # rather than an invention. Until 2026-09-19 the chain was
    # `content_filter` -> the driver's `error` -> `stop`, and a refusal
    # arrived as a natural end: the same mistake as `tool_calls` ->
    # `stop` before step 6, one row along, and with the same shape --
    # the map had no member for a state nobody had used yet, so the
    # state was reported as its nearest neighbour.
    "content_filter": FinishReason.content_filter,
    # A truncated-by-error generation is reported as `stop` with the text
    # that did arrive, matching what OpenAI does — there is no OpenAI
    # finish reason for "the backend broke mid-stream", and inventing one
    # would break clients that switch on this field. This is why
    # `content_filter` had to become its own driver value first: folded
    # in here it was indistinguishable from a backend that broke, and
    # only one of the two has a name the caller already knows.
    "error": FinishReason.stop,
}


def _finish_reason(response: GenerateResponse) -> FinishReason:
    return _FINISH_BY_DRIVER_REASON.get(response.finishReason.value, FinishReason.stop)


def _to_openai_logprobs(raw: Any) -> ChatLogprobs | None:
    """The driver's logprobs (OpenAI's shape already) as the door's type."""
    if raw is None:
        return None
    data = raw if isinstance(raw, dict) else raw.model_dump(mode="json", exclude_none=True)
    try:
        return ChatLogprobs.model_validate(data)
    except ValueError:
        log.debug("unreadable logprobs from a driver (omitted)")
        return None


def _to_openai_annotations(raw: Any) -> list[ChatAnnotation] | None:
    """The driver's citations as the door's type, or None for none."""
    out: list[ChatAnnotation] = []
    for item in raw or []:
        data = item if isinstance(item, dict) else item.model_dump(mode="json", exclude_none=True)
        try:
            out.append(ChatAnnotation.model_validate(data))
        except ValueError:
            log.debug("unreadable citation from a driver (omitted)")
    return out or None


def _to_legacy_function_call(response: GenerateResponse) -> FunctionCall | None:
    """The answer's one call in the deprecated `function_call` shape (P2c).
    The old API had one call per turn and `parallel_tool_calls` was sent
    false, so a second call is not expected; if one came, the first is it."""
    calls = response.toolCalls or []
    if not calls:
        return None
    return FunctionCall(name=calls[0].function.name, arguments=calls[0].function.arguments)


def _legacy_finish(finish: FinishReason, legacy: bool) -> FinishReason:
    """`tool_calls` as the deprecated `function_call`, for a caller that
    sent `functions`."""
    return FinishReason.function_call if legacy and finish is FinishReason.tool_calls else finish


def _to_openai_audio(response: GenerateResponse) -> ChatCompletionAudio | None:
    """The driver's assembled clip as OpenAI's `message.audio`, with the
    format the bytes are rather than the one asked (P2-2)."""
    clip = response.audio
    if clip is None:
        return None
    return ChatCompletionAudio(
        id=clip.id,
        data=clip.data,
        format=AudioOutputFormat(clip.format.value),
        transcript=clip.transcript,
        expires_at=clip.expiresAt,
    )


def _to_openai_audio_delta(fragment: dict[str, Any]) -> ChatCompletionAudioDelta:
    """A driver `AudioDelta` (camelCase JSON) as OpenAI's `delta.audio`."""
    fmt = fragment.get("format")
    expires = fragment.get("expiresAt")
    return ChatCompletionAudioDelta(
        id=fragment.get("id") if isinstance(fragment.get("id"), str) else None,
        data=fragment.get("data") if isinstance(fragment.get("data"), str) else None,
        format=AudioOutputFormat(fmt)
        if isinstance(fmt, str) and fmt in AudioOutputFormat._value2member_map_
        else None,
        transcript=fragment.get("transcript")
        if isinstance(fragment.get("transcript"), str)
        else None,
        expires_at=expires if isinstance(expires, int) and not isinstance(expires, bool) else None,
    )


def _to_chat_completion(
    body: ChatCompletionRequest,
    response: GenerateResponse,
    client: DriverClient,
    table: RoutingTable,
    started: float,
    *,
    waited_ms: int = 0,
    swapped_in: bool = False,
    output_cap: OutputCap | None = None,
) -> ChatCompletionResponse:
    usage = _openai_usage(response.usage)
    window = _served_window(client, table, body.model)
    truncated = _prompt_truncated(body, response.usage, window)
    _warn_if_truncated(truncated, body, response.usage, getattr(client, "served_by", None), window)
    legacy = chat_contract.uses_functions(body)
    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        object="chat.completion",
        created=int(time.time()),
        # What actually served the request. Equal to the requested id in
        # the normal case; after a cascade it names what answered.
        model=response.modelId or body.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatCompletionMessage(
                    role=Role1.assistant,
                    content=response.content,
                    # The model's thinking, when its backend reported it
                    # apart from the answer. Discarded one hop down until
                    # 2026-09-23, so a model that thought until
                    # `max_tokens` answered with an empty `content` and
                    # nothing to say why.
                    reasoning_content=response.reasoning,
                    tool_calls=None if legacy else _to_openai_tool_calls(response.toolCalls),
                    function_call=_to_legacy_function_call(response) if legacy else None,
                    audio=_to_openai_audio(response),
                    annotations=_to_openai_annotations(response.annotations),
                ),
                logprobs=_to_openai_logprobs(response.logprobs),
                finish_reason=_legacy_finish(_finish_reason(response), legacy),
            )
        ],
        usage=usage,
        x_eugene_plexus=_routing_info(
            client,
            table,
            body.model,
            started,
            waited_ms=waited_ms,
            swapped_in=swapped_in,
            prompt_truncated=truncated,
            output_cap=output_cap,
        ),
    )


async def _stream_completion(
    body: ChatCompletionRequest,
    generate: GenerateRequest,
    client: DriverClient,
    table: RoutingTable,
    started: float,
    *,
    rec: _Recording,
    output_cap: Callable[[Any], OutputCap | None] = lambda _client: None,
) -> AsyncIterator[str]:
    """SSE framed exactly as OpenAI frames it, one frame per token.

    From M0 to M9 this framed correctly and **did not stream**: it
    awaited the whole completion and emitted it as a single content
    chunk, because the driver's own stream endpoint was a 501 stub. The
    framing was right, which is why every OpenAI client worked
    unmodified, and the delivery was not, which is why the playground
    sat silent and then printed everything at once. M10 plumbed the
    driver's SSE through the cascade and this loop forwards tokens as
    they arrive.

    **The rule that came with it**: past the first token the slot is
    committed and cannot fail over — see `TieredClient.stream`. So the
    error path below carries two cases that look identical from here: a
    backend that never produced anything (the cascade ran and lost) and
    one that broke mid-answer (truncation). Both become an error frame,
    because the 200 is long gone either way.

    Since M8 this path also records itself and carries the routing
    extension on its final frame. Both were missing, and the second
    caused the first to be nearly overlooked: the non-streaming response
    carried `x_eugene_plexus` and this one did not, so a recorder written
    against the response would have been blind to exactly the clients
    that stream.
    """
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    def frame(chunk: ChatCompletionChunk) -> str:
        return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

    def envelope(
        *,
        delta: Delta,
        finish: FinishReason | None,
        model: str,
        usage: Any = None,
        routing: CompletionRoutingInfo | None = None,
        logprobs: ChatLogprobs | None = None,
    ) -> ChatCompletionChunk:
        return ChatCompletionChunk(
            id=completion_id,
            object="chat.completion.chunk",
            created=created,
            model=model,
            choices=[
                ChatCompletionChunkChoice(
                    index=0,
                    delta=delta,
                    logprobs=logprobs,
                    finish_reason=finish,  # type: ignore[arg-type]
                )
            ],
            usage=usage,
            x_eugene_plexus=routing,
        )

    legacy = chat_contract.uses_functions(body)
    with collect_attempts() as tries:
        emitted_role = False
        response: GenerateResponse | None = None
        # P8: text written before a search and text written after it are one
        # message on this wire, so a paragraph break goes between them.
        spoke = False
        paragraph = False
        try:
            async for event in client.stream(generate):
                if event.search is not None:
                    # Chat has no item for a search; a caller that asked for
                    # progress is told when one starts and when it finishes,
                    # which is where one turn's text ends and the next one's
                    # begins (gateway#4). Nobody else sees it.
                    paragraph = paragraph or spoke
                    if generate.reportProgress:
                        yield frame(
                            ChatCompletionChunk(
                                id=completion_id,
                                object="chat.completion.chunk",
                                created=created,
                                model=body.model,
                                choices=[],
                                x_eugene_plexus=CompletionRoutingInfo(
                                    progress=StreamProgress(
                                        stage=StreamStage.tool,
                                        tool="web_search",
                                        phase=(
                                            StreamPhase.started
                                            if event.search.phase == "started"
                                            else StreamPhase.finished
                                        ),
                                    )
                                ),
                            )
                        )
                    continue
                if event.progress is not None:
                    # What the backend is doing, before or between its
                    # output. No role chunk first: it is not the answer
                    # starting, and the model that answers can still
                    # change if this backend fails.
                    progress = _progress_of(event.progress)
                    if progress is not None and generate.reportProgress:
                        yield frame(
                            ChatCompletionChunk(
                                id=completion_id,
                                object="chat.completion.chunk",
                                created=created,
                                model=body.model,
                                choices=[],
                                x_eugene_plexus=CompletionRoutingInfo(progress=progress),
                            )
                        )
                    continue
                if event.done:
                    # Captured, NOT broken out of. Breaking here abandons
                    # the generator while it is suspended at its yield, so
                    # `TieredClient.stream` never reaches the branch that
                    # reports the attempt as served -- and the request is
                    # recorded with zero attempts. The driver's stream ends
                    # immediately after `done`, so letting the loop finish
                    # costs nothing and keeps the bookkeeping honest.
                    response = event.result
                    continue
                if not emitted_role:
                    # OpenAI puts the role on the first chunk, and it has
                    # to wait until there is a first chunk: emitting it
                    # before the stream opens would commit a model name
                    # the cascade might still change.
                    emitted_role = True
                    yield frame(
                        envelope(
                            delta=Delta(role=Role2.assistant),
                            finish=None,
                            model=body.model,
                        )
                    )
                if event.tool_calls:
                    # Forwarded as they land rather than accumulated to
                    # the terminal frame: a harness wants to start
                    # dispatching, and holding fragments back would make
                    # a streamed tool call strictly worse than a
                    # non-streamed one. Note this is past the commit
                    # point -- `TieredClient.stream` set `committed` on
                    # the first event of any kind, so a backend that
                    # dies here truncates rather than splicing half a
                    # call onto another model's.
                    if legacy:
                        # The deprecated shape: one call, as `function_call`
                        # fragments with no index or id (P2c).
                        for fragment in event.tool_calls:
                            function = fragment.get("function") or {}
                            yield frame(
                                envelope(
                                    delta=Delta(
                                        function_call=FunctionCallDelta(
                                            name=function.get("name"),
                                            arguments=function.get("arguments"),
                                        )
                                    ),
                                    finish=None,
                                    model=body.model,
                                )
                            )
                        continue
                    yield frame(
                        envelope(
                            delta=Delta(tool_calls=_to_openai_tool_call_deltas(event.tool_calls)),
                            finish=None,
                            model=body.model,
                        )
                    )
                    continue
                if event.reasoning:
                    # Its own delta field, ahead of the answer, under the
                    # name OpenAI-compatible clients already accumulate.
                    # Past the commit point like any other output.
                    yield frame(
                        envelope(
                            delta=Delta(reasoning_content=event.reasoning),
                            finish=None,
                            model=body.model,
                        )
                    )
                    continue
                if event.annotations:
                    # Citations, as the provider streams them (P2c).
                    yield frame(
                        envelope(
                            delta=Delta(annotations=_to_openai_annotations(event.annotations)),
                            finish=None,
                            model=body.model,
                        )
                    )
                    continue
                if event.audio:
                    # A fragment of the spoken answer (P2b), forwarded as
                    # it lands. Past the commit point like any output.
                    yield frame(
                        envelope(
                            delta=Delta(audio=_to_openai_audio_delta(event.audio)),
                            finish=None,
                            model=body.model,
                        )
                    )
                    continue
                text = event.text
                if text and paragraph:
                    text, paragraph = "\n\n" + text, False
                spoke = spoke or bool(text)
                yield frame(
                    envelope(
                        delta=Delta(content=text),
                        finish=None,
                        model=body.model,
                        logprobs=_to_openai_logprobs(event.logprobs),
                    )
                )
        except (DriverError, httpx.HTTPError) as e:
            # An error after the stream has been opened cannot become an
            # HTTP status — the 200 is already sent. OpenAI's own
            # behaviour is to emit an error frame, so do that and then
            # terminate normally.
            #
            # Since M10 this also covers the truncation case: past the
            # first token the slot is committed, so `TieredClient.stream`
            # re-raises instead of failing over, and what the client has
            # already received stands.
            log.warning("streaming completion for %r failed: %s", body.model, e)
            _record(rec, body, tries)
            yield (
                "data: "
                + json.dumps(
                    {
                        **(
                            {"finish_reason": "repetition_detected"}
                            if isinstance(e, RepetitionStopped)
                            else {}
                        ),
                        "error": {
                            "message": str(e),
                            "type": "repetition_detected"
                            if isinstance(e, RepetitionStopped)
                            else "upstream_error",
                            "param": None,
                            "code": _stream_error_code(e),
                        },
                    }
                )
                + "\n\n"
            )
            yield "data: [DONE]\n\n"
            return

        if response is None:
            # The driver ended without a `done` event. Nothing to
            # summarise: no usage, no served model, no finish reason of
            # its own, and inventing any of them would report a
            # truncation as a completion. The attempt is already
            # recorded `served=False` by the slot, which is where that
            # belongs.
            #
            # What the client is still owed is a well-formed stream. An
            # OpenAI client reads an answer as finished when the
            # terminal chunk carries a `finish_reason`; until 2026-09-18
            # this path emitted `[DONE]` with no terminal chunk at all,
            # so a client switching on that field never saw one and a
            # truncated answer was indistinguishable from a complete
            # one. `stop` rather than an invented value, for the reason
            # `_FINISH_BY_DRIVER_REASON` already gives: there is no
            # OpenAI finish reason for "the backend broke mid-stream",
            # and the truncation is reported where it can be acted on --
            # the log line above and the metrics row.
            log.warning("driver stream for %r ended without a done event", body.model)
            _record(rec, body, tries)
            if not emitted_role:
                yield frame(
                    envelope(delta=Delta(role=Role2.assistant), finish=None, model=body.model)
                )
            yield frame(envelope(delta=Delta(), finish=FinishReason.stop, model=body.model))
            yield "data: [DONE]\n\n"
            return

        served_model = response.modelId or body.model
        if not emitted_role:
            # A backend that produced no tokens at all still owes the
            # client a well-formed stream.
            yield frame(
                envelope(delta=Delta(role=Role2.assistant), finish=None, model=served_model)
            )

        usage = _openai_usage(response.usage)
        _record(
            rec,
            body,
            tries,
            served_model=served_model,
            tier=getattr(client, "tier", 1),
            usage=response.usage,
            backend_ms=response.latencyMs,
            client=client,
        )
        # A truncated prompt is reported on the streamed path too, and it
        # can only be a flag here: the answer has already been delivered
        # and M10's rule is that a stream cannot be unsent. Flagging one
        # path while failing the other would report one condition two
        # different ways depending on a parameter the caller chose for
        # unrelated reasons.
        window = _served_window(client, table, body.model)
        truncated = _prompt_truncated(body, response.usage, window)
        _warn_if_truncated(
            truncated, body, response.usage, getattr(client, "served_by", None), window
        )
        # The routing extension rides the final frame, beside `usage` —
        # the same place OpenAI puts its end-of-stream extras, and the
        # earliest point at which any of it is known.
        yield frame(
            envelope(
                delta=Delta(),
                finish=_legacy_finish(_finish_reason(response), legacy),
                model=served_model,
                usage=usage if body.stream_options is None else None,
                routing=_routing_info(
                    client,
                    table,
                    body.model,
                    started,
                    waited_ms=rec.waited_ms,
                    swapped_in=rec.swapped_in,
                    prompt_truncated=truncated,
                    output_cap=output_cap(client),
                ),
            )
        )
        if (
            body.stream_options is not None
            and body.stream_options.include_usage
            and usage is not None
        ):
            yield frame(
                ChatCompletionChunk(
                    id=completion_id,
                    object="chat.completion.chunk",
                    created=created,
                    model=served_model,
                    choices=[],
                    usage=usage,
                )
            )
        yield "data: [DONE]\n\n"


def _progress_of(raw: dict[str, Any]) -> StreamProgress | None:
    """The driver's `StreamProgress` in the caller's words, or None.

    camelCase to snake_case, one field at a time, because the two
    documents name the same thing in their own conventions. A frame the
    driver sent that does not parse is dropped rather than failing an
    answer that has not even started.
    """
    try:
        return StreamProgress.model_validate(
            {
                "stage": raw.get("stage"),
                "tool": raw.get("tool"),
                "prompt_tokens": raw.get("promptTokens"),
                "cached_tokens": raw.get("cachedTokens"),
                "processed_tokens": raw.get("processedTokens"),
                "elapsed_ms": raw.get("elapsedMs"),
                "generated_tokens": raw.get("generatedTokens"),
                "tokens_per_second": raw.get("tokensPerSecond"),
            }
        )
    except ValueError:
        log.debug("unreadable progress frame from a driver: %r", raw)
        return None
