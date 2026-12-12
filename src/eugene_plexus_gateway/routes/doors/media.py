"""Audio (/v1/audio/*), Images (/v1/images/*), and Videos (/v1/videos*) doors."""

from __future__ import annotations

import base64
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from ... import (
    admission,
    anthropic,
    chat_contract,
    fair_queue,
    image_doors,
    local_images,
    video_doors,
)
from ..._generated.driver_models import (
    ImagePartial,
    ImageProgress,
    ImageRequest,
    ImageResponse,
    SpeakRequest,
    TranscribeAudio,
    TranscribeRequest,
    TranscribeResponse,
    VideoJob,
)
from ..._generated.driver_models import SpeechFormat as DriverSpeechFormat
from ..._generated.driver_models import TimestampGranularity as DriverTimestampGranularity
from ..._generated.models import SpeechFormat
from ...disconnect import ClientGone, serve_while_connected
from ...driver_client import DriverClient, DriverError, TieredClient, VideoJobs
from ...lifecycle import WakeResult
from ...metrics import AttemptRow
from ...routing import COMING_UP, Resolution, RoutingTable, collect_attempts
from ._shared import (
    _auth,
    _await_starting,
    _driver_failure,
    _error,
    _Failure,
    _lifecycle,
    _metrics,
    _no_door_yet,
    _no_such_model,
    _not_ready,
    _record,
    _Recording,
    _routing,
    _routing_info,
    _still_starting,
    _store,
    _timeout_seconds,
    _wrong_first_target,
    _wrong_surface,
    log,
)

router = APIRouter(tags=["inference"])

# --------------------------------------------------------------------------- #
# /v1/audio/speech
# --------------------------------------------------------------------------- #


@router.post("/v1/audio/speech", dependencies=_auth)
async def create_speech(request: Request) -> Any:
    """Text in, audio bytes out, streamed (P3a, 2026-09-28).

    **Same model only**, as embeddings: `pick_speech` hands back replicas of
    the requested model and nothing else, so a slot's other targets -- a
    different voice -- are never reached. **The first byte is the commit
    point**: the response starts only once `TieredClient.speak` has one in
    hand, so every failure before it is still an OpenAI-shaped error.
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
        body = chat_contract.parse_speech(raw)
    except chat_contract.Refusal as exc:
        return _error(
            code=400, message=exc.message, error_type="invalid_request_error", param=exc.field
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
    if mismatch := _wrong_first_target(resolution, "speech"):
        return mismatch.as_openai()
    surfaces = resolution.surfaces()
    if surfaces and "speech" not in surfaces:
        return _wrong_surface(
            body.model, surfaces, wanted="speech", instead="/v1/chat/completions"
        ).as_openai()
    if not surfaces and (reported := resolution.reported_surfaces()):
        return _no_door_yet(body.model, reported, wanted="speech").as_openai()

    # Always sent: OpenRouter's own default is pcm where OpenAI's is mp3. A
    # model that makes no mp3 (Gemini's speech is wav or pcm) answers an
    # unnamed format in its first one rather than refusing a default the
    # caller never asked for; the Content-Type says which.
    offered = table.speech_formats_for(resolution)
    fmt = body.response_format or (
        offered[0] if offered and SpeechFormat.mp3 not in offered else SpeechFormat.mp3
    )
    if offered and fmt not in offered:
        return _error(
            code=400,
            message=(
                f"response_format: {body.model!r} cannot be given in {fmt.value}; it can be "
                f"given in {', '.join(f.value for f in offered)} "
                "(x_eugene_plexus.speech_formats on GET /v1/models)."
            ),
            error_type="invalid_request_error",
            param="response_format",
        )
    # A voice nobody lists is refused here, naming the voices, rather than
    # sent for a provider to refuse in words that name nothing (M10).
    voices = table.checked_voices(resolution)
    if voices is not None and body.voice not in voices:
        named = ", ".join(voices[:30]) + (
            f" and {len(voices) - 30} more" if len(voices) > 30 else ""
        )
        return _error(
            code=400,
            message=(
                f"voice: {body.model!r} has no voice {body.voice!r}; it has {named} "
                "(x_eugene_plexus.voices on GET /v1/models). Nothing was sent."
            ),
            error_type="invalid_request_error",
            param="voice",
        )
    client = table.pick_speech(resolution)
    if client is None and await table.refresh_if_stale():
        resolution = await admission.permitted(table.resolve(body.model))
        client = table.pick_speech(resolution)
    if client is None:
        # No wake, as for embeddings: start-on-demand is chat-path lifecycle.
        return _not_ready(resolution, None).as_openai()
    if isinstance(client, TieredClient):
        client.authorize_attempt = admission.before_attempt

    # Recorded by this route, at the end of the audio. Left to the admission
    # middleware, whose fallback row knows only embeddings, every served
    # clip was retained as an error with no served model (P3a acceptance).
    # The middleware's attempt list outlives this function, which returns
    # before the stream is read, so the rows made while streaming land in
    # `tries` too.
    rec = _Recording(metrics=_metrics(request), started=time.perf_counter(), streamed=True)
    with collect_attempts() as tries:
        events = client.speak(
            SpeakRequest(
                input=body.input,
                voice=body.voice,
                format=DriverSpeechFormat(fmt.value),
                speed=body.speed,
                instructions=body.instructions,
                localOnly=admission.local_only(),
                requestId=admission.request_id(),
            )
        )
        try:
            media = await serve_while_connected(request, anext(events), what="speech")
        except ClientGone:
            await events.aclose()
            _record(rec, body, tries, door="speech", characters=len(body.input))
            return _error(
                code=499,
                message="The client disconnected; the backend call was cancelled.",
                error_type="client_disconnected",
            )
        except DriverError as e:
            _record(rec, body, tries, door="speech", characters=len(body.input))
            return _driver_failure(e).as_openai()
        except httpx.TimeoutException as e:
            _record(rec, body, tries, door="speech", characters=len(body.input))
            return _error(
                code=504,
                message=(
                    f"No backend serving {body.model!r} began speaking within the gateway's "
                    f"requestTimeoutSeconds ({_timeout_seconds(_store(request)):g}s). "
                    f"({type(e).__name__})"
                ),
                error_type="timeout",
            )
        except httpx.HTTPError as e:
            _record(rec, body, tries, door="speech", characters=len(body.input))
            return _error(
                code=502,
                message=f"A backend serving {body.model!r} failed ({type(e).__name__}).",
                error_type="upstream_error",
            )

        async def audio() -> AsyncIterator[bytes]:
            try:
                async for chunk in events:
                    if isinstance(chunk, bytes):
                        yield chunk
            except (DriverError, httpx.HTTPError) as e:
                # The 200 and some audio are out; the stream just ends.
                log.warning("speech for %r failed mid-stream: %s", body.model, e)
            finally:
                await events.aclose()
                _record(
                    rec,
                    body,
                    tries,
                    served_model=getattr(client, "served_model", None),
                    tier=getattr(client, "tier", 1),
                    door="speech",
                    characters=len(body.input),
                )

        # What served it rides response headers, as on /v1/messages: the
        # body is the audio, with nowhere else to say (U4).
        return StreamingResponse(
            audio(),
            media_type=str(media),
            headers=anthropic.envelope_headers(
                _routing_info(client, table, body.model, rec.started)
            ),
        )


# --------------------------------------------------------------------------- #
# /v1/audio/transcriptions, /v1/audio/translations
# --------------------------------------------------------------------------- #


def _transcription_usage(result: TranscribeResponse) -> dict[str, Any] | None:
    """OpenAI's two usage shapes: seconds for a backend that counts audio,
    tokens for one that counts tokens."""
    usage = result.usage
    if usage is None:
        return None
    if usage.seconds is not None:
        return {"type": "duration", "seconds": usage.seconds}
    if usage.inputTokens is None and usage.outputTokens is None:
        return None
    return {
        "type": "tokens",
        "input_tokens": usage.inputTokens,
        "output_tokens": usage.outputTokens,
        "total_tokens": usage.totalTokens,
    }


def _transcription_body(
    result: TranscribeResponse,
    fmt: str,
    *,
    translate: bool = False,
    headers: dict[str, str] | None = None,
) -> Any:
    """The answer in the shape `response_format` asked for (P3b): `text` is
    rendered here, because llama-server refuses it (measured). A verbose
    translation says `task: translate` and carries no words (P3-4). What
    served it rides `headers`, since `text` has no body to carry it (U4)."""
    if fmt == "text":
        return PlainTextResponse(result.text, headers=headers)
    body: dict[str, Any] = {"text": result.text}
    if fmt == "verbose_json":
        body = {
            "task": "translate" if translate else "transcribe",
            "language": result.language,
            "duration": result.duration,
            "text": result.text,
            "segments": result.segments,
            "words": None if translate else result.words,
        }
        body = {k: v for k, v in body.items() if v is not None}
    usage = _transcription_usage(result)
    if usage is not None:
        body["usage"] = usage
    return JSONResponse(content=body, headers=headers)


@router.post("/v1/audio/transcriptions", dependencies=_auth)
async def create_transcription(request: Request) -> Any:
    """Audio in, text out (P3b, 2026-09-28), OpenAI's multipart form.

    **Tiers, as chat** (§5, call #4): `pick_transcription` hands back every
    tier of the slot, each holding only backends that transcribe, so a
    fallback cannot give the audio to a model that only chats.
    """
    return await _audio_to_text(request, translate=False)


@router.post("/v1/audio/translations", dependencies=_auth)
async def create_translation(request: Request) -> Any:
    """Audio in, English text out (P3-4, taken 2026-09-28), OpenAI's form.

    The transcription path with `translate` set: only backends with the
    `translation` surface are tried, in every tier -- today OpenAI's
    `whisper-*` alone (measured: its `gpt-4o-*-transcribe` models,
    OpenRouter and `llama-server` answer this door 404).
    """
    return await _audio_to_text(request, translate=True)


async def _audio_to_text(request: Request, *, translate: bool) -> Any:
    surface = "translation" if translate else "transcription"
    try:
        # Cached first, because `form()` consumes the stream without caching
        # it, and `serve_while_connected`'s watcher reads the body again.
        # The body limit has already buffered it, 26 MiB at most.
        await request.body()
        form = await request.form(max_files=1, max_fields=32)
    except Exception:
        return _error(
            code=400,
            message="body: must be multipart/form-data with the audio as `file`, as the "
            "OpenAI SDK sends it.",
            error_type="invalid_request_error",
            param="body",
        )
    try:
        ask = await chat_contract.read_transcription(form, translate=translate)
    except chat_contract.Refusal as exc:
        return _error(
            code=413 if isinstance(exc, chat_contract.TooLarge) else 400,
            message=exc.message,
            error_type="invalid_request_error",
            param=exc.field,
        )
    finally:
        await form.close()
    await admission.authorize(request, ask.model)
    table = _routing(request)
    if table is None:
        return _error(
            code=503,
            message="The gateway is starting up or in safe mode; no routing table exists yet.",
            error_type="service_unavailable",
        )
    resolution = await admission.permitted(table.resolve(ask.model))
    if not resolution.has_backends():
        return _no_such_model(ask.model, table).as_openai()
    surfaces = resolution.surfaces()
    if surfaces and surface not in surfaces:
        return _wrong_surface(
            ask.model, surfaces, wanted=surface, instead="/v1/chat/completions"
        ).as_openai()
    if not surfaces and (reported := resolution.reported_surfaces()):
        return _no_door_yet(ask.model, reported, wanted=surface).as_openai()
    client = table.pick_transcription(resolution, translate=translate)
    if client is None and await table.refresh_if_stale():
        resolution = await admission.permitted(table.resolve(ask.model))
        client = table.pick_transcription(resolution, translate=translate)
    if client is None:
        # No wake, as for embeddings and speech.
        return _not_ready(resolution, None).as_openai()
    if isinstance(client, TieredClient):
        client.authorize_attempt = admission.before_attempt

    rec = _Recording(metrics=_metrics(request), started=time.perf_counter())
    with collect_attempts() as tries:

        def record(result: TranscribeResponse | None = None) -> None:
            seconds = None
            if result is not None:
                seconds = result.usage.seconds if result.usage is not None else None
                seconds = seconds if seconds is not None else result.duration
            _record(
                rec,
                ask,
                tries,
                served_model=getattr(client, "served_model", None) if result else None,
                tier=getattr(client, "tier", 1) if result else None,
                door=surface,
                audio_seconds=seconds,
            )

        try:
            result = await serve_while_connected(
                request,
                client.transcribe(
                    TranscribeRequest(
                        audio=TranscribeAudio(
                            data=base64.b64encode(ask.audio).decode("ascii"),
                            filename=ask.filename,
                            mediaType=ask.media_type,
                        ),
                        language=ask.language,
                        prompt=ask.prompt,
                        temperature=ask.temperature,
                        verbose=ask.response_format == "verbose_json",
                        timestampGranularities=[
                            DriverTimestampGranularity(g) for g in ask.granularities
                        ]
                        or None,
                        translate=translate,
                        localOnly=admission.local_only(),
                        requestId=admission.request_id(),
                    )
                ),
                what=f"a {surface}",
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
                    f"No backend serving {ask.model!r} "
                    f"{'translated' if translate else 'transcribed'} within the gateway's "
                    f"requestTimeoutSeconds ({_timeout_seconds(_store(request)):g}s). "
                    f"({type(e).__name__})"
                ),
                error_type="timeout",
            )
        except httpx.HTTPError as e:
            record()
            return _error(
                code=502,
                message=f"A backend serving {ask.model!r} failed ({type(e).__name__}).",
                error_type="upstream_error",
            )
        record(result)
    return _transcription_body(
        result,
        ask.response_format,
        translate=translate,
        headers=anthropic.envelope_headers(_routing_info(client, table, ask.model, rec.started)),
    )


# --------------------------------------------------------------------------- #
# /v1/images/generations, /v1/images/edits, /v1/images/variations
# --------------------------------------------------------------------------- #


def _image_refused(exc: chat_contract.Refusal) -> JSONResponse:
    return _error(
        code=413 if isinstance(exc, chat_contract.TooLarge) else 400,
        message=exc.message,
        error_type="invalid_request_error",
        param=exc.field,
    )


@router.post("/v1/images/generations", dependencies=_auth)
async def create_image(request: Request) -> Any:
    """Images from a prompt (P4, 2026-09-28), OpenAI's shape."""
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
        ask = image_doors.parse_generation(raw)
    except chat_contract.Refusal as exc:
        return _image_refused(exc)
    return await _serve_images(request, ask)


@router.post("/v1/images/edits", dependencies=_auth)
async def create_image_edit(request: Request) -> Any:
    """Images edited (P4): OpenAI's multipart form, which is all its SDK
    sends, or its JSON form with `data:` URLs."""
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        try:
            # Cached first, as for transcription: `form()` consumes the stream
            # and `serve_while_connected`'s watcher reads the body again.
            await request.body()
            form = await request.form(max_files=image_doors.MAX_INPUT_IMAGES + 1, max_fields=32)
        except Exception:
            return _error(
                code=400,
                message="body: must be multipart/form-data with the images as `image` or "
                "`image[]`, as the OpenAI SDK sends it, or JSON with `images`.",
                error_type="invalid_request_error",
                param="body",
            )
        try:
            ask = await image_doors.read_edit_form(form)
        except chat_contract.Refusal as exc:
            return _image_refused(exc)
        finally:
            await form.close()
    else:
        try:
            raw = await request.json()
        except (ValueError, UnicodeDecodeError):
            return _error(
                code=400,
                message="body: must be multipart/form-data, as the OpenAI SDK sends an edit, "
                "or JSON with `images`.",
                error_type="invalid_request_error",
                param="body",
            )
        try:
            ask = image_doors.parse_edit_json(raw)
        except chat_contract.Refusal as exc:
            return _image_refused(exc)
    return await _serve_images(request, ask)


@router.post("/v1/images/variations", dependencies=_auth)
async def create_image_variation(request: Request) -> Any:
    """Refused (P4-2): only OpenAI's `dall-e-2` makes variations, and there
    is no OpenAI key here to verify it against. A 400 that says so, as the
    translation door's does."""
    return _error(
        code=400,
        message=(
            "No backend here makes image variations: only OpenAI's dall-e-2 serves "
            "/v1/images/variations, and this door is not built (P4-2). Send the image to "
            "/v1/images/edits with a prompt describing the variation instead."
        ),
        error_type="invalid_request_error",
    )


def _record_images(
    rec: _Recording,
    ask: image_doors.ImageAsk,
    tries: list[AttemptRow],
    client: DriverClient,
    result: ImageResponse | None,
) -> None:
    """The images doors' row (P4): the image count beside the tokens, and
    the served model and tier only when something was served."""
    _record(
        rec,
        ask,
        tries,
        served_model=getattr(client, "served_model", None) if result else None,
        tier=getattr(client, "tier", 1) if result else None,
        usage=result.usage if result else None,
        door="images",
        images=len(result.images) if result else None,
    )


async def _serve_images(request: Request, ask: image_doors.ImageAsk) -> Any:
    """Route and answer one images request, from either door (P4).

    **Tiers, as chat** (§5, call #4), each holding only models whose listing
    takes the request (`rules_out`). A slot where no model ever could is a
    400 naming the setting; one where a model could but none is ready is a
    503.
    """
    await admission.authorize(request, ask.model)
    table = _routing(request)
    if table is None:
        return _error(
            code=503,
            message="The gateway is starting up or in safe mode; no routing table exists yet.",
            error_type="service_unavailable",
        )
    resolution = await admission.permitted(table.resolve(ask.model))
    if not resolution.has_backends():
        return _no_such_model(ask.model, table).as_openai()
    surfaces = resolution.surfaces()
    if surfaces and "image" not in surfaces:
        return _wrong_surface(
            ask.model, surfaces, wanted="image", instead="/v1/chat/completions"
        ).as_openai()
    if not surfaces and (reported := resolution.reported_surfaces()):
        return _no_door_yet(ask.model, reported, wanted="image").as_openai()
    refused = table.image_refusal(resolution, ask)
    if refused is not None:
        field, message = refused
        return _error(code=400, message=message, error_type="invalid_request_error", param=field)
    # Row 67a-3: a request's LoRAs are Library LoRAs, found before anything is sent.
    try:
        loras = await local_images.resolve_loras(
            getattr(request.app.state, "profile_defaults", None), ask.local
        )
    except chat_contract.Refusal as exc:
        return _image_refused(exc)
    except local_images.LibraryUnavailable as exc:
        return _error(code=503, message=str(exc), error_type="service_unavailable")
    client = table.pick_image(resolution, ask)
    if client is None and await table.refresh_if_stale():
        resolution = await admission.permitted(table.resolve(ask.model))
        client = table.pick_image(resolution, ask)
    wake: WakeResult | None = None
    if client is None:
        # Row 67a: a local image model sleeps like a chat model (it holds
        # gigabytes of VRAM), so the images doors wake it the same way.
        woken = await _wake_for_images(request, table, ask, resolution)
        if isinstance(woken, _Failure):
            return woken.as_openai()
        client, wake, resolution = woken
    if client is None:
        return _not_ready(resolution, wake).as_openai()
    if isinstance(client, TieredClient):
        client.authorize_attempt = admission.before_attempt

    driver_request = image_doors.to_driver(
        ask, local_only=admission.local_only(), request_id=admission.request_id(), loras=loras
    )
    rec = _Recording(metrics=_metrics(request), started=time.perf_counter(), streamed=ask.stream)
    if ask.stream:
        return await _stream_images(request, ask, client, table, rec, driver_request)

    with collect_attempts() as tries:

        def record(result: ImageResponse | None = None) -> None:
            _record_images(rec, ask, tries, client, result)

        try:
            result = await serve_while_connected(
                request, client.image(driver_request), what="an image request"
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
                    f"No backend serving {ask.model!r} made the image within the gateway's "
                    f"requestTimeoutSeconds ({_timeout_seconds(_store(request)):g}s). It was not "
                    f"retried on another backend, because that one would take as long. "
                    f"({type(e).__name__})"
                ),
                error_type="timeout",
            )
        except httpx.HTTPError as e:
            record()
            return _error(
                code=502,
                message=f"A backend serving {ask.model!r} failed ({type(e).__name__}).",
                error_type="upstream_error",
            )
        record(result)
    routing = _routing_info(
        client,
        table,
        ask.model,
        rec.started,
        waited_ms=wake.waited_ms if wake is not None and wake.ok else 0,
        swapped_in=wake is not None and wake.ok,
    )
    return JSONResponse(
        image_doors.images_body(result, routing=routing.model_dump(mode="json", exclude_none=True))
    )


async def _wake_for_images(
    request: Request,
    table: RoutingTable,
    ask: image_doors.ImageAsk,
    resolution: Resolution,
) -> tuple[TieredClient | None, WakeResult | None, Resolution] | _Failure:
    """Start a `startOnDemand` runtime for an images request, as the chat
    doors do: only on the key's turn (row 11), one shared wait for a runtime
    that is already starting, and a 503 naming it if it is still starting."""

    async def resolve() -> Resolution:
        resolved: Resolution = await admission.permitted(table.resolve(ask.model))
        return resolved

    lifecycle = _lifecycle(request)
    if lifecycle is None:
        return None, None, resolution
    client: TieredClient | None = None
    wake: WakeResult | None = None
    if resolution.startable():
        try:
            await admission.take_turn(fair_queue.of(table), model=ask.model)
        except fair_queue.Waited as timed_out:
            raise admission.refused(timed_out.refusal) from None
        resolution = await resolve()
        client = table.pick_image(resolution, ask)
    if client is None:
        wake = await lifecycle.wake(resolution)
        if wake.ok:
            resolution = await resolve()
            client = table.pick_image(resolution, ask)
        elif not resolution.startable() and (coming := resolution.waking()):
            status, waited = await _await_starting(request, table, coming[0])
            resolution = await resolve()
            client = table.pick_image(resolution, ask)
            if client is not None:
                wake = WakeResult(
                    ok=True,
                    runtime=coming[0].name,
                    waited_ms=waited,
                    message=f"runtime {coming[0].name!r} was starting; waited for it",
                )
            elif status in COMING_UP:
                return _still_starting(request, coming[0])
    return client, wake, resolution


async def _stream_images(
    request: Request,
    ask: image_doors.ImageAsk,
    client: DriverClient,
    table: RoutingTable,
    rec: _Recording,
    driver_request: ImageRequest,
) -> Any:
    """The streamed answer (P4-3): partial renders, then one `completed` per
    image. **The first event is the commit point**: every failure before it
    is still an OpenAI-shaped error with a status code."""
    with collect_attempts() as tries:

        def record(result: ImageResponse | None = None) -> None:
            _record_images(rec, ask, tries, client, result)

        events = client.image_stream(driver_request)
        try:
            first = await serve_while_connected(request, anext(events), what="an image stream")
        except (ClientGone, StopAsyncIteration) as e:
            await events.aclose()
            record()
            if isinstance(e, StopAsyncIteration):
                return _error(
                    code=502,
                    message=f"A backend serving {ask.model!r} ended the stream with no image.",
                    error_type="upstream_error",
                )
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
                    f"No backend serving {ask.model!r} sent a first image within the gateway's "
                    f"requestTimeoutSeconds ({_timeout_seconds(_store(request)):g}s). "
                    f"({type(e).__name__})"
                ),
                error_type="timeout",
            )
        except httpx.HTTPError as e:
            record()
            return _error(
                code=502,
                message=f"A backend serving {ask.model!r} failed ({type(e).__name__}).",
                error_type="upstream_error",
            )

        async def sse() -> AsyncIterator[str]:
            result: ImageResponse | None = None
            item: ImagePartial | ImageProgress | ImageResponse | None = first
            try:
                while item is not None:
                    if isinstance(item, ImageProgress):
                        # Row 67a-3: only a stream that asked for it hears it.
                        if ask.local is not None and ask.local.progress:
                            yield image_doors.progress_event(item)
                    elif isinstance(item, ImagePartial):
                        yield image_doors.stream_event(
                            ask, "partial_image", item.image, index=item.index
                        )
                    else:
                        result = item
                        routing = _routing_info(client, table, ask.model, rec.started)
                        last = len(item.images) - 1
                        for i, image in enumerate(item.images):
                            yield image_doors.stream_event(
                                ask,
                                "completed",
                                image,
                                usage=item.usage if i == last else None,
                                routing=routing.model_dump(mode="json", exclude_none=True)
                                if i == last
                                else None,
                            )
                    # Read on past the final answer rather than stopping at it:
                    # the tiered client marks its attempt served only when its
                    # stream ends, and a stream abandoned here is recorded as
                    # an error (found by the metrics test).
                    item = await anext(events, None)
            except (DriverError, httpx.HTTPError) as e:
                # The 200 and a partial image are out; say why it stopped.
                log.warning("image stream for %r failed mid-stream: %s", ask.model, e)
                failure = {
                    "type": "error",
                    "error": {"message": str(e), "type": "upstream_error", "code": None},
                }
                yield f"event: error\ndata: {json.dumps(failure)}\n\n"
            finally:
                await events.aclose()
                record(result)

        return StreamingResponse(sse(), media_type="text/event-stream")


# --------------------------------------------------------------------------- #
# /v1/videos
# --------------------------------------------------------------------------- #


def _handles(request: Request) -> video_doors.Handles:
    """The gateway's own handle signer (P5-4), made on first use: its secret
    lives beside the gateway's config, so a restart keeps every handle."""
    handles = getattr(request.app.state, "video_handles", None)
    if handles is None:
        settings = getattr(request.app.state, "settings", None)
        folder = settings.config_file.resolve().parent if settings is not None else Path(".")
        handles = video_doors.Handles(folder / "video-handles.key")
        request.app.state.video_handles = handles
    return handles


def _owner() -> str:
    context = admission.current.get()
    return video_doors.owner_of(context.key_id if context is not None else None)


def _key_unavailable(handles: video_doors.Handles, exc: OSError, then: str) -> JSONResponse:
    """The handle key cannot be read now (review of gateway#22): a 503 that names the
    file and the cause, never a new key, which would orphan every job made before."""
    return _error(
        code=503,
        message=f"The gateway cannot read its video key file {handles.file_name} "
        f"({exc.strerror or type(exc).__name__}). {then}",
        error_type="service_unavailable",
    )


def _no_such_video(video_id: str) -> JSONResponse:
    """One answer for a forged handle, another install's, and another key's:
    telling them apart would tell a caller which jobs exist. A handle signed
    under a key the gateway replaced (gateway#22) reads the same, so the
    answer says how to go on."""
    shown = video_id if len(video_id) <= 64 else video_id[:61] + "..."
    return _error(
        code=404,
        message=f"No video job {shown!r} for this key. Start the job again.",
        error_type="invalid_request_error",
        param="video_id",
    )


@router.post("/v1/videos", dependencies=_auth)
async def create_video(request: Request) -> Any:
    """A video job (P5, 2026-09-28), OpenAI's shape; the answer's `id` is a
    signed handle. **Failover at submit only**; settings route by the
    model's listing."""
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        try:
            # Cached first, as for transcription and image edits.
            await request.body()
            form = await request.form(max_files=1, max_fields=16)
        except Exception:
            return _error(
                code=400,
                message="body: must be JSON, or multipart/form-data as the OpenAI SDK sends "
                "an input_reference.",
                error_type="invalid_request_error",
                param="body",
            )
        try:
            ask = await video_doors.read_create_form(form)
        except chat_contract.Refusal as exc:
            return _image_refused(exc)
        finally:
            await form.close()
    else:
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
            ask = video_doors.parse_create(raw)
        except chat_contract.Refusal as exc:
            return _image_refused(exc)

    await admission.authorize(request, ask.model)
    table = _routing(request)
    if table is None:
        return _error(
            code=503,
            message="The gateway is starting up or in safe mode; no routing table exists yet.",
            error_type="service_unavailable",
        )
    resolution = await admission.permitted(table.resolve(ask.model))
    if not resolution.has_backends():
        return _no_such_model(ask.model, table).as_openai()
    surfaces = resolution.surfaces()
    if surfaces and "video" not in surfaces:
        return _wrong_surface(
            ask.model, surfaces, wanted="video", instead="/v1/chat/completions"
        ).as_openai()
    if not surfaces and (reported := resolution.reported_surfaces()):
        return _no_door_yet(ask.model, reported, wanted="video").as_openai()
    refused = table.video_refusal(resolution, ask)
    if refused is not None:
        field, message = refused
        return _error(code=400, message=message, error_type="invalid_request_error", param=field)
    client = table.pick_video(resolution, ask)
    if client is None and await table.refresh_if_stale():
        resolution = await admission.permitted(table.resolve(ask.model))
        client = table.pick_video(resolution, ask)
    if client is None:
        return _not_ready(resolution, None).as_openai()
    if isinstance(client, TieredClient):
        client.authorize_attempt = admission.before_attempt

    # The handle is the only record of a billed job: read its key before a job is made.
    handles = _handles(request)
    try:
        handles.load()
    except OSError as exc:
        return _key_unavailable(handles, exc, "No job was made; try again.")

    rec = _Recording(metrics=_metrics(request), started=time.perf_counter())
    with collect_attempts() as tries:

        def record(job: VideoJob | None = None) -> None:
            _record(
                rec,
                ask,
                tries,
                served_model=getattr(client, "served_model", None) if job else None,
                tier=getattr(client, "tier", 1) if job else None,
                door="videos",
                video_seconds=ask.seconds,
            )

        try:
            job = await serve_while_connected(
                request,
                client.video(
                    video_doors.to_driver(
                        ask, local_only=admission.local_only(), request_id=admission.request_id()
                    )
                ),
                what="a video submit",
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
                    f"No backend serving {ask.model!r} accepted the job within the gateway's "
                    f"requestTimeoutSeconds ({_timeout_seconds(_store(request)):g}s). "
                    f"({type(e).__name__})"
                ),
                error_type="timeout",
            )
        except httpx.HTTPError as e:
            record()
            return _error(
                code=502,
                message=f"A backend serving {ask.model!r} failed ({type(e).__name__}).",
                error_type="upstream_error",
            )
        record(job)
    payload = {
        "v": 1,
        "d": getattr(client, "served_by", None),
        "n": getattr(client, "served_by_node", None),
        "m": getattr(client, "served_model", None) or ask.model,
        "j": job.jobId,
        "o": _owner(),
        "c": int(time.time()),
        "s": ask.seconds,
        "z": ask.size,
    }
    handle = handles.issue(payload)
    body = video_doors.resource(handle, payload, job)
    body["x_eugene_plexus"] = _routing_info(client, table, ask.model, rec.started).model_dump(
        mode="json", exclude_none=True
    )
    return JSONResponse(body)


@router.get("/v1/videos", dependencies=_auth)
async def list_videos(request: Request) -> Any:
    """Refused (call #5): with no store, one key's jobs cannot be told from
    another's, and the provider's list is every key's together."""
    return _error(
        code=400,
        message=(
            "Videos are not listed here: this install keeps no store of jobs, and the "
            "provider's list would show every key's. Keep the id POST /v1/videos returned "
            "and poll GET /v1/videos/{video_id}."
        ),
        error_type="invalid_request_error",
    )


async def _video_backend(
    request: Request, video_id: str
) -> tuple[dict[str, Any], VideoJobs] | JSONResponse:
    """The handle's payload and the one driver that holds its job, or the
    answer to give instead."""
    await admission.authorize(request)
    handles = _handles(request)
    try:
        payload = handles.read(video_id)
    except OSError as exc:
        return _key_unavailable(handles, exc, "Poll again; the job is not lost.")
    if payload is None or payload.get("o") != _owner():
        return _no_such_video(video_id)
    table = _routing(request)
    client = table.driver_client(payload["d"], payload.get("n")) if table is not None else None
    if client is None:
        where = f"{payload['d']!r}" + (f" on {payload['n']!r}" if payload.get("n") else "")
        return _error(
            code=503,
            message=f"The backend that holds this job ({where}) is not reachable right now. "
            "Poll again once it is; the job is not lost.",
            error_type="service_unavailable",
        )
    return payload, client


@router.get("/v1/videos/{video_id}", dependencies=_auth)
async def retrieve_video(request: Request, video_id: str) -> Any:
    """The job as its backend reports it now, in OpenAI's shape."""
    found = await _video_backend(request, video_id)
    if isinstance(found, JSONResponse):
        return found
    payload, client = found
    try:
        job = await client.video_job(payload["j"])
    except DriverError as e:
        if e.status_code == 404:
            return _no_such_video(video_id)
        return _driver_failure(e).as_openai()
    except httpx.HTTPError as e:
        return _error(
            code=502,
            message=f"The backend holding this job failed ({type(e).__name__}).",
            error_type="upstream_error",
        )
    return JSONResponse(video_doors.resource(video_id, payload, job))


@router.get("/v1/videos/{video_id}/content", dependencies=_auth)
async def download_video(request: Request, video_id: str, variant: str | None = None) -> Any:
    """The finished job's MP4, streamed. `variant` other than `video` is
    refused: OpenRouter ignores it and answers the MP4 (measured)."""
    if variant not in (None, "video"):
        return _error(
            code=400,
            message=f"variant: only video is served; no backend here makes a {variant}, and "
            "the provider would answer the video itself.",
            error_type="invalid_request_error",
            param="variant",
        )
    found = await _video_backend(request, video_id)
    if isinstance(found, JSONResponse):
        return found
    payload, client = found
    try:
        job = await client.video_job(payload["j"])
    except DriverError as e:
        if e.status_code == 404:
            return _no_such_video(video_id)
        return _driver_failure(e).as_openai()
    if job.status.value != "completed":
        return _error(
            code=400,
            message=f"This job has no video yet: it is {job.status.value}. Poll "
            "GET /v1/videos/{video_id} until it is completed.",
            error_type="invalid_request_error",
            param="video_id",
        )
    chunks = client.video_content(payload["j"])
    try:
        first = await serve_while_connected(request, anext(chunks), what="a video download")
    except StopAsyncIteration:
        first = b""
    except ClientGone:
        await chunks.aclose()
        return _error(
            code=499,
            message="The client disconnected; the download was cancelled.",
            error_type="client_disconnected",
        )
    except DriverError as e:
        await chunks.aclose()
        return _driver_failure(e).as_openai()

    async def body() -> AsyncIterator[bytes]:
        try:
            if first:
                yield first
            async for chunk in chunks:
                yield chunk
        except (DriverError, httpx.HTTPError) as e:
            log.warning("video download for a job on %r failed mid-stream: %s", payload["d"], e)
        finally:
            await chunks.aclose()

    return StreamingResponse(body(), media_type="video/mp4")
