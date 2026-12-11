"""Gemini's cachedContents over the install's store (row 78).

**A cache is a store file the caller owns.** Its bytes are the cache's JSON (model,
displayName, contents, systemInstruction, tools, toolConfig); its end is the `ttl`; its name is
`cachedContents/<store file id>`. Nothing is kept in the gateway, and a restart or a second
gateway reads the same caches. The model and display name also ride in the file's name, so a
listing reads no cache's bytes. A cache is the store's `user_data` file with
`gemini.CACHE_MIME`; every Files door steps over it.

**What a cache does not say.** `usageMetadata.totalTokenCount` and `updateTime` are left out:
no model counted the cache, and the store records no time for a changed end. A generate call
that names the cache reports `cachedContentTokenCount` only when the engine reports cached
prompt tokens (`gemini.response_of`), never because a cache was named.

**A life.** `ttl` ("300s") or `expireTime`, one of them, default one hour, at most 30 days
(the store's own bound). Patching either moves the store file's end, so the cache keeps its name.

**fileData in a cache** is read from the caller's own files when the cache is made and
carried inline: deleting the file later does not empty the cache.
"""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import Response
from pydantic import ValidationError

from . import chat_contract, files_door, gemini, gemini_files
from ._generated.models import GeminiCreateCachedContentRequest, GeminiUpdateCachedContentRequest
from .files_door import MAX_FILE_BYTES, DoorRefusal
from .gemini_files import bad, iso, page_of_kind, page_size, serve
from .store_client import StoreRefusal, StoreUnavailable

router = APIRouter(tags=["files"])

DEFAULT_TTL = 3600
MAX_TTL = 30 * 24 * 3600
PAGE_DEFAULT, PAGE_MAX = 50, 1000
_TTL = re.compile(r"^([0-9]+(?:\.[0-9]+)?)s$")
_CACHE_REFERENCE = re.compile(r"^(?:cachedContents/)?([A-Za-z0-9_-]{1,64})$")
#: What a generate call's `cachedContent` must be: the name a cache was given.
_CACHE_NAME = re.compile(r"^cachedContents/([A-Za-z0-9_-]{1,64})$")
_FILENAME_PREFIX = "cachedContent "


# --------------------------------------------------------------------------- #
# The shape
# --------------------------------------------------------------------------- #


def _filename(model: str, display: str | None) -> str:
    meta: dict[str, str] = {"m": model}
    if display:
        meta["d"] = display
    name = _FILENAME_PREFIX + json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
    if len(name) > 255:
        raise bad("model and displayName: together at most about 200 characters.")
    return name


def _meta(kept: dict[str, Any]) -> dict[str, str]:
    try:
        meta = json.loads(str(kept["filename"]).removeprefix(_FILENAME_PREFIX))
    except ValueError:
        meta = {}
    return meta if isinstance(meta, dict) else {}


def cache_resource(kept: dict[str, Any]) -> dict[str, Any]:
    meta = _meta(kept)
    resource: dict[str, Any] = {
        "name": f"cachedContents/{kept['id']}",
        "model": meta.get("m", ""),
        "createTime": iso(kept["createdAt"]),
    }
    if meta.get("d"):
        resource["displayName"] = meta["d"]
    if kept.get("expiresAt") is not None:
        resource["expireTime"] = iso(kept["expiresAt"])
    return resource


def _seconds(body: Any, *, default: int | None) -> int | None:
    """The life a request asks for, in whole seconds from now, or `default` when it asks none."""
    ttl, until = body.ttl, body.expireTime
    if ttl is not None and until is not None:
        raise bad("ttl: conflicts with expireTime; send one of them.")
    if ttl is not None:
        found = _TTL.match(ttl)
        if found is None:
            raise bad('ttl: a number of seconds with an "s", such as "300s".')
        seconds = math.ceil(float(found.group(1)))
    elif until is not None:
        # The generated field is a datetime; a naive one is read as UTC, as Gemini's is.
        when = until if until.tzinfo else until.replace(tzinfo=UTC)
        seconds = math.ceil((when - datetime.now(UTC)).total_seconds())
        if seconds < 1:
            raise bad("expireTime: must be in the future.")
    else:
        return default
    if seconds < 1:
        raise bad("ttl: at least 1 second.")
    if seconds > MAX_TTL:
        raise bad(
            f"ttl: at most {MAX_TTL} seconds (30 days), the limit of the store that keeps it."
        )
    return seconds


def _parse(model: type, raw: Any) -> Any:
    if not isinstance(raw, dict):
        raise bad("body: must be a JSON object.")
    try:
        parsed = model.model_validate(raw)  # type: ignore[attr-defined]
        chat_contract._check_objects(raw, parsed)
    except ValidationError as exc:
        loc = ".".join(str(x) for x in exc.errors()[0]["loc"]) or "body"
        raise bad(f"{loc}: {exc.errors()[0]['msg']}.") from exc
    except chat_contract.Refusal as exc:
        raise bad(exc.message) from exc
    return parsed


async def _json(request: Request) -> Any:
    try:
        return json.loads(await request.body() or b"null")
    except (ValueError, UnicodeDecodeError):
        raise bad("body: must be valid JSON.") from None


def _model_name(model: str) -> str:
    model = model.strip()
    if not model:
        raise bad("model: required.")
    return model if model.startswith("models/") else f"models/{model}"


async def _own_cache(request: Request, who: str, cache_id: str) -> dict[str, Any]:
    found = _CACHE_REFERENCE.match(cache_id)
    ident = found.group(1) if found else "not-an-id"
    try:
        kept = await files_door._store(request).call(
            "GET", f"/v1/files/{files_door._safe(ident)}", who
        )
    except StoreRefusal as exc:
        if exc.status == 404:
            raise DoorRefusal(404, f"cachedContents/{ident} was not found.") from exc
        raise files_door._refused(exc, kind="file", ident=ident) from exc
    if not gemini.is_cache(kept):
        raise DoorRefusal(404, f"cachedContents/{ident} was not found.")
    return dict(kept)


# --------------------------------------------------------------------------- #
# The five verbs
# --------------------------------------------------------------------------- #


@router.post("/v1beta/cachedContents")
@router.post("/v1/cachedContents")
async def create_cached_content(request: Request) -> Response:
    async def handler(request: Request, who: str) -> Any:
        body = _parse(GeminiCreateCachedContentRequest, await _json(request))
        model = _model_name(body.model)
        raw = body.model_dump(mode="json", exclude_none=True, exclude_unset=True)
        if not any(raw.get(k) for k in ("contents", "systemInstruction", "tools")):
            raise bad("contents: send contents, systemInstruction or tools to cache.")
        seconds = _seconds(body, default=DEFAULT_TTL)
        ctx = files_door._Resolving(request, who)
        cached: dict[str, Any] = {"model": model}
        if raw.get("displayName"):
            cached["displayName"] = raw["displayName"]
        if raw.get("contents"):
            cached["contents"] = await gemini_files.resolve_contents(ctx, raw["contents"])
        for key in ("systemInstruction", "tools", "toolConfig"):
            if raw.get(key):
                cached[key] = raw[key]
        data = json.dumps(cached, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(data) > MAX_FILE_BYTES:
            raise DoorRefusal(
                413,
                f"body: the cache is {len(data)} bytes; at most {MAX_FILE_BYTES} (16 MiB) once "
                "the files it names are carried in.",
            )
        try:
            kept = await files_door._store(request).call(
                "POST",
                "/v1/files",
                who,
                params={
                    "filename": _filename(model, cached.get("displayName")),
                    "purpose": "user_data",
                    "mimeType": gemini.CACHE_MIME,
                    "expiresAfterSeconds": seconds,
                },
                content=data,
            )
        except StoreRefusal as exc:
            raise files_door._refused(exc, kind="file") from exc
        return cache_resource(kept)

    return await serve(request, handler)


@router.get("/v1beta/cachedContents")
@router.get("/v1/cachedContents")
async def list_cached_contents(request: Request) -> Response:
    async def handler(request: Request, who: str) -> Any:
        size = page_size(request, PAGE_DEFAULT, PAGE_MAX)
        found, token = await page_of_kind(request, who, want_cache=True, size=size, tag="gc")
        body: dict[str, Any] = {"cachedContents": [cache_resource(k) for k in found]}
        if token:
            body["nextPageToken"] = token
        return body

    return await serve(request, handler)


@router.get("/v1beta/cachedContents/{cache_id:path}")
@router.get("/v1/cachedContents/{cache_id:path}")
async def retrieve_cached_content(request: Request, cache_id: str) -> Response:
    async def handler(request: Request, who: str) -> Any:
        return cache_resource(await _own_cache(request, who, cache_id))

    return await serve(request, handler)


@router.patch("/v1beta/cachedContents/{cache_id:path}")
@router.patch("/v1/cachedContents/{cache_id:path}")
async def update_cached_content(request: Request, cache_id: str) -> Response:
    async def handler(request: Request, who: str) -> Any:
        body = _parse(GeminiUpdateCachedContentRequest, await _json(request))
        seconds = _seconds(body, default=None)
        if seconds is None:
            raise bad("ttl: send ttl or expireTime, the new life.")
        kept = await _own_cache(request, who, cache_id)
        try:
            changed = await files_door._store(request).call(
                "PATCH",
                f"/v1/files/{kept['id']}",
                who,
                json={"expiresAfterSeconds": seconds},
            )
        except StoreRefusal as exc:
            if exc.status == 404:
                raise DoorRefusal(404, f"cachedContents/{kept['id']} was not found.") from exc
            if exc.status == 405:
                # A store from before row 78 has no PATCH on a file.
                raise DoorRefusal(503, gemini_files.OLDER_STORE, code="store_unavailable") from exc
            raise files_door._refused(exc, kind="file", ident=kept["id"]) from exc
        return cache_resource({**kept, **changed})

    return await serve(request, handler)


@router.delete("/v1beta/cachedContents/{cache_id:path}")
@router.delete("/v1/cachedContents/{cache_id:path}")
async def delete_cached_content(request: Request, cache_id: str) -> Response:
    async def handler(request: Request, who: str) -> Any:
        kept = await _own_cache(request, who, cache_id)
        try:
            await files_door._store(request).call("DELETE", f"/v1/files/{kept['id']}", who)
        except StoreRefusal as exc:
            if exc.status == 404:
                raise DoorRefusal(404, f"cachedContents/{kept['id']} was not found.") from exc
            raise files_door._refused(exc, kind="file", ident=kept["id"]) from exc
        return {}

    return await serve(request, handler)


# --------------------------------------------------------------------------- #
# cachedContent on a generate call
# --------------------------------------------------------------------------- #


async def apply(
    request: Request, raw: Any, target: str, *, table: Any, store: Any
) -> Any | Response:
    """`raw` with the cache it names put in: its `contents` first, then the request's, and its
    systemInstruction, tools and toolConfig. Untouched, and the store never asked, when it
    names no cache. The refusal, as Gemini's own response, when the cache is not the
    caller's, was made for another model, or the request sets what the cache has."""
    if not isinstance(raw, dict) or raw.get("cachedContent") is None:
        return raw
    try:
        reference = raw["cachedContent"]
        found = _CACHE_NAME.match(reference) if isinstance(reference, str) else None
        if found is None:
            raise bad("cachedContent: must be `cachedContents/<id>`, one of this caller's own.")
        who = await gemini_files.owner(request)
        kept = await _own_cache(request, who, found.group(1))
        try:
            data, _ = await files_door._store(request).read(
                f"/v1/files/{kept['id']}/content", who, limit=MAX_FILE_BYTES
            )
            cached = json.loads(data)
        except StoreRefusal as exc:
            if exc.status == 404:
                raise DoorRefusal(404, f"cachedContents/{kept['id']} was not found.") from exc
            raise files_door._refused(exc, kind="file", ident=kept["id"]) from exc
        except ValueError as exc:
            raise DoorRefusal(
                502, f"cachedContents/{kept['id']}: the store's bytes are not the cache's JSON."
            ) from exc
        # The store's bytes are the gateway's own, but not trusted for it: a cache is an
        # object that parses as the request that made it, or the request is refused.
        try:
            _parse(GeminiCreateCachedContentRequest, cached)
        except DoorRefusal as exc:
            raise bad(
                f"cachedContent: {kept['id']} is not a readable cache ({exc.message})"
            ) from exc
        asked = raw.get("contents")
        if asked is not None and not isinstance(asked, list):
            raise bad("contents: must be a list.")
        made_for = str(cached.get("model") or "")
        if gemini.resolve(made_for, table, store) != target:
            raise bad(
                f"cachedContent: made for {made_for or 'another model'}, which does not resolve "
                f"to the model this request names ({target})."
            )
        out = {k: v for k, v in raw.items() if k != "cachedContent"}
        for key in ("systemInstruction", "tools", "toolConfig"):
            if cached.get(key) is None:
                continue
            if raw.get(key) is not None:
                raise bad(
                    f"{key}: the request sets it and so does cachedContent; set it in one place."
                )
            out[key] = cached[key]
        before = list(cached.get("contents") or [])
        out["contents"] = [*before, *(asked or [])]
        # What the request's own contents are called in a refusal: not offset by the cache's.
        request.state.cache_offset = len(before)
        return out
    except DoorRefusal as refusal:
        return gemini_files.refusal_response(refusal)
    except StoreUnavailable as exc:
        return gemini_files.refusal_response(files_door._unavailable(exc))


def reindex(request: Request, message: str) -> str:
    """A refusal that names a content of the merged request (`contents[n]`, our checks, or
    `contents.n`, the schema's), said for the request as its caller wrote it: the cache's
    contents come first, and are not the caller's to count."""
    offset = getattr(request.state, "cache_offset", 0)
    if not offset:
        return message

    def own(found: re.Match[str]) -> str:
        bracket = found.group("bracket")
        n = int(bracket if bracket is not None else found.group("dot"))
        if n < offset:
            return f"cachedContent.contents[{n}]"
        return f"contents[{n - offset}]" if bracket is not None else f"contents.{n - offset}"

    return re.sub(r"(?<![\w.])contents(?:\[(?P<bracket>\d+)\]|\.(?P<dot>\d+))", own, message)
