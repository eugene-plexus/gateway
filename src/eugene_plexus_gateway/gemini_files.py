"""Gemini's Files API over the install's store (row 78).

**One file, three shapes.** These doors read and write the same store files as OpenAI's and
Anthropic's (`files_door`, row 53): the same owner rules (`files_door.owner_for`, from the key
this gateway verified, never from the request's words), the same quota, the same 16 MiB body
limit. A file made here is listed there, and the other way round. Only the shape differs: a
Gemini `File` (`name: files/<store id>`, `uri`, `sizeBytes` as a string, `state: ACTIVE`).

**google-genai 3.x sends `/v1`, not `/v1beta`** (measured, 3.9.0): its Files calls are
`GET /v1/files/<id>`, `GET /v1/files?pageSize=`, `DELETE /v1/files/<id>` and
`POST /upload/v1/files`. `/v1/files` is OpenAI's and Anthropic's door, so the three handlers
there hand a request that carries a Gemini key (`x-goog-api-key` or `?key=`) to this module.

**The resumable upload.** `start` opens a store upload (`POST /v1/uploads`, 48 hours of life
for the file it becomes) and answers with an absolute `X-Goog-Upload-URL` on this gateway's own
host. google-genai does not rewrite that address, and **sends no key with a chunk**: the
address is the credential, as at Google. Its `upload_id` is the store's upload id (96 random
bits) and the owner it was opened for, which the store only honours as the pair. Each chunk is
one part; `upload, finalize` completes the store upload with no part ids (store row 78: every
part, in the order added) and answers with the File.

**fileData.** `resolve_file_data` reads the files a request names from the caller's own and
carries them inline, as `file_id` is carried on the other doors. Another owner's file is a 404,
as a file that does not exist.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from starlette.types import Scope

from . import door_paths, files_door, gemini, images
from ._private_files import signing_key
from .files_door import MAX_FILE_BYTES, DoorRefusal
from .store_client import StoreRefusal, StoreUnavailable

FILE_GONE = "The uploaded file is gone (deleted or past its end); upload it again."

router = APIRouter(tags=["files"])

#: Gemini keeps an uploaded file 48 hours.
FILE_SECONDS = 48 * 3600
#: What the SDK reads from `start`; the chunks it sends are this size or smaller.
CHUNK_GRANULARITY = 8 * 1024 * 1024
PAGE_DEFAULT, PAGE_MAX = 10, 100
_FILE_REFERENCE = re.compile(r"(?:^|/)files/([A-Za-z0-9_-]{1,64})(?:[:?#/].*)?$")

Handler = Callable[[Request, str], Awaitable[Any]]

#: What the store is told when it answers as one from before row 78 (it cannot patch a file's
#: end, nor complete an upload that names no part).
OLDER_STORE = (
    "Eugene's store is older than this gateway and cannot do this; update the store. "
    "Chat keeps working; files wait for it."
)


# --------------------------------------------------------------------------- #
# Who is asking, and how a refusal is said
# --------------------------------------------------------------------------- #


def key_of(request: Request) -> str | None:
    """The key as Gemini's clients send it: a header, or `?key=` (set aside by the
    `QueryKeyRedaction` middleware before anything logs it)."""
    return (
        request.headers.get("x-goog-api-key")
        or getattr(request.state, "gemini_query_key", None)
        or None
    )


def refusal_response(refusal: DoorRefusal) -> JSONResponse:
    return gemini.error_response(refusal.status, refusal.message)


#: What a Gemini files or cache request with no key is told.
MISSING_KEY = "No credential. Send an Eugene Plexus client key as `x-goog-api-key`."


async def owner(request: Request) -> str:
    return await files_door.owner_for(
        request, anthropic=False, credential=key_of(request), missing=MISSING_KEY
    )


async def check_caller(request: Request) -> None:
    """`owner`'s credential check without admission, before the body is read (gateway#24)."""
    await files_door.check_caller(
        request, anthropic=False, credential=key_of(request), missing=MISSING_KEY
    )


def is_chunk(scope: Scope) -> bool:
    """A chunk of a resumable upload: it carries no key, and its signed address is its
    credential (`FilesBodyLimit` checks it before a byte is read)."""
    return door_paths.matches(scope.get("path", ""), files_door._CHUNK_PATHS) and (
        "upload_id=" in scope.get("query_string", b"").decode("latin-1")
    )


async def serve(request: Request, handler: Handler) -> Response:
    try:
        answer = await handler(request, await owner(request))
    except DoorRefusal as refusal:
        return refusal_response(refusal)
    except StoreUnavailable as exc:
        return refusal_response(files_door._unavailable(exc))
    if isinstance(answer, Response):
        return answer
    return JSONResponse(answer)


def version_of(path: str) -> str:
    return "v1beta" if "/v1beta/" in path else "v1"


def origin_of(request: Request) -> str:
    """This gateway's own address as the caller reached it. Only the address handed back
    to this caller is built from `X-Forwarded-*`, so a forged header misleads no one else."""
    scheme = (request.headers.get("x-forwarded-proto") or request.url.scheme).split(",")[0]
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(
        ","
    )[0]
    scheme = scheme.strip().lower()
    host = host.strip()
    if scheme not in ("http", "https") or not re.fullmatch(r"[A-Za-z0-9.\-\[\]:_]+", host):
        scheme, host = request.url.scheme, request.url.netloc
    return f"{scheme}://{host}"


def iso(seconds: int | float) -> str:
    return datetime.fromtimestamp(seconds, UTC).isoformat().replace("+00:00", "Z")


def bad(message: str) -> DoorRefusal:
    return DoorRefusal(400, message)


def is_cache(kept: Any) -> bool:
    return gemini.is_cache(kept)


# --------------------------------------------------------------------------- #
# The File resource
# --------------------------------------------------------------------------- #


def file_resource(kept: dict[str, Any], request: Request) -> dict[str, Any]:
    ident = str(kept["id"])
    created = iso(kept["createdAt"])
    resource: dict[str, Any] = {
        "name": f"files/{ident}",
        "displayName": kept["filename"],
        "mimeType": kept["mimeType"],
        "sizeBytes": str(kept["bytes"]),
        "createTime": created,
        "updateTime": created,
        "uri": f"{origin_of(request)}/{version_of(request.url.path)}/files/{ident}",
        "state": "ACTIVE",
        "source": "UPLOADED",
    }
    if kept.get("expiresAt") is not None:
        resource["expirationTime"] = iso(kept["expiresAt"])
    if kept.get("sha256"):
        resource["sha256Hash"] = base64.b64encode(str(kept["sha256"]).encode()).decode()
    return resource


def page_size(request: Request, default: int, most: int) -> int:
    raw = request.query_params.get("pageSize")
    if raw is None:
        return default
    if not raw.isascii() or not raw.isdigit() or not 1 <= int(raw) <= most:
        raise bad(f"pageSize: a whole number from 1 to {most}.")
    return int(raw)


def decode_token(request: Request, tag: str) -> str | None:
    """The id a `pageToken` stands for (the last one the previous page ended with)."""
    token = request.query_params.get("pageToken")
    if not token:
        return None
    try:
        text = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)).decode("ascii")
        prefix, ident = text.split(":", 1)
    except (ValueError, UnicodeError, binascii.Error):
        raise bad("pageToken: not one this gateway gave.") from None
    if prefix != tag or not ident or len(ident) > 64:
        raise bad("pageToken: not one this gateway gave.")
    return ident


def encode_token(tag: str, ident: str) -> str:
    return base64.urlsafe_b64encode(f"{tag}:{ident}".encode()).decode().rstrip("=")


async def page_of_kind(
    request: Request, who: str, *, want_cache: bool, size: int, tag: str
) -> tuple[list[dict[str, Any]], str | None]:
    """`size` of the owner's files of one kind (a cached content, or any other file), oldest
    first, and the token for the page after. The store lists every kind; the other kind is
    stepped over here, so a page is never short while more of its own kind remain."""
    store = files_door._store(request)
    after = decode_token(request, tag)
    found: list[dict[str, Any]] = []
    more = False
    while True:
        try:
            listing = await store.call(
                "GET",
                "/v1/files",
                who,
                params={"limit": 100, "order": "asc", "after": after},
            )
        except StoreRefusal as exc:
            if exc.status == 404 and after is not None:
                raise bad("pageToken: it names a file that is gone.") from exc
            raise files_door._refused(exc, kind="file") from exc
        data = listing["data"]
        for index, kept in enumerate(data):
            after = str(kept["id"])
            if is_cache(kept) != want_cache:
                continue
            found.append(kept)
            if len(found) == size:
                more = index + 1 < len(data) or bool(listing["hasMore"])
                break
        if len(found) == size or not listing["hasMore"] or not data:
            break
    token = encode_token(tag, str(found[-1]["id"])) if more and found else None
    return found, token


# --------------------------------------------------------------------------- #
# files: get, list, delete
# --------------------------------------------------------------------------- #


def _ident(file_id: str) -> str:
    return file_id.removeprefix("files/")


async def _own_file(request: Request, who: str, file_id: str) -> dict[str, Any]:
    ident = _ident(file_id)
    try:
        kept = await files_door._store(request).call(
            "GET", f"/v1/files/{files_door._safe(ident)}", who
        )
    except StoreRefusal as exc:
        if exc.status == 404:
            raise DoorRefusal(404, f"File files/{ident} was not found.") from exc
        raise files_door._refused(exc, kind="file", ident=ident) from exc
    if is_cache(kept):
        raise DoorRefusal(404, f"File files/{ident} was not found.")
    return dict(kept)


async def retrieve_file(request: Request, file_id: str) -> Response:
    async def handler(request: Request, who: str) -> Any:
        return file_resource(await _own_file(request, who, file_id), request)

    return await serve(request, handler)


async def list_files(request: Request) -> Response:
    async def handler(request: Request, who: str) -> Any:
        size = page_size(request, PAGE_DEFAULT, PAGE_MAX)
        found, token = await page_of_kind(request, who, want_cache=False, size=size, tag="gf")
        body: dict[str, Any] = {"files": [file_resource(k, request) for k in found]}
        if token:
            body["nextPageToken"] = token
        return body

    return await serve(request, handler)


async def delete_file(request: Request, file_id: str) -> Response:
    async def handler(request: Request, who: str) -> Any:
        kept = await _own_file(request, who, file_id)
        try:
            await files_door._store(request).call("DELETE", f"/v1/files/{kept['id']}", who)
        except StoreRefusal as exc:
            if exc.status == 404:
                raise DoorRefusal(404, f"File files/{kept['id']} was not found.") from exc
            raise files_door._refused(exc, kind="file", ident=kept["id"]) from exc
        return {}

    return await serve(request, handler)


@router.get("/v1beta/files")
async def list_files_beta(request: Request) -> Response:
    return await list_files(request)


@router.get("/v1beta/files/{file_id:path}")
async def retrieve_file_beta(request: Request, file_id: str) -> Response:
    return await retrieve_file(request, file_id)


@router.delete("/v1beta/files/{file_id:path}")
async def delete_file_beta(request: Request, file_id: str) -> Response:
    return await delete_file(request, file_id)


# --------------------------------------------------------------------------- #
# The resumable upload
# --------------------------------------------------------------------------- #


_UPLOAD_ID = re.compile(r"^upload_[0-9a-f]{24}$")
#: The owners the store accepts (store `keeper.OWNER`); anything else is no owner of ours.
_OWNER = re.compile(r"^(install|(person|key|component):[A-Za-z0-9._@:-]{1,200})$")
_BASE64URL = re.compile(r"^[A-Za-z0-9_-]{1,400}$")


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


class UploadAddresses:
    """The address of a Gemini upload, signed by this gateway.

    A chunk carries no key, so its address is its credential, and it names an owner. An owner
    the *client* wrote would be an owner the gateway never verified (the rule of
    `store_client`: an owner comes only from what the gateway verified). So the pair `<store
    upload id>.<owner>` is signed with HMAC-SHA256 under a secret this gateway makes once and
    keeps in a private file beside its config; the address goes back to the gateway that
    issued it. A restart keeps it; a reinstall makes a new one, and an upload begun before is
    then "not found", which is true: it lives an hour.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._key: bytes | None = None

    def _secret(self) -> bytes:
        if self._key is None:
            self._key = signing_key(self._path, lost="Uploads begun before must be started again.")
        return self._key

    def load(self) -> None:
        """Read or make the key now; `OSError` when it cannot be read or made. A start reads
        it before the store opens an upload, so a key it cannot read leaves no orphan."""
        self._secret()

    def unavailable(self, exc: OSError, then: str) -> DoorRefusal:
        """The key cannot be read now (a share-none open, too many open files): a 503 that
        names the file and the cause, never a new key, which would orphan every upload."""
        return DoorRefusal(
            503,
            f"The gateway cannot read its upload key file {self._path.name} "
            f"({exc.strerror or type(exc).__name__}). {then}",
        )

    def _mac(self, signed: str) -> str:
        return _b64(hmac.new(self._secret(), signed.encode("ascii"), hashlib.sha256).digest())

    def issue(self, store_id: str, who: str) -> str:
        packed = f"{store_id}.{_b64(who.encode('utf-8'))}"
        return f"{packed}.{self._mac(packed)}"

    def read(self, token: str) -> tuple[str, str] | None:
        """The store upload and its owner, or None for any address this gateway did not sign.
        Nothing here asks the store, and nothing past the shape checks reads the request."""
        if not isinstance(token, str) or len(token) > 400 or not token.isascii():
            return None
        pieces = token.split(".")
        if len(pieces) != 3:
            return None
        store_id, packed, given = pieces
        if not _UPLOAD_ID.match(store_id) or not _BASE64URL.match(packed):
            return None
        if not _BASE64URL.match(given):
            return None
        if not hmac.compare_digest(given, self._mac(f"{store_id}.{packed}")):
            return None
        try:
            who = base64.urlsafe_b64decode(packed + "=" * (-len(packed) % 4)).decode("ascii")
        except (ValueError, UnicodeError, binascii.Error):
            return None
        return (store_id, who) if _OWNER.match(who) else None


def addresses_of(app: Any) -> UploadAddresses:
    addresses = getattr(app.state, "gemini_upload_addresses", None)
    if addresses is None:
        settings = getattr(app.state, "settings", None)
        folder = settings.config_file.resolve().parent if settings is not None else Path(".")
        addresses = UploadAddresses(folder / "gemini-upload-addresses.key")
        app.state.gemini_upload_addresses = addresses
    return addresses


def _addresses(request: Request) -> UploadAddresses:
    return addresses_of(request.app)


def signed_address(scope: Mapping[str, Any]) -> bool:
    """Whether a chunk's `upload_id` is an address this gateway signed. The body limit asks
    this before it reads a byte of a chunk, so a forged address costs the gateway nothing.
    Raises `OSError` when the key cannot be read (`chunk_refusal` says so)."""
    query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
    token = (query.get("upload_id") or [""])[0]
    return addresses_of(scope["app"]).read(token) is not None


#: What follows a chunk refused because the key cannot be read: the upload is not lost.
CHUNK_AGAIN = "Send the chunk again; the upload is not lost."


def chunk_refusal(app: Any, exc: OSError) -> JSONResponse:
    """A chunk's 503 when the key cannot be read, in Google's envelope (`FilesBodyLimit`)."""
    return refusal_response(addresses_of(app).unavailable(exc, CHUNK_AGAIN))


def _session(request: Request) -> tuple[str, str]:
    """The store upload and the owner it was opened for, from a session address this gateway
    signed; a 404, before anything else is done, for any other."""
    addresses = _addresses(request)
    try:
        found = addresses.read(request.query_params.get("upload_id", ""))
    except OSError as exc:
        raise addresses.unavailable(exc, CHUNK_AGAIN) from exc
    if found is None:
        raise DoorRefusal(404, "The upload was not found; start it again.")
    return found


def _commands(request: Request) -> list[str]:
    return [
        part.strip().lower()
        for part in request.headers.get("x-goog-upload-command", "").split(",")
        if part.strip()
    ]


def _pick(file: dict[str, Any], camel: str, snake: str) -> Any:
    if camel in file and snake in file and file[camel] != file[snake]:
        raise bad(f"file.{snake}: conflicts with file.{camel}.")
    return file.get(camel, file.get(snake))


async def _start(request: Request, who: str) -> Response:
    headers = request.headers
    protocol = headers.get("x-goog-upload-protocol", "resumable").strip().lower()
    if protocol != "resumable":
        raise bad(
            f"X-Goog-Upload-Protocol: {protocol} is not supported; only resumable is "
            "(start, then upload, finalize)."
        )
    raw = await request.body()
    meta: dict[str, Any] = {}
    if raw.strip():
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if not isinstance(parsed, dict) or not isinstance(parsed.get("file", {}), dict):
            raise bad("body: must be a JSON object, with its file's fields under `file`.")
        meta = parsed.get("file", {})
    if meta.get("name") is not None:
        raise bad(
            "file.name: a name chosen by the caller is not supported; Eugene names the file. "
            "Leave it out and read `name` from the answer."
        )
    sent = headers.get("x-goog-upload-header-content-length")
    size: Any = sent if sent is not None else _pick(meta, "sizeBytes", "size_bytes")
    try:
        size = int(size)
    except (TypeError, ValueError):
        raise bad(
            "X-Goog-Upload-Header-Content-Length: the file's size in bytes, required."
        ) from None
    if size < 1:
        raise bad("X-Goog-Upload-Header-Content-Length: a file is at least 1 byte.")
    display = _pick(meta, "displayName", "display_name") or headers.get("x-goog-upload-file-name")
    if not isinstance(display, str) or not display.strip():
        display = "file"
    media = headers.get("x-goog-upload-header-content-type") or _pick(meta, "mimeType", "mime_type")
    if not isinstance(media, str) or not media.strip():
        media = "application/octet-stream"
    files_door.check_media(media, "mimeType")
    addresses = _addresses(request)
    try:
        # The address is the upload's only handle: read its key before the store opens one.
        addresses.load()
    except OSError as exc:
        raise addresses.unavailable(exc, "No upload was opened; start it again.") from exc
    try:
        upload = await files_door._store(request).call(
            "POST",
            "/v1/uploads",
            who,
            json={
                "filename": display.strip()[:255],
                "purpose": "user_data",
                "bytes": size,
                "mimeType": media.strip()[:255],
                "expiresAfterSeconds": FILE_SECONDS,
            },
        )
    except StoreRefusal as exc:
        raise files_door._refused(exc, kind="upload") from exc
    where = f"{origin_of(request)}/upload/{version_of(request.url.path)}/files"
    address = addresses.issue(upload["id"], who)
    url = f"{where}?upload_id={address}&upload_protocol=resumable"
    return JSONResponse(
        {},
        headers={
            "x-goog-upload-status": "active",
            "x-goog-upload-url": url,
            "x-goog-upload-control-url": url,
            "x-goog-upload-chunk-granularity": str(CHUNK_GRANULARITY),
        },
    )


async def _chunk(request: Request) -> Response:
    store_id, who = _session(request)
    commands = _commands(request)
    store = files_door._store(request)
    if "cancel" in commands:
        try:
            await store.call("POST", f"/v1/uploads/{files_door._safe(store_id)}/cancel", who)
        except StoreRefusal as exc:
            raise files_door._refused(exc, kind="upload", ident=store_id) from exc
        return JSONResponse({}, headers={"x-goog-upload-status": "cancelled"})
    if "upload" not in commands and "finalize" not in commands:
        raise bad(
            "X-Goog-Upload-Command: upload, upload, finalize or cancel. `query` is not supported: "
            "start the upload again."
        )
    data = await request.body()
    if len(data) > MAX_FILE_BYTES:
        raise DoorRefusal(
            413, "body: at most 16 MiB in one chunk; send the file in smaller chunks."
        )
    if data:
        try:
            await store.call(
                "POST", f"/v1/uploads/{files_door._safe(store_id)}/parts", who, content=data
            )
        except StoreRefusal as exc:
            # A finalize the SDK sends again, because the answer to the first was lost: the
            # upload is no longer pending, and `complete` below says what became of it.
            if not (
                "finalize" in commands and exc.status == 400 and exc.title == "Upload not pending"
            ):
                raise files_door._refused(exc, kind="upload", ident=store_id) from exc
    if "finalize" not in commands:
        return JSONResponse({}, headers={"x-goog-upload-status": "active"})
    try:
        done = await store.call(
            "POST", f"/v1/uploads/{files_door._safe(store_id)}/complete", who, json={}
        )
    except StoreRefusal as exc:
        if exc.status == 400 and exc.title == "Bad parts":
            # What a store from before row 78 says to a completion that names no part.
            raise DoorRefusal(503, OLDER_STORE, code="store_unavailable") from exc
        if exc.status == 404 and exc.detail.startswith("No such file"):
            # A finalize sent again after the file it made was deleted or ended.
            raise DoorRefusal(404, FILE_GONE) from exc
        raise files_door._refused(exc, kind="upload", ident=store_id) from exc
    if not done.get("file"):
        # A finalize sent again after the file was deleted or ended: the upload did finish,
        # and the file is gone.
        raise DoorRefusal(404, FILE_GONE)
    return JSONResponse(
        {"file": file_resource(done["file"], request)},
        headers={"x-goog-upload-status": "final"},
    )


@router.post("/upload/v1beta/files")
@router.post("/upload/v1/files")
async def upload_file(request: Request) -> Response:
    """`start`, or a chunk: told apart by the address's `upload_id`. A chunk carries no key,
    so only `start` is checked against one; a chunk is the owner the address names."""
    try:
        if request.query_params.get("upload_id"):
            return await _chunk(request)
        if "start" not in _commands(request):
            raise bad("X-Goog-Upload-Command: start, to open an upload.")
        return await _start(request, await owner(request))
    except DoorRefusal as refusal:
        return refusal_response(refusal)
    except StoreUnavailable as exc:
        return refusal_response(files_door._unavailable(exc))


# --------------------------------------------------------------------------- #
# fileData in generateContent
# --------------------------------------------------------------------------- #


def _has_file_data(contents: Any) -> bool:
    return isinstance(contents, list) and any(
        isinstance(c, dict)
        and isinstance(c.get("parts"), list)
        and any(isinstance(p, dict) and "fileData" in p for p in c["parts"])
        for c in contents
    )


def file_reference(data: Any, where: str) -> str:
    """The store id a `fileData` names, or the refusal."""
    if not isinstance(data, dict):
        raise bad(f"{where}: must be an object.")
    uris = {k: data[k] for k in ("fileUri", "file_uri") if data.get(k) is not None}
    if len(set(map(str, uris.values()))) > 1:
        raise bad(f"{where}.file_uri: conflicts with {where}.fileUri.")
    uri = next(iter(uris.values()), None)
    if not isinstance(uri, str):
        raise bad(f"{where}.fileUri: required.")
    found = _FILE_REFERENCE.search(uri.strip())
    if found is None:
        raise bad(
            f"{where}.fileUri: only this gateway's own files can be read (`files/<id>`, or a "
            "`uri` as a File gives it); an address elsewhere is not fetched."
        )
    return found.group(1)


async def _inline(ctx: files_door._Resolving, data: Any, where: str) -> dict[str, Any]:
    ident = file_reference(data, where)
    found = await files_door._fetch(ctx, ident, f"{where}.fileUri", missing=404)
    if found.media.startswith(("image/", "audio/")) or found.media == "application/pdf":
        return {"inlineData": {"mimeType": found.media, "data": found.b64}}
    if found.media == "text/plain":
        return {"text": f"{found.filename}\n\n{found.text()}"}
    raise files_door._unreadable(found, f"{where}.fileUri", "a Gemini request")


async def resolve_contents(
    ctx: files_door._Resolving, contents: Any, path: str = "contents"
) -> Any:
    """`contents` with every `fileData` part replaced by the file it names."""
    if not _has_file_data(contents):
        return contents
    out: list[Any] = []
    for i, content in enumerate(contents):
        if not isinstance(content, dict) or not isinstance(content.get("parts"), list):
            out.append(content)
            continue
        parts = [
            await _inline(ctx, p["fileData"], f"{path}[{i}].parts[{j}].fileData")
            if isinstance(p, dict) and "fileData" in p
            else p
            for j, p in enumerate(content["parts"])
        ]
        out.append({**content, "parts": parts})
    return out


async def resolve_file_data(request: Request, raw: Any) -> Any | Response:
    """`raw` with each `fileData` replaced by the caller's own file it names, or the refusal
    as Gemini's own response. Untouched, and the store never asked, when it names none."""
    if not isinstance(raw, dict) or not _has_file_data(raw.get("contents")):
        return raw
    try:
        ctx = files_door._Resolving(request, await owner(request))
        resolved = {**raw, "contents": await resolve_contents(ctx, raw["contents"])}
        # One budget per request: the text just read counts with the inline attachments.
        images.carried_attachment_bytes.set(ctx.text)
        return resolved
    except DoorRefusal as refusal:
        return refusal_response(refusal)
    except StoreUnavailable as exc:
        return refusal_response(files_door._unavailable(exc))
