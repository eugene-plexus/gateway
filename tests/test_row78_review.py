"""Row 78, after its review: the matcher, a cache that is no file, a media type nobody may pick,
an upload address nobody may forge, an empty page that claims more, a retried finalize, and an
older store."""

# ruff: noqa: F811  (pytest fixtures are imported, then taken as parameters)

from __future__ import annotations

import base64

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.routing import compile_path

from eugene_plexus_gateway import admission, door_paths, files_door, gemini
from eugene_plexus_gateway.cors import FRONT_DOOR_PATHS
from tests.test_admission import setup  # noqa: F401  (the fixture)
from tests.test_files_door import PDF, _upload, reader  # noqa: F401
from tests.test_gemini_files import (  # noqa: F401
    CACHE,
    NOW,
    START,
    _generate,
    _key,
    _sdk_upload,
    gstore,
)

CACHE_MIME = gemini.CACHE_MIME


def _plant(gstore, body: bytes, owner: str = "key:key-1", ident: str = "file-" + "c" * 24) -> str:
    """A cache the door did not make: whatever is in the store with the cache's media type."""
    gstore.files[ident] = {
        "id": ident,
        "owner": owner,
        "filename": "planted",
        "purpose": "user_data",
        "bytes": len(body),
        "mimeType": CACHE_MIME,
        "sha256": "0" * 64,
        "createdAt": NOW,
        "status": "processed",
    }
    gstore.content[ident] = body
    return ident


def _bearer(setup) -> dict[str, str]:
    return setup[4]


# --------------------------------------------------------------------------- #
# B1: the path matcher says what Starlette says
# --------------------------------------------------------------------------- #

TEMPLATES = sorted(
    set(files_door.BODY_LIMITS)
    | set(admission.CLIENT_ADMISSION_PATHS)
    | set(gemini.BODY_PATHS)
    | set(FRONT_DOOR_PATHS)
)


def _probes(template: str) -> list[str]:
    # gateway#24: `%0A` arrives decoded; `$` matches before a trailing newline.
    values = ["x", "x/", "/x", "x//y", "x/y/z", "", "/", "x\n", "\n"]
    out = [template]
    for value in values:
        out.append(
            template.replace("{cache_id:path}", value)
            .replace("{model:path}", value)
            .replace("{name:path}", value)
        )
        for parameter in ("{upload_id}", "{video_id}", "{file_id}", "{response_id}", "{model}"):
            out[-1] = out[-1].replace(parameter, "x")
    for path in list(out):
        out.append(path + "/")
        out.append(path.replace("/", "//", 2))
        out.append(path + "\n")
        out.append(path + "/\n")
        out.append(path + "\n\n")
    return [p for p in out if "{" not in p]


@pytest.mark.parametrize("template", TEMPLATES)
def test_the_matcher_agrees_with_starlette_on_trailing_and_doubled_slashes(template: str) -> None:
    """And on a trailing newline (gateway#24)."""
    regex, _, _ = compile_path(template)
    disagreements = [
        path
        for path in _probes(template)
        if door_paths.matches(path, [template]) != bool(regex.match(path))
    ]
    assert not disagreements, f"{template}: starlette and door_paths differ on {disagreements}"


def test_a_patch_to_a_trailing_or_doubled_slash_is_bounded_too(setup, gstore, monkeypatch) -> None:
    app, *_ = setup
    for path in ("/v1beta/cachedContents/{cache_id:path}", "/v1/cachedContents/{cache_id:path}"):
        monkeypatch.setitem(files_door.BODY_LIMITS, path, 10)
    key = _key(setup)
    big = b'{"ttl": "60s", "padding": "' + b"x" * 40 + b'"}'
    with TestClient(app) as c:
        for path in (
            "/v1/cachedContents/cachedContents/abc/",
            "/v1beta/cachedContents//abc",
            "/v1/cachedContents/abc/",
        ):
            refused = c.patch(path, headers=key, content=big)
            assert refused.status_code == 413, (path, refused.status_code, refused.text)
            assert refused.json()["error"]["status"] == "INVALID_ARGUMENT"


def test_the_limit_it_names_is_the_one_it_enforced(setup, gstore) -> None:
    app, *_ = setup
    key = _key(setup)
    with TestClient(app) as c:
        over = c.patch(
            "/v1/cachedContents/abc",
            headers=key,
            content=b'{"ttl": "60s", "padding": "' + b"x" * (1024 * 1024) + b'"}',
        )
        assert over.status_code == 413
        message = over.json()["error"]["message"]
        assert "1 MiB" in message and "16 MiB" not in message and "chunks" not in message, message
        # A chunk keeps the words about chunks.
        address = _start(c, key)
        chunk = c.post(
            address,
            headers={"x-goog-upload-command": "upload"},
            content=b"x" * (16 * 1024 * 1024 + 1),
        )
        assert chunk.status_code == 413 and "16 MiB" in chunk.json()["error"]["message"]
        # OpenAI's JSON-only upload start says its own limit, not the file one.
        start = c.post(
            "/v1/uploads",
            headers=_bearer(setup),
            content=b'{"filename": "' + b"x" * (1024 * 1024 + 8) + b'"}',
        )
        assert start.status_code == 413
        assert "1 MiB" in start.json()["error"]["message"]


# --------------------------------------------------------------------------- #
# S1: a cache is no file on OpenAI's or Anthropic's door
# --------------------------------------------------------------------------- #


def test_a_cache_is_no_such_file_on_the_other_two_doors(setup, gstore) -> None:
    app, _, _, _, bearer, _ = setup
    key = _key(setup)
    anthropic = {
        "x-api-key": bearer["Authorization"].split()[1],
        "anthropic-version": "2023-06-01",
    }
    with TestClient(app) as c:
        cache = c.post("/v1/cachedContents", headers=key, json=CACHE).json()
        ident = cache["name"].removeprefix("cachedContents/")
        for headers in (bearer, anthropic):
            assert c.get(f"/v1/files/{ident}", headers=headers).status_code == 404
            assert c.get(f"/v1/files/{ident}/content", headers=headers).status_code == 404
            assert c.delete(f"/v1/files/{ident}", headers=headers).status_code == 404
            missing = c.get("/v1/files/file-" + "0" * 24, headers=headers)
            there = c.get(f"/v1/files/{ident}", headers=headers)
            assert there.status_code == missing.status_code == 404
        assert ident in gstore.files, "a Files door deleted a cache"
        assert c.get(f"/v1/cachedContents/{ident}", headers=key).status_code == 200


# --------------------------------------------------------------------------- #
# S2: the cache's media type is not for a client to choose
# --------------------------------------------------------------------------- #


def test_no_door_lets_a_client_choose_the_cache_media_type(setup, gstore) -> None:
    app, _, _, _, bearer, _ = setup
    key = _key(setup)
    with TestClient(app) as c:
        for media in (CACHE_MIME, CACHE_MIME.upper(), CACHE_MIME + "; charset=utf-8"):
            multipart = c.post(
                "/v1/files",
                files={"file": ("x.json", b"{}", media)},
                data={"purpose": "user_data"},
                headers=bearer,
            )
            assert multipart.status_code == 400, (media, multipart.text)
            assert "mime" in multipart.text.lower() or "media" in multipart.text.lower()
            upload = c.post(
                "/v1/uploads",
                headers=bearer,
                json={"filename": "x", "purpose": "user_data", "bytes": 2, "mime_type": media},
            )
            assert upload.status_code == 400, (media, upload.text)
            start = c.post(
                "/upload/v1/files",
                headers={
                    **key,
                    **START,
                    "x-goog-upload-header-content-type": media,
                    "x-goog-upload-header-content-length": "2",
                },
                json={"file": {}},
            )
            assert start.status_code == 400, (media, start.text)
            assert start.json()["error"]["status"] == "INVALID_ARGUMENT"
            by_file = c.post(
                "/upload/v1/files",
                headers={
                    k: v
                    for k, v in {**key, **START, "x-goog-upload-header-content-length": "2"}.items()
                    if k != "x-goog-upload-header-content-type"
                },
                json={"file": {"mime_type": media}},
            )
            assert by_file.status_code == 400, (media, by_file.text)
        assert not [f for f in gstore.files.values() if f["mimeType"] == CACHE_MIME]


@pytest.mark.parametrize(
    "stored",
    [b"[1,2]", b'{"model": "models/allowed", "contents": 5}', b"not json", b'"text"'],
)
def test_a_cache_body_that_is_not_a_cache_is_a_400_not_a_500(setup, gstore, reader, stored) -> None:
    app, *_ = setup
    key = _key(setup)
    ident = _plant(gstore, stored)
    with TestClient(app) as c:
        answer = _generate(c, key, [{"text": "x"}], cachedContent=f"cachedContents/{ident}")
        assert answer.status_code in (400, 502), (stored, answer.status_code, answer.text)
        assert answer.status_code != 500
        assert answer.json()["error"]["status"] in ("INVALID_ARGUMENT", "BAD_GATEWAY", "INTERNAL")


def test_request_contents_that_are_not_a_list_with_a_cache_are_a_400(setup, gstore, reader) -> None:
    app, *_ = setup
    key = _key(setup)
    with TestClient(app) as c:
        cache = c.post("/v1/cachedContents", headers=key, json=CACHE).json()
        answer = c.post(
            "/v1beta/models/allowed:generateContent",
            headers=key,
            json={"contents": 5, "cachedContent": cache["name"]},
        )
        assert answer.status_code == 400, answer.text
        assert "contents" in answer.json()["error"]["message"]


def test_a_bad_content_is_named_at_the_requests_own_index(setup, gstore, reader) -> None:
    app, *_ = setup
    key = _key(setup)
    with TestClient(app) as c:
        cache = c.post("/v1/cachedContents", headers=key, json=CACHE).json()
        answer = c.post(
            "/v1beta/models/allowed:generateContent",
            headers=key,
            json={
                "contents": [{"parts": [{"text": "fine"}]}, {"parts": [{"surprise": 1}]}],
                "cachedContent": cache["name"],
            },
        )
        assert answer.status_code == 400, answer.text
        message = answer.json()["error"]["message"]
        assert "contents[1]" in message, message
        assert "contents[2]" not in message, message
        plain = c.post(
            "/v1beta/models/allowed:generateContent",
            headers=key,
            json={"contents": [{"parts": [{"text": "fine"}]}, {"parts": [{"surprise": 1}]}]},
        )
        assert "contents[1]" in plain.json()["error"]["message"]


# --------------------------------------------------------------------------- #
# S3: the chunk address is signed
# --------------------------------------------------------------------------- #


class _Counting:
    """The store's transport, counting what it was asked."""

    def __init__(self, inner: httpx.MockTransport) -> None:
        self.inner = inner
        self.calls: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(f"{request.method} {request.url.path}")
        return await self.inner.handle_async_request(request)

    async def aclose(self) -> None:
        return None


def _start(c: TestClient, key: dict[str, str]) -> str:
    start = c.post(
        "/upload/v1/files",
        headers={**key, **START, "x-goog-upload-header-content-length": "3"},
        json={"file": {}},
    )
    assert start.status_code == 200, start.text
    return start.headers["x-goog-upload-url"].removeprefix("http://testserver")


def _b64(text: bytes) -> str:
    return base64.urlsafe_b64encode(text).decode().rstrip("=")


def test_an_address_the_gateway_did_not_sign_never_reaches_the_store(setup, gstore) -> None:
    app, *_ = setup
    key = _key(setup)
    counting = _Counting(app.state.store_transport)
    app.state.store_transport = counting
    with TestClient(app) as c:
        path = _start(c, key)
        token = path.split("upload_id=")[1].split("&")[0]
        store_id, owner, mac = token.split(".")
        asked = len(counting.calls)
        forged = [
            f"{store_id}.{_b64(b'person:ben')}.{mac}",  # another owner, the same mac
            f"{store_id}.{_b64(b'person:ben')}",  # no mac
            f"{store_id}.{owner}.{_b64(b'x' * 32)}",  # a mac that is not this pair's
            f"{store_id}.{_b64('person:ädä'.encode())}.{mac}",  # not ASCII
            f"{store_id}.{_b64(b'person:ben' + chr(13).encode() + chr(10).encode() + b'X: y')}.{mac}",
            f"upload_{'0' * 24}.{owner}.{mac}",  # another upload, this owner's mac
            f"..{mac}",
            f"{store_id}.{owner}.{mac}.extra",
            f"../x.{owner}.{mac}",
            "x" * 500,
        ]
        for token in forged:
            refused = c.post(
                f"/upload/v1/files?upload_id={token}",
                headers={"x-goog-upload-command": "upload, finalize"},
                content=b"abc",
            )
            assert refused.status_code == 404, (token, refused.status_code, refused.text)
            assert refused.json()["error"]["status"] == "NOT_FOUND"
        assert counting.calls[asked:] == [], counting.calls[asked:]
        # The address the gateway signed still works.
        ok = c.post(path, headers={"x-goog-upload-command": "upload, finalize"}, content=b"abc")
        assert ok.status_code == 200, ok.text


def test_a_forged_chunk_is_refused_before_its_body_is_read(setup, gstore) -> None:
    app, *_ = setup
    key = _key(setup)
    with TestClient(app) as c:
        path = _start(c, key)
        token = path.split("upload_id=")[1].split("&")[0]
        store_id, _, mac = token.split(".")
        # A body past every limit: a signed address would be a 413; a forged one is a 404
        # first, since nothing about the request is trusted until its address is.
        refused = c.post(
            f"/upload/v1/files?upload_id={store_id}.{_b64(b'person:ben')}.{mac}",
            headers={"x-goog-upload-command": "upload"},
            content=b"x" * (16 * 1024 * 1024 + 1),
        )
        assert refused.status_code == 404, refused.status_code


def test_the_signing_key_is_made_once_and_kept_private(setup, gstore, tmp_path) -> None:
    from eugene_plexus_gateway import gemini_files

    path = tmp_path / "gemini-uploads.key"
    first = gemini_files.UploadAddresses(path)
    token = first.issue("upload_" + "a" * 24, "key:k1")
    assert path.is_file()
    again = gemini_files.UploadAddresses(path)
    assert again.read(token) == ("upload_" + "a" * 24, "key:k1")
    other = gemini_files.UploadAddresses(tmp_path / "other.key")
    assert other.read(token) is None


# --------------------------------------------------------------------------- #
# S4: a page is never empty while it claims more
# --------------------------------------------------------------------------- #


def test_an_openai_or_anthropic_list_steps_over_caches(setup, gstore) -> None:
    app, _, _, _, bearer, _ = setup
    key = _key(setup)
    anthropic = {
        "x-api-key": bearer["Authorization"].split()[1],
        "anthropic-version": "2023-06-01",
    }
    with TestClient(app) as c:
        c.post("/v1/cachedContents", headers=key, json=CACHE)
        first = _sdk_upload(c, key, b"one").json()["file"]["name"].removeprefix("files/")
        c.post("/v1/cachedContents", headers=key, json=CACHE)
        second = _sdk_upload(c, key, b"two").json()["file"]["name"].removeprefix("files/")
        c.post("/v1/cachedContents", headers=key, json=CACHE)
        ids = [first, second]
        page = c.get("/v1/files", params={"limit": 1, "order": "asc"}, headers=bearer).json()
        assert [f["id"] for f in page["data"]] == ids[:1] and page["has_more"] is True
        rest = c.get(
            "/v1/files",
            params={"limit": 1, "order": "asc", "after": page["last_id"]},
            headers=bearer,
        ).json()
        assert [f["id"] for f in rest["data"]] == ids[1:] and rest["has_more"] is False
        for params in ({"limit": 1}, {"limit": 1, "after_id": first}):
            page = c.get("/v1/files", params=params, headers=anthropic).json()
            assert len(page["data"]) == 1, page
            assert (page["has_more"] is True) == (not params.get("after_id")), page
        empty_tail = c.get(
            "/v1/files", params={"limit": 1, "after_id": second}, headers=anthropic
        ).json()
        assert empty_tail["data"] == [] and empty_tail["has_more"] is False


# --------------------------------------------------------------------------- #
# the rest
# --------------------------------------------------------------------------- #


def test_the_upload_id_is_never_logged() -> None:
    import logging

    flt = gemini._QueryKeyFilter()
    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        "x",
        1,
        'POST /upload/v1/files?upload_id=upload_abc.cGVyc29u.MAC&upload_protocol=resumable "x"',
        (),
        None,
    )
    flt.filter(record)
    assert "upload_abc" not in record.getMessage() and "MAC" not in record.getMessage()
    assert "upload_protocol=resumable" in record.getMessage()


def test_a_retried_finalize_answers_with_the_finished_file(setup, gstore) -> None:
    app, *_ = setup
    key = _key(setup)
    with TestClient(app) as c:
        path = _start(c, key)
        headers = {"x-goog-upload-command": "upload, finalize", "x-goog-upload-offset": "0"}
        first = c.post(path, headers=headers, content=b"abc")
        assert first.status_code == 200, first.text
        again = c.post(path, headers=headers, content=b"abc")
        assert again.status_code == 200, again.text
        assert again.json()["file"]["name"] == first.json()["file"]["name"]
        assert again.headers["x-goog-upload-status"] == "final"
        assert len(gstore.files) == 1, "a retry made a second file"
        # An empty finalize (no bytes in it) answers the same.
        bare = c.post(path, headers=headers, content=b"")
        assert bare.status_code == 200 and bare.json() == again.json()


def test_an_older_store_is_named_when_it_cannot_do_what_this_gateway_asks(setup, gstore) -> None:
    app, *_ = setup
    key = _key(setup)
    real = gstore.handle

    def older(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api/proxy/store")
        if request.method == "PATCH":
            return httpx.Response(405, json={"detail": "Method Not Allowed"})
        if request.method == "POST" and path.endswith("/complete"):
            return httpx.Response(
                400,
                json={
                    "detail": {
                        "title": "Bad parts",
                        "status": 400,
                        "detail": "partIds: a list of part ids, in order.",
                    }
                },
            )
        return real(request)

    app.state.store_transport = httpx.MockTransport(older)
    with TestClient(app) as c:
        made = c.post("/v1/cachedContents", headers=key, json=CACHE).json()
        ident = made["name"].removeprefix("cachedContents/")
        patched = c.patch(f"/v1/cachedContents/{ident}", headers=key, json={"ttl": "60s"})
        assert patched.status_code == 503, patched.text
        assert "older than this gateway" in patched.json()["error"]["message"]
        assert "update" in patched.json()["error"]["message"]
        path = _start(c, key)
        done = c.post(path, headers={"x-goog-upload-command": "upload, finalize"}, content=b"abc")
        assert done.status_code == 503, done.text
        assert "older than this gateway" in done.json()["error"]["message"]


def test_a_delete_still_reaches_the_store_when_the_look_before_it_finds_nothing(
    setup, gstore
) -> None:
    """The look at a file before deleting it only keeps a cache safe. The store owns who may
    delete what: an id the look cannot see is still the store's to answer (an isolation check
    that breaks the store's delete must be able to see the delete)."""
    app, *_ = setup
    counting = _Counting(app.state.store_transport)
    app.state.store_transport = counting
    ident = "file-" + "d" * 24
    with TestClient(app) as c:
        refused = c.delete(f"/v1/files/{ident}", headers=_bearer(setup))
        assert refused.status_code == 404
    deletes = [call for call in counting.calls if call.startswith("DELETE ")]
    assert deletes == [f"DELETE /api/proxy/store/v1/files/{ident}"], counting.calls


# --------------------------------------------------------------------------- #
# The re-review: the signing key, every refusal's index, a finalize after the file is gone
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "stored",
    [b"", b"\n", b"ab" * 8, b"zz" * 32, b"not hex at all", b"\xff\xfe", ("ab" * 33).encode()],
)
def test_a_signing_key_that_is_not_32_bytes_of_hex_is_made_again(tmp_path, stored, caplog) -> None:
    from eugene_plexus_gateway import gemini_files

    path = tmp_path / "gemini-uploads.key"
    token = gemini_files.UploadAddresses(tmp_path / "other.key").issue(
        "upload_" + "a" * 24, "key:k"
    )
    path.write_bytes(stored)
    with caplog.at_level("WARNING"):
        addresses = gemini_files.UploadAddresses(path)
        fresh = addresses.issue("upload_" + "a" * 24, "key:k")
    assert addresses.read(fresh) == ("upload_" + "a" * 24, "key:k")
    # An address signed under the key that was there is "not found", not a 500.
    assert addresses.read(token) is None
    assert len(bytes.fromhex(path.read_text(encoding="ascii").strip())) == 32
    lines = [r.getMessage() for r in caplog.records if path.name in r.getMessage()]
    assert len(lines) == 1, caplog.text


def test_an_address_from_a_replaced_key_answers_start_again(setup, gstore) -> None:
    app, *_ = setup
    key = _key(setup)
    with TestClient(app) as c:
        path = _start(c, key)
        gemini_keyfile = app.state.gemini_upload_addresses._path
        gemini_keyfile.write_text("not a key", encoding="ascii")
        app.state.gemini_upload_addresses._key = None
        refused = c.post(path, headers={"x-goog-upload-command": "upload, finalize"}, content=b"a")
        assert refused.status_code == 404, refused.text
        assert "start" in refused.json()["error"]["message"].lower()


@pytest.mark.parametrize(
    ("contents", "bad"),
    [
        ([5], 0),
        ([{"parts": [{"text": "ok"}]}, 5], 1),
        (["x"], 0),
        ([{"parts": [{"surprise": 1}]}], 0),
        ([{"parts": [{"text": "ok"}]}, {"parts": [{"surprise": 1}]}], 1),
        ([{"parts": 3}], 0),
    ],
)
def test_every_refusal_names_the_requests_own_index(setup, gstore, contents, bad) -> None:
    app, *_ = setup
    key = _key(setup)
    with TestClient(app) as c:
        cache = c.post("/v1/cachedContents", headers=key, json=CACHE).json()
        before = len(CACHE["contents"])
        answer = c.post(
            "/v1beta/models/allowed:generateContent",
            headers=key,
            json={"contents": contents, "cachedContent": cache["name"]},
        )
        assert answer.status_code == 400, answer.text
        message = answer.json()["error"]["message"]
        assert f"contents[{bad}]" in message or f"contents.{bad}" in message, message
        merged = bad + before
        assert f"contents[{merged}]" not in message, message
        assert f"contents.{merged}" not in message, message


def test_a_finalize_after_the_file_is_gone_is_a_404_saying_so(setup, gstore) -> None:
    app, *_ = setup
    key = _key(setup)
    with TestClient(app) as c:
        path = _start(c, key)
        headers = {"x-goog-upload-command": "upload, finalize"}
        first = c.post(path, headers=headers, content=b"abc")
        assert first.status_code == 200, first.text
        gstore.files.clear()
        gstore.content.clear()
        again = c.post(path, headers=headers, content=b"abc")
        assert again.status_code == 404, again.text
        assert again.json()["error"]["status"] == "NOT_FOUND"
        assert "gone" in again.json()["error"]["message"].lower()


def test_a_store_that_completes_without_a_file_is_a_404_gone_too(setup, gstore) -> None:
    app, *_ = setup
    key = _key(setup)
    real = gstore.handle

    def without_file(request: httpx.Request) -> httpx.Response:
        answer = real(request)
        if request.method == "POST" and request.url.path.endswith("/complete"):
            body = answer.json()
            body.pop("file", None)
            return httpx.Response(answer.status_code, json=body)
        return answer

    app.state.store_transport = httpx.MockTransport(without_file)
    with TestClient(app) as c:
        path = _start(c, key)
        answer = c.post(path, headers={"x-goog-upload-command": "upload, finalize"}, content=b"abc")
        assert answer.status_code == 404, answer.text
        assert "gone" in answer.json()["error"]["message"].lower()


# --------------------------------------------------------------------------- #
# Re-review of gateway#22: a Gemini upload key that cannot be read now
# --------------------------------------------------------------------------- #


def _key_unreadable(app, monkeypatch) -> str:
    """The key file held share-none after a restart: every read fails (EMFILE here)."""
    import errno
    from pathlib import Path

    from eugene_plexus_gateway import gemini_files

    addresses = gemini_files.addresses_of(app)
    keyfile = addresses._path
    addresses._key = None
    real = Path.read_bytes

    def read_bytes(self: Path) -> bytes:
        if self == keyfile:
            raise OSError(errno.EMFILE, "Too many open files")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    return keyfile.name


def _says_key_unavailable(answer, name: str) -> None:
    assert answer.status_code == 503, answer.text
    error = answer.json()["error"]
    assert error["status"] == "UNAVAILABLE", error
    assert name in error["message"], error


@pytest.mark.parametrize("real", [True, False])
def test_a_chunk_when_the_upload_key_cannot_be_read_is_a_503_naming_it(
    setup, gstore, monkeypatch, real, tmp_path
) -> None:
    from eugene_plexus_gateway import gemini_files

    app, *_ = setup
    key = _key(setup)
    forged = gemini_files.UploadAddresses(tmp_path / "other.key").issue(
        "upload_" + "a" * 24, "key:k"
    )
    with TestClient(app) as c:
        path = _start(c, key) if real else f"/upload/v1/files?upload_id={forged}"
        name = _key_unreadable(app, monkeypatch)
        answer = c.post(path, headers={"x-goog-upload-command": "upload, finalize"}, content=b"a")
        _says_key_unavailable(answer, name)


def test_a_start_when_the_upload_key_cannot_be_read_opens_no_upload(
    setup, gstore, monkeypatch
) -> None:
    app, *_ = setup
    key = _key(setup)
    with TestClient(app) as c:
        _start(c, key)
        before = len(gstore.uploads)
        name = _key_unreadable(app, monkeypatch)
        answer = c.post(
            "/upload/v1/files",
            headers={**key, **START, "x-goog-upload-header-content-length": "3"},
            json={"file": {}},
        )
        _says_key_unavailable(answer, name)
        assert len(gstore.uploads) == before
        monkeypatch.undo()
        assert app.state.gemini_upload_addresses._path.read_bytes()  # the key is still there
