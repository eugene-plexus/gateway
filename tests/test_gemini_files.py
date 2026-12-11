"""Row 78: Gemini's Files and cachedContents over the install's store, and fileData and
cachedContent on a generate call.

The store is scripted (`GeminiStore`, over row 53's `FakeStore`); the wire shapes are the ones
google-genai 3.9.0 sent to a capture listener (`docs/design/rows/row-78.md`): a start with
snake_case JSON, chunks with no key at all, and `/v1` paths, not `/v1beta`.
`specs/scripts/row78-gemini-cli-acceptance.py` runs the real stack with the real SDK.
"""

# ruff: noqa: F811  (pytest fixtures are imported, then taken as parameters)

from __future__ import annotations

import base64
import hashlib
import json
import secrets
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from eugene_plexus_gateway._generated.driver_models import Usage
from tests.test_admission import setup  # noqa: F401  (the fixture)
from tests.test_files_door import PDF, FakeStore, _upload, reader  # noqa: F401
from tests.test_person_access import verified

NOW = 1_800_000_000
START = {
    "x-goog-upload-protocol": "resumable",
    "x-goog-upload-command": "start",
    "x-goog-upload-header-content-type": "text/plain",
}


class GeminiStore(FakeStore):
    """`FakeStore` with the two calls row 78 added to the store, and a listing that pages."""

    def handle(self, request: httpx.Request) -> httpx.Response:
        if self.down is not None:
            raise self.down
        path = request.url.path.removeprefix("/api/proxy/store")
        owner = request.headers.get("x-eugene-plexus-owner", "")
        parts = path.strip("/").split("/")
        if request.method == "PATCH" and parts[:2] == ["v1", "files"]:
            found = self.files.get(parts[2])
            if found is None or found["owner"] != owner:
                return self._missing("file", parts[2])
            seconds = json.loads(request.content)["expiresAfterSeconds"]
            found["expiresAt"] = NOW + seconds
            return httpx.Response(200, json=self._public(parts[2]))
        if request.method == "GET" and path == "/v1/files":
            mine = [i for i, f in self.files.items() if f["owner"] == owner]
            after = request.url.params.get("after")
            if after is not None:
                if after not in mine:
                    return self._missing("file", after)
                mine = mine[mine.index(after) + 1 :]
            limit = int(request.url.params.get("limit", "10000"))
            return httpx.Response(
                200,
                json={
                    "data": [self._public(i) for i in mine[:limit]],
                    "hasMore": len(mine) > limit,
                },
            )
        if request.method == "POST" and path.endswith("/parts"):
            upload = self.uploads.get(parts[2])
            if upload is not None and upload["owner"] == owner and upload["status"] != "pending":
                return httpx.Response(
                    400,
                    json={
                        "detail": {
                            "title": "Upload not pending",
                            "status": 400,
                            "detail": f"Upload {parts[2]} is {upload['status']}.",
                        }
                    },
                )
        if request.method == "POST" and path.endswith("/complete"):
            sent = json.loads(request.content or b"{}")
            upload = self.uploads.get(parts[2])
            if upload is None or upload["owner"] != owner:
                return self._missing("upload", parts[2])
            if sent.get("partIds") is None and upload["status"] == "completed":
                if upload["file"] not in self.files:  # the store: only while the file is live
                    return self._missing("file", upload["file"])
                return httpx.Response(200, json=self._upload(parts[2]))
            if sent.get("partIds") is None:
                ids = [p for p, (u, _, _) in self.parts.items() if u == parts[2]]
                if not ids:
                    return httpx.Response(
                        400, json={"detail": {"detail": "The upload has no parts."}}
                    )
                data = b"".join(self.parts[p][2] for p in ids)
                if len(data) != upload["bytes"]:
                    return httpx.Response(
                        400,
                        json={"detail": {"detail": f"The parts are {len(data)} bytes; declared."}},
                    )
                ident = "file-" + secrets.token_hex(12)
                self.files[ident] = {
                    "id": ident,
                    "owner": owner,
                    "filename": upload["filename"],
                    "purpose": upload["purpose"],
                    "bytes": len(data),
                    "mimeType": upload["mimeType"],
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "createdAt": NOW,
                    "status": "processed",
                }
                if upload.get("expiresAfterSeconds"):
                    self.files[ident]["expiresAt"] = NOW + upload["expiresAfterSeconds"]
                self.content[ident] = data
                upload.update(status="completed", file=ident)
                self.owners_seen.append(owner)
                return httpx.Response(200, json=self._upload(parts[2]))
        return super().handle(request)


@pytest.fixture
def gstore(setup, install):
    app = setup[0]
    fake = GeminiStore(app.state.auth_state.service_token)
    app.state.store_transport = httpx.MockTransport(fake.handle)
    return fake


def _key(setup) -> dict[str, str]:
    return {"x-goog-api-key": setup[4]["Authorization"].split()[1]}


def _sdk_upload(c: TestClient, key: dict[str, str], data: bytes, **meta: Any) -> httpx.Response:
    """Exactly what google-genai 3.9.0 sends for `files.upload`: a `start` with the key and
    snake_case JSON, then one `upload, finalize` with no key at all."""
    start = c.post(
        "/upload/v1/files",
        headers={
            **key,
            **START,
            "x-goog-upload-header-content-length": str(len(data)),
            "x-goog-upload-file-name": "notes.txt",
        },
        json={"file": {"mime_type": "text/plain", "size_bytes": len(data), **meta}},
    )
    assert start.status_code == 200, start.text
    assert start.headers["x-goog-upload-status"] == "active"
    url = start.headers["x-goog-upload-url"]
    assert url.startswith("http://testserver/upload/v1/files?upload_id=")
    return c.post(
        url.removeprefix("http://testserver"),
        headers={
            "x-goog-upload-command": "upload, finalize",
            "x-goog-upload-offset": "0",
            "content-type": "application/json",
        },
        content=data,
    )


def test_one_file_in_three_shapes_through_the_sdks_own_upload(setup, gstore) -> None:
    app, _, _, _, bearer, _ = setup
    key = _key(setup)
    with TestClient(app) as c:
        done = _sdk_upload(c, key, b"hello world", display_name="Pretty")
        assert done.status_code == 200, done.text
        assert done.headers["x-goog-upload-status"] == "final"
        file = done.json()["file"]
        ident = file["name"].removeprefix("files/")
        assert ident.startswith("file-")
        assert file["displayName"] == "Pretty" and file["mimeType"] == "text/plain"
        assert file["sizeBytes"] == "11" and file["state"] == "ACTIVE"
        assert file["uri"] == f"http://testserver/v1/files/{ident}"
        assert (
            file["sha256Hash"]
            == base64.b64encode(hashlib.sha256(b"hello world").hexdigest().encode()).decode()
        )
        # 48 hours, as Gemini keeps a file.
        assert file["expirationTime"] == "2027-01-17T08:00:00Z"
        assert file["createTime"] == "2027-01-15T08:00:00Z"

        # The v1 path the SDK sends, with its key: Gemini's shape. With a bearer: OpenAI's.
        assert c.get(f"/v1/files/{ident}", headers=key).json() == file
        assert c.get(f"/v1beta/files/{ident}", headers=key).json()["name"] == file["name"]
        openai = c.get(f"/v1/files/{ident}", headers=bearer).json()
        assert openai["object"] == "file" and openai["bytes"] == 11
        # A file made through OpenAI's door is Gemini's too.
        theirs = _upload(c, bearer, PDF).json()["id"]
        listed = c.get("/v1/files", params={"pageSize": 5}, headers=key).json()
        assert [f["name"] for f in listed["files"]] == [f"files/{ident}", f"files/{theirs}"]
        assert "nextPageToken" not in listed
        assert "expirationTime" not in listed["files"][1]
        assert len(c.get("/v1/files", headers=bearer).json()["data"]) == 2

        assert c.delete(f"/v1/files/{ident}", headers=key).json() == {}
        gone = c.get(f"/v1/files/{ident}", headers=key)
        assert gone.status_code == 404 and gone.json()["error"]["status"] == "NOT_FOUND"
        assert c.get(f"/v1/files/{ident}", headers=bearer).status_code == 404


def test_chunks_are_joined_in_order_and_listing_pages(setup, gstore) -> None:
    app, *_ = setup
    key = _key(setup)
    with TestClient(app) as c:
        start = c.post(
            "/upload/v1beta/files",
            headers={**key, **START, "x-goog-upload-header-content-length": "10"},
            json={"file": {"displayName": "big.txt"}},
        )
        assert start.status_code == 200, start.text
        path = start.headers["x-goog-upload-url"].removeprefix("http://testserver")
        assert path.startswith("/upload/v1beta/files?")
        first = c.post(
            path,
            headers={"x-goog-upload-command": "upload", "x-goog-upload-offset": "0"},
            content=b"abcd",
        )
        assert first.status_code == 200 and first.headers["x-goog-upload-status"] == "active"
        final = c.post(
            path,
            headers={"x-goog-upload-command": "upload, finalize", "x-goog-upload-offset": "4"},
            content=b"efghij",
        )
        assert final.status_code == 200, final.text
        ident = final.json()["file"]["name"].removeprefix("files/")
        assert gstore.content[ident] == b"abcdefghij"
        for n in range(3):
            assert _sdk_upload(c, key, b"x" * (n + 1)).status_code == 200
        one = c.get("/v1beta/files", params={"pageSize": 2}, headers=key).json()
        assert len(one["files"]) == 2 and one["nextPageToken"]
        two = c.get(
            "/v1beta/files", params={"pageSize": 2, "pageToken": one["nextPageToken"]}, headers=key
        ).json()
        assert len(two["files"]) == 2 and "nextPageToken" not in two
        names = [f["name"] for f in one["files"] + two["files"]]
        assert len(set(names)) == 4
        bad = c.get("/v1beta/files", params={"pageToken": "nonsense"}, headers=key)
        assert bad.status_code == 400 and "pageToken" in bad.json()["error"]["message"]


def test_a_chunk_is_the_owner_its_address_names_and_nobody_elses(setup, gstore) -> None:
    app, authority, *_ = setup
    verified(authority, person="ada")
    app.state.client_key_guard = authority.as_guard(ttl_seconds=0)
    key = {**_key(setup), "X-Eugene-Person-Token": "PRIVATE_PROOF"}
    with TestClient(app) as c:
        start = c.post(
            "/upload/v1/files",
            headers={**key, **START, "x-goog-upload-header-content-length": "3"},
            json={"file": {}},
        )
        assert start.status_code == 200, start.text
        assert gstore.owners_seen[-1] == "person:ada"
        path = start.headers["x-goog-upload-url"].removeprefix("http://testserver")
        store_id, _, _ = path.split("upload_id=")[1].split("&")[0].partition(".")
        ben = base64.urlsafe_b64encode(b"person:ben").decode().rstrip("=")
        forged = (
            path.split("upload_id=")[0] + f"upload_id={store_id}.{ben}&upload_protocol=resumable"
        )
        refused = c.post(
            forged, headers={"x-goog-upload-command": "upload, finalize"}, content=b"abc"
        )
        assert refused.status_code == 404 and refused.json()["error"]["status"] == "NOT_FOUND"
        for broken in ("nonsense", f"{store_id}", f"{store_id}.%%%"):
            odd = c.post(
                f"/upload/v1/files?upload_id={broken}",
                headers={"x-goog-upload-command": "upload, finalize"},
                content=b"abc",
            )
            assert odd.status_code == 404, broken
        ok = c.post(path, headers={"x-goog-upload-command": "upload, finalize"}, content=b"abc")
        assert ok.status_code == 200, ok.text
        ident = ok.json()["file"]["name"].removeprefix("files/")

        # Ben, with a key of his own, finds nothing of Ada's, and nothing differently.
        verified(authority, person="ben")
        app.state.client_key_guard = authority.as_guard(ttl_seconds=0)
        his = {**_key(setup), "X-Eugene-Person-Token": "PRIVATE_PROOF"}
        missing = "file-" + "0" * 24
        for method in ("GET", "DELETE"):
            hers = c.request(method, f"/v1/files/{ident}", headers=his)
            none = c.request(method, f"/v1/files/{missing}", headers=his)
            assert hers.status_code == none.status_code == 404
            assert hers.text.replace(ident, "X") == none.text.replace(missing, "X")
        assert c.get("/v1/files", headers=his).json() == {"files": []}
        assert (
            c.get(f"/v1/files/{ident}", headers={**his, "x-goog-api-key": "nope"}).status_code
            == 401
        )


def test_a_start_names_what_it_refuses(setup, gstore) -> None:
    app, *_ = setup
    key = _key(setup)
    with TestClient(app) as c:
        base = {**key, **START, "x-goog-upload-header-content-length": "3"}

        def start(headers: dict[str, str] | None = None, **kw: Any) -> httpx.Response:
            return c.post("/upload/v1/files", headers={**base, **(headers or {})}, **kw)

        named = start(json={"file": {"name": "files/mine"}})
        assert named.status_code == 400 and "file.name" in named.json()["error"]["message"]
        multi = start({"x-goog-upload-protocol": "multipart"}, json={})
        assert multi.status_code == 400 and "multipart" in multi.json()["error"]["message"]
        empty = start({"x-goog-upload-header-content-length": "0"}, json={})
        assert empty.status_code == 400 and "1 byte" in empty.json()["error"]["message"]
        signed = start(json={}).headers["x-goog-upload-url"]
        query = c.post(
            signed.removeprefix("http://testserver"),
            headers={"x-goog-upload-command": "query"},
        )
        assert query.status_code == 400 and "query" in query.json()["error"]["message"]
        nokey = c.post(
            "/upload/v1/files",
            headers={k: v for k, v in base.items() if k != "x-goog-api-key"},
            json={},
        )
        assert nokey.status_code == 401 and nokey.json()["error"]["status"] == "UNAUTHENTICATED"
        assert "x-goog-api-key" in nokey.json()["error"]["message"]
        # Sent short, the store says the numbers.
        opened = start(json={})
        path = opened.headers["x-goog-upload-url"].removeprefix("http://testserver")
        short = c.post(path, headers={"x-goog-upload-command": "upload, finalize"}, content=b"ab")
        assert short.status_code == 400 and "declared" in short.json()["error"]["message"]


def test_a_chunk_past_the_limit_is_refused_in_gemini_words(setup, gstore, monkeypatch) -> None:
    from eugene_plexus_gateway import files_door

    app, *_ = setup
    with TestClient(app) as c:
        started = c.post(
            "/upload/v1/files",
            headers={**_key(setup), **START, "x-goog-upload-header-content-length": "3"},
            json={"file": {}},
        )
        address = started.headers["x-goog-upload-url"].removeprefix("http://testserver")
        monkeypatch.setitem(files_door.BODY_LIMITS, "/upload/v1/files", 10)
        refused = c.post(
            address,
            headers={"x-goog-upload-command": "upload"},
            content=b"x" * 11,
        )
        assert refused.status_code == 413
        assert refused.json()["error"]["status"] == "INVALID_ARGUMENT"
        assert "exceeds" in refused.json()["error"]["message"]


def test_a_cache_patch_body_has_a_limit_too(setup, gstore, monkeypatch) -> None:
    from eugene_plexus_gateway import files_door

    app, *_ = setup
    # Every body-taking verb is bounded, not only POST (test_door_audit reads the routes).
    for path in ("/v1beta/cachedContents/{cache_id:path}", "/v1/cachedContents/{cache_id:path}"):
        assert path in files_door.BODY_LIMITS, path
        monkeypatch.setitem(files_door.BODY_LIMITS, path, 10)
    with TestClient(app) as c:
        refused = c.patch(
            "/v1/cachedContents/cachedContents/abc",
            headers=_key(setup),
            content=b'{"ttl": "60s", "padding": "' + b"x" * 20 + b'"}',
        )
        assert refused.status_code == 413
        assert refused.json()["error"]["status"] == "INVALID_ARGUMENT"


def test_the_store_being_down_is_a_503_that_names_the_cause(setup, gstore) -> None:
    app, *_ = setup
    key = _key(setup)
    gstore.down = httpx.ConnectError("[Errno 111] Connection refused")
    with TestClient(app) as c:
        for answer in (
            c.get("/v1beta/files", headers=key),
            c.get("/v1/cachedContents", headers=key),
            c.post(
                "/upload/v1/files",
                headers={**key, **START, "x-goog-upload-header-content-length": "3"},
                json={},
            ),
        ):
            assert answer.status_code == 503
            error = answer.json()["error"]
            assert error["status"] == "UNAVAILABLE" and "Connection refused" in error["message"]


# --------------------------------------------------------------------------- #
# fileData
# --------------------------------------------------------------------------- #


def _generate(
    c: TestClient, key: dict[str, str], parts: list[dict], **extra: Any
) -> httpx.Response:
    return c.post(
        "/v1beta/models/allowed:generateContent",
        headers=key,
        json={"contents": [{"role": "user", "parts": parts}], **extra},
    )


def test_file_data_reads_the_callers_own_file_in_both_spellings(setup, gstore, reader) -> None:
    app, *_ = setup
    key = _key(setup)
    with TestClient(app) as c:
        note = _sdk_upload(c, key, b"the quartz otter keeps the ledger", display_name="otter.txt")
        file = note.json()["file"]
        pdf = _upload(c, setup[4], PDF).json()["id"]
        # What google-genai 3.9.0 sends for Part.from_uri, then the camelCase spelling.
        for data in (
            {"file_uri": file["uri"], "mime_type": "text/plain"},
            {"fileUri": file["name"], "mimeType": "text/plain"},
        ):
            answer = _generate(c, key, [{"text": "Summarize"}, {"fileData": data}])
            assert answer.status_code == 200, answer.text
            sent = reader.calls[-1].model_dump_json()
            assert "the quartz otter keeps the ledger" in sent and "otter.txt" in sent
            assert "fileData" not in sent and file["name"] not in sent
        again = _generate(
            c,
            key,
            [
                {
                    "fileData": {
                        "file_uri": f"https://generativelanguage.googleapis.com/v1beta/files/{pdf}"
                    }
                }
            ],
        )
        assert again.status_code == 200, again.text
        assert "data:application/pdf;base64," + base64.b64encode(PDF).decode() in (
            reader.calls[-1].model_dump_json()
        )


def test_file_data_refuses_another_owners_file_and_other_addresses(setup, gstore, reader) -> None:
    app, authority, *_ = setup
    verified(authority, person="ada")
    app.state.client_key_guard = authority.as_guard(ttl_seconds=0)
    ada = {**_key(setup), "X-Eugene-Person-Token": "PRIVATE_PROOF"}
    with TestClient(app) as c:
        ident = _sdk_upload(c, ada, b"private").json()["file"]["name"]
        verified(authority, person="ben")
        app.state.client_key_guard = authority.as_guard(ttl_seconds=0)
        ben = {**_key(setup), "X-Eugene-Person-Token": "PRIVATE_PROOF"}
        before = len(reader.calls)
        hers = _generate(c, ben, [{"fileData": {"fileUri": ident}}])
        none = _generate(c, ben, [{"fileData": {"fileUri": "files/" + "0" * 30}}])
        assert hers.status_code == none.status_code == 404
        assert hers.json()["error"]["status"] == "NOT_FOUND"
        assert hers.text.replace(ident.removeprefix("files/"), "X") == none.text.replace(
            "0" * 30, "X"
        )
        elsewhere = _generate(
            c, ben, [{"fileData": {"fileUri": "https://www.youtube.com/watch?v=x"}}]
        )
        assert elsewhere.status_code == 400
        assert "fileUri" in elsewhere.json()["error"]["message"]
        both = _generate(c, ben, [{"fileData": {"fileUri": "files/a", "file_uri": "files/b"}}])
        assert both.status_code == 400 and "file_uri" in both.json()["error"]["message"]
        assert len(reader.calls) == before


# --------------------------------------------------------------------------- #
# inlineData and signatures, as the current SDK and CLI send them
# --------------------------------------------------------------------------- #


def test_inline_data_accepts_the_sdks_snake_case_mime_type(setup, gstore, reader) -> None:
    import io

    from PIL import Image

    picture = io.BytesIO()
    Image.new("RGB", (2, 2), "red").save(picture, format="PNG")
    app, *_ = setup
    with TestClient(app) as c:
        data = base64.b64encode(picture.getvalue()).decode()
        ok = _generate(c, _key(setup), [{"inlineData": {"data": data, "mime_type": "image/png"}}])
        assert ok.status_code == 200, ok.text
        both = _generate(
            c,
            _key(setup),
            [{"inlineData": {"data": data, "mime_type": "image/png", "mimeType": "image/jpeg"}}],
        )
        assert both.status_code == 400 and "mime_type" in both.json()["error"]["message"]
        none = _generate(c, _key(setup), [{"inlineData": {"data": data}}])
        assert none.status_code == 400 and "mimeType" in none.json()["error"]["message"]


def test_thought_signatures_as_the_cli_and_sdk_return_them_do_not_fail_a_turn(
    setup,
    gstore,
    reader,
) -> None:
    """Measured: Gemini CLI 0.73.0 returns a signature it was given unchanged on the
    functionCall part, and sends the literal `skip_thought_signature_validator` when it was
    given none; google-genai 3.9.0 sends the bytes it holds as base64."""
    app, *_ = setup
    key = _key(setup)
    with TestClient(app) as c:
        for signature in ("skip_thought_signature_validator", "U0lH", "SIG-CALL"):
            turns = [
                {"role": "user", "parts": [{"text": "List the files"}]},
                {
                    "role": "model",
                    "parts": [
                        {"text": "thinking", "thought": True, "thoughtSignature": signature},
                        {
                            "functionCall": {"id": "call-1", "name": "list_directory", "args": {}},
                            "thoughtSignature": signature,
                        },
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "id": "call-1",
                                "name": "list_directory",
                                "response": {"output": "a.txt"},
                            }
                        }
                    ],
                },
            ]
            answer = c.post(
                "/v1beta/models/allowed:streamGenerateContent",
                params={"alt": "sse"},
                headers=key,
                json={
                    "contents": turns,
                    "tools": [{"functionDeclarations": [{"name": "list_directory"}]}],
                },
            )
            assert answer.status_code == 200, answer.text
            assert "thoughtSignature" in answer.headers["x-eugene-plexus-ignored-settings"]
            roles = [m.role for m in reader.calls[-1].messages]
            assert roles[-2:] == ["assistant", "tool"]


# --------------------------------------------------------------------------- #
# cachedContents
# --------------------------------------------------------------------------- #

CACHE = {
    "model": "models/allowed",
    "displayName": "The ledger",
    "ttl": "300s",
    "contents": [{"role": "user", "parts": [{"text": "CACHED-CONTEXT " * 20}]}],
    "systemInstruction": {"parts": [{"text": "Answer as the ledger."}]},
}


def test_a_cache_is_a_store_file_with_the_ttl_as_its_end(setup, gstore) -> None:
    app, _, _, _, bearer, _ = setup
    key = _key(setup)
    with TestClient(app) as c:
        made = c.post("/v1/cachedContents", headers=key, json=CACHE)
        assert made.status_code == 200, made.text
        cache = made.json()
        ident = cache["name"].removeprefix("cachedContents/")
        assert ident in gstore.files and gstore.files[ident]["owner"] == "key:key-1"
        assert cache["model"] == "models/allowed" and cache["displayName"] == "The ledger"
        assert cache["expireTime"] == "2027-01-15T08:05:00Z"
        assert "usageMetadata" not in cache and "updateTime" not in cache
        assert gstore.files[ident]["expiresAt"] == NOW + 300
        assert json.loads(gstore.content[ident])["contents"][0]["parts"][0]["text"].startswith(
            "CACHED-CONTEXT"
        )

        assert c.get(f"/v1beta/cachedContents/{ident}", headers=key).json() == cache
        assert c.get(f"/v1/cachedContents/cachedContents/{ident}", headers=key).status_code == 200
        listed = c.get("/v1/cachedContents", params={"pageSize": 5}, headers=key).json()
        assert listed == {"cachedContents": [cache]}

        # No Files door shows it: not Gemini's, OpenAI's, or the file's own read by id.
        plain = _sdk_upload(c, key, b"a plain file").json()["file"]
        assert [f["name"] for f in c.get("/v1/files", headers=key).json()["files"]] == [
            plain["name"]
        ]
        assert [f["id"] for f in c.get("/v1/files", headers=bearer).json()["data"]] == [
            plain["name"].removeprefix("files/")
        ]
        assert c.get(f"/v1/files/{ident}", headers=key).status_code == 404
        assert c.delete(f"/v1beta/files/{ident}", headers=key).status_code == 404
        # ...nor OpenAI's, by id, by content, or to delete (a Bearer, not the Gemini key).
        assert c.get(f"/v1/files/{ident}", headers=bearer).status_code == 404
        assert c.get(f"/v1/files/{ident}/content", headers=bearer).status_code == 404
        assert c.delete(f"/v1/files/{ident}", headers=bearer).status_code == 404
        assert ident in gstore.files
        # And a plain file is no cache.
        assert (
            c.get(
                f"/v1/cachedContents/{plain['name'].removeprefix('files/')}", headers=key
            ).status_code
            == 404
        )

        # The ttl moves the file's end; the cache keeps its name.
        patched = c.patch(f"/v1/cachedContents/{ident}", headers=key, json={"ttl": "600s"})
        assert patched.status_code == 200, patched.text
        assert patched.json()["name"] == cache["name"]
        assert patched.json()["expireTime"] == "2027-01-15T08:10:00Z"
        assert gstore.files[ident]["expiresAt"] == NOW + 600
        until = c.patch(
            f"/v1/cachedContents/{ident}", headers=key, json={"expireTime": "2099-01-01T00:00:00Z"}
        )
        assert until.status_code == 400 and "30 days" in until.json()["error"]["message"]
        assert c.patch(f"/v1/cachedContents/{ident}", headers=key, json={}).status_code == 400

        assert c.delete(f"/v1beta/cachedContents/{ident}", headers=key).json() == {}
        assert ident not in gstore.files
        assert c.get(f"/v1/cachedContents/{ident}", headers=key).status_code == 404


def test_a_cache_names_what_it_refuses(setup, gstore) -> None:
    app, *_ = setup
    key = _key(setup)
    with TestClient(app) as c:

        def make(**changes: Any) -> httpx.Response:
            return c.post("/v1/cachedContents", headers=key, json={**CACHE, **changes})

        assert make(ttl="soon").status_code == 400
        both = make(expireTime="2099-01-01T00:00:00Z")
        assert both.status_code == 400 and "ttl" in both.json()["error"]["message"]
        late = make(ttl="9999999999s")
        assert late.status_code == 400 and "30 days" in late.json()["error"]["message"]
        assert make(ttl="0s").status_code == 400
        empty = c.post("/v1/cachedContents", headers=key, json={"model": "models/allowed"})
        assert empty.status_code == 400 and "contents" in empty.json()["error"]["message"]
        odd = make(surprise=True)
        assert odd.status_code == 400 and "surprise" in odd.json()["error"]["message"]
        long = make(displayName="x" * 129)
        assert long.status_code == 400 and "displayName" in long.json()["error"]["message"]
        # With no ttl the cache lives an hour.
        made = c.post(
            "/v1/cachedContents", headers=key, json={k: v for k, v in CACHE.items() if k != "ttl"}
        )
        assert made.json()["expireTime"] == "2027-01-15T09:00:00Z"
        # A file named in it is read from the caller's own files and kept inline.
        file = _sdk_upload(c, key, b"in the cache").json()["file"]
        with_file = make(contents=[{"parts": [{"fileData": {"file_uri": file["uri"]}}]}])
        assert with_file.status_code == 200, with_file.text
        kept = json.loads(gstore.content[with_file.json()["name"].removeprefix("cachedContents/")])
        assert "in the cache" in kept["contents"][0]["parts"][0]["text"]
        gone = make(contents=[{"parts": [{"fileData": {"file_uri": "files/" + "0" * 30}}]}])
        assert gone.status_code == 404


def test_a_generate_call_uses_its_cache_and_reports_only_what_the_engine_counted(
    setup,
    gstore,
) -> None:
    from eugene_plexus_gateway._generated.driver_models import BackendKind
    from tests.conftest import make_routing_table
    from tests.test_attachments import Takes

    app, *_ = setup
    key = _key(setup)
    # A backend that can count a prompt, so a count with a cache is checked too.
    counting = Takes("file", "image", name="counting", model_id="allowed")
    counting.backend = BackendKind.gemini_api
    counting.prompt_tokens = 99
    app.state.routing = make_routing_table(counting)
    with TestClient(app) as c:
        cache = c.post("/v1/cachedContents", headers=key, json=CACHE).json()
        counting.usage = Usage(promptTokens=40, completionTokens=2, totalTokens=42)
        used = _generate(c, key, [{"text": "What is in the ledger?"}], cachedContent=cache["name"])
        assert used.status_code == 200, used.text
        messages = counting.calls[-1].messages
        assert [m.role for m in messages] == ["system", "user", "user"]
        assert messages[0].content == "Answer as the ledger."
        assert "CACHED-CONTEXT" in messages[1].content
        assert messages[2].content == "What is in the ledger?"
        # Naming a cache is not a cache hit: no count the engine did not give.
        assert "cachedContentTokenCount" not in used.json()["usageMetadata"]
        counting.usage = Usage(
            promptTokens=40, completionTokens=2, totalTokens=42, cachedPromptTokens=32
        )
        hit = _generate(c, key, [{"text": "Again"}], cachedContent=cache["name"])
        assert hit.json()["usageMetadata"]["cachedContentTokenCount"] == 32

        # The cache's contents and the request's; the cache's system text, not the request's.
        conflict = _generate(
            c,
            key,
            [{"text": "x"}],
            cachedContent=cache["name"],
            systemInstruction={"parts": [{"text": "Another."}]},
        )
        assert conflict.status_code == 400
        assert "systemInstruction" in conflict.json()["error"]["message"]
        # A count uses it too.
        counted = c.post(
            "/v1beta/models/allowed:countTokens",
            headers=key,
            json={
                "generateContentRequest": {
                    "contents": [{"parts": [{"text": "q"}]}],
                    "cachedContent": cache["name"],
                }
            },
        )
        assert counted.status_code == 200 and counted.json() == {"totalTokens": 99}, counted.text
        assert "CACHED-CONTEXT" in counting.count_calls[-1].messages[1].content

        other = c.post(
            "/v1/cachedContents", headers=key, json={**CACHE, "model": "models/someone-else"}
        ).json()
        wrong = _generate(c, key, [{"text": "x"}], cachedContent=other["name"])
        assert wrong.status_code == 400 and "someone-else" in wrong.json()["error"]["message"]
        missing = _generate(c, key, [{"text": "x"}], cachedContent="cachedContents/" + "0" * 30)
        assert missing.status_code == 404
        malformed = _generate(c, key, [{"text": "x"}], cachedContent="elsewhere/xyz")
        assert (
            malformed.status_code == 400 and "cachedContent" in malformed.json()["error"]["message"]
        )


def test_a_cache_is_its_owners_alone(setup, gstore, reader) -> None:
    app, authority, *_ = setup
    verified(authority, person="ada")
    app.state.client_key_guard = authority.as_guard(ttl_seconds=0)
    ada = {**_key(setup), "X-Eugene-Person-Token": "PRIVATE_PROOF"}
    with TestClient(app) as c:
        cache = c.post("/v1/cachedContents", headers=ada, json=CACHE).json()
        assert gstore.files[cache["name"].removeprefix("cachedContents/")]["owner"] == "person:ada"
        verified(authority, person="ben")
        app.state.client_key_guard = authority.as_guard(ttl_seconds=0)
        ben = {**_key(setup), "X-Eugene-Person-Token": "PRIVATE_PROOF"}
        missing = "cachedContents/" + "0" * 30
        for method in ("GET", "PATCH", "DELETE"):
            hers = c.request(method, f"/v1/{cache['name']}", headers=ben, json={"ttl": "5s"})
            none = c.request(method, f"/v1/{missing}", headers=ben, json={"ttl": "5s"})
            assert hers.status_code == none.status_code == 404, method
            assert hers.text.replace(cache["name"], "X") == none.text.replace(missing, "X")
        assert c.get("/v1/cachedContents", headers=ben).json() == {"cachedContents": []}
        before = len(reader.calls)
        used = _generate(c, ben, [{"text": "x"}], cachedContent=cache["name"])
        assert used.status_code == 404 and len(reader.calls) == before
        assert cache["name"].removeprefix("cachedContents/") in gstore.files
