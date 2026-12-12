"""Every public door refuses an unauthenticated body before any byte of it is read (gateway#24).

The body limits (`InferenceBodyLimit`, `GeminiBodyLimit`, `FilesBodyLimit`) buffer a
whole body, up to 16-36 MiB, before a door checks its credential, and
`/v1/embeddings` and `/v1/systemone` also parsed it (a 422, not a 401). Now each
door's own credential check runs first, from the headers alone, and answers in
that door's own shape: FastAPI's `detail` for the dependency doors, Anthropic's
403, OpenAI's envelope for Responses and Files, Google's for Gemini.

The routes are found from the app, not listed, and every spelling the router serves
the same way (`%0A`) or answers without the body (a trailing slash) is sent too.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from eugene_plexus_gateway.app import create_app
from eugene_plexus_gateway.credential_first import BODY_METHODS
from eugene_plexus_gateway.dependencies import require_authorized
from eugene_plexus_gateway.settings import Settings
from tests.conftest import FakeDriverClient, FakeInstall, make_routing_table
from tests.test_credential_first import MIB, send_raw
from tests.test_door_audit import _NON_FRONT_DOOR_MODULES, _walk_routes

#: The doors whose handlers check the caller before they read a body, unchanged here.
_CHECKS_BEFORE_ITS_BODY = "eugene_plexus_gateway.stored_responses"


@pytest.fixture
def app(settings: Settings, install: FakeInstall, fake_driver: FakeDriverClient) -> FastAPI:
    app = create_app(settings=settings)
    app.state.routing = make_routing_table(fake_driver)
    app.state.auth_state = install.auth_state()
    app.state.request_exit = lambda: None
    return app


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as c:
        yield c


def _sample(template: str) -> str:
    return re.sub(r"\{[^}]+\}", "abc", template)


def front_door_body_routes(app: FastAPI) -> list[tuple[str, str, APIRoute]]:
    found = [
        (method, route.path, route)
        for route in _walk_routes(app.routes)
        if route.endpoint.__module__ not in _NON_FRONT_DOOR_MODULES
        for method in sorted((route.methods or set()) & BODY_METHODS)
    ]
    # The walk must find the doors it exists for.
    assert {
        "/v1/chat/completions",
        "/v1/embeddings",
        "/v1/systemone",
        "/v1/messages",
        "/v1/responses",
        "/v1/files",
        "/v1beta/models/{model:path}:generateContent",
        "/v1beta/cachedContents",
        "/upload/v1beta/files",
        # Row 79.
        "/mcp",
    } <= {path for _, path, _ in found}
    return found


def _shaped(route: APIRoute, status: int, answer: Any) -> bool:
    """Whether a refusal is the one this door gives, in its own envelope."""
    module = route.endpoint.__module__
    if require_authorized in [d.call for d in route.dependant.dependencies]:
        return status == 401 and answer["detail"]["title"] == "Missing token"
    if module.endswith("routes.doors.anthropic"):
        return status == 403 and answer["error"]["type"] == "authentication_error"
    if module.endswith("routes.doors.gemini") or module.endswith(("gemini_files", "gemini_caches")):
        return status == 401 and answer["error"]["status"] == "UNAUTHENTICATED"
    if module.endswith(("routes.doors.responses", "files_door")):
        return status == 401 and answer["error"]["code"] == "invalid_api_key"
    return False


@pytest.mark.parametrize("declare_length", [True, False])
def test_every_public_door_refuses_an_unauthenticated_body_unread(
    app: FastAPI, client: TestClient, declare_length: bool
) -> None:
    read_first: list[str] = []
    misshapen: list[str] = []
    for method, template, route in front_door_body_routes(app):
        path = _sample(template)
        status, answer, reads = send_raw(
            client, method, path, size=MIB, declare_length=declare_length
        )
        if reads:
            read_first.append(f"{method} {template} -> {status}, {reads} read(s)")
        elif route.endpoint.__module__ != _CHECKS_BEFORE_ITS_BODY and not _shaped(
            route, status, answer
        ):
            misshapen.append(f"{method} {template} -> {status} {answer}")
    assert not read_first, f"door(s) that read a body before the credential: {read_first}"
    assert not misshapen, f"door(s) that refused in another shape: {misshapen}"


@pytest.mark.parametrize("suffix", ["\n", "/", "/\n"])
def test_no_spelling_of_a_public_door_reads_an_unauthenticated_body(
    app: FastAPI, client: TestClient, suffix: str
) -> None:
    """`/v1/chat/completions%0A` is served as `/v1/chat/completions`; a trailing slash is
    redirected or refused. Neither may read the body first.

    The body comes in 64 messages, and at most 2 may be asked for: a POST to
    `/v1/models/abc:countTokens/` or `/v1/videos/\\n` is a GET door the router refuses
    405, and that door's admission watches for a disconnect by reading one message
    ahead into a queue of one. That buffers nothing; a body limit reads all 64."""
    read_first = []
    for method, template, _ in front_door_body_routes(app):
        path = _sample(template) + suffix
        status, _, reads = send_raw(client, method, path, size=MIB, chunks=64)
        if reads > 2 or (reads and status != 405):
            read_first.append(f"{method} {path!r} -> {status}, {reads} read(s)")
    assert not read_first, f"spelling(s) that read a body before the credential: {read_first}"


def test_a_gemini_query_key_still_opens_the_door(client: TestClient, install: FakeInstall) -> None:
    """The check runs after `?key=` is moved out of the URL, and reads it from there."""
    status, answer, reads = send_raw(
        client,
        "POST",
        "/v1beta/models/abc:generateContent",
        size=2,
        query=f"key={install.session()}",
    )
    assert reads, answer
    assert status != 401, answer


def test_an_anthropic_x_api_key_still_opens_the_door(
    client: TestClient, install: FakeInstall
) -> None:
    status, answer, reads = send_raw(
        client,
        "POST",
        "/v1/messages",
        size=2,
        headers=[(b"x-api-key", install.session().encode())],
    )
    assert reads, answer
    assert status not in (401, 403), answer


def test_a_gemini_upload_chunk_keeps_its_signed_address_as_its_credential(
    client: TestClient,
) -> None:
    """A chunk carries no key; an address this gateway did not sign is not found, unread."""
    status, answer, reads = send_raw(
        client, "POST", "/upload/v1beta/files", size=MIB, query="upload_id=forged.x.y"
    )
    assert status == 404, answer
    assert reads == 0


def test_an_operators_oversize_chat_body_is_413_in_every_spelling(
    client: TestClient, install: FakeInstall
) -> None:
    token = f"Bearer {install.session()}".encode()
    for path in ("/v1/chat/completions", "/v1/chat/completions\n"):
        status, answer, _ = send_raw(
            client,
            "POST",
            path,
            size=16 * MIB + 1,
            headers=[(b"authorization", token)],
        )
        assert status == 413, (path, answer)


#: Methods that take no body here, sent with one anyway (re-review of gateway#24).
NON_BODY_METHODS = ["GET", "HEAD", "OPTIONS", "QUERY"]


@pytest.mark.parametrize("method", NON_BODY_METHODS)
@pytest.mark.parametrize("suffix", ["", "\n"])
@pytest.mark.parametrize(("size", "declare_length"), [(15 * MIB, True), (40 * MIB, False)])
def test_a_body_on_a_method_that_takes_none_is_never_buffered(
    app: FastAPI, client: TestClient, method: str, suffix: str, size: int, declare_length: bool
) -> None:
    """The early check runs only for the methods that take a body, so the body limits must
    bound only those too: before, `GET /v1/videos` read 36 MiB with no credential, and
    `GET /v1/chat/completions` 16 MiB before its 405. The body comes in 64 messages; at
    most 2 may be asked for (an admission's disconnect watch reads one ahead)."""
    paths = {_sample(route.path) for route in _walk_routes(app.routes)} - {
        _sample(route.path)
        for route in _walk_routes(app.routes)
        if route.endpoint.__module__ in _NON_FRONT_DOOR_MODULES
    }
    assert {"/v1/chat/completions", "/v1/videos", "/v1beta/models/abc:generateContent"} <= paths
    buffered = []
    for path in sorted(paths):
        status, _, reads = send_raw(
            client, method, path + suffix, size=size, chunks=64, declare_length=declare_length
        )
        if reads > 2:
            buffered.append(f"{method} {path + suffix!r} -> {status}, {reads} of 64 read")
    assert not buffered, f"bodies buffered on a method that takes none: {buffered}"


def test_an_authenticated_get_with_a_body_is_not_buffered(
    app: FastAPI, client: TestClient, install: FakeInstall
) -> None:
    """A GET a door answers, with a valid credential and a 40 MiB body: the door reads
    none of it, and no limit buffers it first."""
    token = f"Bearer {install.session()}".encode()
    gets = sorted(
        {
            _sample(route.path)
            for route in _walk_routes(app.routes)
            if route.endpoint.__module__ not in _NON_FRONT_DOOR_MODULES
            and "GET" in (route.methods or set())
        }
    )
    assert {"/v1/models", "/v1/videos", "/v1/files"} <= set(gets)
    buffered = []
    for path in gets:
        status, _, reads = send_raw(
            client,
            "GET",
            path,
            size=40 * MIB,
            chunks=64,
            declare_length=False,
            headers=[(b"authorization", token)],
        )
        if reads > 2:
            buffered.append(f"GET {path} -> {status}, {reads} of 64 read")
    assert not buffered, f"GET bodies buffered: {buffered}"


@pytest.mark.parametrize(
    ("path", "query", "goog"),
    [
        ("/v1/files", "", True),
        ("/v1/files", "key=junk", False),
        ("/v1/uploads", "", True),
        ("/v1/uploads/upload_abc/parts", "", True),
        ("/v1/uploads/upload_abc/complete", "", True),
        ("/v1/uploads/upload_abc/cancel", "", True),
    ],
)
def test_the_files_check_hands_over_to_gemini_only_where_the_door_does(
    client: TestClient, install: FakeInstall, path: str, query: str, goog: bool
) -> None:
    """Re-review of gateway#24: the Files doors answer a POST with their own Bearer, and hand
    a Gemini key over only on their GETs and DELETE. A valid Bearer with a junk Gemini key
    on a POST is the door's to answer, not a 401 in Google's envelope."""
    headers = [(b"authorization", f"Bearer {install.session()}".encode())]
    if goog:
        headers.append((b"x-goog-api-key", b"junk"))
    status, answer, reads = send_raw(client, "POST", path, size=2, query=query, headers=headers)
    assert status != 401, answer
    assert reads, answer


def test_a_delete_with_a_junk_gemini_key_is_refused_in_googles_words(
    client: TestClient, install: FakeInstall
) -> None:
    """Where the door does hand over (DELETE), so does the check."""
    status, answer, _ = send_raw(
        client,
        "DELETE",
        "/v1/files/file-abc",
        size=0,
        headers=[
            (b"authorization", f"Bearer {install.session()}".encode()),
            (b"x-goog-api-key", b"junk"),
        ],
    )
    assert status == 401, answer
    assert answer["error"]["status"] == "UNAUTHENTICATED"
