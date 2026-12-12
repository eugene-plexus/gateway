"""An owner route checks its credential before it reads a byte of the body (gateway#23).

FastAPI reads and parses a route's body before it runs the route's
dependencies, the router's credential check among them. So before gateway#23
an unauthenticated caller could make the gateway buffer and parse a large
body on `PATCH /v1/config`, `POST /v1/config/test`, `POST /v1/runtimes/switch`
and `POST /v1/admin/drivers/probe`, and got a 422 for it, not a 401.
`CredentialFirst` now answers the 401 first, and `OWNER_BODY_BYTES` bounds
what an operator may send.

These tests drive the ASGI app by hand, so they can see whether the gateway
asked for the body at all.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from eugene_plexus_gateway.app import create_app
from eugene_plexus_gateway.settings import Settings
from tests.conftest import FakeDriverClient, FakeInstall, make_routing_table

MIB = 1024 * 1024

CANONICAL_OWNER_BODY_ROUTES = [
    ("PATCH", "/v1/config"),
    ("POST", "/v1/config/test"),
    ("POST", "/v1/runtimes/switch"),
    ("POST", "/v1/admin/drivers/probe"),
]

#: Review of gateway#23: Starlette compiles `^/v1/config$`, and `$` also matches
#: before a trailing newline, which a client sends as `%0A` and uvicorn decodes. The
#: router serves `/v1/config\n` as `/v1/config`, so every check must too.
OWNER_BODY_ROUTES = [
    *CANONICAL_OWNER_BODY_ROUTES,
    *((method, path + "\n") for method, path in CANONICAL_OWNER_BODY_ROUTES),
]


@pytest.fixture
def authed(settings: Settings, install: FakeInstall, fake_driver: FakeDriverClient) -> FastAPI:
    app = create_app(settings=settings)
    app.state.routing = make_routing_table(fake_driver)
    app.state.auth_state = install.auth_state()
    app.state.request_exit = lambda: None
    return app


@pytest.fixture
def client(authed: FastAPI) -> Iterator[TestClient]:
    with TestClient(authed) as c:
        yield c


def send_raw(
    client: TestClient,
    method: str,
    path: str,
    *,
    size: int,
    headers: list[tuple[bytes, bytes]] | None = None,
    declare_length: bool = True,
    root_path: str = "",
    query: str = "",
    chunks: int = 1,
) -> tuple[int, Any, int]:
    """(status, JSON answer, how many times the app asked for the body). The body
    comes in `chunks` messages; once they are all given, the client is gone."""
    reads = 0
    sent: list[dict[str, Any]] = []
    sizes = [size // chunks + (1 if i < size % chunks else 0) for i in range(chunks)]

    async def call() -> None:
        async def receive() -> dict[str, Any]:
            nonlocal reads
            reads += 1
            if reads > chunks:
                return {"type": "http.disconnect"}
            return {
                "type": "http.request",
                "body": b"x" * sizes[reads - 1],
                "more_body": reads < chunks,
            }

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)

        given = [(b"host", b"testserver"), (b"content-type", b"application/json")]
        if declare_length:
            given.append((b"content-length", str(size).encode()))
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": root_path + path,
            "raw_path": quote(root_path + path).encode(),
            "root_path": root_path,
            "query_string": query.encode(),
            "headers": [*given, *(headers or [])],
            "client": ("testclient", 50000),
            "server": ("testserver", 80),
            "state": {},
        }
        await client.app(scope, receive, send)

    assert client.portal is not None
    client.portal.call(call)
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    try:
        answer: Any = json.loads(body)
    except ValueError:  # a redirect, or an empty answer
        answer = body.decode("latin-1")
    return status, answer, reads


def test_an_unauthenticated_1_mib_patch_is_refused_before_the_body_is_read(
    client: TestClient,
) -> None:
    status, answer, reads = send_raw(client, "PATCH", "/v1/config", size=MIB)
    assert status == 401, answer
    assert answer["detail"]["title"] == "Missing token"
    assert answer["detail"]["component"] == "gateway"
    assert reads == 0


@pytest.mark.parametrize(("method", "path"), OWNER_BODY_ROUTES)
@pytest.mark.parametrize("declare_length", [True, False])
def test_every_owner_body_route_refuses_a_missing_credential_unread(
    client: TestClient, method: str, path: str, declare_length: bool
) -> None:
    status, answer, reads = send_raw(client, method, path, size=MIB, declare_length=declare_length)
    assert status == 401, answer
    assert reads == 0


@pytest.mark.parametrize(("method", "path"), OWNER_BODY_ROUTES)
def test_a_bad_credential_is_refused_unread_with_the_dependencys_words(
    client: TestClient, method: str, path: str
) -> None:
    status, answer, reads = send_raw(
        client, method, path, size=MIB, headers=[(b"authorization", b"Bearer not.a.jwt")]
    )
    assert status == 401, answer
    assert answer["detail"]["title"] == "Invalid token"
    assert reads == 0
    # The same words the route's own dependency gives.
    again = client.request(method, quote(path), headers={"Authorization": "Bearer not.a.jwt"})
    assert again.status_code == 401
    assert again.json() == answer


def test_a_client_key_is_refused_unread(client: TestClient, install: FakeInstall) -> None:
    key = install.client_key()
    status, answer, reads = send_raw(
        client,
        "PATCH",
        "/v1/config",
        size=MIB,
        headers=[(b"authorization", f"Bearer {key}".encode())],
    )
    assert status == 401, answer
    assert reads == 0


@pytest.mark.parametrize(("method", "path"), OWNER_BODY_ROUTES)
def test_an_operator_body_over_the_owner_limit_is_413(
    client: TestClient, install: FakeInstall, method: str, path: str
) -> None:
    token = f"Bearer {install.session()}".encode()
    status, answer, _ = send_raw(
        client,
        method,
        path,
        size=MIB + 1,
        headers=[(b"authorization", token)],
    )
    assert status == 413, answer
    assert "1 MiB" in answer["detail"]["detail"]


def test_an_operator_patch_still_applies(client: TestClient, install: FakeInstall) -> None:
    headers = {"Authorization": f"Bearer {install.session()}"}
    answer = client.patch("/v1/config", json={"values": {}}, headers=headers)
    assert answer.status_code == 200, answer.text


def test_the_drain_still_takes_this_machines_agent(
    client: TestClient, install: FakeInstall
) -> None:
    """The drain's own gate (an operator or the local agent's drain token)
    runs first, not the owner's."""
    status, answer, reads = send_raw(client, "POST", "/v1/admin/drain", size=0)
    assert status == 401, answer
    assert reads == 0
    token = install.service("gateway-drain", ttl=60)
    status, answer, _ = send_raw(
        client,
        "POST",
        "/v1/admin/drain",
        size=0,
        headers=[(b"authorization", f"Bearer {token}".encode())],
    )
    assert status != 401, answer


@pytest.mark.parametrize(("method", "path"), OWNER_BODY_ROUTES)
def test_a_root_path_does_not_hide_an_owner_route(
    client: TestClient, install: FakeInstall, method: str, path: str
) -> None:
    """Behind a proxy that sets `root_path`, the router matches the path without it,
    and so does the check."""
    status, answer, reads = send_raw(client, method, path, size=MIB, root_path="/gw")
    assert status == 401, answer
    assert reads == 0
    token = f"Bearer {install.session()}".encode()
    status, answer, _ = send_raw(
        client,
        method,
        path,
        size=MIB + 1,
        root_path="/gw",
        headers=[(b"authorization", token)],
    )
    assert status == 413, answer
