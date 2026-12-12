"""The owner routes' credential check and body limit over a real uvicorn socket.

The review of gateway#23 found that `PATCH /v1/config%0A` skipped both: uvicorn
percent-decodes the path to `/v1/config\n`, Starlette's `^/v1/config$` matches it
(`$` matches before a trailing newline), and the check looked the exact path up.
TestClient cannot show that a server read a body, so these tests send only the
headers of a large request and require the answer to come back without the body:
a gateway that waits for the body times out here.

The server listens on an ephemeral loopback port, never on Eugene's own ports.
"""

from __future__ import annotations

import socket
import threading
from collections.abc import Iterator
from urllib.parse import quote

import pytest
import uvicorn
from fastapi import FastAPI

from eugene_plexus_gateway.app import create_app
from eugene_plexus_gateway.settings import Settings
from tests.conftest import FakeDriverClient, FakeInstall, make_routing_table
from tests.test_credential_first import MIB, OWNER_BODY_ROUTES

HTTP_IMPLEMENTATIONS = ["h11", "httptools"]


def _serve(app: FastAPI, http: str) -> Iterator[int]:
    config = uvicorn.Config(
        app, host="127.0.0.1", port=0, http=http, lifespan="on", log_level="warning"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(200):
            if server.started:
                break
            thread.join(0.05)
        assert server.started, "uvicorn did not start"
        port = server.servers[0].sockets[0].getsockname()[1]
        assert port not in range(8079, 8084) and port not in range(8279, 8284)
        yield port
    finally:
        server.should_exit = True
        thread.join(10)


@pytest.fixture(params=HTTP_IMPLEMENTATIONS)
def port(
    request: pytest.FixtureRequest,
    settings: Settings,
    install: FakeInstall,
    fake_driver: FakeDriverClient,
) -> Iterator[int]:
    if request.param == "httptools":
        pytest.importorskip("httptools")
    app = create_app(settings=settings)
    app.state.routing = make_routing_table(fake_driver)
    app.state.auth_state = install.auth_state()
    app.state.request_exit = lambda: None
    yield from _serve(app, request.param)


def _status_without_body(port: int, method: str, path: str, headers: dict[str, str]) -> int:
    """Send only the request head, and read the status the server answers with.
    A server waiting for the body it was promised never answers: a timeout."""
    head = f"{method} {quote(path)} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
    head += "Content-Type: application/json\r\nConnection: close\r\n"
    head += "".join(f"{name}: {value}\r\n" for name, value in headers.items()) + "\r\n"
    with socket.create_connection(("127.0.0.1", port), timeout=5) as conn:
        conn.sendall(head.encode("latin-1"))
        received = b""
        try:
            while b"\r\n" not in received:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                received += chunk
        except TimeoutError:
            pytest.fail(f"{method} {path!r}: no answer without the body (the body was awaited)")
    return int(received.split(b" ", 2)[1])


@pytest.mark.parametrize(("method", "path"), OWNER_BODY_ROUTES)
def test_an_unauthenticated_40_mib_body_is_refused_unread(
    port: int, method: str, path: str
) -> None:
    status = _status_without_body(port, method, path, {"Content-Length": str(40 * MIB)})
    assert status == 401


@pytest.mark.parametrize(("method", "path"), OWNER_BODY_ROUTES)
def test_an_unauthenticated_chunked_body_is_refused_unread(
    port: int, method: str, path: str
) -> None:
    status = _status_without_body(port, method, path, {"Transfer-Encoding": "chunked"})
    assert status == 401


@pytest.mark.parametrize(("method", "path"), OWNER_BODY_ROUTES)
def test_an_operators_8_mib_body_is_413_unread(
    port: int, install: FakeInstall, method: str, path: str
) -> None:
    headers = {"Content-Length": str(8 * MIB), "Authorization": f"Bearer {install.session()}"}
    assert _status_without_body(port, method, path, headers) == 413


#: gateway#24: public doors, each with its own credential, in both spellings.
FRONT_DOORS = [
    (method, path + suffix)
    for method, path in [
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/embeddings"),
        ("POST", "/v1/systemone"),
        ("POST", "/v1/messages"),
        ("POST", "/v1/responses"),
        ("POST", "/v1/audio/transcriptions"),
        ("POST", "/v1/videos"),
        ("POST", "/v1/files"),
        ("POST", "/v1beta/models/abc:generateContent"),
        ("POST", "/v1beta/cachedContents"),
        ("POST", "/upload/v1beta/files"),
    ]
    for suffix in ("", "\n")
]


@pytest.mark.parametrize(("method", "path"), FRONT_DOORS)
def test_a_public_door_refuses_an_unauthenticated_40_mib_body_unread(
    port: int, method: str, path: str
) -> None:
    status = _status_without_body(port, method, path, {"Content-Length": str(40 * MIB)})
    # The Anthropic door answers 403, never 401: Claude Code retries a 401 without bound.
    assert status == (403 if path.startswith("/v1/messages") else 401)


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/chat/completions\n"])
def test_an_operators_17_mib_chat_body_is_413_unread(
    port: int, install: FakeInstall, path: str
) -> None:
    headers = {"Content-Length": str(17 * MIB), "Authorization": f"Bearer {install.session()}"}
    assert _status_without_body(port, "POST", path, headers) == 413
