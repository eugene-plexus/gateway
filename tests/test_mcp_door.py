"""Row 79: `/mcp`, Eugene's own MCP server, is the front door and not a second one.

`ask_model` and `embed` are served by `/v1/chat/completions` and `/v1/embeddings`
themselves, so a key is refused through MCP exactly as through the OpenAI door: the same
status and the same words, for a model outside its policy, a rate limit and a spent
budget. `list_models` shows what `GET /v1/models` shows the same caller. And the door
checks its credential before it reads a byte of the body, in every spelling and for
every method, and bounds an operator's body at 1 MiB.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from eugene_plexus_gateway import mcp_door
from eugene_plexus_gateway._generated.driver_models import Usage
from eugene_plexus_gateway.app import create_app
from tests.conftest import FakeDriverClient, install_snapshot, make_routing_table, runtime_facts
from tests.test_admission import Authority
from tests.test_admission import setup as setup
from tests.test_credential_first import MIB, send_raw
from tests.test_usage_release import SENTENCE, Spent

ACCEPT = "application/json, text/event-stream"


def mcp(
    c: TestClient,
    headers: dict[str, str],
    method: str,
    params: dict[str, Any] | None = None,
) -> tuple[httpx.Response, list[dict[str, Any]]]:
    """One JSON-RPC request to `/mcp`, and the messages of its event stream."""
    response = c.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
        headers={**headers, "Accept": ACCEPT},
    )
    messages = []
    for event in response.text.replace("\r\n", "\n").split("\n\n"):
        data = "".join(line[5:].strip() for line in event.splitlines() if line.startswith("data:"))
        if data:
            messages.append(json.loads(data))
    return response, messages


def tool(
    c: TestClient,
    headers: dict[str, str],
    name: str,
    arguments: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """A `tools/call`: its result, and the notifications sent before it."""
    params: dict[str, Any] = {"name": name, "arguments": arguments or {}}
    if meta:
        params["_meta"] = meta
    response, messages = mcp(c, headers, "tools/call", params)
    assert response.status_code == 200, response.text
    (answer,) = [m for m in messages if m.get("id") == 1]
    assert "result" in answer, answer
    return answer["result"], [m for m in messages if "id" not in m]


def refusal(response: httpx.Response) -> dict[str, Any]:
    """What a client of the OpenAI door is told, in `McpToolError`'s terms."""
    error = response.json()["error"]
    retry = response.headers.get("Retry-After")
    return {
        "status": response.status_code,
        "type": error.get("type"),
        "code": error.get("code"),
        "message": error["message"],
        "retryAfterSeconds": int(retry) if retry and retry.isdigit() else None,
    }


def chat(model: str) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": "PRIVATE_PROMPT"}]}


# --------------------------------------------------------------------------- #
# what a key sees
# --------------------------------------------------------------------------- #


def test_list_models_shows_only_what_the_key_may_use(setup) -> None:
    app, _, _, _, headers, operator = setup
    with TestClient(app) as c:
        listed, _ = tool(c, headers, "list_models")
        assert not listed.get("isError"), listed
        ids = {m["id"] for m in listed["structuredContent"]["models"]}
        door = {m["id"] for m in c.get("/v1/models", headers=headers).json()["data"]}
        assert ids == door == {"alias", "allowed"}
        assert "excluded" not in json.dumps(listed)
        # The operator's console session sees what the OpenAI door shows it: everything.
        everything, _ = tool(c, operator, "list_models")
        assert {m["id"] for m in everything["structuredContent"]["models"]} >= {
            "alias",
            "allowed",
            "excluded",
        }


def test_list_models_says_each_models_state(settings, install) -> None:
    ready = FakeDriverClient(name="ready-driver", model_id="ready", runtime="ready-rt")
    asleep = FakeDriverClient(name="asleep-driver", model_id="asleep", runtime="asleep-rt")
    loading = FakeDriverClient(name="loading-driver", model_id="loading", runtime="loading-rt")
    app = create_app(settings=settings)
    app.state.auth_state = install.auth_state()
    app.state.routing = make_routing_table(
        ready,
        asleep,
        loading,
        runtimes=[
            runtime_facts("ready-rt", alias="ready", context_length=8192),
            runtime_facts("asleep-rt", alias="asleep", status="stopped", start_on_demand=True),
            runtime_facts("loading-rt", alias="loading", status="loading"),
        ],
    )
    headers = {"Authorization": f"Bearer {install.session()}"}
    with TestClient(app) as c:
        listed, _ = tool(c, headers, "list_models")
    states = {m["id"]: m["state"] for m in listed["structuredContent"]["models"]}
    assert states == {"ready": "ready", "asleep": "asleep", "loading": "loading"}
    (one,) = [m for m in listed["structuredContent"]["models"] if m["id"] == "ready"]
    assert one["serves"] == ["chat"] and one["contextLength"] == 8192
    assert "ready: ready, 8,192 tokens, serves chat" in listed["content"][0]["text"]


def test_model_status_names_the_machine_by_label_and_never_an_address(settings, install) -> None:
    fake = FakeDriverClient(name="qwen-driver", model_id="qwen", runtime="qwen-rt", node="box-1")
    failed = dataclasses.replace(
        runtime_facts("qwen-rt", alias="qwen", status="failed", node="box-1"),
        last_error=(
            "llama-server exited 1: failed to load model "
            "D:\\models\\private\\qwen-7b.gguf from http://192.168.16.252:8279/x (10.0.0.4:8081)"
        ),
    )
    app = create_app(settings=settings)
    app.state.auth_state = install.auth_state()
    app.state.routing = make_routing_table(fake, runtimes=[failed])
    app.state.routing._node_labels = {"box-1": "Kitchen PC"}
    headers = {"Authorization": f"Bearer {install.session()}"}
    with TestClient(app) as c:
        status, _ = tool(c, headers, "model_status", {"model": "qwen"})
        missing, _ = tool(c, headers, "model_status", {"model": "nothing-here"})
    found = status["structuredContent"]
    assert found["machines"] == [{"machine": "Kitchen PC", "state": "failed", "loaded": False}]
    assert found["state"] == "unavailable"
    said = found["lastFailure"]
    assert "qwen-7b.gguf" in said and "exited 1" in said
    for secret in ("private", "models", "192.168", "10.0.0.4", "8279", "8081", "box-1"):
        assert secret not in json.dumps(found), secret
    assert missing["isError"] and missing["structuredContent"]["status"] == 404


def test_plain_failure_cuts_addresses_and_folders() -> None:
    said = mcp_door.plain_failure(
        "open /home/troy/models/a.gguf failed; see https://host.lan:8080/v1 and [fe80::1]:9"
    )
    assert said == "open a.gguf failed; see (an address) and (an address)"
    assert mcp_door.plain_failure("\\\\nas\\share\\m.gguf missing") == "m.gguf missing"
    assert mcp_door.plain_failure(None) is None
    assert len(mcp_door.plain_failure("x" * 5000) or "") == mcp_door.MAX_FAILURE_CHARS


# --------------------------------------------------------------------------- #
# ask_model and embed are the chat and embeddings doors
# --------------------------------------------------------------------------- #


def test_ask_model_answers_through_the_chat_door(setup) -> None:
    app, authority, allowed, _, headers, _ = setup
    allowed.responses = ["the local answer"]
    allowed.usage = Usage(promptTokens=7, completionTokens=3, totalTokens=10)
    with TestClient(app) as c:
        result, _ = tool(
            c,
            headers,
            "ask_model",
            {
                "model": "allowed",
                "prompt": "Sum this up.",
                "system": "Be brief.",
                "files": [{"name": "notes.txt", "text": "FILE_WORDS"}],
                "max_tokens": 50,
                "temperature": 0.2,
            },
        )
    assert not result.get("isError"), result
    assert result["structuredContent"] == {
        "model": "allowed",
        "text": "the local answer",
        "finishReason": "stop",
        "usage": {"promptTokens": 7, "completionTokens": 3},
    }
    (sent,) = allowed.calls
    assert sent.maxTokens == 50 and sent.temperature == 0.2
    words = json.dumps([m.model_dump(mode="json") for m in sent.messages])
    assert "Be brief." in words and "FILE_WORDS" in words and "notes.txt" in words
    # Admitted as a chat completion is: checked, acquired, renewed, released.
    actions = [x["action"] for x in authority.calls]
    assert actions.count("acquire") == 1 and actions.count("release") == 1


REFUSALS = ["outside_policy", "rate_limited", "budget_spent"]


def _refuse(app: Any, authority: Authority, allowed: FakeDriverClient, why: str) -> str:
    """Set the install up to refuse `why`, and return the model to ask for."""
    if why == "outside_policy":
        return "excluded"
    if why == "rate_limited":
        authority.refuse_acquire = 429
        return "allowed"
    spent = Spent()
    app.state.client_key_guard = spent.as_guard(ttl_seconds=0)
    return "allowed"


@pytest.mark.parametrize("why", REFUSALS)
def test_ask_model_is_admitted_like_chat(setup, why: str) -> None:
    """The same refusal, word for word, as `POST /v1/chat/completions` gives the same key
    for the same model; and no backend is asked either way."""
    app, authority, allowed, excluded, headers, _ = setup
    model = _refuse(app, authority, allowed, why)
    with TestClient(app) as c:
        door = c.post("/v1/chat/completions", json=chat(model), headers=headers)
        result, _ = tool(c, headers, "ask_model", {"model": model, "prompt": "PRIVATE_PROMPT"})
    assert door.status_code >= 400, door.text
    assert result["isError"] is True
    assert result["structuredContent"] == refusal(door)
    assert result["content"][0]["text"] == door.json()["error"]["message"]
    if why == "budget_spent":
        assert result["structuredContent"]["message"] == SENTENCE
        assert result["structuredContent"]["code"] == "insufficient_quota"
    if why == "rate_limited":
        assert result["structuredContent"]["status"] == 429
    assert not allowed.calls and not excluded.calls


@pytest.mark.parametrize("why", REFUSALS)
def test_embed_is_admitted_like_embeddings(setup, why: str) -> None:
    app, authority, allowed, excluded, headers, _ = setup
    for fake in (allowed, excluded):
        fake.supports_embeddings = True
    install_snapshot(app.state.routing, allowed, excluded)
    model = _refuse(app, authority, allowed, why)
    with TestClient(app) as c:
        door = c.post("/v1/embeddings", json={"model": model, "input": "x"}, headers=headers)
        result, _ = tool(c, headers, "embed", {"model": model, "input": "x"})
    assert door.status_code >= 400, door.text
    assert result["isError"] is True
    assert result["structuredContent"] == refusal(door)
    assert allowed.embed_calls == 0 and excluded.embed_calls == 0


def test_embed_answers_through_the_embeddings_door(setup) -> None:
    app, _, allowed, _, headers, _ = setup
    allowed.supports_embeddings = True
    install_snapshot(app.state.routing, allowed)
    with TestClient(app) as c:
        result, _ = tool(c, headers, "embed", {"model": "allowed", "input": ["a", "b"]})
    assert not result.get("isError"), result
    found = result["structuredContent"]
    seed = float(len("allowed-driver"))
    assert found["embeddings"] == [[seed + i for i in range(4)]] * 2
    assert found["dimensions"] == 4 and found["model"] == "allowed"
    assert allowed.embed_calls == 1


def test_ask_model_sends_the_answer_as_progress_when_asked(setup) -> None:
    app, _, allowed, _, headers, _ = setup
    allowed.responses = ["streamed answer"]
    with TestClient(app) as c:
        result, notes = tool(
            c,
            headers,
            "ask_model",
            {"model": "allowed", "prompt": "hi"},
            meta={"progressToken": "p-1"},
        )
    assert result["structuredContent"]["text"] == "streamed answer"
    progress = [n["params"] for n in notes if n.get("method") == "notifications/progress"]
    assert progress, notes
    assert all(p["progressToken"] == "p-1" for p in progress)
    assert "".join(p.get("message", "") for p in progress) == "streamed answer"


def test_a_bad_argument_is_named(setup) -> None:
    app, _, allowed, _, headers, _ = setup
    with TestClient(app) as c:
        result, _ = tool(c, headers, "ask_model", {"model": "allowed", "temperature": 9})
    assert result["isError"] is True
    assert result["structuredContent"]["status"] == 400
    assert "`prompt`" in result["content"][0]["text"]
    assert not allowed.calls


def test_every_tool_is_listed(setup) -> None:
    app, _, _, _, headers, _ = setup
    with TestClient(app) as c:
        _, messages = mcp(c, headers, "tools/list")
    names = [t["name"] for t in messages[0]["result"]["tools"]]
    assert names == ["list_models", "model_status", "ask_model", "embed"]


# --------------------------------------------------------------------------- #
# the credential before the body
# --------------------------------------------------------------------------- #


@pytest.fixture
def door(settings, install):
    app = create_app(settings=settings)
    app.state.routing = make_routing_table(FakeDriverClient(name="a"))
    app.state.auth_state = install.auth_state()
    with TestClient(app) as c:
        yield c, install


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE", "GET"])
@pytest.mark.parametrize("spelling", ["/mcp", "/mcp\n", "/mcp/", "/mcp/\n"])
def test_mcp_refuses_before_reading_the_body(door, method: str, spelling: str) -> None:
    """No credential: nothing of a 1 MiB body in 64 pieces is read (at most the one
    piece admission's disconnect watch reads ahead, on a 405), on every method and
    every spelling the router serves or redirects."""
    c, _ = door
    status, answer, reads = send_raw(c, method, spelling, size=MIB, chunks=64)
    assert reads <= 2, (method, spelling, status, reads)
    if spelling.rstrip("\n") == "/mcp" and method in ("POST", "DELETE", "GET"):
        assert status == 401, answer
        assert answer["detail"]["title"] == "Missing token"


def test_an_operators_body_over_one_mib_is_refused_unread(door) -> None:
    c, install = door
    token = [(b"authorization", f"Bearer {install.session()}".encode())]
    for spelling in ("/mcp", "/mcp\n"):
        status, answer, _ = send_raw(c, "POST", spelling, size=MIB + 1, headers=token)
        assert status == 413, (spelling, answer)
        assert "1 MiB" in json.dumps(answer)


def test_get_and_delete_are_405_after_the_credential(door) -> None:
    c, install = door
    headers = {"Authorization": f"Bearer {install.session()}"}
    for method in ("GET", "DELETE"):
        response = c.request(method, "/mcp", headers=headers)
        assert response.status_code == 405, response.text
        assert response.headers["Allow"] == "POST"


def test_a_key_in_the_address_is_refused(door) -> None:
    c, install = door
    response = c.post(
        "/mcp?key=x",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        headers={"Authorization": f"Bearer {install.session()}", "Accept": ACCEPT},
    )
    assert response.status_code == 400
    assert "Authorization header" in response.json()["error"]["message"]
