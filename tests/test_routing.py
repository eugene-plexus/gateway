"""The routing table's refresh: topology in, model->drivers out.

The other tests inject a pre-built table. These exercise the part that
actually talks HTTP — reading the agent topology and each driver's
`/v1/info` — because that is where "adding a model is not a config edit"
either works or doesn't.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from eugene_plexus_gateway.driver_client import BoundClient, HttpDriverClient
from eugene_plexus_gateway.routing import RoutingTable


def _components(*entries: dict[str, Any]) -> dict[str, Any]:
    return {"components": list(entries)}


def _driver_entry(name: str, port: int) -> dict[str, Any]:
    return {
        "name": name,
        "kind": "inference-driver",
        "url": f"http://127.0.0.1:{port}",
        "status": "running",
    }


def _info(
    model_id: str | None,
    *,
    context: int | None = None,
    upstream: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"backend": "openai_compat_http", "version": "0.1.0", "models": []}
    if model_id is not None:
        model: dict[str, Any] = {"id": model_id, "surfaces": ["chat"]}
        if upstream is not None:
            model["upstreamId"] = upstream
        if context is not None:
            model["capabilities"] = {"maxContextTokens": context}
        body["models"] = [model]
    return body


def _runtime_entry(name: str, alias: str, *, context: int | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "name": name,
        "engine": "llama_cpp",
        "modelPath": f"/models/{alias}.gguf",
        "modelAlias": alias,
        "status": "ready",
    }
    if context is not None:
        body["capabilities"] = {"contextLength": context}
    return body


@pytest.fixture
def route_http(monkeypatch: pytest.MonkeyPatch):
    """Route every httpx.AsyncClient in the process through one handler.

    `/v1/runtimes` is answered by the fixture, not the test's handler:
    every refresh reads it, and threading an empty list through a dozen
    handlers that don't care about runtimes would bury the thing each
    test is actually about. Tests that DO care pass `runtimes=[...]`, or
    `handle_runtimes=True` to take the path over entirely (which is the
    only way to make it fail).
    """

    def install(
        handler: Any,
        *,
        runtimes: list[dict[str, Any]] | None = None,
        handle_runtimes: bool = False,
    ) -> None:
        def wrapped(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/runtimes" and not handle_runtimes:
                return httpx.Response(200, json={"runtimes": runtimes or []})
            return handler(request)

        real_init = httpx.AsyncClient.__init__

        def init(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> None:
            kwargs["transport"] = httpx.MockTransport(wrapped)
            real_init(self, *args, **kwargs)

        monkeypatch.setattr(httpx.AsyncClient, "__init__", init)

    return install


async def test_refresh_groups_drivers_by_the_model_they_serve(route_http: Any) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(
                200, json=_components(_driver_entry("a", 8081), _driver_entry("b", 8082))
            )
        if request.url.port == 8081:
            return httpx.Response(200, json=_info("qwen"))
        return httpx.Response(200, json=_info("llama"))

    route_http(handler)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()

    assert table.known_models() == ["llama", "qwen"]
    assert [b.name for b in table.backends_for("qwen")] == ["a"]
    await table.aclose()


async def test_upstream_model_id_is_never_a_routing_key(route_http: Any) -> None:
    """The MLX shape: two drivers whose backends both answer only to
    upstream's `default_model` sentinel, advertising two different
    public aliases. They must stay two models — grouping them as
    replicas of one would load-balance across different models and
    return the wrong model's output, silently, which is the collision
    `upstreamModelId` exists to prevent. The gateway routes on
    `modelId` and treats the upstream id as a diagnostic it ignores."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(
                200, json=_components(_driver_entry("a", 8081), _driver_entry("b", 8082))
            )
        if request.url.port == 8081:
            return httpx.Response(200, json=_info("qwen3-tiny", upstream="default_model"))
        return httpx.Response(200, json=_info("llama-tiny", upstream="default_model"))

    route_http(handler)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()

    assert table.known_models() == ["llama-tiny", "qwen3-tiny"]
    assert [b.name for b in table.backends_for("qwen3-tiny")] == ["a"]
    assert [b.name for b in table.backends_for("llama-tiny")] == ["b"]
    # And the sentinel itself is not a model anyone can ask for.
    assert table.backends_for("default_model") == []
    await table.aclose()


async def test_two_drivers_on_one_model_become_a_priority_list(route_http: Any) -> None:
    """This is where failover comes from: nothing is configured, the
    topology just happens to have two drivers serving the same thing."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(
                200, json=_components(_driver_entry("b", 8082), _driver_entry("a", 8081))
            )
        return httpx.Response(200, json=_info("qwen"))

    route_http(handler)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()

    # Sorted by name as the base order; the balancer rotates from there
    # (M6), so the first pick starts at `a`.
    assert [b.name for b in table.backends_for("qwen")] == ["a", "b"]

    client = table.pick(table.resolve("qwen"))
    assert client is not None
    assert type(client).__name__ == "TieredClient"
    assert [c.name for c in client.candidates] == ["a", "b"]
    await table.aclose()


async def test_one_driver_resolves_to_a_one_candidate_slot(route_http: Any) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(200, json=_components(_driver_entry("a", 8081)))
        return httpx.Response(200, json=_info("qwen"))

    route_http(handler)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()

    client = table.pick(table.resolve("qwen"))
    assert client is not None
    assert len(client.candidates) == 1
    # One model on the driver's one HTTP client (P1): the candidate names
    # its model on every call and cools down on its own.
    candidate = client.candidates[0]
    assert isinstance(candidate, BoundClient)
    assert isinstance(candidate._inner, HttpDriverClient)
    assert candidate.model == "qwen" and candidate.public_model == "qwen"
    await table.aclose()


async def test_non_driver_components_are_ignored(route_http: Any) -> None:
    """The topology also holds the gateway itself and (later) the library.
    Probing those for `/v1/info` would be nonsense."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/node":
            # The gateway asks its own agent where the control root is
            # (2026-09-13). A read of the agent, not a probe of a component.
            return httpx.Response(200, json={"enrolled": False})
        if request.url.path == "/v1/components":
            return httpx.Response(
                200,
                json=_components(
                    {
                        "name": "gateway",
                        "kind": "gateway",
                        "url": "http://127.0.0.1:8080",
                        "status": "running",
                    },
                    _driver_entry("a", 8081),
                ),
            )
        assert request.url.port == 8081, "only the driver should be probed"
        return httpx.Response(200, json=_info("qwen"))

    route_http(handler)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()

    assert [b.name for b in table.backends_for("qwen")] == ["a"]
    await table.aclose()


async def test_an_unreachable_driver_is_reported_not_routed_to(route_http: Any) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(
                200, json=_components(_driver_entry("dead", 8081), _driver_entry("ok", 8082))
            )
        if request.url.port == 8081:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, json=_info("qwen"))

    route_http(handler)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()

    assert [b.name for b in table.backends_for("qwen")] == ["ok"]
    healths = {h.name: h for h in table.as_driver_health()}
    assert healths["ok"].reachable is True
    assert healths["dead"].reachable is False
    assert healths["dead"].error
    await table.aclose()


async def test_an_unreachable_agent_leaves_nothing_routable(route_http: Any) -> None:
    """Degrades rather than crashing: config endpoints stay up so the
    operator can fix whatever is wrong."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no agent")

    route_http(handler)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()

    assert table.is_empty()
    assert not table.resolve("anything").has_backends()
    await table.aclose()


async def test_a_refresh_replaces_the_table_wholesale(route_http: Any) -> None:
    """A model that went away must stop being routable, and a new one
    must start — that is what makes starting an engine enough."""
    state = {"model": "qwen"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(200, json=_components(_driver_entry("a", 8081)))
        return httpx.Response(200, json=_info(state["model"]))

    route_http(handler)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()
    assert table.known_models() == ["qwen"]

    state["model"] = "llama"
    await table.refresh()
    assert table.known_models() == ["llama"]
    assert not table.resolve("qwen").has_backends()
    await table.aclose()


async def test_clients_are_reused_across_refreshes(route_http: Any) -> None:
    """Rebuilding an httpx client every refresh would throw away the
    connection pool and leak sockets."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(200, json=_components(_driver_entry("a", 8081)))
        return httpx.Response(200, json=_info("qwen"))

    route_http(handler)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()
    first = table.backends_for("qwen")[0].client
    await table.refresh()
    assert table.backends_for("qwen")[0].client is first
    await table.aclose()


async def test_a_driver_leaving_the_topology_closes_its_client(route_http: Any) -> None:
    entries = [_driver_entry("a", 8081), _driver_entry("b", 8082)]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(200, json=_components(*entries))
        return httpx.Response(200, json=_info("qwen"))

    route_http(handler)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()
    assert len(table.backends_for("qwen")) == 2

    entries.pop()
    await table.refresh()
    assert [b.name for b in table.backends_for("qwen")] == ["a"]
    await table.aclose()


async def test_smallest_context_wins_across_replicas(route_http: Any) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(
                200, json=_components(_driver_entry("a", 8081), _driver_entry("b", 8082))
            )
        context = 8192 if request.url.port == 8081 else 4096
        return httpx.Response(200, json=_info("qwen", context=context))

    route_http(handler)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()

    models = table.as_model_list()
    assert models[0].x_eugene_plexus is not None
    assert models[0].x_eugene_plexus.context_length == 4096
    await table.aclose()


async def test_a_agent_error_response_is_not_a_crash(route_http: Any) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "nope"})

    route_http(handler)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()
    assert table.is_empty()
    await table.aclose()


async def test_runtime_attribution_matches_alias_to_what_the_driver_serves(
    route_http: Any,
) -> None:
    """A runtime's modelAlias IS what a client asks the gateway for, so
    an alias equal to a driver's modelId identifies the engine process
    behind that driver — no new field on any contract."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(200, json=_components(_driver_entry("a", 8081)))
        return httpx.Response(200, json=_info("qwen"))

    route_http(handler, runtimes=[_runtime_entry("qwen3-27b", "qwen", context=4096)])
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()

    assert table.runtime_for("qwen") == "qwen3-27b"
    # The driver reported no capabilities of its own — an
    # openai_compat_http driver only sees an HTTP endpoint — so without
    # the runtime this would be None.
    assert table.as_model_list()[0].x_eugene_plexus.context_length == 4096
    await table.aclose()


async def test_runtime_attribution_is_absent_for_a_model_with_replicas(
    route_http: Any,
) -> None:
    """Which of two identical runtimes served a request is knowable, but
    not from here. Report nothing rather than a coin flip."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(200, json=_components(_driver_entry("a", 8081)))
        return httpx.Response(200, json=_info("qwen"))

    route_http(
        handler,
        runtimes=[
            _runtime_entry("qwen-gpu0", "qwen", context=4096),
            _runtime_entry("qwen-gpu1", "qwen", context=8192),
        ],
    )
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()

    assert table.runtime_for("qwen") is None
    assert table.as_model_list()[0].x_eugene_plexus.context_length is None
    await table.aclose()


async def test_runtime_attribution_is_absent_when_no_runtime_serves_the_model(
    route_http: Any,
) -> None:
    """A hosted or CLI backend has no runtime of ours. Routing is
    unaffected — the field is just absent."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(200, json=_components(_driver_entry("a", 8081)))
        return httpx.Response(200, json=_info("claude-opus-4-7"))

    route_http(handler)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()

    assert table.runtime_for("claude-opus-4-7") is None
    assert table.resolve("claude-opus-4-7") is not None
    await table.aclose()


async def test_unreadable_runtimes_endpoint_does_not_stop_routing(route_http: Any) -> None:
    """The agent can 500 on /v1/runtimes and everything still routes;
    attribution is additive, never load-bearing."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(200, json=_components(_driver_entry("a", 8081)))
        return httpx.Response(200, json=_info("qwen"))

    seen: list[str] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/runtimes":
            seen.append("runtimes")
            return httpx.Response(500, text="boom")
        return handler(request)

    # Take over /v1/runtimes so the failure actually reaches the table;
    # the fixture would otherwise answer it with an empty list and this
    # test would pass without exercising anything.
    route_http(wrapped, handle_runtimes=True)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()

    assert seen == ["runtimes"], "the 500 must actually reach the table"
    assert table.known_models() == ["qwen"]
    assert table.runtime_for("qwen") is None
    await table.aclose()


async def test_a_search_account_is_discovered_apart_from_the_drivers(route_http: Any) -> None:
    """P8: a `tool-driver` in the agent's topology is a search account --
    probed at its own `/v1/info`, never routed a model -- and one that is
    not set up yet is known but not offered."""
    probed: list[int | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/node":
            return httpx.Response(200, json={"enrolled": False})
        if request.url.path == "/v1/components":
            return httpx.Response(
                200,
                json=_components(
                    _driver_entry("a", 8081),
                    {"name": "searx", "kind": "tool-driver", "url": "http://127.0.0.1:8190"},
                    {"name": "brave", "kind": "tool-driver", "url": "http://127.0.0.1:8191"},
                ),
            )
        probed.append(request.url.port)
        if request.url.port == 8190:
            return httpx.Response(
                200,
                json={
                    "provider": "searxng",
                    "label": "SearXNG",
                    "tools": ["web_search", "a_tool_from_the_future"],
                    "egress": "internet",
                    "configured": True,
                },
            )
        if request.url.port == 8191:
            return httpx.Response(
                200,
                json={"provider": "brave", "tools": [], "egress": "internet", "configured": False},
            )
        return httpx.Response(200, json=_info("qwen"))

    route_http(handler)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()
    assert [b.name for b in table.backends_for("qwen")] == ["a"]
    assert sorted(a.name for a in table.tool_accounts()) == ["brave", "searx"]
    assert [a.name for a in table.search_accounts()] == ["searx"]
    assert sorted(p for p in probed if p) == [8081, 8190, 8191]
    await table.aclose()


async def test_a_free_search_account_is_tried_before_one_that_bills(route_http: Any) -> None:
    """`brave` sorts first by name, and bills; `searx` is free and must come first."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/node":
            return httpx.Response(200, json={"enrolled": False})
        if request.url.path == "/v1/components":
            return httpx.Response(
                200,
                json=_components(
                    {"name": "brave", "kind": "tool-driver", "url": "http://127.0.0.1:8190"},
                    {"name": "searx", "kind": "tool-driver", "url": "http://127.0.0.1:8191"},
                    {"name": "unsaid", "kind": "tool-driver", "url": "http://127.0.0.1:8192"},
                ),
            )
        billing = {8190: "per_search", 8191: "free", 8192: None}[request.url.port]
        body = {"provider": "x", "tools": ["web_search"], "egress": "internet", "configured": True}
        if billing:
            body["billing"] = billing
        return httpx.Response(200, json=body)

    route_http(handler)
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()
    assert [a.name for a in table.search_accounts()] == ["searx", "brave", "unsaid"]
    await table.aclose()


async def test_a_runtimes_shared_context_is_read_off_its_agent(route_http: Any) -> None:
    """CB3: `contextPoolTokens` is what the budget runs on, and absent means
    the slots do not share one (or the agent cannot say): no budget."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(200, json=_components(_driver_entry("a", 8081)))
        return httpx.Response(200, json=_info("qwen"))

    entry = _runtime_entry("qwen3-27b", "qwen", context=65536)
    entry["capabilities"]["contextPoolTokens"] = 65536
    route_http(handler, runtimes=[entry])
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()
    [backend] = table.backends_for("qwen")
    assert backend.context_pool == 65536
    assert table.pick(table.resolve("qwen")).budget is not None
    await table.aclose()


@pytest.mark.parametrize(
    ("raised", "said"),
    [
        # An httpx timeout's text is empty: this was reported as "()".
        (httpx.ConnectTimeout(""), "no answer within 10 s connecting to 192.168.16.75:8093"),
        (httpx.ConnectTimeout(""), "a firewall there is dropping connections to port 8093"),
        (httpx.ConnectError(""), "could not connect to 192.168.16.75:8093"),
        (httpx.ReadTimeout(""), "connected to 192.168.16.75:8093, then no answer within 5 s"),
        (httpx.RemoteProtocolError(""), "RemoteProtocolError"),
    ],
)
async def test_an_unreachable_drivers_reason_is_never_empty(
    route_http: Any, raised: Exception, said: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(
                200,
                json=_components(
                    {**_driver_entry("strata-driver", 8093), "url": "http://192.168.16.75:8093/"}
                ),
            )
        raise raised

    route_http(handler)
    table = RoutingTable(agent_url="http://agent", request_timeout_seconds=5.0)
    await table.refresh()
    (health,) = table.as_driver_health()
    assert health.reachable is False
    assert said in (health.error or "")
    await table.aclose()


def test_a_refusal_is_said_in_the_drivers_own_words() -> None:
    from eugene_plexus_gateway.routing import unreachable_reason

    request = httpx.Request("GET", "http://192.168.16.75:8093/v1/info")
    response = httpx.Response(
        401, json={"detail": {"detail": "Provide a bearer token."}}, request=request
    )
    error = httpx.HTTPStatusError("401", request=request, response=response)
    assert unreachable_reason(error, url="http://192.168.16.75:8093/", timeout=5) == (
        "answered 401: Provide a bearer token."
    )


async def test_a_runtimes_engine_load_is_read_off_its_agent(route_http: Any) -> None:
    """Row 14 (M4-LOAD): `engineLoad` is vLLM's own count of requests on the engine,
    and the gateway keeps it only as a count: a missing or odd value is no 0."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(
                200, json=_components(_driver_entry("a", 8081), _driver_entry("b", 8082))
            )
        return httpx.Response(200, json=_info("qwen"))

    busy = _runtime_entry("qwen-a", "qwen")
    busy["engineLoad"] = 6
    silent = _runtime_entry("qwen-b", "qwen")
    odd = _runtime_entry("qwen-c", "qwen")
    odd["engineLoad"] = "many"
    route_http(handler, runtimes=[busy, silent, odd])
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()
    loads = {facts.name: facts.engine_load for facts in table.runtimes()}
    assert loads == {"qwen-a": 6, "qwen-b": None, "qwen-c": None}
    await table.aclose()


# --- row 61: LoRA adapters -------------------------------------------------


def _with_adapter(base: str, *adapters: str) -> dict[str, Any]:
    """A companion's `/v1/info`: its model, and each adapter its engine holds."""
    body = _info(base)
    for name in adapters:
        body["models"].append({"id": f"{base}:{name}", "adapter": name, "surfaces": ["chat"]})
    return body


def _two_replicas(route_http: Any, *, held_by_a: tuple[str, ...]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(
                200, json=_components(_driver_entry("a", 8081), _driver_entry("b", 8082))
            )
        if request.url.port == 8081:
            return httpx.Response(200, json=_with_adapter("tiny", *held_by_a))
        return httpx.Response(200, json=_info("tiny"))

    runtimes = [
        {**_runtime_entry("tiny-a", "tiny"), "adapters": [{"name": "poet", "path": "/m/poet"}]},
        _runtime_entry("tiny-b", "tiny"),
    ]
    route_http(handler, runtimes=runtimes)


async def test_an_adapter_routes_only_to_replicas_holding_it(route_http: Any) -> None:
    _two_replicas(route_http, held_by_a=("poet",))
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()

    # Every request for the adapter reaches the one replica that holds it.
    for _ in range(4):
        client = table.pick(table.resolve("tiny:poet"))
        assert client is not None
        assert [c.name for c in client.candidates] == ["a"]
    # The base model is still served by either.
    assert [b.name for b in table.backends_for("tiny")] == ["a", "b"]

    listed = {m.id: m for m in table.as_model_list()}
    assert set(listed) == {"tiny", "tiny:poet"}
    info = listed["tiny:poet"].x_eugene_plexus
    assert info is not None
    assert (info.adapter, info.base_model, info.drivers) == ("poet", "tiny", ["a"])
    assert listed["tiny"].x_eugene_plexus is not None
    assert listed["tiny"].x_eugene_plexus.adapter is None
    await table.aclose()


async def test_an_adapter_is_never_routed_to_another_base(route_http: Any) -> None:
    """The adapter id names its base: another model's replicas never get it,
    and the refusal names the runtimes that could load it."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/components":
            return httpx.Response(
                200, json=_components(_driver_entry("a", 8081), _driver_entry("b", 8082))
            )
        if request.url.port == 8081:
            return httpx.Response(200, json=_with_adapter("tiny", "poet"))
        return httpx.Response(200, json=_info("other"))

    route_http(
        handler, runtimes=[_runtime_entry("tiny-a", "tiny"), _runtime_entry("other-b", "other")]
    )
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()

    assert table.backends_for("other:poet") == []
    said = table.adapter_refusal("other:poet")
    assert said is not None
    assert "poet" in said and "other-b" in said and "tiny-a" not in said
    # Not an adapter question at all: an unknown model, or a model id that
    # merely contains a colon, is left to the ordinary refusal.
    assert table.adapter_refusal("nothing:poet") is None
    assert table.adapter_refusal("tiny:poet") is None
    await table.aclose()


async def test_a_stopped_runtime_declaring_the_adapter_keeps_its_tier(route_http: Any) -> None:
    _two_replicas(route_http, held_by_a=())
    table = RoutingTable(agent_url="http://agent")
    await table.refresh()
    assert table._declares_runtime("tiny:poet")
    assert not table._declares_runtime("tiny:stranger")
    await table.aclose()
