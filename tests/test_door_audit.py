"""Route-audit invariants across every front door mounted on `create_app()`.

Every API door lives in its own module under `routes/doors/` (plus
`routes/web_search.py`, `files_door.py`, and `stored_responses.py`). This
audit inspects the assembled FastAPI application directly so a new or edited
door cannot silently skip a body limit, drop auth/admission, or change a
mounted path or HTTP method, and a new owner (config, admin) route cannot
read a body before it checks the credential (gateway#23).
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from eugene_plexus_gateway import door_paths, files_door, gemini, stored_responses
from eugene_plexus_gateway.admission import CLIENT_ADMISSION_PATHS, ClientAdmissionMiddleware
from eugene_plexus_gateway.app import OWNER_BODY_BYTES, create_app
from eugene_plexus_gateway.body_limit import InferenceBodyLimit
from eugene_plexus_gateway.credential_first import BODY_METHODS, CredentialFirst
from eugene_plexus_gateway.dependencies import require_authorized
from eugene_plexus_gateway.door_body_limit import DoorBodyLimit
from eugene_plexus_gateway.gemini_body_limit import GeminiBodyLimit
from eugene_plexus_gateway.routes import inference as inference_facade
from eugene_plexus_gateway.settings import Settings
from tests.conftest import FakeDriverClient, FakeInstall, make_routing_table
from tests.test_credential_first import MIB, send_raw

#: Modules that define non-front-door routes (health, operator config/admin,
#: roles, info, metrics, telemetry). Every other `APIRoute` on `create_app()`
#: is audited as a front-door route.
_NON_FRONT_DOOR_MODULES = frozenset(
    {
        "eugene_plexus_gateway.routes.health",
        "eugene_plexus_gateway.routes.config",
        "eugene_plexus_gateway.routes.roles",
        "eugene_plexus_gateway.routes.admin",
        "eugene_plexus_gateway.routes.info",
        "eugene_plexus_gateway.routes.metrics",
        "eugene_plexus_gateway.routes.telemetry",
    }
)

#: POST routes in `stored_responses` that never read the request body (they
#: immediately return a static 400 or 404 envelope).
_BODY_LESS_POST_REFUSALS = frozenset(
    {
        "/v1/responses/{response_id}/cancel",
        "/v1/responses/{rest:path}",
    }
)

#: Expected inference & model front doors with their exact paths and HTTP methods.
EXPECTED_API_DOORS: dict[str, set[str]] = {
    # Model catalog & Gemini API
    "/v1/models": {"GET"},
    "/v1beta/models": {"GET"},
    "/v1/models/{model:path}": {"GET"},
    "/v1beta/models/{model:path}": {"GET"},
    "/v1/models/{model:path}:generateContent": {"POST"},
    "/v1beta/models/{model:path}:generateContent": {"POST"},
    "/v1/models/{model:path}:streamGenerateContent": {"POST"},
    "/v1beta/models/{model:path}:streamGenerateContent": {"POST"},
    "/v1/models/{model:path}:countTokens": {"POST"},
    "/v1beta/models/{model:path}:countTokens": {"POST"},
    # OpenAI chat & completions
    "/v1/chat/completions": {"POST"},
    "/v1/completions": {"POST"},
    # Anthropic Messages
    "/v1/messages": {"POST"},
    "/v1/messages/count_tokens": {"POST"},
    # OpenAI Responses
    "/v1/responses": {"POST"},
    "/v1/responses/compact": {"POST"},
    "/v1/responses/input_tokens": {"POST"},
    # Embeddings, moderations, rerank, SystemOne, web search
    "/v1/embeddings": {"POST"},
    "/v1/moderations": {"POST"},
    "/v1/rerank": {"POST"},
    "/v1/systemone": {"POST"},
    "/v1/web_search": {"POST"},
    # Audio
    "/v1/audio/speech": {"POST"},
    "/v1/audio/transcriptions": {"POST"},
    "/v1/audio/translations": {"POST"},
    # Images
    "/v1/images/generations": {"POST"},
    "/v1/images/edits": {"POST"},
    "/v1/images/variations": {"POST"},
    # Videos
    "/v1/videos": {"GET", "POST"},
    "/v1/videos/{video_id}": {"GET"},
    "/v1/videos/{video_id}/content": {"GET"},
    # Row 79: Eugene's own MCP server; GET and DELETE answer 405 after the credential.
    "/mcp": {"POST", "GET", "DELETE"},
}


def _walk_routes(routes: list) -> Iterator[APIRoute]:
    for route in routes:
        if isinstance(route, APIRoute):
            yield route
        elif hasattr(route, "original_router"):
            yield from _walk_routes(route.original_router.routes)


def _handler_source(route: APIRoute) -> str:
    try:
        return inspect.getsource(route.endpoint)
    except (OSError, TypeError):
        return ""


def _front_door_routes(settings: Settings) -> list[APIRoute]:
    app = create_app(settings=settings)
    return [
        r for r in _walk_routes(app.routes) if r.endpoint.__module__ not in _NON_FRONT_DOOR_MODULES
    ]


def _inference_door_routes(settings: Settings) -> list[APIRoute]:
    return [
        r
        for r in _front_door_routes(settings)
        if r.endpoint.__module__.startswith("eugene_plexus_gateway.routes.doors.")
        or r.endpoint.__module__ == "eugene_plexus_gateway.routes.web_search"
    ]


def test_every_expected_api_door_is_mounted_with_exact_paths_and_methods(
    settings: Settings,
) -> None:
    """Every API door is mounted on `create_app()` with identical paths, HTTP methods,
    and route precedence."""
    app = create_app(settings=settings)
    mounted = list(_walk_routes(app.routes))
    by_path: dict[str, set[str]] = {}
    for route in mounted:
        by_path.setdefault(route.path, set()).update(route.methods)

    for path, expected_methods in EXPECTED_API_DOORS.items():
        assert path in by_path, f"expected API door missing from create_app(): {path}"
        assert expected_methods <= by_path[path], (
            f"API door {path} methods mismatch: expected {sorted(expected_methods)}, "
            f"got {sorted(by_path[path])}"
        )

    # Registration order invariants: specific routes precede wildcard path templates.
    order = [r.path for r in mounted]
    assert order.index("/v1/models") < order.index("/v1/models/{model:path}")
    assert order.index("/v1beta/models") < order.index("/v1beta/models/{model:path}")
    assert order.index("/v1/responses/compact") < order.index("/v1/responses/{response_id}")
    assert order.index("/v1/responses/input_tokens") < order.index("/v1/responses/{response_id}")
    assert order.index("/v1/responses") < order.index("/v1/responses/{rest:path}")


def test_every_body_taking_front_door_route_has_a_body_limit(settings: Settings) -> None:
    """Every body-taking front-door route is bounded by `InferenceBodyLimit`,
    `GeminiBodyLimit`, `FilesBodyLimit`, or route-level `MAX_BODY_BYTES`."""
    app = create_app(settings=settings)
    middleware_classes = {m.cls for m in app.user_middleware}
    assert DoorBodyLimit in middleware_classes
    assert issubclass(DoorBodyLimit, InferenceBodyLimit)
    assert GeminiBodyLimit in middleware_classes
    assert files_door.FilesBodyLimit in middleware_classes

    inference_limit = next(m for m in app.user_middleware if m.cls is DoorBodyLimit)
    inference_bounded = set(inference_limit.kwargs["paths"]) | set(
        inference_limit.kwargs.get("limits") or {}
    )
    gemini_bounded = set(gemini.BODY_PATHS)
    files_bounded = set(files_door.BODY_LIMITS)

    assert stored_responses.MAX_BODY_BYTES > 0
    stored_body_source = inspect.getsource(stored_responses._body)
    assert "MAX_BODY_BYTES" in stored_body_source

    body_methods = {"POST", "PUT", "PATCH"}
    front_doors = _front_door_routes(settings)
    assert front_doors, "expected front-door routes on create_app()"

    uncovered: list[str] = []
    for route in front_doors:
        if not (route.methods & body_methods):
            continue
        if route.path in _BODY_LESS_POST_REFUSALS:
            src = _handler_source(route)
            assert "request.json(" not in src and "request.body(" not in src
            assert "request.stream(" not in src and "_body(" not in src
            continue

        covered_by_inference = route.path in inference_bounded
        covered_by_gemini = route.path in gemini_bounded
        covered_by_files = route.path in files_bounded
        covered_by_route_max = (
            route.endpoint.__module__ == "eugene_plexus_gateway.stored_responses"
            and "_body(request)" in _handler_source(route)
        )
        if not (
            covered_by_inference or covered_by_gemini or covered_by_files or covered_by_route_max
        ):
            uncovered.append(f"{sorted(route.methods)} {route.path}")

    assert not uncovered, f"body-taking front-door route(s) without a body limit: {uncovered}"


def test_every_inference_door_route_invokes_auth_and_admission(settings: Settings) -> None:
    """Every inference door route enforces auth (`require_authorized` or door-level
    `authorize()`) and is covered by `ClientAdmissionMiddleware`."""
    app = create_app(settings=settings)
    assert any(m.cls is ClientAdmissionMiddleware for m in app.user_middleware)

    routes = _inference_door_routes(settings)
    assert len(routes) >= len(EXPECTED_API_DOORS)

    in_body_auth_calls = (
        "anthropic.authorize(",
        "responses.authorize(",
        "gemini.authorize(",
    )
    missing_auth: list[str] = []
    missing_admission: list[str] = []

    for route in routes:
        deps = [d.call for d in route.dependant.dependencies]
        src = _handler_source(route)
        has_auth = require_authorized in deps or any(call in src for call in in_body_auth_calls)
        if not has_auth:
            missing_auth.append(f"{sorted(route.methods)} {route.path}")

        in_admission = route.path in CLIENT_ADMISSION_PATHS or door_paths.matches(
            route.path, CLIENT_ADMISSION_PATHS
        )
        if not in_admission:
            missing_admission.append(f"{sorted(route.methods)} {route.path}")

    assert not missing_auth, f"inference door route(s) missing auth: {missing_auth}"
    assert not missing_admission, (
        f"inference door route(s) missing ClientAdmissionMiddleware coverage: {missing_admission}"
    )


def test_inference_facade_preserves_backward_compatible_exports() -> None:
    """Callers and tests importing from `eugene_plexus_gateway.routes.inference`
    keep receiving `router`, route handlers, helpers, and the historical logger name."""
    expected_symbols = (
        "router",
        "log",
        "list_models",
        "retrieve_model",
        "create_gemini_content",
        "create_chat_completion",
        "create_completion",
        "create_anthropic_message",
        "count_anthropic_message_tokens",
        "create_response",
        "compact_response",
        "count_response_input_tokens",
        "create_embedding",
        "create_moderation",
        "create_rerank",
        "create_speech",
        "create_transcription",
        "create_translation",
        "create_image",
        "create_image_edit",
        "create_image_variation",
        "create_video",
        "list_videos",
        "retrieve_video",
        "download_video",
        "create_decision",
        "_Serving",
        "_Failure",
        "_Recording",
        "_no_such_model",
        "_tools_unsupported",
        "_driver_failure_status",
        "_affinity_kind",
        "_cannot_count",
        "_cannot_count_in_openai_words",
        "_swap_wait_seconds",
    )
    missing = [name for name in expected_symbols if not hasattr(inference_facade, name)]
    assert not missing, f"routes.inference facade missing re-exported symbols: {missing}"
    assert inference_facade.log.name == "eugene_plexus_gateway.routes.inference"


def test_every_body_taking_owner_route_checks_its_credential_before_its_body(
    settings: Settings, install: FakeInstall, fake_driver: FakeDriverClient
) -> None:
    """gateway#23: every body-taking route that is not a front door (config, admin,
    roles, info, metrics, telemetry) answers an unauthenticated request without reading
    a byte of its body, and bounds an operator's body at `OWNER_BODY_BYTES`. Found from
    the routes, and checked by sending, so a new owner route cannot be missed."""
    app = create_app(settings=settings)
    app.state.routing = make_routing_table(fake_driver)
    app.state.auth_state = install.auth_state()
    app.state.request_exit = lambda: None
    # Added last, so it runs before every other middleware, the body limits among them.
    assert app.user_middleware[0].cls is CredentialFirst
    assert app.user_middleware[0].kwargs["limit"] == OWNER_BODY_BYTES

    owner_routes = [
        (method, route.path)
        for route in _walk_routes(app.routes)
        if route.endpoint.__module__ in _NON_FRONT_DOOR_MODULES
        for method in sorted(route.methods & BODY_METHODS)
    ]
    # The walk must find the routes it exists for, or every assertion below holds of nothing.
    assert {
        ("PATCH", "/v1/config"),
        ("POST", "/v1/config/test"),
        ("POST", "/v1/runtimes/switch"),
        ("POST", "/v1/admin/drivers/probe"),
    } <= set(owner_routes)

    read_first: list[str] = []
    unbounded: list[str] = []
    session = f"Bearer {install.session()}".encode()
    # The router also serves `/v1/config\n` (`%0A`) as `/v1/config` (review of gateway#23).
    spellings = [
        (method, spelled) for method, path in owner_routes for spelled in (path, path + "\n")
    ]
    with TestClient(app) as client:
        for method, path in spellings:
            assert "{" not in path, f"{path}: send_raw needs a sample value for its parameter"
            status, _, reads = send_raw(client, method, path, size=MIB)
            if status != 401 or reads:
                read_first.append(f"{method} {path} -> {status}, {reads} read(s)")
            if path.rstrip("\n") in ("/v1/admin/restart", "/v1/admin/drain"):
                continue  # an operator's call would restart or drain the gateway under test
            status, _, _ = send_raw(
                client,
                method,
                path,
                size=OWNER_BODY_BYTES + 1,
                headers=[(b"authorization", session)],
            )
            if status != 413:
                unbounded.append(f"{method} {path} -> {status}")
    assert not read_first, f"owner route(s) that read a body before the credential: {read_first}"
    assert not unbounded, f"owner route(s) without the owner body limit: {unbounded}"
