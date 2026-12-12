"""FastAPI app factory.

The gateway's whole job is routing, so the lifespan is short: load
config, resolve auth, and build the routing table. Everything the table
needs comes from the agent topology plus each driver's `/v1/info`, so
there are no peer URLs to resolve and no clients to construct from
config.

Safe mode (`EUGENE_PLEXUS_GATEWAY_SAFE_MODE=1`) skips the on-disk config
and skips building the table. `PATCH /v1/config` still writes to disk, so
the operator's repair survives the next normal boot; inference returns
503 until then.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI

from . import __version__, credential_first, fair_queue, mcp_door, telemetry
from ._http import client_for
from .auth_state import AuthState, load_auth_state
from .client_keys import ClientKeyGuard
from .config import DEFAULT_REQUEST_TIMEOUT_SECONDS, ConfigStore
from .control_tokens import SpecialTokenSpellings
from .cors import FrontDoorCors
from .dependencies import require_operator, require_operator_or_local_agent
from .drain import DEFAULT_SECONDS as DRAIN_SECONDS
from .drain import DrainMiddleware, DrainReporter, GatewayDrain
from .library_cache import LibraryCache
from .lifecycle import AgentLifecycleClient, LifecycleManager
from .metrics import MetricsStore
from .operations import operations_read
from .outbound import Outbound
from .profiles import ProfileDefaults
from .routes import admin as admin_routes
from .routes import config as config_routes
from .routes import health as health_routes
from .routes import inference as inference_routes
from .routes import info as info_routes
from .routes import metrics as metrics_routes
from .routes import roles as roles_routes
from .routes import telemetry as telemetry_routes
from .routes import web_search as web_search_routes
from .routing import RoutingTable
from .settings import Settings, load_settings

log = logging.getLogger(__name__)

#: gateway#23: the most an owner route (config, admin) takes. A config patch
#: or a probe is a few KiB; before this the server's own limit applied.
OWNER_BODY_BYTES = 1024 * 1024


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings

    store = ConfigStore(settings.config_file)
    if settings.safe_mode:
        log.warning(
            "starting in SAFE MODE (EUGENE_PLEXUS_GATEWAY_SAFE_MODE=1); "
            "ignoring %s and running on defaults. Fix config via "
            "/v1/config, then restart without the env var.",
            settings.config_file,
        )
    else:
        store.load()
    app.state.config_store = store
    app.state.safe_mode = settings.safe_mode

    # Tests can pre-populate `app.state.auth_state` to exercise authed
    # paths; the default build reads env vars via Settings and produces
    # an auth-disabled state when the agent supplied no trust bundle
    # (dev / standalone).
    if not hasattr(app.state, "auth_state"):
        app.state.auth_state = load_auth_state(
            trust_bundle_file=settings.trust_bundle_file,
            trust_authority=settings.trust_authority,
            auth_recipient=settings.auth_recipient,
            service_token=settings.service_token,
            master_key_b64=settings.master_key,
        )
    auth_state: AuthState = app.state.auth_state

    # Every outbound call's credential: this machine's own token here,
    # a fifteen-minute one from this node's agent anywhere else (D8).
    owns_outbound = not hasattr(app.state, "outbound")
    if owns_outbound:
        app.state.outbound = Outbound(
            recipient=auth_state.recipient,
            local_token=auth_state.service_token,
            agent_url=settings.agent_url,
        )
    outbound: Outbound = app.state.outbound

    # Retained request metrics (M8). Built before the routing table, so
    # the very first completion is recorded — the gateway is routable the
    # moment `table.start()` returns, and a store opened after it would
    # miss whatever arrived in between.
    #
    # Off in safe mode: safe mode exists to get a broken install back to
    # a config endpoint, and opening a database is one more thing that
    # can fail on the way there.
    metrics: MetricsStore | None = None
    if not hasattr(app.state, "metrics"):
        app.state.metrics = None
        if not settings.safe_mode and bool(store.get("metricsEnabled")):
            candidate = MetricsStore(
                settings.metrics_file,
                # 0 is a real answer -- keep no individual requests -- and
                # `or 7` turned it into a week while GET said 0.
                retention_days=int(
                    7
                    if store.get("metricsRetentionDays") is None
                    else store.get("metricsRetentionDays")
                ),
                rollup_enabled=bool(store.get("metricsRollupEnabled")),
            )
            try:
                await candidate.start()
            except Exception as e:
                # Never fatal. A gateway that will not serve because it
                # could not open a metrics file has traded the product
                # for its instrumentation.
                log.warning(
                    "could not open the metrics store at %s: %s. Inference is "
                    "unaffected; GET /v1/metrics will report it as disabled.",
                    settings.metrics_file,
                    e,
                )
            else:
                metrics = candidate
                app.state.metrics = candidate

    # Row 12: the numbers for a scraper and for an optional OTLP collector. Built
    # whatever the store did, so `GET /metrics` always answers; the counters need the
    # store, which tells this object of every row as it is recorded.
    def _otlp_settings() -> telemetry.OtlpSettings:
        signals = store.get("telemetryOtlpSignals") or "both"
        ratio = store.get("telemetryTraceSampleRatio")
        interval = store.get("telemetryOtlpIntervalSeconds")
        return telemetry.OtlpSettings(
            endpoint=str(store.get("telemetryOtlpEndpoint") or "").strip(),
            # Trimmed: a trailing space or newline pasted with the credential is
            # not part of it, and a header cannot carry one.
            authorization=str(store.get("telemetryOtlpAuthorization") or "").strip(),
            metrics=signals in ("metrics", "both"),
            traces=signals in ("traces", "both"),
            sample_ratio=float(1 if ratio is None else ratio),
            interval_seconds=float(interval or 60),
        )

    def _known_model(name: str) -> bool:
        table = getattr(app.state, "routing", None)
        return table is not None and (name in table.configured_slots() or table.serves(name))

    numbers = telemetry.Telemetry(
        known_model=_known_model, settings=_otlp_settings, version=__version__
    )
    app.state.telemetry = numbers
    if metrics is not None:
        metrics.observer = numbers.observe
    exporter: telemetry.OtlpExporter | None = None
    if not settings.safe_mode:
        exporter = telemetry.OtlpExporter(
            numbers,
            settings=_otlp_settings,
            gauges=lambda: telemetry.read_gauges(
                getattr(app.state, "routing", None),
                rows_dropped=metrics.rows_dropped if metrics is not None else None,
                enabled=metrics is not None,
            ),
            client_for=client_for,
        )
        exporter.start()
    app.state.otlp_exporter = exporter

    # A3: persisted, bounded-age policy from this node's agent, which relays
    # the active install authority when enrolled. No JWT signing key is needed.
    guard: ClientKeyGuard | None = None
    if not hasattr(app.state, "client_key_guard"):
        if auth_state.auth_disabled:
            # Nothing verifies here, so nothing can be revoked here.
            app.state.client_key_guard = None
        else:
            guard = ClientKeyGuard(
                agent_url=settings.agent_url,
                service_token=auth_state.service_token,
                authority=auth_state.authority,
                ttl_seconds=settings.client_key_refresh_seconds,
                max_age_seconds=settings.client_key_max_age_seconds,
                timeout_seconds=settings.client_key_timeout_seconds,
                retry_seconds=settings.client_key_retry_seconds,
                cache_file=settings.config_file.with_suffix(".client-keys.json"),
            )
            app.state.client_key_guard = guard

    # Tests inject `app.state.routing` with a pre-populated table; the
    # lifespan otherwise builds the real one and owns its teardown.
    owns_routing = False
    profiles: ProfileDefaults | None = None
    spellings: SpecialTokenSpellings | None = None
    lifecycle: LifecycleManager | None = None
    reporter: DrainReporter | None = None
    saved = LibraryCache(settings.config_file.parent / "library-cache.json")
    app.state.library_cache = saved
    if not hasattr(app.state, "routing"):
        if settings.safe_mode:
            # No table at all in safe mode, rather than an empty one:
            # "we never looked" and "we looked and found nothing" deserve
            # different answers, and the inference route says so.
            app.state.routing = None
        else:
            table = RoutingTable(
                agent_url=settings.agent_url,
                outbound=outbound,
                request_timeout_seconds=float(
                    store.get("requestTimeoutSeconds") or DEFAULT_REQUEST_TIMEOUT_SECONDS
                ),
                refresh_seconds=lambda: float(store.get("routingRefreshSeconds") or 15),
                # Read live, so a PATCH takes effect on the next request.
                slots=lambda: store.get("modelSlots"),
                strategy=lambda: store.get("loadBalancing"),
                affinity=lambda: store.get("conversationAffinity"),
                # Live too (GS7): the next search follows a PATCH.
                search_order=lambda: store.get("webSearchOrder"),
                # Live, like the two above it: `controlUrl` is documented
                # as taking effect on the next routing refresh.
                control_url=lambda: store.get("controlUrl"),
                # CB3: a turn waits for room in a shared pool as long as a
                # request waits for a model to load.
                room_wait_seconds=lambda: float(store.get("swapWaitSeconds") or 120),
                # Row 14 (LD3): live, so a PATCH applies to the next turn.
                move_by_first_token=lambda: store.get("moveByFirstToken"),
                move_penalty_ms=lambda: store.get("moveFirstTokenPenaltyMs"),
                spread_by_tokens=lambda: store.get("spreadByTokensHeld"),
            )
            if metrics is not None:
                # Row 14: each runtime's prefill rate and answer time from the
                # retained attempts, so a restart does not start from nothing.
                table.prefill.seed(await asyncio.to_thread(metrics.prefill_samples))
            app.state.routing = table
            owns_routing = True
            profiles = ProfileDefaults(
                settings.agent_url, auth_state.service_token, store.get, saved=saved
            )
            app.state.profile_defaults = profiles
            spellings = SpecialTokenSpellings(
                settings.agent_url, auth_state.service_token, saved=saved
            )
            app.state.special_tokens = spellings
            # Awaited, so the gateway is routable the moment it serves.
            await table.start()
            # Lifecycle policy rides on the same table: idle unload and
            # start on demand, with the gateway's own service token.
            lifecycle = LifecycleManager(
                table,
                client=AgentLifecycleClient(outbound),
                swap_wait_seconds=lambda: float(store.get("swapWaitSeconds") or 120),
                idle_check_seconds=lambda: float(store.get("idleCheckSeconds") or 15),
            )
            await lifecycle.start()
            app.state.lifecycle = lifecycle
            # Row 13: this gateway's reports on runtimes whose agents drain them.
            reporter = DrainReporter(table, report=lifecycle.client.report_drain)
            await reporter.start()
            app.state.drain_reporter = reporter

    # Row 11: a stop signal refuses the line's waiters at once (`__main__`).
    app.state.loop = asyncio.get_running_loop()
    # Row 79: `/mcp`'s session manager, for the gateway's lifetime.
    door = mcp_door.McpDoor()
    app.state.mcp = door
    try:
        async with door.running():
            yield
    finally:
        if reporter is not None:
            await reporter.aclose()
        await app.state.gateway_drain.aclose()
        # Row 11: every waiter is refused `shutting_down`, never left hanging.
        close_queue(app)
        if exporter is not None:
            await exporter.aclose()
        store_client = getattr(app.state, "store_client", None)
        if store_client is not None:
            await store_client.aclose()
        if profiles is not None:
            await profiles.aclose()
        if spellings is not None:
            await spellings.aclose()
        await saved.aclose()
        if lifecycle is not None:
            await lifecycle.aclose()
        if owns_routing and app.state.routing is not None:
            await app.state.routing.aclose()
        if guard is not None:
            await guard.aclose()
        if owns_outbound:
            await outbound.aclose()
        # Last, so rows queued by requests still in flight during
        # shutdown are flushed rather than dropped.
        if metrics is not None:
            await metrics.aclose()


def close_queue(app: FastAPI) -> None:
    """Refuse every request waiting in the fair queue `shutting_down`, and every
    later one (row 11). Row 13's drain of what runs is `drain.GatewayDrain`."""
    routing = getattr(app.state, "routing", None)
    if routing is not None:
        fair_queue.of(routing).close()


def _drain_seconds(app: FastAPI) -> float:
    """`shutdownDrainSeconds` now (row 13), read when a drain starts."""
    store = getattr(app.state, "config_store", None)
    value = store.get("shutdownDrainSeconds") if store is not None else None
    return float(value) if isinstance(value, int | float) and value >= 0 else DRAIN_SECONDS


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build a FastAPI app with all routers mounted."""
    settings = settings or load_settings()

    app = FastAPI(
        title="Eugene Plexus — gateway",
        description=(
            "One OpenAI-compatible endpoint over every configured backend. "
            "Routes, load-balances and fails over; holds no backend knowledge."
        ),
        version=__version__,
        lifespan=_lifespan,
    )
    app.state.settings = settings
    # Row 13: a restart or a stop finishes the answers in flight first. The
    # server's own exit hook is set by `__main__`; unset, it exits directly.
    app.state.gateway_drain = GatewayDrain(app, seconds=lambda: _drain_seconds(app))

    # Health stays unauthenticated — supervisors and load balancers need
    # to probe it without holding credentials.
    app.include_router(health_routes.router)

    # Operator-only: config edits and admin actions ride on the UI's
    # session token. Service tokens are rejected here, because a peer
    # component has no business restarting the gateway.
    operator_only = [Depends(require_operator)]
    # gateway#23: each router's credential, as `CredentialFirst` checks it
    # before the body is read. A router mounted here with a gate belongs in it.
    owner_gates = credential_first.gates_for(
        [
            (config_routes.router, require_operator),
            (roles_routes.router, operations_read),
            (admin_routes.router, require_operator),
            (admin_routes.drain_router, require_operator_or_local_agent),
            (info_routes.router, require_operator),
            (metrics_routes.router, operations_read),
        ]
    )
    app.include_router(config_routes.router, dependencies=operator_only)
    # Row 39: a person with an operations power reads roles and the metrics
    # summary (`operations.py`); every other route here is the owner's.
    operations_or_owner = [Depends(operations_read)]
    app.include_router(roles_routes.router, dependencies=operations_or_owner)
    app.include_router(admin_routes.router, dependencies=operator_only)
    # Row 13: the drain also takes this machine's own agent, which drains its
    # gateway before every stop (the reviewer's first target).
    app.include_router(
        admin_routes.drain_router, dependencies=[Depends(require_operator_or_local_agent)]
    )
    app.include_router(info_routes.router, dependencies=operator_only)
    # Metrics are operator-only too, and unlike other reads they do not
    # accept a service token: no component needs them, and model names
    # plus traffic volumes are not nothing on a shared tailnet.
    app.include_router(metrics_routes.router, dependencies=operations_or_owner)
    # Row 12: `GET /metrics` and `GET /v1/metrics/export` take an operator session or
    # a client key that may read metrics, and check which in their own dependency.
    app.include_router(telemetry_routes.router)

    # The front door accepts operator OR service tokens: a UI playground
    # and another component are both legitimate callers. Declared on the
    # router's own routes, so this is just the mount.
    app.include_router(inference_routes.router)
    app.include_router(web_search_routes.router)
    # Row 53: OpenAI's Files and Uploads, and Anthropic's Files API, over the
    # install's store. Each verifies its caller in its own body (`files_door`).
    from . import files_door

    app.include_router(files_door.router)
    # Row 78: Gemini's Files and cachedContents over the same store files.
    from . import gemini_caches, gemini_files

    app.include_router(gemini_files.router)
    app.include_router(gemini_caches.router)
    # Row 54: a stored response by id, its input items, and conversations. After the
    # inference routes, so `/v1/responses/compact` and `/input_tokens` match first.
    from . import stored_responses

    app.include_router(stored_responses.router)

    # CORS on the three OpenAI-compatible paths, and on nothing else, so a
    # browser-based client -- the playground's direct mode among them --
    # can use the front door the way a non-browser client always could.
    # Configured live from the store; see `cors.py`.
    from . import front_door_checks
    from .admission import ClientAdmissionMiddleware
    from .door_body_limit import DoorBodyLimit
    from .gemini import BODY_PATHS, QueryKeyRedaction
    from .gemini_body_limit import GeminiBodyLimit

    # Row 13: added first, so it runs inside the admission middleware, which
    # answers its refusals and cuts in each door's own shape.
    app.add_middleware(DrainMiddleware)
    app.add_middleware(ClientAdmissionMiddleware)

    # Every body-taking door a client key can reach, not only chat: an
    # embeddings batch or a decision's state is read and parsed whole just
    # the same (the decision door reads it twice), so an unbounded one is
    # the same memory exhaustion. A new body-taking front-door route
    # belongs here.
    # gateway#24: the vendored `InferenceBodyLimit`, matched as the router matches a
    # path, so `/v1/chat/completions%0A` is bounded as `/v1/chat/completions` is.
    app.add_middleware(
        DoorBodyLimit,
        paths=set(BODY_PATHS)
        | {
            "/v1/chat/completions",
            "/v1/web_search",
            "/v1/messages",
            # The counts check a client key in their own bodies and read a whole JSON body
            # like their parents do. Left out, a key holder could post unbounded JSON to
            # them (`tests/test_front_door_paths.py` finds such doors from their handlers).
            "/v1/messages/count_tokens",
            "/v1/embeddings",
            # MR6: a question and up to 1,000 passages, read and parsed whole.
            "/v1/rerank",
            "/v1/systemone",
            "/v1/responses",
            "/v1/responses/input_tokens",
            "/v1/responses/compact",
            "/v1/audio/speech",
            # P4: a generation is a small JSON body; variations only refuse.
            "/v1/images/generations",
            "/v1/images/variations",
            # P6: text and at most a few images, as chat carries them.
            "/v1/moderations",
            # P6: a prompt and a suffix, as chat carries text.
            "/v1/completions",
        },
        driver=False,
        # P3b: OpenAI's 25 MiB upload plus the form's other fields. The
        # route checks the file itself against 25 MiB exactly.
        limits={
            "/v1/audio/transcriptions": 26 * 1024 * 1024,
            "/v1/audio/translations": 26 * 1024 * 1024,
            # P4: 25 MiB of images, as multipart or as base64 data: URLs in
            # JSON (33.4 MiB); the route checks the images themselves.
            "/v1/images/edits": 36 * 1024 * 1024,
            # P5: a first frame of up to 25 MiB, as a file or a data: URL.
            "/v1/videos": 36 * 1024 * 1024,
            # Row 79: a JSON-RPC message, a prompt and its files as text.
            mcp_door.PATH: mcp_door.BODY_BYTES,
        },
    )
    app.add_middleware(GeminiBodyLimit)
    # The files doors carry an id in their paths, which the shared limit
    # (exact paths) cannot match.
    app.add_middleware(files_door.FilesBodyLimit)
    # gateway#24: each public door's own credential check, before the limits above
    # read a byte of the body. Inside `QueryKeyRedaction`, which sets Gemini's
    # `?key=` aside for it, and inside CORS, so a browser still reads the refusal
    # (and, since this move, a 413 too).
    app.add_middleware(
        credential_first.FrontDoorFirst,
        doors=credential_first.doors_for(
            [
                inference_routes.router,
                web_search_routes.router,
                files_door.router,
                gemini_files.router,
                gemini_caches.router,
            ],
            front_door_checks.check_for,
        ),
    )
    app.add_middleware(FrontDoorCors)
    app.add_middleware(QueryKeyRedaction)
    # gateway#23: added last, so it runs first. An owner route's credential is
    # checked before any body byte is read, and its body is then bounded.
    app.add_middleware(credential_first.CredentialFirst, gates=owner_gates, limit=OWNER_BODY_BYTES)
    return app
