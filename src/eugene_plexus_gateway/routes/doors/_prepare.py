"""Shared chat-shaped request preparation, driver translation, and token counting."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse

from ... import (
    admission,
    affinity,
    anthropic,
    chat_contract,
    control_tokens,
    fair_queue,
    ignored_settings,
    remote_mcp,
    repetition,
    responses,
    server_tools,
    system_placement,
)
from ..._generated.driver_models import AudioOutputFormat as DriverAudioOutputFormat
from ..._generated.driver_models import (
    AudioOutputRequest,
    CompletionPrompt,
    DriverModel,
    GenerateRequest,
    Message,
    Role,
)
from ..._generated.driver_models import NamedToolChoice as DriverNamedToolChoice
from ..._generated.driver_models import Prediction as DriverPrediction
from ..._generated.driver_models import PromptCacheRetention as DriverPromptCacheRetention
from ..._generated.driver_models import ReasoningEffort as DriverReasoningEffort
from ..._generated.driver_models import ResponseFormat as DriverResponseFormat
from ..._generated.driver_models import ServiceTier as DriverServiceTier
from ..._generated.driver_models import Tool as DriverTool
from ..._generated.driver_models import ToolChoice as DriverToolChoice
from ..._generated.driver_models import Verbosity as DriverVerbosity
from ..._generated.driver_models import WebSearchOptions as DriverWebSearchOptions
from ..._generated.models import (
    ChatCompletionMessage,
    ChatCompletionRequest,
    OutputCap,
    OutputCapSource,
    ResponseFormat,
    Tool,
)
from ...config import ConfigStore
from ...disconnect import ClientGone, serve_while_connected
from ...driver_client import DriverClient, DriverError, TieredClient
from ...images import attachment_kinds
from ...lifecycle import WakeResult
from ...routing import COMING_UP, Resolution, RoutingTable, current_attempts, takes
from ._shared import (
    _affinity_kind,
    _any_backend_carries_tools,
    _await_starting,
    _Failure,
    _lifecycle,
    _metrics,
    _no_door_yet,
    _no_such_model,
    _not_ready,
    _Recording,
    _routing,
    _routing_info,
    _serve_failure,
    _still_starting,
    _store,
    _tools_unsupported,
    _wrong_surface,
)


@dataclass(slots=True)
class _Serving:
    """Everything a door needs once routing has decided.

    R4's one real refactor. `create_chat_completion` used to hold the
    routing phase inline, and a second front door would either have
    duplicated it or reached past it into a driver. Duplicating it is
    the worse of the two: it is where the surface refusal, the tools
    refusal, the refresh-and-wake and -- crucially -- the **recording**
    live, and a door that skipped the recording would be invisible to
    `GET /v1/metrics`. That is M8's finding (the envelope is the wrong
    recording point, and the streaming path was not it) arriving in a
    new place before it could bite twice.
    """

    client: DriverClient
    table: RoutingTable
    generate: GenerateRequest
    rec: _Recording
    started: float
    waited_ms: int
    swapped_in: bool
    #: Why a search that would be removed rather than refused could not run
    #: (P8, the Responses door), for the door to say so.
    search_blocked: str | None = None
    #: The output cap sent to whichever candidate answers, and where it
    #: came from (2026-10-10), read once the client knows who answered.
    output_cap: Callable[[Any], OutputCap | None] = lambda _client: None
    #: What the backend the first attempt goes to does not honour, of what the
    #: caller sent (2026-10-12): its driver's field names, matched by value
    #: against its listing's `settingsNotHonoured` before anything is sent
    #: (`ignored_settings.not_honoured`). Each door says it on its own
    #: `x-eugene-plexus-ignored-settings`, in its own words, so a stream's head
    #: never waits for the backend to speak. **Fixed when the head is built**:
    #: a failover after it cannot change it (`TieredClient.model_asked_first`).
    #: **That is a stream's header, and only a stream's**: a whole answer has no
    #: head to send early, so it is named after the call from the backend that
    #: served it (`not_honoured_by_answer`).
    not_honoured: tuple[str, ...] = ()
    #: The model entry the first attempt goes to (what `not_honoured` was read from).
    first_entry: DriverModel | None = None

    def carries_cache_control(self, *, answered: bool = False) -> bool:
        """Whether the backend lists the client's `cache_control` as carried (PC6): the
        first attempt's for a stream's head, the one that answered for a whole answer
        (`not_honoured_by_answer` says why the two differ)."""
        entry = self.first_entry
        if answered and (served := getattr(self.client, "served_candidate", None)) is not None:
            entry = getattr(self.client, "entries", {}).get(served)
        caps = getattr(entry, "capabilities", None)
        return "cacheControl" in (getattr(caps, "supportedSettings", None) or [])

    def not_honoured_by_answer(self) -> tuple[str, ...]:
        """What the backend that ANSWERED does not honour, of what the caller sent.

        **For a whole answer**, built after the call. The first attempt's read
        (`not_honoured`) is what a stream's head must say, being on the wire before
        any backend has been asked; a whole answer's header can wait for the call,
        and a failover in it moves the answer to another backend, whose listing
        is the one that says what was ignored: Strata answering after a backend
        that honours `required` failed was named from the failed backend's
        listing, and said nothing. Read from the candidate that served it
        (`TieredClient.served_candidate`, which the search loop's wrapper passes
        on), by the entry it was picked as (`entries`). A candidate with no entry
        has no listing, so nothing is named; the first attempt's names are used
        only when nobody is known to have answered.
        """
        answered = getattr(self.client, "served_candidate", None)
        if answered is None:
            return self.not_honoured
        return _not_honoured_by(getattr(self.client, "entries", {}).get(answered), self.generate)


def _drops_reasoning_effort(entry: DriverModel | None, generate: GenerateRequest) -> bool:
    caps = entry.capabilities if entry is not None else None
    return generate.reasoningEffort is not None and "reasoningEffort" not in (
        caps.supportedSettings or [] if caps is not None else []
    )


def _not_honoured_by(entry: DriverModel | None, generate: GenerateRequest) -> tuple[str, ...]:
    """What `generate` carries and the backend listed as `entry` does not honour.

    Includes an effort preference omitted for a backend that does not list support.
    """
    names = ignored_settings.not_honoured(
        getattr(getattr(entry, "capabilities", None), "settingsNotHonoured", None), generate
    )
    if (
        "reasoningEffort" in (generate.callerSettings or [])
        and _drops_reasoning_effort(entry, generate)
        and "reasoningEffort" not in names
    ):
        names = (*names, "reasoningEffort")
    return names


async def _prepare(
    request: Request,
    body: ChatCompletionRequest,
    *,
    surface: str,
    instead: str,
    install_max_tokens: bool = True,
    completion: CompletionPrompt | None = None,
    search: server_tools.SearchPlan | None = None,
    image: server_tools.ImagePlan | None = None,
    mcp: remote_mcp.McpPlan | None = None,
) -> _Serving | _Failure:
    """Resolve, refuse, refresh, wake, and start the clock.

    Shared by both front doors. Returns the thing to serve with, or the
    refusal to render -- and the refusal is a `_Failure` rather than a
    response, because the two doors shape errors differently and must
    not word them differently.
    """
    # The routing phase starts here, and it used to be unmeasured: the
    # clock below is taken after the wake, so resolving, picking and any
    # refresh happened before anything was timing. A refresh does HTTP
    # to the agent and to every driver, inside the request that
    # triggered it, so "before the clock starts" was not the same as
    # "free".
    # Checked now, and the key's lease acquired when the turn leaves its line
    # (`TieredClient._admit`, row 11), where the runtimes it may go to are known.
    await admission.authorize(request, body.model, streamed=bool(body.stream), defer=True)
    repetition_override = request.headers.get(repetition.HEADER)
    if repetition_override is not None and repetition_override not in repetition.MODES:
        return _Failure(
            code=400,
            message=f"{repetition.HEADER} must be off, observe, or stop.",
            error_type="invalid_request_error",
            param=repetition.HEADER,
        )
    arrived = time.perf_counter()
    refreshed = False

    constraints = _to_generate_request(body, _store(request), install_max_tokens=install_max_tokens)
    table = _routing(request)
    if table is None:
        return _Failure(
            code=503,
            message="The gateway is starting up or in safe mode; no routing table exists yet.",
            error_type="service_unavailable",
        )

    # P8: a search this install can run is a search any tool-calling model
    # can make, so admission stops asking for a backend that searches
    # itself; `server_tools.searchable` keeps both kinds below. A search it
    # cannot run keeps P2c's rule (only a model that searches itself), and
    # the refusal says why nothing else could.
    blocked: str | None = None
    searching = False
    search_blocked: str | None = None
    if search is not None:
        # Decided here, after `admission.authorize` has read the key's
        # limits: before it, a local-only key and a key denied web search
        # would both read as unrestricted.
        blocked = server_tools.why_not(table, admission.current.get())
        searching = blocked is None
        if blocked is not None and search.when_blocked == "refuse":
            return _Failure(
                code=400,
                message=(
                    f"tools: web search could not run for this request: {blocked}. "
                    "Nothing was forwarded."
                ),
                error_type="invalid_request_error",
                param="tools",
            )
        if blocked is not None and search.when_blocked == "skip":
            search_blocked, blocked = blocked, None
        if searching:
            kept = [s for s in (constraints.callerSettings or []) if s != "webSearchOptions"]
            constraints = constraints.model_copy(
                update={"callerSettings": kept or None, "webSearchOptions": None}
            )

    # P8e: an `image_generation` tool runs through an image model chosen
    # here, after `admission.authorize` has read the key, or the request is
    # a 400 saying why (P8e-3) -- never a silent removal.
    if image is not None:
        settings = _store(request)
        chosen, reason = server_tools.image_model(
            table,
            image,
            admission.current.get(),
            settings.get("imageToolModel") if settings is not None else None,
        )
        if chosen is None:
            return _Failure(
                code=400,
                message=(
                    f"tools: image generation could not run for this request: {reason}. "
                    "Nothing was forwarded."
                ),
                error_type="invalid_request_error",
                param="tools",
            )
        image.chosen = chosen

    # Row 59b: remote MCP runs, or the request is a 400 naming why -- the
    # owner's `remoteMcp` setting, the key, a process that runs it -- read
    # after `admission.authorize` as the image tool is. Each server's tools
    # are listed here, so a server that cannot be read is answered before
    # anything streams (424, as OpenAI answers it).
    mcp_runner: remote_mcp.McpRunner | None = None
    if mcp is not None:
        settings = _store(request)
        setting = settings.get("remoteMcp") if settings is not None else None
        mcp_reason = remote_mcp.why_not(table, admission.current.get(), setting)
        if mcp_reason is not None:
            return _Failure(
                code=400,
                message=f"tools: remote MCP could not run for this request: {mcp_reason}. "
                "Nothing was forwarded.",
                error_type="invalid_request_error",
                param="tools",
            )
        mcp.reach = remote_mcp.reach_of(setting) or "off"
        # An approval whose call ran already -- in this chain or another, before
        # a restart too -- is refused before anything streams (review).
        ledger = remote_mcp.ledger_for(request.app.state)
        for answered in mcp.pending:
            if await ledger.used(answered.asked.id):
                return _Failure(
                    code=400,
                    message=f"input: the approval {answered.asked.id!r} was already used: its "
                    "call ran in another response, and one approval runs its call once. "
                    "Nothing was forwarded.",
                    error_type="invalid_request_error",
                    param="input",
                )
        mcp_runner = remote_mcp.McpRunner(table, mcp, ledger=ledger)
        try:
            await remote_mcp.list_all(mcp_runner)
        except remote_mcp.McpRefusal as refused:
            return _Failure(
                code=refused.status,
                message=refused.message,
                error_type=refused.error_type,
                param=refused.param,
            )
    looping = searching or image is not None or mcp is not None

    async def permit(resolved: Any) -> Any:
        try:
            return await admission.permitted(resolved, requirements=constraints)
        except admission.AdmissionFailure as failure:
            if blocked is not None and failure.param == "web_search_options":
                raise admission.AdmissionFailure(
                    failure.status,
                    f"{failure.message} Nor can this install search for it: {blocked}.",
                    retry=failure.retry,
                    param=failure.param,
                ) from None
            raise

    native: set[tuple[str | None, str, str | None]] = set()

    async def resolve() -> Any:
        nonlocal native
        resolved = await permit(table.resolve(body.model))
        if looping:
            # An image and an MCP call are made only here, so with either asked
            # for every candidate must call tools, a backend that searches
            # itself too.
            resolved, native = server_tools.searchable(
                resolved, native_ok=image is None and mcp is None
            )
        return resolved

    resolution = await resolve()
    if not resolution.has_backends():
        if looping and (await permit(table.resolve(body.model))).has_backends():
            message = (
                (
                    f"No backend serving {body.model!r} can make images: image generation "
                    "here is offered to the model as a tool, and none of its backends calls "
                    "tools. Choose a model whose backend supports tool calling. Nothing was "
                    "forwarded or woken."
                )
                if image is not None
                else (
                    f"No backend serving {body.model!r} can call MCP tools: remote MCP tools "
                    "are offered to the model as functions, and none of its backends calls "
                    "tools. Choose a model whose backend supports tool calling. Nothing was "
                    "forwarded or woken."
                )
                if mcp is not None
                else (
                    f"No backend serving {body.model!r} can search the web: it neither runs "
                    "web search itself nor calls tools, and a search this install runs is "
                    "offered to the model as a tool. Choose a model whose backend supports "
                    "tool calling. Nothing was forwarded or woken."
                )
            )
            return _Failure(
                code=400, message=message, error_type="invalid_request_error", param="tools"
            )
        return _no_such_model(body.model, table)

    # An embeddings-only model, named on the chat surface. Refused by
    # name here rather than passed down to fail as whatever the backend
    # happens to say -- the library will happily discover, download and
    # launch a dedicated embedding model, so this is a mistake an
    # operator can make entirely inside our own UI.
    surfaces = resolution.surfaces()
    if surfaces and surface not in surfaces:
        # A decision-only model deserves the decision door's name, not
        # the embeddings surface the caller was going to be pointed at.
        if surfaces == ["decisions"]:
            instead = "/v1/systemone"
        return _wrong_surface(body.model, surfaces, wanted=surface, instead=instead)
    if not surfaces and (reported := resolution.reported_surfaces()):
        return _no_door_yet(body.model, reported, wanted=surface)

    # **Refused here, never stripped.** Checked before a backend is
    # picked, because the answer must not depend on which replica the
    # balancer happens to choose: a model that is tool-capable on two of
    # three backends would otherwise work twice and fail once, which is
    # the worst possible way to learn about it.
    if body.tools and not _any_backend_carries_tools(resolution):
        return _tools_unsupported(body.model, len(resolution.backends()))

    # Nothing eligible: first make sure that is still true — the snapshot
    # can be a refresh interval behind the agent about readiness, and the
    # first live run met exactly that seam. Then wake a `startOnDemand`
    # runtime if the slot has one, wait for it, and try again. A tier
    # with a startable runtime is awaited rather than skipped — see the
    # lifecycle module.
    needs = attachment_kinds(body.messages)
    if chat_contract.wants_audio(body):
        # Routed like an attachment: only to a model that confirms it.
        needs = needs | {"audio_output"}
    # P6: a raw completion goes only to a model that continues raw text,
    # and its suffix only to one that fills in the middle, in every tier.
    only = "completion" if completion is not None else None
    if completion is not None:
        needs = frozenset({"fill_in_middle"}) if completion.suffix is not None else frozenset()
    wake: WakeResult | None = None
    # PC4: the conversation this request continues, so the balancer can
    # send it back to the replica that holds its prompt. A door that knows
    # the client's own session (the Anthropic door) leaves it on the request.
    conversation = affinity.key_for(
        body,
        getattr(request.state, "affinity_key", None),
        # Row 54: a stored conversation's id or a chain's first response, first.
        chain=getattr(request.state, "affinity_chain", None),
    )
    # gateway#19: the kind of key that placed it, for its metrics row.
    placed_by = (
        _affinity_kind(conversation, getattr(request.state, "affinity_key", None))
        if table.affinity_on()
        else None
    )
    client = table.pick(resolution, needs=needs, surface=only, affinity=conversation)
    if client is None and await table.refresh_if_stale():
        refreshed = True
        resolution = await resolve()
        if not resolution.has_backends():
            return _no_such_model(body.model, table)
        client = table.pick(resolution, needs=needs, surface=only, affinity=conversation)
    # What the balancer saw, read before the wake so the numbers are the
    # ones the decision was made on. Read even when only one backend is
    # eligible; `_record` decides whether it is worth keeping.
    considered = table.candidates_considered(resolution)
    if client is None:
        lifecycle = _lifecycle(request)
        if lifecycle is not None and resolution.startable():
            # Row 11: a wake starts only when the key has its turn here, so a
            # key at its limit cannot start or stop runtimes. The lease taken
            # now is held through the wake and the turn that follows it.
            try:
                await admission.take_turn(fair_queue.of(table), model=body.model)
            except fair_queue.Waited as timed_out:
                raise admission.refused(timed_out.refusal) from None
            resolution = await resolve()
            client = table.pick(resolution, needs=needs, surface=only, affinity=conversation)
        if client is None and lifecycle is not None:
            wake = await lifecycle.wake(resolution)
            if wake.ok:
                resolution = await resolve()
                client = table.pick(resolution, needs=needs, surface=only, affinity=conversation)
                considered = table.candidates_considered(resolution)
            elif not resolution.startable() and (coming := resolution.waking()):
                # WAKE (Troy 2026-10-21): a runtime that is already starting is
                # waited for, one shared poll a runtime, instead of a 503; the
                # request then joins the line with its original arrival.
                status, waited = await _await_starting(request, table, coming[0])
                resolution = await resolve()
                client = table.pick(resolution, needs=needs, surface=only, affinity=conversation)
                considered = table.candidates_considered(resolution)
                if client is not None:
                    wake = WakeResult(
                        ok=True,
                        runtime=coming[0].name,
                        waited_ms=waited,
                        message=f"runtime {coming[0].name!r} was starting; waited for it",
                    )
                elif status in COMING_UP:
                    return _still_starting(request, coming[0])
        if client is None:
            if needs and resolution.eligible_backends():
                return _unconfirmed_input(needs, resolution)
            return _not_ready(resolution, wake)

    store = _store(request)
    if isinstance(client, TieredClient):
        client.authorize_attempt = admission.before_attempt
        client.repetition_policy = repetition.Policy.resolve(
            store.get if store is not None else lambda key: None,
            body.model,
            repetition_override,
        )
        floor = store.get("answerReserveFloorTokens") if store is not None else None
        if client.budget is not None and isinstance(floor, int) and floor >= 0:
            # CB-C2: the least room a turn holds for its answer, the owner's.
            client.budget.floor = floor
    generate = _to_generate_request(body, store, install_max_tokens=install_max_tokens)
    generate.localOnly = admission.local_only()
    # PC6: a door that knows the client marked part of the prompt for caching (the
    # Anthropic door) leaves the hint on the request; the body cannot carry it.
    generate.cacheControl = getattr(request.state, "cache_control", None)
    # The cap each candidate is sent and where it came from, filled as
    # each is prepared: a profile belongs to one candidate's model file, so
    # a fallback can be capped differently from the primary.
    base_cap = _output_cap(body, store, None, install_max_tokens=install_max_tokens)
    caps: dict[tuple[str | None, str | None], OutputCap | None] = {}
    if completion is not None:
        # The chat body's one message was a stand-in; the driver is sent
        # the prompt itself, continued as written.
        generate.completion = completion
        generate.messages = []
    profiles = getattr(request.app.state, "profile_defaults", None)
    spellings = getattr(request.app.state, "special_tokens", None)
    escape = spellings is not None and (
        store is None or store.get("escapeControlTokens") is not False
    )
    if isinstance(client, TieredClient):
        # Capture the routing snapshot that selected these candidates. A later
        # topology refresh must not join this request to a replacement driver.
        paths = {
            (backend.node, backend.name): backend.runtime.spec.get("modelPath")
            if backend.runtime is not None
            else None
            for backend in resolution.backends()
        }

        async def prepare_candidate(
            candidate: DriverClient, original: GenerateRequest
        ) -> GenerateRequest:
            # Shape each attempt independently, including fallbacks to older drivers
            # that still refuse unsupported effort. Keep it for capable backends.
            if _drops_reasoning_effort(client.entries.get(candidate), original):
                original = original.model_copy(
                    update={
                        "reasoningEffort": None,
                        "callerSettings": [
                            name
                            for name in (original.callerSettings or [])
                            if name != "reasoningEffort"
                        ]
                        or None,
                    }
                )
            if escape and spellings is not None:
                # DI4: this candidate's own model's spellings, so a fallback to
                # another model is broken by its vocabulary, not the first one's.
                found = await spellings.get(paths.get((candidate.node, candidate.name)))
                if found is not None:
                    original = await control_tokens.escape_request_async(original, found)
            if profiles is None or (
                body.max_tokens is not None
                and body.temperature is not None
                and body.top_p is not None
                and body.top_k is not None
                and body.min_p is not None
            ):
                caps[(candidate.node, candidate.name)] = base_cap
                return original
            defaults = await profiles.get(paths.get((candidate.node, candidate.name)))
            caps[(candidate.node, candidate.name)] = _output_cap(
                body, store, defaults, install_max_tokens=install_max_tokens
            )
            # The profile and author's defaults, copied onto the request this
            # candidate is being handed -- never a request rebuilt from the
            # caller's body. A rebuild threw away whatever was added since:
            # the search loop's own turns (P8) arrived here with the model's
            # tool calls and the search results appended, and left without
            # them whenever the caller had not set all three values, which
            # is nearly every request.
            filled = _to_generate_request(
                body, store, defaults, install_max_tokens=install_max_tokens
            )
            return original.model_copy(
                update={
                    "maxTokens": filled.maxTokens,
                    "temperature": filled.temperature,
                    "topP": filled.topP,
                    "topK": filled.topK,
                    "minP": filled.minP,
                }
            )

        client.prepare_request = prepare_candidate
    served: Any = client
    if looping:
        # The loop wraps the routed client last, so it chains the profile
        # defaults hook set above rather than replacing it.
        run_search = search if searching else None
        served = server_tools.SearchingClient(
            client,
            plan=run_search,
            runner=server_tools.SearchRunner(table, run_search) if run_search else None,
            limit=server_tools.request_limit(
                run_search, image, store.get("maxToolCalls") if store is not None else None
            ),
            native=native,
            image=image,
            image_runner=server_tools.ImageRunner(
                table,
                image,
                permit=admission.permitted,
                local_only=admission.local_only(),
                request_id=admission.request_id(),
                before_attempt=admission.before_attempt,
                attempts=current_attempts,
            )
            if image is not None
            else None,
            mcp=mcp,
            mcp_runner=mcp_runner,
        )
    waited_ms = wake.waited_ms if wake is not None and wake.ok else 0
    # Excludes the wake, which is `waited_ms` and already reported. The
    # two must not overlap or a swap would be counted twice.
    routing_ms = int((time.perf_counter() - arrived) * 1000) - waited_ms
    swapped_in = bool(wake is not None and wake.ok)

    def output_cap(answered: Any) -> OutputCap | None:
        key = (getattr(answered, "served_by_node", None), getattr(answered, "served_by", None))
        return caps.get(key, base_cap)

    started = time.perf_counter()
    # The model entry of the backend the first ATTEMPT goes to, read now, before
    # anything is sent: not the balancer's first pick, which an open circuit or a
    # replica with room can set aside (`TieredClient.model_asked_first`).
    first = client.model_asked_first(generate) if isinstance(client, TieredClient) else None
    return _Serving(
        output_cap=output_cap,
        not_honoured=_not_honoured_by(first, generate),
        first_entry=first,
        search_blocked=search_blocked,
        client=served,
        table=table,
        generate=generate,
        started=started,
        waited_ms=waited_ms,
        swapped_in=swapped_in,
        rec=_Recording(
            metrics=_metrics(request),
            started=started,
            waited_ms=waited_ms,
            swapped_in=swapped_in,
            routing_ms=max(0, routing_ms),
            refreshed=refreshed,
            strategy=table.placement() if table is not None else None,
            candidates=considered,
            streamed=bool(body.stream),
            affinity_key=placed_by,
        ),
    )


#: A reason that already says nothing was sent: an admission refusal ends "Nothing was
#: forwarded or woken.", and a driver that cannot count says "Nothing was sent to the model."
_SAYS_NOTHING_WAS_SENT = re.compile(r"Nothing was (?:forwarded or woken|sent to the model)\.?$")


def _count_of(model: str | None) -> str:
    """` for 'model'`, or nothing: a refusal before the model is known (a key that cannot
    be checked) names no model."""
    return f" for {model!r}" if model is not None else ""


def _cannot_count(model: str | None, reason: str) -> JSONResponse:
    """A count this door will not give, as the 400 Claude Code falls back on.

    **A 400 and never a 5xx, measured**: `/context` tries a 4xx count
    once and then counts by sending the request itself, and retries a
    5xx first -- so every "cannot count", a backend that is down
    included, is the status that costs the client one attempt. That holds for
    a key that cannot be checked as well: the authority that does not answer
    the key check, and the agent that cannot give the key policy, are a count
    that cannot be given, with the same cause in the same words (a key the
    authority refuses is still that refusal).
    """
    # The reason ends in one full stop of its own however its source ended it (a driver's
    # detail often ends in one, and `..` read as a mistake). Said once: a reason that already
    # says nothing was forwarded, woken or sent (an admission refusal, a driver that cannot
    # count) is not followed by the same again.
    said = admission.as_sentence(reason)
    tail = (
        "A client can count by sending the request instead."
        if _SAYS_NOTHING_WAS_SENT.search(said)
        else "Nothing was sent to the model; a client can count by sending the request instead."
    )
    return anthropic.error_response(
        400,
        f"Cannot count tokens{_count_of(model)} without generating: {said} {tail}",
    )


def _cannot_count_in_openai_words(model: str | None, reason: str) -> JSONResponse:
    """The same count refused in OpenAI's envelope (`/v1/responses/input_tokens`)."""
    said = admission.as_sentence(reason)
    if not _SAYS_NOTHING_WAS_SENT.search(said):
        said += " Nothing was sent to the model."
    return responses.error_response(
        400,
        f"Cannot count tokens{_count_of(model)} without generating: {said}",
        param="model" if model is not None else None,
    )


@dataclass(frozen=True)
class _Count:
    """A count, or why there is none: a door's own refusal (`failure`),
    the backend's 400 (`rejected`), or a count it cannot give (`reason`)."""

    tokens: int | None = None
    failure: _Failure | None = None
    rejected: str | None = None
    reason: str | None = None
    headers: dict[str, str] | None = None


async def _counted(request: Request, body: ChatCompletionRequest) -> _Count:
    """A prompt counted by a ready backend of the tier that would serve it.

    Shared by `/v1/messages/count_tokens` and `/v1/responses/input_tokens`
    (P2c), which differ only in how they say the answer. **A key check,
    not an admission**: nothing is generated, woken or recorded.

    **A count is a 400 and never a 5xx** (`_cannot_count`: Claude Code's
    `/context` retries a 5xx before it falls back to counting by sending the
    request). Admission re-reads the listing of a request that carries tools or
    settings, and when it cannot confirm one it answers a 503 (a driver that is
    restarting, a deadline) or a 502 (a driver that refuses the gateway's
    credential, is not an inference driver or could not build its engine): on the
    doors that generate that is right, and here it is a count that cannot be
    given, with the same cause in the same words. Both looks at admission are
    covered, the second being the one after a refresh, and so is the key check
    that comes before them: an authority that answers a 5xx to it, or does not
    answer, is a count that cannot be given and not a 503. A refusal of the
    request itself (a 400, a key's 401 or 403) is still that, and nothing is
    counted on any of them.
    """
    try:
        await admission.authorize(request, None)
        return await _count_with_a_backend(request, body)
    except admission.AdmissionFailure as failure:
        if failure.status < 500:
            raise
        return _Count(reason=failure.message)


async def _count_with_a_backend(request: Request, body: ChatCompletionRequest) -> _Count:
    started = time.perf_counter()
    table = _routing(request)
    if table is None:
        return _Count(reason="the gateway is starting or in safe mode")
    store = _store(request)
    generate = _to_generate_request(body, store)
    resolution = await admission.permitted(table.resolve(body.model), requirements=generate)
    if not resolution.has_backends():
        return _Count(failure=_no_such_model(body.model, table))
    surfaces = resolution.surfaces()
    if surfaces and "chat" not in surfaces:
        return _Count(
            failure=_wrong_surface(body.model, surfaces, wanted="chat", instead="/v1/embeddings")
        )
    if not surfaces and (reported := resolution.reported_surfaces()):
        return _Count(failure=_no_door_yet(body.model, reported, wanted="chat"))
    if body.tools and not _any_backend_carries_tools(resolution):
        return _Count(failure=_tools_unsupported(body.model, len(resolution.backends())))
    kinds = attachment_kinds(body.messages)
    native_count = any(b.info.backend.value == "gemini_api" for b in resolution.backends())
    if "image" in kinds and not native_count:
        return _Count(
            reason="an image's token cost is decided by the projector when it encodes the picture"
        )
    if kinds and not native_count:
        return _Count(reason="an attachment's token cost is decided by the encoder that reads it")

    client = table.pick(resolution)
    if client is None and await table.refresh_if_stale():
        resolution = await admission.permitted(table.resolve(body.model), requirements=generate)
        client = table.pick(resolution)
    if client is None:
        # Deliberately no wake. A caller who wants a sleeping model loaded
        # to count with can send the request itself -- which is exactly
        # the fallback Claude Code takes on this 400, knowingly.
        return _Count(reason="nothing that serves it is running")

    generate.localOnly = admission.local_only()
    try:
        tokens = await serve_while_connected(
            request, client.count_tokens(generate), what="a token count"
        )
    except ClientGone as e:
        return _Count(failure=_serve_failure(e, body, store))
    except DriverError as e:
        detail = (e.problem.detail if e.problem is not None else None) or str(e)
        if e.status_code == 400:
            return _Count(rejected=detail)
        return _Count(reason=detail)
    except httpx.HTTPError as e:
        return _Count(reason=f"its backend could not be reached ({type(e).__name__})")
    return _Count(
        tokens=tokens,
        headers=anthropic.envelope_headers(_routing_info(client, table, body.model, started)),
    )


_UNCONFIRMED_INPUT = {
    "image": (
        "image input",
        "Select a vision model with its projector loaded.",
        "image_input",
        "images were not discarded",
    ),
    "audio": (
        "audio input",
        "Select a model that hears audio.",
        "audio_input",
        "the audio was not discarded",
    ),
    "file": (
        "file input",
        "Select a model that reads PDFs.",
        "file_input",
        "the file was not discarded",
    ),
    "audio_output": (
        "audio output",
        "Select a model that speaks.",
        "audio_output",
        "nothing was sent",
    ),
    "fill_in_middle": (
        "fill-in-the-middle (the suffix)",
        "Select a model that fills in the middle, or send the prompt alone.",
        "fill_in_middle",
        "the suffix was not dropped",
    ),
}


def _unconfirmed_input(needs: frozenset[str], resolution: Resolution) -> _Failure:
    """A 400 naming the attachment kind no ready backend confirms.

    Before anything is forwarded or woken: a model that cannot take the
    input would answer a question the caller did not ask. When each kind
    is confirmed somewhere but no one backend takes them all, it says so,
    since naming either kind alone would send the caller to the wrong fix.
    """
    ready = resolution.eligible_backends()
    missing = [k for k in sorted(needs) if not any(takes(b.caps, frozenset({k})) for b in ready)]
    if not missing:
        what = " and ".join(_UNCONFIRMED_INPUT[k][0] for k in sorted(needs))
        return _Failure(
            code=400,
            error_type="invalid_request_error",
            param="messages",
            message=f"No ready backend serving this model confirms {what} together. "
            "GET /v1/models reports each; the attachments were not discarded.",
        )
    what, select, field, kept = _UNCONFIRMED_INPUT[missing[0]]
    return _Failure(
        code=400,
        error_type="invalid_request_error",
        # A completion's suffix is its own field, not a message part (P6).
        param="suffix" if missing[0] == "fill_in_middle" else "messages",
        message=f"No ready backend serving this model confirms {what}. {select} "
        f"GET /v1/models reports x_eugene_plexus.{field}; {kept}.",
    )


def _to_generate_request(
    body: ChatCompletionRequest,
    store: ConfigStore | None,
    defaults: dict[str, Any] | None = None,
    *,
    install_max_tokens: bool = True,
) -> GenerateRequest:
    """OpenAI request -> the driver's uniform surface.

    Every output-affecting parameter is filled in here and sent
    explicitly. A driver never substitutes a default of its own, so if a
    value reaches a backend, the gateway put it there. When the caller
    omits one, use the selected model's default profile, then the install
    default. Profile lookup is per actual candidate, including fallbacks.

    `install_max_tokens=False` skips the install default for the output
    cap only, and only `/v1/responses` passes it: that protocol reads an
    absent `max_output_tokens` as no cap, and Codex regenerates an answer
    that ends `incomplete` five times before failing (measured). The
    profile's cap still applies; without one the driver sends none and the
    answer is bounded by the context window and the request deadline.
    """
    defaults = defaults or {}
    max_tokens = body.max_tokens if body.max_tokens is not None else defaults.get("maxTokens")
    temperature = body.temperature if body.temperature is not None else defaults.get("temperature")
    if store is not None:
        if max_tokens is None and install_max_tokens:
            max_tokens = store.get("defaultMaxTokens")
        if temperature is None:
            temperature = store.get("defaultTemperature")

    return GenerateRequest(
        callerSettings=[
            target
            for source, target in (
                ("max_tokens", "maxTokens"),
                ("temperature", "temperature"),
                ("top_p", "topP"),
                ("seed", "seed"),
                ("stop", "stop"),
                ("tools", "tools"),
                ("tool_choice", "toolChoice"),
                ("response_format", "responseFormat"),
                ("top_k", "topK"),
                ("min_p", "minP"),
                ("frequency_penalty", "frequencyPenalty"),
                ("presence_penalty", "presencePenalty"),
                ("parallel_tool_calls", "parallelToolCalls"),
                # P2c. `logprobs: false` asks for nothing, so it is not a
                # setting a backend must honour; only true is.
                ("logprobs", "logprobs"),
                ("logit_bias", "logitBias"),
                ("reasoning_effort", "reasoningEffort"),
                ("verbosity", "verbosity"),
                ("prediction", "prediction"),
                ("web_search_options", "webSearchOptions"),
            )
            if (
                body.logprobs is True if source == "logprobs" else getattr(body, source) is not None
            )
        ]
        or None,
        # PC2: the Qwen 3.5+ templates refuse a system message anywhere
        # but first; `system_placement` says why its default keeps the
        # prompt's start stable for the engine's cache.
        messages=system_placement.place(
            [_to_driver_message(m) for m in body.messages],
            store.get("inConversationSystem") if store is not None else None,
        ),
        maxTokens=max_tokens,
        temperature=temperature,
        # **Carried since 2026-09-19 and dropped on the floor before
        # that** -- `GenerateRequest` had no field for either, so the
        # two were accepted here, range-validated by the schema above,
        # and then went nowhere. R8 lets a profile supply top-p, but
        # still invents neither an install-wide top-p nor a seed.
        topP=body.top_p if body.top_p is not None else defaults.get("topP"),
        seed=body.seed,
        stop=([body.stop] if isinstance(body.stop, str) else body.stop.root)
        if body.stop is not None
        else None,
        requestId=admission.request_id(),
        # Tools are the caller's, not ours. Unlike every parameter above
        # them, there is no install default to fall back to and nothing
        # sensible to invent: a tool the caller did not offer is one it
        # cannot execute, so an absent field stays absent.
        tools=_to_driver_tools(body.tools),
        toolChoice=_to_driver_tool_choice(body.tool_choice),
        responseFormat=_to_driver_response_format(body.response_format),
        # **Carried since 2026-09-23**, refused with a 400 before because
        # the driver's request had nowhere to put them. Caller-only, like
        # the seed: no profile or install default is invented for any of
        # them, so an absent field stays absent -- and `parallel_tool_calls`
        # most of all, since llama.cpp and OpenAI disagree about its
        # default and filling one in would change what one of them does.
        topK=body.top_k if body.top_k is not None else defaults.get("topK"),
        minP=body.min_p if body.min_p is not None else defaults.get("minP"),
        frequencyPenalty=body.frequency_penalty,
        presencePenalty=body.presence_penalty,
        parallelToolCalls=body.parallel_tool_calls,
        # P2c: the settings a backend must honour or not be asked, and
        # the hints it may drop. Caller-only, like the seed.
        logprobs=True if body.logprobs is True else None,
        topLogprobs=body.top_logprobs if body.logprobs is True else None,
        logitBias=body.logit_bias,
        reasoningEffort=DriverReasoningEffort(body.reasoning_effort.value)
        if body.reasoning_effort is not None
        else None,
        verbosity=DriverVerbosity(body.verbosity.value) if body.verbosity is not None else None,
        prediction=DriverPrediction.model_validate(body.prediction.model_dump(mode="json"))
        if body.prediction is not None
        else None,
        webSearchOptions=DriverWebSearchOptions.model_validate(
            body.web_search_options.model_dump(mode="json", exclude_none=True)
        )
        if body.web_search_options is not None
        else None,
        promptCacheKey=body.prompt_cache_key,
        promptCacheRetention=DriverPromptCacheRetention(body.prompt_cache_retention.value)
        if body.prompt_cache_retention is not None
        else None,
        serviceTier=DriverServiceTier(body.service_tier.value)
        if body.service_tier is not None
        else None,
        safetyIdentifier=body.safety_identifier,
        # A spoken answer (P2b). The driver asks the backend for a pcm16
        # stream whatever the format; this format says what to make of it.
        audioOutput=AudioOutputRequest(
            voice=body.audio.voice, format=DriverAudioOutputFormat(body.audio.format.value)
        )
        if body.audio is not None and chat_contract.wants_audio(body)
        else None,
        # Asked for by the caller and only then: a progress chunk has no
        # choices, and an OpenAI client that was not expecting one should
        # never see it. `stream_options` without `stream: true` is refused
        # by the chat contract before this, so it cannot ask on a batch
        # request.
        reportProgress=bool(body.stream_options and body.stream_options.include_progress) or None,
    )


def _to_driver_message(message: ChatCompletionMessage) -> Message:
    """One OpenAI message as the driver's shared `Message`.

    `toolCalls` is typed loosely in `common.yaml` on purpose -- the
    shared schema declines to be a third definition of OpenAI's object
    -- so the calls go across as plain dicts and the driver re-shapes
    them for its backend.

    `developer` is OpenAI's newer name for the instruction role and
    becomes `system` here, in place: local chat templates know only
    `system`, and to a model that is not OpenAI's the two mean the same
    thing. An assistant turn's `reasoning_content` goes across as its
    `reasoning`, so the backend can render it back into the prompt.
    """
    role = "system" if message.role.value == "developer" else message.role.value
    return Message(
        role=Role(role),
        content=message.model_dump(mode="json", exclude_none=True).get("content"),
        toolCalls=[c.model_dump(mode="json", exclude_none=True) for c in message.tool_calls]
        if message.tool_calls
        else None,
        toolCallId=message.tool_call_id,
        # Only ever set on an assistant turn: the OpenAI door refuses it
        # anywhere else and the Anthropic door reads it only from one.
        reasoning=message.reasoning_content,
    )


def _to_driver_tools(tools: list[Tool] | None) -> list[DriverTool] | None:
    """Re-shape rather than re-import.

    The two documents define the same OpenAI object and codegen gives us
    two unrelated classes for it; components share schemas, not code, so
    crossing the boundary is a dump and a validate. `parameters` is a
    free-form JSON Schema and rides through untouched.
    """
    if not tools:
        return None
    return [DriverTool.model_validate(t.model_dump(mode="json", exclude_none=True)) for t in tools]


def _to_driver_tool_choice(choice: Any) -> Any:
    """`none` / `auto` / `required`, or an object naming one function.

    The enum members are distinct classes on the two sides even though
    they carry identical values, which is what "share schemas, not code"
    costs at every boundary and buys in not coupling two repos'
    releases.
    """
    if choice is None:
        return None
    if hasattr(choice, "model_dump"):
        return DriverNamedToolChoice.model_validate(
            choice.model_dump(mode="json", exclude_none=True)
        )
    return DriverToolChoice(str(getattr(choice, "value", choice)))


def _to_driver_response_format(fmt: ResponseFormat | None) -> DriverResponseFormat | None:
    if fmt is None:
        return None
    return DriverResponseFormat.model_validate(
        fmt.model_dump(mode="json", by_alias=True, exclude_none=True)
    )


def _output_cap(
    body: Any,
    store: ConfigStore | None,
    defaults: dict[str, Any] | None,
    *,
    install_max_tokens: bool = True,
) -> OutputCap | None:
    """The output cap `_to_generate_request` sends, and where it came from.

    The same order: the caller's own, then the model's default profile, then
    the install's `defaultMaxTokens`. None when none is sent. A length stop
    can then name the setting that made it: Workbench told Troy to raise his
    chat's own setting when the cap was the install's (2026-10-10).
    """
    if body.max_tokens is not None:
        return OutputCap(tokens=body.max_tokens, source=OutputCapSource.request)
    profiled = (defaults or {}).get("maxTokens")
    if profiled is not None:
        return OutputCap(tokens=profiled, source=OutputCapSource.profile)
    if store is not None and install_max_tokens:
        installed = store.get("defaultMaxTokens")
        if installed is not None:
            return OutputCap(tokens=installed, source=OutputCapSource.install)
    return None
