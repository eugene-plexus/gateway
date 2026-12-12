"""The routing table: model id -> slot -> tiers -> backends.

The gateway stores no backend URLs and no model list. It reads the
agent topology for `inference-driver` entries, asks each one's
`/v1/info` what it is serving, and groups the answers by model id. So:

  * backend addresses live in exactly one place, the agent topology
  * adding a model is not a config edit — start an engine, point a
    driver at it (or let the agent's companion do it), and it becomes
    routable on the next refresh
  * two drivers serving the same model are a **replica set**: one tier,
    load-balanced, cascading within itself on failure

M6 adds the rest of differentiator #7 on top of that:

  * **Every model is a slot; a slot is an ordered list of tiers; a tier
    is every eligible backend serving one model id.** A `modelSlots`
    config entry extends a model's tiers with targets — model ids tried
    in order when the tiers before them have nothing that answers. The
    natural no-config case is the one-tier slot `[model]`.
  * **Drivers are joined to runtimes by name.** A driver reports the
    runtime it follows on `/v1/info` (M4's `runtime`), and the agent's
    `/v1/runtimes` says what state that runtime is in. The join is what
    enforces the rule the contract has stated since M0: **a driver whose
    runtime is not `ready` is not routed to.** A driver that follows no
    runtime — a cloud provider, a CLI subscription — is eligible
    whenever it is reachable.
  * **Least outstanding requests within a tier**, weighted by the
    runtime's `parallelSlots`, ties broken round-robin. The signal is
    the gateway's own in-flight count, which exists for every engine.
  * **Per-runtime demand tracking** — the last request and the in-flight
    count behind each runtime — which is what `lifecycle.py` reads to
    unload an idle runtime and what keeps one with a request in flight
    from ever being stopped.

Topology comes from every agent in the install: one when no control
root is configured, or the node list the control root reports
(`GET /v1/nodes`) when one is. Each agent's `/v1/components` and
`/v1/runtimes` are read directly rather than through the control root's
union views, because the union `RuntimePlacement` carries no lifecycle
fields and because a poll that dies with the control root would take
model swapping down with management — the surviving data path M5 tested.

The refresh is periodic rather than on-demand because a request should
never pay for topology discovery, and because engines come and go under
the agent without telling anyone.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, cast
from urllib.parse import urlsplit

import httpx

from . import fair_queue, prices, video_doors
from ._generated.driver_models import (
    Capabilities,
    DriverInfo,
    DriverModel,
    ImageCapabilities,
    VideoCapabilities,
)
from ._generated.models import (
    BackendKind,
    ControlRootView,
    DriverHealth,
    Model,
    ModelLocality,
    ModelRoutingInfo,
    PlacedBy,
    RoutingBackendView,
    RoutingSlotView,
    RoutingTableView,
    RoutingTierView,
    SearchAccountView,
    SpeechFormat,
    Surface,
    VideoPrice,
    VideoPriceUnit,
)
from ._generated.models import (
    Billing as SearchBilling,
)
from ._http import _is_loopback, internal_client, machine_pinned, machine_required
from .affinity import HIT, MOVED, NEW, AffinityTable
from .budget import Conversation, ConversationSizes, PoolLedger, TurnBudget
from .capabilities import calls_tools, chats, said_tools
from .config import DEFAULT_REQUEST_TIMEOUT_SECONDS
from .driver_client import (
    CONNECT_TIMEOUT_SECONDS,
    BoundClient,
    DriverClient,
    HttpDriverClient,
    TieredClient,
    VideoJobs,
)
from .driver_client import Key as DriverKey
from .image_doors import ImageAsk, rules_out
from .metrics import AttemptRow, CandidateRow
from .model_patterns import Allowed, ModelScope, permits
from .model_roles import role_info
from .outbound import RECIPIENT_CONTROL, Outbound, token_refused_words
from .prefill import PrefillModel, WaitOrMove, wait_seconds
from .tool_client import ToolDriverClient, ToolDriverInfo

# Deadline for one topology read (an agent's `/v1/components`, a control
# root's `/v1/nodes`). Short because a refresh can run inside a request
# that found nothing eligible, so this is latency a user feels.
_TOPOLOGY_TIMEOUT = 5.0

log = logging.getLogger(__name__)


def _remote_url(name: Any, entry: dict[str, Any], *, same_host: bool = False) -> str | None:
    """Where this gateway reaches a driver on another machine.

    Over TLS to that machine's machine port (`Component.machineUrl`, LT1)
    when this process holds the machine's pin from the root's signed list;
    otherwise at its plain advertised address, as before, which is how an
    install with old and new machines keeps working. Once the install
    requires encryption there is no plain fallback: a driver that cannot be
    reached over TLS is left out, and the log says why.
    """
    machine_url = entry.get("machineUrl")
    if isinstance(machine_url, str) and machine_url and machine_pinned(machine_url):
        return machine_url
    plain = entry.get("advertiseUrl") or entry.get("url")
    plain = plain if isinstance(plain, str) else None
    # A loopback address never leaves this host, so "required" has nothing to
    # protect there: a second agent on the root's own host (gateway#17). Only
    # from an agent that is itself on this host: another machine's loopback
    # is not this one's, and dialling it here would reach a local service.
    if machine_required() and not (same_host and plain and _loopback_url(plain)):
        log.warning(
            "left out driver %s: encryption between machines is required and its machine "
            "has no key this gateway holds%s",
            name,
            ""
            if machine_url
            else " (its machine has no machine port: it runs an older version, or "
            "advertises no address other machines reach)",
        )
        return None
    return plain


def _loopback_url(url: str) -> bool:
    return _is_loopback(urlsplit(url).hostname or "")


# Per-request collection of attempt rows (M8). A contextvar rather than
# state on the table, because the table is shared and long-lived while
# these rows belong to one request; and because the DriverClient
# protocol has no room for a request id to key them by.
_attempts: ContextVar[list[AttemptRow] | None] = ContextVar("ep_attempts", default=None)


@contextmanager
def collect_attempts() -> Iterator[list[AttemptRow]]:
    """Collect the attempts made inside this block.

    Outside such a block the hooks record nothing, so `generate()` stays
    usable from tests and from anything that is not a served request.
    """
    # The admission middleware owns the HTTP lifetime. Route-local collection
    # shares its rows so cancellation before a route records its result still
    # retains the actual attempts (including an interrupted stream).
    existing = _attempts.get()
    if existing is not None:
        yield existing
        return
    rows: list[AttemptRow] = []
    token = _attempts.set(rows)
    try:
        yield rows
    finally:
        _attempts.reset(token)


def current_attempts() -> list[AttemptRow] | None:
    """The attempt rows being collected for this request, if any: the image
    tool (P8e) takes its own off them, since this request's rows are the
    model's."""
    return _attempts.get()


READY = "ready"
STOPPED = "stopped"
LEAST_BUSY = "least_busy"
ROUND_ROBIN = "round_robin"
#: CB2: a new conversation goes to the replica holding the fewest
#: conversations per slot, by the affinity table.
SPREAD = "spread"
#: Where a new conversation goes when `loadBalancing` is unset (CB1).
DEFAULT_PLACEMENT = SPREAD

# Statuses that mean "this runtime is on its way to `ready`, wait rather
# than despair". Deliberately a set of strings and not a generated enum:
# the gateway reads another node's `/v1/runtimes` over HTTP and does not
# codegen `agent.yaml`, so a newer agent can and does report statuses
# this build has never heard of. An unknown one is carried through as
# text everywhere else here, which is what keeps that safe.
#
# `copying` joined at node-local-model-copy.md step 2, BEFORE any agent
# could emit it: a node making its own copy of a 25 GB model sits there
# for minutes with no process spawned, and without this it is neither
# `startable()` (not stopped) nor `waking()` — so a request for that
# model would have been told "none of its runtimes asked to be started
# on demand", which is both false and unactionable.
COMING_UP = frozenset({"copying", "starting", "loading"})
#: How often the table refreshes while a runtime's agent holds a drain open
#: (row 13), whatever `routingRefreshSeconds` says.
DRAIN_REFRESH_SECONDS = 2.0
#: Why a runtime drains, as the words of its ineligible reason.
_DRAIN_WHY = {
    "update": " for an update",
    "check": " for a check",
    "maintenance": " for maintenance",
}

# The fields of the agent's `Runtime` that are also its `RuntimeSpec`.
# Carried so a wake can ask the agent's admission dry run about exactly
# the declaration it would start.
_SPEC_FIELDS = (
    "name",
    "engine",
    "modelPath",
    "modelAlias",
    "host",
    "port",
    "autoStart",
    "autoDriver",
    "idleUnloadSeconds",
    "startOnDemand",
    "flags",
    "extraArgs",
    "env",
    "workingDirectory",
    "binary",
)


#: How this table identifies a runtime, and a driver.
#:
#: **`name` alone is not an identity** (R1.6, review §6.1 #8).
#: `RuntimeSpec.name` is unique per agent, not per install, and the UI
#: names a runtime after the model and a companion driver after the
#: runtime -- so one model launched on two machines is `qwen` and
#: `qwen-driver` on both. Merged by name, the last agent read won: the
#: surviving entry carried the wrong node, so an idle unload decided for
#: A was sent to B's agent; B `ready` masked A `stopped`, so A's driver
#: stayed eligible and 502'd; and both replicas shared one in-flight
#: counter and one idle clock, which means B's traffic kept A looking
#: recently used and the idle pass, iterating the merged map, never
#: considered one of the two at all.
#:
#: `None` is the unenrolled single-host case, where there is no node
#: name anywhere and one bare name really is unique.
#:
#: The rest of the system is already written this way: control keys
#: placements by `(node, name)` and sorts by it, and the metrics rollup's
#: primary key already carries `node` -- only the value was wrong,
#: because it came from the merged survivor.
Key = DriverKey


@dataclass(frozen=True)
class _RuntimeFacts:
    """What the agent knows about one engine runtime."""

    name: str
    alias: str | None
    status: str | None
    node: str | None
    url: str | None
    context_length: int | None
    parallel_slots: int | None
    idle_unload_seconds: int | None
    start_on_demand: bool
    stop_reason: str | None
    spec: dict[str, Any] = field(default_factory=dict)
    #: CB3: the context this runtime's slots share, from its agent's
    #: `capabilities.contextPoolTokens`. None when they do not share one,
    #: or the agent cannot say, and then the gateway does not budget it.
    context_pool: int | None = None
    #: Row 13: the drain its agent holds open, as the agent reports it
    #: (`Runtime.drain`). Raw JSON, like the rest of this.
    drain: dict[str, Any] | None = None
    #: Row 14 (M4-LOAD): requests occupying the engine now from every client,
    #: from its agent's `engineLoad`. Only vLLM says; None otherwise.
    engine_load: int | None = None
    #: Row 61: the names of the LoRA adapters it declares (`Runtime.adapters`).
    adapters: tuple[str, ...] = ()
    #: Row 79: its latest failure in the engine's own words (`Runtime.lastError`:
    #: a spawn error, an exit, a readiness check that never passed), for `/mcp`.
    last_error: str | None = None

    @property
    def key(self) -> Key:
        """`(node, name)` — how every map in this module keys it."""
        return (self.node, self.name)

    @property
    def drain_open(self) -> bool:
        """Whether its agent holds a drain open on it, waiting or draining."""
        return isinstance(self.drain, dict) and self.drain.get("state") not in (None, "cancelled")

    @property
    def restarting(self) -> bool:
        """Draining to restart (row 13): counted as coming up, so a request
        whose only runtime it is waits in line rather than being refused."""
        return (
            self.status == "draining"
            and isinstance(self.drain, dict)
            and self.drain.get("then") == "restart"
        )


#: Which capability confirms each kind of attachment.
#: `audio_output` is not an input, but it is routed the same way (P2b):
#: a model that does not confirm it is never asked to speak.
_INPUT_FLAGS = {
    "image": "imageInput",
    "audio": "audioInput",
    "file": "fileInput",
    "audio_output": "audioOutput",
    # P6: a `/v1/completions` request with `suffix` routes like an
    # attachment, only to a model that fills in the middle.
    "fill_in_middle": "fillInMiddle",
}
_IMAGE, _AUDIO, _FILE = frozenset({"image"}), frozenset({"audio"}), frozenset({"file"})
_SPEAKS = frozenset({"audio_output"})
_FILLS = frozenset({"fill_in_middle"})


def _video_listing(backends: list[_Backend]) -> dict[str, Any]:
    """A video model's listing on `GET /v1/models` (P5): the durations and
    sizes its backends list, and whether any takes a first frame. Nothing
    for a model that makes no videos."""
    makers = [b for b in backends if b.makes_videos]
    if not makers:
        return {}
    durations = sorted({d for b in makers if b.video_caps for d in (b.video_caps.durations or [])})
    sizes = sorted({s for b in makers if b.video_caps for s in (b.video_caps.sizes or [])})
    return {
        "video_durations": durations or None,
        "video_sizes": sizes or None,
        "video_first_frame": any(
            b.video_caps is not None and bool(b.video_caps.firstFrame) for b in makers
        ),
        "video_prices": _video_prices(makers),
    }


def _video_prices(makers: list[_Backend]) -> list[VideoPrice] | None:
    """The price list a video model is listed with (2026-10-08): its
    backends' own, only when every one lists the same. A request may land
    on any of them, so differing lists would make any one figure a guess,
    and a backend with no list makes the price unknown."""
    lists = [b.video_caps.prices if b.video_caps is not None else None for b in makers]
    first = lists[0]
    if not first or any(other != first for other in lists[1:]):
        return None
    return [
        VideoPrice(
            sku=line.sku,
            per=VideoPriceUnit(line.per.value),
            usd=line.usd,
            resolution=line.resolution,
            sizes=line.sizes,
            audio=line.audio,
            first_frame=line.firstFrame,
        )
        for line in first
    ]


def _image_listing(backends: list[_Backend]) -> dict[str, Any]:
    """An image model's listing on `GET /v1/models` (P4, and the media
    screens' settings, 2026-10-08). Nothing for a model that makes no
    images: `false` on every chat model would be noise in every picker.

    The settings say what `rules_out` would let through on SOME backend,
    since a request routes to any backend that takes it. So a limit is the
    largest across backends, a choice list their union, and either is null
    as soon as one backend leaves the field to its own API to check."""
    makers = [b for b in backends if b.makes_images]
    if not makers:
        return {}
    caps = [b.image_caps for b in makers]

    def largest(field_name: str) -> int | None:
        values = [getattr(c, field_name) if c is not None else None for c in caps]
        return None if any(v is None for v in values) else max(cast(list[int], values))

    def union(field_name: str) -> list[str] | None:
        lists = [getattr(c, field_name) if c is not None else None for c in caps]
        if any(v is None for v in lists):
            return None
        return list(dict.fromkeys(v for values in cast(list[list[str]], lists) for v in values))

    return {
        "image_streaming": any(c is not None and c.streaming for c in caps),
        "image_edits": any(c is None or c.maxReferences != 0 for c in caps),
        "image_mask": any(c is not None and bool(c.mask) for c in caps),
        "image_max_images": largest("maxImages"),
        "image_qualities": union("qualities"),
        "image_backgrounds": union("backgrounds"),
        "image_output_formats": union("outputFormats"),
        "image_min_references": min((c.minReferences or 0) if c is not None else 0 for c in caps),
        "image_max_references": largest("maxReferences"),
        **_local_image_listing(caps),
    }


def _local_image_listing(caps: list[ImageCapabilities | None]) -> dict[str, Any]:
    """Row 67a-3: what a local image engine takes in `x_eugene_plexus.image`,
    from the first backend that lists it; nothing for a cloud model."""
    local = next((c.local for c in caps if c is not None and c.local is not None), None)
    if local is None:
        return {}
    defaults = local.defaults
    listing: dict[str, Any] = {
        "defaults": {
            key: value
            for key, value in {
                "negative_prompt": defaults.negativePrompt if defaults else None,
                "steps": defaults.steps if defaults else None,
                "cfg": defaults.cfg if defaults else None,
                "sampler": defaults.sampler if defaults else None,
                "scheduler": defaults.scheduler if defaults else None,
                "strength": defaults.strength if defaults else None,
                "width": defaults.width if defaults else None,
                "height": defaults.height if defaults else None,
            }.items()
            if value is not None
        },
        "samplers": list(local.samplers or []),
        "schedulers": list(local.schedulers or []),
        "loras": bool(local.loras),
        "progress": bool(local.progress),
        "max_width": local.maxWidth,
        "max_height": local.maxHeight,
    }
    return {"image_local": {k: v for k, v in listing.items() if v is not None}}


def _adapter_names(value: Any) -> tuple[str, ...]:
    """Row 61: the adapter names off an agent's `Runtime.adapters`."""
    if not isinstance(value, list):
        return ()
    return tuple(
        str(item["name"])
        for item in value
        if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"]
    )


def _adapter_listing(model_id: str, backends: list[_Backend]) -> dict[str, Any]:
    """Row 61: `adapter` and `base_model` for an adapter's id, as its
    companions list it (`DriverModel.adapter`); nothing for any other."""
    for backend in backends:
        adapter = backend.model.adapter if backend.model is not None else None
        suffix = f":{adapter}"
        if adapter and model_id.endswith(suffix):
            return {"adapter": adapter, "base_model": model_id[: -len(suffix)]}
    return {}


def _locality(backends: list[_Backend]) -> ModelLocality:
    """Where a request for this model may run (2026-10-08): `local` only
    when every backend says local, `external` when any says external."""
    said = {str(getattr(b.info.locality, "value", b.info.locality) or "unknown") for b in backends}
    if "external" in said:
        return ModelLocality.external
    if said == {"local"}:
        return ModelLocality.local
    return ModelLocality.unknown


def takes(caps: Capabilities | None, needs: frozenset[str]) -> bool:
    """Whether a model's capabilities confirm every attachment kind in `needs`.
    Unknown is no: an unconfirmed backend is never sent an attachment."""
    return not needs or (
        caps is not None and all(getattr(caps, _INPUT_FLAGS[kind]) is True for kind in needs)
    )


@dataclass
class _Backend:
    """One reachable driver, what it told us it serves, and the runtime
    behind it when the agent supervises one."""

    name: str
    url: str
    client: DriverClient
    info: DriverInfo
    #: Which machine's agent reported this driver. `None` on an
    #: unenrolled single-host install. Part of its identity for the same
    #: reason a runtime's node is part of that runtime's -- see `Key`.
    node: str | None = None
    runtime: _RuntimeFacts | None = None
    stopping: Mapping[Key, int] = field(default_factory=dict)
    #: The one model this candidate is, off the driver's `models[]` (P1).
    #: None only on the driver-level entries in `_Snapshot.reachable`,
    #: which describe a driver rather than something to route to.
    model: DriverModel | None = None
    #: What callers name: the model's id, or `<driver>/<id>` for an account.
    public_id: str = ""
    """The routing table's own reservation counter, shared by reference
    with every backend in the snapshot — so a runtime the lifecycle
    manager is *in the middle of stopping* stops being routable at the
    moment the decision is taken rather than at the next refresh. See
    `RoutingTable.stopping`."""

    @property
    def eligible(self) -> bool:
        """Routable right now. A driver following a runtime is eligible
        only when that runtime is `ready`; one following nothing of ours
        is eligible whenever it is reachable, which it is by being here.

        And not while a stop for it is in flight: `idle_pass` and
        `_evict_for` decide on a runtime with nothing in flight and then
        *await* an HTTP call to the agent, and a request arriving inside
        that await used to be routed to an engine that was going away.
        On the streamed path M10's commit-point rule turns that from a
        retry into a visible truncation."""
        if self.runtime is not None and self.stopping.get(self.runtime.key, 0) > 0:
            return False
        return self.runtime is None or self.runtime.status == READY

    @property
    def key(self) -> Key:
        """`(node, name)`. Two machines running one model produce two
        drivers with one name; the counters must not share a bucket."""
        return (self.node, self.name)

    @property
    def ineligible_reason(self) -> str | None:
        if self.eligible:
            return None
        assert self.runtime is not None
        if self.stopping.get(self.runtime.key, 0) > 0:
            return f"runtime {self.runtime.name!r} is being stopped"
        if self.runtime.status == "draining":
            # Row 13: out of routing while its answers finish, and why.
            why = _DRAIN_WHY.get(str((self.runtime.drain or {}).get("reason")), "")
            return f"runtime {self.runtime.name!r} is draining{why}"
        return f"runtime {self.runtime.name!r} is {self.runtime.status or 'unknown'}"

    @property
    def caps(self) -> Capabilities | None:
        """This model's capabilities -- per model since P1, because an
        account's six hundred models do not share one answer."""
        return self.model.capabilities if self.model is not None else None

    @property
    def surfaces(self) -> list[str]:
        """What requests this model answers, off its `models[]` entry.

        Replaces reading `embeddings` and `chatCapable` off the driver as a
        whole. A surface this gateway has never heard of is simply not one
        of the three below, which is how a newer driver's new word cannot
        unroute an older gateway's models.
        """
        return list(self.model.surfaces) if self.model is not None else []

    @property
    def embeds(self) -> bool:
        """Whether this model serves the embeddings surface."""
        return "embeddings" in self.surfaces

    @property
    def reranks(self) -> bool:
        """Whether this model serves the rerank surface (MR6): a result
        sorter, which scores passages against a question. Its driver asks it to
        rerank before it asks anything else, so it serves nothing but this."""
        return "rerank" in self.surfaces

    @property
    def speaks(self) -> bool:
        """Whether this model serves the speech surface (P3a)."""
        return "speech" in self.surfaces

    @property
    def transcribes(self) -> bool:
        """Whether this model serves the transcription surface (P3b)."""
        return "transcription" in self.surfaces

    @property
    def translates(self) -> bool:
        """Whether this model serves the translation surface (P3-4)."""
        return "translation" in self.surfaces

    @property
    def moderates(self) -> bool:
        """Whether this model serves the moderation surface (P6)."""
        return "moderation" in self.surfaces

    @property
    def completes(self) -> bool:
        """Whether this model continues raw text: `/v1/completions` (P6)."""
        return "completion" in self.surfaces

    @property
    def makes_images(self) -> bool:
        """Whether this model serves the image surface (P4)."""
        return "image" in self.surfaces

    @property
    def image_caps(self) -> ImageCapabilities | None:
        """What its listing says it takes on the images doors (P4)."""
        return self.caps.image if self.caps is not None else None

    @property
    def makes_videos(self) -> bool:
        """Whether this model serves the video surface (P5)."""
        return "video" in self.surfaces

    @property
    def video_caps(self) -> VideoCapabilities | None:
        """What its listing says it takes on the videos door (P5)."""
        return self.caps.video if self.caps is not None else None

    @property
    def chats(self) -> bool:
        """Whether this model serves chat completions.

        The driver decides it now, per model: a single-model driver
        reports `chat` unless its backend embeds (an Ollama runner is one
        or the other) or it is a decision engine, which is exactly the
        reading this gateway used to make of `embeddings` and
        `chatCapable`; an account takes it from the provider's listing.
        """
        return "chat" in self.surfaces

    @property
    def decides(self) -> bool:
        """Whether this model answers typed decisions (POST /v1/decide)."""
        return (
            "decisions" in self.surfaces
            and self.caps is not None
            and (self.caps.decision is not None)
        )

    @property
    def decision_max_concurrent(self) -> int | None:
        caps = self.caps
        if caps is None or caps.decision is None:
            return None
        return caps.decision.maxConcurrent

    @property
    def context_pool(self) -> int | None:
        return self.runtime.context_pool if self.runtime is not None else None

    @property
    def pool_key(self) -> Key | None:
        """What owns `context_pool`: the runtime, which every driver in
        front of one engine shares."""
        return self.runtime.key if self.runtime is not None else None

    @property
    def parallel_slots(self) -> int:
        if self.runtime is not None and self.runtime.parallel_slots:
            return max(1, self.runtime.parallel_slots)
        return 1

    @property
    def engine_load(self) -> int | None:
        return self.runtime.engine_load if self.runtime is not None else None


@dataclass
class _Unreachable:
    """A driver in the topology that didn't answer `/v1/info`."""

    name: str
    url: str
    error: str
    node: str | None = None


def unreachable_reason(exc: Exception, *, url: str, timeout: float) -> str:
    """Why a driver did not answer `/v1/info`, in words, never empty.

    An httpx timeout's own text is empty, so a driver behind a firewall
    that drops the connection was reported as `()` (2026-10-10: Strata's
    driver on port 8093, which the node's firewall rule did not cover).
    """
    parsed = httpx.URL(url)
    where = f"{parsed.host}:{parsed.port}" if parsed.port else parsed.host
    if isinstance(exc, httpx.ConnectTimeout):
        return (
            f"no answer within {CONNECT_TIMEOUT_SECONDS:g} s connecting to {where}: the machine "
            f"is off the network, or a firewall there is dropping connections to port "
            f"{parsed.port}"
        )
    if isinstance(exc, httpx.ConnectError):
        said = str(exc) or "the connection was refused"
        return f"could not connect to {where} ({said}): nothing is listening there"
    if isinstance(exc, httpx.TimeoutException):
        return f"connected to {where}, then no answer within {timeout:g} s"
    if isinstance(exc, httpx.HTTPStatusError):
        response = exc.response
        try:
            body = response.json()
        except ValueError:
            body = None
        detail = body.get("detail") if isinstance(body, dict) else None
        if isinstance(detail, dict):
            detail = detail.get("detail") or detail.get("title")
        return f"answered {response.status_code}: {detail or response.reason_phrase}"
    said = str(exc)
    return f"{type(exc).__name__}: {said}" if said else type(exc).__name__


@dataclass(frozen=True)
class ControlRootFacts:
    """Where the node list came from on the last refresh, and whether it
    answered. `source` is `config` (the `controlUrl` field, used as
    given), `agent` (derived from this gateway's own agent) or `none`
    (a single-host install). `derived_from` is which of the agent's two
    answers it was -- `node` for the root the node is enrolled to,
    `components` for a `control` component it declares -- for the log."""

    source: str = "none"
    url: str | None = None
    reachable: bool = False
    error: str | None = None
    nodes: int | None = None
    derived_from: str | None = None


@dataclass
class _Snapshot:
    """One resolved view of the world. Replaced wholesale on refresh so a
    request never sees a half-rebuilt table."""

    by_model: dict[str, list[_Backend]] = field(default_factory=dict)
    #: One entry per driver that answered, describing the DRIVER (its
    #: `model` is None). Routing reads `by_model`; this is for the admin
    #: views and for finding the runtime behind a driver.
    reachable: list[_Backend] = field(default_factory=list)
    unreachable: list[_Unreachable] = field(default_factory=list)
    # Keyed by `(node, runtime name)`. Neither half is unique on its
    # own: an alias is shared by every replica of a model, and a NAME is
    # shared by the same model launched on two machines -- see `Key`.
    runtimes: dict[Key, _RuntimeFacts] = field(default_factory=dict)
    # node name -> that node's agent URL. `None` is the default agent,
    # which is the only agent when no control root is configured.
    agents: dict[str | None, str] = field(default_factory=dict)
    control_root: ControlRootFacts = field(default_factory=ControlRootFacts)
    #: The search accounts (P8) that answered their `/v1/info`, set up or
    #: not, in the order a search tries them.
    tools: list[ToolAccount] = field(default_factory=list)
    refreshed_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class ToolAccount:
    """One search account (a tool-driver, P8) the gateway can reach."""

    node: str | None
    name: str
    url: str
    client: ToolDriverClient
    info: ToolDriverInfo

    def runs(self, tool: str) -> bool:
        return self.info.configured and tool in self.info.tools


@dataclass
class _Tier:
    target: str
    backends: list[_Backend]

    def eligible(self) -> list[_Backend]:
        return [b for b in self.backends if b.eligible]


def _person_routing() -> dict[str, list[str]]:
    """Row 37: the routing by role of the person the current request acts
    for (their active group's, from the root's admission answer), or none.
    Read from the request's own context, so a request without a verified
    person, and every read outside a request, gets the install's routing."""
    from .admission import current

    context = current.get()
    return context.role_routing if context is not None else {}


def _personal_targets(model: str) -> list[str]:
    """Row 37: the models a role request tries for this request's person:
    their group's list for the role, less every model outside the allowed
    set (the key's and the person's). Empty when the group does not route
    the role, or routes it to nothing they may reach: the install's slot
    applies then, filtered the same way when the request runs."""
    if not model.startswith("role:"):
        return []
    routing = _person_routing()
    listed = routing.get(model.removeprefix("role:"))
    if not listed:
        return []
    from .admission import current

    context = current.get()
    allowed = context.allowed_models if context is not None else None
    return [target for target in listed if permits(allowed, target) and target != model]


@dataclass
class Resolution:
    """A request's model, resolved to its slot."""

    model: str
    configured: bool
    tiers: list[_Tier]

    def restricted(self, allowed: Allowed, *, local_only: bool = False) -> Resolution:
        if allowed is None and not local_only:
            return self
        if isinstance(allowed, ModelScope) and not allowed.permits(self.model):
            # Row 37: the root checks the name a key asked for; the gateway
            # checks it against the person's group, so a slot alias outside
            # their models is refused as a model is, not served by its targets.
            return Resolution(
                self.model, self.configured, [_Tier(t.target, []) for t in self.tiers]
            )
        return Resolution(
            self.model,
            self.configured,
            [
                _Tier(
                    t.target,
                    [
                        b
                        for b in t.backends
                        if (
                            allowed is None
                            or (permits(allowed, t.target) and permits(allowed, b.public_id))
                        )
                        and (
                            not local_only
                            or (b.info.locality == "local" and b.info.localOnlyEnforced is True)
                        )
                    ],
                )
                for t in self.tiers
            ],
        )

    def surfaces(self) -> list[str]:
        backends = self.backends()
        return (
            (["chat"] if any(b.chats for b in backends) else [])
            + (["embeddings"] if any(b.embeds for b in backends) else [])
            + (["decisions"] if any(b.decides for b in backends) else [])
            + (["speech"] if any(b.speaks for b in backends) else [])
            + (["transcription"] if any(b.transcribes for b in backends) else [])
            + (["translation"] if any(b.translates for b in backends) else [])
            + (["image"] if any(b.makes_images for b in backends) else [])
            + (["video"] if any(b.makes_videos for b in backends) else [])
            + (["moderation"] if any(b.moderates for b in backends) else [])
            + (["completion"] if any(b.completes for b in backends) else [])
            + (["rerank"] if any(b.reranks for b in backends) else [])
        )

    def reported_surfaces(self) -> list[str]:
        """Every surface this slot's models report, including the ones no
        door here serves yet (speech, image, ...), for a refusal to name."""
        seen: dict[str, None] = {}
        for backend in self.backends():
            for surface in backend.surfaces:
                seen.setdefault(surface, None)
        return list(seen)

    def has_backends(self) -> bool:
        return any(t.backends for t in self.tiers)

    def backends(self) -> list[_Backend]:
        return [b for t in self.tiers for b in t.backends]

    def eligible_backends(self) -> list[_Backend]:
        return [b for t in self.tiers for b in t.eligible()]

    def first_model(self) -> list[_Backend]:
        """The eligible replicas of ONE model: the slot's first.

        For a model requested by its own name that is the model; for a
        slot alias (`vectors -> [a, b]`) it is `a`. The doors that must
        never cross models -- embeddings, speech, decisions, rerank --
        choose from this and nothing else, so a first model that is down
        is down rather than replaced by `b`.

        Matching the request's own name instead answered every alias
        with a 503, since no backend's public id is the alias: speech
        was fixed at P3a, embeddings and decisions here.
        """
        first = self.tiers[0] if self.tiers else None
        if first is None:
            return []
        return [b for b in first.eligible() if b.public_id == first.target]

    def runtimes(self) -> list[_RuntimeFacts]:
        """Distinct runtimes behind this slot, in tier order.

        By `(node, name)`: deduplicating on the name alone dropped one
        of two replicas of one model on two machines, so `startable()`
        below could only ever wake whichever of them came first.
        """
        seen: set[Key] = set()
        out: list[_RuntimeFacts] = []
        for backend in self.backends():
            facts = backend.runtime
            if facts is not None and facts.key not in seen:
                seen.add(facts.key)
                out.append(facts)
        return out

    def startable(self) -> list[_RuntimeFacts]:
        """Stopped runtimes that asked to be woken on demand, tier order."""
        return [r for r in self.runtimes() if r.status == STOPPED and r.start_on_demand]

    def waking(self) -> list[_RuntimeFacts]:
        """Runtimes coming up on their own, so a caller should wait: and,
        since row 13, one draining to restart on a new build."""
        return [r for r in self.runtimes() if r.status in COMING_UP or r.restarting]


class RoutingTable:
    """Resolves a requested model to the backends that can serve it."""

    def __init__(
        self,
        *,
        agent_url: str,
        outbound: Outbound | None = None,
        request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        refresh_seconds: float | Callable[[], float] = 15.0,
        slots: Callable[[], Any] | None = None,
        strategy: Callable[[], Any] | None = None,
        control_url: str | Callable[[], Any] | None = None,
        room_wait_seconds: Callable[[], float] | None = None,
        affinity: Callable[[], Any] | None = None,
        search_order: Callable[[], Any] | None = None,
        move_by_first_token: Callable[[], Any] | None = None,
        move_penalty_ms: Callable[[], Any] | None = None,
        spread_by_tokens: Callable[[], Any] | None = None,
    ) -> None:
        self._agent_url = agent_url.rstrip("/")
        # CB3: the prompt tokens in flight on each runtime with a shared
        # pool, each conversation's last prompt, and how long a turn waits
        # for room. See `budget.py`.
        self._ledger = PoolLedger()
        self._sizes = ConversationSizes()
        #: Row 14 (LD3, DI5): each runtime's peak prefill rate and answer time, from
        #: the retained metrics at start and from every answer since. See `prefill.py`.
        self.prefill = PrefillModel()
        #: `moveByFirstToken` and `moveFirstTokenPenaltyMs`, read at every turn.
        self._move_on: Callable[[], Any] = move_by_first_token or (lambda: True)
        self._move_penalty: Callable[[], Any] = move_penalty_ms or (lambda: 2000)
        #: `spreadByTokensHeld`, read at every placement.
        self._spread_tokens: Callable[[], Any] = spread_by_tokens or (lambda: True)
        self._room_wait: Callable[[], float] = room_wait_seconds or (lambda: 120.0)
        # Read live on every refresh, for the same reason `slots` and
        # `strategy` are: `controlUrl` is a config field whose own
        # description promises it "takes effect on the next routing
        # refresh", and whose `requiresRestart` is false. Captured as a
        # string it did neither -- setting it on a running gateway
        # changed nothing until someone restarted the process, which is
        # how a two-machine install came up with its worker enrolled,
        # reachable, and invisible to routing (2026-09-11). A plain
        # string is still accepted, because most callers have one.
        self._control_url_source: Callable[[], Any] = (
            control_url if callable(control_url) else (lambda: control_url)
        )
        # Which token each read and each driver call carries (D8); None
        # runs unauthenticated, as a test table and a dev install do.
        self._outbound = outbound
        self._request_timeout = request_timeout_seconds
        # Read at each sleep, so a PATCH to `routingRefreshSeconds` takes
        # effect after the current wait rather than at the next restart --
        # GET used to show the new interval while the loop slept the old.
        self._refresh_seconds: Callable[[], float] = (
            refresh_seconds if callable(refresh_seconds) else (lambda: float(refresh_seconds))
        )
        # Read live on every resolve, so a PATCH to `modelSlots` or
        # `loadBalancing` takes effect without a restart.
        self._slots = slots or (lambda: [])
        self._strategy = strategy or (lambda: None)
        # CB1: a conversation goes back to its replica under every strategy
        # unless this is off -- for benchmarking replicas, nothing else.
        self._affinity_on: Callable[[], Any] = affinity or (lambda: True)
        # GS7: `webSearchOrder`, read at every search so a PATCH applies to
        # the next one with no restart and no refresh.
        self._search_order: Callable[[], Any] = search_order or (lambda: None)
        self._snapshot = _Snapshot(agents={None: self._agent_url})
        #: Whether the last read of this gateway's own agent got no answer
        #: at all (row 13): see `_discover`.
        self._own_agent_silent = False
        # Clients are cached by (node, name, url) and reused across
        # refreshes. Rebuilding an httpx.AsyncClient every 15s would
        # throw away the connection pool and leak sockets. The node is in
        # the key because the name is not unique across machines.
        self._clients: dict[tuple[str | None, str, str], HttpDriverClient] = {}
        #: One client per search account, kept across refreshes (R1.1).
        self._tool_clients: dict[tuple[str | None, str, str], ToolDriverClient] = {}
        # One `BoundClient` per model a driver serves, by
        # (node, name, url, driver's model id), kept across refreshes so
        # each model's circuit -- its cooldown -- survives them.
        self._bound: dict[tuple[str | None, str, str, str], BoundClient] = {}
        #: The one client this table reads topology with -- five to seven
        #: GETs per refresh, every 15 s, and again inside whatever request
        #: triggered `refresh_if_stale`. Built once here rather than per
        #: GET: `httpx.AsyncClient()` with no `verify=` parses certifi's
        #: PEM bundle, ~104 ms of synchronous CPU on the event loop, so a
        #: refresh used to spend ~0.6 s blocking the loop that serves
        #: every in-flight completion. `trust_env=False` because every
        #: URL it dials is this install's own agent or control root, and
        #: a user's `HTTP_PROXY` -- which the Windows logon task
        #: inherits -- would otherwise swallow the lot and leave the
        #: install at `starting` while actually serving.
        self._json_client = internal_client(timeout=_TOPOLOGY_TIMEOUT)
        self._task: asyncio.Task[None] | None = None
        # One refresh at a time; on-demand callers share it.
        self._refreshing: asyncio.Task[None] | None = None
        # And refreshes never overlap. Three things call `refresh()` — the
        # periodic loop, the lifecycle manager after a stop, and a request
        # that found nothing eligible — and two in flight at once is a
        # lost update: the M7 live run saw a periodic refresh that began
        # before an idle unload finish AFTER the post-unload one and put a
        # `ready` runtime back over a `stopped` one, so the next request
        # went to a driver whose engine was gone. Snapshots now land in
        # the order the refreshes began.
        self._refresh_lock = asyncio.Lock()
        # Demand, by driver and by runtime. Monotonic seconds; never
        # persisted, never replicated — a promoted control root re-reads
        # what is loaded from the agents, not from here.
        # Every one of these is keyed by `(node, name)` -- see `Key`.
        self._inflight: dict[Key, int] = {}
        self._last_request: dict[Key, float] = {}
        self._runtime_inflight: dict[Key, int] = {}
        self._runtime_last_request: dict[Key, float] = {}
        self._ready_since: dict[Key, float] = {}
        # By model, which really is install-wide: the balancer's rotation
        # cursor for one slot.
        self._cursor: dict[str, int] = {}
        # PC4: model and conversation key -> the backend it was sent to.
        self._affinity = AffinityTable()
        #: What the last `_order` did for a conversation; read by `pick`.
        self.last_affinity: str | None = None
        # Runtimes with a stop in flight, counted rather than flagged
        # because `idle_pass` and `_evict_for` can both be stopping one.
        # Shared by reference with every `_Backend` in the snapshot; see
        # `stopping()`.
        self._stopping: dict[Key, int] = {}
        # The last SUCCESSFUL read from each node, by node name. An agent
        # that does not answer is not an agent with nothing on it: its
        # entry here is what the refresh uses instead of an empty list,
        # which is the whole of review §6.1 #9 and §6.2 #18.
        self._last_entries: dict[str | None, list[tuple[str, str]]] = {}
        #: Each node's agent, from the last discovery: the agent that listed
        #: that node's drivers, which their clients name (agent#38 review).
        self._listing_agents: dict[str | None, str] = {}
        #: The search accounts each node last declared -- kept for a node
        #: that did not answer, as its drivers are.
        self._last_tool_entries: dict[str | None, list[tuple[str, str]]] = {}
        #: What the in-flight read of each node found, handed from
        #: `_fetch_driver_entries` to `_fetch_agent`, which decides whether
        #: the read counts (the same answered-or-not rule as the drivers).
        self._fetched_tools: dict[str | None, list[tuple[str, str]]] = {}
        self._last_facts: dict[str | None, dict[Key, _RuntimeFacts]] = {}
        # `(url, source)` last written to the log, so the control root is
        # announced when it is first found and when it changes -- not on
        # every refresh.
        self._announced_control_root: tuple[str | None, str] | None = None
        # The last "did not answer" reason written to the log at WARNING,
        # so a root that is sealed for an hour costs one line, not one
        # every refresh -- and its recovery costs one more.
        self._announced_unreachable: str | None = None
        # The name this gateway's OWN node goes by in the control root's
        # node list, from its own agent's `GET /v1/node` -- so a driver on
        # this node is dialled where this host reaches it (`url`, the
        # loopback address its agent binds and probes) rather than where
        # other hosts do (`advertiseUrl`). See `_fetch_driver_entries`. A
        # failed read keeps the last answer: one blip must not make every
        # local driver look remote.
        self._self_node: str | None = None
        #: Row 79: each node's label, as the control root's node list gives it
        #: (`PUT /v1/nodes/{name}/label`), for `/mcp`'s `model_status`.
        self._node_labels: dict[str, str] = {}

    @property
    def _control_url(self) -> str | None:
        """The control root's address as *configured* right now -- the
        `controlUrl` field, which is the operator's override. `None` means
        the gateway works it out itself; see `_derive_control_url`.

        Normalized on every read rather than at construction, so a
        `PATCH /v1/config` reaches the next refresh. An empty string and
        a whitespace-only value both mean "not set", which is what a UI
        that clears the field sends.
        """
        value = self._control_url_source()
        text = str(value).strip() if value is not None else ""
        return text.rstrip("/") or None

    # --- lifecycle --------------------------------------------------------

    async def start(self) -> None:
        """Do one refresh now, then keep refreshing in the background.

        The first refresh is awaited so the gateway is routable as soon
        as it is serving, rather than 404ing for the first interval.
        """
        await self.refresh()
        if self._task is None:
            self._task = asyncio.create_task(self._refresh_loop(), name="routing-refresh")

    async def aclose(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, BaseException):
                await self._task
            self._task = None
        for client in self._clients.values():
            with contextlib.suppress(BaseException):
                await client.aclose()
        self._clients.clear()
        for tool_client in self._tool_clients.values():
            with contextlib.suppress(BaseException):
                await tool_client.aclose()
        self._tool_clients.clear()
        with contextlib.suppress(BaseException):
            await self._json_client.aclose()
        self._snapshot = _Snapshot(agents={None: self._agent_url})
        #: Whether the last read of this gateway's own agent got no answer
        #: at all (row 13): see `_discover`.
        self._own_agent_silent = False

    def refresh_interval(self) -> float:
        """`routingRefreshSeconds`, or 2 s while an agent holds a drain open
        on a runtime here (row 13): the agent waits on this gateway's
        reports, and the report follows each refresh."""
        seconds = float(self._refresh_seconds())
        if any(f.drain_open for f in self.runtimes()):
            return min(seconds, DRAIN_REFRESH_SECONDS)
        return seconds

    async def _refresh_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self.refresh_interval())
                try:
                    await self.refresh()
                except Exception as e:
                    # Never let a bad refresh kill the loop — the previous
                    # snapshot stays serving, which is strictly better than
                    # a gateway that stops routing because the agent
                    # blipped.
                    log.warning("routing refresh failed; keeping previous table: %s", e)
        except asyncio.CancelledError:
            return

    # --- refresh ----------------------------------------------------------

    async def refresh_if_stale(self, max_age_seconds: float = 1.0) -> bool:
        """Refresh now unless the snapshot is younger than `max_age_seconds`.

        The first live run found the seam: the periodic refresh can be
        `routingRefreshSeconds` behind the agent about readiness, so a
        request arriving in the seconds after an engine turned `ready` —
        or after one was killed — met a stale table and a 503. A request
        that finds nothing eligible pays for one topology read before
        concluding anything; a request that finds a backend never does.
        Concurrent callers share one refresh, and the age floor keeps a
        burst during a long load from turning into a poll storm.
        """
        age = (datetime.now(UTC) - self._snapshot.refreshed_at).total_seconds()
        if age < max_age_seconds:
            return False
        if self._refreshing is None or self._refreshing.done():
            self._refreshing = asyncio.create_task(self.refresh(), name="routing-refresh-on-demand")
        try:
            await asyncio.shield(self._refreshing)
        except Exception as e:
            log.warning("on-demand routing refresh failed; keeping previous table: %s", e)
            return False
        return True

    def recipient_for(self, node: str | None) -> str | None:
        """The audience a token for `node`'s machine names; `None` is this one."""
        if self._outbound is None:
            return None
        return self._outbound.for_node(None if self._is_own_node(node) else node)

    async def _headers(self, recipient: str | None) -> dict[str, str]:
        if self._outbound is None:
            return {}
        return await self._outbound.headers(recipient)

    def _driver_auth(self, node: str | None) -> httpx.Auth | None:
        if self._outbound is None or not self._outbound.enabled:
            return None
        return self._outbound.auth(self.recipient_for(node))

    async def _get_json(self, url: str, recipient: str | None = None) -> Any | None:
        body, error = await self._get_json_or_error(url, recipient)
        if error is not None:
            log.debug("could not read %s: %s", url, error)
        return body

    async def _get_json_or_error(
        self, url: str, recipient: str | None = None
    ) -> tuple[Any | None, str | None]:
        """The body, or why there is none.

        The reason is the HTTP status plus the problem's title when the
        far side sent one -- `503 Locked` is what a sealed control root
        says -- else the transport error. Kept short, because it ends up
        in a 404 an operator reads.
        """
        try:
            response = await self._json_client.get(url, headers=await self._headers(recipient))
        except httpx.HTTPError as e:
            return None, str(e) or type(e).__name__
        if response.status_code >= 400:
            title: str | None = None
            try:
                problem = response.json()
                detail = problem.get("detail") if isinstance(problem, dict) else None
                inner = detail if isinstance(detail, dict) else problem
                title = inner.get("title") if isinstance(inner, dict) else None
            except ValueError:
                title = None
            code = str(response.status_code)
            said = f"{code} {title}" if isinstance(title, str) and title else f"HTTP {code}"
            refused = self._outbound.refusal(recipient) if self._outbound is not None else None
            if response.status_code == 401 and refused:
                # The far side saw no token; the reason is on this machine.
                said += f" ({token_refused_words(refused)})"
            return None, said
        try:
            return response.json(), None
        except ValueError as e:
            return None, f"not JSON: {e}"

    async def _read_own_node(self) -> dict[str, Any] | None:
        """This gateway's own agent's `GET /v1/node`, learning its node name.

        An answer that says *not enrolled* clears the name -- a node can
        un-enroll -- and no answer keeps it.
        """
        node = await self._get_json(f"{self._agent_url}/v1/node", self.recipient_for(None))
        if not isinstance(node, dict):
            return None
        name = node.get("name")
        self._self_node = name if node.get("enrolled") and isinstance(name, str) and name else None
        return node

    async def _derive_control_url(
        self, node: dict[str, Any] | None
    ) -> tuple[str | None, str | None]:
        """Ask this gateway's own agent where the install's control root is.

        Two places a host already knows it: `GET /v1/node` names the root
        this node is enrolled to, which is the answer on a control host
        (its agent enrolls too, since M9) and on a worker; failing that,
        `GET /v1/components` names the `control` component the agent
        declares, which is the answer on a control host nobody has
        enrolled yet -- first boot seeds control, gateway and library
        before the wizard's Start. Neither means a single-host install.

        Returns `(url, "node" | "components")`, or `(None, None)`. Read
        on every refresh, like `controlUrl` itself, so an enrollment or a
        promotion reaches the next refresh with no restart.

        `node` is this agent's `GET /v1/node`, already read by
        `_discover` to learn this gateway's own node name.
        """
        if isinstance(node, dict) and node.get("enrolled"):
            url = node.get("controlUrl")
            if isinstance(url, str) and url.strip():
                return url.strip().rstrip("/"), "node"
        body = await self._get_json(f"{self._agent_url}/v1/components", self.recipient_for(None))
        # Neither read answered: the agent is silent (stopping, restarting),
        # which says nothing about where the control root is (row 13).
        self._own_agent_silent = node is None and body is None
        components = body.get("components") if isinstance(body, dict) else None
        for entry in components if isinstance(components, list) else []:
            if isinstance(entry, dict) and entry.get("kind") == "control":
                url = entry.get("url")
                if isinstance(url, str) and url.strip():
                    return url.strip().rstrip("/"), "components"
        return None, None

    def _announce_control_root(self, url: str | None, source: str, via: str | None) -> None:
        """One log line when the control root is first found or changes."""
        key = (url, source)
        if key == self._announced_control_root:
            return
        self._announced_control_root = key
        if url is None:
            log.info(
                "no control root: the agent at %s is neither enrolled nor declares one, so this "
                "is a single-host install (set controlUrl to override)",
                self._agent_url,
            )
        elif source == "config":
            log.info("control root %s, from the controlUrl config field (used as given)", url)
        else:
            what = (
                "the root this node is enrolled to"
                if via == "node"
                else "the control component its agent declares"
            )
            log.info(
                "control root %s, derived from the agent at %s: %s", url, self._agent_url, what
            )

    async def discover_agents(self) -> dict[str | None, str]:
        """Which agents to read topology from. See `_discover`."""
        agents, _facts = await self._discover()
        return agents

    async def _discover(self) -> tuple[dict[str | None, str], ControlRootFacts]:
        """Which agents to read topology from, and where that answer came from.

        The control root is the `controlUrl` field when an operator set
        one -- used as given, even when it is wrong, because an expert
        naming an address gets that address -- and otherwise whatever
        this gateway's own agent knows (`_derive_control_url`). Until
        2026-09-13 nothing set the field at all and nothing derived it,
        so every multi-host install came up with its workers enrolled,
        reachable, and invisible to routing.

        Without a control root: the one configured agent. With one: the
        node list it reports, each with its agent URL — the lookup that
        closes the loopback:8079 assumption for anything that has to
        reach a runtime on another host. A control root that does not
        answer leaves the previous agent map in place: management being
        down must not empty the routing table -- and the facts say it
        did not answer, so the admin view and the no-models 404 can.
        """
        # Read whether or not the root is configured: the node name it
        # yields decides how this node's own drivers are dialled.
        own_node = await self._read_own_node()
        configured = self._control_url
        via: str | None = None
        if configured is not None:
            control_url: str | None = configured
            source = "config"
        else:
            control_url, via = await self._derive_control_url(own_node)
            source = "agent" if control_url is not None else "none"
            if control_url is None and self._own_agent_silent and self._snapshot.agents:
                # This gateway's own agent answered nothing at all, which is
                # not "a single-host install": an agent stopping drains its
                # gateway with its listener already closed, and reading it
                # as single-host dropped every node's drivers under the
                # answers being drained (row 13, check 6). Keep the last map.
                return dict(self._snapshot.agents), self._snapshot.control_root
        self._announce_control_root(control_url, source, via)
        if control_url is None:
            return {None: self._agent_url}, ControlRootFacts()

        body, error = await self._get_json_or_error(
            f"{control_url}/v1/nodes", RECIPIENT_CONTROL if self._outbound else None
        )
        nodes = body.get("nodes") if isinstance(body, dict) else None
        if not isinstance(nodes, list):
            reason = error or "the response carried no node list"
            if reason != self._announced_unreachable:
                log.warning(
                    "control root at %s did not answer /v1/nodes (%s); keeping the previous "
                    "agent map until it does",
                    control_url,
                    reason,
                )
                self._announced_unreachable = reason
            else:
                log.debug("control root at %s still not answering (%s)", control_url, reason)
            previous = dict(self._snapshot.agents) or {None: self._agent_url}
            facts = ControlRootFacts(
                source=source,
                url=control_url,
                reachable=False,
                error=reason,
                nodes=self._snapshot.control_root.nodes,
                derived_from=via,
            )
            return previous, facts
        agents: dict[str | None, str] = {}
        labels: dict[str, str] = {}
        for node in nodes:
            if not isinstance(node, dict):
                continue
            name, url = node.get("name"), node.get("url")
            if isinstance(name, str) and name and isinstance(url, str) and url:
                agents[name] = url.rstrip("/")
            label = node.get("label")
            if isinstance(name, str) and name and isinstance(label, str) and label.strip():
                labels[name] = label.strip()
        self._node_labels = labels
        listed = len(agents)
        if self._announced_unreachable is not None:
            log.info("control root at %s answers again: %d node(s)", control_url, listed)
            self._announced_unreachable = None
        if not agents:
            # An enrolled-nothing control root: fall back to the agent we
            # were told about, which is the single-host case anyway.
            agents = {None: self._agent_url}
        facts = ControlRootFacts(
            source=source, url=control_url, reachable=True, nodes=listed, derived_from=via
        )
        return agents, facts

    async def refresh(self) -> None:
        async with self._refresh_lock:
            await self._refresh_locked()

    async def _refresh_locked(self) -> None:
        agents, control_root = await self._discover()
        self._listing_agents = dict(agents)

        # A node that has left the install keeps nothing. The per-node
        # caches exist so a missed READ does not erase a node; a node
        # the control root no longer lists really is gone.
        for known in list(self._last_entries):
            if known not in agents:
                self._last_entries.pop(known, None)
        for known in list(self._last_facts):
            if known not in agents:
                self._last_facts.pop(known, None)
        for known in list(self._last_tool_entries):
            if known not in agents:
                self._last_tool_entries.pop(known, None)

        # Every agent, concurrently: its drivers and its runtimes.
        fetched = await asyncio.gather(
            *(self._fetch_agent(node, url) for node, url in agents.items()),
            return_exceptions=True,
        )
        # `(node, name, url)` per driver, so two machines running one
        # model produce two entries rather than one that overwrites the
        # other.
        entries: list[tuple[str | None, str, str]] = []
        tool_entries: list[tuple[str | None, str, str]] = []
        runtimes: dict[Key, _RuntimeFacts] = {}
        for node, result in zip(agents, fetched, strict=True):
            if isinstance(result, BaseException):
                log.warning("reading an agent raised unexpectedly: %s", result)
                continue
            agent_entries, agent_runtimes = result
            entries.extend((node, name, url) for name, url in agent_entries)
            runtimes.update(agent_runtimes)
            tool_entries.extend(
                (node, name, url) for name, url in self._last_tool_entries.get(node, [])
            )

        # Drop clients for drivers that left the topology.
        live_keys = set(entries)
        for client_key in list(self._clients):
            if client_key not in live_keys:
                client = self._clients.pop(client_key)
                log.info("driver %r left the topology; closing its client", client_key[1])
                with contextlib.suppress(BaseException):
                    await client.aclose()
        for bound_key in list(self._bound):
            if bound_key[:3] not in live_keys:
                self._bound.pop(bound_key, None)

        live_tools = set(tool_entries)
        for tool_key in list(self._tool_clients):
            if tool_key not in live_tools:
                tool_client = self._tool_clients.pop(tool_key)
                log.info("search account %r left the topology; closing its client", tool_key[1])
                with contextlib.suppress(BaseException):
                    await tool_client.aclose()

        results, tools = await asyncio.gather(
            asyncio.gather(
                *(self._probe(node, name, url) for node, name, url in entries),
                return_exceptions=True,
            ),
            self._probe_tools(tool_entries),
        )

        snapshot = _Snapshot(
            runtimes=runtimes, agents=agents, control_root=control_root, tools=tools
        )
        for probe in results:
            if isinstance(probe, BaseException):
                log.warning("driver probe raised unexpectedly: %s", probe)
                continue
            if isinstance(probe, _Unreachable):
                snapshot.unreachable.append(probe)
                continue
            snapshot.reachable.append(probe)

        # Aliases claimed by exactly one runtime, for the drivers that do
        # not name the runtime they follow (a hand-written `baseUrl`, or a
        # driver older than M4). By name is the rule; this is the
        # fallback, and it is deliberately silent on a replica pair
        # because naming one of them would be a coin flip.
        # Per NODE, so a driver on node A cannot be joined to a runtime
        # on node B by an alias they both carry -- which is the normal
        # state of a replica pair.
        by_alias: dict[Key, _RuntimeFacts | None] = {}
        for facts in runtimes.values():
            if facts.alias:
                alias_key = (facts.node, facts.alias)
                by_alias[alias_key] = None if alias_key in by_alias else facts

        seen_bound: set[tuple[str | None, str, str, str]] = set()
        for driver in snapshot.reachable:
            seen_bound |= self._expand(driver, snapshot, runtimes, by_alias)
        # A model an account no longer lists takes its circuit with it.
        for bound_key in list(self._bound):
            if bound_key not in seen_bound:
                self._bound.pop(bound_key, None)

        # Stable base order per model; the balancer rotates from here.
        # By `(node, name)`, because the names of two replicas of one
        # model on two machines are equal and `sort` would then leave
        # their order to whichever agent answered first.
        for backends in snapshot.by_model.values():
            backends.sort(key=lambda b: (b.node or "", b.name))

        # Ready-since, so a runtime that loaded and was never asked for
        # anything still counts as idle from the moment it became ready.
        now = time.perf_counter()
        for key, facts in runtimes.items():
            if facts.status == READY:
                self._ready_since.setdefault(key, now)
            else:
                # Row 14: its next engine may read at another speed.
                if self._ready_since.pop(key, None) is not None:
                    self.prefill.forget(key)
        for key in list(self._ready_since):
            if key not in runtimes:
                self._ready_since.pop(key, None)
                self.prefill.forget(key)

        self._snapshot = snapshot
        log.debug(
            "routing table refreshed: %d model(s) across %d reachable driver(s), "
            "%d unreachable, %d runtime(s), %d agent(s)",
            len(snapshot.by_model),
            len(snapshot.reachable),
            len(snapshot.unreachable),
            len(snapshot.runtimes),
            len(snapshot.agents),
        )

    def _expand(
        self,
        driver: _Backend,
        snapshot: _Snapshot,
        runtimes: dict[Key, _RuntimeFacts],
        by_alias: dict[Key, _RuntimeFacts | None],
    ) -> set[tuple[str | None, str, str, str]]:
        """One driver's `models[]`, as routing candidates in `by_model`.

        Answers with the bound-client keys it used, so the refresh can drop
        the circuits of models that are gone. The test fixtures call this
        too, rather than keeping a copy of the join that can drift from it
        -- which is what the previous one did for three weeks (R1.6).
        """
        used: set[tuple[str | None, str, str, str]] = set()
        served = list(driver.info.models or [])
        # The list is read here once; every candidate shares the
        # driver-level facts without it, so an account's six hundred
        # candidates do not each carry six hundred entries.
        light = driver.info.model_copy(update={"models": None})
        driver.info = light
        if not served:
            # Serving nothing is a real answer -- a driver with no model
            # chosen, or an account whose list could not be read -- and
            # there is no key to route on. Its health still shows on the
            # admin surface.
            log.debug("driver %r serves no models right now", driver.name)
            return used
        account = light.catalogue is not None
        for entry in served:
            # **The gateway adds the prefix, because a driver does not know
            # its own name** (P1-1). One upstream model through two
            # accounts is two ids; the same account name on two machines is
            # one account, a replica per model.
            public = f"{driver.name}/{entry.id}" if account else entry.id
            bound_key = (driver.node, driver.name, driver.url, entry.id)
            used.add(bound_key)
            bound = self._bound.get(bound_key)
            if bound is None or bound.public_model != public or bound._inner is not driver.client:
                bound = BoundClient(driver.client, model=entry.id, public_model=public)
                self._bound[bound_key] = bound
            bound.confirmed_local = light.locality == "local" and light.localOnlyEnforced is True
            backend = replace(driver, client=bound, model=entry, public_id=public)
            self._join_runtime(backend, runtimes, by_alias)
            if driver.runtime is None and backend.runtime is not None:
                # The driver-level entry in `reachable` is what the attempt
                # hooks look a runtime up on; a companion's one model tells
                # it which runtime it fronts.
                driver.runtime = backend.runtime
            snapshot.by_model.setdefault(public, []).append(backend)
        return used

    def _join_runtime(
        self,
        backend: _Backend,
        runtimes: dict[Key, _RuntimeFacts],
        by_alias: dict[Key, _RuntimeFacts | None],
    ) -> None:
        """Join one candidate to the engine runtime behind its driver."""
        if backend.info.runtime:
            # **On this driver's own node.** `/v1/info` reports a
            # bare name, and a bare name matches a replica on another
            # machine just as well -- which is how a driver on node A
            # came to follow node B's runtime and read its status.
            backend.runtime = runtimes.get((backend.node, backend.info.runtime))
            if backend.runtime is None:
                # Raised from DEBUG (M7's record asked for this):
                # "routable on faith" is the eligibility rule saying
                # yes to an engine whose state it does not know, and
                # it is worth a line an operator will see.
                log.warning(
                    "driver %r on node %r follows runtime %r, which that node does not "
                    "report; treating it as routable on faith",
                    backend.name,
                    backend.node,
                    backend.info.runtime,
                )
        else:
            backend.runtime = by_alias.get((backend.node, backend.public_id))

    async def _fetch_agent(
        self, node: str | None, url: str
    ) -> tuple[list[tuple[str, str]], dict[Key, _RuntimeFacts]]:
        """One node's two reads, with the last successful answer kept.

        **A node that did not answer is not a node with nothing on it.**
        Both reads report whether they got an answer, and a failure
        reuses what that node last said rather than the empty value —
        which the rest of the refresh would otherwise act on as fact
        (review §6.1 #9 and §6.2 #18). The control root's own read has
        worked this way since the day it was written, eighty lines
        above; these two did not.

        Stale facts are bounded by the thing that actually checks
        liveness: every entry is probed at its own `/v1/info` below, so
        a driver on a node whose agent is down lands in `unreachable`
        and is not routed to. What survives is the *shape* of that node
        — which engines exist and what state they were last in — which
        is exactly what a missed read should not be allowed to erase.
        """
        (entries, entries_ok), (runtimes, runtimes_ok) = await asyncio.gather(
            self._fetch_driver_entries(url, local=self._is_own_node(node), node=node),
            self._fetch_runtime_facts(url, node),
        )
        if entries_ok:
            self._last_entries[node] = entries
            self._last_tool_entries[node] = self._fetched_tools.pop(node, [])
        else:
            entries = list(self._last_entries.get(node, []))
            self._fetched_tools.pop(node, None)
        if runtimes_ok:
            self._last_facts[node] = runtimes
        else:
            runtimes = dict(self._last_facts.get(node, {}))
        return entries, runtimes

    async def fetch_driver_entries(self) -> list[tuple[str | None, str, str]]:
        """`(node, name, url)` for every inference-driver across every agent.

        Public because `POST /v1/config/test` reads the topology fresh
        rather than off the last refresh — the point of a Test button is
        the world as it is now. Which is also why this one does **not**
        fall back to the last successful read: a Test button that
        answers from a cache is answering the wrong question.
        """
        agents = await self.discover_agents()
        out: list[tuple[str | None, str, str]] = []
        for node, url in agents.items():
            entries, _ = await self._fetch_driver_entries(
                url, local=self._is_own_node(node), node=node
            )
            out.extend((node, name, entry_url) for name, entry_url in entries)
        return out

    def _is_own_node(self, node: str | None) -> bool:
        """Is `node` the one this gateway runs on? `None` is the
        single-host map, whose only agent is this gateway's own."""
        return node is None or (self._self_node is not None and node == self._self_node)

    async def _fetch_driver_entries(
        self, agent_url: str, *, local: bool = False, node: str | None = None
    ) -> tuple[list[tuple[str, str]], bool]:
        """`(entries, answered)`. Entries are `(name, url)` for each
        inference-driver one agent declares, at the address a peer
        reaches it — `Component.advertiseUrl` when the agent stamps one,
        else `url`.

        **Except on this gateway's own node (`local`), where it is always
        `url`** (2026-09-23). `advertiseUrl` is the node's advertise host
        with the driver's own port, and that derivation is wrong wherever
        the host's ports are remapped -- a container, where the node
        advertises the NAS address and a published agent port, and the
        companion driver's port was never published at all. Dialling it
        from inside the container reaches the NAS, not the driver, so a
        model launched on the container's own GPU was unroutable from the
        gateway beside it. `url` is the loopback address the agent binds
        the driver on and probes it at, so it is reachable from this host
        by construction -- on bare metal too, where it also saves the
        trip out through the LAN address and back.

        **The flag is the point.** An empty list used to mean both "this
        agent supervises no drivers" and "this agent did not answer", and
        the refresh acts on the difference: it closes the HTTP clients of
        drivers it believes have left, *under whatever requests are using
        them*, and un-routes their models. One 401 from clock skew, one
        5 s timeout, or the agent restart the Reach switch performs on
        purpose was enough (review §6.1 #9). The caller keeps the last
        successful answer for a node that did not answer this time; the
        per-driver `/v1/info` probe below is the real liveness check and
        still runs.
        """
        body = await self._get_json(f"{agent_url}/v1/components", self.recipient_for(node))
        if body is None:
            log.warning("could not read %s/v1/components; keeping what it last declared", agent_url)
            return [], False
        components = body.get("components") if isinstance(body, dict) else None
        if not isinstance(components, list):
            return [], False
        out: list[tuple[str, str]] = []
        tools: list[tuple[str, str]] = []
        for entry in components:
            if not isinstance(entry, dict) or entry.get("kind") not in (
                "inference-driver",
                "tool-driver",
            ):
                continue
            # `advertiseUrl` is where a peer on another host reaches the
            # component — the agent's advertise host with that component's
            # port — and `url` is what the agent binds and probes, which is
            # loopback for everything an agent spawns. Prefer the first for
            # another node -- that is what makes a companion driver there
            # routable from here (M7) -- and the second for this one.
            name = entry.get("name")
            url = (
                entry.get("url") or entry.get("advertiseUrl")
                if local
                else _remote_url(name, entry, same_host=_loopback_url(agent_url))
            )
            if isinstance(name, str) and name and isinstance(url, str) and url:
                # A search account (P8) is found the same way and kept apart:
                # it serves no model, so it must never reach `_probe`.
                (tools if entry.get("kind") == "tool-driver" else out).append(
                    (name, url.rstrip("/"))
                )
        self._fetched_tools[node] = tools
        return out, True

    async def _fetch_runtime_facts(
        self, agent_url: str, node: str | None
    ) -> tuple[dict[Key, _RuntimeFacts], bool]:
        """`(facts, answered)`. Facts are `(node, runtime name)` -> what the agent
        knows about it: where the `ready` gate, attribution, context,
        capacity and the lifecycle policy fields all come from.

        **The flag is the point, and this is the wider of the two.** An
        empty map leaves every driver on that node with `runtime is
        None`, which the eligibility rule reads as "follows nothing of
        ours, route to it whenever it is reachable" — so a stopped, a
        loading and a crashed engine all become routable, from one
        missed read (review §6.2 #18). Its widest trigger is not the
        post-unload window this project diagnosed in 2026-09-11 but a
        401 from clock skew, a 5 s timeout, or the agent restart the
        Reach switch performs on purpose. A failed read means **keep the
        previous facts**, not keep the faith.
        """
        body = await self._get_json(f"{agent_url}/v1/runtimes", self.recipient_for(node))
        if body is None:
            log.warning(
                "could not read %s/v1/runtimes; keeping the facts from its last answer", agent_url
            )
            return {}, False
        runtimes = body.get("runtimes") if isinstance(body, dict) else None
        if not isinstance(runtimes, list):
            return {}, False
        facts: dict[Key, _RuntimeFacts] = {}
        for entry in runtimes:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            if not isinstance(name, str) or not name:
                continue
            capabilities = entry.get("capabilities")
            context = capabilities.get("contextLength") if isinstance(capabilities, dict) else None
            slots = capabilities.get("parallelSlots") if isinstance(capabilities, dict) else None
            pool = capabilities.get("contextPoolTokens") if isinstance(capabilities, dict) else None
            idle = entry.get("idleUnloadSeconds")
            load = entry.get("engineLoad")
            # **The node we asked, never the one the agent reports.** The
            # drivers from this same agent are keyed by the node we asked,
            # and a runtime must join them. The two were read as "the same
            # thing" until A4 (2026-09-30) found where they differ: a
            # sealed control root leaves the gateway keying its own agent
            # as `None`, while an enrolled agent stamps its name on every
            # runtime, so nothing joined and every engine on the machine,
            # stopped or loading, was routable on faith.
            owner = node
            facts[(owner, name)] = _RuntimeFacts(
                name=name,
                alias=entry.get("modelAlias") if isinstance(entry.get("modelAlias"), str) else None,
                status=str(entry["status"]) if entry.get("status") else None,
                node=owner,
                url=entry.get("url") if isinstance(entry.get("url"), str) else None,
                context_length=context if isinstance(context, int) and context > 0 else None,
                parallel_slots=slots if isinstance(slots, int) and slots > 0 else None,
                idle_unload_seconds=idle if isinstance(idle, int) and idle > 0 else None,
                start_on_demand=bool(entry.get("startOnDemand")),
                stop_reason=str(entry["stopReason"]) if entry.get("stopReason") else None,
                spec={k: entry[k] for k in _SPEC_FIELDS if entry.get(k) is not None},
                context_pool=pool if isinstance(pool, int) and pool > 0 else None,
                drain=entry["drain"] if isinstance(entry.get("drain"), dict) else None,
                engine_load=load if isinstance(load, int) and load >= 0 else None,
                adapters=_adapter_names(entry.get("adapters")),
                last_error=str(entry["lastError"]) if entry.get("lastError") else None,
            )
        return facts, True

    async def _probe_tools(self, entries: list[tuple[str | None, str, str]]) -> list[ToolAccount]:
        """Every search account that answers its `/v1/info`, in search order.

        **A free account before one that bills**, so an install with a
        SearXNG and a Brave key pays only when SearXNG could not answer --
        found by the first acceptance run, where name order sent every
        search to Brave. Then this gateway's own node first (a loopback
        hop), then by node and name, so the order is stable and a second
        account is a real fallback rather than a coin flip.
        """

        async def one(node: str | None, name: str, url: str) -> ToolAccount | None:
            client = self._tool_clients.get((node, name, url))
            if client is None:
                client = ToolDriverClient(
                    name=name,
                    base_url=url,
                    node=node,
                    auth=self._driver_auth(node),
                    listed_by=self._listing_agents.get(node),
                )
                self._tool_clients[(node, name, url)] = client
            try:
                info = await client.info()
            except (httpx.HTTPError, ValueError) as e:
                log.info("search account %r at %s did not answer: %s", name, url, e)
                return None
            return ToolAccount(node=node, name=name, url=url, client=client, info=info)

        found = await asyncio.gather(
            *(one(node, name, url) for node, name, url in entries), return_exceptions=True
        )
        accounts = [a for a in found if isinstance(a, ToolAccount)]
        accounts.sort(
            key=lambda a: (
                a.info.billing != "free",
                not self._is_own_node(a.node),
                a.node or "",
                a.name,
            )
        )
        return accounts

    def search_accounts(self, tool: str = "web_search") -> list[ToolAccount]:
        """The accounts that run `tool` right now, in the order to try them."""
        return [a for a, _ in self._ordered_tools() if a.runs(tool)]

    def _ordered_tools(self) -> list[tuple[ToolAccount, str]]:
        """Every search account in the order a search tries them, each with
        where its place came from (GS7).

        The accounts `webSearchOrder` names come first, in its order; an
        entry is an account's name (every node's account of that name, in
        the default order) or `node:name`. The rest follow in the default
        order the snapshot holds (free before billed, this machine's before
        another's). An entry naming no account is ignored. Computed on every
        call from the live setting, never cached with the snapshot.
        """
        default = list(self._snapshot.tools)
        raw = self._search_order()
        entries = [e.strip() for e in raw if isinstance(e, str) and e.strip()] if raw else []
        placed: list[tuple[ToolAccount, str]] = []
        taken: set[int] = set()
        for entry in entries:
            for account in default:
                if id(account) in taken:
                    continue
                if entry == account.name or (
                    account.node is not None and entry == f"{account.node}:{account.name}"
                ):
                    taken.add(id(account))
                    placed.append((account, "order"))
        placed.extend((a, "default") for a in default if id(a) not in taken)
        return placed

    def tool_accounts(self) -> list[ToolAccount]:
        """Every search account that answered, set up or not."""
        return list(self._snapshot.tools)

    def mcp_accounts(self) -> list[ToolAccount]:
        """The tool-drivers that run remote MCP (row 59b), in search order.

        Set up or not: remote MCP needs no account settings, so a search
        account still waiting for its key runs it too."""
        return [a for a, _ in self._ordered_tools() if "mcp" in a.info.tools]

    async def _probe(self, node: str | None, name: str, url: str) -> _Backend | _Unreachable:
        client = self._clients.get((node, name, url))
        if client is None:
            client = HttpDriverClient(
                name=name,
                base_url=url,
                timeout_seconds=self._request_timeout,
                auth=self._driver_auth(node),
                node=node,
                listed_by=self._listing_agents.get(node),
            )
            self._clients[(node, name, url)] = client
        try:
            info = await client.info()
        except (httpx.HTTPError, ValueError) as e:
            reason = unreachable_reason(e, url=url, timeout=self._request_timeout)
            return _Unreachable(name=name, url=url, error=reason, node=node)
        # The reservation map is passed BY REFERENCE: every backend in
        # every snapshot reads the one the table owns, so a stop taken
        # after this refresh is visible to a backend built before it.
        return _Backend(
            name=name, url=url, client=client, info=info, node=node, stopping=self._stopping
        )

    # --- demand -------------------------------------------------------------
    #
    # The `RoutingHooks` protocol `TieredClient` calls around every attempt.

    def _runtime_key_for_driver(self, key: Key) -> Key | None:
        """The runtime behind this driver, by `(node, name)` both ways.

        Scanning by bare driver name returned the FIRST backend with
        that name, which on a two-machine replica pair is a coin flip --
        so an attempt against node B's driver could be counted against
        node A's runtime, and undone against it too.
        """
        for backend in self._snapshot.reachable:
            if backend.key == key:
                return backend.runtime.key if backend.runtime is not None else None
        return None

    def on_attempt_start(self, driver: str, *, node: str | None = None) -> Key | None:
        """Count this attempt, and answer with the runtime it counted
        against so the other end undoes exactly this.

        Resolving the runtime again at the end would resolve it against
        whatever snapshot has since been installed, and the two answers
        need not agree -- see `RoutingHooks.on_attempt_start`.

        `node` arrives from the client, which got it from the agent that
        reported the driver; without it two machines' replicas of one
        model share every counter here.
        """
        key: Key = (node, driver)
        self._inflight[key] = self._inflight.get(key, 0) + 1
        runtime = self._runtime_key_for_driver(key)
        if runtime is not None:
            self._runtime_inflight[runtime] = self._runtime_inflight.get(runtime, 0) + 1
        return runtime

    def on_attempt_end(
        self,
        driver: str,
        *,
        node: str | None = None,
        runtime: Key | None,
        served: bool,
        elapsed_ms: int = 0,
        error: str | None = None,
        retry_disposition: str | None = None,
        usage: Any = None,
        first_ms: int | None = None,
        model: str | None = None,
    ) -> None:
        key: Key = (node, driver)
        self._inflight[key] = max(0, self._inflight.get(key, 0) - 1)
        if runtime is not None:
            self._runtime_inflight[runtime] = max(0, self._runtime_inflight.get(runtime, 0) - 1)
        if served:
            now = time.perf_counter()
            self._last_request[key] = now
            if runtime is not None:
                self._runtime_last_request[runtime] = now
                self.prefill.observe(
                    runtime,
                    prompt=getattr(usage, "promptTokens", None),
                    cached=getattr(usage, "cachedPromptTokens", None),
                    first_ms=first_ms,
                    elapsed_ms=elapsed_ms,
                )
        self._note_attempt(
            AttemptRow(
                driver=driver,
                model=model,
                elapsed_ms=elapsed_ms,
                served=served,
                # The row keeps the NAMES, which is what the contract and
                # every UI render -- but taken from the key the attempt
                # was actually counted against rather than from a second,
                # independent scan that could disagree with it.
                runtime=runtime[1] if runtime is not None else None,
                node=runtime[0] if runtime is not None else node,
                backend=self._backend_for_driver(key),
                error=error,
                retry_disposition=retry_disposition,
                usage_known=usage is not None
                and getattr(usage, "promptTokens", None) is not None
                and getattr(usage, "completionTokens", 0) is not None,
                prompt_tokens=getattr(usage, "promptTokens", None),
                completion_tokens=getattr(usage, "completionTokens", 0)
                if usage is not None
                else None,
                cached_tokens=getattr(usage, "cachedPromptTokens", None),
                first_ms=first_ms,
            )
        )

    # --- per-attempt collection (M8) ----------------------------------------
    #
    # The hooks fire on whatever task is running the request, so the rows
    # are collected into a contextvar rather than onto the table: the
    # table is shared and long-lived, and a dict keyed by anything else
    # would need a request id the driver protocol has no room for.
    #
    # The route opens a collection scope, reads it back after the
    # response is built, and joins it to the facts only it holds (tokens,
    # wake cost). Without a scope open, noting an attempt is a no-op —
    # which is what keeps the existing tests, and anything calling
    # `generate()` outside a request, working unchanged.

    def _note_attempt(self, row: AttemptRow) -> None:
        collected = _attempts.get()
        if collected is not None:
            collected.append(row)

    def _backend_for_driver(self, key: Key) -> str | None:
        for backend in self._snapshot.reachable:
            if backend.key == key:
                kind = getattr(backend.info, "backend", None)
                return getattr(kind, "value", None) if kind is not None else None
        return None

    # --- stop reservations --------------------------------------------------

    @contextmanager
    def stopping(self, runtime: Key) -> Iterator[None]:
        """Hold a runtime out of routing while a stop for it is in flight.

        `idle_pass` and `_evict_for` are check-await-act: they establish
        that nothing is in flight, then **await** an HTTP call to the
        agent. A request arriving inside that await is routed to an
        engine that is being shut down — a 502 on the non-streamed path
        and, because M10's commit point forbids failover once a token is
        out, a visibly truncated answer on the streamed one.

        A context manager rather than a pair of calls because the one
        property that matters is that it is always released: a
        reservation left behind removes a healthy runtime from the
        install for the life of the process. Counted rather than
        flagged because an idle pass and an eviction can be stopping the
        same runtime, and the inner span finishing must not un-reserve
        it for the outer one.

        The span is the stop call and nothing longer. Afterwards the
        runtime's own `status` carries the ineligibility, which is the
        honest source for it.
        """
        self._stopping[runtime] = self._stopping.get(runtime, 0) + 1
        try:
            yield
        finally:
            remaining = self._stopping.get(runtime, 1) - 1
            if remaining > 0:
                self._stopping[runtime] = remaining
            else:
                self._stopping.pop(runtime, None)

    def is_stopping(self, runtime: Key) -> bool:
        return self._stopping.get(runtime, 0) > 0

    async def record_stopped(self, runtime: Key) -> None:
        """Keep a confirmed agent stop even if the following refresh fails.

        Serialize with refresh so a read already in flight cannot restore an
        older ready snapshot after the switch releases its reservation.
        """
        async with self._refresh_lock:
            facts = self._snapshot.runtimes.get(runtime)
            if facts is None:
                return
            stopped = replace(facts, status="stopped", stop_reason="operator")
            self._snapshot.runtimes[runtime] = stopped
            self._last_facts.setdefault(runtime[0], {})[runtime] = stopped
            self._ready_since.pop(runtime, None)
            backends = self._snapshot.reachable + [
                b for group in self._snapshot.by_model.values() for b in group
            ]
            for backend in backends:
                if backend.runtime is not None and backend.runtime.key == runtime:
                    backend.runtime = stopped

    def inflight(self, driver: Key) -> int:
        return self._inflight.get(driver, 0)

    def runtime_inflight(self, runtime: Key) -> int:
        return self._runtime_inflight.get(runtime, 0)

    def idle_seconds(self, runtime: Key) -> float | None:
        """How long since this runtime last served a request through the
        gateway — or, for one that never has, since it became ready.
        None when it is not ready and never served."""
        last = self._runtime_last_request.get(runtime)
        since = self._ready_since.get(runtime)
        marks = [m for m in (last, since) if m is not None]
        if not marks:
            return None
        return time.perf_counter() - max(marks)

    def driver_idle_seconds(self, driver: Key) -> int | None:
        last = self._last_request.get(driver)
        return int(time.perf_counter() - last) if last is not None else None

    # --- resolution -------------------------------------------------------

    def _slot_targets(self, model: str) -> tuple[bool, list[str]]:
        """`(configured, targets)` for a model: itself first, then the
        configured targets in order, duplicates dropped."""
        configured: dict[str, Any] | None = None
        raw = self._slots()
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict) and item.get("model") == model:
                    configured = item
                    break
        targets = [model]
        if configured is not None:
            for target in configured.get("targets") or []:
                if isinstance(target, str) and target and target not in targets:
                    targets.append(target)
        return configured is not None, targets

    def configured_slots(self) -> list[str]:
        raw = self._slots()
        if not isinstance(raw, list):
            return []
        return [
            item["model"]
            for item in raw
            if isinstance(item, dict) and isinstance(item.get("model"), str) and item["model"]
        ]

    def resolve(self, model: str) -> Resolution:
        """The slot for `model`: its own replicas, then each configured
        target's, **every configured tier kept — including empty ones**.

        Empty tiers used to be dropped here, and that quietly renumbered
        the ones after them. A slot configured `[local-8b, cloud]` whose
        `local-8b` had never been launched (no runtime, so no companion
        driver, so nothing advertising that model id) collapsed to one
        tier, and the cloud fallback answered reporting `tier: 1` — so an
        operator whose primary was missing was told the primary served
        the request.

        Routing was never wrong; the order is the same either way. Only
        the label was, and `TieredClient` had already been written the
        other way ("empty tiers are kept so `tier` counts the slot's
        tiers, not the eligible ones"). It kept a tier whose target
        existed but was ineligible, while this dropped one whose target
        had nothing at all — two rules for one question, and the
        contract's `tier` description states this one.

        **The slot's own name is the one conditional tier**, and the
        condition is *does this install declare a runtime under that
        name*. `_slot_targets` always puts it first, and it is implicit —
        "this model's own replicas" — rather than something the operator
        listed. Two shapes hide behind that:

        * `{model: "chat", targets: [local-8b, cloud]}`, where `chat` is
          a **virtual alias** nothing is ever launched under. An empty
          self tier there would push both of the operator's targets up a
          number, which is the same defect in the other direction and is
          how the first attempt at this fix broke five tests.
        * `{model: "qwen3-8b", targets: [cloud]}`, where the slot's name
          **is a real local model** — the shape the UI produces. There
          the self tier IS the primary, and dropping it because its
          companion driver happened to be down at this refresh made the
          cloud answer `tier: 1`: *the primary served this*, which is
          exactly the question tiered failover exists to answer,
          answered backwards. Review §6.2 #20, the second case the
          2026-09-10 carve-out left behind; fixed at R3 item 3.

        `_declares_runtime` tells them apart. Note which map it reads and
        which it does not: `runtimes` is what the install DECLARES, read
        per node from each agent and independent of what is advertising
        anything right now; `by_model` is the instant, and its being
        empty is the condition under test.

        A slot where nothing resolves is still a 404, because
        `has_backends()` asks whether any tier has backends rather than
        whether any tier exists. And `GET /v1/admin/routing` now shows a
        configured target with an empty backend list, which is the
        diagnosis an operator wants: *you asked for `local-8b` and
        nothing serves it.*
        """
        personal = _personal_targets(model)
        configured, targets = (True, [model, *personal]) if personal else self._slot_targets(model)
        declared = self._declares_runtime(model)
        tiers: list[_Tier] = []
        for index, target in enumerate(targets):
            backends = list(self._snapshot.by_model.get(target, []))
            if index == 0 and not backends and not declared:
                continue
            tiers.append(_Tier(target=target, backends=backends))
        return Resolution(model=model, configured=configured, tiers=tiers)

    def _declares_runtime(self, model: str) -> bool:
        """Does any node in this install declare an engine runtime under
        this name? — which is what separates a primary that is currently
        down from a name that was never a primary at all.

        **By alias OR by name, and both halves earn their place.** The
        alias is what a companion driver advertises as its `modelId`
        (M6), so it is the match that fires on the live install. But
        `RuntimeSpec.modelAlias` is optional, and a runtime declared
        without one still gets a companion driver advertising *something*
        — matching only on `alias` would drop the self tier for every
        operator who never typed one, which is this same defect reached
        by a different route.

        Over-matching is the safe direction and is worth saying why: this
        decides a **label**, never an order. `_slot_targets` produces the
        same sequence either way and `pick` walks it the same way, so the
        cost of keeping a tier that should have gone is one number, while
        the cost of dropping one is a fallback claiming to be the
        primary.

        Iterates rather than looking up, because `runtimes` is keyed by
        `(node, name)` (R1.6) and the question is install-wide: one
        model on two machines is two entries, and either answers it.
        """
        base, colon, adapter = model.rpartition(":")
        return any(
            facts.alias == model
            or facts.name == model
            # Row 61: `<alias>:<adapter>` is declared by a runtime holding it.
            or (bool(colon) and adapter in facts.adapters and base in (facts.alias, facts.name))
            for facts in self._snapshot.runtimes.values()
        )

    def adapter_refusal(self, model: str) -> str | None:
        """Row 61: why nothing serves `<base>:<adapter>`, naming the runtimes
        of the base that could load it; None when `model` is not an adapter
        of a model a local runtime serves (an unknown model, an account's id
        that holds a colon, or an adapter some runtime does hold)."""
        base, colon, adapter = model.rpartition(":")
        if not colon or not base or not adapter or model in self._snapshot.by_model:
            return None
        runtimes = sorted(
            {b.runtime.name for b in self._snapshot.by_model.get(base, []) if b.runtime is not None}
        )
        if not runtimes:
            return None
        return (
            f"No runtime of {base} holds the adapter {adapter}. Runtimes that could load it: "
            f"{', '.join(runtimes)}. Add it to their settings profile under Also load these "
            "adapters, then start the runtime again."
        )

    def _order(
        self, target: str, backends: list[_Backend], affinity: str | None = None
    ) -> list[_Backend]:
        """Balance one tier.

        Rotate by a per-target cursor so an idle install alternates, then
        under `least_busy` stable-sort by in-flight requests per slot of
        capacity so a busy one fills capacity before queueing on a
        saturated replica. `round_robin` is the rotation alone.

        Under `conversation` (PC4, the default) a request whose
        conversation was sent to one of these backends before goes there
        again, ahead of the least-busy order, **unless that backend is
        saturated while another has a free slot**: then the least-busy
        order stands and the conversation moves with it. A warm cache is
        worth a short queue, not a long one, and it never outranks
        eligibility, which was settled before this is called.
        """
        self.last_affinity = None
        if not self.affinity_on():
            affinity = None
        if len(backends) <= 1:
            if affinity is not None and backends:
                self._affinity.put(target, affinity, backends[0].key)
            return list(backends)
        cursor = self._cursor.get(target, 0)
        self._cursor[target] = cursor + 1
        rotated = backends[cursor % len(backends) :] + backends[: cursor % len(backends)]
        placement = self.placement()
        if placement == ROUND_ROBIN:
            ordered = rotated
        elif placement == SPREAD:
            # Stable on the rotation, so the last tie goes in turn.
            ordered = sorted(rotated, key=self._spread_key(target, rotated, affinity))
        else:
            ordered = sorted(rotated, key=lambda b: self._load(b) / b.parallel_slots)
        if affinity is None:
            return ordered
        pinned_key = self._affinity.get(target, affinity)
        pinned = next((b for b in backends if b.key == pinned_key), None)
        if pinned is None:
            self.last_affinity = MOVED if pinned_key is not None else NEW
        elif (
            self.inflight(pinned.key) < pinned.parallel_slots
            or all(self.inflight(b.key) >= b.parallel_slots for b in backends)
            # Row 14: where a turn's prediction can be made, it is sized and judged
            # when it joins the line (`wait_or_move`), not moved by a count here.
            or self._can_predict(pinned, target, affinity)
        ):
            ordered = [pinned, *(b for b in ordered if b is not pinned)]
            self.last_affinity = HIT
        else:
            self.last_affinity = MOVED
        self._affinity.put(target, affinity, ordered[0].key)
        return ordered

    def _load(self, backend: _Backend) -> int:
        """Requests on this backend now: what this gateway sent, or the engine's own
        count where it says one (row 14, M4-LOAD, vLLM's `/load`), whichever is more.
        The engine's count includes other doors' requests, which this gateway never saw."""
        return max(self.inflight(backend.key), backend.engine_load or 0)

    @staticmethod
    def _capacity(backend: _Backend) -> int | None:
        """The tokens a replica's slots can hold together, when it says: its shared
        pool, else a context for each slot."""
        if backend.context_pool:
            return backend.context_pool
        runtime = backend.runtime
        if runtime is not None and runtime.context_length:
            return runtime.context_length * backend.parallel_slots
        return None

    def _expected_wait(self, backend: _Backend) -> int:
        """Whole seconds a new request would wait for a place there, or 0 (row 14)."""
        runtime = backend.runtime
        if runtime is None:
            return 0
        service = self.prefill.service_seconds(runtime.key)
        queue = fair_queue.of(self)
        waiting = queue.waiting_for(runtime.key)
        if service is None or (
            waiting == 0 and queue.running(runtime.key) < backend.parallel_slots
        ):
            return 0
        return round(
            wait_seconds(waiting=waiting, parallel=backend.parallel_slots, service_seconds=service)
        )

    def _spread_key(
        self, target: str, backends: list[_Backend], affinity: str | None
    ) -> Callable[[_Backend], tuple[float, ...]]:
        """How `spread` ranks a replica for a new conversation, lowest first (DI5).
        With `spreadByTokensHeld` off, only the conversations per slot and then the
        requests in flight, as before row 14. On:

        1. the prompt tokens it holds as a share of its context, in steps of a
           twentieth, so a small difference leaves the rest to decide. Left out
           unless every replica says how much it can hold;
        2. the conversations it holds per slot;
        3. the seconds a new request would wait for a place there;
        4. its requests in flight per slot (`_load`).

        Three short chats and three 80,000-token agent sessions count the same
        in step 2, and in step 1 they do not.
        """
        held = self._affinity.held(target, besides=affinity)
        if self._spread_tokens() is False:
            # The expert override: the order before row 14, conversations per slot
            # then this gateway's requests in flight.
            return lambda b: (
                held.get(b.key, 0) / b.parallel_slots,
                self.inflight(b.key) / b.parallel_slots,
            )
        capacities = {b.key: self._capacity(b) for b in backends}
        tokens = (
            self._affinity.held_tokens(target, self._sizes, besides=affinity)
            if all(capacities.values())
            else None
        )

        def key(b: _Backend) -> tuple[float, ...]:
            share = 0.0
            if tokens is not None:
                share = round(tokens.get(b.key, 0) / (capacities[b.key] or 1) * 20)
            return (
                share,
                held.get(b.key, 0) / b.parallel_slots,
                self._expected_wait(b),
                self._load(b) / b.parallel_slots,
            )

        return key

    def move_enabled(self) -> bool:
        """`moveByFirstToken`: anything but an explicit off is on."""
        return self._move_on() is not False

    def _can_predict(self, backend: _Backend, target: str, conversation: str | None) -> bool:
        """Whether a turn held by `backend` can be judged: the rule is on, the runtime's
        prefill rate and answer time are known, and the conversation's last prompt is."""
        runtime = backend.runtime
        return (
            conversation is not None
            and runtime is not None
            and self.move_enabled()
            and self.prefill.rate(runtime.key) is not None
            and self.prefill.service_seconds(runtime.key) is not None
            and self._sizes.get(target, conversation) is not None
        )

    def wait_or_move(
        self, home: fair_queue.Seat, *, prompt: int, held: int | None
    ) -> WaitOrMove | None:
        """The choice for a turn that waits for `home`, which holds `held` tokens of
        its `prompt` (row 14, LD3). None when it cannot be predicted: the turn then
        waits for `home` as CB3 had it, or goes to any seat with room."""
        runtime = home.runtime
        if (
            held is None
            or runtime is None
            or not self.move_enabled()
            or self.prefill.rate(runtime) is None
            or self.prefill.service_seconds(runtime) is None
        ):
            return None
        try:
            penalty = max(0.0, float(self._move_penalty()))
        except (TypeError, ValueError):
            penalty = 2000.0
        return WaitOrMove(
            model=self.prefill,
            queue=fair_queue.of(self),
            home=home,
            prompt=prompt,
            held=held,
            penalty_ms=penalty,
        )

    def _moved(self, target: str, conversation: str, backend: _Backend | None) -> None:
        """A held turn went to another replica: its prompt is there now."""
        if backend is not None:
            self._affinity.put(target, conversation, backend.key)

    def placement(self) -> str:
        """Where a new conversation goes now: `loadBalancing`, with PC4's
        `conversation` and unset read as the default (CB1). What every
        request records as its strategy, so the record says what ran."""
        value = self._strategy()
        if value in (SPREAD, LEAST_BUSY, ROUND_ROBIN):
            return str(value)
        return DEFAULT_PLACEMENT

    def affinity_on(self) -> bool:
        """`conversationAffinity`: anything but an explicit off is on."""
        return self._affinity_on() is not False

    def pick(
        self,
        resolution: Resolution,
        *,
        needs: frozenset[str] = frozenset(),
        surface: str | None = None,
        affinity: str | None = None,
    ) -> TieredClient | None:
        """The client to send a request through, or None when nothing in
        the slot is eligible right now.

        Each tier's eligible backends are ordered by the balancer; the
        client walks the first tier, then the next, cascading on
        transport errors, 5xx and timeouts and failing hard on a 4xx.

        `needs` names the attachments the request carries (`image`,
        `audio`, `file`), and only a backend confirming every one of them
        is eligible -- in every tier, so a fallback cannot hand the audio
        to a model that cannot hear it.

        `surface`, when given, keeps each tier to backends serving it: a
        raw completion (P6) must never reach a model that only chats, since
        it would answer the prompt as a chat turn.

        `affinity` is the conversation's key (`affinity.key_for`), and under
        `conversation` the first tier sends it back to its replica. The
        outcome is the returned client's `affinity`.
        """
        tiers: list[list[DriverClient]] = []
        outcome: str | None = None
        picked: list[_Backend] = []
        for index, tier in enumerate(resolution.tiers):
            eligible = [
                b
                for b in tier.eligible()
                if takes(b.caps, needs) and (surface is None or surface in b.surfaces)
            ]
            # An empty tier stays in the list, so the response's `tier`
            # counts the slot's tiers rather than the eligible ones.
            ordered = (
                self._order(tier.target, eligible, affinity if index == 0 else None)
                if eligible
                else []
            )
            if index == 0:
                outcome = self.last_affinity if eligible else None
            picked.extend(ordered)
            tiers.append([b.client for b in ordered])
        if not any(tiers):
            return None
        client = TieredClient(name=resolution.model, tiers=tiers, hooks=self)
        client.affinity = outcome
        # Each candidate's model entry, for what its listing says it does not
        # honour. The doors read it for the backend the first ATTEMPT goes to
        # (`TieredClient.model_asked_first`), which the balancer's first pick is
        # not always: a circuit may be open, and a replica with room is moved up.
        client.entries = {b.client: b.model for b in picked}
        client.budget = self._budget_for(resolution, picked, affinity, outcome)
        client.waits = self.wait_or_move
        # Row 11: the one line every turn waits in, for its key and for room,
        # and what gates each candidate there: its runtime's slots, when the
        # agent reports them, and its shared pool, when it reports one.
        client.queue = fair_queue.of(self)
        client.seats = {
            b.client: fair_queue.Seat(
                candidate=b.client,
                runtime=b.runtime.key if b.runtime is not None else None,
                slots=b.runtime.parallel_slots if b.runtime is not None else None,
                pool=(key, pool)
                if (key := b.pool_key) is not None and (pool := b.context_pool)
                else None,
                model=b.public_id or (b.runtime.alias if b.runtime is not None else None),
                node=b.node,
            )
            for b in picked
        }
        if affinity is not None:
            seen = self._sizes.get(resolution.model, affinity)
            backends = {b.client: b for b in picked}
            first_target = resolution.tiers[0].target
            client.on_moved = lambda candidate: self._moved(
                first_target, affinity, backends.get(candidate)
            )
            client.conversation = Conversation(
                sizes=self._sizes,
                target=resolution.model,
                key=affinity,
                home=client.candidates[0] if outcome == HIT else None,
                previous_prompt=seen.prompt_tokens if seen is not None else None,
            )
        return client

    def _budget_for(
        self,
        resolution: Resolution,
        picked: list[_Backend],
        conversation: str | None,
        outcome: str | None,
    ) -> TurnBudget | None:
        """CB3: a budget when any backend this turn may reach shares a pool."""
        pools = {
            id(b.client): (key, pool)
            for b in picked
            if (key := b.pool_key) is not None and (pool := b.context_pool)
        }
        if not pools:
            return None
        # Row 11: the wait for room is the fair queue's, bounded by
        # `queueWaitSeconds`; the budget sizes the turn and holds its room.
        return TurnBudget(
            ledger=self._ledger,
            sizes=self._sizes,
            pools=pools,
            target=resolution.model,
            conversation=conversation,
            held=outcome == HIT,
        )

    def pick_moderation(self, resolution: Resolution) -> TieredClient | None:
        """`pick_embedding`'s single-model tier, for moderation (P6-2): a
        verdict is its model's categories and thresholds, so a slot's other
        targets are never reached; its replicas balance and fail over."""
        eligible = [b for b in resolution.first_model() if b.moderates]
        if not eligible:
            return None
        ordered = [b.client for b in self._order(resolution.model, eligible)]
        return TieredClient(name=resolution.model, tiers=[ordered], hooks=self)

    def pick_embedding(self, resolution: Resolution) -> TieredClient | None:
        """A client that can only ever reach ONE model.

        **This is where the no-cross-model rule is enforced**, and it is
        enforced structurally rather than by a check at the end: the
        returned client is handed a single tier containing only the
        eligible backends whose driver reports serving `resolution.model`
        AND reports an embeddings surface. There is no second tier for a
        cascade to walk into, so the rule cannot be lost later by
        someone editing the cascade logic.

        Replicas of one model still balance and fail over exactly as
        they do for chat -- those are interchangeable by definition. The
        one model is `Resolution.first_model`'s: a slot alias embeds with
        its first target.
        """
        eligible = [b for b in resolution.first_model() if b.embeds]
        if not eligible:
            return None
        ordered = [b.client for b in self._order(resolution.model, eligible)]
        return TieredClient(name=resolution.model, tiers=[ordered], hooks=self)

    def pick_rerank(self, resolution: Resolution) -> TieredClient | None:
        """`pick_embedding`'s single-model tier, for a result sorter (MR6).

        **One model: the slot's first.** Two sorters' scores are not on one
        scale (measured: Qwen3-Reranker answers probabilities,
        bge-reranker-v2-m3 logits from 8.19 to -11.04), so a caller sorting by
        them would mix scales behind a 200. The returned client holds a single
        tier of the slot's first model's replicas that report the rerank
        surface, which balance and fail over like any replicas; there is no
        second tier for a cascade to walk into. A first model that is down is
        down, not replaced by the slot's next target.
        """
        eligible = [b for b in resolution.first_model() if b.reranks]
        if not eligible:
            return None
        ordered = [b.client for b in self._order(resolution.model, eligible)]
        return TieredClient(name=resolution.model, tiers=[ordered], hooks=self)

    def pick_speech(self, resolution: Resolution) -> TieredClient | None:
        """`pick_embedding`'s single-model tier, for speech (P3a).

        **One model: the slot's first.** For a model requested by its own
        name that is the model; for a slot alias (`narrator -> [a, b]`) it
        is `a`. Its replicas balance and fail over, and the next tier is
        never reached, because it is a different voice (section 5, #4). A
        first model that is down is down, not replaced.

        **No format filter here.** The route has already refused a format
        that any of these backends cannot give (`speech_formats_for` is
        their intersection), and a second copy of that rule answered a
        503 "not ready" the one time it was the only copy (P3a sabotage).
        """
        eligible = [b for b in resolution.first_model() if b.speaks]
        if not eligible:
            return None
        ordered = [b.client for b in self._order(resolution.model, eligible)]
        return TieredClient(name=resolution.model, tiers=[ordered], hooks=self)

    def pick_transcription(
        self, resolution: Resolution, *, translate: bool = False
    ) -> TieredClient | None:
        """`pick`'s tiers, holding only backends that transcribe (P3b) --
        or, with `translate`, translate (P3-4).

        Tiers, as chat (§5, call #4): a fallback model's transcript is
        still a transcript, and its translation a translation. Every tier is
        filtered, so a fallback cannot hand the audio to a model that only
        chats, nor a translation to one that would answer in the language
        spoken.
        """
        tiers: list[list[DriverClient]] = []
        for tier in resolution.tiers:
            eligible = [
                b for b in tier.eligible() if (b.translates if translate else b.transcribes)
            ]
            tiers.append([b.client for b in self._order(tier.target, eligible)] if eligible else [])
        if not any(tiers):
            return None
        return TieredClient(name=resolution.model, tiers=tiers, hooks=self)

    def pick_image(self, resolution: Resolution, ask: ImageAsk) -> TieredClient | None:
        """`pick`'s tiers, holding only models that make images and whose
        listing takes this request (P4).

        Tiers, as chat (§5, call #4): a fallback model's image is still an
        image. Every tier is filtered by `rules_out`, so a fallback cannot be
        handed a mask it would ignore, a stream it cannot give (P4-3), or a
        setting its provider would drop with a 200.
        """
        tiers: list[list[DriverClient]] = []
        for tier in resolution.tiers:
            eligible = [
                b
                for b in tier.eligible()
                if b.makes_images and rules_out(b.image_caps, ask) is None
            ]
            tiers.append([b.client for b in self._order(tier.target, eligible)] if eligible else [])
        if not any(tiers):
            return None
        return TieredClient(name=resolution.model, tiers=tiers, hooks=self)

    @staticmethod
    def image_refusal(resolution: Resolution, ask: ImageAsk) -> tuple[str, str] | None:
        """`(field, message)` when no model in the slot that makes images
        takes this request, whatever is ready; None when one does.

        Read over every backend, not the eligible ones: a model asleep that
        would take the request is a 503 to retry, and a slot where nothing
        ever could is a 400 naming the setting (A2's rule, in the caller's
        words).
        """
        reasons: dict[str, tuple[str, str]] = {}
        for backend in resolution.backends():
            if not backend.makes_images:
                continue
            ruled = rules_out(backend.image_caps, ask)
            if ruled is None:
                return None
            reasons.setdefault(backend.public_id, ruled)
        if not reasons:
            return None
        fields = {f for f, _ in reasons.values()}
        said = "; ".join(f"{model} {why}" for model, (_, why) in sorted(reasons.items()))
        first = next(iter(reasons.values()))[0]
        if len(fields) == 1:
            if first == "stream":
                return first, (
                    f"stream: no model serving {resolution.model!r} streams partial images "
                    f"({said}). Ask without stream, or choose a model with "
                    "x_eugene_plexus.image_streaming. Nothing was sent."
                )
            return first, (
                f"{first}: no model serving {resolution.model!r} takes this request ({said}). "
                "Change or remove it, or choose a model whose listing takes it. "
                "Nothing was sent."
            )
        return first, (
            f"No model serving {resolution.model!r} takes this request ({said}). Nothing was sent."
        )

    def pick_video(self, resolution: Resolution, ask: video_doors.VideoAsk) -> TieredClient | None:
        """`pick`'s tiers for a video submit, holding only models that make
        videos and whose listing takes this request (P5). **Failover is at
        submit only** (section 5, #4): an accepted job is bound to its backend."""
        tiers: list[list[DriverClient]] = []
        for tier in resolution.tiers:
            eligible = [
                b
                for b in tier.eligible()
                if b.makes_videos and video_doors.rules_out(b.video_caps, ask) is None
            ]
            tiers.append([b.client for b in self._order(tier.target, eligible)] if eligible else [])
        if not any(tiers):
            return None
        return TieredClient(name=resolution.model, tiers=tiers, hooks=self)

    @staticmethod
    def video_refusal(resolution: Resolution, ask: video_doors.VideoAsk) -> tuple[str, str] | None:
        """`image_refusal`'s rule for videos: `(field, message)` when no model
        in the slot that makes videos takes this request, whatever is ready."""
        reasons: dict[str, tuple[str, str]] = {}
        for backend in resolution.backends():
            if not backend.makes_videos:
                continue
            ruled = video_doors.rules_out(backend.video_caps, ask)
            if ruled is None:
                return None
            reasons.setdefault(backend.public_id, ruled)
        if not reasons:
            return None
        said = "; ".join(f"{model} {why}" for model, (_, why) in sorted(reasons.items()))
        first = next(iter(reasons.values()))[0]
        return first, (
            f"{first}: no model serving {resolution.model!r} takes this request ({said}). "
            "Change or remove it, or choose a model whose listing takes it. Nothing was sent."
        )

    def driver_client(self, name: str, node: str | None) -> VideoJobs | None:
        """The one driver a video job belongs to, by `(node, name)`, or None
        when it is not reachable right now. A poll reaches that driver and no
        other: the job exists on its backend alone."""
        for backend in self._snapshot.reachable:
            if backend.name == name and backend.node == node:
                return cast(VideoJobs, backend.client)
        return None

    @staticmethod
    def speech_formats_for(resolution: Resolution) -> list[SpeechFormat]:
        """The formats every backend speaking this model -- the slot's first,
        as `pick_speech` chooses it -- can give, in the enum's order; empty
        when none says."""
        first = resolution.tiers[0].backends if resolution.tiers else []
        speakers = [b for b in first if b.speaks]
        sets = [
            {f.value for f in b.caps.speechFormats}
            for b in speakers
            if b.caps is not None and b.caps.speechFormats
        ]
        if not sets:
            return []
        common = set.intersection(*sets)
        return [f for f in SpeechFormat if f.value in common]

    @staticmethod
    def voices_for(resolution: Resolution) -> list[str] | None:
        """Every voice a backend speaking this model lists, or None when
        none lists any -- which is not "no voices" (P3-3)."""
        seen: dict[str, None] = {}
        listed = False
        for backend in resolution.tiers[0].backends if resolution.tiers else []:
            voices = backend.model.voices if backend.speaks and backend.model is not None else None
            if voices is not None:
                listed = True
                for voice in voices:
                    seen.setdefault(voice, None)
        return list(seen) if listed else None

    @staticmethod
    def voice_names_for(resolution: Resolution) -> dict[str, str] | None:
        """The name a provider gives each voice `voices_for` lists, where it
        gives one (ElevenLabs' ids say nothing); the first backend's name
        wins. None when no backend names any."""
        names: dict[str, str] = {}
        for backend in resolution.tiers[0].backends if resolution.tiers else []:
            model = backend.model if backend.speaks else None
            if model is None or model.voices is None:
                continue
            for voice in model.voices:
                name = (model.voiceNames or {}).get(voice)
                if name:
                    names.setdefault(voice, name)
        return names or None

    @staticmethod
    def checked_voices(resolution: Resolution) -> list[str] | None:
        """The voices a speech request to this model may name, when every
        backend that would speak it lists its own; None as soon as one
        leaves the voice to its provider (M10, 2026-10-08). The backends
        are `pick_speech`'s: the first model's, never another tier's."""
        lists = [
            b.model.voices if b.model is not None else None
            for b in resolution.first_model()
            if b.speaks
        ]
        if not lists or any(voices is None for voices in lists):
            return None
        return list(dict.fromkeys(v for voices in lists for v in voices or []))

    @staticmethod
    def deciders(resolution: Resolution) -> list[_Backend]:
        """The backends a decision may go to before the concurrency
        ceiling is applied -- what the route asks to tell *all busy*
        from *none ready*, so both answers read the same set."""
        return [b for b in resolution.first_model() if b.decides]

    def pick_decision(self, resolution: Resolution) -> TieredClient | None:
        """`pick_embedding`'s single-model tier, for typed decisions.

        The same structural rule for the same reason with the stakes
        raised: a decision quietly answered by a different model is a
        different decision, and a caller acting on it cannot tell.

        Plus the one constraint decisions add: a backend advertising
        `decision.maxConcurrent` is skipped while its in-flight count is
        at that ceiling. Kev's server holds one request at a time and
        cannot shed work, so admitting a second would not queue politely
        -- it would sit on a socket the backend will not read for the
        whole of someone else's decision, which is the over-admission a
        non-cancellable engine cannot absorb. All-at-capacity is a None
        the route reports as busy-retryable, never a queue.

        The one model is `Resolution.first_model`'s, so a slot alias
        decides with its first target.
        """
        eligible = self.deciders(resolution)
        if not eligible:
            return None
        free = [
            b
            for b in eligible
            if b.decision_max_concurrent is None or self.inflight(b.key) < b.decision_max_concurrent
        ]
        if not free:
            return None
        ordered = [b.client for b in self._order(resolution.model, free)]
        return TieredClient(name=resolution.model, tiers=[ordered], hooks=self)

    def candidates_considered(self, resolution: Resolution) -> list[CandidateRow]:
        """What the balancer saw for each candidate, in tier order.

        Deliberately does **not** call `_order`. That method rotates a
        per-target cursor, so asking it a second time in order to find
        out what it did would change what it does next — the observation
        would move the thing observed. Recording the *inputs* to the
        decision avoids that, and is what the contract promises for this
        reason as much as for the absence of a score.
        """
        rows: list[CandidateRow] = []
        for index, tier in enumerate(resolution.tiers, start=1):
            for backend in tier.backends:
                rows.append(
                    CandidateRow(
                        driver=backend.name,
                        tier=index,
                        eligible=backend.eligible,
                        reason=backend.ineligible_reason,
                        in_flight=self.inflight(backend.key),
                        slots=backend.parallel_slots,
                    )
                )
        return rows

    def backends_for(self, model: str) -> list[_Backend]:
        return self.resolve(model).backends()

    def context_length_for(
        self, model: str, driver: str | None, node: str | None = None
    ) -> int | None:
        """The window of the one backend that answered, not the smallest.

        `_smallest_context` is the right number for `GET /v1/models`,
        where a caller is choosing a model and a request may land on any
        replica. It is the wrong number once a request has landed: what
        explains a truncated answer is the window that actually applied.

        Absent when the backend does not expose one. A supervised
        runtime's reading wins over the driver's own, since the agent
        reads it back from the engine after it loads.
        """
        if driver is None:
            return None
        for backend in self._matching(model, driver, node):
            if backend.runtime is not None and backend.runtime.context_length:
                return backend.runtime.context_length
            caps = backend.caps
            if caps is not None and caps.maxContextTokens:
                return caps.maxContextTokens
            return None
        return None

    def _matching(self, model: str, driver: str, node: str | None) -> list[_Backend]:
        """Backends serving `model` under this driver name, the one on
        `node` first.

        Two machines running one model give two backends with one name,
        so a first-match scan answered about whichever sorted first.
        `node` is what the client that answered reported; absent, the
        old behaviour stands and the answer is the first match.
        """
        named = [b for b in self.resolve(model).backends() if b.name == driver]
        if node is None:
            return named
        return sorted(named, key=lambda b: b.node != node)

    def runtime_for(
        self, model: str, driver: str | None = None, node: str | None = None
    ) -> str | None:
        """Name of the engine runtime behind `driver` — or, without one,
        behind the only runtime serving `model`. Absent for a hosted or
        CLI backend, which has no runtime of ours."""
        candidates = (
            self.resolve(model).backends()
            if driver is None
            else self._matching(model, driver, node)
        )
        for backend in candidates:
            if backend.runtime is not None:
                return backend.runtime.name
        return None

    def agent_url_for(self, facts: _RuntimeFacts) -> str:
        """Which agent to talk to about this runtime: its node's, else
        the default."""
        agents = self._snapshot.agents
        if facts.node is not None and facts.node in agents:
            return agents[facts.node]
        return agents.get(None) or next(iter(agents.values()), self._agent_url)

    def runtimes(self) -> list[_RuntimeFacts]:
        return list(self._snapshot.runtimes.values())

    def machine_label(self, node: str | None) -> str:
        """What the console calls the machine `node` names (row 79): its label, else its
        name, else "this machine" on a single machine with no control root. Never an
        address."""
        if node is None:
            return self._node_labels.get(self._self_node or "", self._self_node or "this machine")
        return self._node_labels.get(node, node)

    def runtime_node(self, node: str | None) -> str | None:
        """Resolve this node's named/local spellings to the routing snapshot's key."""
        if self._is_own_node(node):
            return next((f.node for f in self.runtimes() if self._is_own_node(f.node)), node)
        return node

    def known_models(self) -> list[str]:
        """Every model a request could name: each served model id, plus
        each configured slot that resolves to anything, and each role the
        request's person's group routes (row 37)."""
        names = set(self._snapshot.by_model)
        routed = [f"role:{role}" for role in _person_routing()]
        for slot in dict.fromkeys([*self.configured_slots(), *routed]):
            if self.resolve(slot).has_backends():
                names.add(slot)
        return sorted(names)

    def is_empty(self) -> bool:
        return not self._snapshot.by_model

    def serves(self, model_id: str) -> bool:
        """Whether some driver serves `model_id` itself, rather than it being
        only a configured slot's alias for other models."""
        return model_id in self._snapshot.by_model

    # --- read models ------------------------------------------------------

    def as_model_list(self, allowed: Allowed = None, *, local_only: bool = False) -> list[Model]:
        """The OpenAI-compatible model list.

        Two drivers serving one model produce one entry: replicas are a
        routing detail, and a client should not have to know how many
        GPUs are behind a name. A model whose runtimes are all asleep is
        still listed — a client has to be able to name it to wake it —
        with `ready_backends: 0` and `on_demand` saying what a request
        will meet.
        """
        out: list[Model] = []
        for model_id in self.known_models():
            if not permits(allowed, model_id):
                continue
            resolution = self.resolve(model_id).restricted(allowed, local_only=local_only)
            if not resolution.has_backends():
                continue
            if not resolution.surfaces():
                # **Listed once a door serves it** (P1-4). An account's
                # speech, image and video models have no door here yet;
                # they appear under the ids they already have as P3-P5
                # add them, and meanwhile do not fill every client's
                # chat picker.
                continue
            backends = resolution.backends()
            providers = {b.info.provider for b in backends if b.info.provider}
            locality = _locality(backends)
            owner = (
                "local"
                if locality == ModelLocality.local
                else next(iter(providers))
                if len(providers) == 1
                else "mixed"
                if providers
                else "unknown"
            )
            eligible = resolution.eligible_backends()
            out.append(
                Model(
                    name=f"models/{model_id}",
                    supportedGenerationMethods=[
                        "generateContent",
                        "streamGenerateContent",
                        "countTokens",
                    ],
                    id=model_id,
                    object="model",
                    # OpenAI sends an organisation here; we send the
                    # provider, but only confirmed-local models say local.
                    owned_by=owner,
                    x_eugene_plexus=ModelRoutingInfo(
                        role=role_info(model_id),
                        **_adapter_listing(model_id, backends),
                        drivers=[b.name for b in backends],
                        backends=sorted({_backend_kind(b) for b in backends}),
                        surfaces=[Surface(value) for value in resolution.surfaces()],
                        context_length=_smallest_context(backends),
                        tool_calling=_all_carry_tools(backends),
                        # Said for a chat model only (C3): a search is a
                        # chat-turn thing, and `false` on an embedding or
                        # speech model would be noise in every picker.
                        web_search=_reaches_search(backends)
                        if "chat" in resolution.surfaces()
                        else None,
                        image_input=any(takes(b.caps, _IMAGE) for b in backends),
                        audio_input=any(takes(b.caps, _AUDIO) for b in backends),
                        fill_in_middle=any(takes(b.caps, _FILLS) for b in backends),
                        file_input=any(takes(b.caps, _FILE) for b in backends),
                        audio_output=any(takes(b.caps, _SPEAKS) for b in backends),
                        **_video_listing(backends),
                        **_image_listing(backends),
                        # Row 40: what the provider publishes, for the console.
                        provider_price=prices.listed(backends),
                        locality=locality,
                        voices=self.voices_for(resolution),
                        voice_names=self.voice_names_for(resolution),
                        speech_formats=self.speech_formats_for(resolution) or None,
                        tiers=[[b.name for b in t.backends] for t in resolution.tiers],
                        ready_backends=len(eligible),
                        on_demand=not eligible and bool(resolution.startable()),
                    ),
                )
            )
        return out

    def as_driver_health(self) -> list[DriverHealth]:
        """Per-driver snapshot for the admin surface, reachable first."""
        served: dict[Key, list[_Backend]] = {}
        for backends in self._snapshot.by_model.values():
            for backend in backends:
                served.setdefault(backend.key, []).append(backend)
        out: list[DriverHealth] = []
        for b in sorted(self._snapshot.reachable, key=lambda b: (b.name, b.node or "")):
            catalogue = b.info.catalogue
            models = served.get(b.key, [])
            out.append(
                DriverHealth(
                    name=b.name,
                    reachable=True,
                    url=b.url,  # type: ignore[arg-type]
                    backend=_backend_kind(b),
                    node=b.node,
                    modelId=models[0].public_id if catalogue is None and len(models) == 1 else None,
                    modelCount=len(models),
                    account=catalogue is not None,
                    catalogueRefreshedAt=catalogue.refreshedAt if catalogue else None,
                    catalogueError=catalogue.error if catalogue else None,
                    # Straight off the driver's /v1/info: which supervised
                    # runtime it follows. A reachable driver serving
                    # nothing, next to a `ready` runtime routed to by
                    # nobody, is the visible shape of a mis-wired install.
                    runtime=b.info.runtime,
                    version=b.info.version,
                    # A driver that answers but could not build its engine
                    # routes nothing; its own words say why (2026-10-10).
                    error=(
                        f"answers, but serves nothing: {b.info.degraded}"
                        if b.info.degraded
                        else None
                    ),
                )
            )
        out += [
            DriverHealth(
                name=u.name,
                reachable=False,
                url=u.url,  # type: ignore[arg-type]
                node=u.node,
                error=u.error,
            )
            for u in sorted(self._snapshot.unreachable, key=lambda u: u.name)
        ]
        return out

    def as_routing_view(self) -> RoutingTableView:
        """The table opened up: every slot, its tiers, and what each
        backend is doing right now."""
        slots: list[RoutingSlotView] = []
        for model_id in self.known_models():
            resolution = self.resolve(model_id)
            slots.append(
                RoutingSlotView(
                    model=model_id,
                    configured=resolution.configured,
                    tiers=[
                        RoutingTierView(
                            target=tier.target,
                            backends=[self._backend_view(b) for b in tier.backends],
                        )
                        for tier in resolution.tiers
                    ],
                )
            )
        return RoutingTableView(
            refreshed_at=self._snapshot.refreshed_at,
            load_balancing=self.placement(),
            slots=slots,
            unreachable_drivers=sorted(u.name for u in self._snapshot.unreachable),
            control_root=self._control_root_view(),
            search_accounts=[
                SearchAccountView(
                    name=a.name,
                    node=a.node,
                    provider=a.info.provider,
                    label=a.info.label,
                    # Absent is read as billed (tool-driver.yaml `ToolBilling`).
                    billing=SearchBilling(a.info.billing or "per_search"),
                    runs=a.runs("web_search"),
                    placed_by=PlacedBy(placed_by),
                )
                for a, placed_by in self._ordered_tools()
            ],
        )

    def control_root(self) -> ControlRootFacts:
        """Where the last refresh got its node list, and whether it
        answered -- for the no-models 404, which used to name two
        healthy places and never this."""
        return self._snapshot.control_root

    def derived_control_url(self) -> str | None:
        """Where the last refresh found the control root through this
        machine's agent, when `controlUrl` is unset -- what an unset value
        stands for right now (settings never lie, 2026-09-30)."""
        facts = self._snapshot.control_root
        if facts.source != "agent" or not facts.url:
            return None
        return str(facts.url).rstrip("/")

    def _control_root_view(self) -> ControlRootView:
        facts = self._snapshot.control_root
        return ControlRootView.model_validate(
            {
                "source": facts.source,
                "url": facts.url,
                "reachable": facts.reachable,
                "error": facts.error,
                "nodes": facts.nodes,
            }
        )

    def _backend_view(self, backend: _Backend) -> RoutingBackendView:
        facts = backend.runtime
        return RoutingBackendView(
            driver=backend.name,
            model=backend.model.id if backend.model is not None else None,
            url=backend.url,  # type: ignore[arg-type]
            eligible=backend.eligible,
            ineligible_reason=backend.ineligible_reason,
            in_flight=self.inflight(backend.key),
            parallel_slots=backend.parallel_slots,
            runtime=facts.name if facts else None,
            runtime_status=facts.status if facts else None,
            node=facts.node if facts else backend.node,
            stop_reason=facts.stop_reason if facts else None,
            idle_unload_seconds=facts.idle_unload_seconds if facts else None,
            start_on_demand=facts.start_on_demand if facts else None,
            idle_seconds=self.driver_idle_seconds(backend.key),
            engine_load=facts.engine_load if facts else None,
            prefill_tokens_per_second=(
                round(rate, 1) if facts and (rate := self.prefill.rate(facts.key)) else None
            ),
            prefill_samples=(self.prefill.samples(facts.key) or None) if facts else None,
        )


def _backend_kind(backend: _Backend) -> BackendKind:
    """Bridge inference-driver.yaml's BackendKind to gateway.yaml's.

    Same wire values, two generated classes — the price of "components
    share schemas, not code", and cheaper than the coupling a shared
    module would create. Crossing via `.value` keeps the boundary
    explicit instead of hiding it behind a cast.
    """
    return BackendKind(backend.info.backend.value)


def _reaches_search(backends: list[_Backend]) -> bool:
    """Whether a web search can reach this model (C3).

    The backends `server_tools.searchable` keeps: one whose model lists
    `webSearchOptions` searches itself, and one that calls tools can be
    offered the gateway's own search. **Any** of them is enough, because a
    searched request is routed only to those -- unlike `tools`, where the
    weakest backend decides.

    **A chat backend whose driver does not say whether it calls tools is taken
    to** (2026-10-12, `docs/design/tools-assumed.md`), so the gateway's own
    search is offered to a model nobody has measured, and a driver that reports
    no capabilities at all is not a no. Said first, ahead of the listing's own
    word, which is what is read for the rest: native search stays a model's own
    listing and nothing assumed.
    """
    if any(said_tools(b.model) is None and chats(b.model) for b in backends):
        return True
    for b in backends:
        caps = b.caps
        if caps is None:
            continue
        if "webSearchOptions" in set(caps.supportedSettings or []) or caps.toolCalling is True:
            return True
    return False


def _all_carry_tools(backends: list[_Backend]) -> bool:
    """Whether a request for this model may carry `tools`.

    True only when **every** backend serving it can, by the same
    reasoning `_smallest_context` follows: a request may land on any of
    them, so the honest answer is the weakest one. A model that is
    tool-capable on two replicas and not on a third is not tool-capable,
    because the third will refuse and which one answers is our choice,
    not the caller's.

    False for a model with no backends at all -- nothing serves it, so
    nothing about it can be promised.

    A backend whose driver does not say counts as one that can
    (`calls_tools`, 2026-10-12): only a driver's `toolCalling: false` takes a
    model out of this.
    """
    if not backends:
        return False
    return all(calls_tools(b.model) for b in backends)


def _smallest_context(backends: list[_Backend]) -> int | None:
    """Smallest context window among the backends serving one model.

    The honest number to report, since a request may land on any of
    them — promising the largest would mean a prompt that fits the
    advertised window can still be rejected.

    Each supervised runtime counts as one of those numbers. An
    `openai_compat_http` driver reports no capabilities at all (it can
    only see an HTTP endpoint), so without this the local-engine case —
    the one where we *do* know the answer, because the engine told the
    agent after it loaded — would report nothing.
    """
    lengths = [
        b.caps.maxContextTokens for b in backends if b.caps is not None and b.caps.maxContextTokens
    ]
    lengths += [
        b.runtime.context_length
        for b in backends
        if b.runtime is not None and b.runtime.context_length
    ]
    return min(lengths) if lengths else None


__all__ = [
    "LEAST_BUSY",
    "READY",
    "ROUND_ROBIN",
    "SPREAD",
    "STOPPED",
    "BackendKind",
    "Resolution",
    "RoutingTable",
]
