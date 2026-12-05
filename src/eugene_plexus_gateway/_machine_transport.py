"""Between machines: machine table, pinned TLS transport, and plain-HTTP token guard.

Implements LT1, agent#38, and specs#137.

Shared by `platform/1.0.0/_http.py` and `agent/src/eugene_plexus_agent/_http.py`
so every security fix to machine routing, SPKI pinning, and plain-HTTP token
refusal propagates to every component including `agent` (TD-CALL-2).

Deliberately vendored into each component rather than imported from a shared
runtime package (see CLAUDE.md, "no shared `core` library").
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import logging
import os
import ssl
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpcore
import httpx

log = logging.getLogger(__name__)

_LOCK = threading.RLock()

MACHINE_PINS_ENV = "EUGENE_PLEXUS_MACHINE_PINS_FILE"
_TABLE_RECHECK_SECONDS = 1.0
_REFUSAL_LOG_SECONDS = 300.0


class MachineRefused(httpx.ConnectError):
    """Plain HTTP to another machine, refused: the install requires
    encryption and that machine has no key on record, or the request carries
    a token of this install to a host not known to speak plain HTTP only.
    Nothing was sent."""


class PinRefused(httpcore.ConnectError):
    """A machine presented a TLS key its pins do not list. Nothing was sent."""

    def __init__(self, machine: str, pin: str, name: str | None) -> None:
        who = name or machine
        super().__init__(
            f"{who}'s machine key doesn't match the one it registered "
            f"(it presented {pin} at {machine}). Nothing was sent to it."
        )
        self.machine = machine
        self.pin = pin


def spki_pin(der: bytes) -> str:
    """Base64url SHA-256 of a DER certificate's SubjectPublicKeyInfo."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    spki = (
        x509.load_der_x509_certificate(der)
        .public_key()
        .public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    )
    return base64.urlsafe_b64encode(hashlib.sha256(spki).digest()).rstrip(b"=").decode("ascii")


def _hostport(host: str, port: int) -> str:
    host = host.strip().strip("[]").lower()
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def _origin(url: httpx.URL) -> str:
    port = url.port or (443 if url.scheme == "https" else 80)
    return f"{url.scheme}://{_hostport(url.host, port)}"


@dataclass(frozen=True)
class MachineTable:
    """What this process may say to which machine, and how."""

    machines: dict[str, frozenset[str]] = field(default_factory=dict)
    routes: dict[str, str | None] = field(default_factory=dict)
    required: bool = False
    names: dict[str, str] = field(default_factory=dict)
    local: frozenset[str] = frozenset()
    """Origins that are this machine under a LAN address (its own agent),
    which a request may reach in plain HTTP whatever `required` says."""
    present: bool = True
    """False only for `NO_TABLE`: this process was given no table at all (no
    agent of a version with machine ports started it), so nothing is carried
    or refused. A table that names no machine yet is present, and empty."""
    invalid: frozenset[str] = frozenset()
    """Plain origins whose entry does not hold together: a TLS address this
    table pins no key for, or one two machines claim (agent#38 review). Not
    an older version: nothing is sent there, plain or encrypted."""

    @property
    def empty(self) -> bool:
        return not self.machines and not self.routes

    def speaks_plain(self, url: httpx.URL, listed_by: str | None = None) -> bool:
        """Whether the table says `url` is on a machine that runs a version
        with no machine port, so plain HTTP is the only way to reach it."""
        if self.routes.get(_origin(url), False) is None:
            return True
        if not listed_by:
            return False
        try:
            agent = httpx.URL(listed_by)
        except httpx.InvalidURL:
            return False
        return (
            agent.scheme == "http"
            and self.routes.get(_origin(agent), False) is None
            and _host(agent.host) == _host(url.host)
        )

    def names_machine(self, url: httpx.URL) -> bool:
        """Whether `url` is another machine's address in this table."""
        if url.scheme == "https":
            return self.pins(url) is not None
        origin = _origin(url)
        return origin in self.routes or origin in self.invalid

    def pins(self, url: httpx.URL) -> frozenset[str] | None:
        if url.scheme != "https":
            return None
        return self.machines.get(_hostport(url.host, url.port or 443))

    def carry(self, url: httpx.URL) -> httpx.URL | None:
        """The TLS address that carries a plain request for another machine,
        None to send it as it is. Raises `MachineRefused` when it must not go
        plain and cannot go encrypted."""
        if url.scheme != "http":
            return None
        origin = _origin(url)
        if origin in self.invalid:
            who = self.names.get(origin) or origin
            raise MachineRefused(
                f"This machine does not trust {who} at {origin}: its machine port has no "
                "key on record here, or two machines claim that address. Nothing was sent."
            )
        if origin not in self.routes:
            return None
        base = self.routes[origin]
        if base is None:
            if self.required and not _is_loopback(url.host):
                who = self.names.get(origin) or origin
                raise MachineRefused(
                    f"Encryption between machines is required and {who} has no machine key "
                    f"on record (it runs an older version; update it). Nothing was sent to "
                    f"{origin}."
                )
            return None
        return httpx.URL(base.rstrip("/") + url.raw_path.decode("ascii"))


EMPTY_TABLE = MachineTable()
NO_TABLE = MachineTable(present=False)

TableSource = Callable[[], MachineTable]


def parse_machine_table(document: Any) -> MachineTable:
    """A table from its JSON form. Entries that do not hold together are
    dropped: a route must name an `https` machine the table pins."""
    if not isinstance(document, dict):
        raise ValueError("a machine table is a JSON object")
    machines: dict[str, frozenset[str]] = {}
    for key, pins in (document.get("machines") or {}).items():
        if isinstance(key, str) and isinstance(pins, list):
            listed = frozenset(p for p in pins if isinstance(p, str) and p)
            if listed:
                parts = urlsplit("//" + key)
                if parts.hostname and parts.port:
                    machines[_hostport(parts.hostname, parts.port)] = listed
    routes: dict[str, str | None] = {}
    invalid: set[str] = set()
    for key, target in (document.get("routes") or {}).items():
        if not isinstance(key, str):
            continue
        try:
            origin = _origin(httpx.URL(key))
        except (httpx.InvalidURL, TypeError):
            continue
        if not origin.startswith("http://"):
            continue
        if target is None:
            routes[origin] = None
            continue
        parsed: httpx.URL | None = None
        if isinstance(target, str):
            try:
                parsed = httpx.URL(target)
            except httpx.InvalidURL:
                parsed = None
        if (
            parsed is not None
            and parsed.scheme == "https"
            and _hostport(parsed.host, parsed.port or 443) in machines
        ):
            routes[origin] = str(target).rstrip("/")
        else:
            invalid.add(origin)
    names = {
        str(k): str(v)
        for k, v in (document.get("names") or {}).items()
        if isinstance(k, str) and isinstance(v, str)
    }
    local: set[str] = set()
    for key in document.get("local") or []:
        try:
            local.add(_origin(httpx.URL(str(key))))
        except (httpx.InvalidURL, TypeError):
            continue
    return MachineTable(
        machines=machines,
        routes=routes,
        required=bool(document.get("required")),
        names=names,
        local=frozenset(local),
        invalid=frozenset(invalid),
    )


_TABLE_OVERRIDE: MachineTable | None = None
_TABLE_FILE: tuple[str, int, int] | None = None
_TABLE_FROM_FILE: MachineTable = EMPTY_TABLE
_TABLE_CHECKED = 0.0


def set_machine_table(table: MachineTable | None) -> None:
    """Install this process's table directly (the agent, which writes the
    file for its children; tests). None returns to the file."""
    global _TABLE_OVERRIDE
    _TABLE_OVERRIDE = table


def machine_table(*, recheck_seconds: float | None = None) -> MachineTable:
    """The table in effect: one installed in-process, else the file, re-read
    when it changes (checked at most once a second)."""
    global _TABLE_FILE, _TABLE_FROM_FILE, _TABLE_CHECKED
    if _TABLE_OVERRIDE is not None:
        return _TABLE_OVERRIDE
    path = os.environ.get(MACHINE_PINS_ENV)
    if not path:
        return NO_TABLE
    interval = _TABLE_RECHECK_SECONDS if recheck_seconds is None else recheck_seconds
    now = time.perf_counter()
    if _TABLE_FILE is not None and _TABLE_FILE[0] == path and now - _TABLE_CHECKED < interval:
        return _TABLE_FROM_FILE
    with _LOCK:
        _TABLE_CHECKED = now
        try:
            stat = os.stat(path)
        except FileNotFoundError:
            _TABLE_FILE, _TABLE_FROM_FILE = (path, 0, 0), EMPTY_TABLE
            return EMPTY_TABLE
        except OSError as exc:
            log.warning("could not read this machine's pins at %s: %s", path, exc)
            return _TABLE_FROM_FILE
        seen = (path, stat.st_mtime_ns, stat.st_size)
        if seen == _TABLE_FILE:
            return _TABLE_FROM_FILE
        try:
            with open(path, encoding="utf-8") as handle:
                table = parse_machine_table(json.load(handle))
        except (OSError, ValueError) as exc:
            log.warning(
                "this machine's pins at %s are unreadable, keeping the last: %s",
                path,
                exc,
            )
            return _TABLE_FROM_FILE
        _TABLE_FILE, _TABLE_FROM_FILE = seen, table
        return table


def machine_route(url: str) -> str | None:
    """The TLS address a plain URL to another machine is carried on, or None."""
    try:
        carried = machine_table().carry(httpx.URL(url))
    except (httpx.InvalidURL, MachineRefused):
        return None
    return str(carried) if carried is not None else None


def machine_named(url: str) -> bool:
    """Whether `url` is another machine of this install in this process's
    table: its agent's or the root's address, or a machine port it pins."""
    try:
        return machine_table().names_machine(httpx.URL(url))
    except httpx.InvalidURL:
        return False


def machine_pinned(url: str) -> bool:
    """Whether `url` is a machine port this process holds pins for."""
    try:
        return machine_table().pins(httpx.URL(url)) is not None
    except httpx.InvalidURL:
        return False


def machine_required() -> bool:
    return machine_table().required


def refused_pin(exc: BaseException) -> str | None:
    """The key a connection was refused for, when that is why it failed."""
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, PinRefused):
            return cause.pin
        cause = cause.__cause__ or cause.__context__
    return None


_REFUSALS_LOGGED: dict[tuple[str, str], float] = {}


def _check_pin(machine: str, ssl_object: Any, table: MachineTable) -> None:
    pins = table.machines.get(machine)
    der = ssl_object.getpeercert(True) if ssl_object is not None else None
    pin = spki_pin(der) if der else "none"
    if pins and pin in pins:
        return
    name = table.names.get(machine)
    now = time.perf_counter()
    if now - _REFUSALS_LOGGED.get((machine, pin), -_REFUSAL_LOG_SECONDS) >= _REFUSAL_LOG_SECONDS:
        if len(_REFUSALS_LOGGED) > 512:
            _REFUSALS_LOGGED.clear()
        _REFUSALS_LOGGED[(machine, pin)] = now
        log.warning(
            "SECURITY: %s presented a TLS key (%s) that is not the one it registered; "
            "refused, and nothing was sent to it",
            name or machine,
            pin,
        )
    raise PinRefused(machine, pin, name)


_MACHINE_CONTEXT: ssl.SSLContext | None = None


def _machine_context() -> ssl.SSLContext:
    """TLS to a machine port: no chain and no name, because the pin is the
    identity and addresses move with DHCP. No CA store is loaded."""
    global _MACHINE_CONTEXT
    if _MACHINE_CONTEXT is None:
        with _LOCK:
            if _MACHINE_CONTEXT is None:
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                context.minimum_version = ssl.TLSVersion.TLSv1_2
                context.check_hostname = False
                context.verify_mode = ssl.CERT_NONE
                _MACHINE_CONTEXT = context
    return _MACHINE_CONTEXT


class _PinnedStream(httpcore.AsyncNetworkStream):
    def __init__(
        self, inner: httpcore.AsyncNetworkStream, machine: str, table: TableSource
    ) -> None:
        self._inner, self._machine, self._table = inner, machine, table

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:  # noqa: ASYNC109
        return await self._inner.read(max_bytes, timeout)

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:  # noqa: ASYNC109
        await self._inner.write(buffer, timeout)

    async def aclose(self) -> None:
        await self._inner.aclose()

    async def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,  # noqa: ASYNC109 - httpcore's interface
    ) -> httpcore.AsyncNetworkStream:
        stream = await self._inner.start_tls(ssl_context, server_hostname, timeout)
        try:
            _check_pin(self._machine, stream.get_extra_info("ssl_object"), self._table())
        except BaseException:
            await stream.aclose()
            raise
        return _PinnedStream(stream, self._machine, self._table)

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)


class _PinnedBackend(httpcore.AsyncNetworkBackend):
    def __init__(self, table: TableSource) -> None:
        self._inner = httpcore.AnyIOBackend()
        self._table = table

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,  # noqa: ASYNC109 - httpcore's interface
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        stream = await self._inner.connect_tcp(host, port, timeout, local_address, socket_options)
        return _PinnedStream(stream, _hostport(host, port), self._table)

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,  # noqa: ASYNC109 - httpcore's interface
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:  # pragma: no cover - never a machine port
        raise httpcore.ConnectError("a machine port is not reached over a Unix socket")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class _SyncPinnedStream(httpcore.NetworkStream):
    def __init__(self, inner: httpcore.NetworkStream, machine: str, table: TableSource) -> None:
        self._inner, self._machine, self._table = inner, machine, table

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return self._inner.read(max_bytes, timeout)

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self._inner.write(buffer, timeout)

    def close(self) -> None:
        self._inner.close()

    def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.NetworkStream:
        stream = self._inner.start_tls(ssl_context, server_hostname, timeout)
        try:
            _check_pin(self._machine, stream.get_extra_info("ssl_object"), self._table())
        except BaseException:
            stream.close()
            raise
        return _SyncPinnedStream(stream, self._machine, self._table)

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)


class _SyncPinnedBackend(httpcore.NetworkBackend):
    def __init__(self, table: TableSource) -> None:
        self._inner = httpcore.SyncBackend()
        self._table = table

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.NetworkStream:
        stream = self._inner.connect_tcp(host, port, timeout, local_address, socket_options)
        return _SyncPinnedStream(stream, _hostport(host, port), self._table)

    def connect_unix_socket(
        self, path: str, timeout: float | None = None, socket_options: Any = None
    ) -> httpcore.NetworkStream:  # pragma: no cover - never a machine port
        raise httpcore.ConnectError("a machine port is not reached over a Unix socket")

    def sleep(self, seconds: float) -> None:
        self._inner.sleep(seconds)


def _pool_options(limits: httpx.Limits) -> dict[str, Any]:
    return {
        "ssl_context": _machine_context(),
        "max_connections": limits.max_connections,
        "max_keepalive_connections": limits.max_keepalive_connections,
        "keepalive_expiry": limits.keepalive_expiry,
    }


def _plain_refusal_message(
    url: httpx.URL, table: MachineTable, *, hop: bool, egress: bool = False
) -> str:
    """Honest refusal text naming the cause and what works (specs#137)."""
    origin = _origin(url)
    if table.required:
        return (
            "Encryption between machines is required, and this request would carry "
            f"an Eugene Plexus token to {url.host} in plain HTTP; it was not sent. "
            "Use https:// or a key that is not an Eugene token."
        )
    who = table.names.get(origin) or origin
    carries = "what a person sent" if hop else "an Eugene Plexus token"
    if hop or origin in table.names:
        return (
            f"Not sent to {who}: this machine does not know yet whether {url.host} takes "
            f"TLS, and the request carries {carries}, which never crosses to another "
            "machine in plain HTTP. The next try after the install's machine list names "
            "that machine goes over TLS."
        )
    if egress:
        return (
            f"Not sent to {origin}: {origin} is not in this install's machine list "
            f"(this machine does not know yet whether {url.host} takes TLS), and the "
            f"request carries {carries}, which never crosses in plain HTTP to an "
            "outside host. Use https:// or a key that is not an Eugene token."
        )
    return (
        f"Not sent to {origin}: {origin} is not in this install's machine list "
        f"(this machine does not know yet whether {url.host} takes TLS), and the "
        f"request carries {carries}, which never crosses in plain HTTP to an "
        "unlisted host. If it is another machine of this install, the next try "
        "after the machine list names it goes over TLS; if it is an outside "
        "service (such as another Eugene gateway), use https:// or a key that "
        "is not an Eugene token."
    )


def _route(
    request: httpx.Request,
    table: MachineTable,
    *,
    hop: bool = False,
    listed_by: str | None = None,
    egress: bool = False,
) -> MachineTable:
    """Carry a plain request for another machine to its TLS address, in place,
    or refuse it with nothing sent (`MachineRefused`).

    **A token of this install never crosses to another host in plain HTTP**
    unless the table says that machine speaks nothing else (its route is null:
    it runs a version with no machine port) and the install allows that
    (`automatic` or `off`). Applies to dotted names on egress clients too
    (specs#137), not only bare names and IPs on internal clients.
    """
    if not table.present:
        return table
    if not egress:
        try:
            carried = table.carry(request.url)
        except MachineRefused as exc:
            exc.request = request
            raise
        if carried is not None:
            request.url = carried
            request.headers["Host"] = carried.netloc.decode("ascii")
            return table
    url = request.url
    if url.scheme != "http" or _is_loopback(url.host) or _origin(url) in table.local:
        return table
    if not table.required and table.speaks_plain(url, listed_by):
        return table
    if not hop and not _eugene_token(request.headers):
        return table
    origin = _origin(url)
    why = _plain_refusal_message(url, table, hop=hop, egress=egress)
    _log_held_back(origin, why)
    raise MachineRefused(why, request=request)


_HELD_BACK_LOGGED: dict[str, float] = {}


def _log_held_back(origin: str, why: str) -> None:
    """Say it once in a while per address, not on every refresh."""
    now = time.perf_counter()
    if now - _HELD_BACK_LOGGED.get(origin, -_REFUSAL_LOG_SECONDS) >= _REFUSAL_LOG_SECONDS:
        if len(_HELD_BACK_LOGGED) > 512:
            _HELD_BACK_LOGGED.clear()
        _HELD_BACK_LOGGED[origin] = now
        log.info("held back a request to %s: %s", origin, why)


def _host(host: str) -> str:
    return host.strip().strip("[]").lower()


def _is_loopback(host: str) -> bool:
    host = host.strip("[]").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _eugene_token(headers: httpx.Headers) -> bool:
    """Whether a request carries one of this install's own tokens: a JWS whose
    header says `typ: ep-...` (sessions, service, client and administration
    tokens all do), as a bearer or an `x-api-key`."""
    values = [headers.get("authorization", ""), headers.get("x-api-key", "")]
    for value in values:
        token = value.split(" ", 1)[-1].strip()
        head = token.split(".", 1)[0]
        if not head.startswith("eyJ"):
            continue
        try:
            padded = head + "=" * (-len(head) % 4)
            typ = json.loads(base64.urlsafe_b64decode(padded)).get("typ", "")
        except (ValueError, TypeError, AttributeError):
            continue
        if isinstance(typ, str) and typ.lower().startswith("ep-"):
            return True
    return False


class MachineTransport(httpx.AsyncBaseTransport):
    """An internal client's transport: plain as before, or pinned TLS to a
    machine port."""

    def __init__(
        self,
        *,
        verify: Any,
        limits: httpx.Limits,
        table: TableSource | None = None,
        hop: bool = False,
        listed_by: str | None = None,
        **options: Any,
    ) -> None:
        self._plain = httpx.AsyncHTTPTransport(
            verify=verify, limits=limits, trust_env=False, **options
        )
        self._limits = limits
        self._table: TableSource = table or machine_table
        self._pinned: httpx.AsyncHTTPTransport | None = None
        self.hop, self.listed_by = hop, listed_by

    @property
    def _pool(self) -> httpcore.AsyncConnectionPool:
        return self._plain._pool

    def _pinned_transport(self) -> httpx.AsyncHTTPTransport:
        if self._pinned is None:
            transport = httpx.AsyncHTTPTransport(verify=_machine_context(), trust_env=False)
            transport._pool = httpcore.AsyncConnectionPool(
                **_pool_options(self._limits),
                network_backend=_PinnedBackend(self._table),
            )
            self._pinned = transport
        return self._pinned

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        table = _route(request, self._table(), hop=self.hop, listed_by=self.listed_by)
        if table.pins(request.url) is not None:
            return await self._pinned_transport().handle_async_request(request)
        return await self._plain.handle_async_request(request)

    async def aclose(self) -> None:
        await self._plain.aclose()
        if self._pinned is not None:
            await self._pinned.aclose()


class SyncMachineTransport(httpx.BaseTransport):
    """`MachineTransport`, for the synchronous clients."""

    def __init__(
        self,
        *,
        verify: Any,
        limits: httpx.Limits,
        table: TableSource | None = None,
        hop: bool = False,
        listed_by: str | None = None,
        **options: Any,
    ) -> None:
        self._plain = httpx.HTTPTransport(verify=verify, limits=limits, trust_env=False, **options)
        self._limits = limits
        self._table: TableSource = table or machine_table
        self._pinned: httpx.HTTPTransport | None = None
        self.hop, self.listed_by = hop, listed_by

    @property
    def _pool(self) -> httpcore.ConnectionPool:
        return self._plain._pool

    def _pinned_transport(self) -> httpx.HTTPTransport:
        if self._pinned is None:
            transport = httpx.HTTPTransport(verify=_machine_context(), trust_env=False)
            transport._pool = httpcore.ConnectionPool(
                **_pool_options(self._limits),
                network_backend=_SyncPinnedBackend(self._table),
            )
            self._pinned = transport
        return self._pinned

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        table = _route(request, self._table(), hop=self.hop, listed_by=self.listed_by)
        if table.pins(request.url) is not None:
            return self._pinned_transport().handle_request(request)
        return self._plain.handle_request(request)

    def close(self) -> None:
        self._plain.close()
        if self._pinned is not None:
            self._pinned.close()


class EgressTokenGuardTransport(httpx.AsyncBaseTransport):
    """Wraps an egress transport so an Eugene token never crosses to a dotted
    or external host in plain HTTP (specs#137)."""

    def __init__(
        self,
        *,
        verify: Any,
        limits: httpx.Limits,
        table: TableSource | None = None,
        **options: Any,
    ) -> None:
        self._inner = httpx.AsyncHTTPTransport(
            verify=verify, limits=limits, trust_env=True, **options
        )
        self._table: TableSource = table or machine_table

    @property
    def _pool(self) -> httpcore.AsyncConnectionPool:
        return self._inner._pool

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        _route(request, self._table(), egress=True)
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


class SyncEgressTokenGuardTransport(httpx.BaseTransport):
    """`EgressTokenGuardTransport`, for synchronous egress clients."""

    def __init__(
        self,
        *,
        verify: Any,
        limits: httpx.Limits,
        table: TableSource | None = None,
        **options: Any,
    ) -> None:
        self._inner = httpx.HTTPTransport(verify=verify, limits=limits, trust_env=True, **options)
        self._table: TableSource = table or machine_table

    @property
    def _pool(self) -> httpcore.ConnectionPool:
        return self._inner._pool

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        _route(request, self._table(), egress=True)
        return self._inner.handle_request(request)

    def close(self) -> None:
        self._inner.close()


def _machine_options(kwargs: dict[str, Any]) -> tuple[bool, str | None]:
    """Take `machine_hop` and `machine_listed_by` out of a client's
    arguments (httpx knows neither)."""
    return bool(kwargs.pop("machine_hop", False)), kwargs.pop("machine_listed_by", None)


def _machine_transport(
    kwargs: dict[str, Any], *, sync: bool = False, table: TableSource | None = None
) -> None:
    """Give an internal client the machine transport, unless the caller
    brought a transport of its own (a test's mock, a Unix socket)."""
    hop, listed_by = _machine_options(kwargs)
    if kwargs.get("transport") is not None or kwargs.get("mounts") or kwargs.get("proxy"):
        return
    kwargs.pop("transport", None)
    options = {k: kwargs[k] for k in ("cert", "http1", "http2") if k in kwargs}
    cls = SyncMachineTransport if sync else MachineTransport
    limits = kwargs.get("limits") or httpx.Limits(max_connections=100, max_keepalive_connections=20)
    kwargs["transport"] = cls(
        verify=kwargs["verify"],
        limits=limits,
        table=table,
        hop=hop,
        listed_by=listed_by,
        **options,
    )


def _egress_token_guard(
    kwargs: dict[str, Any], *, sync: bool = False, table: TableSource | None = None
) -> None:
    """Guard an egress client against sending an Eugene token in plain HTTP
    (specs#137) via an httpx request event hook, preserving `trust_env=True`
    proxy mounts (`HTTPS_PROXY` / `HTTP_PROXY`)."""
    source = table or machine_table
    if sync:

        def _sync_guard(request: httpx.Request) -> None:
            _route(request, source(), egress=True)

        hook: Any = _sync_guard
    else:

        async def _async_guard(request: httpx.Request) -> None:
            _route(request, source(), egress=True)

        hook = _async_guard

    hooks = dict(kwargs.get("event_hooks") or {})
    request_hooks = list(hooks.get("request") or [])
    request_hooks.insert(0, hook)
    hooks["request"] = request_hooks
    kwargs["event_hooks"] = hooks


__all__ = [
    "EMPTY_TABLE",
    "MACHINE_PINS_ENV",
    "NO_TABLE",
    "EgressTokenGuardTransport",
    "MachineRefused",
    "MachineTable",
    "MachineTransport",
    "PinRefused",
    "SyncEgressTokenGuardTransport",
    "SyncMachineTransport",
    "TableSource",
    "_egress_token_guard",
    "_eugene_token",
    "_is_loopback",
    "_machine_options",
    "_machine_transport",
    "_origin",
    "_route",
    "machine_named",
    "machine_pinned",
    "machine_required",
    "machine_route",
    "machine_table",
    "parse_machine_table",
    "refused_pin",
    "set_machine_table",
    "spki_pin",
]
