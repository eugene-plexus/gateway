"""Files only this account can read, written so a crash leaves the old one.

**The gateway's config file declares no `sensitive` field today, and is
written this way anyway.** It holds the whole routing shape of the
install -- every driver's URL, the control root's address, which origins
may call the front door -- in the directory beside the client-key
policy cache, which `client_keys.py` already writes `0600`. A field that
gains a credential later (a driver URL with a password in it is already
legal) should not also have to remember to change how the file is
written. Until 2026-09-22 it was `open("w")`: the umask's `0644` on a
stock Linux, and truncate-then-write, so a kill between the two left an
empty config and a gateway that booted routing nothing.

So both halves are the point:

  * **Private from the first byte.** `os.open(..., 0o600)` sets the mode
    at creation. Creating the file and `chmod`-ing it afterwards leaves a
    window in which another account can open it, and an open descriptor
    outlives the `chmod`.
  * **Replaced, not rewritten.** A temp file beside the target, flushed
    and fsync'd, then `os.replace`. The temp is created `O_EXCL`, so a
    name somebody placed there in advance is refused rather than
    written through.

A **symlinked** target is written through: the real path is resolved
first and the temp lives beside *it*, so an operator who linked the file
somewhere keeps the link. `os.replace` on the link itself would swap the
link for a regular file.

On Windows the mode argument sets only the read-only bit; access there
is the ACL inherited from the directory, which for a per-user install is
the user's own profile. The code is the same on both, which is what lets
a test on this box assert the mode was *asked for*.

Deliberately duplicated in each component rather than shared: components
share schemas, not code (see CLAUDE.md, "no shared `core` library").
"""

from __future__ import annotations

import contextlib
import logging
import os
import secrets
import uuid
from pathlib import Path

__all__ = ["KEY_BYTES", "PRIVATE_MODE", "signing_key", "write_private_text"]

log = logging.getLogger(__name__)

KEY_BYTES = 32
"""A signing key's length: 32 bytes, written as 64 hex digits."""

PRIVATE_MODE = 0o600
"""Owner read and write, nobody else anything."""

# Without it a Windows descriptor is in the C runtime's text mode and
# every "\n" we write becomes "\r\n". Zero, and so a no-op, elsewhere.
_O_BINARY = getattr(os, "O_BINARY", 0)


def write_private_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Replace `path` with `text`, readable by this account only.

    Raises what the filesystem raises, after removing the temp file, so
    no `.tmp` is left beside the target to be mistaken for something.
    """
    target = Path(os.path.realpath(path))
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    data = text.encode(encoding)
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY, PRIVATE_MODE)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def _stored_key(path: Path) -> bytes | None:
    """The key in `path`: exactly `KEY_BYTES` bytes, written as hex digits; None when
    there is no file or what it holds is not such a key.

    Any other failure to read it (too many open files, a share-none open on Windows,
    a permission) raises: a good key that cannot be read now is still the key, and
    replacing it would orphan everything signed with it (review of gateway#22).
    """
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        text = data.decode("ascii").strip()
        key = bytes.fromhex(text)
    except ValueError:
        return None
    return key if len(key) == KEY_BYTES and len(text) == 2 * KEY_BYTES else None


def signing_key(path: Path, *, lost: str) -> bytes:
    """The HMAC key a private file beside the config holds, made on first use.

    A file that does not hold exactly 32 bytes as 64 hex digits (empty,
    short, long, not hex, not text) is not a key: an empty key would let
    anybody sign (gateway#22). Such a file is replaced with a new key, and
    one warning names the file and says what `lost` (what was signed under
    the old key must be started again), once the new key is written. Raises
    `OSError` when the file cannot be read, or the new key cannot be written.
    """
    key = _stored_key(path)
    if key is not None:
        return key
    replacing = path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_private_text(path, secrets.token_hex(KEY_BYTES) + "\n", encoding="ascii")
    key = _stored_key(path)
    if key is None:
        raise OSError(f"{path.name} could not be written as a key")
    if replacing:
        log.warning("%s did not hold a 32-byte key; made a new one. %s", path.name, lost)
    return key
