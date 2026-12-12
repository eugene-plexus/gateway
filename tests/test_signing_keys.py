"""The gateway's own signing keys hold exactly 32 bytes (gateway#22).

A key file that is empty, short, long or not hex is not a key. Before
gateway#22 the video handle key read whatever the file held: an empty file
gave the empty key, so anybody could sign a handle (and a handle names its
owner), and a non-hex file gave a 500 that named nothing. Row 78 fixed the
Gemini upload key the same way; both now read through one helper
(`_private_files.signing_key`), which replaces a bad key with a new one and
logs one line that names the file.
"""

from __future__ import annotations

import base64
import errno
import hashlib
import hmac
import json
from pathlib import Path

import pytest

from eugene_plexus_gateway import _private_files, gemini_files, video_doors
from eugene_plexus_gateway.settings import Settings

from .test_video_doors import Director, serve, submit

PAYLOAD = {"v": 1, "d": "a", "n": None, "m": "grok", "j": "gen-vid-a", "o": "install", "c": 1}

BAD_KEYS = [
    b"",
    b"\n",
    b"ab" * 8,
    b"ab" * 31 + b"a",
    b"zz" * 32,
    b"not hex at all",
    b"\xff\xfe",
    ("ab" * 33).encode(),
]


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _forged(key: bytes, payload: dict[str, object]) -> str:
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return f"video_{_b64(body)}.{_b64(hmac.new(key, body, hashlib.sha256).digest())}"


def _key_lines(caplog: pytest.LogCaptureFixture, path: Path) -> list[str]:
    return [r.getMessage() for r in caplog.records if path.name in r.getMessage()]


@pytest.mark.parametrize("stored", BAD_KEYS)
def test_a_video_key_that_is_not_32_bytes_of_hex_is_made_again(
    tmp_path: Path, stored: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "video-handles.key"
    old = video_doors.Handles(tmp_path / "other.key").issue(PAYLOAD)
    path.write_bytes(stored)
    with caplog.at_level("WARNING"):
        handles = video_doors.Handles(path)
        fresh = handles.issue(PAYLOAD)
        assert handles.read(fresh) == PAYLOAD
        assert handles.read(old) is None
    text = path.read_text(encoding="ascii").strip()
    assert len(text) == 64
    assert len(bytes.fromhex(text)) == 32
    assert len(_key_lines(caplog, path)) == 1, caplog.text


@pytest.mark.parametrize("key", [b"", b"\x01", b"\xab" * 8])
def test_a_handle_forged_with_the_short_key_in_the_file_is_refused(
    tmp_path: Path, key: bytes
) -> None:
    path = tmp_path / "video-handles.key"
    path.write_bytes(key.hex().encode("ascii") + b"\n")
    forged = _forged(key, PAYLOAD)
    assert video_doors.Handles(path).read(forged) is None


def test_a_good_video_key_is_kept_and_says_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "video-handles.key"
    handle = video_doors.Handles(path).issue(PAYLOAD)
    before = path.read_bytes()
    with caplog.at_level("WARNING"):
        assert video_doors.Handles(path).read(handle) == PAYLOAD
    assert path.read_bytes() == before
    assert not _key_lines(caplog, path)


def test_a_missing_video_key_is_made_without_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "deeper" / "video-handles.key"
    with caplog.at_level("WARNING"):
        handle = video_doors.Handles(path).issue(PAYLOAD)
    assert video_doors.Handles(path).read(handle) == PAYLOAD
    assert not _key_lines(caplog, path)


@pytest.mark.parametrize("stored", [b"", b"zz" * 32])
def test_the_gemini_upload_key_reads_through_the_same_check(tmp_path: Path, stored: bytes) -> None:
    path = tmp_path / "gemini-uploads.key"
    path.write_bytes(stored)
    addresses = gemini_files.UploadAddresses(path)
    token = addresses.issue("upload_" + "a" * 24, "key:k")
    assert addresses.read(token) == ("upload_" + "a" * 24, "key:k")
    assert len(bytes.fromhex(path.read_text(encoding="ascii").strip())) == 32


def test_a_handle_from_a_replaced_key_answers_start_again(settings: Settings) -> None:
    director = Director(name="a", model_id="grok")
    with serve(settings, director) as client:
        handle = submit(client).json()["id"]
    (settings.config_file.parent / "video-handles.key").write_text("not a key", encoding="ascii")
    with serve(settings, director) as restarted:
        answer = restarted.get(f"/v1/videos/{handle}")
    assert answer.status_code == 404, answer.text
    error = answer.json()["error"]
    assert error["param"] == "video_id"
    assert "start" in error["message"].lower(), error
    assert not director.polled


# --------------------------------------------------------------------------- #
# Review of gateway#22: a key that cannot be read now is not a bad key
# --------------------------------------------------------------------------- #


def _unreadable(monkeypatch: pytest.MonkeyPatch, path: Path, error: OSError) -> None:
    real = Path.read_bytes

    def read_bytes(self: Path) -> bytes:
        if self == path:
            raise error
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.EMFILE, "Too many open files"),
        PermissionError(errno.EACCES, "The process cannot access the file"),
    ],
)
def test_a_good_key_that_cannot_be_read_now_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: OSError
) -> None:
    """One failed read (EMFILE, a share-none open on Windows) must not replace a
    good key: every handle of a billed video would become unfetchable."""
    path = tmp_path / "video-handles.key"
    handle = video_doors.Handles(path).issue(PAYLOAD)
    before = path.read_bytes()
    _unreadable(monkeypatch, path, error)
    with pytest.raises(OSError):
        video_doors.Handles(path).read(handle)
    monkeypatch.undo()
    assert path.read_bytes() == before
    assert video_doors.Handles(path).read(handle) == PAYLOAD


def test_a_replacement_that_fails_does_not_say_it_made_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "video-handles.key"
    path.write_bytes(b"")

    def refused(*_: object, **__: object) -> None:
        raise PermissionError(errno.EACCES, "Access is denied")

    monkeypatch.setattr(_private_files, "write_private_text", refused)
    with caplog.at_level("WARNING"), pytest.raises(OSError):
        video_doors.Handles(path).issue(PAYLOAD)
    assert not any("made a new one" in r.getMessage() for r in caplog.records), caplog.text
    assert path.read_bytes() == b""


def test_a_video_key_that_cannot_be_read_is_a_503_naming_it_before_the_job_is_made(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The handle is the only record of a billed job, so the key is read before the
    backend is asked to make one; failing that, the answer names the file."""
    path = settings.config_file.parent / "video-handles.key"
    director = Director(name="a", model_id="grok")
    with serve(settings, director) as client:
        handle = submit(client).json()["id"]
    _unreadable(monkeypatch, path, OSError(errno.EMFILE, "Too many open files"))
    with serve(settings, director) as restarted:
        made = submit(restarted)
        polled = restarted.get(f"/v1/videos/{handle}")
    for answer in (made, polled):
        assert answer.status_code == 503, answer.text
        assert "video-handles.key" in answer.json()["error"]["message"]
    assert len(director.submitted) == 1
