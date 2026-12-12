"""The shared body limit, matched as the router matches a path (gateway#24).

`body_limit.InferenceBodyLimit` is vendored from specs (`VENDORED.json`) and
looks a path up exactly. The router also serves `/v1/chat/completions%0A`
(decoded to a trailing newline, which `$` matches before) as
`/v1/chat/completions`, so a 17 MiB body sent there was read whole, past the
16 MiB limit. This subclass finds the template the router would serve a path
as (`door_paths.template_of`) and asks the vendored class about that, and
refuses in that template's words.
"""

from __future__ import annotations

from starlette.types import Receive, Scope, Send

from . import door_paths
from .body_limit import InferenceBodyLimit
from .door_paths import BODY_METHODS


class DoorBodyLimit(InferenceBodyLimit):
    """`InferenceBodyLimit` over every spelling the router serves as one of its paths, for
    the methods that take a body only.

    The credential is checked first only for those methods (`FrontDoorFirst`), so a limit
    that read a body on any method read a GET's or a custom method's whole, unchecked: 16
    MiB before a 405 on `/v1/chat/completions`, 36 MiB before a 401 on `GET /v1/videos`.
    A method that takes no body is passed on unread, as `FilesBodyLimit` always did.
    """

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"].upper() not in BODY_METHODS:
            await self.app(scope, receive, send)
            return
        await super().__call__(scope, receive, send)

    def _template(self, path: str | None) -> str | None:
        if path is None or path in self.paths or path in self.limits:
            return path
        # Only the plain paths the vendored look-up already serves: a templated entry
        # (Gemini's `{model:path}` doors) is `GeminiBodyLimit`'s, in Google's words.
        plain = [p for p in (*self.paths, *self.limits) if "{" not in p]
        return door_paths.template_of(path, plain) or path

    def _limit_for(self, path: str | None) -> int | None:
        return super()._limit_for(self._template(path))

    async def _refuse(self, scope: Scope, receive: Receive, send: Send, limit: int) -> None:
        canonical = {**scope, "path": self._template(scope.get("path"))}
        await super()._refuse(canonical, receive, send, limit)
