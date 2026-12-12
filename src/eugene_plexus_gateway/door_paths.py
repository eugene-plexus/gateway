"""Which front door a request path is, when a door has a path parameter.

Every door until P5 was one fixed path, and the admission, CORS and
body-limit lists were plain sets of them. `/v1/videos/{video_id}` is the
first door whose path carries a value, so the lists hold the route's template
(which is also what the route-reading test compares) and a request path is
matched against it here, once, for every list.

**A template is matched exactly as the router matches it** (gateway#24): it is
compiled by Starlette's own `compile_path` and matched with `.match`, as
`Route.matches` does. Two hand-written matchers before this one were each
stricter than the router somewhere, and every gap was a path the router served
that a limit or the admission list did not see:

* `/v1/models/{model:path}` (P6): a value may hold slashes, be empty, or end
  in one, because `{name:path}` is `.*`.
* `%0A` (gateway#24): uvicorn decodes it, and `$` matches before a trailing
  newline, so the router serves `/v1/chat/completions\\n` as
  `/v1/chat/completions`. An exact look-up missed it, so a 17 MiB body went
  past the 16 MiB limit and was read whole.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import lru_cache

from starlette.routing import compile_path

#: The methods whose requests may carry a body here: the credential is checked before
#: the body is read for these (`credential_first`), and only these are bounded.
BODY_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


@lru_cache(maxsize=512)
def _compiled(template: str) -> re.Pattern[str]:
    regex, _, _ = compile_path(template)
    return regex


def matches(path: str, doors: Iterable[str]) -> bool:
    """Whether the router would serve `path` as one of `doors` (route templates)."""
    if path in doors:
        return True
    return any(_compiled(door).match(path) is not None for door in doors)


def template_of(path: str, doors: Iterable[str]) -> str | None:
    """The first of `doors` the router would serve `path` as, or None."""
    for door in doors:
        if door == path or _compiled(door).match(path) is not None:
            return door
    return None
