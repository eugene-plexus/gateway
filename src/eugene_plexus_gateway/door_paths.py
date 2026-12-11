"""Which front door a request path is, when a door has a path parameter.

Every door until P5 was one fixed path, and the admission, CORS and
body-limit lists were plain sets of them. `/v1/videos/{video_id}` is the
first door whose path carries a value, so the lists hold the route's template
(which is also what the route-reading test compares) and a request path is
matched against it here, once, for every list.

`/v1/models/{model:path}` (P6) is the first whose value may itself hold
slashes (an account's `openrouter/anthropic/claude-opus-5.5`): a last
segment `{name:path}` stands for the rest of the path, whatever it is, as the router
reads it: one segment or more, an empty one, a trailing or a doubled slash.
"""

from __future__ import annotations

import re
from collections.abc import Iterable


def _segment(template: str, part: str) -> bool:
    return (template.startswith("{") and template.endswith("}") and bool(part)) or template == part


def matches(path: str, doors: Iterable[str]) -> bool:
    """Whether `path` is one of `doors`: a template segment (`{video_id}`)
    stands for exactly one non-empty segment, and a last `{name:path}` for
    whatever follows its head, as Starlette reads it."""
    if path in doors:
        return True
    parts = path.split("/")
    for door in doors:
        if "{" not in door:
            continue
        if ":path}:" in door:
            pattern = re.sub(r"\\\{[^{}]+\\\}", ".*", re.escape(door))
            if re.fullmatch(pattern, path):
                return True
            continue
        template = door.split("/")
        if template[-1].endswith(":path}"):
            # As Starlette matches it: `{name:path}` is `.*`, so what follows the head may be
            # empty, hold a trailing slash, or a doubled one. A matcher stricter than the
            # router left such a path outside every limit and admission list that named it.
            head = template[:-1]
            if len(parts) > len(head) and all(
                _segment(t, p) for t, p in zip(head, parts, strict=False)
            ):
                return True
            continue
        if len(template) == len(parts) and all(
            _segment(t, p) for t, p in zip(template, parts, strict=True)
        ):
            return True
    return False
