"""Row 67a-3: a request's LoRAs, found in the Library before anything is sent.

`x_eugene_plexus.image.loras[].file` is a Library path or a Library item id.
Each must be an item the Library lists with `kind: lora`; the driver is then
handed the item's path as the Library spells it, which it opens through the
node's own spelling of the folder (and refuses outside every folder). A
person never names a file the Library does not list.
"""

from __future__ import annotations

from typing import Any, Protocol

import httpx

from ._generated.driver_models import LoraStackEntry
from ._generated.models import LocalImageSettings
from .chat_contract import Refusal


class LibraryLookup(Protocol):
    async def library_model(self, ref: str) -> dict[str, Any] | None: ...


class LibraryUnavailable(Exception):
    """The Library could not be asked; the message names what failed."""


async def resolve_loras(
    library: LibraryLookup | None, local: LocalImageSettings | None
) -> list[LoraStackEntry]:
    """The request's LoRAs as Library paths, in order, each with its weight.
    A file the Library does not list as a LoRA is a `Refusal` naming it."""
    if local is None or not local.loras:
        return []
    if library is None:
        raise LibraryUnavailable(
            "The gateway has no way to ask the Library (it is starting, or in safe mode), so "
            "the LoRAs in x_eugene_plexus.image.loras cannot be checked. Nothing was sent."
        )
    out: list[LoraStackEntry] = []
    for index, entry in enumerate(local.loras):
        field = f"x_eugene_plexus.image.loras[{index}].file"
        try:
            item = await library.library_model(entry.file)
        except (httpx.HTTPError, ValueError) as exc:
            raise LibraryUnavailable(
                f"The Library did not answer ({type(exc).__name__}: {exc}), so the LoRA "
                f"{entry.file!r} cannot be checked. Nothing was sent."
            ) from exc
        if item is None:
            raise Refusal(field, f"names no Library item ({entry.file!r})")
        kind = item.get("kind")
        path = item.get("path")
        if kind != "lora":
            raise Refusal(field, f"is a Library {kind or 'model'}, not a LoRA ({entry.file!r})")
        if not isinstance(path, str) or not path:
            raise Refusal(field, "is a Library LoRA with no path")
        weight = 1.0 if entry.weight is None else float(entry.weight)
        out.append(LoraStackEntry(path=path, weight=weight))
    return out
