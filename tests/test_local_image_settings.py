"""Row 67a-3: `x_eugene_plexus.image` on the images doors.

A local image engine (stable-diffusion.cpp) takes a negative prompt, steps,
guidance, a seed, the sampler and scheduler, and LoRAs for one request. The
extension routes only to a model whose listing carries `image_local`; a
LoRA must be a Library item of kind `lora`, looked up here before anything
is sent; a stream that asks for progress carries `x_eugene_plexus.progress`
events. A top-level `seed` stays refused, for every backend.
"""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx
import pytest

from eugene_plexus_gateway._generated.driver_models import (
    GeneratedImage,
    ImageCapabilities,
    ImagePartial,
    ImageProgress,
    ImageRequest,
    LocalImageCapabilities,
    LocalImageDefaults,
)
from eugene_plexus_gateway.settings import Settings

from .test_image_doors import FLUX, PNG, Painter, _events, _refused, generate, serve

LOCAL = ImageCapabilities(
    streaming=True,
    maxImages=8,
    minReferences=0,
    maxReferences=1,
    mask=True,
    qualities=[],
    backgrounds=[],
    outputFormats=["png", "jpeg", "webp"],
    sizeMultiple=8,
    local=LocalImageCapabilities(
        defaults=LocalImageDefaults(steps=4, cfg=1.0, sampler="euler_a", scheduler="discrete"),
        samplers=["euler", "euler_a"],
        schedulers=["discrete", "karras"],
        loras=True,
        progress=True,
        maxWidth=4096,
        maxHeight=4096,
    ),
)

INK = {"id": "0123456789abcdef", "kind": "lora", "path": "/srv/models/loras/ink.safetensors"}
FLUX_FILE = {"id": "fedcba9876543210", "kind": "model", "path": "/srv/models/flux.gguf"}


class FakeLibrary:
    """The Library, as the gateway reads it through the agent."""

    def __init__(self, *items: dict[str, Any], down: bool = False) -> None:
        self.items = items
        self.down = down
        self.asked: list[str] = []

    async def library_model(self, ref: str) -> dict[str, Any] | None:
        self.asked.append(ref)
        if self.down:
            raise httpx.ConnectError("connection refused")
        for item in self.items:
            if ref in (item["id"], item["path"]):
                return item
        return None


class Sketcher(Painter):
    """A local image engine whose stream reports progress."""

    async def image_stream(self, request: ImageRequest):  # type: ignore[no-untyped-def]
        self.asked.append(request)
        yield ImageProgress(stage="sampling", step=1, steps=4, unit="steps", samplingPass=1)
        partial = GeneratedImage(data=base64.b64encode(PNG).decode(), mediaType="image/png")
        yield ImagePartial(image=partial, index=0)
        yield self._result()


def _serve(settings: Settings, *drivers: Any, library: FakeLibrary | None = None) -> Any:
    client = serve(settings, *drivers)
    client.app.state.profile_defaults = library or FakeLibrary(INK, FLUX_FILE)  # type: ignore[attr-defined]
    return client


def test_a_local_model_lists_what_it_takes(settings: Settings) -> None:
    with _serve(settings, Sketcher(name="sd", model_id="sd-turbo", caps=LOCAL)) as client:
        [model] = client.get("/v1/models").json()["data"]
    local = model["x_eugene_plexus"]["image_local"]
    assert local["samplers"] == ["euler", "euler_a"]
    known = {k: v for k, v in local["defaults"].items() if v is not None}
    assert known == {"steps": 4, "cfg": 1.0, "sampler": "euler_a", "scheduler": "discrete"}
    assert local["loras"] is True and local["progress"] is True
    assert local["max_width"] == 4096


def test_settings_reach_the_driver_with_library_loras_as_paths(settings: Settings) -> None:
    sd = Sketcher(name="sd", model_id="sd-turbo", caps=LOCAL)
    library = FakeLibrary(INK, FLUX_FILE)
    with _serve(settings, sd, library=library) as client:
        response = generate(
            client,
            "sd-turbo",
            x_eugene_plexus={
                "image": {
                    "negative_prompt": "blurry",
                    "steps": 6,
                    "cfg": 2.5,
                    "seed": 42,
                    "sampler": "euler",
                    "scheduler": "karras",
                    "loras": [{"file": INK["id"], "weight": 0.5}],
                    "lora_mode": "replace",
                }
            },
        )
    assert response.status_code == 200, response.text
    [asked] = sd.asked
    local = asked.local
    assert local is not None
    assert (local.negativePrompt, local.steps, local.cfg, local.seed) == ("blurry", 6, 2.5, 42)
    assert (local.sampler, local.scheduler) == ("euler", "karras")
    assert [(e.path, e.weight) for e in local.loras or []] == [(INK["path"], 0.5)]
    assert local.loraMode is not None and local.loraMode.value == "replace"
    assert library.asked == [INK["id"]]


def test_the_plain_openai_body_sends_no_local_settings(settings: Settings) -> None:
    sd = Sketcher(name="sd", model_id="sd-turbo", caps=LOCAL)
    with _serve(settings, sd) as client:
        response = generate(client, "sd-turbo")
    assert response.status_code == 200, response.text
    assert sd.asked[0].local is None


def test_the_extension_is_refused_where_no_model_is_local(settings: Settings) -> None:
    cloud = Painter(name="or", model_id="flux", caps=FLUX)
    with _serve(settings, cloud) as client:
        response = generate(client, "flux", x_eugene_plexus={"image": {"steps": 4}})
    assert "local image engine" in _refused(response, "x_eugene_plexus.image")
    assert cloud.asked == []


def test_a_top_level_seed_stays_refused(settings: Settings) -> None:
    with _serve(settings, Sketcher(name="sd", model_id="sd-turbo", caps=LOCAL)) as client:
        response = generate(client, "sd-turbo", seed=42)
    assert "x_eugene_plexus.image.seed" in _refused(response, "seed")


def test_a_sampler_the_engine_does_not_name_is_refused(settings: Settings) -> None:
    sd = Sketcher(name="sd", model_id="sd-turbo", caps=LOCAL)
    with _serve(settings, sd) as client:
        response = generate(client, "sd-turbo", x_eugene_plexus={"image": {"sampler": "ddim"}})
    message = _refused(response, "x_eugene_plexus.image.sampler")
    assert "euler_a" in message
    assert sd.asked == []


@pytest.mark.parametrize(
    "file, why",
    [
        ("/srv/models/flux.gguf", "not a LoRA"),
        ("/etc/shadow", "no Library item"),
        ("ffffffffffffffff", "no Library item"),
    ],
)
def test_a_lora_that_is_not_a_library_lora_is_refused_unsent(
    settings: Settings, file: str, why: str
) -> None:
    sd = Sketcher(name="sd", model_id="sd-turbo", caps=LOCAL)
    with _serve(settings, sd) as client:
        response = generate(
            client, "sd-turbo", x_eugene_plexus={"image": {"loras": [{"file": file}]}}
        )
    assert why in _refused(response, "x_eugene_plexus.image.loras[0].file")
    assert sd.asked == []


def test_a_library_that_does_not_answer_is_named(settings: Settings) -> None:
    sd = Sketcher(name="sd", model_id="sd-turbo", caps=LOCAL)
    with _serve(settings, sd, library=FakeLibrary(down=True)) as client:
        response = generate(
            client, "sd-turbo", x_eugene_plexus={"image": {"loras": [{"file": INK["id"]}]}}
        )
    assert response.status_code == 503, response.text
    assert "Library" in response.json()["error"]["message"]
    assert "ConnectError" in response.json()["error"]["message"]
    assert sd.asked == []


def test_a_stream_carries_progress_events_when_asked(settings: Settings) -> None:
    sd = Sketcher(name="sd", model_id="sd-turbo", caps=LOCAL)
    with _serve(settings, sd) as client:
        response = generate(
            client,
            "sd-turbo",
            stream=True,
            partial_images=1,
            x_eugene_plexus={"image": {"progress": True}},
        )
    assert response.status_code == 200, response.text
    events = _events(response.text)
    assert [e["type"] for e in events] == [
        "x_eugene_plexus.progress",
        "image_generation.partial_image",
        "image_generation.completed",
    ]
    progress = events[0]["x_eugene_plexus"]["progress"]
    assert progress == {
        "stage": "sampling",
        "step": 1,
        "steps": 4,
        "unit": "steps",
        "sampling_pass": 1,
    }
    assert sd.asked[0].local is not None and sd.asked[0].local.progress is True


def test_a_stream_without_asking_carries_no_progress(settings: Settings) -> None:
    sd = Sketcher(name="sd", model_id="sd-turbo", caps=LOCAL)
    with _serve(settings, sd) as client:
        response = generate(client, "sd-turbo", stream=True, partial_images=1)
    assert [e["type"] for e in _events(response.text)] == [
        "image_generation.partial_image",
        "image_generation.completed",
    ]


def test_progress_without_a_stream_is_refused(settings: Settings) -> None:
    with _serve(settings, Sketcher(name="sd", model_id="sd-turbo", caps=LOCAL)) as client:
        response = generate(client, "sd-turbo", x_eugene_plexus={"image": {"progress": True}})
    assert "stream" in _refused(response, "x_eugene_plexus.image.progress")


def test_the_multipart_edit_takes_the_extension_as_json_text(settings: Settings) -> None:
    sd = Sketcher(name="sd", model_id="sd-turbo", caps=LOCAL)
    with _serve(settings, sd) as client:
        response = client.post(
            "/v1/images/edits",
            data={
                "model": "sd-turbo",
                "prompt": "make it night",
                "x_eugene_plexus": json.dumps({"image": {"strength": 0.4}}),
            },
            files={"image": ("in.png", PNG, "application/octet-stream")},
        )
        bad = client.post(
            "/v1/images/edits",
            data={"model": "sd-turbo", "prompt": "x", "x_eugene_plexus": "{nope"},
            files={"image": ("in.png", PNG, "application/octet-stream")},
        )
    assert response.status_code == 200, response.text
    assert sd.asked[0].local is not None and sd.asked[0].local.strength == 0.4
    assert "JSON" in _refused(bad, "x_eugene_plexus")


async def test_the_library_is_asked_by_id_or_by_path() -> None:
    from eugene_plexus_gateway.profiles import ProfileDefaults

    seen: list[str] = []

    def library(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path.endswith("/v1/models/0123456789abcdef"):
            return httpx.Response(200, json=INK)
        if request.url.path.endswith("/v1/models/ffffffffffffffff"):
            return httpx.Response(404, json={"title": "no such model"})
        if request.url.params.get("path") == INK["path"]:
            return httpx.Response(200, json={"models": [INK]})
        return httpx.Response(200, json={"models": []})

    profiles = ProfileDefaults(
        "http://agent", "token", lambda _key: None, transport=httpx.MockTransport(library)
    )
    try:
        assert await profiles.library_model(INK["id"]) == INK
        assert await profiles.library_model(INK["path"]) == INK
        assert await profiles.library_model("ffffffffffffffff") is None
        assert await profiles.library_model("/elsewhere/x.safetensors") is None
    finally:
        await profiles.aclose()
    assert all(url.startswith("http://agent/api/proxy/library/v1/models") for url in seen)
