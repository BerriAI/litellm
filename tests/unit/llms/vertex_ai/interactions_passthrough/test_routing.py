from typing import Final
from uuid import uuid4

import pytest

from litellm.llms.vertex_ai.interactions_passthrough.id_codec import InteractionIdCodec
from litellm.llms.vertex_ai.interactions_passthrough.routing import (
    InteractionRoute,
    encode_interaction_response_id,
    resolve_interaction_route,
)

_CODEC: Final = InteractionIdCodec(uuid4().bytes)
_PATH: Final = "v1beta1/projects/placeholder/locations/global/interactions"


def test_proxy_output_cap_keeps_a_lower_vertex_limit_and_other_hook_edits() -> None:
    body: Final = {"model": "alias", "generation_config": {"max_output_tokens": 8, "temperature": 0.2}}
    route: Final = InteractionRoute(_PATH, "p", "global", body, upstream_model="gemini-3.8-flash")
    hooked: Final = {**body, "input": "revised", "max_tokens": 32}
    assert route.upstream_body(hooked) == {**body, "model": "gemini-3.8-flash", "input": "revised"}
    assert hooked["max_tokens"] == 32


@pytest.mark.parametrize(
    ("original", "hooked"),
    [
        ({"max_tokens": 8}, {"max_tokens": 8}),
        ({"generation_config": []}, {"generation_config": [], "max_tokens": 8}),
        (
            {"generation_config": {"max_output_tokens": "bad"}},
            {"generation_config": {"max_output_tokens": "bad"}, "max_tokens": 8},
        ),
    ],
)
def test_proxy_does_not_reinterpret_client_caps_or_repair_invalid_configs(
    original: dict[str, object], hooked: dict[str, object]
) -> None:
    route: Final = InteractionRoute(_PATH, "p", "global", original)
    assert route.upstream_body(hooked) == hooked


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "pinned"),
    [
        (None, False),
        ({}, False),
        ({"input": []}, False),
        ({"model": "unconfigured", "previous_interaction_id": "raw"}, True),
    ],
)
async def test_explicit_url_is_pinned_only_for_a_continuation(body: dict[str, object] | None, pinned: bool) -> None:
    route: Final = await resolve_interaction_route(_PATH, "placeholder", "global", body, None, "call", _CODEC)
    assert route == InteractionRoute(_PATH, "placeholder", "global", body, pinned=pinned)


@pytest.mark.asyncio
async def test_continuation_without_a_model_restores_the_provider_id_without_mutating_input() -> None:
    opaque: Final = _CODEC.encode("origin", "us-central1", "first")
    body: Final = {"previous_interaction_id": opaque, "input": "continue"}
    route: Final = await resolve_interaction_route(_PATH, "placeholder", "global", body, None, "call", _CODEC)
    assert route == InteractionRoute(
        _PATH, "origin", "us-central1", {"previous_interaction_id": "first", "input": "continue"}, pinned=True
    )
    assert body["previous_interaction_id"] == opaque


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ["", ":cancel", "/cancel", "/cancel?alt=json"])
async def test_only_the_item_id_in_the_path_is_rewritten(suffix: str) -> None:
    opaque: Final = _CODEC.encode("origin", "us-central1", "first")
    collection: Final = f"v1/projects/{opaque}/locations/global/interactions"
    route: Final = await resolve_interaction_route(
        f"{collection}/{opaque}{suffix}", opaque, "global", None, None, "call", _CODEC
    )
    assert route == InteractionRoute(f"{collection}/first{suffix}", "origin", "us-central1", pinned=True)


@pytest.mark.parametrize(
    ("body", "project", "location"),
    [
        ({"id": "raw"}, None, "global"),
        ({"id": "raw"}, "project", None),
        ({"status": "completed"}, "project", "global"),
        ({"id": ""}, "project", "global"),
        ({"previous_interaction_id": "previous"}, None, "global"),
        ({"previous_interaction_id": ""}, "project", "global"),
        ({"previous_interaction_id": None}, "project", "global"),
    ],
)
def test_responses_without_a_complete_route_and_id_pass_through(
    body: dict[str, object], project: str | None, location: str | None
) -> None:
    assert encode_interaction_response_id(body, project, location, _CODEC) is body


def test_response_encoding_keeps_other_fields_and_does_not_mutate_input() -> None:
    body: Final = {"id": "first", "status": "completed"}
    response: Final = encode_interaction_response_id(body, "origin", "global", _CODEC)
    assert response == {"id": _CODEC.encode("origin", "global", "first"), "status": "completed"}
    assert body == {"id": "first", "status": "completed"}


@pytest.mark.parametrize("current", [{}, {"id": "next"}])
def test_previous_interaction_reference_uses_the_same_route_as_the_current_id(current: dict[str, str]) -> None:
    body: Final = {**current, "previous_interaction_id": "first", "status": "completed"}
    response: Final = encode_interaction_response_id(body, "origin", "global", _CODEC)
    assert response["previous_interaction_id"] == _CODEC.encode("origin", "global", "first")
    assert response.get("id") == (_CODEC.encode("origin", "global", "next") if current else None)
    assert body == {**current, "previous_interaction_id": "first", "status": "completed"}
