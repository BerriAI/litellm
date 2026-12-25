import base64
from typing import Final
from uuid import uuid4

import pytest

from litellm.llms.vertex_ai.interactions_passthrough.id_codec import (
    InteractionIdCodec,
    InvalidInteractionId,
    VertexInteractionId,
)


@pytest.mark.parametrize("raw_id", ["video-abc", "resp_bGl0ZWxsbTpzb21ldGhpbmc", "id;with;semicolons"])
def test_workers_with_the_same_key_issue_the_same_path_safe_id(raw_id: str) -> None:
    key: Final = uuid4().bytes
    first: Final = InteractionIdCodec(key)
    second: Final = InteractionIdCodec(key)
    opaque: Final = first.encode("project", "us-central1", raw_id)
    assert not set("=/+?#") & set(opaque)
    assert second.decode(opaque) == VertexInteractionId(project="project", location="us-central1", raw_id=raw_id)
    assert second.encode("project", "us-central1", raw_id) == opaque


@pytest.mark.parametrize("value", ["video-abc", "resp_abc", "", "not base64", "bGl0ZWxsbV9wcm94eTpwYXNzdGhyb3VnaA"])
def test_raw_or_unrelated_ids_have_no_routing_information(value: str) -> None:
    assert InteractionIdCodec(uuid4().bytes).decode(value) is None


@pytest.mark.parametrize(
    ("project", "location", "raw_id"),
    [("other", "global", "first"), ("origin", "us-central1", "first"), ("origin", "global", "second")],
)
def test_signature_covers_every_routing_field(project: str, location: str, raw_id: str) -> None:
    codec: Final = InteractionIdCodec(uuid4().bytes)
    original: Final = codec.encode("origin", "global", "first")
    changed: Final = codec.encode(project, location, raw_id)
    mixed: Final = changed.partition(".")[0] + "." + original.partition(".")[2]
    assert isinstance(codec.decode(mixed), InvalidInteractionId)


def test_ids_from_another_proxy_and_unsigned_ids_are_refused() -> None:
    codec: Final = InteractionIdCodec(uuid4().bytes)
    foreign: Final = InteractionIdCodec(uuid4().bytes).encode("origin", "global", "first")
    unsigned: Final = (
        base64.urlsafe_b64encode(b"litellm_proxy:vertex_interaction;project,origin;location,global;raw_id,first")
        .decode()
        .rstrip("=")
    )
    for value in (foreign, unsigned, foreign.partition(".")[0], foreign + "!", foreign + "é"):
        assert isinstance(codec.decode(value), InvalidInteractionId)
