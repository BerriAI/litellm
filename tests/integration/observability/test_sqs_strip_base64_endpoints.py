"""`sqs_strip_base64_files` on every LLM endpoint: SQS is sent the request without its image, and a second
callback keeps the image, streaming or not, accepted or rejected by the provider, in either callback order."""

import uuid
from collections.abc import Iterator
from typing import Final

import pytest
from _sqs_strip_support import (
    ACCEPTED,
    ORDERS,
    REJECTED,
    SURFACES,
    Rig,
    attachments,
    image_request,
    part_types,
    sqs_rig,
)

pytestmark: Final = pytest.mark.timeout(300)

STRIPPED: Final = {"chat": [["text"]], "messages": [["text"]], "responses": [["input_text"]]}
INTACT: Final = {
    "chat": [["text", "image_url"]],
    "messages": [["text", "image"]],
    "responses": [["input_text", "input_image"]],
}


@pytest.fixture(scope="module", params=ORDERS)
def rig(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with sqs_rig(
        tmp_path_factory.mktemp(f"sqs-strip-endpoints-{request.param}"),
        request.param,
        {"sqs_strip_base64_files": True},
    ) as owned:
        yield owned


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("stream", [False, True], ids=["unary", "stream"])
@pytest.mark.parametrize(("outcome", "status"), [("success", 200), ("failure", 400)])
def test_sqs_strip_keeps_the_image_for_the_other_callback(
    rig: Rig, surface: str, stream: bool, outcome: str, status: int
) -> None:
    marker: Final = f"{REJECTED if outcome == 'failure' else ACCEPTED}-{uuid.uuid4().hex}"
    answered: Final = rig.send(surface, image_request(surface, marker, stream=stream))
    assert answered.status_code == status, answered.text
    assert rig.provider_attachments(marker) == [1]

    queued: Final = rig.delivered_once(marker)
    assert part_types(queued["messages"]) == STRIPPED[surface], queued["messages"]
    assert attachments(queued) == 0, queued
    assert "base64" not in str(queued["messages"]), queued["messages"]

    handed: Final = rig.handed_once(marker)
    assert handed["hook"] == outcome, handed
    assert part_types(handed["current"]["messages"]) == INTACT[surface], handed["current"]
    assert attachments(handed["current"]) == 1, handed["current"]

    held: Final = rig.held_after_sqs_ran(marker)
    assert [part_types(payload["messages"]) for payload in held] == [INTACT[surface]] * len(held), held
    assert [attachments(payload) for payload in held] == [1] * len(held), held
