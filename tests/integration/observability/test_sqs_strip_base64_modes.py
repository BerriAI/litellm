"""The settings around `sqs_strip_base64_files`: with it off SQS and a second callback both get the image,
and with application-level encryption on the encrypted SQS message is stripped while the second callback
keeps the image, in either callback order. A key or header that disables SQS keeps its request out of the queue."""

import base64
import json
import os
import uuid
from collections.abc import Iterator, Mapping
from typing import Final

import pytest
from _sqs_strip_support import (
    ACCEPTED,
    ORDERS,
    PATHS,
    SURFACES,
    Rig,
    attachments,
    chat_request,
    image_request,
    part_types,
    sqs_rig,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from integration._support.client import JsonValue, held

pytestmark: Final = pytest.mark.timeout(300)

KEY: Final = bytes(range(32))
AAD: Final = "sqs-strip-audit"
STRIPPED: Final = {"chat": [["text"]], "messages": [["text"]], "responses": [["input_text"]]}
INTACT: Final = {
    "chat": [["text", "image_url"]],
    "messages": [["text", "image"]],
    "responses": [["input_text", "input_image"]],
}


def _decrypted(body: str) -> dict[str, JsonValue]:
    envelope: Final = json.loads(body)
    assert envelope["__encrypted__"] is True, envelope
    sealed: Final = envelope["payload"]
    plaintext: Final = AESGCM(KEY).decrypt(
        base64.b64decode(sealed["nonce"]),
        base64.b64decode(sealed["ciphertext"]) + base64.b64decode(sealed["tag"]),
        AAD.encode(),
    )
    return json.loads(plaintext)


@pytest.fixture(scope="module", params=ORDERS)
def unstripped(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with sqs_rig(
        tmp_path_factory.mktemp(f"sqs-strip-off-{request.param}"), request.param, {"sqs_strip_base64_files": False}
    ) as owned:
        yield owned


@pytest.fixture(scope="module", params=ORDERS)
def encrypted(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with sqs_rig(
        tmp_path_factory.mktemp(f"sqs-strip-encrypted-{request.param}"),
        request.param,
        {
            "sqs_strip_base64_files": True,
            "sqs_aws_use_application_level_encryption": True,
            "sqs_app_encryption_key_b64": base64.b64encode(KEY).decode(),
            "sqs_app_encryption_aad": AAD,
        },
        _decrypted,
    ) as owned:
        yield owned


@pytest.mark.parametrize("surface", SURFACES)
def test_sqs_without_strip_sends_the_image_to_sqs_and_the_other_callback(unstripped: Rig, surface: str) -> None:
    marker: Final = f"{ACCEPTED}-{uuid.uuid4().hex}"
    answered: Final = unstripped.send(surface, image_request(surface, marker))
    assert answered.status_code == 200, answered.text

    queued: Final = unstripped.delivered_once(marker)
    assert part_types(queued["messages"]) == INTACT[surface], queued["messages"]
    assert attachments(queued["messages"]) == 1, queued["messages"]

    handed: Final = unstripped.handed_once(marker)
    assert handed["current"]["messages"] == queued["messages"]

    held_payloads: Final = unstripped.held_after_sqs_ran(marker)
    assert [payload["messages"] for payload in held_payloads] == [queued["messages"]] * len(held_payloads)


@pytest.mark.parametrize("surface", SURFACES)
def test_encrypted_sqs_strip_keeps_the_image_for_the_other_callback(encrypted: Rig, surface: str) -> None:
    marker: Final = f"{ACCEPTED}-{uuid.uuid4().hex}"
    answered: Final = encrypted.send(surface, image_request(surface, marker))
    assert answered.status_code == 200, answered.text

    queued: Final = encrypted.delivered_once(marker)
    assert part_types(queued["messages"]) == STRIPPED[surface], queued["messages"]
    assert attachments(queued) == 0, queued
    assert [marker in body for body in encrypted.queue_bodies()].count(True) == 0

    handed: Final = encrypted.handed_once(marker)
    assert part_types(handed["current"]["messages"]) == INTACT[surface], handed["current"]
    assert attachments(handed["current"]) == 1, handed["current"]

    held_payloads: Final = encrypted.held_after_sqs_ran(marker)
    assert [part_types(payload["messages"]) for payload in held_payloads] == [INTACT[surface]] * len(held_payloads), (
        held_payloads
    )
    assert [attachments(payload) for payload in held_payloads] == [1] * len(held_payloads), held_payloads


def test_sqs_skips_a_key_or_header_that_disables_sqs_by_the_ui_name(unstripped: Rig) -> None:
    assert os.environ.get("LITELLM_LICENSE"), (
        "LITELLM_LICENSE must be set: disabling callbacks is an enterprise feature"
    )
    marker: Final = "sqsoff" + uuid.uuid4().hex[:8]
    sent: Final = tuple(f"{marker}-{case}" for case in ("ui-key", "registry-key", "header", "control"))

    def chat(key: str, name: str, headers: Mapping[str, str] | None = None) -> None:
        body: Final = chat_request(name, [{"role": "user", "content": name}])
        answered: Final = unstripped.proxy.request("POST", PATHS["chat"], body, key=key, headers=headers)
        assert answered.status_code == 200, answered.text

    with unstripped.proxy.scenario() as scenario:
        ui_disabled: Final = scenario.key(metadata={"litellm_disabled_callbacks": ["SQS"]})
        registry_disabled: Final = scenario.key(metadata={"litellm_disabled_callbacks": ["aws_sqs"]})
        control: Final = scenario.key()
        chat(ui_disabled, f"{marker}-ui-key")
        chat(registry_disabled, f"{marker}-registry-key")
        chat(control, f"{marker}-header", {"x-litellm-disable-callbacks": "sqs"})
        chat(control, f"{marker}-control")
        queued: Final = held(
            lambda: [name for name in sent if unstripped.queue_messages(name)],
            lambda names: names == [f"{marker}-control"],
            holding=5,
            seconds=30,
        )
    assert queued == [f"{marker}-control"]
