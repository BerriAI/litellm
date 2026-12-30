import json
from collections.abc import Callable
from typing import Final

import httpx
import pytest

from litellm.exceptions import GuardrailRaisedException
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy.guardrails.guardrail_hooks.allius import (
    guardrail_class_registry,
    guardrail_initializer_registry,
)
from litellm.proxy.guardrails.guardrail_hooks.allius.allius import MAP_KEY_METADATA_FIELD, AlliusGuardrail
from litellm.proxy.guardrails.guardrail_hooks.allius.restore import build_table, restore
from litellm.types.guardrails import SupportedGuardrailIntegrations
from litellm.types.utils import GenericGuardrailAPIInputs

# What the fake Allius swaps each real value for. Not secrets: a made-up person.
STAND_INS: Final = {
    "Sara Whitfield": "Sylvie Nakashima",
    "sara@example.com": "ingrid.sinclair@outlook.com",
    "07700 900123": "07700 900456",
}


class FakeAllius:
    """POST /v1/redact as Allius answers it: stand-ins in the text, and a map from each stand-in to its real value."""

    def __init__(self, status: int = 200, body: object = None) -> None:
        self.requests: list[httpx.Request] = []
        self.status = status
        self.body = body

    def payloads(self) -> list[dict[str, object]]:
        return [json.loads(request.content) for request in self.requests]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status != 200 or self.body is not None:
            return httpx.Response(self.status, json=self.body)
        payload = json.loads(request.content)
        known: dict[str, str] = payload.get("map") or {}
        text: str = payload["text"]
        mapping = dict(known)
        for real, stand_in in STAND_INS.items():
            if real in text:
                mapping[stand_in] = real
                text = text.replace(real, stand_in)
        return httpx.Response(200, json={"object": "redaction", "text": text, "map": mapping})


def guardrail(fake: Callable[[httpx.Request], httpx.Response], **kwargs) -> AlliusGuardrail:
    return AlliusGuardrail(
        api_key="test-key",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(fake)),
        event_hook="pre_call",
        **kwargs,
    )


def test_registered_under_allius():
    assert SupportedGuardrailIntegrations.ALLIUS.value == "allius"
    assert "allius" in guardrail_initializer_registry
    config = guardrail_class_registry["allius"].get_config_model()
    assert config is not None
    assert config.ui_friendly_name() == "Allius"


def test_needs_an_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ALLIUS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ALLIUS_API_KEY"):
        AlliusGuardrail()


def test_reads_the_key_and_base_from_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ALLIUS_API_KEY", "env-key")
    monkeypatch.setenv("ALLIUS_API_BASE", "https://allius.example/v1/")
    allius = AlliusGuardrail()
    assert allius.api_key == "env-key"
    assert allius.api_base == "https://allius.example/v1"


@pytest.mark.asyncio
async def test_request_texts_go_out_with_stand_ins_and_one_person_keeps_one_stand_in():
    fake = FakeAllius()
    allius = guardrail(fake, allius_mode="medical", allius_strict=True)
    request_data: dict[str, object] = {"metadata": {}}

    result = await allius.apply_guardrail(
        inputs={
            "texts": ["Write to Sara Whitfield at sara@example.com", "  ", "Sara Whitfield called on 07700 900123"]
        },
        request_data=request_data,
        input_type="request",
    )

    assert result["texts"] == [
        "Write to Sylvie Nakashima at ingrid.sinclair@outlook.com",
        "  ",
        "Sylvie Nakashima called on 07700 900456",
    ]
    # The blank text is not sent; the second call carries the first call's map.
    assert [p["text"] for p in fake.payloads()] == [
        "Write to Sara Whitfield at sara@example.com",
        "Sara Whitfield called on 07700 900123",
    ]
    assert "map" not in fake.payloads()[0]
    assert fake.payloads()[1]["map"] == {
        "Sylvie Nakashima": "Sara Whitfield",
        "ingrid.sinclair@outlook.com": "sara@example.com",
    }
    assert fake.payloads()[0]["mode"] == "medical"
    assert fake.payloads()[0]["strict"] is True
    assert "organisations" not in fake.payloads()[0]
    assert str(fake.requests[0].url) == "https://allius.app/v1/redact"
    assert fake.requests[0].headers["authorization"] == "Bearer test-key"


@pytest.mark.asyncio
async def test_the_map_stays_out_of_request_metadata():
    allius = guardrail(FakeAllius())
    request_data: dict[str, object] = {"metadata": {"user": "u1"}}

    await allius.apply_guardrail(
        inputs={"texts": ["Write to Sara Whitfield at sara@example.com"]},
        request_data=request_data,
        input_type="request",
    )

    metadata = request_data["metadata"]
    assert isinstance(metadata, dict)
    # The metadata holds a random key and LiteLLM's own guardrail log entry; the real values stay out.
    assert metadata["user"] == "u1"
    assert isinstance(metadata[MAP_KEY_METADATA_FIELD], str)
    assert "Sara Whitfield" not in json.dumps(request_data)
    assert "sara@example.com" not in json.dumps(request_data)


@pytest.mark.asyncio
async def test_the_reply_gets_the_real_values_back_without_calling_allius():
    fake = FakeAllius()
    allius = guardrail(fake)
    request_data: dict[str, object] = {}
    await allius.apply_guardrail(
        inputs={"texts": ["Write to Sara Whitfield at sara@example.com"]},
        request_data=request_data,
        input_type="request",
    )
    calls_before_reply: Final = len(fake.requests)

    reply = await allius.apply_guardrail(
        inputs={"texts": ["Done. Sylvie will hear back at INGRID.SINCLAIR@OUTLOOK.COM. Regards to Sylvie Nakashima."]},
        request_data=request_data,
        input_type="response",
    )

    assert reply["texts"] == ["Done. Sara will hear back at SARA@EXAMPLE.COM. Regards to Sara Whitfield."]
    assert len(fake.requests) == calls_before_reply


@pytest.mark.asyncio
async def test_a_reply_with_no_map_is_left_alone():
    allius = guardrail(FakeAllius())
    inputs: GenericGuardrailAPIInputs = {"texts": ["Sylvie Nakashima"]}
    assert await allius.apply_guardrail(inputs=inputs, request_data={}, input_type="response") is inputs


@pytest.mark.asyncio
async def test_restore_output_off_keeps_the_stand_ins_and_no_map():
    allius = guardrail(FakeAllius(), allius_restore_output=False)
    request_data: dict[str, object] = {}
    await allius.apply_guardrail(
        inputs={"texts": ["Write to Sara Whitfield"]}, request_data=request_data, input_type="request"
    )
    reply = await allius.apply_guardrail(
        inputs={"texts": ["Sylvie Nakashima"]}, request_data=request_data, input_type="response"
    )
    assert reply["texts"] == ["Sylvie Nakashima"]
    assert len(allius._maps.cache_dict) == 0


@pytest.mark.parametrize(
    ("status", "body", "blocked_content", "message"),
    [
        (
            422,
            {"error": {"message": "the name check could not decide"}},
            True,
            "refused the request: the name check could not decide",
        ),
        (401, {"error": "Invalid API key."}, False, "could not check the request: Invalid API key."),
        (503, {"error": "unavailable"}, False, "could not check the request"),
        (200, {"unexpected": True}, False, "could not read"),
    ],
)
@pytest.mark.asyncio
async def test_a_text_allius_did_not_redact_is_not_sent(status: int, body: object, blocked_content: bool, message: str):
    allius = guardrail(FakeAllius(status=status, body=body))
    with pytest.raises(GuardrailRaisedException) as raised:
        await allius.apply_guardrail(
            inputs={"texts": ["Write to Sara Whitfield"]}, request_data={}, input_type="request"
        )
    assert raised.value.blocked_content is blocked_content
    assert message in str(raised.value)


@pytest.mark.asyncio
async def test_an_unreachable_allius_blocks_the_request():
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    allius = guardrail(unreachable)
    with pytest.raises(GuardrailRaisedException, match="could not check the request") as raised:
        await allius.apply_guardrail(
            inputs={"texts": ["Write to Sara Whitfield"]}, request_data={}, input_type="request"
        )
    assert raised.value.blocked_content is False


MAP: Final = {
    "Sylvie Nakashima": "Sara Whitfield",
    "ingrid.sinclair@outlook.com": "sara@example.com",
    "07700 900456": "07700 900123",
}
REPLY: Final = (
    "Hi Sylvie Nakashima, I wrote to ingrid.sinclair@outlook.com and called 07700 900456. "
    "Sylvie, Sylvies and SylvieX stay as they are? Thanks, Sylvie"
)
RESTORED: Final = (
    "Hi Sara Whitfield, I wrote to sara@example.com and called 07700 900123. "
    "Sara, Sylvies and SylvieX stay as they are? Thanks, Sara"
)


def test_restore_finished_text():
    assert restore(REPLY, build_table(MAP)).text == RESTORED


@pytest.mark.parametrize("step", [1, 2, 3, 7, 13])
def test_a_streamed_reply_only_ever_extends_what_was_sent(step: int):
    """The framework emits ``text[: len - holdback]`` each round and cannot take it back, then the whole
    text on the final round. Every round's emission must extend the last one, and the end must be the
    fully restored reply."""
    table: Final = build_table(MAP)
    sent = ""
    for end in [*range(step, len(REPLY), step), len(REPLY)]:
        result = restore(REPLY[:end], table)
        emitted = result.text[: len(result.text) - result.holdback]
        assert emitted.startswith(sent), (end, sent, emitted)
        sent = emitted
    assert restore(REPLY, table).text == RESTORED


def test_a_partial_stand_in_at_the_end_is_held_back():
    # "Sylvie" alone would be the half name, but "Sylvie Naka" may still become the full stand-in.
    result = restore("Thanks, Sylvie Naka", build_table(MAP))
    assert result.text[: len(result.text) - result.holdback] == "Thanks, "


def test_no_map_no_change():
    result = restore("Hello", build_table({}))
    assert (result.text, result.holdback) == ("Hello", 0)
