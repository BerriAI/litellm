import asyncio
import binascii
import json
import struct
from collections.abc import Callable, Iterator, Mapping
from datetime import datetime
from typing import Final

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

_PROFILE_ARN: Final = "bedrock/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
_CONVERSE_LIKE_PROFILE_ARN: Final = (
    "bedrock/converse_like/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
)
_CONVERSE_LIKE_API_BASE: Final = {"api_base": "https://bedrock-like.example.com"}
_SIGNATURE_REJECTION: Final = (
    "This model doesn't support the reasoningContent.reasoningText.signature field. "
    "Remove reasoningContent.reasoningText.signature and try again."
)
_REJECTIONS: Final = (
    pytest.param(_SIGNATURE_REJECTION, id="signature_field"),
    pytest.param(
        "This model doesn't support the reasoningContent.reasoningText.text field for assistant messages. "
        "Remove reasoningContent.reasoningText.text and try again.",
        id="text_field",
    ),
    pytest.param(
        "User messages cannot contain reasoning content. Please remove the reasoning content and try again.",
        id="reasoning_content",
    ),
    pytest.param("The model returned the following errors: invalid encrypted reasoning", id="encrypted_reasoning"),
    pytest.param("The model returned the following errors: The provided request is not valid", id="request_not_valid"),
)
_QUESTION: Final = {"role": "user", "content": "The train leaves at 09:47 and takes 2 h 38 min. When does it arrive?"}
_FOLLOW_UP: Final = {"role": "user", "content": "Add 45 minutes to that."}
_SIGNED_THINKING: Final = {"type": "thinking", "thinking": "09:47 plus 2:38 is 12:25.", "signature": "claude-signed"}
_SIGNED_HISTORY: Final = (
    _QUESTION,
    {"role": "assistant", "content": "It arrives at 12:25.", "thinking_blocks": [_SIGNED_THINKING]},
    _FOLLOW_UP,
)
_ANSWER: Final = (
    '{"output":{"message":{"role":"assistant","content":[{"text":"13:10"}]}},"stopReason":"end_turn",'
    '"usage":{"inputTokens":10,"outputTokens":5,"totalTokens":15},"metrics":{"latencyMs":1}}'
)


def _event_frame(event_type: str, body: Mapping[str, object]) -> bytes:
    def header(name: str, value: str) -> bytes:
        return bytes([len(name)]) + name.encode() + bytes([7]) + struct.pack(">H", len(value)) + value.encode()

    payload: Final = json.dumps(body).encode()
    headers: Final = header(":event-type", event_type) + header(":content-type", "application/json")
    framed_headers: Final = headers + header(":message-type", "event")
    prelude: Final = struct.pack(">II", 12 + len(framed_headers) + len(payload) + 4, len(framed_headers))
    frame: Final = prelude + struct.pack(">I", binascii.crc32(prelude)) + framed_headers + payload
    return frame + struct.pack(">I", binascii.crc32(frame))


_STREAMED_ANSWER: Final = b"".join(
    (
        _event_frame("messageStart", {"role": "assistant"}),
        _event_frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "13:10"}}),
        _event_frame("contentBlockStop", {"contentBlockIndex": 0}),
        _event_frame("messageStop", {"stopReason": "end_turn"}),
        _event_frame(
            "metadata",
            {"usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}, "metrics": {"latencyMs": 1}},
        ),
    )
)


def _content_blocks(body: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    for message in body["messages"]:
        yield from message["content"]


def _reasoning(body: Mapping[str, object]) -> list[Mapping[str, object]]:
    return [block["reasoningContent"] for block in _content_blocks(body) if "reasoningContent" in block]


def _is_signed(body: Mapping[str, object]) -> bool:
    return any(reasoning.get("reasoningText", {}).get("signature") for reasoning in _reasoning(body))


def _answer(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/converse-stream"):
        return httpx.Response(
            200,
            content=_STREAMED_ANSWER,
            headers={"content-type": "application/vnd.amazon.eventstream"},
            request=request,
        )
    return httpx.Response(200, content=_ANSWER, request=request)


class _Bedrock:
    def __init__(self, respond: Callable[[httpx.Request, Mapping[str, object]], httpx.Response]) -> None:
        self.bodies: list[Mapping[str, object]] = []
        self._respond = respond

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        self.bodies.append(body)
        return self._respond(request, body)


def _rejecting_signed_thinking(rejection: str) -> _Bedrock:
    def respond(request: httpx.Request, body: Mapping[str, object]) -> httpx.Response:
        if _is_signed(body):
            return httpx.Response(400, content=json.dumps({"message": rejection}), request=request)
        return _answer(request)

    return _Bedrock(respond)


def _always(status: int, message: str) -> _Bedrock:
    return _Bedrock(
        lambda request, _body: httpx.Response(status, content=json.dumps({"message": message}), request=request)
    )


def _accepting_everything() -> _Bedrock:
    return _Bedrock(lambda request, _body: _answer(request))


def _send(
    model: str,
    bedrock: _Bedrock,
    messages: tuple[Mapping[str, object], ...] = _SIGNED_HISTORY,
    *,
    asynchronous: bool = False,
    stream: bool = False,
    **deployment: object,
) -> str:
    transport: Final = httpx.MockTransport(bedrock)
    request: Final = {
        "model": model,
        "messages": [dict(message) for message in messages],
        "stream": stream,
        "aws_access_key_id": "AKIAPROFILEKEY",
        "aws_secret_access_key": "profile-secret",
        "aws_region_name": "us-east-1",
        **deployment,
    }

    async def send_async() -> str:
        response: Final = await litellm.acompletion(**request, client=AsyncHTTPHandler(transport=transport))
        if not stream:
            return response.choices[0].message.content
        return "".join([chunk.choices[0].delta.content or "" async for chunk in response])

    if asynchronous:
        return asyncio.run(send_async())
    response: Final = litellm.completion(**request, client=HTTPHandler(client=httpx.Client(transport=transport)))
    if not stream:
        return response.choices[0].message.content
    return "".join(chunk.choices[0].delta.content or "" for chunk in response)


@pytest.mark.parametrize("rejection", _REJECTIONS)
@pytest.mark.parametrize(
    ("model", "deployment", "stream"),
    [
        (_PROFILE_ARN, {}, False),
        (_PROFILE_ARN, {}, True),
        (_CONVERSE_LIKE_PROFILE_ARN, _CONVERSE_LIKE_API_BASE, False),
    ],
    ids=["converse", "converse_streaming", "converse_like"],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_profile_arn_without_base_model_resends_without_signed_thinking_when_bedrock_rejects_it(
    rejection: str, model: str, deployment: dict[str, str], stream: bool, asynchronous: bool
) -> None:
    bedrock: Final = _rejecting_signed_thinking(rejection)

    answer: Final = _send(model, bedrock, asynchronous=asynchronous, stream=stream, **deployment)

    assert answer == "13:10"
    assert len(bedrock.bodies) == 2
    first, resent = bedrock.bodies
    assert _is_signed(first)
    assert _reasoning(resent) == []
    assert resent["messages"][1] == {"role": "assistant", "content": [{"text": "It arrives at 12:25."}]}
    assert len(resent["messages"]) == len(first["messages"]) == 3


@pytest.mark.parametrize(
    ("model", "deployment"),
    [(_PROFILE_ARN, {}), (_CONVERSE_LIKE_PROFILE_ARN, _CONVERSE_LIKE_API_BASE)],
    ids=["converse", "converse_like"],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_resend_sends_the_same_extra_body_fields_as_the_first_call(
    model: str, deployment: dict[str, str], asynchronous: bool
) -> None:
    guardrail: Final = {"guardrailIdentifier": "gr-profile", "guardrailVersion": "3"}
    bedrock: Final = _rejecting_signed_thinking(_SIGNATURE_REJECTION)

    answer: Final = _send(
        model, bedrock, asynchronous=asynchronous, extra_body={"guardrailConfig": guardrail}, **deployment
    )

    assert answer == "13:10"
    assert [body.get("guardrailConfig") for body in bedrock.bodies] == [guardrail, guardrail]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_resend_keeps_the_deployments_user_continue_message(asynchronous: bool) -> None:
    bedrock: Final = _rejecting_signed_thinking(_SIGNATURE_REJECTION)

    answer: Final = _send(
        _PROFILE_ARN,
        bedrock,
        _SIGNED_HISTORY[:2],
        asynchronous=asynchronous,
        user_continue_message={"role": "user", "content": "Please go on."},
    )

    assert answer == "13:10"
    assert [body["messages"][-1] for body in bedrock.bodies] == [
        {"role": "user", "content": [{"text": "Please go on."}]},
        {"role": "user", "content": [{"text": "Please go on."}]},
    ]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_resend_keeps_a_tool_call_turn_and_drops_signed_thinking_from_its_content(asynchronous: bool) -> None:
    tool_call_history: Final = (
        _QUESTION,
        {
            "role": "assistant",
            "content": [
                {**_SIGNED_THINKING, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Let me check the timetable."},
            ],
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "timetable", "arguments": '{"train": "R7"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "Arrives 12:25"},
    )
    bedrock: Final = _rejecting_signed_thinking(_SIGNATURE_REJECTION)

    answer: Final = _send(
        _PROFILE_ARN,
        bedrock,
        tool_call_history,
        asynchronous=asynchronous,
        tools=[{"type": "function", "function": {"name": "timetable", "parameters": {"type": "object"}}}],
    )

    assert answer == "13:10"
    assert len(bedrock.bodies) == 2
    resent: Final = bedrock.bodies[1]
    assert _reasoning(resent) == []
    assert [block for block in _content_blocks(resent) if "cachePoint" in block] == []
    assert [block["toolUse"]["toolUseId"] for block in _content_blocks(resent) if "toolUse" in block] == ["call_1"]
    assert [block["toolResult"]["toolUseId"] for block in _content_blocks(resent) if "toolResult" in block] == [
        "call_1"
    ]
    assert {"text": "Let me check the timetable."} in list(_content_blocks(resent))


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_profile_arn_target_that_takes_signed_thinking_gets_it_in_one_call(asynchronous: bool) -> None:
    bedrock: Final = _accepting_everything()

    answer: Final = _send(_PROFILE_ARN, bedrock, asynchronous=asynchronous)

    assert answer == "13:10"
    assert len(bedrock.bodies) == 1
    assert _is_signed(bedrock.bodies[0])


@pytest.mark.parametrize(
    ("model", "message", "messages", "deployment"),
    [
        (
            _PROFILE_ARN,
            "Malformed input request: #/messages/1: expected type: JSONObject",
            _SIGNED_HISTORY,
            {},
        ),
        (
            _PROFILE_ARN,
            _SIGNATURE_REJECTION,
            _SIGNED_HISTORY,
            {"base_model": "us.anthropic.claude-haiku-5-5"},
        ),
        (
            _PROFILE_ARN,
            _SIGNATURE_REJECTION,
            (
                _QUESTION,
                {
                    "role": "assistant",
                    "content": "It arrives at 12:25.",
                    "thinking_blocks": [{"type": "thinking", "thinking": "09:47 plus 2:38 is 12:25."}],
                },
                _FOLLOW_UP,
            ),
            {},
        ),
        (
            "bedrock/converse/us.anthropic.claude-haiku-5-5",
            _SIGNATURE_REJECTION,
            _SIGNED_HISTORY,
            {},
        ),
    ],
    ids=["other_400", "profile_arn_with_base_model", "unsigned_thinking", "named_model"],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_bedrock_400_is_raised_after_one_call_when_there_is_no_signed_thinking_to_drop(
    model: str,
    message: str,
    messages: tuple[Mapping[str, object], ...],
    deployment: dict[str, str],
    asynchronous: bool,
) -> None:
    bedrock: Final = _always(400, message)

    with pytest.raises(litellm.BadRequestError) as raised:
        _send(model, bedrock, messages, asynchronous=asynchronous, **deployment)

    assert message in raised.value.message
    assert len(bedrock.bodies) == 1


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_resend_that_fails_again_raises_its_own_error_without_a_third_call(
    asynchronous: bool, caplog: pytest.LogCaptureFixture
) -> None:
    text_rejection: Final = (
        "This model doesn't support the reasoningContent.reasoningText.text field for assistant messages."
    )
    bedrock: Final = _Bedrock(
        lambda request, body: httpx.Response(
            400,
            content=json.dumps({"message": _SIGNATURE_REJECTION if _is_signed(body) else text_rejection}),
            request=request,
        )
    )
    logging_obj: Final = _logging_obj()

    with caplog.at_level("WARNING", logger="LiteLLM"), pytest.raises(litellm.BadRequestError) as raised:
        _send(_PROFILE_ARN, bedrock, asynchronous=asynchronous, litellm_logging_obj=logging_obj)

    assert text_rejection in raised.value.message
    assert len(bedrock.bodies) == 2
    assert caplog.text.count("signed_thinking_drop") == 1
    assert "Set model_info.base_model" in caplog.text
    assert not logging_obj.recovered_provider_errors


@pytest.mark.parametrize(
    ("model_rejects_service_tier", "sent_service_tiers"),
    [(False, [{"type": "flex"}, {"type": "flex"}]), (True, [{"type": "flex"}, None, None])],
    ids=["service_tier_accepted", "service_tier_rejected"],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_service_tier_request_with_drop_params_also_resends_without_signed_thinking(
    model_rejects_service_tier: bool, sent_service_tiers: list[object], asynchronous: bool
) -> None:
    def respond(request: httpx.Request, body: Mapping[str, object]) -> httpx.Response:
        if model_rejects_service_tier and "serviceTier" in body:
            return httpx.Response(
                400,
                content=json.dumps({"message": "The provided service tier is not supported for this model."}),
                request=request,
            )
        if _is_signed(body):
            return httpx.Response(400, content=json.dumps({"message": _SIGNATURE_REJECTION}), request=request)
        return _answer(request)

    bedrock: Final = _Bedrock(respond)

    answer: Final = _send(_PROFILE_ARN, bedrock, asynchronous=asynchronous, service_tier="flex", drop_params=True)

    assert answer == "13:10"
    assert [body.get("serviceTier") for body in bedrock.bodies] == sent_service_tiers
    assert [_is_signed(body) for body in bedrock.bodies] == [*([True] * (len(sent_service_tiers) - 1)), False]


def _logging_obj() -> Logging:
    logging_obj: Final = Logging(
        model=_PROFILE_ARN,
        messages=[dict(message) for message in _SIGNED_HISTORY],
        stream=False,
        call_type="completion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="signed-thinking-retry-test",
        function_id="signed-thinking-retry-test",
    )
    return logging_obj


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_resend_logs_the_request_the_client_sent_and_records_the_recovered_rejection(
    asynchronous: bool, caplog: pytest.LogCaptureFixture
) -> None:
    bedrock: Final = _rejecting_signed_thinking(_SIGNATURE_REJECTION)
    logging_obj: Final = _logging_obj()

    with caplog.at_level("WARNING", logger="LiteLLM"):
        _send(_PROFILE_ARN, bedrock, asynchronous=asynchronous, litellm_logging_obj=logging_obj)

    assert caplog.text.count("signed_thinking_drop") == 1
    assert "Set model_info.base_model" in caplog.text

    recorded: Final = logging_obj.recovered_provider_errors
    assert recorded is not None and len(recorded) == 1
    assert recorded[0]["attempt"] == 1
    assert recorded[0]["status_code"] == 400
    assert recorded[0]["trigger"] == "signed_thinking_drop"
    assert _SIGNATURE_REJECTION in recorded[0]["error_message"]
    logged: Final = logging_obj.model_call_details["additional_args"]["complete_input_dict"]
    assert _is_signed(json.loads(logged) if isinstance(logged, str) else logged)
    assert _reasoning(logging_obj.model_call_details["retried_request_body"]) == []
