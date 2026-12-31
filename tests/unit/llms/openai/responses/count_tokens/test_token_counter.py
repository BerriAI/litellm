import copy
import json
import operator
from collections.abc import Mapping
from itertools import chain
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import respx
from pydantic import JsonValue, ValidationError

import litellm
from litellm.litellm_core_utils.tool_fields import DropPolicy
from litellm.llms.anthropic.messages.context_management.constants import CLEARED_TOOL_RESULT_PLACEHOLDER
from litellm.llms.openai.responses.count_tokens.token_counter import OpenAITokenCounter
from litellm.proxy.anthropic_endpoints.endpoints import _count_tokens_body_options
from litellm.proxy.proxy_server import _deployment_with_request_drop_settings
from litellm.responses.instructions_length import RESPONSES_INSTRUCTIONS_MAX_LENGTH
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.utils import CountContextManagement, TokenCountMessagesFormat, TokenCountResponse

COUNT_URL: Final = "https://api.openai.com/v1/responses/input_tokens"
GENERATED_RESPONSE: Final = {
    "id": "resp_null_override",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "gpt-6.2-sol",
    "output": [
        {
            "id": "msg_null_override",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "QA_OK", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "requested", "preserve"),
    [
        ({"store": False}, {}, False),
        ({"store": False}, {"store": None}, False),
        ({"extra_body": {"store": False}}, {"extra_body": None}, False),
        ({"store": False, "previous_response_id": "resp_old"}, {"previous_response_id": None}, False),
        ({"store": False, "conversation": "conv_old"}, {"conversation": None}, False),
        ({"store": False, "truncation": "auto"}, {"truncation": None}, False),
        ({"store": False, "additional_drop_params": ["store"]}, {"additional_drop_params": None}, False),
        ({"store": False, "drop_params": True}, {"drop_params": None}, False),
    ],
)
async def test_count_explicit_null_overrides_match_routed_generation(
    monkeypatch: pytest.MonkeyPatch,
    configured: Mapping[str, object],
    requested: Mapping[str, JsonValue],
    preserve: bool,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    params: Final = {"model": "openai/responses/gpt-6.2-sol", "api_key": "sk-test", **configured}
    router: Final = litellm.Router(model_list=[{"model_name": "qa-null", "litellm_params": params}], num_retries=0)
    messages: Final = [{"role": "user", "content": "hi"}]
    with respx.mock:
        generation: Final = respx.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=GENERATED_RESPONSE)
        )
        await router.aanthropic_messages(
            model="qa-null", max_tokens=64, system="Be brief.", messages=messages, **requested
        )
        generated: Final = json.loads(generation.calls.last.request.content)
        options: Final = _count_tokens_body_options(requested, False)
        deployment: Final = _deployment_with_request_drop_settings(
            {"litellm_params": params}, options["request_litellm_params"]
        )
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 10}))
        result: Final = await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-6.2-sol",
            messages=messages,
            contents=None,
            deployment=deployment,
            request_model="openai/responses/gpt-6.2-sol",
            system="Be brief.",
            messages_format="anthropic",
        )
    assert result is not None and result.total_tokens == 10
    assert generated.get("store") is (None if {"store", "extra_body"} & requested.keys() else False)
    assert generated.get("instructions") == ("Be brief." if preserve else None)
    assert json.loads(route.calls.last.request.content) == {
        "model": "gpt-6.2-sol",
        "input": generated["input"],
        **({"instructions": "Be brief."} if preserve else {}),
    }
    assert deployment is not None
    assert deployment["litellm_params"] == {**params, **requested}


CALLER_RULES: Final = "Caller rule: answer in plain words."
DEPLOYMENT_RULES: Final = "Deployment rule: keep every reply short."
OVER_CAP_RULES: Final = "r" * (RESPONSES_INSTRUCTIONS_MAX_LENGTH + 1)
MARKED_SYSTEM: Final = ({"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}},)
DROPS_INSTRUCTIONS: Final = {"additional_drop_params": ["instructions"]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "requested", "system"),
    [
        ({}, {"instructions": CALLER_RULES}, "Be brief."),
        ({}, {"instructions": CALLER_RULES, "store": False}, "Be brief."),
        ({}, {"extra_body": {"instructions": CALLER_RULES}}, "Be brief."),
        ({}, {"instructions": CALLER_RULES, "truncation": "auto"}, "Be brief."),
        ({}, {"extra_body": {"instructions": CALLER_RULES, "truncation": "auto"}}, "Be brief."),
        ({}, {"instructions": CALLER_RULES, "conversation": "conv_old"}, "Be brief."),
        ({}, {"instructions": "", "truncation": "auto"}, "Be brief."),
        ({}, {"instructions": CALLER_RULES}, None),
        ({"instructions": DEPLOYMENT_RULES}, {}, "Be brief."),
        ({"instructions": DEPLOYMENT_RULES, "truncation": "auto"}, {}, "Be brief."),
        ({"instructions": DEPLOYMENT_RULES}, {"instructions": CALLER_RULES, "truncation": "auto"}, "Be brief."),
        ({"instructions": DEPLOYMENT_RULES}, {}, None),
        ({}, {"instructions": OVER_CAP_RULES[1:]}, "Be brief."),
        ({}, {"instructions": CALLER_RULES}, MARKED_SYSTEM),
        ({}, {"instructions": CALLER_RULES, "conversation": "conv_old"}, MARKED_SYSTEM),
        ({}, {"instructions": CALLER_RULES, "truncation": "auto"}, MARKED_SYSTEM),
        ({"drop_params": True}, {"instructions": CALLER_RULES, "truncation": "auto"}, MARKED_SYSTEM),
        ({"instructions": DEPLOYMENT_RULES}, {"truncation": "auto"}, MARKED_SYSTEM),
        ({"instructions": DEPLOYMENT_RULES, "truncation": "auto"}, {}, MARKED_SYSTEM),
    ],
)
async def test_count_sends_the_instructions_routed_generation_sends(
    monkeypatch: pytest.MonkeyPatch,
    configured: Mapping[str, object],
    requested: Mapping[str, JsonValue],
    system: str | tuple[Mapping[str, JsonValue], ...] | None,
) -> None:
    generated, counted = await _generated_and_counted(monkeypatch, configured, requested, system)

    assert generated.get("instructions") is not None
    assert (counted.get("instructions"), counted["input"]) == (generated.get("instructions"), generated["input"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "requested", "system"),
    [
        ({}, {"instructions": CALLER_RULES, "additional_drop_params": ["instructions"]}, "Be brief."),
        ({"additional_drop_params": ["instructions"]}, {"instructions": CALLER_RULES}, "Be brief."),
        ({"instructions": DEPLOYMENT_RULES, "additional_drop_params": ["instructions"]}, {}, None),
        ({}, {"extra_body": {"instructions": CALLER_RULES}, "additional_drop_params": ["instructions"]}, "Be brief."),
        (
            {},
            {"instructions": CALLER_RULES, "truncation": "auto", "additional_drop_params": ["instructions"]},
            "Be brief.",
        ),
        (
            {},
            {
                "extra_body": {"instructions": CALLER_RULES, "truncation": "auto"},
                "additional_drop_params": ["instructions"],
            },
            "Be brief.",
        ),
        (
            {},
            {"extra_body": {"instructions": CALLER_RULES}, "additional_drop_params": ["extra_body.instructions"]},
            "Be brief.",
        ),
    ],
)
async def test_count_leaves_out_the_instructions_a_drop_setting_strips_from_generation(
    monkeypatch: pytest.MonkeyPatch,
    configured: Mapping[str, object],
    requested: Mapping[str, JsonValue],
    system: str | None,
) -> None:
    generated, counted = await _generated_and_counted(monkeypatch, configured, requested, system)

    assert (counted.get("instructions"), counted["input"]) == (generated.get("instructions"), generated["input"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "requested", "system"),
    [
        ({}, {"instructions": OVER_CAP_RULES}, "Be brief."),
        ({}, {"extra_body": {"instructions": OVER_CAP_RULES}}, "Be brief."),
        ({}, {"instructions": OVER_CAP_RULES, "truncation": "auto"}, "Be brief."),
        ({}, {"instructions": OVER_CAP_RULES[1:], "truncation": "auto"}, "Be brief."),
        ({"instructions": OVER_CAP_RULES}, {}, None),
        (DROPS_INSTRUCTIONS, {"instructions": OVER_CAP_RULES, "truncation": "auto"}, "Be brief."),
        (DROPS_INSTRUCTIONS, {"instructions": OVER_CAP_RULES[1:], "truncation": "auto"}, "Be brief."),
        pytest.param(DROPS_INSTRUCTIONS, {"truncation": "auto"}, OVER_CAP_RULES, id="over_cap_system_prompt"),
    ],
)
async def test_count_moves_instructions_over_the_length_cap_into_input_as_generation_does(
    monkeypatch: pytest.MonkeyPatch,
    configured: Mapping[str, object],
    requested: Mapping[str, JsonValue],
    system: str | None,
) -> None:
    generated, counted = await _generated_and_counted(monkeypatch, configured, requested, system)

    assert "instructions" not in generated
    assert OVER_CAP_RULES[1:] in json.dumps(generated["input"])
    assert ("instructions" in counted, counted["input"]) == (False, generated["input"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "supports_breakpoint", "sibling_supports_breakpoint"),
    [
        ("openai/gpt-6.2-sol", True, False),
        ("openai/gpt-6.2-sol", False, True),
        ("openai/qa-custom-model", True, None),
    ],
)
async def test_count_places_a_cache_marked_system_prompt_where_generation_does_for_the_deployment(
    monkeypatch: pytest.MonkeyPatch, model: str, supports_breakpoint: bool, sibling_supports_breakpoint: bool | None
) -> None:
    generated, counted = await _generated_and_counted(
        monkeypatch,
        {"model": model},
        {"instructions": CALLER_RULES, "truncation": "auto"},
        MARKED_SYSTEM,
        {"supports_openai_prompt_cache_breakpoint": supports_breakpoint},
        None
        if sibling_supports_breakpoint is None
        else {"supports_openai_prompt_cache_breakpoint": sibling_supports_breakpoint},
    )

    assert (generated["instructions"] == CALLER_RULES) == supports_breakpoint
    assert (counted.get("instructions"), counted["input"]) == (generated["instructions"], generated["input"])


async def _generated_and_counted(
    monkeypatch: pytest.MonkeyPatch,
    configured: Mapping[str, object],
    requested: Mapping[str, JsonValue],
    system: str | tuple[Mapping[str, JsonValue], ...] | None,
    model_info: Mapping[str, JsonValue] | None = None,
    sibling_model_info: Mapping[str, JsonValue] | None = None,
    tools: tuple[Mapping[str, JsonValue], ...] = (),
) -> tuple[dict[str, JsonValue], dict[str, JsonValue]]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    params: Final = {"model": "openai/gpt-6.2-sol", "api_key": "<API_KEY>", **configured}
    configured_deployment: Final = {"litellm_params": params} | (
        {} if model_info is None else {"model_info": model_info}
    )
    siblings: Final = (
        ()
        if sibling_model_info is None
        else ({"model_name": "qa-sibling", "litellm_params": params, "model_info": sibling_model_info},)
    )
    router: Final = litellm.Router(
        model_list=[{"model_name": "qa-rules", **configured_deployment}, *siblings], num_retries=0
    )
    system_kwargs: Final = {} if system is None else {"system": system if isinstance(system, str) else list(system)}
    tool_kwargs: Final = {"tools": [dict(tool) for tool in tools]} if tools else {}
    with respx.mock:
        generation: Final = respx.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=GENERATED_RESPONSE)
        )
        await router.aanthropic_messages(
            model="qa-rules",
            max_tokens=64,
            messages=[{"role": "user", "content": "hi"}],
            **system_kwargs,
            **tool_kwargs,
            **requested,
        )
    return json.loads(generation.calls.last.request.content), await _counted_body(
        configured_deployment, requested, system_kwargs.get("system"), tools
    )


async def _counted_body(
    configured_deployment: Mapping[str, object],
    requested: Mapping[str, JsonValue],
    system: object,
    tools: tuple[Mapping[str, JsonValue], ...],
) -> dict[str, JsonValue]:
    params: Final = configured_deployment["litellm_params"]
    assert isinstance(params, Mapping)
    body_options: Final = _count_tokens_body_options(requested, False)
    with respx.mock:
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 10}))
        await OpenAITokenCounter().count_tokens(
            model_to_use=str(params["model"]).removeprefix("openai/"),
            messages=[{"role": "user", "content": "hi"}],
            contents=None,
            deployment=_deployment_with_request_drop_settings(
                configured_deployment, body_options["request_litellm_params"]
            ),
            request_model=str(params["model"]),
            tools=[dict(tool) for tool in tools] or None,
            system=system,
            messages_format="anthropic",
            count_options=body_options["count_options"],
        )
    return json.loads(route.calls.last.request.content)


WEATHER_TOOL: Final = {
    "name": "get_weather",
    "description": "Look up the weather in a city.",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
}
STOPS_AT_END: Final = {"stop_sequences": ["END"]}
CHAT_GENERATED_RESPONSE: Final = {
    "id": "chatcmpl_rules",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-6.2-sol",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "QA_OK"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested",
    [
        {**STOPS_AT_END, "instructions": "Be kind.", "extra_body": {"instructions": CALLER_RULES}},
        {
            **STOPS_AT_END,
            "extra_body": {"instructions": CALLER_RULES},
            "additional_drop_params": ["extra_body.instructions"],
        },
        {**STOPS_AT_END, "instructions": CALLER_RULES},
        {**STOPS_AT_END, "instructions": CALLER_RULES, "truncation": "auto"},
    ],
)
async def test_count_sends_what_the_chat_route_stop_sequences_take_sends_to_responses(
    monkeypatch: pytest.MonkeyPatch, requested: Mapping[str, JsonValue]
) -> None:
    generated, counted = await _generated_and_counted(
        monkeypatch, {"drop_params": True}, requested, "Be brief.", tools=(WEATHER_TOOL,)
    )

    assert (counted.get("instructions"), counted["input"]) == (generated.get("instructions"), generated["input"])


@pytest.mark.asyncio
async def test_count_leaves_out_caller_instructions_when_stop_sequences_send_generation_to_chat_completions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    deployment: Final = {"litellm_params": {"model": "openai/gpt-6.2-sol", "api_key": "<API_KEY>", "drop_params": True}}
    requested: Final = {**STOPS_AT_END, "instructions": CALLER_RULES}
    with respx.mock:
        chat: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=CHAT_GENERATED_RESPONSE)
        )
        await litellm.Router(model_list=[{"model_name": "qa-rules", **deployment}], num_retries=0).aanthropic_messages(
            model="qa-rules",
            max_tokens=64,
            system="Be brief.",
            messages=[{"role": "user", "content": "hi"}],
            **requested,
        )

    assert chat.called
    assert await _counted_body(deployment, requested, "Be brief.", ()) == await _counted_body(
        deployment, STOPS_AT_END, "Be brief.", ()
    )


async def _count(monkeypatch: pytest.MonkeyPatch, response: httpx.Response) -> TokenCountResponse | None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        respx.post(COUNT_URL).mock(return_value=response)
        return await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            contents=None,
            deployment={"litellm_params": {"api_key": "sk-test"}},
            request_model="openai/gpt-4o",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "expected_total"),
    [
        ({"input_tokens": 15}, 15),
        ({"input_tokens": "15"}, 15),
        ({"input_tokens": 15.0}, 15),
        ({"input_tokens": True}, 1),
        ({"input_tokens": -3}, -3),
        ({}, 0),
        ({"object": "response.input_tokens", "error": {"message": "429 rate limit"}}, 0),
        ({"input_tokens": 7, "object": "response.input_tokens", "nested": {"a": [1, None]}}, 7),
    ],
)
async def test_count_reports_upstream_input_tokens_and_keeps_the_raw_payload(
    monkeypatch: pytest.MonkeyPatch, payload: dict[str, object], expected_total: int
) -> None:
    result: Final = await _count(monkeypatch, httpx.Response(200, json=payload))

    assert result is not None
    assert repr(result.model_dump()) == repr(
        {
            "total_tokens": expected_total,
            "request_model": "openai/gpt-4o",
            "model_used": "gpt-4o",
            "tokenizer_type": "openai_api",
            "count_source": None,
            "original_response": payload,
            "error": False,
            "error_message": None,
            "status_code": None,
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rejected_count",
    [
        None,
        15.5,
        "Request timed out",
        "429 Too Many Requests",
        [15],
        [*range(403), "Request timed out"],
        {"value": 429},
    ],
)
async def test_non_integer_input_tokens_becomes_an_error_response_carrying_the_validation_message(
    monkeypatch: pytest.MonkeyPatch, rejected_count: object
) -> None:
    with pytest.raises(ValidationError) as rejection:
        TokenCountResponse.model_validate(
            {
                "total_tokens": rejected_count,
                "request_model": "openai/gpt-4o",
                "model_used": "gpt-4o",
                "tokenizer_type": "openai_api",
            }
        )

    result: Final = await _count(monkeypatch, httpx.Response(200, json={"input_tokens": rejected_count}))

    assert result is not None
    assert [error["loc"] for error in rejection.value.errors()] == [("total_tokens",)]
    assert repr(result.model_dump()) == repr(
        {
            "total_tokens": 0,
            "request_model": "openai/gpt-4o",
            "model_used": "gpt-4o",
            "tokenizer_type": "openai_api",
            "count_source": None,
            "original_response": None,
            "error": True,
            "error_message": str(rejection.value),
            "status_code": 500,
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [[*({"input_tokens": position} for position in range(403)), "429"], "input_tokens", 15, 0, False],
)
async def test_count_payload_that_is_not_an_object_becomes_an_error_response_naming_the_failed_lookup(
    monkeypatch: pytest.MonkeyPatch, payload: object
) -> None:
    with pytest.raises(AttributeError) as failed_lookup:
        operator.attrgetter("get")(payload)

    result: Final = await _count(monkeypatch, httpx.Response(200, json=payload))

    assert result is not None
    assert repr(result.model_dump()) == repr(
        {
            "total_tokens": 0,
            "request_model": "openai/gpt-4o",
            "model_used": "gpt-4o",
            "tokenizer_type": "openai_api",
            "count_source": None,
            "original_response": None,
            "error": True,
            "error_message": str(failed_lookup.value),
            "status_code": 500,
        }
    )


@pytest.mark.asyncio
async def test_null_count_payload_falls_back_to_local_counting(monkeypatch: pytest.MonkeyPatch) -> None:
    assert await _count(monkeypatch, httpx.Response(200, content=b"null")) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upstream_status", "upstream_text"),
    [(429, "rate limit exceeded"), (403, "forbidden"), (408, "Request timed out")],
)
async def test_upstream_error_status_becomes_an_error_response_with_that_status_and_text(
    monkeypatch: pytest.MonkeyPatch, upstream_status: int, upstream_text: str
) -> None:
    result: Final = await _count(monkeypatch, httpx.Response(upstream_status, text=upstream_text))

    assert result is not None
    assert repr(result.model_dump()) == repr(
        {
            "total_tokens": 0,
            "request_model": "openai/gpt-4o",
            "model_used": "gpt-4o",
            "tokenizer_type": "openai_api",
            "count_source": None,
            "original_response": None,
            "error": True,
            "error_message": upstream_text,
            "status_code": upstream_status,
        }
    )


async def _sent_count_body(
    monkeypatch: pytest.MonkeyPatch,
    messages: list[dict[str, object]],
    system: object,
    messages_format: TokenCountMessagesFormat,
    output_format: JsonValue = None,
) -> object:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 1}))
        await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-4o",
            messages=messages,
            contents=None,
            deployment={"litellm_params": {"api_key": "sk-test"}},
            request_model="openai/gpt-4o",
            system=system,
            messages_format=messages_format,
            output_format=output_format,
        )
        return json.loads(route.calls.last.request.content)


@pytest.mark.asyncio
async def test_anthropic_format_sends_the_document_image_and_tool_turns_to_the_count_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages: Final[list[dict[str, object]]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Summarize."},
                {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBE"}},
                {"type": "image", "source": {"type": "url", "url": "https://example.com/page.png"}},
            ],
        },
        {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_01", "name": "lookup", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "found"}]},
    ]

    sent: Final = await _sent_count_body(
        monkeypatch, messages, [{"type": "text", "text": "Be brief."}], messages_format="anthropic"
    )

    assert sent == {
        "model": "gpt-4o",
        "input": [
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Be brief."}]},
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Summarize."},
                    {"type": "input_file", "filename": "document.pdf", "file_data": "data:application/pdf;base64,JVBE"},
                    {"type": "input_image", "image_url": "https://example.com/page.png", "detail": "auto"},
                ],
            },
            {"type": "function_call", "call_id": "toolu_01", "name": "lookup", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "toolu_01", "output": "found"},
        ],
    }


@pytest.mark.asyncio
async def test_openai_format_keeps_the_chat_conversion(monkeypatch: pytest.MonkeyPatch) -> None:
    messages: Final[list[dict[str, object]]] = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "Summarize."}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "found"},
    ]

    sent: Final = await _sent_count_body(monkeypatch, messages, system=None, messages_format="openai")

    assert sent == {
        "model": "gpt-4o",
        "input": [
            {"role": "user", "content": "Summarize."},
            {"type": "function_call_output", "call_id": "call_1", "output": "found"},
        ],
        "instructions": "Be brief.",
    }


@pytest.mark.asyncio
async def test_anthropic_format_sends_affinity_wrapped_reasoning_unwrapped_as_inference_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrapped: Final = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("gAAAAoriginal", "deployment-1")
    messages: Final[list[dict[str, object]]] = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [
                {"type": "redacted_thinking", "data": f"litellm_encrypted_reasoning:{wrapped}"},
                {"type": "text", "text": "OK"},
            ],
        },
        {"role": "user", "content": "again"},
    ]

    sent: Final = await _sent_count_body(monkeypatch, messages, system=None, messages_format="anthropic")

    assert sent == {
        "model": "gpt-4o",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            {"type": "reasoning", "summary": [], "encrypted_content": "gAAAAoriginal"},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "OK"}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "again"}]},
        ],
    }


@pytest.mark.asyncio
async def test_anthropic_format_counts_the_structured_output_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    schema: Final[dict[str, JsonValue]] = {"type": "object", "properties": {"answer": {"type": "string"}}}

    sent: Final = await _sent_count_body(
        monkeypatch,
        [{"role": "user", "content": "Answer in JSON."}],
        system=None,
        messages_format="anthropic",
        output_format={"type": "json_schema", "schema": schema},
    )

    assert sent == {
        "model": "gpt-4o",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Answer in JSON."}]}],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "structured_output",
                "schema": {**schema, "additionalProperties": False, "required": ["answer"]},
                "strict": True,
            }
        },
    }


@pytest.mark.asyncio
async def test_anthropic_format_sends_a_replayed_web_search_result_as_its_text(monkeypatch: pytest.MonkeyPatch) -> None:
    snippet: Final = "LiteLLM ships a weekly release candidate and a stable line."
    messages: Final[list[dict[str, object]]] = [
        {"role": "user", "content": "What is new?"},
        {
            "role": "assistant",
            "content": [
                {"type": "server_tool_use", "id": "srvtoolu_01", "name": "web_search", "input": {"query": "news"}},
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_01",
                    "content": [
                        {
                            "type": "web_search_result",
                            "url": "https://docs.litellm.ai/release_notes",
                            "title": "Release notes",
                            "encrypted_content": "",
                            "snippet": snippet,
                        }
                    ],
                },
            ],
        },
        {"role": "user", "content": "Thanks."},
    ]

    sent: Final = json.dumps(await _sent_count_body(monkeypatch, messages, system=None, messages_format="anthropic"))

    assert snippet in sent
    assert "https://docs.litellm.ai/release_notes" in sent


@pytest.mark.asyncio
async def test_anthropic_format_message_without_a_role_answers_400_without_calling_openai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 1}))
        result: Final = await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-4o",
            messages=[{"role": "user", "content": "hi"}, {"content": "no role"}],
            contents=None,
            deployment={"litellm_params": {"api_key": "sk-test"}},
            request_model="openai/gpt-4o",
            messages_format="anthropic",
        )

    assert route.called is False
    assert result is not None
    assert (result.error, result.status_code, result.error_message) == (True, 400, "messages.1.role: Field required")


@pytest.mark.asyncio
async def test_openai_format_sends_a_list_system_as_its_text(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: Final = await _sent_count_body(
        monkeypatch,
        [{"role": "user", "content": "hi"}],
        system=[{"type": "text", "text": "Be brief."}, {"type": "text", "text": "Answer in English."}],
        messages_format="openai",
    )

    assert sent == {
        "model": "gpt-4o",
        "input": [{"role": "user", "content": "hi"}],
        "instructions": "Be brief.\nAnswer in English.",
    }


@pytest.mark.asyncio
async def test_openai_format_moves_a_system_prompt_over_the_length_cap_into_input_as_the_chat_bridge_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: Final = await _sent_count_body(
        monkeypatch,
        [{"role": "system", "content": OVER_CAP_RULES}, {"role": "user", "content": "hi"}],
        system=None,
        messages_format="openai",
    )

    assert sent == {
        "model": "gpt-4o",
        "input": [
            {"type": "message", "role": "system", "content": [{"type": "input_text", "text": OVER_CAP_RULES}]},
            {"role": "user", "content": "hi"},
        ],
    }


CHAT_MESSAGES: Final = ({"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"})


def _chat_deployment(configured: Mapping[str, object], model_info: Mapping[str, object]) -> dict[str, object]:
    return {
        "model_name": "qa-chat",
        "litellm_params": {"model": "openai/gpt-6.2-sol", "api_key": "<API_KEY>", **configured},
        "model_info": dict(model_info),
    }


async def _openai_format_count_body(
    monkeypatch: pytest.MonkeyPatch,
    deployment: Mapping[str, object],
    tools: tuple[Mapping[str, JsonValue], ...] = (),
    chat_params: Mapping[str, JsonValue] = MappingProxyType({}),
) -> dict[str, JsonValue]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 10}))
        await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-6.2-sol",
            messages=[dict(message) for message in CHAT_MESSAGES],
            contents=None,
            deployment=deployment,
            request_model="openai/gpt-6.2-sol",
            tools=[dict(tool) for tool in tools] or None,
            messages_format="openai",
            chat_params=chat_params,
        )
    return json.loads(route.calls.last.request.content)


def _system_turns(body: Mapping[str, JsonValue]) -> list[JsonValue]:
    sent_input: Final = body["input"]
    assert isinstance(sent_input, list)
    return [item for item in sent_input if isinstance(item, dict) and item.get("role") == "system"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "configured",
    [
        {"instructions": DEPLOYMENT_RULES},
        {"instructions": DEPLOYMENT_RULES, "truncation": "auto"},
        {"extra_body": {"instructions": DEPLOYMENT_RULES}},
        {"instructions": DEPLOYMENT_RULES, "extra_body": {"instructions": CALLER_RULES}},
        {"instructions": DEPLOYMENT_RULES, "additional_drop_params": ["instructions"]},
        {"instructions": DEPLOYMENT_RULES, "additional_drop_params": ["extra_body.instructions"]},
        {"instructions": OVER_CAP_RULES, "truncation": "auto"},
        {},
    ],
)
async def test_openai_format_count_sends_the_instructions_the_chat_to_responses_bridge_sends(
    monkeypatch: pytest.MonkeyPatch, configured: Mapping[str, object]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    deployment: Final = _chat_deployment(configured, {"mode": "responses"})
    with respx.mock:
        generation: Final = respx.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=GENERATED_RESPONSE)
        )
        await litellm.Router(model_list=[deployment], num_retries=0).acompletion(
            model="qa-chat", messages=[dict(message) for message in CHAT_MESSAGES]
        )
    generated: Final = json.loads(generation.calls.last.request.content)
    counted: Final = await _openai_format_count_body(monkeypatch, deployment)

    assert (counted.get("instructions"), _system_turns(counted)) == (
        generated.get("instructions"),
        _system_turns(generated),
    )


CHAT_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Look up the weather in a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "chat_params"),
    [("openai/gpt-6.2-sol", {}), ("openai/gpt-5.5", {"reasoning_effort": "high"})],
)
@pytest.mark.parametrize(
    "configured",
    [
        {"instructions": DEPLOYMENT_RULES},
        {"extra_body": {"instructions": DEPLOYMENT_RULES}},
        {"instructions": DEPLOYMENT_RULES, "additional_drop_params": ["instructions"]},
    ],
)
async def test_openai_format_count_sends_the_instructions_a_tool_request_takes_through_the_chat_bridge(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    chat_params: Mapping[str, JsonValue],
    configured: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    deployment: Final = _chat_deployment({"model": model, **configured}, {})
    with respx.mock:
        generation: Final = respx.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=GENERATED_RESPONSE)
        )
        await litellm.Router(model_list=[deployment], num_retries=0).acompletion(
            model="qa-chat",
            messages=[dict(message) for message in CHAT_MESSAGES],
            tools=[CHAT_WEATHER_TOOL],
            **chat_params,
        )
    generated: Final = json.loads(generation.calls.last.request.content)
    counted: Final = await _openai_format_count_body(monkeypatch, deployment, (CHAT_WEATHER_TOOL,), chat_params)

    assert (counted.get("instructions"), _system_turns(counted)) == (
        generated.get("instructions"),
        _system_turns(generated),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "tools"),
    [
        ("openai/gpt-6.2-sol", ()),
        ("openai/gpt-5.5", (CHAT_WEATHER_TOOL,)),
        ("openai/gpt-4o", (CHAT_WEATHER_TOOL,)),
    ],
)
async def test_openai_format_count_leaves_out_deployment_instructions_when_chat_goes_to_chat_completions(
    monkeypatch: pytest.MonkeyPatch, model: str, tools: tuple[Mapping[str, JsonValue], ...]
) -> None:
    with_rules: Final = await _openai_format_count_body(
        monkeypatch, _chat_deployment({"model": model, "instructions": DEPLOYMENT_RULES}, {}), tools
    )

    assert with_rules == await _openai_format_count_body(monkeypatch, _chat_deployment({"model": model}, {}), tools)


WEATHER_SCHEMA: Final[dict[str, JsonValue]] = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}
CHAT_RESPONSE_FORMATS: Final[tuple[dict[str, JsonValue], ...]] = (
    {"type": "json_schema", "json_schema": {"name": "weather", "schema": WEATHER_SCHEMA, "strict": True}},
    {"type": "json_schema", "json_schema": {"name": "weather", "schema": WEATHER_SCHEMA}},
    {
        "type": "json_schema",
        "json_schema": {
            "name": "weather",
            "description": "The weather in one city.",
            "schema": WEATHER_SCHEMA,
            "strict": True,
        },
    },
    {"type": "json_schema", "json_schema": {"schema": WEATHER_SCHEMA, "strict": True}},
    {"type": "json_schema"},
)


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", CHAT_RESPONSE_FORMATS)
async def test_openai_format_count_sends_the_text_format_the_chat_to_responses_bridge_sends(
    monkeypatch: pytest.MonkeyPatch, response_format: dict[str, JsonValue]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    deployment: Final = _chat_deployment({}, {"mode": "responses"})
    with respx.mock:
        generation: Final = respx.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=GENERATED_RESPONSE)
        )
        await litellm.Router(model_list=[deployment], num_retries=0).acompletion(
            model="qa-chat", messages=[dict(message) for message in CHAT_MESSAGES], response_format=response_format
        )
    generated: Final = json.loads(generation.calls.last.request.content)
    counted: Final = await _openai_format_count_body(
        monkeypatch, deployment, chat_params={"response_format": response_format}
    )

    assert "text" in generated
    assert counted.get("text") == generated["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", CHAT_RESPONSE_FORMATS)
async def test_openai_format_count_sends_every_response_format_field_chat_completions_sends(
    monkeypatch: pytest.MonkeyPatch, response_format: dict[str, JsonValue]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    deployment: Final = _chat_deployment({}, {})
    with respx.mock:
        chat: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=CHAT_GENERATED_RESPONSE)
        )
        await litellm.Router(model_list=[deployment], num_retries=0).acompletion(
            model="qa-chat", messages=[dict(message) for message in CHAT_MESSAGES], response_format=response_format
        )
    sent_format: Final = json.loads(chat.calls.last.request.content)["response_format"]
    counted: Final = await _openai_format_count_body(
        monkeypatch, deployment, chat_params={"response_format": response_format}
    )
    counted_text: Final = counted.get("text")
    assert isinstance(counted_text, dict)
    counted_format: Final = counted_text["format"]
    assert isinstance(counted_format, dict)

    assert counted_format == {"type": sent_format["type"], **sent_format.get("json_schema", {})}


@pytest.mark.asyncio
async def test_openai_format_count_sends_the_schema_for_a_bridged_chat_with_a_legacy_function_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_format: Final[dict[str, JsonValue]] = {
        "type": "json_schema",
        "json_schema": {"name": "weather", "schema": WEATHER_SCHEMA, "strict": True},
    }
    with respx.mock:
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 10}))
        await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-6.2-sol",
            messages=[
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "function", "name": "get_weather", "content": "cloudy"},
            ],
            contents=None,
            deployment=_chat_deployment({}, {"mode": "responses"}),
            request_model="openai/gpt-6.2-sol",
            messages_format="openai",
            chat_params={"response_format": response_format},
        )

    assert json.loads(route.calls.last.request.content).get("text") == {
        "format": {"type": "json_schema", "name": "weather", "schema": WEATHER_SCHEMA, "strict": True}
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("model_info", [{}, {"mode": "responses"}])
@pytest.mark.parametrize("response_format", [{"type": "json_object"}, {"type": "text"}])
async def test_openai_format_count_sends_no_text_format_for_a_format_that_adds_no_input_tokens(
    monkeypatch: pytest.MonkeyPatch, model_info: Mapping[str, object], response_format: dict[str, JsonValue]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 10}))
        await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-6.2-sol",
            messages=[{"role": "system", "content": "Answer in JSON."}, {"role": "user", "content": "Weather in Paris?"}],
            contents=None,
            deployment=_chat_deployment({}, model_info),
            request_model="openai/gpt-6.2-sol",
            messages_format="openai",
            chat_params={"response_format": response_format},
        )

    assert "text" not in json.loads(route.calls.last.request.content)


@pytest.mark.asyncio
@pytest.mark.parametrize("model_info", [{}, {"mode": "responses"}])
@pytest.mark.parametrize("json_schema", ["weather", None])
async def test_openai_format_count_leaves_out_a_json_schema_that_is_not_an_object(
    monkeypatch: pytest.MonkeyPatch, model_info: Mapping[str, object], json_schema: JsonValue
) -> None:
    counted: Final = await _openai_format_count_body(
        monkeypatch,
        _chat_deployment({}, model_info),
        chat_params={"response_format": {"type": "json_schema", "json_schema": json_schema}},
    )

    assert "text" not in counted


@pytest.mark.asyncio
async def test_openai_format_count_answers_an_error_for_a_responses_deployment_with_a_malformed_api_base() -> None:
    deployment: Final = _chat_deployment(
        {"api_base": "http://[bad", "instructions": DEPLOYMENT_RULES}, {"mode": "responses"}
    )

    result: Final = await OpenAITokenCounter().count_tokens(
        model_to_use="gpt-6.2-sol",
        messages=[dict(message) for message in CHAT_MESSAGES],
        contents=None,
        deployment=deployment,
        request_model="openai/gpt-6.2-sol",
        messages_format="openai",
    )

    assert result is not None and result.error


@pytest.mark.asyncio
async def test_undecodable_count_body_becomes_a_500_error_response_carrying_the_decoder_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(json.JSONDecodeError) as undecodable:
        json.loads("not json")

    result: Final = await _count(monkeypatch, httpx.Response(200, text="not json"))

    assert result is not None
    assert repr(result.model_dump()) == repr(
        {
            "total_tokens": 0,
            "request_model": "openai/gpt-4o",
            "model_used": "gpt-4o",
            "tokenizer_type": "openai_api",
            "count_source": None,
            "original_response": None,
            "error": True,
            "error_message": f"CountTokens processing error: {undecodable.value}",
            "status_code": 500,
        }
    )


MALFORMED_TEXT_BLOCKS: Final = [
    pytest.param({"type": "text", "text": None}, id="null"),
    pytest.param({"type": "text", "text": 7}, id="number"),
]


def _tool_result_turns_with(text_block: Mapping[str, object]) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "run the build"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_log", "name": "bash", "input": {"cmd": "make"}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_log",
                    "content": [{"type": "text", "text": "build ok"}, text_block, {"type": "text", "text": "done"}],
                }
            ],
        },
    ]


async def _count_tool_result_turns(
    monkeypatch: pytest.MonkeyPatch, text_block: Mapping[str, object], litellm_params: dict[str, object]
) -> tuple[TokenCountResponse | None, respx.Route]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 9}))
        result: Final = await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-4o",
            messages=_tool_result_turns_with(text_block),
            contents=None,
            deployment={"litellm_params": litellm_params},
            request_model="openai/gpt-4o",
            messages_format="anthropic",
        )
        return result, route


@pytest.mark.asyncio
@pytest.mark.parametrize("text_block", MALFORMED_TEXT_BLOCKS)
async def test_anthropic_format_malformed_tool_result_text_answers_400_without_calling_openai(
    monkeypatch: pytest.MonkeyPatch, text_block: Mapping[str, object]
) -> None:
    result, route = await _count_tool_result_turns(monkeypatch, text_block, {"api_key": "sk-test"})

    assert route.called is False
    assert result is not None
    assert (result.error, result.status_code, result.error_message) == (
        True,
        400,
        "tool_result toolu_log content.1.text: Input should be a valid string",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("text_block", MALFORMED_TEXT_BLOCKS)
async def test_anthropic_format_non_string_user_text_answers_400_without_calling_openai(
    monkeypatch: pytest.MonkeyPatch, text_block: Mapping[str, object]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 9}))
        result: Final = await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-4o",
            messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}, dict(text_block)]}],
            contents=None,
            deployment={"litellm_params": {"api_key": "sk-test"}},
            request_model="openai/gpt-4o",
            messages_format="anthropic",
        )

    assert route.called is False
    assert result is not None
    assert (result.error, result.status_code, result.error_message) == (
        True,
        400,
        "messages.0.content.1.text: Input should be a valid string",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("text_block", MALFORMED_TEXT_BLOCKS)
async def test_anthropic_format_drop_params_counts_the_tool_result_without_the_malformed_text(
    monkeypatch: pytest.MonkeyPatch, text_block: Mapping[str, object]
) -> None:
    result, route = await _count_tool_result_turns(monkeypatch, text_block, {"api_key": "sk-test", "drop_params": True})

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 9)
    sent: Final = json.loads(route.calls.last.request.content)
    assert {"type": "function_call_output", "call_id": "toolu_log", "output": "build ok\ndone"} in sent["input"]


@pytest.mark.asyncio
async def test_anthropic_format_tool_result_text_block_without_text_still_counts_as_empty_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, route = await _count_tool_result_turns(monkeypatch, {"type": "text"}, {"api_key": "sk-test"})

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 9)
    sent: Final = json.loads(route.calls.last.request.content)
    assert {"type": "function_call_output", "call_id": "toolu_log", "output": "build ok\n\ndone"} in sent["input"]


def _tool_pair(index: int) -> tuple[dict[str, object], dict[str, object]]:
    return (
        {"role": "assistant", "content": [{"type": "tool_use", "id": f"toolu_{index}", "name": "log", "input": {}}]},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": f"toolu_{index}", "content": f"log {index} " * 40}],
        },
    )


TOOL_PAIRS: Final[list[dict[str, object]]] = [
    {"role": "user", "content": "Compare the logs."},
    *chain.from_iterable(_tool_pair(index) for index in range(3)),
]


async def _count_with_edit(
    monkeypatch: pytest.MonkeyPatch, edit: dict[str, JsonValue], drop_invalid_edits: bool, system: object = None
) -> tuple[TokenCountResponse | None, respx.Route]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 9}))
        result: Final = await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-4o",
            messages=copy.deepcopy(TOOL_PAIRS),
            contents=None,
            deployment={"litellm_params": {"api_key": "sk-test"}},
            request_model="openai/gpt-4o",
            system=system,
            messages_format="anthropic",
            context_management=CountContextManagement(spec={"edits": [edit]}, drop_invalid_edits=drop_invalid_edits),
        )
        return result, route


def _sent_outputs(route: respx.Route) -> dict[str, str]:
    sent: Final = json.loads(route.calls.last.request.content)
    return {item["call_id"]: item["output"] for item in sent["input"] if item["type"] == "function_call_output"}


CLEAR_EDIT: Final[dict[str, JsonValue]] = {
    "type": "clear_tool_uses_20250919",
    "trigger": {"type": "tool_uses", "value": 1},
    "keep": {"type": "tool_uses", "value": 1},
}


@pytest.mark.asyncio
async def test_anthropic_format_counts_the_history_the_clear_edit_leaves_for_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, route = await _count_with_edit(monkeypatch, CLEAR_EDIT, drop_invalid_edits=False)

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 9)
    assert _sent_outputs(route) == {
        "toolu_0": CLEARED_TOOL_RESULT_PLACEHOLDER,
        "toolu_1": CLEARED_TOOL_RESULT_PLACEHOLDER,
        "toolu_2": "log 2 " * 40,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "system",
    [
        "Follow the policy. " * 1500,
        [{"type": "text", "text": "Follow the policy. " * 1500}],
        ["Stray.", {"type": "text", "text": "Follow the policy. " * 1500}],
    ],
    ids=["string", "blocks", "blocks_beside_a_stray_string"],
)
async def test_anthropic_format_input_tokens_trigger_counts_the_system_prompt_like_inference(
    monkeypatch: pytest.MonkeyPatch, system: object
) -> None:
    message_tokens: Final = litellm.token_counter(model="gpt-4o", messages=TOOL_PAIRS)
    trigger_between_messages_and_system: Final = message_tokens + 1000
    edit: Final[dict[str, JsonValue]] = {
        **CLEAR_EDIT,
        "trigger": {"type": "input_tokens", "value": trigger_between_messages_and_system},
    }

    _, without_system = await _count_with_edit(monkeypatch, edit, drop_invalid_edits=False)
    _, with_system = await _count_with_edit(monkeypatch, edit, drop_invalid_edits=False, system=system)

    assert _sent_outputs(without_system)["toolu_0"] == "log 0 " * 40
    assert _sent_outputs(with_system) == {
        "toolu_0": CLEARED_TOOL_RESULT_PLACEHOLDER,
        "toolu_1": CLEARED_TOOL_RESULT_PLACEHOLDER,
        "toolu_2": "log 2 " * 40,
    }


@pytest.mark.asyncio
async def test_anthropic_format_malformed_clear_edit_answers_400_without_calling_openai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, route = await _count_with_edit(
        monkeypatch, {**CLEAR_EDIT, "exclude_tools": "log"}, drop_invalid_edits=False
    )

    assert route.called is False
    assert result is not None
    assert (result.error, result.status_code) == (True, 400)
    assert "exclude_tools" in str(result.error_message)


@pytest.mark.asyncio
async def test_anthropic_format_drop_params_counts_the_clear_without_its_malformed_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, route = await _count_with_edit(monkeypatch, {**CLEAR_EDIT, "exclude_tools": "log"}, drop_invalid_edits=True)

    assert result is not None
    assert result.error is False
    assert _sent_outputs(route)["toolu_0"] == CLEARED_TOOL_RESULT_PLACEHOLDER


@pytest.mark.asyncio
async def test_count_uses_the_global_openai_key_chat_would_use(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "openai_key", "sk-from-litellm-settings")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with respx.mock:
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 9}))
        result: Final = await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            contents=None,
            deployment={"litellm_params": {}},
            request_model="openai/gpt-4o",
        )
    assert result is not None
    assert result.total_tokens == 9
    assert route.calls.last.request.headers["authorization"] == "Bearer sk-from-litellm-settings"


@pytest.mark.asyncio
async def test_count_sends_the_global_key_only_to_the_global_api_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "openai_key", "sk-private-gateway")
    monkeypatch.setattr(litellm, "api_base", "https://gateway.internal.example/v1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with respx.mock:
        route: Final = respx.post("https://gateway.internal.example/v1/responses/input_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 4})
        )
        result: Final = await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            contents=None,
            deployment={"litellm_params": {}},
            request_model="openai/gpt-4o",
        )
    assert result is not None
    assert result.total_tokens == 4
    assert route.calls.last.request.headers["authorization"] == "Bearer sk-private-gateway"


_KEEP_ALL: Final = DropPolicy(drop_params=False, additional_drop_params=frozenset())
_ANSWER_FORMAT: Final[dict[str, object]] = {
    "format": {"type": "json_schema", "name": "answer", "schema": {"type": "object", "properties": {}}}
}
_STORED_PROMPT: Final[dict[str, object]] = {"id": "pmpt_abc", "variables": {"city": "Paris"}}
_CALLER_BODY: Final[dict[str, object]] = {
    "model": "my-gpt",
    "input": "hi",
    "text": _ANSWER_FORMAT,
    "prompt": _STORED_PROMPT,
    "max_output_tokens": "lots",
    "metadata": {"run": "nightly"},
    "drop_params": False,
    "additional_drop_params": [],
    "timeout": 30,
    "extra_headers": {"x-trace": "1"},
    "disable_fallbacks": True,
    "spend_logs_metadata": {"team": "search"},
    "mock_testing_fallbacks": True,
}


async def _native_count(
    monkeypatch: pytest.MonkeyPatch, request: Mapping[str, object], policy: DropPolicy, response: httpx.Response
) -> tuple[TokenCountResponse | None, object]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        route: Final = respx.post(COUNT_URL).mock(return_value=response)
        result: Final = await OpenAITokenCounter().count_responses_request(
            model_to_use="gpt-4o",
            request=request,
            policy=policy,
            deployment={"litellm_params": {"api_key": "sk-test"}},
            request_model="my-gpt",
        )
        return result, json.loads(route.calls.last.request.content)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("policy", "expected_sent"),
    [
        pytest.param(
            _KEEP_ALL,
            {
                "model": "gpt-4o",
                "input": "hi",
                "text": _ANSWER_FORMAT,
                "prompt": _STORED_PROMPT,
                "max_output_tokens": "lots",
            },
            id="keeps-responses-fields",
        ),
        pytest.param(
            DropPolicy(drop_params=True, additional_drop_params=frozenset()),
            {"model": "gpt-4o", "input": "hi", "text": _ANSWER_FORMAT, "prompt": _STORED_PROMPT},
            id="drop-params-keeps-count-fields",
        ),
        pytest.param(
            DropPolicy(drop_params=False, additional_drop_params=frozenset({"text"})),
            {"model": "gpt-4o", "input": "hi", "prompt": _STORED_PROMPT, "max_output_tokens": "lots"},
            id="additional-drop-params",
        ),
    ],
)
async def test_native_count_sends_the_callers_body_without_litellm_fields(
    monkeypatch: pytest.MonkeyPatch, policy: DropPolicy, expected_sent: dict[str, object]
) -> None:
    result, sent = await _native_count(
        monkeypatch, _CALLER_BODY, policy, httpx.Response(200, json={"input_tokens": 76})
    )

    assert sent == expected_sent
    assert result is not None
    assert (result.total_tokens, result.model_used, result.error) == (76, "gpt-4o", False)


@pytest.mark.asyncio
async def test_native_count_restores_provider_ids_on_a_copy_of_the_callers_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrapped: Final = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("gAAAAoriginal", "deployment-1")
    request: Final[dict[str, object]] = {
        "model": "my-gpt",
        "previous_response_id": ResponsesAPIRequestUtils._build_responses_api_response_id(
            "openai", "deployment-1", "resp_original"
        ),
        "input": [
            {"type": "reasoning", "summary": [], "encrypted_content": wrapped},
            {"role": "user", "content": "again"},
        ],
    }
    before: Final = copy.deepcopy(request)

    _, sent = await _native_count(monkeypatch, request, _KEEP_ALL, httpx.Response(200, json={"input_tokens": 1}))

    assert sent == {
        "model": "gpt-4o",
        "previous_response_id": "resp_original",
        "input": [
            {"type": "reasoning", "summary": [], "encrypted_content": "gAAAAoriginal"},
            {"role": "user", "content": "again"},
        ],
    }
    assert request == before


@pytest.mark.asyncio
async def test_native_count_answers_openais_rejection_with_its_status_and_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rejection: Final = json.dumps({"error": {"message": "Unknown parameter: 'max_output_tokens'."}})

    result, _ = await _native_count(monkeypatch, _CALLER_BODY, _KEEP_ALL, httpx.Response(400, text=rejection))

    assert result is not None
    assert (result.error, result.status_code, result.error_message) == (True, 400, rejection)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested", "policy"),
    [
        ({"extra_body": {"instructions": CALLER_RULES}}, _KEEP_ALL),
        ({"instructions": "Be kind.", "extra_body": {"instructions": CALLER_RULES}}, _KEEP_ALL),
        (
            {"extra_body": {"instructions": CALLER_RULES}, "additional_drop_params": ["instructions"]},
            DropPolicy(drop_params=False, additional_drop_params=frozenset({"instructions"})),
        ),
        (
            {"instructions": CALLER_RULES, "additional_drop_params": ["instructions"]},
            DropPolicy(drop_params=False, additional_drop_params=frozenset({"instructions"})),
        ),
    ],
)
async def test_native_count_sends_the_instructions_responses_generation_sends(
    monkeypatch: pytest.MonkeyPatch, requested: Mapping[str, JsonValue], policy: DropPolicy
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        generation: Final = respx.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=GENERATED_RESPONSE)
        )
        await litellm.aresponses(model="openai/gpt-4o", input="hi", api_key="<API_KEY>", **requested)
    generated: Final = json.loads(generation.calls.last.request.content)

    _, sent = await _native_count(
        monkeypatch,
        {"model": "my-gpt", "input": "hi", **requested},
        policy,
        httpx.Response(200, json={"input_tokens": 1}),
    )

    assert isinstance(sent, dict)
    assert sent.get("instructions") == generated.get("instructions")


PERSISTENT_REASONING: Final = {"experimental": {"persistent": {"deadline": "24h"}}}
PERSISTENT_TURN_RESPONSE: Final = {
    "id": "resp_persistent",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "gpt-6.3-astra",
    "output": [
        {"type": "reasoning_deadline", "id": "rd_1", "deadline": "2026-12-16T16:00:00Z", "reason": "activated"},
        {"type": "current_time_reminder", "id": "ctr_1", "current_time": "2026-12-15T16:00:00Z"},
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAAA_blob"},
        {
            "id": "msg_persistent",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Blue", "annotations": []}],
        },
    ],
    "usage": {"input_tokens": 280, "output_tokens": 1, "total_tokens": 281},
}
FIRST_QUESTION: Final = {"role": "user", "content": "What colour is the sky?"}


def _persistent_router(configured: Mapping[str, object]) -> litellm.Router:
    params: Final = {"model": "openai/gpt-6.3-astra", "api_key": "<API_KEY>", **configured}
    return litellm.Router(model_list=[{"model_name": "astra", "litellm_params": params}], num_retries=0)


async def _persistent_conversation(with_history: bool) -> list[dict[str, object]]:
    if not with_history:
        return [FIRST_QUESTION]
    with respx.mock:
        respx.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=PERSISTENT_TURN_RESPONSE)
        )
        answer: Final = await _persistent_router({"reasoning_effort": PERSISTENT_REASONING}).aanthropic_messages(
            model="astra", max_tokens=64, messages=[FIRST_QUESTION]
        )
    assert isinstance(answer, dict)
    return [FIRST_QUESTION, {"role": "assistant", "content": answer["content"]}, {"role": "user", "content": "Again?"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "with_history"),
    [
        pytest.param({"reasoning_effort": PERSISTENT_REASONING}, False, id="persistent-first-turn"),
        pytest.param({"reasoning_effort": PERSISTENT_REASONING}, True, id="persistent-history"),
        pytest.param({}, True, id="persistent-history-on-a-deployment-without-it"),
        pytest.param(
            {"model": "openai/gpt-6.2-astra", "reasoning_effort": PERSISTENT_REASONING, "drop_params": True},
            False,
            id="persistent-dropped-for-a-model-without-it",
        ),
        pytest.param(
            {"reasoning_effort": PERSISTENT_REASONING, "additional_drop_params": ["reasoning_effort.experimental"]},
            False,
            id="persistent-dropped-by-additional-drop-params",
        ),
        pytest.param(
            {"reasoning_effort": PERSISTENT_REASONING, "additional_drop_params": ["reasoning_effort"]},
            True,
            id="persistent-history-dropped-by-its-param-name",
        ),
        pytest.param(
            {"reasoning_effort": PERSISTENT_REASONING, "additional_drop_params": ["reasoning"]},
            True,
            id="persistent-history-dropped-by-the-responses-field-name",
        ),
    ],
)
async def test_count_sends_the_persistent_reasoning_setup_messages_generation_sends(
    monkeypatch: pytest.MonkeyPatch, configured: Mapping[str, object], with_history: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    messages: Final = await _persistent_conversation(with_history)
    with respx.mock:
        generation: Final = respx.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=PERSISTENT_TURN_RESPONSE)
        )
        await _persistent_router(configured).aanthropic_messages(model="astra", max_tokens=64, messages=messages)
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 280}))
        deployed: Final = {"model": "openai/gpt-6.3-astra", "api_key": "<API_KEY>", **configured}
        result: Final = await OpenAITokenCounter().count_tokens(
            model_to_use=str(deployed["model"]).removeprefix("openai/"),
            messages=messages,
            contents=None,
            deployment={"litellm_params": deployed},
            request_model=str(deployed["model"]),
            messages_format="anthropic",
        )
    generated: Final = json.loads(generation.calls.last.request.content)
    counted: Final = json.loads(route.calls.last.request.content)

    assert result is not None and (result.total_tokens, result.error) == (280, False)
    assert {field: counted.get(field) or None for field in ("input", "tools", "reasoning")} == {
        field: generated.get(field) or None for field in ("input", "tools", "reasoning")
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "policy", "caller_body"),
    [
        pytest.param(
            {"reasoning_effort": PERSISTENT_REASONING},
            _KEEP_ALL,
            {
                "model": "astra",
                "input": [FIRST_QUESTION, *PERSISTENT_TURN_RESPONSE["output"], {"role": "user", "content": "Again?"}],
                "reasoning": {"effort": "high"},
            },
            id="persistent-history",
        ),
        pytest.param(
            {"model": "openai/gpt-6.2-astra", "reasoning_effort": PERSISTENT_REASONING, "drop_params": True},
            DropPolicy(drop_params=True, additional_drop_params=frozenset()),
            {"model": "astra", "input": [FIRST_QUESTION]},
            id="persistent-dropped-for-a-model-without-it",
        ),
        pytest.param(
            {"model": "openai/gpt-6.2-astra", "drop_params": True},
            DropPolicy(drop_params=True, additional_drop_params=frozenset()),
            {
                "model": "astra",
                "input": [FIRST_QUESTION],
                "reasoning": PERSISTENT_REASONING,
                "tools": [{"type": "clock"}],
            },
            id="request-persistent-dropped-for-a-model-without-it",
        ),
        pytest.param(
            {"reasoning_effort": PERSISTENT_REASONING, "additional_drop_params": ["reasoning_effort.experimental"]},
            DropPolicy(drop_params=False, additional_drop_params=frozenset({"reasoning_effort.experimental"})),
            {"model": "astra", "input": [FIRST_QUESTION]},
            id="persistent-dropped-by-additional-drop-params",
        ),
        pytest.param(
            {"reasoning_effort": PERSISTENT_REASONING},
            DropPolicy(drop_params=False, additional_drop_params=frozenset({"reasoning_effort"})),
            {"model": "astra", "input": [FIRST_QUESTION], "additional_drop_params": ["reasoning_effort"]},
            id="persistent-dropped-by-the-requests-additional-drop-params",
        ),
        pytest.param(
            {"reasoning_effort": PERSISTENT_REASONING},
            _KEEP_ALL,
            {"model": "astra", "input": [FIRST_QUESTION], "reasoning_effort": None},
            id="persistent-cleared-by-a-null-reasoning-effort",
        ),
        pytest.param(
            {"reasoning_effort": PERSISTENT_REASONING, "extra_body": {"reasoning": {"effort": "low"}}},
            _KEEP_ALL,
            {"model": "astra", "input": [FIRST_QUESTION], "extra_body": {"prompt_cache_key": "count-cache"}},
            id="client-extra-body-replaces-the-deployments-reasoning",
        ),
        pytest.param(
            {"reasoning_effort": PERSISTENT_REASONING, "extra_body": {"reasoning": None}},
            _KEEP_ALL,
            {"model": "astra", "input": [FIRST_QUESTION], "extra_body": {}},
            id="client-extra-body-replaces-the-deployments-null-reasoning",
        ),
        pytest.param(
            {},
            DropPolicy(drop_params=False, additional_drop_params=frozenset({"reasoning.experimental.persistent"})),
            {
                "model": "astra",
                "input": [FIRST_QUESTION],
                "reasoning": {"summary": "auto", **PERSISTENT_REASONING},
                "tools": [{"type": "clock"}],
                "additional_drop_params": ["reasoning.experimental.persistent"],
            },
            id="client-persistent-reasoning-dropped-below-the-experimental-field-by-the-request",
        ),
        pytest.param(
            {"additional_drop_params": ["reasoning.experimental"]},
            DropPolicy(drop_params=False, additional_drop_params=frozenset({"reasoning.experimental"})),
            {
                "model": "astra",
                "input": [FIRST_QUESTION],
                "reasoning": {"summary": "auto", **PERSISTENT_REASONING},
                "tools": [{"type": "clock"}],
            },
            id="client-persistent-reasoning-dropped-below-the-reasoning-field-by-the-deployment",
        ),
    ],
)
async def test_native_count_sends_the_persistent_reasoning_setup_responses_generation_sends(
    monkeypatch: pytest.MonkeyPatch,
    configured: Mapping[str, object],
    policy: DropPolicy,
    caller_body: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    counted, generated = await _native_count_and_generation(configured, policy, caller_body)

    assert {field: counted.get(field) for field in ("input", "tools", "reasoning")} == {
        field: generated.get(field) for field in ("input", "tools", "reasoning")
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "policy", "caller_body"),
    [
        pytest.param(
            {"reasoning_effort": PERSISTENT_REASONING, "additional_drop_params": ["reasoning.experimental.persistent"]},
            DropPolicy(drop_params=False, additional_drop_params=frozenset({"reasoning.experimental.persistent"})),
            {
                "model": "astra",
                "input": [FIRST_QUESTION, *PERSISTENT_TURN_RESPONSE["output"], {"role": "user", "content": "Again?"}],
            },
            id="persistent-history-dropped-below-the-experimental-field",
        ),
        pytest.param(
            {"reasoning_effort": PERSISTENT_REASONING},
            DropPolicy(
                drop_params=False, additional_drop_params=frozenset({"reasoning_effort.experimental.persistent"})
            ),
            {
                "model": "astra",
                "input": [FIRST_QUESTION, *PERSISTENT_TURN_RESPONSE["output"], {"role": "user", "content": "Again?"}],
                "additional_drop_params": ["reasoning_effort.experimental.persistent"],
            },
            id="persistent-history-dropped-below-the-experimental-field-by-the-request",
        ),
    ],
)
async def test_native_count_sends_no_persistent_setup_once_a_drop_path_turns_persistent_reasoning_off(
    monkeypatch: pytest.MonkeyPatch,
    configured: Mapping[str, object],
    policy: DropPolicy,
    caller_body: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    counted, generated = await _native_count_and_generation(configured, policy, caller_body)

    assert counted["input"] == generated["input"] == caller_body["input"]
    assert "tools" not in counted and "tools" not in generated


async def _native_count_and_generation(
    configured: Mapping[str, object], policy: DropPolicy, caller_body: Mapping[str, object]
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    with respx.mock:
        generation: Final = respx.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=PERSISTENT_TURN_RESPONSE)
        )
        await _persistent_router(configured).aresponses(**caller_body)
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 457}))
        deployed: Final = {"model": "openai/gpt-6.3-astra", "api_key": "<API_KEY>", **configured}
        result: Final = await OpenAITokenCounter().count_responses_request(
            model_to_use=str(deployed["model"]).removeprefix("openai/"),
            request=caller_body,
            policy=policy,
            deployment={"litellm_params": deployed},
            request_model="astra",
        )
    assert result is not None and (result.total_tokens, result.error) == (457, False)
    return json.loads(route.calls.last.request.content), json.loads(generation.calls.last.request.content)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "caller_body"),
    [
        pytest.param(
            {"reasoning_effort": PERSISTENT_REASONING},
            {"model": "astra", "input": [FIRST_QUESTION], "reasoning_effort": "high"},
            id="client-reasoning-effort",
        ),
        pytest.param(
            {"reasoning_effort": PERSISTENT_REASONING},
            {"model": "astra", "input": [FIRST_QUESTION], "extra_body": {"reasoning": {"effort": "low"}}},
            id="client-extra-body-reasoning",
        ),
        pytest.param(
            {"reasoning_effort": PERSISTENT_REASONING},
            {"model": "astra", "input": [FIRST_QUESTION], "extra_body": {"reasoning": {"summary": "auto"}}},
            id="client-extra-body-reasoning-summary",
        ),
    ],
)
async def test_native_count_leaves_out_the_persistent_setup_a_client_reasoning_replaces(
    monkeypatch: pytest.MonkeyPatch, configured: Mapping[str, object], caller_body: Mapping[str, object]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    deployed: Final = {"model": "openai/gpt-6.3-astra", "api_key": "<API_KEY>", **configured}
    with respx.mock:
        generation: Final = respx.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=PERSISTENT_TURN_RESPONSE)
        )
        await _persistent_router(configured).aresponses(**caller_body)
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 12}))
        await OpenAITokenCounter().count_responses_request(
            model_to_use="gpt-6.3-astra",
            request=caller_body,
            policy=_KEEP_ALL,
            deployment={"litellm_params": deployed},
            request_model="astra",
        )
    generated: Final = json.loads(generation.calls.last.request.content)
    counted: Final = json.loads(route.calls.last.request.content)

    assert {field: counted.get(field) for field in ("input", "tools")} == {
        field: generated.get(field) for field in ("input", "tools")
    }
    assert counted.get("reasoning") in (None, generated.get("reasoning"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("opening", "sends_full_message"),
    [
        pytest.param((), True, id="full-message-history"),
        pytest.param((), False, id="text-only-history"),
        pytest.param(({"role": "developer", "content": "Answer in one word."},), True, id="developer-message"),
    ],
)
@pytest.mark.parametrize(
    "client_fields",
    [
        pytest.param({}, id="no-drop-list"),
        pytest.param({"additional_drop_params": ["reasoning"]}, id="drops-a-name-chat-does-not-send"),
        pytest.param({"additional_drop_params": ["reasoning_effort"]}, id="drops-reasoning-effort"),
    ],
)
async def test_count_sends_the_persistent_reasoning_history_chat_generation_sends(
    monkeypatch: pytest.MonkeyPatch,
    opening: tuple[dict[str, str], ...],
    sends_full_message: bool,
    client_fields: dict[str, object],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = _persistent_router({})
    with respx.mock:
        respx.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=PERSISTENT_TURN_RESPONSE)
        )
        answer: Final = await router.acompletion(
            model="astra", messages=[*opening, FIRST_QUESTION], reasoning_effort=PERSISTENT_REASONING
        )
    reply: Final = json.loads(answer.choices[0].message.model_dump_json(exclude_none=True))
    messages: Final = [
        *opening,
        FIRST_QUESTION,
        reply if sends_full_message else {"role": "assistant", "content": reply["content"]},
        {"role": "user", "content": "Again?"},
    ]
    with respx.mock:
        generation: Final = respx.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=PERSISTENT_TURN_RESPONSE)
        )
        await router.acompletion(
            model="astra", messages=messages, reasoning_effort=PERSISTENT_REASONING, **client_fields
        )
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 610}))
        result: Final = await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-6.3-astra",
            messages=messages,
            contents=None,
            deployment={"litellm_params": {"model": "openai/gpt-6.3-astra", "api_key": "<API_KEY>"}},
            request_model="openai/gpt-6.3-astra",
            chat_params={"reasoning_effort": PERSISTENT_REASONING, **client_fields},
        )
    generated: Final = json.loads(generation.calls.last.request.content)
    counted: Final = json.loads(route.calls.last.request.content)

    assert result is not None and (result.total_tokens, result.error) == (610, False)
    assert {field: counted.get(field) for field in ("input", "instructions", "tools", "reasoning")} == {
        field: generated.get(field) for field in ("input", "instructions", "tools", "reasoning")
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("messages", "counted_input"),
    [
        pytest.param(
            [
                {"role": "user", "content": "Say hi"},
                {"role": "assistant", "content": None},
                {"role": "user", "content": "Say hi again"},
            ],
            [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say hi"}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": ""}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say hi again"}]},
            ],
            id="assistant-turn-with-null-content",
        ),
        pytest.param(
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "describe this"}, {"type": "image_url", "image_url": {}}],
                }
            ],
            None,
            id="image-part-without-a-url",
        ),
        pytest.param(
            [
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "function", "name": "get_weather", "content": "sunny"},
                {"role": "user", "content": "thanks"},
            ],
            None,
            id="legacy-function-role",
        ),
    ],
)
async def test_bridged_chat_count_still_counts_the_messages_it_counted_before_persistent_reasoning(
    monkeypatch: pytest.MonkeyPatch,
    messages: list[dict[str, object]],
    counted_input: list[dict[str, object]] | None,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        route: Final = respx.post(COUNT_URL).mock(return_value=httpx.Response(200, json={"input_tokens": 25}))
        result: Final = await OpenAITokenCounter().count_tokens(
            model_to_use="gpt-5.3-codex",
            messages=messages,
            contents=None,
            deployment={"litellm_params": {"model": "openai/gpt-5.3-codex", "api_key": "<API_KEY>"}},
            request_model="openai/gpt-5.3-codex",
        )

    assert result is not None and (result.total_tokens, result.error) == (25, False)
    sent: Final = json.loads(route.calls.last.request.content)
    assert all(item.get("role") in ("user", "assistant") for item in sent["input"])
    if counted_input is not None:
        assert sent["input"] == counted_input
