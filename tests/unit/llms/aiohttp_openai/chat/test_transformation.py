from typing import Final
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import ClientResponse
from pydantic import TypeAdapter, ValidationError

from litellm.llms.aiohttp_openai.chat.transformation import AiohttpOpenAIChatConfig
from litellm.types.utils import ModelResponse


async def _transform(body: object, *, requested_tier: str | None = None) -> ModelResponse:
    raw_response: Final = Mock(spec=ClientResponse)
    raw_response.json = AsyncMock(return_value=body)
    return await AiohttpOpenAIChatConfig().transform_response(
        model="gpt-4o",
        raw_response=raw_response,
        model_response=ModelResponse(),
        logging_obj=Mock(),
        request_data={},
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"service_tier": requested_tier} if requested_tier is not None else {},
        litellm_params={},
        encoding=None,
    )


async def test_transform_response_copies_the_openai_body_onto_the_model_response():
    response = await _transform(
        {
            "id": "chatcmpl-1",
            "created": 1700000000,
            "model": "gpt-4o-2024",
            "object": "chat.completion",
            "system_fingerprint": "fp_1",
            "choices": [
                {"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": "Hi"}},
                {
                    "index": 1,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
                        ],
                    },
                },
            ],
        }
    )

    assert response.id == "chatcmpl-1"
    assert response.created == 1700000000
    assert response.model == "gpt-4o-2024"
    assert response.object == "chat.completion"
    assert response.system_fingerprint == "fp_1"
    assert [(choice.index, choice.finish_reason, choice.message.content) for choice in response.choices] == [
        (0, "length", "Hi"),
        (1, "tool_calls", None),
    ]
    assert response.choices[1].message.tool_calls[0].function.name == "lookup"


async def test_transform_response_fills_choice_defaults_for_an_empty_choice():
    response = await _transform({"choices": [{}]})

    assert [(choice.index, choice.finish_reason, choice.message.role) for choice in response.choices] == [
        (0, "stop", "assistant")
    ]
    assert response.id is None


async def test_transform_response_returns_no_choices_for_an_empty_choices_list():
    response = await _transform({"id": "chatcmpl-1", "choices": []})

    assert response.choices == []
    assert response.id == "chatcmpl-1"


@pytest.mark.parametrize(
    "body",
    [
        {"id": "chatcmpl-1"},
        {"choices": None},
        {"choices": 7},
        {"choices": "secret-completion"},
        {"choices": {"message": "secret-completion"}},
        {"choices": ["secret-completion"]},
        {"choices": [{"index": 0}, ["secret-completion"]]},
    ],
)
async def test_transform_response_rejects_choices_that_are_not_a_list_of_objects_without_echoing_them(body: object):
    with pytest.raises(ValidationError) as exc_info:
        await _transform(body)

    assert "secret-completion" not in str(exc_info.value)


async def test_transform_response_rejects_a_choice_whose_message_is_not_an_object():
    with pytest.raises(ValidationError, match="validation error for Choices"):
        await _transform({"choices": [{"message": "text"}]})


@pytest.mark.parametrize("tier", ("flex", "priority", "default", "custom-tier", None))
async def test_transform_response_serializes_served_tier_instead_of_requested_tier(tier: str | None) -> None:
    response: Final = await _transform(
        {"id": "chatcmpl-1", "choices": [{}], "service_tier": tier}, requested_tier="auto"
    )
    serialized: Final = TypeAdapter(dict[str, object]).validate_json(response.model_dump_json())

    assert serialized["service_tier"] == tier


async def test_transform_response_does_not_invent_a_served_tier_when_omitted() -> None:
    response: Final = await _transform({"id": "chatcmpl-1", "choices": [{}]}, requested_tier="flex")
    serialized: Final = TypeAdapter(dict[str, object]).validate_json(response.model_dump_json())

    assert "service_tier" not in serialized


_CHOICES: Final = [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi"}}]


async def test_transform_response_forwards_the_provider_usage_with_its_token_details() -> None:
    provider_usage: Final = {
        "completion_tokens": 50,
        "prompt_tokens": 1095,
        "total_tokens": 1145,
        "prompt_tokens_details": {"cached_tokens": 1088},
        "completion_tokens_details": {"reasoning_tokens": 4},
    }

    response: Final = await _transform({"id": "chatcmpl-1", "choices": _CHOICES, "usage": provider_usage})
    serialized: Final = TypeAdapter(dict[str, object]).validate_json(response.model_dump_json(exclude_none=True))

    assert serialized["usage"] == provider_usage


async def test_transform_response_forwards_usage_together_with_the_served_tier() -> None:
    response: Final = await _transform(
        {
            "id": "chatcmpl-1",
            "choices": _CHOICES,
            "service_tier": "flex",
            "usage": {"completion_tokens": 2, "prompt_tokens": 3, "total_tokens": 5},
        }
    )
    serialized: Final = TypeAdapter(dict[str, object]).validate_json(response.model_dump_json(exclude_none=True))

    assert serialized["service_tier"] == "flex"
    assert serialized["usage"] == {"completion_tokens": 2, "prompt_tokens": 3, "total_tokens": 5}


async def test_transform_response_reads_null_token_counts_as_zero() -> None:
    response: Final = await _transform(
        {
            "id": "chatcmpl-1",
            "choices": _CHOICES,
            "usage": {"completion_tokens": None, "prompt_tokens": None, "total_tokens": None},
        }
    )
    serialized: Final = TypeAdapter(dict[str, object]).validate_json(response.model_dump_json(exclude_none=True))

    assert serialized["usage"] == {"completion_tokens": 0, "prompt_tokens": 0, "total_tokens": 0}


@pytest.mark.parametrize("body", [{"id": "chatcmpl-1", "choices": _CHOICES}, {"choices": _CHOICES, "usage": None}])
async def test_transform_response_reports_no_usage_when_the_provider_sends_none(body: object) -> None:
    response: Final = await _transform(body)

    assert "usage" not in response.model_dump()
