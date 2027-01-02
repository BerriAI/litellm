import asyncio
import importlib
import json
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Final

import pytest

import litellm
from litellm.constants import RESPONSE_FORMAT_TOOL_NAME
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import LiteLLMResponseObjectHandler, convert_to_model_response_object, convert_to_streaming_response, handle_invalid_parallel_tool_calls, safe_convert_created_field, should_convert_tool_call_to_json_mode
from litellm.types.utils import ChatCompletionMessageCustomToolCall, ChatCompletionMessageToolCall, Choices, CompletionTokensDetailsWrapper, Function, ImageObject, ImageResponse, Message, ModelResponse, PromptTokensDetailsWrapper, Usage
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome

FIXED_TIME: Final[datetime] = datetime(2025, 1, 1, 12, 0, 0)


@pytest.mark.parametrize("cached_fields", [{}, {"cached_tokens": None}, {"cached_tokens": 0}, {"cached_tokens": 6}])
@pytest.mark.parametrize("convert", [False, True])
def test_image_response_null_cached_tokens_match_absent(cached_fields: dict[str, int | None], convert: bool) -> None:
    payload: Final = {
        "created": 1700000000,
        "data": [{"b64_json": "AA=="}],
        "usage": {
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30,
            "input_tokens_details": {"text_tokens": 4, "image_tokens": 6, **cached_fields},
        },
    }
    response: Final = (
        LiteLLMResponseObjectHandler.convert_to_image_response(payload) if convert else ImageResponse(**payload)
    )
    assert response.usage is not None
    assert response.usage.input_tokens_details.model_dump() == {
        "text_tokens": 4,
        "image_tokens": 6,
        "cached_tokens": cached_fields.get("cached_tokens") or 0,
        "cached_tokens_details": None,
    }
    assert response.data[0].b64_json == "AA=="


@pytest.mark.parametrize(
    ("details", "expected_image_tokens", "expected_text_tokens"),
    [
        ({}, 0, 0),
        ({"image_tokens": None, "text_tokens": None}, 0, 0),
        ({"text_tokens": 168}, 0, 168),
        ({"image_tokens": 50, "text_tokens": None}, 50, 0),
    ],
)
@pytest.mark.parametrize("build", ["construct", "convert", "convert_into_existing_response"])
def test_image_response_accepts_empty_or_partial_input_tokens_details(
    details: dict[str, int | None],
    expected_image_tokens: int,
    expected_text_tokens: int,
    build: str,
) -> None:
    payload: Final = {
        "created": 1700000000,
        "data": [{"url": "https://example.com/image.png"}],
        "usage": {"input_tokens": 168, "output_tokens": 439, "total_tokens": 607, "input_tokens_details": details},
    }
    response: Final = (
        ImageResponse(**payload)
        if build == "construct"
        else convert_to_model_response_object(
            response_object=payload,
            model_response_object=ImageResponse() if build == "convert_into_existing_response" else None,
            response_type="image_generation",
        )
    )
    assert isinstance(response, ImageResponse)
    assert response.data[0].url == "https://example.com/image.png"
    assert response.usage is not None
    assert response.usage.input_tokens == 168
    assert response.usage.input_tokens_details.image_tokens == expected_image_tokens
    assert response.usage.input_tokens_details.text_tokens == expected_text_tokens


def test_reused_ollama_ids_have_distinct_response_and_spend_ids() -> None:
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    body: Final = {
        "id": "chatcmpl-0",
        "system_fingerprint": "fp_ollama",
        "model": "gpt-oss:20b",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        "provider_specific_fields": {"extra": "preserved"},
    }
    responses: Final = [
        convert_to_model_response_object(response_object=body, model_response_object=ModelResponse()) for _ in range(2)
    ]
    assert len({response.id for response in responses}) == 2
    for response in responses:
        assert response.id != "chatcmpl-0"
        assert response.provider_specific_fields == {"extra": "preserved", "original_response_id": "chatcmpl-0"}
        logged: Final = get_logging_payload(
            kwargs={"call_type": "acompletion", "litellm_call_id": "same-client-call-id", "response_cost": 0.01},
            response_obj=response,
            start_time=FIXED_TIME,
            end_time=FIXED_TIME,
        )
        assert logged["request_id"] == response.id
        reparsed: Final = convert_to_model_response_object(
            response_object=response.model_dump(), model_response_object=ModelResponse()
        )
        assert reparsed.id == response.id
    assert body["id"] == "chatcmpl-0"
    assert body["provider_specific_fields"] == {"extra": "preserved"}


@pytest.mark.parametrize("fingerprint", [None, "fp_openai", "fp_ollama_other"])
def test_non_ollama_fingerprints_keep_provider_response_ids(fingerprint: str | None) -> None:
    response: Final = convert_to_model_response_object(
        response_object={
            "id": "chatcmpl-0",
            "system_fingerprint": fingerprint,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}],
        },
        model_response_object=ModelResponse(),
    )
    assert response.id == "chatcmpl-0"
    assert response.model_dump().get("provider_specific_fields") is None


OPENAI_CUSTOM_TOOL_CALL_RESPONSE = {
    "id": "chatcmpl-abc",
    "created": 1784657740,
    "model": "gpt-5.6",
    "object": "chat.completion",
    "choices": [
        {
            "finish_reason": "tool_calls",
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_njxQ",
                        "type": "custom",
                        "custom": {
                            "name": "ApplyPatch",
                            "input": "*** Begin Patch\n*** Update File: main.py\n@@\n+def hello():\n+    print(\"Hello\")\n*** End Patch\n",
                        },
                    }
                ],
                "refusal": None,
                "annotations": [],
            },
        }
    ],
    "usage": {"completion_tokens": 10, "prompt_tokens": 5, "total_tokens": 15},
}


def test_safe_convert_created_field_preserves_large_integer_precision():
    created_value = 2**53 + 1

    assert safe_convert_created_field(created_value) == created_value


def test_safe_convert_created_field_accepts_float_convertible_non_strings():
    class FloatConvertible:
        def __float__(self) -> float:
            return 1.5

    assert safe_convert_created_field(FloatConvertible()) == 1


def test_convert_openai_custom_tool_call_response():
    result = convert_to_model_response_object(
        response_object=OPENAI_CUSTOM_TOOL_CALL_RESPONSE,
        model_response_object=ModelResponse(),
        response_type="completion",
    )
    tool_calls = result.choices[0].message.tool_calls
    assert len(tool_calls) == 1
    assert isinstance(tool_calls[0], ChatCompletionMessageCustomToolCall)
    dumped = tool_calls[0].model_dump()
    assert dumped == OPENAI_CUSTOM_TOOL_CALL_RESPONSE["choices"][0]["message"]["tool_calls"][0]
    assert result.choices[0].finish_reason == "tool_calls"


def test_should_convert_tool_call_to_json_mode_ignores_custom_tool_call():
    custom_tool_call = ChatCompletionMessageCustomToolCall(
        id="call_c",
        custom={"name": "ApplyPatch", "input": "patch"},
    )
    assert (
        should_convert_tool_call_to_json_mode(
            tool_calls=[custom_tool_call],
            convert_tool_call_to_json_mode=True,
        )
        is False
    )


def test_should_convert_tool_call_to_json_mode_still_matches_response_format_tool():
    response_format_call = ChatCompletionMessageToolCall(
        id="call_f",
        type="function",
        function=Function(name=RESPONSE_FORMAT_TOOL_NAME, arguments='{"answer": 4}'),
    )
    assert (
        should_convert_tool_call_to_json_mode(
            tool_calls=[response_format_call],
            convert_tool_call_to_json_mode=True,
        )
        is True
    )


def test_handle_invalid_parallel_tool_calls_skips_custom_tool_calls():
    custom_tool_call = ChatCompletionMessageCustomToolCall(
        id="call_c",
        custom={"name": "ApplyPatch", "input": "patch"},
    )
    function_tool_call = ChatCompletionMessageToolCall(
        id="call_f",
        type="function",
        function=Function(name="get_weather", arguments='{"city": "SF"}'),
    )
    result = handle_invalid_parallel_tool_calls([custom_tool_call, function_tool_call])
    assert result == [custom_tool_call, function_tool_call]


def test_convert_empty_choices_response() -> None:
    from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
        convert_to_streaming_response,
    )

    resp: Final = {
        "id": "x",
        "created": 1,
        "model": "gemini-3.5-flash",
        "object": "chat.completion",
        "choices": [],
        "usage": {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10},
        "vertex_ai_safety_results": ["blocked"],
    }
    result: Final = convert_to_model_response_object(
        response_object=resp,
        model_response_object=ModelResponse(),
        response_type="completion",
    )
    assert result.choices == []
    assert getattr(result, "vertex_ai_safety_results") == ["blocked"]

    sync_stream: Final = list(convert_to_streaming_response(response_object=resp))
    assert len(sync_stream) == 1
    assert sync_stream[0].choices == []


@pytest.mark.asyncio
async def test_convert_empty_choices_response_async() -> None:
    from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
        convert_to_streaming_response_async,
    )

    resp: Final = {
        "id": "x",
        "created": 1,
        "model": "gemini-3.5-flash",
        "object": "chat.completion",
        "choices": [],
        "usage": {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10},
    }
    async_chunks: Final = [chunk async for chunk in convert_to_streaming_response_async(response_object=resp)]
    assert len(async_chunks) == 1
    assert async_chunks[0].choices == []


def test_convert_missing_choices_raises_api_error() -> None:
    from litellm.exceptions import APIError

    resp: Final = {
        "id": "x",
        "created": 1,
        "model": "gemini-3.5-flash",
        "object": "chat.completion",
    }
    with pytest.raises(APIError) as exc_info:
        convert_to_model_response_object(
            response_object=resp,
            model_response_object=ModelResponse(),
            response_type="completion",
        )
    assert "no 'choices'" in str(exc_info.value)


@pytest.mark.parametrize(("choices", "type_name"), [({}, "dict"), ("", "str"), (None, "NoneType"), (0, "int")])
@pytest.mark.asyncio
async def test_convert_non_list_choices_raises_api_error(choices: object, type_name: str) -> None:
    from litellm.exceptions import APIError
    from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
        convert_to_streaming_response,
        convert_to_streaming_response_async,
    )

    resp: Final = {
        "id": "x",
        "created": 1,
        "model": "gemini-3.5-flash",
        "object": "chat.completion",
        "choices": choices,
    }
    expected: Final = f"'choices' that is not a list \\({type_name}\\)"
    with pytest.raises(APIError, match=expected):
        convert_to_model_response_object(
            response_object=resp,
            model_response_object=ModelResponse(),
            response_type="completion",
        )
    with pytest.raises(APIError, match=expected):
        list(convert_to_streaming_response(response_object=resp))
    with pytest.raises(APIError, match=expected):
        async for _ in convert_to_streaming_response_async(response_object=resp):
            pass


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)

@pytest.fixture(scope="session")
def event_loop():
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
    yield loop
    loop.close()

@pytest.fixture(scope="function")
def setup_and_teardown(event_loop):
    import litellm

    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    importlib.reload(litellm)
    asyncio.set_event_loop(event_loop)
    yield
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    pending = asyncio.all_tasks(event_loop)
    for task in pending:
        task.cancel()
    if pending:
        event_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))

_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
    "cohere_key": getattr(litellm, "cohere_key", None),
}

@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize("reuse_response", [False, True])
def test_convert_to_image_response_preserves_typed_svg_usage(reuse_response: bool) -> None:
    svg_usage: Final = {
        "model": "gpt-6.2-sol", "input_tokens": 10, "output_tokens": 20,
        "reasoning_tokens": 5, "total_tokens": 30,
    }
    result: Final = convert_to_model_response_object(
        response_object={"created": 1234567890, "data": [{"b64_json": "image"}], "svg_usage": svg_usage},
        response_type="image_generation",
        model_response_object=ImageResponse() if reuse_response else None,
    )
    assert result.svg_usage is not None
    assert result.svg_usage.model_dump() == svg_usage
    assert result.model_dump()["svg_usage"] == svg_usage


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize("svg_usage", [
    {"input_tokens": 10, "output_tokens": 20},
    {"model": "gpt-6.2-sol", "input_tokens": "invalid", "output_tokens": 20},
])
def test_malformed_svg_usage_keeps_image_response_intact(svg_usage: dict[str, object]) -> None:
    result: Final = convert_to_model_response_object(
        response_object={"created": 1234567890, "data": [{"b64_json": "image"}], "svg_usage": svg_usage},
        response_type="image_generation",
    )
    assert result.created == 1234567890
    assert result.data[0].b64_json == "image"
    assert result.svg_usage is None


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize("token_field", ["input_tokens", "output_tokens", "reasoning_tokens", "total_tokens"])
def test_negative_svg_tokens_keep_image_response_and_rendering_cost(
    token_field: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("DEBUG", logger="LiteLLM"):
        result: Final = convert_to_model_response_object(
            response_object={
                "created": 1234567890,
                "data": [{"b64_json": "image"}],
                "usage": {
                    "input_tokens": 10, "output_tokens": 20, "total_tokens": 30,
                    "input_tokens_details": {"text_tokens": 10, "image_tokens": 0},
                },
                "svg_usage": {
                    "model": "gpt-6.2-sol", "input_tokens": 10, "output_tokens": 20,
                    "reasoning_tokens": 5, "total_tokens": 30, token_field: -1,
                },
            },
            response_type="image_generation",
        )
    image_only: Final = result.model_copy(update={"svg_usage": None})
    rendering_cost: Final = litellm.completion_cost(
        model="gpt-image-2.6-flare", completion_response=image_only, call_type="image_generation"
    )
    assert result.created == 1234567890
    assert result.data[0].b64_json == "image"
    assert result.svg_usage is None
    assert "Ignoring invalid SVG authoring usage in image response" in caplog.text
    assert rendering_cost > 0
    assert litellm.completion_cost(
        model="gpt-image-2.6-flare", completion_response=result, call_type="image_generation"
    ) == pytest.approx(rendering_cost)


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_svg_usage_defaults_optional_token_counts() -> None:
    result: Final = ImageResponse(svg_usage={"model": "gpt-6.2-sol", "input_tokens": 10, "output_tokens": 20})
    assert result.svg_usage is not None
    assert result.svg_usage.model_dump() == {
        "model": "gpt-6.2-sol", "input_tokens": 10, "output_tokens": 20,
        "reasoning_tokens": 0, "total_tokens": 0,
    }


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_convert_to_image_response_basic():
    # Test basic conversion with minimal input
    response_dict = {
        "created": 1234567890,
        "data": [{"url": "http://example.com/image.jpg"}],
    }

    result = LiteLLMResponseObjectHandler.convert_to_image_response(response_dict)

    assert isinstance(result, ImageResponse)
    assert result.created == 1234567890
    assert result.data[0].url == "http://example.com/image.jpg"

@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_convert_to_image_response_with_hidden_params():
    # Test with hidden params
    response_dict = {
        "created": 1234567890,
        "data": [{"url": "http://example.com/image.jpg"}],
    }
    hidden_params = {"api_key": "test_key"}

    result = LiteLLMResponseObjectHandler.convert_to_image_response(response_dict, hidden_params=hidden_params)

    assert result._hidden_params == {"api_key": "test_key"}

@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_convert_to_image_response_multiple_images():
    # Test handling multiple images in response
    response_dict = {
        "created": 1234567890,
        "data": [
            {"url": "http://example.com/image1.jpg"},
            {"url": "http://example.com/image2.jpg"},
        ],
    }

    result = LiteLLMResponseObjectHandler.convert_to_image_response(response_dict)

    assert len(result.data) == 2
    assert result.data[0].url == "http://example.com/image1.jpg"
    assert result.data[1].url == "http://example.com/image2.jpg"

@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_convert_to_image_response_with_b64_json():
    # Test handling b64_json in response
    response_dict = {
        "created": 1234567890,
        "data": [{"b64_json": "base64encodedstring"}],
    }

    result = LiteLLMResponseObjectHandler.convert_to_image_response(response_dict)

    assert result.data[0].b64_json == "base64encodedstring"

@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_convert_to_image_response_with_extra_fields():
    response_dict = {
        "created": 1234567890,
        "data": [
            {
                "url": "http://example.com/image1.jpg",
                "content_filter_results": {"category": "violence", "flagged": True},
            },
            {
                "url": "http://example.com/image2.jpg",
                "content_filter_results": {"category": "violence", "flagged": True},
            },
        ],
    }

    result = LiteLLMResponseObjectHandler.convert_to_image_response(response_dict)

    assert result.data[0].url == "http://example.com/image1.jpg"
    assert result.data[1].url == "http://example.com/image2.jpg"

@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_convert_to_image_response_with_extra_fields_2():
    """
    Date from a non-OpenAI API could have some obscure field in addition to the expected ones. This should not break the conversion.
    """
    response_dict = {
        "created": 1234567890,
        "data": [
            {
                "url": "http://example.com/image1.jpg",
                "very_obscure_field": "some_value",
            },
            {
                "url": "http://example.com/image2.jpg",
                "very_obscure_field2": "some_other_value",
            },
        ],
    }

    result = LiteLLMResponseObjectHandler.convert_to_image_response(response_dict)

    assert result.data[0].url == "http://example.com/image1.jpg"
    assert result.data[1].url == "http://example.com/image2.jpg"

@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_convert_to_image_response_with_none_usage_fields():
    """
    Test handling of None values in usage fields, specifically for gpt-image-1 responses.

    This test verifies the fix for the bug where gpt-image-1 returns None values
    for usage statistics fields, which caused Pydantic validation errors.
    The fix should clean these None values and let ImageResponse constructor
    handle the default values.
    """
    response_dict = {
        "created": 1234567890,
        "data": [{"b64_json": "base64encodedstring"}],
        "usage": {
            "input_tokens": None,  # gpt-image-1 returns None instead of integer
            "input_tokens_details": None,  # gpt-image-1 returns None instead of object
            "output_tokens": None,  # gpt-image-1 returns None instead of integer
            "total_tokens": None,  # gpt-image-1 returns None instead of integer
        },
    }

    # This should not raise a ValidationError
    result = LiteLLMResponseObjectHandler.convert_to_image_response(response_dict)

    assert isinstance(result, ImageResponse)
    assert result.created == 1234567890
    assert result.data[0].b64_json == "base64encodedstring"

    # Usage should be properly initialized with default values
    assert result.usage is not None
    assert result.usage.input_tokens == 0
    assert result.usage.output_tokens == 0
    assert result.usage.total_tokens == 0
    assert result.usage.input_tokens_details is not None
    assert result.usage.input_tokens_details.image_tokens == 0
    assert result.usage.input_tokens_details.text_tokens == 0

@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_convert_to_image_response_with_partial_none_usage_fields():
    """
    Test handling of mixed None and valid values in usage fields.
    """
    response_dict = {
        "created": 1234567890,
        "data": [{"b64_json": "base64encodedstring"}],
        "usage": {
            "input_tokens": 10,  # Valid value
            "input_tokens_details": None,  # None value (should be cleaned)
            "output_tokens": None,  # None value (should be cleaned)
            "total_tokens": 10,  # Valid value
        },
    }

    # This should not raise a ValidationError
    result = LiteLLMResponseObjectHandler.convert_to_image_response(response_dict)

    assert isinstance(result, ImageResponse)
    assert result.created == 1234567890
    assert result.data[0].b64_json == "base64encodedstring"

    # Usage should be properly initialized with defaults where needed
    # Valid values should be preserved, None values should be cleaned and use defaults
    assert result.usage is not None
    assert result.usage.input_tokens == 10  # Valid value should be preserved
    assert result.usage.output_tokens == 0  # None value should become 0
    assert result.usage.total_tokens == 10  # Calculated as input_tokens + output_tokens (10 + 0)
    assert result.usage.input_tokens_details is not None
    assert result.usage.input_tokens_details.image_tokens == 0
    assert result.usage.input_tokens_details.text_tokens == 0

@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_convert_to_image_response_with_valid_usage_fields():
    """
    Test that valid usage fields are preserved correctly.
    """
    response_dict = {
        "created": 1234567890,
        "data": [{"b64_json": "base64encodedstring"}],
        "usage": {
            "input_tokens": 50,
            "input_tokens_details": {
                "image_tokens": 30,
                "text_tokens": 20,
            },
            "output_tokens": 10,
            "total_tokens": 60,
        },
    }

    result = LiteLLMResponseObjectHandler.convert_to_image_response(response_dict)

    assert isinstance(result, ImageResponse)
    assert result.created == 1234567890
    assert result.data[0].b64_json == "base64encodedstring"

    # Valid usage fields should be preserved
    assert result.usage is not None
    assert result.usage.input_tokens == 50
    assert result.usage.output_tokens == 10
    assert result.usage.total_tokens == 60
    assert result.usage.input_tokens_details is not None
    assert result.usage.input_tokens_details.image_tokens == 30
    assert result.usage.input_tokens_details.text_tokens == 20

def test_convert_to_model_response_object_basic():
    """Test basic conversion with all fields present."""
    response_object = {
        "id": "chatcmpl-123456",
        "object": "chat.completion",
        "created": 1728933352,
        "model": "gpt-4o-2024-08-06",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hi there! How can I assist you today?",
                    "refusal": None,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 19,
            "completion_tokens": 10,
            "total_tokens": 29,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
        "system_fingerprint": "fp_6b68a8204b",
    }

    result = convert_to_model_response_object(
        model_response_object=ModelResponse(),
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
        hidden_params=None,
        _response_headers=None,
        convert_tool_call_to_json_mode=False,
    )

    assert isinstance(result, ModelResponse)
    assert result.id == "chatcmpl-123456"
    assert len(result.choices) == 1
    assert isinstance(result.choices[0], Choices)

    # Model details
    assert result.model == "gpt-4o-2024-08-06"
    assert result.object == "chat.completion"
    assert result.created == 1728933352

    # Choices assertions
    choice = result.choices[0]
    print("choice[0]", choice)
    assert choice.index == 0
    assert isinstance(choice.message, Message)
    assert choice.message.role == "assistant"
    assert choice.message.content == "Hi there! How can I assist you today?"
    assert choice.finish_reason == "stop"

    # Usage assertions
    assert result.usage.prompt_tokens == 19
    assert result.usage.completion_tokens == 10
    assert result.usage.total_tokens == 29
    assert result.usage.prompt_tokens_details == PromptTokensDetailsWrapper(
        cached_tokens=0
    )
    assert result.usage.completion_tokens_details == CompletionTokensDetailsWrapper(
        reasoning_tokens=0
    )

    # Other fields
    assert result.system_fingerprint == "fp_6b68a8204b"

    # hidden params
    assert result._hidden_params is not None

def test_convert_image_input_dict_response_to_chat_completion_response():
    """Test conversion on a response with an image input."""
    response_object = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1677652288,
        "model": "gpt-4o-mini",
        "system_fingerprint": "fp_44709d6fcb",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "\n\nThis image shows a wooden boardwalk extending through a lush green marshland.",
                },
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 9,
            "completion_tokens": 12,
            "total_tokens": 21,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }

    result = convert_to_model_response_object(
        model_response_object=ModelResponse(),
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
        hidden_params=None,
        _response_headers=None,
        convert_tool_call_to_json_mode=False,
    )

    assert isinstance(result, ModelResponse)
    assert result.id == "chatcmpl-123"
    assert result.object == "chat.completion"
    assert result.created == 1677652288
    assert result.model == "gpt-4o-mini"
    assert result.system_fingerprint == "fp_44709d6fcb"

    assert len(result.choices) == 1
    choice = result.choices[0]
    assert choice.index == 0
    assert isinstance(choice.message, Message)
    assert choice.message.role == "assistant"
    assert (
        choice.message.content
        == "\n\nThis image shows a wooden boardwalk extending through a lush green marshland."
    )
    assert choice.finish_reason == "stop"

    assert result.usage.prompt_tokens == 9
    assert result.usage.completion_tokens == 12
    assert result.usage.total_tokens == 21
    assert result.usage.completion_tokens_details == CompletionTokensDetailsWrapper(
        reasoning_tokens=0
    )

    assert result._hidden_params is not None

def test_convert_to_model_response_object_tool_calls_invalid_json_arguments():
    """
    Critical test - this is a basic response from OpenAI API

    Test conversion with tool calls.

    """
    response_object = {
        "id": "chatcmpl-AK1uqisVA9OjUNkEuE53GJc8HPYlz",
        "choices": [
            {
                "index": 0,
                "finish_reason": "length",
                "logprobs": None,
                "message": {
                    "content": None,
                    "refusal": None,
                    "role": "assistant",
                    "audio": None,
                    "function_call": None,
                    "tool_calls": [
                        {
                            "id": "call_GED1Xit8lU7cNsjVM6dt2fTq",
                            "function": {
                                "arguments": '{"location":"Boston, MA","unit":"fahren',
                                "name": "get_current_weather",
                            },
                            "type": "function",
                        }
                    ],
                },
            }
        ],
        "created": 1729337288,
        "model": "gpt-4o-2024-08-06",
        "object": "chat.completion",
        "service_tier": None,
        "system_fingerprint": "fp_45c6de4934",
        "usage": {
            "completion_tokens": 10,
            "prompt_tokens": 92,
            "total_tokens": 102,
            "completion_tokens_details": {"audio_tokens": None, "reasoning_tokens": 0},
            "prompt_tokens_details": {"audio_tokens": None, "cached_tokens": 0},
        },
    }
    result = convert_to_model_response_object(
        model_response_object=ModelResponse(),
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
        hidden_params=None,
        _response_headers=None,
        convert_tool_call_to_json_mode=False,
    )

    assert isinstance(result, ModelResponse)
    assert result.id == "chatcmpl-AK1uqisVA9OjUNkEuE53GJc8HPYlz"
    assert len(result.choices) == 1
    assert result.choices[0].message.content is None
    assert len(result.choices[0].message.tool_calls) == 1
    assert (
        result.choices[0].message.tool_calls[0].function.name == "get_current_weather"
    )
    assert (
        result.choices[0].message.tool_calls[0].function.arguments
        == '{"location":"Boston, MA","unit":"fahren'
    )
    assert result.choices[0].finish_reason == "length"
    assert result.model == "gpt-4o-2024-08-06"
    assert result.created == 1729337288
    assert result.usage.completion_tokens == 10
    assert result.usage.prompt_tokens == 92
    assert result.usage.total_tokens == 102
    assert result.system_fingerprint == "fp_45c6de4934"

def test_convert_to_model_response_object_tool_calls_valid_json_arguments():
    """
    Critical test - this is a basic response from OpenAI API

    Test conversion with tool calls.

    """
    response_object = {
        "id": "chatcmpl-AK1uqisVA9OjUNkEuE53GJc8HPYlz",
        "choices": [
            {
                "index": 0,
                "finish_reason": "length",
                "logprobs": None,
                "message": {
                    "content": None,
                    "refusal": None,
                    "role": "assistant",
                    "audio": None,
                    "function_call": None,
                    "tool_calls": [
                        {
                            "id": "call_GED1Xit8lU7cNsjVM6dt2fTq",
                            "function": {
                                "arguments": '{"location":"Boston, MA","unit":"fahrenheit"}',
                                "name": "get_current_weather",
                            },
                            "type": "function",
                        }
                    ],
                },
            }
        ],
        "created": 1729337288,
        "model": "gpt-4o-2024-08-06",
        "object": "chat.completion",
        "service_tier": None,
        "system_fingerprint": "fp_45c6de4934",
        "usage": {
            "completion_tokens": 10,
            "prompt_tokens": 92,
            "total_tokens": 102,
            "completion_tokens_details": {"audio_tokens": None, "reasoning_tokens": 0},
            "prompt_tokens_details": {"audio_tokens": None, "cached_tokens": 0},
        },
    }
    result = convert_to_model_response_object(
        model_response_object=ModelResponse(),
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
        hidden_params=None,
        _response_headers=None,
        convert_tool_call_to_json_mode=False,
    )

    assert isinstance(result, ModelResponse)
    assert result.id == "chatcmpl-AK1uqisVA9OjUNkEuE53GJc8HPYlz"
    assert len(result.choices) == 1
    assert result.choices[0].message.content is None
    assert len(result.choices[0].message.tool_calls) == 1
    assert (
        result.choices[0].message.tool_calls[0].function.name == "get_current_weather"
    )
    assert (
        result.choices[0].message.tool_calls[0].function.arguments
        == '{"location":"Boston, MA","unit":"fahrenheit"}'
    )
    assert result.choices[0].finish_reason == "length"
    assert result.model == "gpt-4o-2024-08-06"
    assert result.created == 1729337288
    assert result.usage.completion_tokens == 10
    assert result.usage.prompt_tokens == 92
    assert result.usage.total_tokens == 102
    assert result.system_fingerprint == "fp_45c6de4934"

def test_convert_to_model_response_object_json_mode():
    """
    This test is verifying that when convert_tool_call_to_json_mode is True, a single tool call's arguments are correctly converted into the message content of the response.
    """
    model_response_object = ModelResponse(model="gpt-3.5-turbo")
    from litellm.constants import RESPONSE_FORMAT_TOOL_NAME

    response_object = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "function": {
                                "arguments": '{"key": "value"}',
                                "name": RESPONSE_FORMAT_TOOL_NAME,
                            }
                        }
                    ],
                },
                "finish_reason": None,
            }
        ],
        "usage": {"total_tokens": 10, "prompt_tokens": 5, "completion_tokens": 5},
        "model": "gpt-3.5-turbo",
    }

    # Call the function
    result = convert_to_model_response_object(
        model_response_object=model_response_object,
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
        hidden_params=None,
        _response_headers=None,
        convert_tool_call_to_json_mode=True,
    )

    # Assertions
    assert isinstance(result, ModelResponse)
    assert len(result.choices) == 1
    assert result.choices[0].message.content == '{"key": "value"}'
    assert result.choices[0].finish_reason == "stop"
    assert result.model == "gpt-3.5-turbo"
    assert result.usage.total_tokens == 10
    assert result.usage.prompt_tokens == 5
    assert result.usage.completion_tokens == 5

def test_convert_to_model_response_object_with_logprobs():
    """

    Test conversion with logprobs in the response.

    From here: https://platform.openai.com/docs/api-reference/chat/create

    """
    response_object = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1702685778,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello! How can I assist you today?",
                },
                "logprobs": {
                    "content": [
                        {
                            "token": "Hello",
                            "logprob": -0.31725305,
                            "bytes": [72, 101, 108, 108, 111],
                            "top_logprobs": [
                                {
                                    "token": "Hello",
                                    "logprob": -0.31725305,
                                    "bytes": [72, 101, 108, 108, 111],
                                },
                                {
                                    "token": "Hi",
                                    "logprob": -1.3190403,
                                    "bytes": [72, 105],
                                },
                            ],
                        },
                        {
                            "token": "!",
                            "logprob": -0.02380986,
                            "bytes": [33],
                            "top_logprobs": [
                                {"token": "!", "logprob": -0.02380986, "bytes": [33]},
                                {
                                    "token": " there",
                                    "logprob": -3.787621,
                                    "bytes": [32, 116, 104, 101, 114, 101],
                                },
                            ],
                        },
                        {
                            "token": " How",
                            "logprob": -0.000054669687,
                            "bytes": [32, 72, 111, 119],
                            "top_logprobs": [
                                {
                                    "token": " How",
                                    "logprob": -0.000054669687,
                                    "bytes": [32, 72, 111, 119],
                                },
                                {
                                    "token": "<|end|>",
                                    "logprob": -10.953937,
                                    "bytes": None,
                                },
                            ],
                        },
                        {
                            "token": " can",
                            "logprob": -0.015801601,
                            "bytes": [32, 99, 97, 110],
                            "top_logprobs": [
                                {
                                    "token": " can",
                                    "logprob": -0.015801601,
                                    "bytes": [32, 99, 97, 110],
                                },
                                {
                                    "token": " may",
                                    "logprob": -4.161023,
                                    "bytes": [32, 109, 97, 121],
                                },
                            ],
                        },
                        {
                            "token": " I",
                            "logprob": -3.7697225e-6,
                            "bytes": [32, 73],
                            "top_logprobs": [
                                {
                                    "token": " I",
                                    "logprob": -3.7697225e-6,
                                    "bytes": [32, 73],
                                },
                                {
                                    "token": " assist",
                                    "logprob": -13.596657,
                                    "bytes": [32, 97, 115, 115, 105, 115, 116],
                                },
                            ],
                        },
                        {
                            "token": " assist",
                            "logprob": -0.04571125,
                            "bytes": [32, 97, 115, 115, 105, 115, 116],
                            "top_logprobs": [
                                {
                                    "token": " assist",
                                    "logprob": -0.04571125,
                                    "bytes": [32, 97, 115, 115, 105, 115, 116],
                                },
                                {
                                    "token": " help",
                                    "logprob": -3.1089056,
                                    "bytes": [32, 104, 101, 108, 112],
                                },
                            ],
                        },
                        {
                            "token": " you",
                            "logprob": -5.4385737e-6,
                            "bytes": [32, 121, 111, 117],
                            "top_logprobs": [
                                {
                                    "token": " you",
                                    "logprob": -5.4385737e-6,
                                    "bytes": [32, 121, 111, 117],
                                },
                                {
                                    "token": " today",
                                    "logprob": -12.807695,
                                    "bytes": [32, 116, 111, 100, 97, 121],
                                },
                            ],
                        },
                        {
                            "token": " today",
                            "logprob": -0.0040071653,
                            "bytes": [32, 116, 111, 100, 97, 121],
                            "top_logprobs": [
                                {
                                    "token": " today",
                                    "logprob": -0.0040071653,
                                    "bytes": [32, 116, 111, 100, 97, 121],
                                },
                                {"token": "?", "logprob": -5.5247097, "bytes": [63]},
                            ],
                        },
                        {
                            "token": "?",
                            "logprob": -0.0008108172,
                            "bytes": [63],
                            "top_logprobs": [
                                {"token": "?", "logprob": -0.0008108172, "bytes": [63]},
                                {
                                    "token": "?\n",
                                    "logprob": -7.184561,
                                    "bytes": [63, 10],
                                },
                            ],
                        },
                    ]
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 9,
            "completion_tokens": 9,
            "total_tokens": 18,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
        "system_fingerprint": None,
    }

    print("ENTERING CONVERT")
    try:
        result = convert_to_model_response_object(
            model_response_object=ModelResponse(),
            response_object=response_object,
            stream=False,
            start_time=datetime.now(),
            end_time=datetime.now(),
            hidden_params=None,
            _response_headers=None,
            convert_tool_call_to_json_mode=False,
        )
    except Exception as e:
        print(f"ERROR: {e}")
        raise e

    assert isinstance(result, ModelResponse)
    assert result.id == "chatcmpl-123"
    assert result.object == "chat.completion"
    assert result.created == 1702685778
    assert result.model == "gpt-4o-mini"

    assert len(result.choices) == 1
    choice = result.choices[0]
    assert choice.index == 0
    assert isinstance(choice.message, Message)
    assert choice.message.role == "assistant"
    assert choice.message.content == "Hello! How can I assist you today?"
    assert choice.finish_reason == "stop"

    # Check logprobs
    assert choice.logprobs is not None
    assert len(choice.logprobs.content) == 9

    # Check each logprob entry
    expected_tokens = [
        "Hello",
        "!",
        " How",
        " can",
        " I",
        " assist",
        " you",
        " today",
        "?",
    ]
    for i, logprob in enumerate(choice.logprobs.content):
        assert logprob.token == expected_tokens[i]
        assert isinstance(logprob.logprob, float)
        assert isinstance(logprob.bytes, list)
        assert len(logprob.top_logprobs) == 2
        assert isinstance(logprob.top_logprobs[0].token, str)
        assert isinstance(logprob.top_logprobs[0].logprob, float)
        assert isinstance(logprob.top_logprobs[0].bytes, (list, type(None)))

    assert result.usage.prompt_tokens == 9
    assert result.usage.completion_tokens == 9
    assert result.usage.total_tokens == 18
    assert result.usage.completion_tokens_details == CompletionTokensDetailsWrapper(
        reasoning_tokens=0
    )

    assert result.system_fingerprint is None
    assert result._hidden_params is not None


@pytest.mark.parametrize(
    "upstream_logprobs",
    [
        pytest.param({"content": [{"token": "Hi", "logprob": None}]}, id="null-content-logprob"),
        pytest.param(
            {
                "content": [{"token": "Hi", "logprob": -0.1, "top_logprobs": []}],
                "refusal": [{"token": "I", "logprob": None}],
            },
            id="null-refusal-logprob",
        ),
    ],
)
def test_convert_to_model_response_object_passes_nonconforming_logprobs_through(
    upstream_logprobs: Mapping[str, object],
) -> None:
    result: Final = convert_to_model_response_object(
        response_object={
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1702685778,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hi"},
                    "logprobs": upstream_logprobs,
                    "finish_reason": "stop",
                }
            ],
        },
        model_response_object=ModelResponse(),
    )

    assert json.loads(result.model_dump_json())["choices"][0]["logprobs"] == upstream_logprobs


def test_convert_to_model_response_object_error():
    """Test error handling for None response object."""
    with pytest.raises(Exception, match="Error in response object format"):
        convert_to_model_response_object(
            model_response_object=None,
            response_object=None,
            stream=False,
            start_time=None,
            end_time=None,
            hidden_params=None,
            _response_headers=None,
            convert_tool_call_to_json_mode=False,
        )

def test_image_generation_openai_with_pydantic_warning(caplog):
    try:
        import logging
        from litellm.types.utils import ImageResponse, ImageObject

        convert_response_args = {
            "response_object": {
                "created": 1729709945,
                "data": [
                    {
                        "b64_json": None,
                        "revised_prompt": "Generate an image of a baby sea otter. It should look incredibly cute, with big, soulful eyes and a fluffy, wet fur coat. The sea otter should be on its back, as sea otters often do, with its tiny hands holding onto a shell as if it is its precious toy. The background should be a tranquil sea under a clear sky, with soft sunlight reflecting off the waters. The color palette should be soothing with blues, browns, and white.",
                        "url": "https://oaidalleapiprodscus.blob.core.windows.net/private/org-ikDc4ex8NB5ZzfTf8m5WYVB7/user-JpwZsbIXubBZvan3Y3GchiiB/img-LL0uoOv4CFJIvNYxoNCKB8oc.png?st=2024-10-23T17%3A59%3A05Z&se=2024-10-23T19%3A59%3A05Z&sp=r&sv=2024-08-04&sr=b&rscd=inline&rsct=image/png&skoid=d505667d-d6c1-4a0a-bac7-5c84a87759f8&sktid=a48cca56-e6da-484e-a814-9c849652bcb3&skt=2024-10-22T19%3A26%3A22Z&ske=2024-10-23T19%3A26%3A22Z&sks=b&skv=2024-08-04&sig=Hl4wczJ3H2vZNdLRt/7JvNi6NvQGDnbNkDy15%2Bl3k5s%3D",
                    }
                ],
            },
            "model_response_object": ImageResponse(
                created=1729709929,
                data=[],
            ),
            "response_type": "image_generation",
            "stream": False,
            "start_time": None,
            "end_time": None,
            "hidden_params": None,
            "_response_headers": None,
            "convert_tool_call_to_json_mode": None,
        }

        resp: ImageResponse = convert_to_model_response_object(**convert_response_args)
        assert resp is not None
        assert resp.data is not None
        assert len(resp.data) == 1
        assert isinstance(resp.data[0], ImageObject)
    except Exception as e:
        pytest.fail(f"Test failed with exception: {e}")

def test_convert_to_model_response_object_with_empty_str():
    """Test that convert_to_model_response_object handles empty strings correctly."""

    args = {
        "response_object": {
            "id": "chatcmpl-B0b1BmxhH4iSoRvFVbBJdLbMwr346",
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "logprobs": None,
                    "message": {
                        "content": "",
                        "refusal": None,
                        "role": "assistant",
                        "audio": None,
                        "function_call": None,
                        "tool_calls": None,
                    },
                }
            ],
            "created": 1739481997,
            "model": "gpt-4o-mini-2024-07-18",
            "object": "chat.completion",
            "service_tier": "default",
            "system_fingerprint": "fp_bd83329f63",
            "usage": {
                "completion_tokens": 1,
                "prompt_tokens": 121,
                "total_tokens": 122,
                "completion_tokens_details": {
                    "accepted_prediction_tokens": 0,
                    "audio_tokens": 0,
                    "reasoning_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
                "prompt_tokens_details": {"audio_tokens": 0, "cached_tokens": 0},
            },
        },
        "model_response_object": ModelResponse(
            id="chatcmpl-9f9e5ad2-d570-46fe-a5e0-4983e9774318",
            created=1739481997,
            model=None,
            object="chat.completion",
            system_fingerprint=None,
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=None,
                        function_call=None,
                        provider_specific_fields=None,
                    ),
                )
            ],
            usage=Usage(
                completion_tokens=0,
                prompt_tokens=0,
                total_tokens=0,
                completion_tokens_details=None,
                prompt_tokens_details=None,
            ),
        ),
        "response_type": "completion",
        "stream": False,
        "start_time": None,
        "end_time": None,
        "hidden_params": None,
        "_response_headers": {
            "date": "Thu, 13 Feb 2025 21:26:37 GMT",
            "content-type": "application/json",
            "transfer-encoding": "chunked",
            "connection": "keep-alive",
            "access-control-expose-headers": "X-Request-ID",
            "openai-organization": "reliablekeystest",
            "openai-processing-ms": "297",
            "openai-version": "2020-10-01",
            "x-ratelimit-limit-requests": "30000",
            "x-ratelimit-limit-tokens": "150000000",
            "x-ratelimit-remaining-requests": "29999",
            "x-ratelimit-remaining-tokens": "149999846",
            "x-ratelimit-reset-requests": "2ms",
            "x-ratelimit-reset-tokens": "0s",
            "x-request-id": "req_651030cbda2c80353086eba8fd0a54ec",
            "strict-transport-security": "max-age=31536000; includeSubDomains; preload",
            "cf-cache-status": "DYNAMIC",
            "set-cookie": "__cf_bm=0ihEMDdqKfEr0I8iP4XZ7C6xEA5rJeAc11XFXNxZgyE-1739481997-1.0.1.1-v5jbjAWhMUZ0faO8q2izQljUQC.R85Vexb18A2MCyS895bur5eRxcguP0.WGY6EkxXSaOKN55VL3Pg3NOdq_xA; path=/; expires=Thu, 13-Feb-25 21:56:37 GMT; domain=.api.openai.com; HttpOnly; Secure; SameSite=None, _cfuvid=jrNMSOBRrxUnGgJ62BltpZZSNImfnEqPX9Uu8meGFLY-1739481997919-0.0.1.1-604800000; path=/; domain=.api.openai.com; HttpOnly; Secure; SameSite=None",
            "x-content-type-options": "nosniff",
            "server": "cloudflare",
            "cf-ray": "9117e5d4caa1f7b5-LAX",
            "content-encoding": "gzip",
            "alt-svc": 'h3=":443"; ma=86400',
        },
        "convert_tool_call_to_json_mode": None,
    }

    resp: ModelResponse = convert_to_model_response_object(**args)
    assert resp is not None
    assert resp.choices[0].message.content is not None

def test_convert_to_model_response_object_with_thinking_content():
    """Test that convert_to_model_response_object handles thinking content correctly."""

    args = {
        "response_object": {
            "id": "chatcmpl-8cc87354-70f3-4a14-b71b-332e965d98d2",
            "created": 1741057687,
            "model": "claude-4-sonnet-20250514",
            "object": "chat.completion",
            "system_fingerprint": None,
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {
                        "content": "# LiteLLM\n\nLiteLLM is an open-source library that provides a unified interface for working with various Large Language Models (LLMs). It acts as an abstraction layer that lets developers interact with multiple LLM providers through a single, consistent API.\n\n## Key features:\n\n- **Universal API**: Standardizes interactions with models from OpenAI, Anthropic, Cohere, Azure, and many other providers\n- **Simple switching**: Easily swap between different LLM providers without changing your code\n- **Routing capabilities**: Manage load balancing, fallbacks, and cost optimization\n- **Prompt templates**: Handle different model-specific prompt formats automatically\n- **Logging and observability**: Track usage, performance, and costs across providers\n\nLiteLLM is particularly useful for teams who want flexibility in their LLM infrastructure without creating custom integration code for each provider.",
                        "role": "assistant",
                        "tool_calls": None,
                        "function_call": None,
                        "reasoning_content": "The person is asking about \"litellm\" and included what appears to be a UUID or some form of identifier at the end of their message (fffffe14-7991-43d0-acd8-d3e606db31a8).\n\nLiteLLM is an open-source library/project that provides a unified interface for working with various Large Language Models (LLMs). It's essentially a lightweight package that standardizes the way developers can work with different LLM APIs like OpenAI, Anthropic, Cohere, etc. through a consistent interface.\n\nSome key features and aspects of LiteLLM:\n\n1. Unified API for multiple LLM providers (OpenAI, Anthropic, Azure, etc.)\n2. Standardized input/output formats\n3. Handles routing, fallbacks, and load balancing\n4. Provides logging and observability\n5. Can help with cost tracking across different providers\n6. Makes it easier to switch between different LLM providers\n\nThe UUID-like string they included doesn't seem directly related to the question, unless it's some form of identifier they're including for tracking purposes.",
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "The person is asking about \"litellm\" and included what appears to be a UUID or some form of identifier at the end of their message (fffffe14-7991-43d0-acd8-d3e606db31a8).\n\nLiteLLM is an open-source library/project that provides a unified interface for working with various Large Language Models (LLMs). It's essentially a lightweight package that standardizes the way developers can work with different LLM APIs like OpenAI, Anthropic, Cohere, etc. through a consistent interface.\n\nSome key features and aspects of LiteLLM:\n\n1. Unified API for multiple LLM providers (OpenAI, Anthropic, Azure, etc.)\n2. Standardized input/output formats\n3. Handles routing, fallbacks, and load balancing\n4. Provides logging and observability\n5. Can help with cost tracking across different providers\n6. Makes it easier to switch between different LLM providers\n\nThe UUID-like string they included doesn't seem directly related to the question, unless it's some form of identifier they're including for tracking purposes.",
                                "signature": "ErUBCkYIARgCIkCf+r0qMSOMYkjlFERM00IxsY9I/m19dQGEF/Zv1E0AtvdZjKGnr+nr5vXUldmb/sUCgrQRH4YUyV0X3MoMrsNnEgxDqhUFcUTg1vM0CroaDEY1wKJ0Ca0EZ6S1jCIwF8ATum3xiF/mRSIIjoD6Virh0hFcOfH3Sz6Chtev9WUwwYMAVP4/hyzbrUDnsUlmKh0CfTayaXm6o63/6Kelr6pzLbErjQx2xZRnRjCypw==",
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "completion_tokens": 460,
                "prompt_tokens": 65,
                "total_tokens": 525,
                "completion_tokens_details": None,
                "prompt_tokens_details": {"audio_tokens": None, "cached_tokens": 0},
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
        },
        "model_response_object": ModelResponse(),
    }

    resp: ModelResponse = convert_to_model_response_object(**args)
    assert resp is not None
    assert resp.choices[0].message.reasoning_content is not None

def test_convert_to_model_response_object_with_empty_error_object():
    """
    Test that convert_to_model_response_object handles empty error objects gracefully.

    This is a regression test for issue #18407 where providers like Apertis return
    empty error objects even on successful responses, causing spurious APIErrors.

    The error object structure:
    {
        "error": {
            "message": "",
            "type": "",
            "param": "",
            "code": null
        }
    }
    """
    response_object = {
        "model": "minimax-m2.1",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hey! I'm doing well, thanks for asking!",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 49,
            "completion_tokens": 87,
            "total_tokens": 136,
        },
        "error": {
            "message": "",
            "type": "",
            "param": "",
            "code": None,
        },
    }

    # This should NOT raise an exception
    result = convert_to_model_response_object(
        model_response_object=ModelResponse(),
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
        hidden_params=None,
        _response_headers=None,
        convert_tool_call_to_json_mode=False,
    )

    assert isinstance(result, ModelResponse)
    assert result.model == "minimax-m2.1"
    assert len(result.choices) == 1
    assert (
        result.choices[0].message.content == "Hey! I'm doing well, thanks for asking!"
    )

def test_convert_to_model_response_object_with_real_error():
    """
    Test that convert_to_model_response_object still raises for real errors.

    Ensures the empty error fix doesn't break legitimate error handling.
    """
    response_object = {
        "error": {
            "message": "Rate limit exceeded",
            "type": "rate_limit_error",
            "param": None,
            "code": 429,
        },
    }

    with pytest.raises(Exception) as exc_info:  # noqa: PT011  # message rides on .message, str() is empty
        convert_to_model_response_object(
            model_response_object=ModelResponse(),
            response_object=response_object,
            stream=False,
            start_time=datetime.now(),
            end_time=datetime.now(),
            hidden_params=None,
            _response_headers=None,
            convert_tool_call_to_json_mode=False,
        )

    # The exception should have the error message
    assert hasattr(exc_info.value, "message")
    assert "Rate limit exceeded" in str(exc_info.value.message)

def test_convert_to_model_response_object_with_empty_dict_error():
    """
    Test that convert_to_model_response_object handles completely empty error dict.
    """
    response_object = {
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello!",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
        "error": {},  # Completely empty error object
    }

    # This should NOT raise an exception
    result = convert_to_model_response_object(
        model_response_object=ModelResponse(),
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
        hidden_params=None,
        _response_headers=None,
        convert_tool_call_to_json_mode=False,
    )

    assert isinstance(result, ModelResponse)
    assert result.choices[0].message.content == "Hello!"

def test_convert_to_model_response_object_preserves_provider_specific_fields_from_proxy():
    """
    Test that provider_specific_fields (e.g. Anthropic citations) are preserved
    when the response already contains them (e.g. from a proxy passthrough).

    Regression test for https://github.com/BerriAI/litellm/issues/21153
    """
    citations = [
        [
            {
                "type": "web_search_result_location",
                "cited_text": "The Sony WH-1000XM5 remains one of the best...",
                "url": "https://example.com/headphones-review",
                "title": "Best Headphones 2025",
                "supported_text": "Based on current reviews...",
            }
        ],
    ]
    web_search_results = [
        {
            "url": "https://example.com/headphones-review",
            "title": "Best Headphones 2025",
            "snippet": "The Sony WH-1000XM5 remains one of the best...",
        }
    ]

    response_object = {
        "id": "chatcmpl-proxy-123",
        "object": "chat.completion",
        "created": 1728933352,
        "model": "anthropic/claude-opus-4-5-20251101",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Based on current reviews, the Sony WH-1000XM5 remains one of the best headphones.",
                    "tool_calls": [
                        {
                            "id": "call_ws_123",
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": '{"query": "best headphones 2025"}',
                            },
                        }
                    ],
                    "provider_specific_fields": {
                        "citations": citations,
                        "web_search_results": web_search_results,
                    },
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 50,
            "completion_tokens": 20,
            "total_tokens": 70,
        },
    }

    result = convert_to_model_response_object(
        model_response_object=ModelResponse(),
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
        hidden_params=None,
        _response_headers=None,
        convert_tool_call_to_json_mode=False,
    )

    assert isinstance(result, ModelResponse)
    assert result.id == "chatcmpl-proxy-123"

    choice = result.choices[0]
    assert (
        choice.message.content
        == "Based on current reviews, the Sony WH-1000XM5 remains one of the best headphones."
    )
    assert choice.message.provider_specific_fields is not None
    assert "citations" in choice.message.provider_specific_fields
    assert choice.message.provider_specific_fields["citations"] == citations
    assert "web_search_results" in choice.message.provider_specific_fields
    assert (
        choice.message.provider_specific_fields["web_search_results"]
        == web_search_results
    )

def test_convert_to_model_response_object_keeps_reasoning_items_from_a_cached_response():
    reasoning_items: Final = [
        {"id": "rs_a", "type": "reasoning", "summary": [], "encrypted_content": "enc-a"},
        {"id": "rs_b", "type": "reasoning", "summary": [], "encrypted_content": "enc-b"},
    ]
    result: Final = convert_to_model_response_object(
        model_response_object=ModelResponse(),
        response_object={
            "id": "chatcmpl-cached",
            "object": "chat.completion",
            "created": 1728933352,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": None, "reasoning_items": reasoning_items},
                    "finish_reason": "tool_calls",
                }
            ],
        },
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
        hidden_params=None,
        _response_headers=None,
        convert_tool_call_to_json_mode=False,
    )
    assert isinstance(result, ModelResponse)
    choice: Final = result.choices[0]
    assert isinstance(choice, Choices)
    assert choice.message.reasoning_items == reasoning_items


def test_convert_to_model_response_object_provider_specific_fields_merges_extra_keys():
    """
    Test that provider_specific_fields from the response are merged with
    any extra non-standard keys present in the message dict.

    Regression test for https://github.com/BerriAI/litellm/issues/21153
    """
    response_object = {
        "id": "chatcmpl-merge-123",
        "object": "chat.completion",
        "created": 1728933352,
        "model": "some-model",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello!",
                    "provider_specific_fields": {
                        "citations": [{"url": "https://example.com"}],
                    },
                    "custom_extra_field": "extra_value",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
    }

    result = convert_to_model_response_object(
        model_response_object=ModelResponse(),
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
        hidden_params=None,
        _response_headers=None,
        convert_tool_call_to_json_mode=False,
    )

    assert isinstance(result, ModelResponse)
    psf = result.choices[0].message.provider_specific_fields
    assert psf is not None
    # Both the existing provider_specific_fields and the extra key should be present
    assert "citations" in psf
    assert psf["citations"] == [{"url": "https://example.com"}]
    assert "custom_extra_field" in psf
    assert psf["custom_extra_field"] == "extra_value"

def test_convert_to_model_response_object_no_provider_specific_fields_still_works():
    """
    Test that responses without provider_specific_fields continue to work as before.

    Ensures the fix for https://github.com/BerriAI/litellm/issues/21153
    doesn't break normal responses.
    """
    response_object = {
        "id": "chatcmpl-normal-123",
        "object": "chat.completion",
        "created": 1728933352,
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello!",
                    "refusal": None,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
    }

    result = convert_to_model_response_object(
        model_response_object=ModelResponse(),
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
        hidden_params=None,
        _response_headers=None,
        convert_tool_call_to_json_mode=False,
    )

    assert isinstance(result, ModelResponse)
    assert result.choices[0].message.refusal is None
    assert result.choices[0].message.provider_specific_fields is None

def test_convert_to_model_response_object_with_error_code_only():
    """
    Test that errors with only a code (no message) are still treated as real errors.
    """
    response_object = {
        "error": {
            "message": "",
            "code": 500,
        },
    }

    with pytest.raises(Exception) as exc_info:  # noqa: B017, PT011  # bare Exception, empty message, so status_code is the assertion
        convert_to_model_response_object(
            model_response_object=ModelResponse(),
            response_object=response_object,
            stream=False,
            start_time=datetime.now(),
            end_time=datetime.now(),
            hidden_params=None,
            _response_headers=None,
            convert_tool_call_to_json_mode=False,
        )

    assert exc_info.value.status_code == 500

def test_model_prefix_preservation():
    """
    Test that when model_response_object has a prefix like 'openai/gpt-4'
    and the response contains a different model name, the prefix is preserved.
    """
    response_object = {
        "id": "chatcmpl-prefix-test",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        "model": "gpt-4o",
    }

    result = convert_to_model_response_object(
        model_response_object=ModelResponse(model="openai/gpt-4"),
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
    )

    assert result.model == "openai/gpt-4o"

def test_model_without_prefix():
    """
    Test that when model_response_object has no prefix (e.g. 'gpt-4'),
    the original model is kept (provider response model is ignored).
    """
    response_object = {
        "id": "chatcmpl-no-prefix",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hi"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        "model": "gpt-4o-2024-08-06",
    }

    result = convert_to_model_response_object(
        model_response_object=ModelResponse(model="gpt-4"),
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
    )

    assert result.model == "gpt-4"

def test_extra_response_fields_preserved():
    """
    Test that extra response fields (e.g. service_tier) are preserved
    on the returned ModelResponse object.
    """
    response_object = {
        "id": "chatcmpl-extra-fields",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        "model": "gpt-4o",
        "service_tier": "default",
    }

    result = convert_to_model_response_object(
        model_response_object=ModelResponse(),
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
    )

    assert result.service_tier == "default"

def test_hidden_params_and_response_headers_set():
    """
    Test that _hidden_params and _response_headers are correctly set
    on the returned ModelResponse.
    """
    response_object = {
        "id": "chatcmpl-headers",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        "model": "gpt-4o",
    }
    response_headers = {"x-request-id": "req_abc123"}

    result = convert_to_model_response_object(
        model_response_object=ModelResponse(),
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
        hidden_params={"custom_key": "custom_value"},
        _response_headers=response_headers,
    )

    assert result._hidden_params is not None
    assert result._hidden_params["custom_key"] == "custom_value"
    assert "additional_headers" in result._hidden_params
    assert result._response_headers == response_headers

def test_response_ms_computed():
    """
    Test that _response_ms is computed correctly from start_time and end_time.
    """
    response_object = {
        "id": "chatcmpl-timing",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        "model": "gpt-4o",
    }
    start = datetime(2024, 1, 1, 12, 0, 0)
    end = start + timedelta(milliseconds=250)

    result = convert_to_model_response_object(
        model_response_object=ModelResponse(),
        response_object=response_object,
        stream=False,
        start_time=start,
        end_time=end,
    )

    assert result._response_ms == pytest.approx(250.0)

def test_error_message_includes_function_args():
    """
    Test that when an exception occurs, the error message includes
    the function arguments for debugging (deferred locals() - Opt 2).
    """
    # Pass a response_object whose choices survive the missing-choices guard
    # but raise inside the conversion loop (the choice lacks a "message" key),
    # so the generic debugging handler builds the received_args message.
    response_object = {
        "choices": [{"index": 0}],
    }

    with pytest.raises(Exception, match='in convert_to_model_response_object') as exc_info:
        convert_to_model_response_object(
            model_response_object=ModelResponse(),
            response_object=response_object,
            stream=False,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

    error_msg = str(exc_info.value)
    assert "received_args=" in error_msg
    assert "response_object" in error_msg
    assert "response_type" in error_msg

@pytest.mark.parametrize("falsy_id", [None, ""])
def test_convert_to_model_response_object_falsy_id_preserves_auto_generated(falsy_id):
    """Test that a falsy id in response_object preserves the auto-generated id."""
    mr = ModelResponse()
    original_id = mr.id
    response_object = {
        "id": falsy_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hi"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        "model": "test-model",
    }
    result = convert_to_model_response_object(
        model_response_object=mr,
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
    )
    assert result.id == original_id
    assert result.id.startswith("chatcmpl-")

def test_convert_to_model_response_object_default_usage_overwritten():
    """
    Regression test: convert_to_model_response_object must properly set Usage
    on a ModelResponse that only has the default Usage from ModelResponse.__init__()
    (i.e. no extra litellm.Usage() set via setattr beforehand).

    This validates the optimization of removing the redundant
    `setattr(model_response, "usage", litellm.Usage())` in completion().
    """
    mr = ModelResponse()
    # usage is not set by default (optimization: avoid constructing throwaway Usage)
    assert not hasattr(mr, "usage")

    response_object = {
        "id": "chatcmpl-usage-test",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 15,
            "completion_tokens": 7,
            "total_tokens": 22,
        },
        "model": "gpt-4o",
    }

    result = convert_to_model_response_object(
        model_response_object=mr,
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
    )

    assert isinstance(result, ModelResponse)
    assert result.usage.prompt_tokens == 15
    assert result.usage.completion_tokens == 7
    assert result.usage.total_tokens == 22

def test_convert_to_model_response_object_with_null_top_logprobs():
    """
    Test that convert_to_model_response_object handles null top_logprobs
    without raising a Pydantic validation error.

    Some providers return null for top_logprobs when logprobs=true but
    top_logprobs is unset/0. The OpenAI spec requires top_logprobs to be
    an array, so litellm should normalize null to [].

    Regression test for https://github.com/BerriAI/litellm/issues/21932
    """
    response_object = {
        "id": "chatcmpl-a21e454401074fd8814736d84dcbb1e4",
        "object": "chat.completion",
        "created": 1771632698,
        "model": "my-model",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Silent light above.",
                },
                "finish_reason": "stop",
                "logprobs": {
                    "content": [
                        {
                            "token": "Sil",
                            "bytes": [83, 105, 108],
                            "logprob": -2.1518118381500244,
                            "top_logprobs": None,
                        },
                        {
                            "token": "ent",
                            "bytes": [101, 110, 116],
                            "logprob": -0.13957086205482483,
                            "top_logprobs": None,
                        },
                        {
                            "token": " light",
                            "bytes": [32, 108, 105, 103, 104, 116],
                            "logprob": -1.3923776149749756,
                            "top_logprobs": None,
                        },
                        {
                            "token": " above",
                            "bytes": [32, 97, 98, 111, 118, 101],
                            "logprob": -1.137486219406128,
                            "top_logprobs": None,
                        },
                        {
                            "token": ".",
                            "bytes": [46],
                            "logprob": -0.1709611415863037,
                            "top_logprobs": None,
                        },
                    ],
                    "refusal": None,
                },
            }
        ],
        "usage": {
            "prompt_tokens": 73,
            "completion_tokens": 5,
            "total_tokens": 78,
        },
    }

    result = convert_to_model_response_object(
        model_response_object=ModelResponse(),
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
        hidden_params=None,
        _response_headers=None,
        convert_tool_call_to_json_mode=False,
    )

    assert isinstance(result, ModelResponse)
    assert len(result.choices) == 1

    choice = result.choices[0]
    assert choice.logprobs is not None
    assert len(choice.logprobs.content) == 5

    # Verify all null top_logprobs were normalized to empty lists
    for token_logprob in choice.logprobs.content:
        assert token_logprob.top_logprobs == []
        assert isinstance(token_logprob.top_logprobs, list)

class TestMissingChoicesGuard:
    """
    Tests for the defense-in-depth guard that raises APIError when a provider
    returns a response with no 'choices' field.

    See: https://github.com/BerriAI/litellm/issues/29391
    """

    def test_convert_to_model_response_object_no_choices_raises_api_error(self):
        """Missing choices in non-streaming path raises APIError, not IndexError."""
        from litellm.exceptions import APIError

        response_object = {
            "id": "msg_123",
            "model": "some-model",
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        }

        with pytest.raises(APIError) as exc_info:
            convert_to_model_response_object(
                response_object=response_object,
                model_response_object=ModelResponse(),
            )

        assert "no 'choices'" in exc_info.value.message

    def test_convert_to_model_response_object_empty_choices_returns_empty_list(self):
        """An empty choices list is a real provider answer, so it converts to choices=[] instead of raising.

        See: https://github.com/BerriAI/litellm/issues/40276
        """
        response_object = {
            "id": "msg_123",
            "model": "some-model",
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        }

        result = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=ModelResponse(),
        )

        assert isinstance(result, ModelResponse)
        assert result.choices == []
        assert result.usage.prompt_tokens == 10

    def test_convert_to_model_response_object_null_choices_raises_api_error(self):
        """choices=None raises APIError that names the type instead of claiming the key is missing."""
        from litellm.exceptions import APIError

        response_object = {
            "id": "msg_123",
            "model": "some-model",
            "choices": None,
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        }

        with pytest.raises(APIError) as exc_info:
            convert_to_model_response_object(
                response_object=response_object,
                model_response_object=ModelResponse(),
            )

        assert "'choices' that is not a list (NoneType)" in exc_info.value.message

    def test_convert_to_streaming_response_no_choices_raises_api_error(self):
        """Missing choices in streaming cache-hit path raises APIError."""
        from litellm.exceptions import APIError
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            convert_to_streaming_response,
        )

        response_object = {
            "id": "msg_123",
            "model": "some-model",
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        }

        with pytest.raises(APIError) as exc_info:
            # convert_to_streaming_response is a generator, must consume it
            list(convert_to_streaming_response(response_object=response_object))

        assert "no 'choices'" in exc_info.value.message

    def test_convert_to_model_response_object_stream_true_no_choices_raises_api_error(
        self,
    ):
        """Missing choices via stream=True path raises APIError when generator is consumed."""
        from litellm.exceptions import APIError

        response_object = {
            "id": "msg_123",
            "model": "some-model",
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        }

        with pytest.raises(APIError) as exc_info:
            list(
                convert_to_model_response_object(
                    response_object=response_object,
                    model_response_object=ModelResponse(),
                    stream=True,
                )
            )

        assert "no 'choices'" in exc_info.value.message

    def test_convert_to_streaming_response_async_no_choices_raises_api_error(self):
        """Missing choices in async streaming path raises APIError."""
        import asyncio

        from litellm.exceptions import APIError
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            convert_to_streaming_response_async,
        )

        response_object = {
            "id": "msg_123",
            "model": "some-model",
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        }

        async def consume():
            chunks = []
            async for chunk in convert_to_streaming_response_async(
                response_object=response_object
            ):
                chunks.append(chunk)
            return chunks

        with pytest.raises(APIError) as exc_info:
            asyncio.run(consume())

        assert "no 'choices'" in exc_info.value.message

    def test_error_message_includes_response_keys(self):
        """The error message should include the keys present in the response for debugging."""
        from litellm.exceptions import APIError

        response_object = {
            "id": "msg_123",
            "model": "some-model",
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            "copilot_usage": {"total_nano_aiu": 9500000},
        }

        with pytest.raises(APIError) as exc_info:
            convert_to_model_response_object(
                response_object=response_object,
                model_response_object=ModelResponse(),
            )

        assert "copilot_usage" in exc_info.value.message

class TestNormalizeImagesForMessage:
    def test_none_returns_none(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            _normalize_images_for_message,
        )

        assert _normalize_images_for_message(None) is None

    def test_empty_list_returns_empty(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            _normalize_images_for_message,
        )

        assert _normalize_images_for_message([]) == []

    def test_adds_index_when_missing(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            _normalize_images_for_message,
        )

        images = [{"url": "http://a.png"}, {"url": "http://b.png"}]
        result = _normalize_images_for_message(images)
        assert result[0]["index"] == 0
        assert result[1]["index"] == 1
        assert result[0]["url"] == "http://a.png"

    def test_preserves_existing_index(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            _normalize_images_for_message,
        )

        images = [{"url": "http://a.png", "index": 5}]
        result = _normalize_images_for_message(images)
        assert result[0]["index"] == 5

@pytest.mark.parametrize(
    "image_fields",
    [{}, {"upstream_id": "img-1"}, {"thought_signature": 42}],
    ids=["empty", "without-signature", "non-string-signature"],
)
def test_chat_response_keeps_image_provider_fields_as_sent(image_fields: dict[str, object]) -> None:
    image: Final = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,QQ=="},
        "index": 0,
        "provider_specific_fields": image_fields,
    }
    response: Final = convert_to_model_response_object(
        response_object={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "image-model",
            "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": None, "images": [image]}}
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
        model_response_object=ModelResponse(),
    )

    assert response.choices[0].message.images == [image]


class TestSafeConvertCreatedField:
    def test_none_returns_current_time(self):
        import time

        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            safe_convert_created_field,
        )

        result = safe_convert_created_field(None)
        assert abs(result - int(time.time())) <= 1

    def test_int_passthrough(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            safe_convert_created_field,
        )

        assert safe_convert_created_field(1700000000) == 1700000000

    def test_float_truncated(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            safe_convert_created_field,
        )

        assert safe_convert_created_field(1700000000.999) == 1700000000

    def test_string_converted(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            safe_convert_created_field,
        )

        assert safe_convert_created_field("1700000000.5") == 1700000000

    def test_invalid_string_returns_current_time(self):
        import time

        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            safe_convert_created_field,
        )

        result = safe_convert_created_field("not-a-number")
        assert abs(result - int(time.time())) <= 1

class TestConvertToStreamingResponse:
    def test_none_raises(self):

        with pytest.raises(Exception, match="Error in response object format"):
            list(convert_to_streaming_response(response_object=None))

    def test_happy_path_basic(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            convert_to_streaming_response,
        )

        response_object = {
            "id": "chatcmpl-123",
            "model": "gpt-4",
            "created": 1700000000,
            "system_fingerprint": "fp_abc",
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {"content": "Hello!", "role": "assistant"},
                }
            ],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "total_tokens": 7,
            },
        }

        chunks = list(convert_to_streaming_response(response_object=response_object))
        assert len(chunks) == 2
        assert all(chunk.id == "chatcmpl-123" for chunk in chunks)
        assert all(chunk.model == "gpt-4" for chunk in chunks)
        assert all(chunk.created == 1700000000 for chunk in chunks)
        assert all(chunk.system_fingerprint == "fp_abc" for chunk in chunks)
        content, finish = chunks
        assert content.choices[0].delta.content == "Hello!"
        assert content.choices[0].delta.role == "assistant"
        assert content.choices[0].finish_reason is None
        assert finish.choices[0].delta.content is None
        assert finish.choices[0].finish_reason == "stop"
        assert finish.usage.prompt_tokens == 5
        assert finish.usage.completion_tokens == 2

    def test_finish_details_fallback(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            convert_to_streaming_response,
        )

        response_object = {
            "choices": [
                {
                    "finish_reason": None,
                    "finish_details": "length",
                    "message": {"content": "Hi", "role": "assistant"},
                }
            ],
        }

        chunks = list(convert_to_streaming_response(response_object=response_object))
        assert chunks[-1].choices[0].finish_reason == "length"

    def test_tool_calls_in_streaming(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            convert_to_streaming_response_async,
        )
        import asyncio

        response_object = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "index": 0,
                    "message": {
                        "content": None,
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "NYC"}',
                                },
                            }
                        ],
                    },
                }
            ],
        }

        async def run():
            return [
                chunk
                async for chunk in convert_to_streaming_response_async(
                    response_object=response_object
                )
            ]

        chunks = asyncio.run(run())
        assert len(chunks) == 2
        assert chunks[0].choices[0].delta.tool_calls[0].id == "call_1"
        assert chunks[0].choices[0].delta.tool_calls[0].function.name == "get_weather"
        assert chunks[0].choices[0].finish_reason is None
        assert chunks[1].choices[0].delta.tool_calls is None
        assert chunks[1].choices[0].finish_reason == "tool_calls"

class TestConvertToStreamingResponseAsync:
    def test_none_raises(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            convert_to_streaming_response,
        )

        with pytest.raises(Exception, match="Error in response object format"):
            list(convert_to_streaming_response(response_object=None))

    def test_happy_path(self):
        import asyncio

        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            convert_to_streaming_response_async,
        )

        response_object = {
            "id": "msg_async_1",
            "model": "claude-3",
            "created": 1700000000,
            "system_fingerprint": "fp_xyz",
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {"content": "Hi there", "role": "assistant"},
                }
            ],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "total_tokens": 5,
            },
        }

        async def run():
            return [
                chunk
                async for chunk in convert_to_streaming_response_async(
                    response_object=response_object
                )
            ]

        chunks = asyncio.run(run())
        # Cached replay is sliced into word-shaped chunks to preserve
        # streaming cadence; joining the slices reconstructs the content.
        assert len(chunks) == 3
        assert all(c.id == "msg_async_1" for c in chunks)
        assert all(c.model == "claude-3" for c in chunks)
        assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Hi there"
        assert chunks[0].choices[0].finish_reason is None
        assert chunks[-1].choices[0].finish_reason == "stop"
        assert chunks[-1].usage.prompt_tokens == 3

    def test_preserves_reasoning_fields(self):
        import asyncio

        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            convert_to_streaming_response_async,
        )

        thinking_blocks = [
            {
                "type": "thinking",
                "thinking": "cached reasoning",
                "signature": "sig-cache",
            }
        ]
        annotations = [
            {
                "type": "url_citation",
                "url_citation": {
                    "start_index": 0,
                    "end_index": 5,
                    "title": "Cached source",
                    "url": "https://example.com/cached-source",
                },
            }
        ]
        response_object = {
            "id": "msg_async_reasoning_cache",
            "model": "claude-3",
            "created": 1700000000,
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {
                        "content": "Final answer",
                        "role": "assistant",
                        "reasoning_content": "cached reasoning",
                        "thinking_blocks": thinking_blocks,
                        "annotations": annotations,
                    },
                }
            ],
        }

        async def run():
            return [
                chunk
                async for chunk in convert_to_streaming_response_async(
                    response_object=response_object
                )
            ]

        chunks = asyncio.run(run())

        assert (
            "".join(c.choices[0].delta.content or "" for c in chunks) == "Final answer"
        )
        assert chunks[0].choices[0].delta.content is None
        assert chunks[0].choices[0].delta.reasoning_content == "cached reasoning"
        assert chunks[0].choices[0].delta.thinking_blocks == thinking_blocks
        last_content = max(
            i for i, c in enumerate(chunks) if c.choices[0].delta.content
        )
        assert chunks[last_content].choices[0].delta.annotations == annotations
        assert [
            i for i, c in enumerate(chunks) if c.choices[0].delta.get("annotations")
        ] == [last_content]
        assert not any(
            hasattr(c.choices[0].delta, "reasoning_content") for c in chunks[1:]
        )
        assert not any(
            hasattr(c.choices[0].delta, "thinking_blocks") for c in chunks[1:]
        )


class TestHandleInvalidParallelToolCalls:
    def test_none_input(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            handle_invalid_parallel_tool_calls,
        )

        assert handle_invalid_parallel_tool_calls(None) is None

    def test_normal_tool_calls_unchanged(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            handle_invalid_parallel_tool_calls,
        )
        from litellm.types.utils import ChatCompletionMessageToolCall, Function

        tool_calls = [
            ChatCompletionMessageToolCall(
                id="call_1",
                type="function",
                function=Function(name="get_weather", arguments='{"city": "NYC"}'),
            )
        ]
        result = handle_invalid_parallel_tool_calls(tool_calls)
        assert len(result) == 1
        assert result[0].function.name == "get_weather"

    def test_multi_tool_use_parallel_expanded(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            handle_invalid_parallel_tool_calls,
        )
        from litellm.types.utils import ChatCompletionMessageToolCall, Function

        tool_calls = [
            ChatCompletionMessageToolCall(
                id="call_1",
                type="function",
                function=Function(
                    name="multi_tool_use.parallel",
                    arguments=json.dumps(
                        {
                            "tool_uses": [
                                {
                                    "recipient_name": "functions.get_weather",
                                    "parameters": {"city": "NYC"},
                                },
                                {
                                    "recipient_name": "functions.get_time",
                                    "parameters": {"tz": "EST"},
                                },
                            ]
                        }
                    ),
                ),
            )
        ]
        result = handle_invalid_parallel_tool_calls(tool_calls)
        assert len(result) == 2
        assert result[0].function.name == "get_weather"
        assert result[0].id == "call_1_0"
        assert json.loads(result[0].function.arguments) == {"city": "NYC"}
        assert result[1].function.name == "get_time"
        assert result[1].id == "call_1_1"

    def test_every_multi_tool_use_parallel_call_is_expanded(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            handle_invalid_parallel_tool_calls,
        )
        from litellm.types.utils import ChatCompletionMessageToolCall, Function

        def parallel_call(call_id: str, names: list[str]) -> ChatCompletionMessageToolCall:
            return ChatCompletionMessageToolCall(
                id=call_id,
                type="function",
                function=Function(
                    name="multi_tool_use.parallel",
                    arguments=json.dumps(
                        {"tool_uses": [{"recipient_name": f"functions.{name}", "parameters": {}} for name in names]}
                    ),
                ),
            )

        def plain_call(call_id: str, name: str) -> ChatCompletionMessageToolCall:
            return ChatCompletionMessageToolCall(
                id=call_id, type="function", function=Function(name=name, arguments="{}")
            )

        result = handle_invalid_parallel_tool_calls(
            [
                parallel_call("p1", ["get_weather", "get_time"]),
                plain_call("c1", "get_news"),
                parallel_call("p2", ["search"]),
                plain_call("c2", "get_forecast"),
            ]
        )

        assert [(tool_call.id, tool_call.function.name) for tool_call in result] == [
            ("p1_0", "get_weather"),
            ("p1_1", "get_time"),
            ("c1", "get_news"),
            ("p2_0", "search"),
            ("c2", "get_forecast"),
        ]

    def test_invalid_json_returns_original(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            handle_invalid_parallel_tool_calls,
        )
        from litellm.types.utils import ChatCompletionMessageToolCall, Function

        tool_calls = [
            ChatCompletionMessageToolCall(
                id="call_1",
                type="function",
                function=Function(name="some_func", arguments="not valid json{{{"),
            )
        ]
        result = handle_invalid_parallel_tool_calls(tool_calls)
        assert len(result) == 1
        assert result[0].id == "call_1"

class TestShouldConvertToolCallToJsonMode:
    def test_returns_true_when_conditions_met(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            should_convert_tool_call_to_json_mode,
        )
        from litellm.constants import RESPONSE_FORMAT_TOOL_NAME

        tool_calls = [{"function": {"name": RESPONSE_FORMAT_TOOL_NAME}}]
        assert (
            should_convert_tool_call_to_json_mode(
                tool_calls=tool_calls, convert_tool_call_to_json_mode=True
            )
            is True
        )

    def test_returns_false_when_flag_off(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            should_convert_tool_call_to_json_mode,
        )
        from litellm.constants import RESPONSE_FORMAT_TOOL_NAME

        tool_calls = [{"function": {"name": RESPONSE_FORMAT_TOOL_NAME}}]
        assert (
            should_convert_tool_call_to_json_mode(
                tool_calls=tool_calls, convert_tool_call_to_json_mode=False
            )
            is False
        )

    def test_returns_false_when_wrong_tool_name(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            should_convert_tool_call_to_json_mode,
        )

        tool_calls = [{"function": {"name": "some_other_tool"}}]
        assert (
            should_convert_tool_call_to_json_mode(
                tool_calls=tool_calls, convert_tool_call_to_json_mode=True
            )
            is False
        )

    def test_returns_false_when_multiple_tool_calls(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            should_convert_tool_call_to_json_mode,
        )
        from litellm.constants import RESPONSE_FORMAT_TOOL_NAME

        tool_calls = [
            {"function": {"name": RESPONSE_FORMAT_TOOL_NAME}},
            {"function": {"name": "other"}},
        ]
        assert (
            should_convert_tool_call_to_json_mode(
                tool_calls=tool_calls, convert_tool_call_to_json_mode=True
            )
            is False
        )

    def test_returns_false_when_none(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            should_convert_tool_call_to_json_mode,
        )

        assert (
            should_convert_tool_call_to_json_mode(
                tool_calls=None, convert_tool_call_to_json_mode=True
            )
            is False
        )

class TestConvertToolCallToJsonMode:
    def test_converts_when_should(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            convert_tool_call_to_json_mode as convert_fn,
        )
        from litellm.constants import RESPONSE_FORMAT_TOOL_NAME
        from litellm.types.utils import ChatCompletionMessageToolCall, Function

        tool_calls = [
            ChatCompletionMessageToolCall(
                id="call_1",
                type="function",
                function=Function(
                    name=RESPONSE_FORMAT_TOOL_NAME,
                    arguments='{"key": "value"}',
                ),
            )
        ]
        message, finish_reason = convert_fn(
            tool_calls=tool_calls, convert_tool_call_to_json_mode=True
        )
        assert message is not None
        assert message.content == '{"key": "value"}'
        assert finish_reason == "stop"

    def test_no_conversion_when_flag_false(self):
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            convert_tool_call_to_json_mode as convert_fn,
        )
        from litellm.constants import RESPONSE_FORMAT_TOOL_NAME
        from litellm.types.utils import ChatCompletionMessageToolCall, Function

        tool_calls = [
            ChatCompletionMessageToolCall(
                id="call_1",
                type="function",
                function=Function(
                    name=RESPONSE_FORMAT_TOOL_NAME,
                    arguments='{"key": "value"}',
                ),
            )
        ]
        message, finish_reason = convert_fn(
            tool_calls=tool_calls, convert_tool_call_to_json_mode=False
        )
        assert message is None
        assert finish_reason is None

class TestConvertToModelResponseObjectEmbedding:
    def test_basic_embedding_response(self):
        from litellm.types.utils import EmbeddingResponse

        response_object = {
            "model": "text-embedding-ada-002",
            "object": "list",
            "data": [{"embedding": [0.1, 0.2, 0.3], "index": 0}],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 0,
                "total_tokens": 5,
            },
        }

        result = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=EmbeddingResponse(),
            response_type="embedding",
        )
        assert result.model == "text-embedding-ada-002"
        assert result.object == "list"
        assert result.data == [{"embedding": [0.1, 0.2, 0.3], "index": 0}]
        assert result.usage.prompt_tokens == 5

class TestConvertToModelResponseObjectAudioTranscription:
    def test_basic_transcription(self):
        from litellm.types.utils import TranscriptionResponse

        response_object = {
            "text": "Hello world",
            "language": "en",
            "duration": 1.5,
        }

        result = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=TranscriptionResponse(),
            response_type="audio_transcription",
        )
        assert result.text == "Hello world"
        assert result.language == "en"
        assert result.duration == 1.5

    def test_transcription_with_duration_usage(self):
        from litellm.types.utils import TranscriptionResponse

        response_object = {
            "text": "Hello",
            "usage": {"type": "duration", "seconds": 3.0},
        }

        result = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=TranscriptionResponse(),
            response_type="audio_transcription",
        )
        assert result.text == "Hello"
        assert result.usage.seconds == 3.0

    def test_transcription_with_token_usage(self):
        from litellm.types.utils import TranscriptionResponse

        response_object = {
            "text": "Hi",
            "usage": {
                "type": "tokens",
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "input_token_details": {"audio_tokens": 4, "text_tokens": 6},
            },
        }

        result = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=TranscriptionResponse(),
            response_type="audio_transcription",
        )
        assert result.text == "Hi"
        assert result.usage.input_tokens == 10
        assert result.usage.output_tokens == 5
        assert result.usage.input_token_details.audio_tokens == 4

    @pytest.mark.parametrize(
        ("hidden_params", "expected"),
        [
            (None, {"text": "Hello"}),
            ({"cache_hit": True}, {"text": "Hello", "request_id": "rid-1", "truncated": True}),
        ],
    )
    def test_request_id_and_truncation_come_back_only_from_the_cache(
        self, hidden_params: dict[str, object] | None, expected: dict[str, object]
    ) -> None:
        from litellm.types.utils import TranscriptionResponse

        result: Final = convert_to_model_response_object(
            response_object={"text": "Hello", "request_id": "rid-1", "truncated": True},
            model_response_object=TranscriptionResponse(),
            response_type="audio_transcription",
            hidden_params=hidden_params,
        )
        assert result.model_dump(exclude_none=True) == expected

    def test_parse_error_keeps_the_transcript_out_of_the_exception(self):
        import traceback

        from litellm.types.utils import TranscriptionResponse

        transcript: Final = "CANARYTRANSCRIPT customer account ending 2750"

        with pytest.raises(Exception, match="Invalid response object") as exc_info:
            convert_to_model_response_object(
                response_object={"text": transcript, "usage": {"type": "duration", "seconds": "not-a-number"}},
                model_response_object=TranscriptionResponse(),
                response_type="audio_transcription",
            )

        rendered: Final = "".join(traceback.format_exception(exc_info.value))
        assert "received_args=" in rendered
        assert "CANARYTRANSCRIPT" not in rendered

class TestConvertToModelResponseObjectRerank:
    def test_basic_rerank(self):
        from litellm.types.utils import RerankResponse

        response_object = {
            "id": "rerank-123",
            "meta": {"model": "rerank-v1"},
            "results": [{"index": 0, "relevance_score": 0.9}],
        }

        result = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=None,
            response_type="rerank",
        )
        assert result.id == "rerank-123"
        assert result.results[0]["relevance_score"] == 0.9

    @pytest.mark.parametrize("usage_key", ["usage", "provider_usage"])
    @pytest.mark.parametrize("supplied", [True, False])
    def test_rerank_keeps_the_provider_usage_on_both_overloads(self, usage_key: str, supplied: bool) -> None:
        from litellm.types.utils import RerankResponse

        usage: Final = {"search_units": 1, "cost": 0.002, "vendor_detail": {"tier": "x"}}
        response_object: Final = {"id": "rerank-123", "meta": None, "results": [], usage_key: usage}
        supplied_response: Final = RerankResponse() if supplied else None

        result: Final = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=supplied_response,
            response_type="rerank",
        )

        assert not supplied or result is supplied_response
        assert isinstance(result, RerankResponse)
        assert result.provider_usage == usage
        assert result.model_dump(by_alias=True)["usage"] == usage

    @pytest.mark.parametrize("malformed_usage", ["n/a", ["search_units", 1], 7, None])
    def test_rerank_with_malformed_provider_usage_still_converts(self, malformed_usage: object) -> None:
        from litellm.types.utils import RerankResponse

        result: Final = convert_to_model_response_object(
            response_object={"id": "rerank-123", "meta": None, "results": [], "usage": malformed_usage},
            model_response_object=None,
            response_type="rerank",
        )

        assert isinstance(result, RerankResponse)
        assert result.id == "rerank-123"
        assert result.provider_usage is None
        assert "usage" not in result.model_dump(by_alias=True)

    @pytest.mark.parametrize(
        ("incoming", "expected_usage"),
        [
            ({"usage": None}, None),
            ({"provider_usage": None}, None),
            ({"usage": "n/a"}, None),
            ({"usage": ["search_units", 1]}, None),
            ({"provider_usage": 7}, None),
            ({"usage": {"search_units": 2, "cost": 0.004}}, {"search_units": 2, "cost": 0.004}),
            ({"usage": None, "provider_usage": {"search_units": 2, "cost": 0.004}}, None),
            ({}, {"search_units": 1, "cost": 0.002}),
        ],
    )
    def test_rerank_updates_provider_usage_only_when_supplied(
        self, incoming: Mapping[str, object], expected_usage: Mapping[str, object] | None
    ) -> None:
        from litellm.types.utils import RerankResponse

        supplied: Final = RerankResponse(id="stale", results=[], usage={"search_units": 1, "cost": 0.002})

        result: Final = convert_to_model_response_object(
            response_object={"id": "rerank-123", "results": [], **incoming},
            model_response_object=supplied,
            response_type="rerank",
        )

        assert result is supplied
        assert result.id == "rerank-123"
        assert result.provider_usage == expected_usage

class TestConvertToModelResponseObjectCompletion:
    def test_tool_calls_finish_reason_override(self):
        response_object = {
            "id": "chatcmpl-1",
            "model": "gpt-4",
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {
                        "content": None,
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "NYC"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        }

        result = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=ModelResponse(),
        )
        assert result.choices[0].finish_reason == "tool_calls"

    def test_multiple_choices(self):
        response_object = {
            "id": "chatcmpl-2",
            "model": "gpt-4",
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {"content": "Answer A", "role": "assistant"},
                },
                {
                    "finish_reason": "stop",
                    "index": 1,
                    "message": {"content": "Answer B", "role": "assistant"},
                },
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        }

        result = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=ModelResponse(),
        )
        assert len(result.choices) == 2
        assert result.choices[0].message.content == "Answer A"
        assert result.choices[1].message.content == "Answer B"
        assert result.choices[1].index == 1

    def test_json_mode_conversion(self):
        from litellm.constants import RESPONSE_FORMAT_TOOL_NAME

        response_object = {
            "id": "chatcmpl-3",
            "model": "gpt-3.5-turbo",
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {
                        "content": None,
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": RESPONSE_FORMAT_TOOL_NAME,
                                    "arguments": '{"result": 42}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        }

        result = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=ModelResponse(),
            convert_tool_call_to_json_mode=True,
        )
        assert result.choices[0].message.content == '{"result": 42}'
        assert result.choices[0].finish_reason == "stop"

    def test_reasoning_content_extracted(self):
        response_object = {
            "id": "chatcmpl-4",
            "model": "o1",
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {
                        "content": "The answer is 4.",
                        "role": "assistant",
                        "reasoning_content": "2+2=4",
                    },
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        }

        result = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=ModelResponse(),
        )
        assert result.choices[0].message.content == "The answer is 4."
        assert result.choices[0].message.reasoning_content == "2+2=4"

    def test_reasoning_content_not_mirrored_into_provider_specific_fields(self):
        """Mirroring reasoning_content into provider_specific_fields made
        cache-replayed messages diverge from live Anthropic messages, which
        only set it top-level, breaking cache key stability (issue #27337)."""
        response_object = {
            "id": "chatcmpl-5",
            "model": "claude-sonnet-4-5",
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {
                        "content": "The answer is 4.",
                        "role": "assistant",
                        "reasoning_content": "2+2=4",
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "2+2=4",
                                "signature": "sig",
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        }

        result = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=ModelResponse(),
        )
        message = result.choices[0].message
        assert message.reasoning_content == "2+2=4"
        assert "reasoning_content" not in (message.provider_specific_fields or {})

    def test_response_none_raises(self):
        with pytest.raises(Exception, match="Invalid response object"):
            convert_to_model_response_object(
                response_object=None,
                model_response_object=ModelResponse(),
            )

    def test_model_response_none_raises(self):
        with pytest.raises(Exception, match="Invalid response object"):
            convert_to_model_response_object(
                response_object={
                    "choices": [
                        {
                            "message": {"content": "hi", "role": "assistant"},
                            "finish_reason": "stop",
                        }
                    ]
                },
                model_response_object=None,
            )


def test_convert_to_model_response_object_function_output():
    response_object = {
        "id": "chatcmpl-abc123",
        "object": "chat.completion",
        "created": 1699896916,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_abc123",
                            "type": "function",
                            "function": {
                                "name": "get_current_weather",
                                "arguments": '{\n"location": "Boston, MA"\n}',
                            },
                        }
                    ],
                },
                "logprobs": None,
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": 82,
            "completion_tokens": 17,
            "total_tokens": 99,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }

    result = convert_to_model_response_object(
        model_response_object=ModelResponse(),
        response_object=response_object,
        stream=False,
        start_time=datetime.now(),
        end_time=datetime.now(),
        hidden_params=None,
        _response_headers=None,
        convert_tool_call_to_json_mode=False,
    )

    assert isinstance(result, ModelResponse)
    assert result.id == "chatcmpl-abc123"
    assert result.object == "chat.completion"
    assert result.created == 1699896916
    assert result.model == "gpt-4o-mini"

    assert len(result.choices) == 1
    choice = result.choices[0]
    assert choice.index == 0
    assert isinstance(choice.message, Message)
    assert choice.message.role == "assistant"
    assert choice.message.content is None
    assert choice.finish_reason == "tool_calls"

    assert len(choice.message.tool_calls) == 1
    tool_call = choice.message.tool_calls[0]
    assert tool_call.id == "call_abc123"
    assert tool_call.type == "function"
    assert tool_call.function.name == "get_current_weather"
    assert tool_call.function.arguments == '{\n"location": "Boston, MA"\n}'

    assert result.usage.prompt_tokens == 82
    assert result.usage.completion_tokens == 17
    assert result.usage.total_tokens == 99
    assert result.usage.completion_tokens_details == CompletionTokensDetailsWrapper(reasoning_tokens=0)

    assert result._hidden_params is not None


@pytest.mark.parametrize(
    "vllm_choice_fields",
    [{"stop_reason": ", 5", "token_ids": [16, 11, 220]}, {"stop_reason": 151645}, {"stop_reason": None, "token_ids": None}],
    ids=["stop-string-with-token-ids", "stop-token", "natural-stop"],
)
def test_vllm_choice_fields_stay_on_the_choice_through_a_cache_round_trip(
    vllm_choice_fields: dict[str, object],
) -> None:
    upstream: Final = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "Qwen/Qwen3-0.6B",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "1, 2, 3, 4"},
                "finish_reason": "stop",
                **vllm_choice_fields,
            }
        ],
    }
    response: Final = convert_to_model_response_object(response_object=upstream, model_response_object=ModelResponse())
    assert isinstance(response, ModelResponse)
    cache_hit: Final = convert_to_model_response_object(
        response_object=json.loads(response.model_dump_json()), model_response_object=ModelResponse()
    )
    assert isinstance(cache_hit, ModelResponse)

    dumped_choices: Final = [json.loads(rebuilt.model_dump_json())["choices"][0] for rebuilt in (response, cache_hit)]
    assert [{field: choice.get(field, "missing") for field in vllm_choice_fields} for choice in dumped_choices] == [
        vllm_choice_fields,
        vllm_choice_fields,
    ]


@pytest.mark.parametrize(
    "vllm_choice_fields",
    [{"stop_reason": ", 5", "token_ids": [16, 11, 220]}, {"stop_reason": None, "token_ids": None}],
    ids=["stop-string-with-token-ids", "natural-stop"],
)
def test_vllm_choice_fields_cached_only_under_provider_specific_fields_come_back_on_the_choice(
    vllm_choice_fields: dict[str, object],
) -> None:
    cached_before_upgrade: Final = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "Qwen/Qwen3-0.6B",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "1, 2, 3, 4"},
                "finish_reason": "stop",
                "provider_specific_fields": vllm_choice_fields,
            }
        ],
    }
    cache_hit: Final = convert_to_model_response_object(
        response_object=cached_before_upgrade, model_response_object=ModelResponse()
    )
    assert isinstance(cache_hit, ModelResponse)

    dumped_choice: Final = json.loads(cache_hit.model_dump_json())["choices"][0]
    assert {field: dumped_choice.get(field, "missing") for field in vllm_choice_fields} == vllm_choice_fields


@pytest.mark.parametrize(
    "reported_cost",
    [
        float("nan"),
        float("inf"),
        {"input_tokens_cost": 0.0001, "request_cost": 0.005, "total_cost": float("nan")},
        {"input_tokens_cost": float("inf"), "request_cost": 0.005, "total_cost": 0.0051},
    ],
    ids=["nan", "inf", "breakdown-with-nan-total", "breakdown-with-inf-part"],
)
def test_a_non_finite_provider_usage_cost_is_dropped_so_the_response_is_strict_json(reported_cost: object):
    response: Final = convert_to_model_response_object(
        response_object={
            "id": "chatcmpl-non-finite-cost",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4, "cost": reported_cost},
        },
        model_response_object=ModelResponse(),
    )

    usage: Final = json.loads(json.dumps(response.model_dump(), allow_nan=False))["usage"]
    assert "cost" not in usage
    assert usage["total_tokens"] == 4


def test_a_finite_provider_cost_breakdown_with_non_string_keys_is_kept():
    response: Final = convert_to_model_response_object(
        response_object={
            "id": "chatcmpl-int-key-cost",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4, "cost": {1: 0.5}},
        },
        model_response_object=ModelResponse(),
    )

    assert response.usage.cost == {1: 0.5}


_URL_CITATION: Final = {
    "type": "url_citation",
    "url_citation": {
        "url": "https://example.com",
        "title": "Example",
        "content": "cited snippet",
        "start_index": 0,
        "end_index": 4,
    },
}
_FILE_ANNOTATION: Final = {
    "type": "file",
    "file": {"hash": "abc123", "name": "report.pdf", "content": [{"type": "text", "text": "parsed page"}]},
}


def _message_with_annotations(annotations: list[dict[str, object]]) -> Message:
    response: Final = {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 1712697600,
        "model": "z-ai/glm-5.3",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "done", "annotations": annotations},
            }
        ],
        "usage": {"completion_tokens": 1, "prompt_tokens": 1, "total_tokens": 2},
    }
    return convert_to_model_response_object(
        response_object=response, model_response_object=ModelResponse(), response_type="completion"
    ).choices[0].message


def test_annotations_typed_other_than_url_citation_move_to_provider_specific_fields() -> None:
    untyped_annotation: Final = {"start_index": 0, "end_index": 4}
    message: Final = _message_with_annotations([_URL_CITATION, untyped_annotation, _FILE_ANNOTATION])

    assert message.annotations == [_URL_CITATION, untyped_annotation]
    assert message.provider_specific_fields["annotations"] == [_FILE_ANNOTATION]


def test_url_citation_annotations_keep_provider_keys() -> None:
    message: Final = _message_with_annotations([_URL_CITATION])

    assert message.annotations == [_URL_CITATION]
    assert "annotations" not in (message.provider_specific_fields or {})


@pytest.mark.parametrize(
    ("tool_calls", "expected"),
    (
        ([ChatCompletionMessageToolCall(function=Function(name="json_tool_call", arguments="{}"))], True),
        ([ChatCompletionMessageToolCall(function=Function(name="other", arguments="{}"))], False),
        ([{"function": {"name": "json_tool_call", "arguments": "{}"}}], True),
        ([{"id": "x"}], False),
    ),
)
def test_json_mode_tool_call_detection_reads_models_and_dicts_alike(tool_calls: list[object], expected: bool) -> None:
    assert should_convert_tool_call_to_json_mode(tool_calls, convert_tool_call_to_json_mode=True) is expected


_ZERO_USAGE: Final = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


@pytest.mark.parametrize(
    ("usage_fields", "expected_usage_missing"),
    [
        pytest.param({}, True, id="usage omitted"),
        pytest.param({"usage": None}, True, id="usage null"),
        pytest.param({"usage": _ZERO_USAGE}, None, id="usage reported as zero"),
        pytest.param({"usage": {**_ZERO_USAGE, "prompt_tokens": 3, "total_tokens": 3}}, None, id="usage reported"),
    ],
)
def test_completion_response_without_provider_usage_is_marked_usage_missing(
    usage_fields: dict[str, object], expected_usage_missing: bool | None
) -> None:
    model_response: Final = ModelResponse()
    setattr(model_response, "usage", Usage())

    result: Final = convert_to_model_response_object(
        response_object={
            "id": "chatcmpl-usage-check",
            "object": "chat.completion",
            "created": 1784657740,
            "model": "mistral-small-latest",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi."}}],
            **usage_fields,
        },
        model_response_object=model_response,
        response_type="completion",
    )

    assert isinstance(result, ModelResponse)
    assert result.hidden_params.get("usage_missing") is expected_usage_missing


_CITED_CONTENT: Final = (
    {"type": "text", "text": "Sunny, high of 17 C"},
    {"type": "reference", "reference_ids": [1]},
    {"type": "text", "text": ". No alerts"},
    {"type": "reference", "reference_ids": [2, 3]},
    {"type": "text", "text": "."},
)


def _message_from_provider(message: Mapping[str, object]) -> Message:
    result: Final = convert_to_model_response_object(
        response_object={
            "id": "chatcmpl-content-parts",
            "object": "chat.completion",
            "created": 1784657740,
            "model": "mistral-medium-3-5",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **message}}],
            "usage": _ZERO_USAGE,
        },
        model_response_object=ModelResponse(),
        response_type="completion",
    )
    assert isinstance(result, ModelResponse)
    return result.choices[0].message


def test_cited_content_list_becomes_text_and_keeps_its_references() -> None:
    """Regression for https://github.com/BerriAI/litellm/issues/46209."""
    message: Final = _message_from_provider({"content": list(_CITED_CONTENT)})
    references: Final = message.provider_specific_fields["references"]

    assert message.content == "Sunny, high of 17 C. No alerts."
    assert [reference["reference_ids"] for reference in references] == [[1], [2, 3]]
    assert [message.content[: reference["text_offset"]] for reference in references] == [
        "Sunny, high of 17 C",
        "Sunny, high of 17 C. No alerts",
    ]


def test_content_list_thinking_text_becomes_reasoning_content() -> None:
    message: Final = _message_from_provider(
        {
            "content": [
                {"type": "thinking", "thinking": "Check the sky."},
                {"type": "thinking", "thinking": "Then answer."},
                {"type": "text", "text": "Sunny."},
            ]
        }
    )

    assert message.reasoning_content == "Check the sky.\nThen answer."
    assert message.content == "Sunny."
    assert "references" not in (message.provider_specific_fields or {})


def test_mistral_think_chunks_stay_out_of_reasoning_content() -> None:
    message: Final = _message_from_provider(
        {
            "content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": "Check "}, {"type": "text", "text": "the sky."}]},
                {"type": "text", "text": "Sunny."},
            ]
        }
    )

    assert getattr(message, "reasoning_content", None) is None
    assert message.content == "Sunny."


def test_reasoning_the_provider_sent_beside_thinking_parts_wins() -> None:
    message: Final = _message_from_provider(
        {"content": [{"type": "thinking", "thinking": "From parts."}, {"type": "text", "text": "Sunny."}], "reasoning_content": "From field."}
    )

    assert message.reasoning_content == "From field."
    assert message.content == "Sunny."


@pytest.mark.parametrize(
    ("summary", "expected_reasoning"),
    [
        pytest.param([{"type": "summary_text", "text": "Ball is x.", "signature": "sig-1"}], "Ball is x.", id="summarized"),
        pytest.param([{"type": "summary_text", "text": "Half "}, {"type": "summary_text", "text": "of it."}], "Half of it.", id="two summaries"),
        pytest.param([{"type": "summary_text", "text": "", "signature": "sig-1"}], None, id="signature only"),
    ],
)
def test_databricks_reasoning_part_becomes_reasoning_content(
    summary: list[dict[str, str]], expected_reasoning: str | None
) -> None:
    message: Final = _message_from_provider(
        {"content": [{"type": "reasoning", "summary": summary}, {"type": "text", "text": "The ball costs $0.05."}]}
    )

    assert getattr(message, "reasoning_content", None) == expected_reasoning
    assert message.content == "The ball costs $0.05."


@pytest.mark.parametrize("reasoning_field", ["reasoning_content", "reasoning"])
def test_content_list_without_thinking_keeps_the_reasoning_sent_beside_it(reasoning_field: str) -> None:
    message: Final = _message_from_provider({"content": list(_CITED_CONTENT), reasoning_field: "Check the sky."})

    assert message.reasoning_content == "Check the sky."
    assert message.content == "Sunny, high of 17 C. No alerts."


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        pytest.param([], "", id="empty list"),
        pytest.param([{"type": "text", "text": None}, {"type": "text", "text": "Hi."}], "Hi.", id="null text"),
        pytest.param([{"type": "reference", "reference_ids": [1]}], "", id="only a reference"),
        pytest.param("Hi.", "Hi.", id="plain string"),
        pytest.param(None, None, id="null content"),
    ],
)
def test_message_content_is_always_a_string_or_none(content: object, expected: str | None) -> None:
    assert _message_from_provider({"content": content}).content == expected


def test_content_list_beside_tool_calls_keeps_both() -> None:
    tool_call: Final = {"id": "call_1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}
    message: Final = _message_from_provider({"content": list(_CITED_CONTENT), "tool_calls": [tool_call]})

    assert message.content == "Sunny, high of 17 C. No alerts."
    assert [call.function.name for call in message.tool_calls] == ["web_search"]


def test_references_do_not_replace_citations_the_provider_already_sent() -> None:
    sent: Final = [{"url": "https://example.com"}]
    message: Final = _message_from_provider({"content": list(_CITED_CONTENT), "citations": sent})

    assert message.provider_specific_fields["citations"] == sent
    assert [reference["reference_ids"] for reference in message.provider_specific_fields["references"]] == [[1], [2, 3]]


def test_text_part_citations_come_back_one_list_per_text_part_pointing_into_content() -> None:
    first: Final = {"type": "char_location", "cited_text": "sunny", "document_index": 0}
    second: Final = {"type": "char_location", "cited_text": "17 C", "document_index": 1}
    message: Final = _message_from_provider(
        {
            "content": [
                {"type": "text", "text": "Sunny", "citations": [first]},
                {"type": "text", "text": ", "},
                {"type": "text", "text": "high of 17 C", "citations": [second]},
                {"type": "text", "text": "."},
            ]
        }
    )

    assert message.content == "Sunny, high of 17 C."
    assert message.provider_specific_fields["citations"] == [
        [{**first, "text_offset": 0, "text_length": 5}],
        [{**second, "text_offset": 7, "text_length": 12}],
    ]


def test_image_parts_come_back_as_message_images() -> None:
    message: Final = _message_from_provider(
        {"content": [{"type": "text", "text": "Here it is."}, {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}
    )

    assert message.content == "Here it is."
    assert [image["image_url"]["url"] for image in message.images] == ["https://example.com/a.png"]


@pytest.mark.parametrize(
    "content", [pytest.param("Hi.", id="string content"), pytest.param([{"type": "text", "text": "Hi."}], id="content list")]
)
def test_an_empty_images_list_the_provider_sent_comes_back_empty(content: object) -> None:
    assert _message_from_provider({"content": content, "images": []}).images == []


def test_dropped_content_parts_are_logged_by_type(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="LiteLLM"):
        message: Final = _message_from_provider({"content": [{"type": "input_audio", "input_audio": {}}, "stray", *_CITED_CONTENT]})

    assert message.content == "Sunny, high of 17 C. No alerts."
    assert "types: input_audio, str" in caplog.text
