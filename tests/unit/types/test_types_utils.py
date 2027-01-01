import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Protocol, cast

import pytest
from openai.types.completion_choice import CompletionChoice

from litellm.litellm_core_utils.hidden_params import HIDDEN_PARAMS_ATTR
from litellm.types.agents import (
    AgentCreateResponse,
    AgentDeleteResult,
    AgentListResponse,
    AgentVersionsResponse,
    LiteLLMSendMessageResponse,
)
from litellm.types.containers.main import ContainerFileObject, ContainerObject
from litellm.types.google_genai.main import GenerateContentResponse
from litellm.types.interactions.generated import (
    CancelInteractionResult,
    DeleteInteractionResult,
    InteractionsAPIResponse,
    InteractionsAPIStreamingResponse,
)
from litellm.types.responses.main import DeleteResponseResult
from litellm.types.utils import (
    Delta,
    EmbeddingResponse,
    HiddenParams,
    ImageObject,
    ImageResponse,
    LiteLLMBatch,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    TextChoices,
    TextCompletionResponse,
    all_litellm_params,
    is_decisions_model_mode,
    normalize_legacy_decisions_mode,
    Usage,
    text_tokens_without_nested_reasoning,
)


class _DictHiddenParamsAccessor(Protocol):
    @property
    def hidden_params(self) -> dict[str, object]: ...

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, object]) -> None: ...


@pytest.mark.parametrize(
    ("mode", "expected"),
    (("decisions", True), ("evaluation", False), ("chat", False), (None, False)),
)
def test_is_decisions_model_mode(mode: str | None, expected: bool) -> None:
    assert is_decisions_model_mode(mode) is expected


@pytest.mark.parametrize(
    ("mode", "expected"),
    (("evaluation", "decisions"), ("decisions", "decisions"), ("chat", "chat"), (None, None)),
)
def test_normalize_legacy_decisions_mode(mode: str | None, expected: str | None) -> None:
    assert normalize_legacy_decisions_mode(mode) == expected


def test_rust_is_a_known_litellm_param():
    assert "rust" in all_litellm_params


def test_hidden_params_response_ms():
    hidden_params = HiddenParams()
    setattr(hidden_params, "_response_ms", 100)
    hidden_params_dict = hidden_params.model_dump()
    assert hidden_params_dict.get("_response_ms") == 100


@pytest.mark.parametrize("response_type", (ModelResponse, ModelResponseStream, EmbeddingResponse))
def test_hidden_params_public_accessor_preserves_identity_and_instance_isolation(
    response_type: type[ModelResponse] | type[ModelResponseStream] | type[EmbeddingResponse],
) -> None:
    response: Final = response_type()
    other_response: Final = response_type()

    assert response.hidden_params is response._hidden_params

    response.hidden_params["public_key"] = "visible"
    assert response._hidden_params["public_key"] == "visible"
    assert response.hidden_params is not other_response.hidden_params
    assert "public_key" not in other_response.hidden_params

    replacement: Final = {"replacement_key": "replacement_value"}
    response.hidden_params = replacement
    assert response._hidden_params is replacement
    assert response.hidden_params is replacement


def test_text_completion_response_hidden_params_setter_preserves_identity() -> None:
    response: Final = TextCompletionResponse(id="response-id", choices=[], created=1, model="model")
    replacement: Final = HiddenParams(model_id="replacement")

    response.hidden_params = replacement

    assert response._hidden_params is replacement
    assert response.hidden_params["model_id"] == "replacement"


@pytest.mark.parametrize(
    "supplied, expected",
    (
        ([TextChoices(index=2, text="Hello", finish_reason="length")], [(2, "Hello", "length")]),
        ([{"index": 2, "text": "Hello", "finish_reason": "length"}], [(2, "Hello", "length")]),
        (
            [TextChoices(index=0, text="Hi"), {"index": 1, "text": "Hey", "finish_reason": "stop"}],
            [(0, "Hi", None), (1, "Hey", "stop")],
        ),
        (None, [(0, None, None)]),
    ),
    ids=("instance", "dict", "several", "omitted"),
)
@pytest.mark.parametrize("stream", (False, True))
def test_text_completion_response_keeps_supplied_choices(
    stream: bool,
    supplied: list[TextChoices | dict[str, object]] | None,
    expected: list[tuple[int, str | None, str | None]],
) -> None:
    response: Final = TextCompletionResponse(model="model", choices=supplied, stream=stream)

    assert [(choice.index, choice.text, choice.finish_reason) for choice in response.choices] == expected
    assert response.object == ("text_completion.chunk" if stream else "text_completion")


@pytest.mark.parametrize(("stream", "expected"), ((False, []), (True, [{"index": 0}])), ids=("response", "chunk"))
def test_text_completion_chunk_built_from_no_choices_has_one_blank_choice_to_write_to(
    stream: bool, expected: list[dict[str, int]]
) -> None:
    response: Final = TextCompletionResponse(model="model", choices=[], stream=stream)

    assert [choice.model_dump(exclude_none=True) for choice in response.choices] == expected


@pytest.mark.parametrize(
    "supplied",
    (
        [CompletionChoice(index=2, text="Hello", finish_reason="length")],
        (TextChoices(index=2, text="Hello", finish_reason="length"),),
        [{"index": 2, "text": "Hello", "finish_reason": "length", "logprobs": {"tokens": ["Hello"]}}],
    ),
    ids=("openai_choice", "tuple", "partial_logprobs"),
)
def test_text_completion_chunk_keeps_text_of_other_choice_shapes(supplied: Sequence[object]) -> None:
    response: Final = TextCompletionResponse(model="model", choices=supplied, stream=True)

    assert [choice.model_dump(exclude_none=True) for choice in response.choices] == [
        {"index": 2, "text": "Hello", "finish_reason": "length"}
    ]


@pytest.mark.parametrize(
    "supplied",
    (
        [StreamingChoices(index=0, delta=Delta(content="Hi")), StreamingChoices(index=1, delta=Delta(content="Hey"))],
        [StreamingChoices(index=0, delta=Delta(content="Hi")).model_dump()],
        [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
        [None],
    ),
    ids=("chat_choices", "chat_choice_dict", "chat_message_dict", "none"),
)
def test_text_completion_chunk_without_text_choices_has_one_blank_choice(supplied: Sequence[object]) -> None:
    response: Final = TextCompletionResponse(model="model", choices=supplied, stream=True)

    assert [choice.model_dump(exclude_none=True) for choice in response.choices] == [{"index": 0}]


@pytest.mark.parametrize("chat_field", ("delta", "message"))
def test_text_completion_chunk_keeps_text_of_a_dict_with_a_chat_field(chat_field: str) -> None:
    supplied: Final = {"index": 2, "text": "Hello", "finish_reason": "length", chat_field: None}

    response: Final = TextCompletionResponse(model="model", choices=[supplied], stream=True)

    assert [(choice.index, choice.text, choice.finish_reason) for choice in response.choices] == [
        (2, "Hello", "length")
    ]


def test_editing_a_text_completion_chunk_leaves_the_supplied_choice_alone() -> None:
    supplied: Final = TextChoices(text="Hello")
    response: Final = TextCompletionResponse(model="model", choices=[supplied], stream=True)

    response.choices[0].text = "edited"

    assert supplied.text == "Hello"


def test_image_response_hidden_params_setter_preserves_identity() -> None:
    response: Final = ImageResponse(created=1, data=[])
    replacement: Final = {"response_cost": 0.25}

    response.hidden_params = replacement

    assert response._hidden_params is replacement
    assert response.hidden_params["response_cost"] == 0.25


@pytest.mark.parametrize(
    "response",
    (
        AgentCreateResponse.model_construct(),
        AgentDeleteResult.model_construct(),
        AgentListResponse.model_construct(),
        AgentVersionsResponse.model_construct(),
        LiteLLMSendMessageResponse.model_construct(),
        ContainerObject.model_construct(),
        ContainerFileObject.model_construct(),
        GenerateContentResponse(),
        InteractionsAPIResponse.model_construct(),
        InteractionsAPIStreamingResponse.model_construct(),
        DeleteInteractionResult.model_construct(),
        CancelInteractionResult.model_construct(),
        DeleteResponseResult.model_construct(),
    ),
)
def test_hidden_params_public_accessor_updates_its_backing_storage(
    response: _DictHiddenParamsAccessor,
) -> None:
    current: Final = response.hidden_params
    assert cast(object, getattr(response, HIDDEN_PARAMS_ATTR)) is current

    replacement: Final = {"replacement": "visible"}
    response.hidden_params = replacement
    assert cast(object, getattr(response, HIDDEN_PARAMS_ATTR)) is replacement


def test_chat_completion_delta_tool_call():
    from litellm.types.utils import ChatCompletionDeltaToolCall, Function

    tool = ChatCompletionDeltaToolCall(
        id="call_m87w",
        function=Function(
            arguments='{"location": "San Francisco", "unit": "imperial"}',
            name="get_current_weather",
        ),
        type="function",
        index=0,
    )

    assert "function" in tool


def test_empty_choices():
    from litellm.types.utils import Choices

    Choices()


@pytest.mark.parametrize("single_choice_form", ("streaming_choice", "dict", "openai_chunk_choice"))
def test_model_response_stream_keeps_a_single_choice_passed_without_a_list(single_choice_form: str) -> None:
    from openai.types.chat.chat_completion_chunk import Choice as OpenAIChunkChoice
    from openai.types.chat.chat_completion_chunk import ChoiceDelta

    from litellm.types.utils import Delta, StreamingChoices

    streaming_choice: Final = StreamingChoices(
        index=3, delta=Delta(role="assistant", content="Hello"), finish_reason="stop"
    )
    single_choice: Final = {
        "streaming_choice": streaming_choice,
        "dict": streaming_choice.model_dump(),
        "openai_chunk_choice": OpenAIChunkChoice(
            index=3, delta=ChoiceDelta(role="assistant", content="Hello"), finish_reason="stop"
        ),
    }[single_choice_form]

    chunk: Final = ModelResponseStream(choices=single_choice)

    assert chunk.model_dump()["choices"] == ModelResponseStream(choices=[single_choice]).model_dump()["choices"]
    assert [(c.index, c.delta.role, c.delta.content, c.finish_reason) for c in chunk.choices] == [
        (3, "assistant", "Hello", "stop")
    ]


def test_usage_dump():
    from litellm.types.utils import (
        CompletionTokensDetailsWrapper,
        PromptTokensDetailsWrapper,
        Usage,
    )

    current_usage = Usage(
        completion_tokens=37,
        prompt_tokens=7,
        total_tokens=44,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            accepted_prediction_tokens=None,
            audio_tokens=None,
            reasoning_tokens=0,
            rejected_prediction_tokens=None,
            text_tokens=None,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=None,
            cached_tokens=None,
            text_tokens=7,
            image_tokens=None,
            web_search_requests=1,
        ),
        web_search_requests=None,
    )

    assert current_usage.prompt_tokens_details.web_search_requests == 1

    new_usage = Usage(**current_usage.model_dump())
    assert new_usage.prompt_tokens_details.web_search_requests == 1


def test_prompt_tokens_details_maps_nested_cache_creation_input_tokens():
    """Regression (LIT-5757): DashScope nests the Anthropic-spelled
    cache_creation_input_tokens inside prompt_tokens_details. It must populate
    the canonical cache_write_tokens/cache_creation_tokens pair, without
    overriding an explicitly provided canonical value."""
    from litellm.types.utils import PromptTokensDetailsWrapper

    nested: Final = PromptTokensDetailsWrapper(cached_tokens=0, text_tokens=2059, cache_creation_input_tokens=2048)
    assert nested.cache_write_tokens == 2048
    assert nested.cache_creation_tokens == 2048

    explicit: Final = PromptTokensDetailsWrapper(cache_write_tokens=100, cache_creation_input_tokens=2048)
    assert explicit.cache_write_tokens == 100
    assert explicit.cache_creation_tokens == 100

    non_int: Final = PromptTokensDetailsWrapper(cache_creation_input_tokens=None)
    assert not hasattr(non_int, "cache_write_tokens")


def test_prompt_tokens_details_preserves_qwen_cache_type():
    from litellm.types.utils import PromptTokensDetailsWrapper

    details = PromptTokensDetailsWrapper(
        cached_tokens=1889,
        cache_creation_input_tokens=0,
        cache_type="ephemeral",
    )

    assert details.cache_type == "ephemeral"
    assert details.model_dump()["cache_type"] == "ephemeral"


@pytest.mark.parametrize("cache_type", [1, {"mode": "explicit"}, ["ephemeral"]])
def test_usage_ignores_a_non_string_cache_type(cache_type: object):
    from litellm.types.utils import Usage

    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=0,
        prompt_tokens_details={"cached_tokens": 600, "cache_type": cache_type},
    )

    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 600
    assert getattr(usage.prompt_tokens_details, "cache_type", None) is None


def test_custom_pricing_accepts_qwen_explicit_cache_rate():
    from litellm.types.utils import CustomPricingLiteLLMParams

    pricing = CustomPricingLiteLLMParams(
        cache_read_input_token_cost=2e-07,
        explicit_cache_read_input_token_cost=1e-07,
    )

    assert pricing.cache_read_input_token_cost == 2e-07
    assert pricing.explicit_cache_read_input_token_cost == 1e-07


def test_usage_server_tool_use_dict_is_coerced_and_round_trips():
    from litellm.types.utils import ServerToolUse, Usage

    current_usage = Usage(
        completion_tokens=1,
        prompt_tokens=1,
        total_tokens=2,
        server_tool_use={"web_search_requests": 1},
    )

    assert isinstance(current_usage.server_tool_use, ServerToolUse)
    assert current_usage.server_tool_use.web_search_requests == 1

    new_usage = Usage(**current_usage.model_dump())
    assert isinstance(new_usage.server_tool_use, ServerToolUse)
    assert new_usage.server_tool_use.web_search_requests == 1


def test_usage_converts_server_tool_use_dict():
    from litellm.types.utils import ServerToolUse, Usage

    usage = Usage(
        completion_tokens=2,
        prompt_tokens=1,
        total_tokens=3,
        server_tool_use={"web_search_requests": 4, "tool_search_requests": 1},
    )

    assert isinstance(usage.server_tool_use, ServerToolUse)
    assert usage.server_tool_use.web_search_requests == 4
    assert usage.server_tool_use["web_search_requests"] == 4
    assert usage.server_tool_use.tool_search_requests == 1
    with pytest.raises(KeyError):
        usage.server_tool_use["unknown_metric"]

    round_trip = Usage(**usage.model_dump())
    assert isinstance(round_trip.server_tool_use, ServerToolUse)
    assert round_trip.server_tool_use.web_search_requests == 4
    assert round_trip.server_tool_use["web_search_requests"] == 4
    assert round_trip.server_tool_use.tool_search_requests == 1


def test_usage_completion_tokens_details_text_tokens():
    from litellm.types.utils import Usage

    # Test data from the reported issue
    usage_data = {
        "completion_tokens": 77,
        "prompt_tokens": 11937,
        "total_tokens": 12014,
        "completion_tokens_details": {
            "accepted_prediction_tokens": None,
            "audio_tokens": None,
            "reasoning_tokens": 65,
            "rejected_prediction_tokens": None,
            "text_tokens": 12,
        },
        "prompt_tokens_details": {
            "audio_tokens": None,
            "cached_tokens": None,
            "text_tokens": 11937,
            "image_tokens": None,
        },
    }

    # Create Usage object
    u = Usage(**usage_data)

    # Verify the object has the text_tokens field
    assert hasattr(u.completion_tokens_details, "text_tokens")
    assert u.completion_tokens_details.text_tokens == 12

    # Get model_dump output
    dump_result = u.model_dump()

    # Verify text_tokens is present in the model_dump output
    assert "completion_tokens_details" in dump_result
    assert "text_tokens" in dump_result["completion_tokens_details"]
    assert dump_result["completion_tokens_details"]["text_tokens"] == 12

    # Verify the full completion_tokens_details structure
    expected_completion_details = {
        "accepted_prediction_tokens": None,
        "audio_tokens": None,
        "reasoning_tokens": 65,
        "rejected_prediction_tokens": None,
        "text_tokens": 12,
        "image_tokens": None,
        "video_tokens": None,
    }
    assert dump_result["completion_tokens_details"] == expected_completion_details

    # Verify round-trip serialization works
    new_usage = Usage(**dump_result)
    assert new_usage.completion_tokens_details.text_tokens == 12


def test_chat_completion_token_logprob_null_top_logprobs():
    """
    Test that ChatCompletionTokenLogprob normalizes null top_logprobs to [].

    Some providers return null for top_logprobs when logprobs=true but
    top_logprobs is unset. The OpenAI spec requires top_logprobs to be an array.

    Regression test for https://github.com/BerriAI/litellm/issues/21932
    """
    from litellm.types.utils import ChatCompletionTokenLogprob

    logprob = ChatCompletionTokenLogprob(
        token="Hello",
        bytes=[72, 101, 108, 108, 111],
        logprob=-0.31725305,
        top_logprobs=None,
    )
    assert logprob.top_logprobs == []
    assert isinstance(logprob.top_logprobs, list)


def test_chat_completion_token_logprob_valid_top_logprobs():
    """
    Test that ChatCompletionTokenLogprob still accepts valid top_logprobs arrays.
    """
    from litellm.types.utils import ChatCompletionTokenLogprob, TopLogprob

    logprob = ChatCompletionTokenLogprob(
        token="Hello",
        bytes=[72, 101, 108, 108, 111],
        logprob=-0.31725305,
        top_logprobs=[
            TopLogprob(token="Hello", logprob=-0.31725305, bytes=[72, 101, 108, 108, 111]),
            TopLogprob(token="Hi", logprob=-1.3190403, bytes=[72, 105]),
        ],
    )
    assert len(logprob.top_logprobs) == 2
    assert logprob.top_logprobs[0].token == "Hello"


def test_choice_logprobs_with_null_top_logprobs():
    """
    Test that ChoiceLogprobs correctly parses content tokens that have
    null top_logprobs (the full nested parsing path).

    Regression test for https://github.com/BerriAI/litellm/issues/21932
    """
    from litellm.types.utils import ChoiceLogprobs

    logprobs_dict = {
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
        ]
    }

    result = ChoiceLogprobs(**logprobs_dict)
    assert result.content is not None
    assert len(result.content) == 2
    for token_logprob in result.content:
        assert token_logprob.top_logprobs == []
        assert isinstance(token_logprob.top_logprobs, list)


def test_chat_completion_token_logprob_invalid_top_logprobs_rejected():
    """
    Test that invalid (non-list, non-null) top_logprobs values are still
    rejected by Pydantic validation. The validator only normalizes null,
    it does not coerce other invalid types.
    """
    from pydantic import ValidationError

    from litellm.types.utils import ChatCompletionTokenLogprob

    with pytest.raises(ValidationError):
        ChatCompletionTokenLogprob(
            token="Hello",
            bytes=[72, 101, 108, 108, 111],
            logprob=-0.31725305,
            top_logprobs="invalid_string",
        )


# ---------------------------------------------------------------------------
# native_finish_reason in provider_specific_fields
# ---------------------------------------------------------------------------


class TestNativeFinishReason:
    """Choices exposes the raw provider finish_reason in provider_specific_fields
    when it differs from the mapped OpenAI-compatible value."""

    def test_provider_reason_exposed_when_mapped(self):
        from litellm.types.utils import Choices

        choice = Choices(finish_reason="end_turn")
        assert choice.finish_reason == "stop"
        assert choice.provider_specific_fields["native_finish_reason"] == "end_turn"

    def test_provider_reason_not_set_when_already_openai(self):
        from litellm.types.utils import Choices

        choice = Choices(finish_reason="stop")
        assert choice.finish_reason == "stop"
        assert not hasattr(choice, "provider_specific_fields")

    def test_provider_reason_merged_with_existing_fields(self):
        from litellm.types.utils import Choices

        choice = Choices(
            finish_reason="max_tokens",
            provider_specific_fields={"citations": [{"url": "http://example.com"}]},
        )
        assert choice.finish_reason == "length"
        assert choice.provider_specific_fields["native_finish_reason"] == "max_tokens"
        assert choice.provider_specific_fields["citations"] == [{"url": "http://example.com"}]

    def test_gemini_safety_reason_exposed(self):
        from litellm.types.utils import Choices

        choice = Choices(finish_reason="SAFETY")
        assert choice.finish_reason == "content_filter"
        assert choice.provider_specific_fields["native_finish_reason"] == "SAFETY"

    def test_anthropic_tool_use_reason_exposed(self):
        from litellm.types.utils import Choices

        choice = Choices(finish_reason="tool_use")
        assert choice.finish_reason == "tool_calls"
        assert choice.provider_specific_fields["native_finish_reason"] == "tool_use"

    def test_max_tokens_reason_exposed(self):
        from litellm.types.utils import Choices

        choice = Choices(finish_reason="MAX_TOKENS")
        assert choice.finish_reason == "length"
        assert choice.provider_specific_fields["native_finish_reason"] == "MAX_TOKENS"


def test_delta_maps_reasoning_to_reasoning_content():
    """
    Test that Delta maps 'reasoning' field to 'reasoning_content'.

    Providers like Cerebras and Groq return delta.reasoning for gpt-oss models,
    but LiteLLM expects delta.reasoning_content.
    """
    from litellm.types.utils import Delta

    # When provider sends 'reasoning' (e.g., Cerebras gpt-oss streaming)
    delta = Delta(content=None, role="assistant", reasoning="thinking step by step")
    assert delta.reasoning_content == "thinking step by step"
    assert not hasattr(delta, "reasoning"), "reasoning should not leak as an extra attribute"

    # When provider sends 'reasoning_content' directly (e.g., NIM), it still works
    delta2 = Delta(content="hello", reasoning_content="direct reasoning")
    assert delta2.reasoning_content == "direct reasoning"

    # When both are present, reasoning_content takes precedence
    delta3 = Delta(reasoning_content="from_rc", reasoning="from_r")
    assert delta3.reasoning_content == "from_rc"

    # When neither is present, reasoning_content is not set (OpenAI spec)
    delta4 = Delta(content="hello")
    assert not hasattr(delta4, "reasoning_content")


def test_message_accepts_thinking_block_with_null_signature():
    """Open-source reasoning models (DeepSeek-R1, Qwen, etc.) emit thinking blocks
    without an Anthropic-style signature. Message must accept signature=None so the
    success-logging handler can build the StandardLoggingObject instead of silently
    dropping the log record. Regression for LIT-4007.
    """
    from litellm.types.utils import Choices, Message

    thinking_blocks = [{"type": "thinking", "thinking": "step by step reasoning", "signature": None}]

    message = Message(content="the answer is 4", role="assistant", thinking_blocks=thinking_blocks)
    assert message.thinking_blocks is not None
    assert message.thinking_blocks[0]["signature"] is None
    assert message.thinking_blocks[0]["thinking"] == "step by step reasoning"

    validated = Message.model_validate(
        {
            "role": "assistant",
            "content": "the answer is 4",
            "thinking_blocks": thinking_blocks,
        }
    )
    dumped = validated.model_dump()
    assert dumped["thinking_blocks"][0]["signature"] is None
    assert dumped["thinking_blocks"][0]["thinking"] == "step by step reasoning"

    choice = Choices.model_validate(
        {
            "finish_reason": "stop",
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "the answer is 4",
                "thinking_blocks": thinking_blocks,
            },
        }
    )
    assert choice.message.thinking_blocks is not None
    assert choice.message.thinking_blocks[0]["signature"] is None


def test_delta_serialization_contract():
    """
    Lock the exact per-chunk serialization shape that the streaming path emits.

    Delta is built once per streaming chunk and serialized via
    ModelResponseStream.model_dump(), which defaults to exclude_unset=True.
    The construction therefore has to mark content/role/function_call/
    tool_calls/audio as "set" (so they survive exclude_unset) while keeping
    OpenAI-omitted fields (reasoning_content, thinking_blocks, reasoning_items,
    images, annotations) absent unless explicitly provided. This guards that
    contract for both the default dump and the exclude_unset dump.
    """
    from litellm.types.utils import Delta

    base_keys = {"content", "role", "function_call", "tool_calls", "audio"}

    # Plain content delta: only the OpenAI-compatible keys appear, nothing extra
    delta = Delta(content="hi", role="assistant")
    assert set(delta.model_dump(exclude_unset=True).keys()) == base_keys
    assert set(delta.model_dump().keys()) == base_keys | {"provider_specific_fields"}
    assert delta.model_dump(exclude_unset=True) == {
        "content": "hi",
        "role": "assistant",
        "function_call": None,
        "tool_calls": None,
        "audio": None,
    }

    # Empty delta still emits the base keys (used for the trailing chunk)
    assert set(Delta().model_dump(exclude_unset=True).keys()) == base_keys

    # model_fields_set is part of the contract. The legacy setattr-then-delattr
    # path marked content/role/function_call/tool_calls/audio/images/annotations
    # as set (pydantic's __delattr__ does not clear __pydantic_fields_set__), so
    # images/annotations remain in model_fields_set even though they are omitted
    # from the dump when absent. Lock that exact set so a pydantic change to
    # fields_set handling fails here rather than silently shifting the contract.
    expected_fields_set = base_keys | {"images", "annotations"}
    assert Delta(content="hi", role="assistant").model_fields_set == expected_fields_set
    assert Delta().model_fields_set == expected_fields_set
    assert (
        Delta(
            content="x",
            images=[{"type": "image_url", "image_url": {"url": "http://x"}}],
        ).model_fields_set
        == expected_fields_set
    )

    # Optional fields only show up when provided
    for kwargs, expected_extra in [
        ({"reasoning_content": "t"}, "reasoning_content"),
        (
            {"thinking_blocks": [{"type": "thinking", "thinking": "a", "signature": "s"}]},
            "thinking_blocks",
        ),
        ({"reasoning_items": []}, "reasoning_items"),
        (
            {"images": [{"type": "image_url", "image_url": {"url": "http://x"}}]},
            "images",
        ),
        (
            {
                "annotations": [
                    {
                        "type": "url_citation",
                        "url_citation": {
                            "start_index": 0,
                            "end_index": 1,
                            "title": "t",
                            "url": "u",
                        },
                    }
                ]
            },
            "annotations",
        ),
    ]:
        present = Delta(content="x", **kwargs)
        assert expected_extra in present.model_dump(exclude_unset=True)
        absent = Delta(content="x")
        assert expected_extra not in absent.model_dump(exclude_unset=True)
        assert not hasattr(absent, expected_extra)

    # tool_calls dicts are coerced and back-filled with index/type
    tc_delta = Delta(tool_calls=[{"id": "1", "function": {"name": "f", "arguments": "{}"}}])
    dumped = tc_delta.model_dump(exclude_unset=True)["tool_calls"]
    assert dumped == [
        {
            "id": "1",
            "function": {"arguments": "{}", "name": "f"},
            "type": "function",
            "index": 0,
        }
    ]

    # Extra provider params survive (extra='allow') and, because super().__init__
    # populates them before the base keys are appended, order ahead of "content".
    extra_delta = Delta(content="x", custom_field="v")
    extra_dump = extra_delta.model_dump(exclude_unset=True)
    keys = list(extra_dump.keys())
    assert extra_dump["custom_field"] == "v"
    assert keys.index("custom_field") < keys.index("content")


def test_safe_attribute_model_delattr():
    """
    SafeAttributeModel.__delattr__ must remove a field from the instance so it
    is omitted from model_dump (OpenAI spec), whether the field is a declared
    model field or an extra, and deleting a missing attribute must be a no-op.
    """
    from litellm.types.utils import Message

    # Unset optional declared fields are dropped during __init__ -> absent from dump
    msg = Message(content="hi", role="assistant")
    assert not hasattr(msg, "audio")
    assert not hasattr(msg, "reasoning_content")
    assert "audio" not in msg.model_dump()
    assert "reasoning_content" not in msg.model_dump()

    # Explicitly deleting a present declared field removes it from the dump
    msg2 = Message(content="hi", role="assistant", reasoning_content="because")
    assert msg2.reasoning_content == "because"
    del msg2.reasoning_content
    assert not hasattr(msg2, "reasoning_content")
    assert "reasoning_content" not in msg2.model_dump()

    # Extra fields (extra='allow') are still deletable via the fallback path
    msg3 = Message(content="hi", role="assistant", custom_field=123)
    assert msg3.custom_field == 123
    del msg3.custom_field
    assert not hasattr(msg3, "custom_field")
    assert "custom_field" not in msg3.model_dump()

    # Deleting a non-existent attribute is a silent no-op
    msg4 = Message(content="hi", role="assistant")
    del msg4.does_not_exist


def test_delattr_fast_path_matches_pydantic_exactly():
    """
    The fast path must be observationally identical to pydantic's own
    __delattr__ for a declared field, including model_fields_set membership and
    the exclude_unset dump, both of which the fast path never touches. Deleting
    the same field through the fast path and through pydantic's __delattr__
    (reached by skipping SafeAttributeModel in the MRO) must leave identical
    state, so if a future pydantic release makes __delattr__ mutate
    __pydantic_fields_set__ the two diverge and this fails rather than silently
    shifting the serialization contract.
    """
    from litellm.types.utils import Message, SafeAttributeModel

    def observe(m: Message) -> tuple:
        return (
            hasattr(m, "reasoning_content"),
            "reasoning_content" in m.model_fields_set,
            "reasoning_content" in m.model_dump(),
            "reasoning_content" in m.model_dump(exclude_unset=True),
        )

    fast = Message(content="hi", role="assistant", reasoning_content="x")
    del fast.reasoning_content

    control = Message(content="hi", role="assistant", reasoning_content="x")
    super(SafeAttributeModel, control).__delattr__("reasoning_content")

    assert observe(fast) == observe(control)
    # A deleted field is gone from __dict__ (so absent from both dumps) yet
    # stays in model_fields_set, since neither delete path clears fields_set.
    assert observe(fast) == (False, True, False, False)


def test_delattr_fast_path_missing_attribute_is_noop():
    """
    The declared-field fast path must stay a silent no-op when the object delete
    fails: the field passes the __dict__ membership guard but is already gone by
    the time object.__delattr__ runs. This models a concurrent removal of the same
    field on a shared response object. Previously the fast-path delete ran outside
    the AttributeError handler, so the error leaked onto the Message/Delta/Choices/
    Usage construction hot path instead of being swallowed like the slow path.

    _VanishingDict reports every key as present (passing the guard) while storing
    nothing, so the real object.__delattr__ still raises AttributeError.
    """
    from litellm.types.utils import SafeAttributeModel

    class _VanishingDict(dict):
        def __contains__(self, key: object) -> bool:
            return True

    class _RacyModel(SafeAttributeModel):
        __pydantic_fields__ = {"x": object()}
        model_config: dict = {}

        def __init__(self) -> None:
            self.__dict__ = _VanishingDict()

    racy = _RacyModel()
    assert "x" in racy.__dict__
    assert "x" not in dict.keys(racy.__dict__)

    del racy.x
    del racy.x


def test_chat_completion_tool_call_from_dict_custom():
    from litellm.types.utils import (
        ChatCompletionMessageCustomToolCall,
        ChatCompletionMessageToolCall,
        chat_completion_tool_call_from_dict,
    )

    custom_tc = {
        "id": "call_njxQ",
        "type": "custom",
        "custom": {"name": "ApplyPatch", "input": "*** Begin Patch\n*** End Patch\n"},
    }
    parsed = chat_completion_tool_call_from_dict(custom_tc)
    assert isinstance(parsed, ChatCompletionMessageCustomToolCall)
    assert parsed.model_dump() == custom_tc

    func_tc = {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    parsed_func = chat_completion_tool_call_from_dict(func_tc)
    assert isinstance(parsed_func, ChatCompletionMessageToolCall)
    assert "custom" not in parsed_func.model_dump()


def test_chat_completion_tool_call_from_dict_custom_strips_null_function():
    from litellm.types.utils import chat_completion_tool_call_from_dict

    sdk_shaped = {
        "id": "call_x",
        "type": "custom",
        "function": None,
        "custom": {"name": "ApplyPatch", "input": ""},
    }
    parsed = chat_completion_tool_call_from_dict(sdk_shaped)
    assert "function" not in parsed.model_dump()


def test_chat_completion_tool_call_from_dict_typeless_custom_payload():
    """A tool-call dict can carry a ``custom`` payload with ``type`` absent or None
    (e.g. rebuilt from streaming deltas, where only the first chunk has ``type``).
    Classifying on ``type == "custom"`` alone sent these to the function branch,
    which raised TypeError (missing ``function``) on a payload the streaming path
    accepts as custom."""
    from litellm.types.utils import ChatCompletionMessageCustomToolCall, chat_completion_tool_call_from_dict

    typeless = {"id": "call_1", "custom": {"name": "ApplyPatch", "input": "*** Begin Patch"}}
    parsed = chat_completion_tool_call_from_dict(typeless)
    assert isinstance(parsed, ChatCompletionMessageCustomToolCall)
    assert parsed.type == "custom"
    assert parsed.custom.name == "ApplyPatch"

    null_typed = {"id": "call_2", "type": None, "custom": {"name": "f", "input": "{}"}}
    assert isinstance(chat_completion_tool_call_from_dict(null_typed), ChatCompletionMessageCustomToolCall)


def test_custom_tool_call_classification_agrees_across_streaming_and_non_streaming():
    """The streaming Delta coercion and the non-streaming from_dict parser must
    classify the same tool-call dict identically, or a provider payload becomes a
    custom tool call mid-stream and something else on the completed message."""
    from litellm.types.utils import (
        ChatCompletionDeltaCustomToolCall,
        ChatCompletionMessageCustomToolCall,
        Delta,
        chat_completion_tool_call_from_dict,
    )

    tool_calls = [
        {"id": "c1", "type": "custom", "custom": {"name": "ApplyPatch", "input": ""}},
        {"id": "c2", "custom": {"name": "ApplyPatch", "input": "x"}},
        {"id": "c3", "type": "function", "function": {"name": "g", "arguments": "{}"}},
    ]
    for tool_call in tool_calls:
        message_parsed = chat_completion_tool_call_from_dict(dict(tool_call))
        delta_parsed = Delta(tool_calls=[dict(tool_call, index=0)]).tool_calls[0]
        assert isinstance(message_parsed, ChatCompletionMessageCustomToolCall) == isinstance(
            delta_parsed, ChatCompletionDeltaCustomToolCall
        )


def test_message_with_mixed_function_and_custom_tool_calls():
    from litellm.types.utils import (
        ChatCompletionMessageCustomToolCall,
        ChatCompletionMessageToolCall,
        Message,
    )

    message = Message(
        content=None,
        role="assistant",
        tool_calls=[
            {"id": "call_c", "type": "custom", "custom": {"name": "ApplyPatch", "input": "patch"}},
            {"id": "call_f", "type": "function", "function": {"name": "f", "arguments": "{}"}},
        ],
    )
    assert isinstance(message.tool_calls[0], ChatCompletionMessageCustomToolCall)
    assert isinstance(message.tool_calls[1], ChatCompletionMessageToolCall)
    dumped = message.model_dump()["tool_calls"]
    assert dumped[0] == {"id": "call_c", "type": "custom", "custom": {"name": "ApplyPatch", "input": "patch"}}
    assert "custom" not in dumped[1]


def test_delta_custom_tool_call_first_and_continuation_chunks():
    from litellm.types.utils import ChatCompletionDeltaCustomToolCall, Delta

    first_chunk_tc = {
        "index": 0,
        "id": "call_TBs",
        "function": None,
        "type": "custom",
        "custom": {"name": "ApplyPatch", "input": ""},
    }
    continuation_tc = {"index": 0, "id": None, "function": None, "type": None, "custom": {"input": "***"}}

    first_delta = Delta(role="assistant", tool_calls=[first_chunk_tc])
    assert isinstance(first_delta.tool_calls[0], ChatCompletionDeltaCustomToolCall)
    first_dump = first_delta.model_dump()["tool_calls"][0]
    assert first_dump["type"] == "custom"
    assert first_dump["custom"] == {"name": "ApplyPatch", "input": ""}
    assert "function" not in first_dump

    continuation_delta = Delta(tool_calls=[continuation_tc])
    cont_dump = continuation_delta.model_dump()["tool_calls"][0]
    assert cont_dump["type"] is None
    assert cont_dump["custom"]["input"] == "***"
    assert "function" not in cont_dump


def test_delta_function_tool_call_unchanged_by_custom_support():
    from litellm.types.utils import ChatCompletionDeltaToolCall, Delta

    delta = Delta(tool_calls=[{"index": 0, "id": "c2", "type": "function", "function": {"name": "g", "arguments": ""}}])
    assert isinstance(delta.tool_calls[0], ChatCompletionDeltaToolCall)
    assert "custom" not in delta.model_dump()["tool_calls"][0]


def test_image_response_keeps_background():
    """https://github.com/BerriAI/litellm/issues/38649"""
    response = ImageResponse(created=1, data=[{"b64_json": "aGk="}], background="transparent", output_format="png")
    assert response.background == "transparent"
    assert response.model_dump()["background"] == "transparent"


@pytest.mark.parametrize(
    ("field", "value"),
    (("output_format", "png"), ("size", "1024x1024"), ("quality", "high"), ("background", "transparent")),
)
def test_image_response_serializes_only_known_render_settings(field: str, value: str) -> None:
    response: Final = ImageResponse(created=1, data=[ImageObject(b64_json="aGk=")])

    assert getattr(response, field) is None
    assert field not in response.model_dump()
    assert field not in json.loads(response.model_dump_json())

    setattr(response, field, value)

    assert getattr(response, field) == value
    assert response.model_dump(include={field}) == {field: value}
    assert json.loads(response.model_dump_json(include={field})) == {field: value}


def test_image_response_serialization_honors_dump_options():
    response: Final = ImageResponse(
        data=[
            ImageObject(
                url="https://example.com/image.png",
                provider_specific_fields={"width": 1024, "height": 1536, "content_type": "image/png"},
            )
        ]
    )
    expected: Final = [
        {
            "url": "https://example.com/image.png",
            "provider_specific_fields": {"width": 1024, "height": 1536, "content_type": "image/png"},
        }
    ]
    assert response.model_dump(exclude_none=True)["data"] == expected
    assert json.loads(response.model_dump_json(exclude_none=True))["data"] == expected
    assert response.model_dump()["data"][0]["provider_specific_fields"] == expected[0]["provider_specific_fields"]
    assert "url" not in response.model_dump(exclude={"data": {0: {"url"}}})["data"][0]
    assert response.model_dump(include={"data": {"__all__": {"url"}}})["data"] == [
        {"url": "https://example.com/image.png"}
    ]
    assert response.model_dump(include={"data": {0: True}})["data"] == [
        {
            "b64_json": None,
            "revised_prompt": None,
            "url": "https://example.com/image.png",
            "provider_specific_fields": {"width": 1024, "height": 1536, "content_type": "image/png"},
        }
    ]
    assert response.model_dump(exclude={"data": {0: True}})["data"] == []

    two_image_response: Final = ImageResponse(
        data=[
            ImageObject(url="https://example.com/image.png"),
            ImageObject(url="https://example.com/second-image.png"),
        ]
    )
    assert two_image_response.model_dump(exclude={"data": {1}})["data"] == [
        {
            "b64_json": None,
            "revised_prompt": None,
            "url": "https://example.com/image.png",
            "provider_specific_fields": None,
        }
    ]
    assert two_image_response.model_dump(exclude={"data": {-1}})["data"] == [
        {
            "b64_json": None,
            "revised_prompt": None,
            "url": "https://example.com/image.png",
            "provider_specific_fields": None,
        }
    ]
    assert two_image_response.model_dump(include={"data": {-1: {"url"}}})["data"] == [
        {"url": "https://example.com/second-image.png"}
    ]


@pytest.mark.parametrize(
    ("completion_tokens", "text_tokens", "reasoning_tokens", "other_modality_tokens", "expected_text_tokens"),
    (
        pytest.param(50, 30, 20, 0, 30, id="details_sum_to_completion_is_a_no_op"),
        pytest.param(34, 30, 24, 0, 10, id="strip_is_capped_at_the_over_sum"),
        pytest.param(100, 100, 10, 70, 90, id="only_the_reasoning_share_is_stripped_when_text_over_reports_further"),
        pytest.param(10, 5, 20, 0, 0, id="text_never_goes_negative_when_reasoning_exceeds_it"),
    ),
)
def test_text_tokens_without_nested_reasoning_clamps(
    completion_tokens: int,
    text_tokens: int,
    reasoning_tokens: int,
    other_modality_tokens: int,
    expected_text_tokens: int,
) -> None:
    """The strip never exceeds the reasoning share, the reported text, or the over-sum past completion_tokens."""

    assert (
        text_tokens_without_nested_reasoning(
            completion_tokens=completion_tokens,
            text_tokens=text_tokens,
            reasoning_tokens=reasoning_tokens,
            other_modality_tokens=other_modality_tokens,
        )
        == expected_text_tokens
    )


_BATCH_FIELDS: Final = {
    "id": "batch_abc",
    "object": "batch",
    "endpoint": "/v1/responses",
    "input_file_id": "file-abc",
    "completion_window": "24h",
    "status": "completed",
    "created_at": 1,
}
_PROVIDER_BATCH_USAGE: Final = {
    "input_tokens": 21,
    "input_tokens_details": {"cached_tokens": 5},
    "output_tokens": 543,
    "output_tokens_details": {"reasoning_tokens": 448},
    "total_tokens": 564,
}


def _batch_token_counts(batch: LiteLLMBatch) -> tuple[int, int, int, int | None, int | None]:
    assert batch.usage is not None
    assert batch.usage.prompt_tokens_details is not None
    assert batch.usage.completion_tokens_details is not None
    return (
        batch.usage.prompt_tokens,
        batch.usage.completion_tokens,
        batch.usage.total_tokens,
        batch.usage.prompt_tokens_details.cached_tokens,
        batch.usage.completion_tokens_details.reasoning_tokens,
    )


@pytest.mark.parametrize(
    "usage",
    (
        pytest.param(_PROVIDER_BATCH_USAGE, id="provider_batch_usage"),
        pytest.param(
            {"prompt_tokens": 0, "completion_tokens": 0, **_PROVIDER_BATCH_USAGE},
            id="stored_row_with_zeroed_chat_fields",
        ),
    ),
)
def test_batch_usage_reads_token_counts_from_the_provider_batch_usage(usage: dict[str, object]) -> None:
    batch: Final = LiteLLMBatch.model_validate({**_BATCH_FIELDS, "usage": usage})

    assert _batch_token_counts(batch) == (21, 543, 564, 5, 448)
    assert batch.usage is not None
    assert (batch.usage.input_tokens, batch.usage.output_tokens) == (21, 543)


def test_batch_usage_keeps_chat_shaped_usage_as_is() -> None:
    batch: Final = LiteLLMBatch.model_validate(
        {**_BATCH_FIELDS, "usage": {"prompt_tokens": 28, "completion_tokens": 8, "total_tokens": 36}}
    )

    assert batch.usage is not None
    assert (batch.usage.prompt_tokens, batch.usage.completion_tokens, batch.usage.total_tokens) == (28, 8, 36)


@pytest.mark.parametrize(
    "usage",
    (
        pytest.param({"input_tokens": 10, "output_tokens": 5}, id="no_details_or_total"),
        pytest.param(
            {"input_tokens": 10, "input_tokens_details": None, "output_tokens": 5, "output_tokens_details": None},
            id="null_details",
        ),
        pytest.param(
            {
                "input_tokens": 10,
                "input_tokens_details": {"cached_tokens": None},
                "output_tokens": 5,
                "output_tokens_details": {"reasoning_tokens": None},
                "total_tokens": 15,
            },
            id="null_detail_counts",
        ),
    ),
)
def test_batch_usage_reads_token_counts_from_partial_provider_batch_usage(usage: dict[str, object]) -> None:
    batch: Final = LiteLLMBatch.model_validate({**_BATCH_FIELDS, "usage": usage})
    dumped_usage: Final = json.loads(batch.model_dump_json())["usage"]

    assert batch.usage is not None
    assert (batch.usage.prompt_tokens, batch.usage.completion_tokens, batch.usage.total_tokens) == (10, 5, 15)
    assert (dumped_usage["input_tokens"], dumped_usage["output_tokens"], dumped_usage["total_tokens"]) == (10, 5, 15)


@pytest.mark.parametrize(
    "usage",
    (
        pytest.param(_PROVIDER_BATCH_USAGE, id="provider_batch_usage"),
        pytest.param(
            Usage(
                prompt_tokens=21,
                completion_tokens=543,
                total_tokens=564,
                prompt_tokens_details={"cached_tokens": 5},
                completion_tokens_details={"reasoning_tokens": 448},
            ),
            id="billed_chat_usage",
        ),
    ),
)
def test_batch_dump_carries_the_chat_and_provider_batch_usage_fields(usage: dict[str, object] | Usage) -> None:
    batch: Final = LiteLLMBatch.model_validate({**_BATCH_FIELDS, "usage": usage})
    dumped: Final = batch.model_dump_json()
    dumped_usage: Final = json.loads(dumped)["usage"]

    assert {key: dumped_usage[key] for key in _PROVIDER_BATCH_USAGE} == _PROVIDER_BATCH_USAGE
    assert (dumped_usage["prompt_tokens"], dumped_usage["completion_tokens"]) == (21, 543)
    assert batch.model_dump()["usage"] == dumped_usage
    assert _batch_token_counts(LiteLLMBatch.model_validate_json(dumped)) == (21, 543, 564, 5, 448)


def test_batch_dump_keeps_cache_write_tokens_from_billed_usage() -> None:
    batch: Final = LiteLLMBatch.model_validate(_BATCH_FIELDS).model_copy(
        update={"usage": Usage(prompt_tokens=30, completion_tokens=4, total_tokens=34, cache_creation_input_tokens=7)}
    )
    dumped: Final = batch.model_dump_json()
    dumped_usage: Final = json.loads(dumped)["usage"]

    assert (dumped_usage["prompt_tokens"], dumped_usage["input_tokens"]) == (30, 30)
    assert (dumped_usage["completion_tokens"], dumped_usage["output_tokens"]) == (4, 4)
    assert dumped_usage["prompt_tokens_details"]["cache_write_tokens"] == 7
    assert None not in batch.model_dump(exclude_none=True)["usage"]["prompt_tokens_details"].values()
    assert json.loads(LiteLLMBatch.model_validate_json(dumped).model_dump_json())["usage"] == dumped_usage


def test_batch_json_keeps_usage_that_skipped_validation() -> None:
    batch: Final = LiteLLMBatch.model_validate(_BATCH_FIELDS).model_copy(update={"usage": {"prompt_tokens": 3}})

    assert json.loads(batch.model_dump_json(warnings=False))["usage"] == {"prompt_tokens": 3}


def test_batch_dump_applies_nested_include_and_exclude_to_both_usage_shapes() -> None:
    batch: Final = LiteLLMBatch.model_validate({**_BATCH_FIELDS, "usage": _PROVIDER_BATCH_USAGE})

    excluded: Final = batch.model_dump(exclude={"usage": {"prompt_tokens_details", "input_tokens_details"}})["usage"]
    included: Final = batch.model_dump(include={"usage": {"prompt_tokens", "input_tokens"}})["usage"]

    assert {"prompt_tokens_details", "input_tokens_details"}.isdisjoint(excluded)
    assert (excluded["prompt_tokens"], excluded["input_tokens"]) == (21, 21)
    assert included == {"prompt_tokens": 21, "input_tokens": 21}


def test_batch_dump_applies_exclude_defaults_to_the_chat_usage_keys() -> None:
    batch: Final = LiteLLMBatch.model_validate(
        {**_BATCH_FIELDS, "usage": Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)}
    )

    python_usage: Final = batch.model_dump(exclude_defaults=True)["usage"]
    json_usage: Final = json.loads(batch.model_dump_json(exclude_defaults=True, warnings=False))["usage"]

    assert python_usage == json_usage
    assert {"prompt_tokens_details", "completion_tokens_details"}.isdisjoint(python_usage)
    assert (python_usage["prompt_tokens"], python_usage["input_tokens"]) == (10, 10)


def test_batch_dump_forwards_every_provider_usage_detail_field() -> None:
    batch: Final = LiteLLMBatch.model_validate(
        {
            **_BATCH_FIELDS,
            "usage": {
                **_PROVIDER_BATCH_USAGE,
                "input_tokens_details": {"cached_tokens": 5, "audio_tokens": 3},
                "output_tokens_details": {"reasoning_tokens": 448, "audio_tokens": 2},
            },
        }
    )

    python_usage: Final = batch.model_dump()["usage"]
    json_usage: Final = json.loads(batch.model_dump_json(warnings=False))["usage"]

    assert python_usage == json_usage
    assert python_usage["input_tokens_details"] == {"cached_tokens": 5, "audio_tokens": 3}
    assert python_usage["output_tokens_details"] == {"reasoning_tokens": 448, "audio_tokens": 2}


@pytest.mark.parametrize(
    "usage",
    [
        {"input_tokens": 29, "output_tokens": None, "total_tokens": 29},
        {"input_tokens": 29, "input_tokens_details": {"cached_tokens": 8}, "total_tokens": 29},
    ],
)
def test_batch_dump_serves_unparsed_provider_usage_unchanged(usage: dict[str, object]) -> None:
    batch: Final = LiteLLMBatch.model_validate({**_BATCH_FIELDS, "usage": usage})

    python_usage: Final = batch.model_dump()["usage"]
    json_usage: Final = json.loads(batch.model_dump_json(warnings=False))["usage"]

    assert python_usage == json_usage
    assert {key: python_usage[key] for key in usage} == usage


def test_batch_dump_applies_exclude_none_to_provider_usage_detail_fields() -> None:
    batch: Final = LiteLLMBatch.model_validate(
        {
            **_BATCH_FIELDS,
            "usage": {**_PROVIDER_BATCH_USAGE, "input_tokens_details": {"cached_tokens": 5, "audio_tokens": None}},
        }
    )

    python_usage: Final = batch.model_dump(exclude_none=True)["usage"]
    json_usage: Final = json.loads(batch.model_dump_json(exclude_none=True, warnings=False))["usage"]

    assert python_usage == json_usage
    assert python_usage["input_tokens_details"] == {"cached_tokens": 5}
    assert (python_usage["prompt_tokens"], python_usage["input_tokens"]) == (21, 21)


def test_parallel_first_usage_construction_does_not_race_schema_build() -> None:
    probe: Final = r"""
import inspect
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, sys.argv[1])
from pydantic import BaseModel
from litellm.types.utils import Usage, PromptTokensDetailsWrapper, CompletionTokensDetailsWrapper

try:
    rebuild_code = BaseModel.model_rebuild.__func__.__code__
    source, first_line = inspect.getsourcelines(BaseModel.model_rebuild)
    delete_line = next((first_line + i for i, line in enumerate(source) if "delattr(cls, attr)" in line), None)
except (AttributeError, OSError, TypeError):
    rebuild_code, delete_line = None, None
sys.setswitchinterval(1e-6)

cases = (
    (Usage, {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}),
    (PromptTokensDetailsWrapper, {"cached_tokens": 2, "text_tokens": 3}),
    (CompletionTokensDetailsWrapper, {"reasoning_tokens": 4, "text_tokens": 1}),
)
for model, fields in cases:
    barrier = threading.Barrier(8, timeout=5)
    start_barrier = threading.Barrier(8, timeout=5)
    def trace(frame, event, arg):
        if (event == "line" and delete_line is not None and frame.f_code is rebuild_code
            and frame.f_lineno == delete_line and frame.f_locals.get("cls") is model
            and frame.f_locals.get("attr") == "__pydantic_core_schema__"):
            barrier.wait()
        return trace

    def construct(index):
        sys.settrace(trace)
        try:
            start_barrier.wait()
            return model(**fields).model_dump()
        finally:
            sys.settrace(None)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(construct, range(8)))
    assert len(results) == 8
    for result in results:
        assert {key: result[key] for key in fields} == fields, result
    print(model.__name__ + ": 8 parallel constructions passed")
"""
    root: Final = str(Path(__file__).resolve().parents[3])
    result: Final = subprocess.run(
        [sys.executable, "-I", "-c", probe, root], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_streaming_and_text_completion_models_build_eagerly_on_import() -> None:
    probe: Final = r"""
import sys

sys.path.insert(0, sys.argv[1])
from litellm.types.utils import (
    Logprobs,
    ModelResponse,
    ModelResponseBase,
    ModelResponseStream,
    StreamingChoices,
    TextChoices,
    TextCompletionResponse,
    Usage,
)

for cls in (
    StreamingChoices,
    ModelResponseBase,
    ModelResponseStream,
    ModelResponse,
    Logprobs,
    TextChoices,
    TextCompletionResponse,
):
    assert cls.__pydantic_complete__ is True, f"{cls.__name__} is not complete"
    ser_name = type(cls.__pydantic_serializer__).__name__
    assert ser_name == "SchemaSerializer", f"{cls.__name__} serializer is {ser_name}"

stream_chunk = ModelResponseStream()
setattr(stream_chunk, "usage", Usage(prompt_tokens=3, completion_tokens=5, total_tokens=8))
dumped_stream = stream_chunk.model_dump()
assert dumped_stream["usage"]["total_tokens"] == 8
assert '"total_tokens":8' in stream_chunk.model_dump_json()

text_resp = TextCompletionResponse(
    choices=[
        TextChoices(
            text="hello",
            finish_reason="stop",
            logprobs=Logprobs(
                text_offset=[0],
                token_logprobs=[-0.1],
                tokens=["hello"],
                top_logprobs=[{"hello": -0.1}],
            ),
        )
    ],
    usage=Usage(prompt_tokens=2, completion_tokens=1, total_tokens=3),
)
dumped_text = text_resp.model_dump()
assert dumped_text["choices"][0]["text"] == "hello"
assert dumped_text["usage"]["total_tokens"] == 3
assert '"text":"hello"' in text_resp.model_dump_json()
"""
    root: Final = str(Path(__file__).resolve().parents[3])
    result: Final = subprocess.run(
        [sys.executable, "-I", "-c", probe, root], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr
