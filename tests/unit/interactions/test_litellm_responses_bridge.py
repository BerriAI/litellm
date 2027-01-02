"""
Tests for LiteLLM Responses bridge provider.

Inherits from BaseInteractionsTest to run the same test suite against
the litellm_responses bridge provider, which calls litellm.responses() internally.
"""

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Final

import pytest
import respx
from pydantic import ValidationError

import litellm
from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.interactions.litellm_responses_transformation.handler import LiteLLMResponsesInteractionsHandler
from litellm.interactions.litellm_responses_transformation.streaming_iterator import (
    LiteLLMResponsesInteractionsStreamingIterator,
)
from litellm.interactions.litellm_responses_transformation.transformation import (
    LiteLLMResponsesInteractionsConfig,
)
from litellm.litellm_core_utils.add_retry_fallback_headers import HiddenParamsAsyncIteratorWrapper
from litellm.litellm_core_utils.hidden_params import get_hidden_params
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.utils import ProxyLogging
from litellm.types.interactions import Turn
from litellm.types.llms.openai import ResponsesAPIResponse


class TestBridgeInputTransformation:
    """Regression tests for translating Interactions input into Responses API input.

    The bridge used to pass Google content parts through raw ({"type": "text"}),
    which the Responses API rejects with a 400, and it dropped the role encoded
    in step types and in the legacy "model" turn role.
    """

    def test_step_input_maps_roles_and_content_types(self):
        transformed = LiteLLMResponsesInteractionsConfig._transform_interactions_input_to_responses_input(
            [
                {"type": "user_input", "content": [{"type": "text", "text": "I like apples."}]},
                {"type": "model_output", "content": [{"type": "text", "text": "I like oranges."}]},
                {"type": "user_input", "content": [{"type": "text", "text": "What did you say?"}]},
            ]
        )
        assert transformed == [
            {"role": "user", "content": [{"type": "input_text", "text": "I like apples."}]},
            {"role": "assistant", "content": [{"type": "output_text", "text": "I like oranges."}]},
            {"role": "user", "content": [{"type": "input_text", "text": "What did you say?"}]},
        ]

    def test_legacy_turn_input_maps_model_role_to_assistant(self):
        transformed = LiteLLMResponsesInteractionsConfig._transform_interactions_input_to_responses_input(
            [
                {"role": "user", "content": [{"type": "text", "text": "I like apples."}]},
                {"role": "model", "content": [{"type": "text", "text": "I like oranges."}]},
            ]
        )
        assert transformed == [
            {"role": "user", "content": [{"type": "input_text", "text": "I like apples."}]},
            {"role": "assistant", "content": [{"type": "output_text", "text": "I like oranges."}]},
        ]

    def test_turn_pydantic_model_with_string_content(self):
        transformed = LiteLLMResponsesInteractionsConfig._transform_interactions_input_to_responses_input(
            [Turn(role="model", content="I like oranges.")]
        )
        assert transformed == [{"role": "assistant", "content": [{"type": "output_text", "text": "I like oranges."}]}]

    def test_string_input_passes_through(self):
        transformed = LiteLLMResponsesInteractionsConfig._transform_interactions_input_to_responses_input("Hello")
        assert transformed == "Hello"

    def test_content_list_input_becomes_single_user_message(self):
        transformed = LiteLLMResponsesInteractionsConfig._transform_interactions_input_to_responses_input(
            [{"type": "text", "text": "Hello"}, "world"]
        )
        assert transformed == [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Hello"},
                    {"type": "input_text", "text": "world"},
                ],
            }
        ]

    def test_non_text_content_passes_through_unchanged(self):
        image_part = {"type": "image", "data": "base64data", "mime_type": "image/png"}
        transformed = LiteLLMResponsesInteractionsConfig._transform_interactions_input_to_responses_input(
            [{"type": "user_input", "content": [image_part]}]
        )
        assert transformed == [{"role": "user", "content": [image_part]}]


def _responses_api_response(status: str, usage: Mapping[str, int] | None) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp_123",
        created_at=1700000000,
        model="gpt-4o",
        object="response",
        status=status,
        output=[
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Hello there", "annotations": []}],
            }
        ],
        usage=usage,
    )


class TestBridgeResponseTransformation:
    @pytest.mark.parametrize(
        ("status", "usage", "model", "expected_model", "expected_usage"),
        [
            (
                "completed",
                {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
                None,
                "gpt-4o",
                {"total_input_tokens": 3, "total_output_tokens": 4},
            ),
            ("in_progress", None, "bridge-model", "bridge-model", None),
        ],
    )
    def test_responses_response_becomes_interaction(
        self,
        status: str,
        usage: Mapping[str, int] | None,
        model: str | None,
        expected_model: str,
        expected_usage: Mapping[str, int] | None,
    ):
        interaction: Final = LiteLLMResponsesInteractionsConfig.transform_responses_response_to_interactions_response(
            _responses_api_response(status, usage), model
        )

        assert interaction.id == "resp_123"
        assert interaction.object == "interaction"
        assert interaction.status == status
        assert interaction.model == expected_model
        assert interaction.outputs == [{"type": "text", "text": "Hello there"}]
        assert interaction.steps == [{"type": "model_output", "content": [{"type": "text", "text": "Hello there"}]}]
        assert interaction.usage == expected_usage
        assert interaction.created is not None
        assert datetime.fromisoformat(interaction.created).timestamp() == 1700000000
        assert interaction.updated == interaction.created

    @pytest.mark.parametrize(
        ("created_at", "expected_created"),
        [
            (datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc), "2026-01-02T03:04:05+00:00"),
            (None, None),
        ],
        ids=["datetime", "missing"],
    )
    def test_responses_response_created_at_that_is_not_a_timestamp(
        self, created_at: datetime | None, expected_created: str | None
    ):
        reply: Final = _responses_api_response("completed", None).model_copy(update={"created_at": created_at})

        interaction: Final = LiteLLMResponsesInteractionsConfig.transform_responses_response_to_interactions_response(
            reply, None
        )

        assert interaction.created == expected_created
        assert interaction.updated == expected_created

    def test_responses_response_with_a_status_that_is_not_text_is_refused(self):
        reply: Final = _responses_api_response("completed", None).model_copy(update={"status": 7})

        with pytest.raises(ValidationError):
            LiteLLMResponsesInteractionsConfig.transform_responses_response_to_interactions_response(reply, None)


def test_interaction_bridged_to_the_responses_api_carries_the_provider_headers_to_the_proxy():
    provider_headers: Final = {"llm_provider-x-firerouter-served-model": "served-model-1"}
    reply: Final = _responses_api_response("completed", None)
    reply._hidden_params = {"additional_headers": provider_headers, "model_id": "responses-deployment"}

    interaction: Final = LiteLLMResponsesInteractionsConfig.transform_responses_response_to_interactions_response(
        reply, None
    )

    assert interaction.hidden_params == {"additional_headers": provider_headers}


def test_streamed_interaction_bridged_to_the_responses_api_carries_the_provider_headers_to_the_proxy():
    from types import SimpleNamespace

    from litellm.interactions.litellm_responses_transformation.streaming_iterator import (
        LiteLLMResponsesInteractionsStreamingIterator,
    )
    from litellm.litellm_core_utils.add_retry_fallback_headers import get_hidden_params_dict

    provider_headers: Final = {"llm_provider-x-firerouter-served-model": "served-model-1"}
    responses_stream: Final = SimpleNamespace(
        _hidden_params={"additional_headers": provider_headers, "model_id": "responses-deployment"}
    )

    stream: Final = LiteLLMResponsesInteractionsStreamingIterator(
        model="test-model",
        litellm_custom_stream_wrapper=responses_stream,
        request_input="hi",
        optional_params={},
    )

    assert get_hidden_params_dict(stream) == {"additional_headers": provider_headers}


_API_BASE: Final = "http://upstream.test/v1"
_USAGE: Final = {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}
_RESPONSE: Final = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "model": "gpt-5.4-mini",
    "status": "in_progress",
    "output": [],
}
_MESSAGE: Final = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "144", "annotations": []}],
}
_EVENTS: Final[tuple[Mapping[str, object], ...]] = (
    {"type": "response.created", "sequence_number": 0, "response": _RESPONSE},
    {
        "type": "response.output_text.delta",
        "sequence_number": 1,
        "item_id": "msg_1",
        "output_index": 0,
        "content_index": 0,
        "delta": "144",
    },
    {
        "type": "response.completed",
        "sequence_number": 2,
        "response": {**_RESPONSE, "status": "completed", "output": [_MESSAGE], "usage": _USAGE},
    },
)
_RESPONSES_SSE: Final = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in _EVENTS)
_PRICED_PER_SECOND: Final = {
    "model": "openai/gpt-5.4-mini",
    "api_base": _API_BASE,
    "api_key": "local",
    "input_cost_per_second": 1.0,
}


@pytest.fixture
def _httpx_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


def _router() -> litellm.Router:
    return litellm.Router(model_list=[{"model_name": "per-second", "litellm_params": _PRICED_PER_SECOND}])


def _upstream(upstream: respx.MockRouter, headers: Mapping[str, str] | None = None) -> None:
    upstream.post(f"{_API_BASE}/responses").respond(
        text=_RESPONSES_SSE, headers={"content-type": "text/event-stream", **(headers or {})}
    )


@pytest.mark.asyncio
async def test_router_streamed_interaction_is_returned_in_the_hidden_params_wrapper(_httpx_transport: None) -> None:
    with respx.mock() as upstream:
        _upstream(upstream, {"x-firerouter-region": "us-test-1"})
        stream: Final = await _router().acreate_interaction(model="per-second", input="12 * 12", stream=True)
        events: Final = [event async for event in stream]

    assert isinstance(stream, HiddenParamsAsyncIteratorWrapper)
    assert isinstance(stream.inner, LiteLLMResponsesInteractionsStreamingIterator)
    assert len(events) > 1
    headers: Final = (get_hidden_params(stream) or {})["additional_headers"]
    assert headers["llm_provider-x-firerouter-region"] == "us-test-1"
    assert headers["x-litellm-model-group"] == "per-second"


@pytest.mark.asyncio
async def test_streamed_interaction_priced_per_second_reports_no_cost_before_it_is_read(_httpx_transport: None) -> None:
    with respx.mock() as upstream:
        _upstream(upstream)
        stream: Final = await _router().acreate_interaction(model="per-second", input="12 * 12", stream=True)
        at_open: Final = dict(get_hidden_params(stream) or {})
        _ = [event async for event in stream]

    assert "response_cost" not in at_open
    assert "callback_duration_ms" not in at_open


@pytest.mark.parametrize(
    "system_instruction",
    [{"parts": [{"text": "Answer in French."}]}, 5, ["Answer in French."]],
    ids=["object", "number", "list_of_strings"],
)
def test_an_unusable_system_instruction_answers_400_naming_it(system_instruction: object) -> None:
    with pytest.raises(litellm.BadRequestError) as refused:
        LiteLLMResponsesInteractionsHandler().interactions_api_handler(
            model="anthropic/claude-haiku-5-5", input="hi", optional_params={"system_instruction": system_instruction}
        )

    assert (refused.value.status_code, refused.value.param, refused.value.code) == (
        400,
        "system_instruction",
        "invalid_type",
    )


def test_an_unusable_system_instruction_is_left_out_under_drop_params() -> None:
    request: Final = LiteLLMResponsesInteractionsConfig.transform_interactions_request_to_responses_request(
        model="anthropic/claude-haiku-5-5",
        input="hi",
        optional_params={"system_instruction": {"parts": [{"text": "Answer in French."}]}},
        drop_params=True,
    )

    assert "instructions" not in request


@pytest.mark.parametrize(
    "system_instruction",
    ["Answer in French.", [{"type": "text", "text": "Answer in French."}]],
    ids=["string", "content_parts"],
)
def test_a_usable_system_instruction_becomes_the_instructions(system_instruction: object) -> None:
    request: Final = LiteLLMResponsesInteractionsConfig.transform_interactions_request_to_responses_request(
        model="anthropic/claude-haiku-5-5", input="hi", optional_params={"system_instruction": system_instruction}
    )

    assert request["instructions"] == system_instruction


class _ProviderHeader(CustomLogger):
    async def async_post_call_response_headers_hook(
        self,
        data: Mapping[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        response: object,
        request_headers: Mapping[str, str] | None = None,
        litellm_call_info: Mapping[str, object] | None = None,
    ) -> dict[str, str]:
        return {"x-served-by": str((litellm_call_info or {}).get("custom_llm_provider"))}


@pytest.mark.asyncio
async def test_response_headers_callback_gets_the_provider_of_a_router_streamed_interaction(
    _httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_ProviderHeader()])
    with respx.mock() as upstream:
        _upstream(upstream)
        stream: Final = await _router().acreate_interaction(model="per-second", input="12 * 12", stream=True)
        headers: Final = await ProxyLogging(user_api_key_cache=DualCache()).post_call_response_headers_hook(
            data={"model": "per-second"}, user_api_key_dict=UserAPIKeyAuth(), response=stream
        )
        _ = [event async for event in stream]

    assert headers == {"x-served-by": "openai"}
