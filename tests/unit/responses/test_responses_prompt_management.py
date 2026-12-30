"""
Unit tests for prompt management support in the Responses API.

Covers:
  A) str input is coerced to a message list before merging with the template
  B) list input is merged with the template
  C) no prompt_id → hook is skipped, input is unchanged
  D) model override from the prompt template is applied
  E) prompt_template_optional_params flow into the request
  F) non-message items in input are filtered out
  G) model override re-resolves provider
  H) async path calls async_get_chat_completion_prompt
  I) async path propagates optional params to downstream handler
"""

from importlib import import_module
import asyncio
import json
import copy
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from datetime import datetime
from typing import Final, List, TypeAlias, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from fastapi import HTTPException

import litellm
from litellm.integrations.anthropic_cache_control_hook import (
    AnthropicCacheControlHook,
)
from litellm.integrations.custom_prompt_management import CustomPromptManagement
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.types.vector_stores import LiteLLM_ManagedVectorStore
from litellm.vector_stores.vector_store_registry import VectorStoreRegistry
from litellm.types.llms.openai import (
    AllMessageValues,
    ResponseInputParam,
    ResponsesAPIResponse,
)
from litellm.types.prompts.init_prompts import PromptSpec
from litellm.types.utils import StandardCallbackDynamicParams

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_logging_obj(
    merged_model: str,
    merged_messages: List[AllMessageValues],
    should_run: bool = True,
    merged_optional_params: dict = None,
) -> MagicMock:
    """Return a mock LiteLLMLoggingObj pre-configured for prompt management."""
    if merged_optional_params is None:
        merged_optional_params = {}
    logging_obj = MagicMock()
    logging_obj.__class__ = LiteLLMLoggingObj
    logging_obj.should_run_prompt_management_hooks.return_value = should_run
    prompt_return = (merged_model, merged_messages, merged_optional_params)
    logging_obj.get_chat_completion_prompt.return_value = prompt_return
    logging_obj.async_get_chat_completion_prompt = AsyncMock(return_value=prompt_return)
    logging_obj.async_failure_handler = AsyncMock()
    logging_obj.model_call_details = {}
    return logging_obj


def _provider_by_model(model: str, **_: object) -> tuple[str, str, None, None]:
    provider, _, bare_model = model.partition("/")
    if not bare_model:
        return (model, "anthropic" if "claude" in model else "openai", None, None)
    return (bare_model, provider, None, None)


def _patch_responses_dispatch():
    """Patch everything after the prompt management block so tests stay unit-level."""
    return [
        patch.object(
            import_module("litellm.responses.main").litellm, "get_llm_provider",
            side_effect=_provider_by_model,
        ),
        patch.object(
            import_module("litellm.responses.main").ProviderConfigManager, "get_provider_responses_api_config",
            return_value=None,
        ),
        patch.object(
            import_module("litellm.responses.main").litellm_completion_transformation_handler, "response_api_handler",
            return_value=MagicMock(),
        ),
    ]


def _make_cache_control_case() -> tuple[
    ResponseInputParam,
    list[AllMessageValues],
    dict[str, object],
]:
    system_message = cast(
        AllMessageValues,
        {"role": "system", "content": "Analyze the request"},
    )
    assistant_message = cast(
        AllMessageValues,
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [
                {
                    "type": "output_text",
                    "text": "The code has a bug",
                    "annotations": [],
                }
            ],
        },
    )
    user_message = cast(
        AllMessageValues,
        {"role": "user", "content": "Check for security issues"},
    )
    reasoning_item = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "encrypted_content": "encrypted",
    }
    original_input = cast(
        ResponseInputParam,
        [system_message, reasoning_item, assistant_message, user_message],
    )
    _, merged_messages, _ = AnthropicCacheControlHook().get_chat_completion_prompt(
        model="azure/gpt-5-codex",
        messages=[system_message, assistant_message, user_message],
        non_default_params={"cache_control_injection_points": [{"location": "message", "role": "system"}]},
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )
    return original_input, merged_messages, reasoning_item


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestResponsesAPIPromptManagement:

    def test_str_input_coerced_and_merged(self):
        """[A] str input is wrapped into a message list before being passed to the hook."""
        template_messages: List[AllMessageValues] = [
            {"role": "system", "content": "You are a summariser."},  # type: ignore[list-item]
        ]
        client_message: List[AllMessageValues] = [
            {"role": "user", "content": "Tell me about AI."},  # type: ignore[list-item]
        ]
        expected_merged = template_messages + client_message

        logging_obj = _make_logging_obj(
            merged_model="openai/gpt-4o",
            merged_messages=expected_merged,
        )

        patches = _patch_responses_dispatch()
        with patches[0], patches[1], patches[2]:
            import litellm

            litellm.responses(
                input="Tell me about AI.",
                model="gpt-4o",
                prompt_id="summariser-prompt",
                prompt_variables={},
                litellm_logging_obj=logging_obj,
            )

        logging_obj.get_chat_completion_prompt.assert_called_once()
        call_kwargs = logging_obj.get_chat_completion_prompt.call_args.kwargs
        # str was coerced to a single user message before being passed to the hook
        assert call_kwargs["messages"] == [
            {"role": "user", "content": "Tell me about AI."}
        ]
        assert call_kwargs["prompt_id"] == "summariser-prompt"

    def test_list_input_merged_with_template(self):
        """[B] list input is passed directly to the hook and merged with the template."""
        template_messages: List[AllMessageValues] = [
            {"role": "system", "content": "You are helpful."},  # type: ignore[list-item]
        ]
        client_messages = [
            {"role": "user", "content": [{"type": "input_text", "text": "Hello"}]},
        ]
        expected_merged = template_messages + client_messages  # type: ignore[operator]

        logging_obj = _make_logging_obj(
            merged_model="openai/gpt-4o",
            merged_messages=expected_merged,  # type: ignore[arg-type]
        )

        patches = _patch_responses_dispatch()
        with patches[0], patches[1], patches[2]:
            import litellm

            litellm.responses(
                input=client_messages,  # type: ignore[arg-type]
                model="gpt-4o",
                prompt_id="helper-prompt",
                litellm_logging_obj=logging_obj,
            )

        logging_obj.get_chat_completion_prompt.assert_called_once()
        call_kwargs = logging_obj.get_chat_completion_prompt.call_args.kwargs
        assert call_kwargs["messages"] == client_messages

    def test_no_prompt_id_skips_hook(self):
        """[C] When prompt_id is absent, prompt management hooks are not called."""
        logging_obj = _make_logging_obj(
            merged_model="openai/gpt-4o",
            merged_messages=[],
            should_run=False,
        )

        patches = _patch_responses_dispatch()
        with patches[0], patches[1], patches[2]:
            import litellm

            litellm.responses(
                input="Hello",
                model="gpt-4o",
                litellm_logging_obj=logging_obj,
            )

        logging_obj.get_chat_completion_prompt.assert_not_called()

    def test_optional_params_from_template_applied(self):
        """[E] prompt_template_optional_params (e.g. temperature) flow into the request."""
        template_messages: List[AllMessageValues] = [
            {"role": "user", "content": "Hello"},  # type: ignore[list-item]
        ]
        # Simulate get_chat_completion_prompt returning merged optional params
        # that include a template-defined temperature
        merged_kwargs = {"temperature": 0.2}

        logging_obj = MagicMock()
        logging_obj.__class__ = LiteLLMLoggingObj
        logging_obj.should_run_prompt_management_hooks.return_value = True
        logging_obj.get_chat_completion_prompt.return_value = (
            "openai/gpt-4o",
            template_messages,
            merged_kwargs,
        )
        logging_obj.model_call_details = {}

        patches = _patch_responses_dispatch()
        with patches[0], patches[1], patches[2] as mock_handler:
            import litellm

            litellm.responses(
                input="Hello",
                model="gpt-4o",
                prompt_id="t",
                litellm_logging_obj=logging_obj,
            )

        # temperature from the template should reach the downstream handler via local_vars
        handler_call_kwargs = mock_handler.call_args.kwargs
        request_params = handler_call_kwargs.get("responses_api_request", {})
        assert request_params.get("temperature") == 0.2

    def test_model_override_from_template(self):
        """[D] Model returned by the prompt hook overrides the original request model."""
        template_messages: List[AllMessageValues] = [
            {"role": "user", "content": "{{query}}"},  # type: ignore[list-item]
        ]
        logging_obj = _make_logging_obj(
            merged_model="openai/gpt-4o-mini",  # overridden model from template
            merged_messages=template_messages,
        )

        patches = _patch_responses_dispatch()
        with patches[0], patches[1], patches[2] as mock_handler:
            import litellm

            litellm.responses(
                input="What is AI?",
                model="gpt-4o",
                prompt_id="query-prompt",
                prompt_variables={"query": "What is AI?"},
                litellm_logging_obj=logging_obj,
            )

        # The model passed to the downstream handler should be the overridden one
        handler_call_kwargs = mock_handler.call_args.kwargs
        assert handler_call_kwargs.get("model") == "gpt-4o-mini"

    def test_non_message_input_items_filtered(self):
        """[F] Non-message items in ResponseInputParam (e.g. function_call_output) are
        filtered out before being passed to the prompt hook, avoiding malformed merges.
        """
        template_messages: List[AllMessageValues] = [
            {"role": "system", "content": "You are helpful."},  # type: ignore[list-item]
        ]
        mixed_input = [
            {"role": "user", "content": "Hello"},
            {"type": "function_call_output", "call_id": "abc", "output": "42"},
        ]
        logging_obj = _make_logging_obj(
            merged_model="openai/gpt-4o",
            merged_messages=template_messages + [{"role": "user", "content": "Hello"}],  # type: ignore[operator]
        )

        patches = _patch_responses_dispatch()
        with patches[0], patches[1], patches[2]:
            import litellm

            litellm.responses(
                input=mixed_input,  # type: ignore[arg-type]
                model="gpt-4o",
                prompt_id="filter-test",
                litellm_logging_obj=logging_obj,
            )

        call_kwargs = logging_obj.get_chat_completion_prompt.call_args.kwargs
        passed_messages = call_kwargs["messages"]
        assert all(isinstance(m, dict) and "role" in m for m in passed_messages)
        assert len(passed_messages) == 1

    def test_cache_control_hook_preserves_reasoning_items(self):
        original_input, merged_messages, reasoning_item = _make_cache_control_case()
        logging_obj = _make_logging_obj(
            merged_model="azure/gpt-5-codex",
            merged_messages=merged_messages,
        )

        patches = _patch_responses_dispatch()
        with patches[0], patches[1], patches[2] as mock_handler:
            import litellm

            litellm.responses(
                input=original_input,
                model="azure/gpt-5-codex",
                litellm_logging_obj=logging_obj,
                cache_control_injection_points=[{"location": "message", "role": "system"}],
            )

        sent_input = mock_handler.call_args.kwargs["input"]
        assert [item.get("type") for item in sent_input] == [
            None,
            "reasoning",
            "message",
            None,
        ]
        assert sent_input[0]["cache_control"] == {"type": "ephemeral"}
        assert sent_input[1] == reasoning_item
        assert sent_input[2]["id"] == "msg_1"

    def test_all_non_message_input_items_remain_unchanged(self):
        reasoning_item = {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [],
            "encrypted_content": "encrypted",
        }
        original_input = cast(ResponseInputParam, [reasoning_item])
        logging_obj = _make_logging_obj(
            merged_model="openai/gpt-4o",
            merged_messages=[
                cast(
                    AllMessageValues,
                    {"role": "system", "content": "Analyze the request"},
                )
            ],
        )

        patches = _patch_responses_dispatch()
        with patches[0], patches[1], patches[2] as mock_handler:
            import litellm

            litellm.responses(
                input=original_input,
                model="gpt-4o",
                prompt_id="all-non-message",
                litellm_logging_obj=logging_obj,
            )

        assert mock_handler.call_args.kwargs["input"] == original_input

    def test_model_override_re_resolves_provider(self):
        """[G] When the prompt template overrides the model to a different provider,
        custom_llm_provider is re-resolved so downstream routing uses the correct provider.
        """
        template_messages: List[AllMessageValues] = [
            {"role": "user", "content": "Hi"},  # type: ignore[list-item]
        ]
        logging_obj = _make_logging_obj(
            merged_model="anthropic/claude-3-5-sonnet",
            merged_messages=template_messages,
        )

        patches = _patch_responses_dispatch()
        with (
            patch.object(
                import_module("litellm.responses.main").litellm, "get_llm_provider",
                side_effect=_provider_by_model,
            ),
            patches[1],
            patches[2] as mock_handler,
        ):
            import litellm

            litellm.responses(
                input="Hi",
                model="gpt-4o",
                prompt_id="cross-provider",
                litellm_logging_obj=logging_obj,
            )

        handler_call_kwargs = mock_handler.call_args.kwargs
        assert handler_call_kwargs.get("custom_llm_provider") == "anthropic"


class TestAsyncResponsesAPIPromptManagement:
    """Tests for the async aresponses() prompt management path.

    aresponses() calls async_get_chat_completion_prompt at the outer async
    level, then pops prompt_id from kwargs and passes merged_optional_params
    via an internal kwarg. The sync responses() path sees no prompt_id and
    skips the sync hook entirely — preventing double-merge of template messages.
    """

    @pytest.mark.asyncio
    async def test_async_calls_async_hook_not_sync(self):
        """[H] aresponses() invokes async_get_chat_completion_prompt and the
        sync get_chat_completion_prompt is NOT called (no double-merge)."""
        template_messages: List[AllMessageValues] = [
            {"role": "system", "content": "You are helpful."},  # type: ignore[list-item]
        ]
        logging_obj = _make_logging_obj(
            merged_model="openai/gpt-4o",
            merged_messages=template_messages + [{"role": "user", "content": "Hi"}],  # type: ignore[list-item]
        )

        patches = _patch_responses_dispatch()
        with patches[0], patches[1], patches[2]:
            import litellm

            await litellm.aresponses(
                input="Hi",
                model="gpt-4o",
                prompt_id="async-test",
                prompt_variables={},
                litellm_logging_obj=logging_obj,
            )

        logging_obj.async_get_chat_completion_prompt.assert_called_once()
        logging_obj.get_chat_completion_prompt.assert_not_called()
        call_kwargs = logging_obj.async_get_chat_completion_prompt.call_args.kwargs
        assert call_kwargs["prompt_id"] == "async-test"

    @pytest.mark.asyncio
    async def test_async_optional_params_propagated(self):
        """[I] Template-defined optional params (e.g. temperature) from the async
        hook reach the downstream handler — they are NOT silently discarded."""
        template_messages: List[AllMessageValues] = [
            {"role": "user", "content": "Hello"},  # type: ignore[list-item]
        ]
        logging_obj = _make_logging_obj(
            merged_model="openai/gpt-4o",
            merged_messages=template_messages,
            merged_optional_params={"temperature": 0.7},
        )

        patches = _patch_responses_dispatch()
        with patches[0], patches[1], patches[2] as mock_handler:
            import litellm

            await litellm.aresponses(
                input="Hello",
                model="gpt-4o",
                prompt_id="async-temp",
                litellm_logging_obj=logging_obj,
            )

        logging_obj.get_chat_completion_prompt.assert_not_called()
        handler_call_kwargs = mock_handler.call_args.kwargs
        request_params = handler_call_kwargs.get("responses_api_request", {})
        assert request_params.get("temperature") == 0.7

    @pytest.mark.asyncio
    async def test_async_non_message_items_filtered(self):
        """[J] Non-message items are filtered in the async path too."""
        template_messages: List[AllMessageValues] = [
            {"role": "system", "content": "Be helpful."},  # type: ignore[list-item]
        ]
        mixed_input = [
            {"role": "user", "content": "Hello"},
            {"type": "function_call_output", "call_id": "abc", "output": "42"},
        ]
        logging_obj = _make_logging_obj(
            merged_model="openai/gpt-4o",
            merged_messages=template_messages + [{"role": "user", "content": "Hello"}],  # type: ignore[operator]
        )

        patches = _patch_responses_dispatch()
        with patches[0], patches[1], patches[2]:
            import litellm

            await litellm.aresponses(
                input=mixed_input,  # type: ignore[arg-type]
                model="gpt-4o",
                prompt_id="async-filter",
                litellm_logging_obj=logging_obj,
            )

        logging_obj.async_get_chat_completion_prompt.assert_called_once()
        logging_obj.get_chat_completion_prompt.assert_not_called()
        call_kwargs = logging_obj.async_get_chat_completion_prompt.call_args.kwargs
        passed_messages = call_kwargs["messages"]
        assert all(isinstance(m, dict) and "role" in m for m in passed_messages)
        assert len(passed_messages) == 1

    @pytest.mark.asyncio
    async def test_async_cache_control_hook_preserves_reasoning_items(self):
        original_input, merged_messages, reasoning_item = _make_cache_control_case()
        logging_obj = _make_logging_obj(
            merged_model="azure/gpt-5-codex",
            merged_messages=merged_messages,
        )

        patches = _patch_responses_dispatch()
        with patches[0], patches[1], patches[2] as mock_handler:
            import litellm

            await litellm.aresponses(
                input=original_input,
                model="azure/gpt-5-codex",
                litellm_logging_obj=logging_obj,
                cache_control_injection_points=[{"location": "message", "role": "system"}],
            )

        sent_input = mock_handler.call_args.kwargs["input"]
        assert [item.get("type") for item in sent_input] == [
            None,
            "reasoning",
            "message",
            None,
        ]
        assert sent_input[0]["cache_control"] == {"type": "ephemeral"}
        assert sent_input[1] == reasoning_item
        assert sent_input[2]["id"] == "msg_1"


# ---------------------------------------------------------------------------
# Cross-provider model swap guard (prompt swaps model after credential resolution)
# ---------------------------------------------------------------------------


def test_resolve_prompt_swapped_provider_raises_cross_provider_with_credentials():
    import litellm
    from litellm.responses.main import _resolve_prompt_swapped_provider

    with pytest.raises(litellm.BadRequestError, match="Refusing to send"):
        _resolve_prompt_swapped_provider(
            original_model="anthropic/claude-haiku-4-5",
            swapped_model="gpt-4o-mini",
            custom_llm_provider="anthropic",
            kwargs={"api_key": "sk-ant-test"},
            prompt_id="p1",
        )


def test_resolve_prompt_swapped_provider_allows_swap_without_credentials():
    from litellm.responses.main import _resolve_prompt_swapped_provider

    assert (
        _resolve_prompt_swapped_provider(
            original_model="anthropic/claude-haiku-4-5",
            swapped_model="gpt-4o-mini",
            custom_llm_provider="anthropic",
            kwargs={},
            prompt_id="p1",
        )
        == "openai"
    )


def test_resolve_prompt_swapped_provider_allows_same_provider_swap_with_credentials():
    from litellm.responses.main import _resolve_prompt_swapped_provider

    assert (
        _resolve_prompt_swapped_provider(
            original_model="openai/gpt-4o",
            swapped_model="gpt-4o-mini",
            custom_llm_provider="openai",
            kwargs={"api_key": "sk-test", "api_base": "https://api.openai.com/v1"},
            prompt_id="p1",
        )
        == "openai"
    )


def test_sync_prompt_swap_resolves_credentials_for_swapped_provider(monkeypatch: pytest.MonkeyPatch):
    import litellm

    monkeypatch.setenv("XAI_API_KEY", "sk-xai-test")
    logging_obj = _make_logging_obj("gpt-4o-mini", [{"role": "user", "content": "hi"}])
    with patch.object(  # test-quality-ok: handler boundary stub proves creds resolve for the swapped provider without network
        import_module("litellm.responses.main").base_llm_http_handler, "response_api_handler", return_value=MagicMock()
    ) as mock_handler:
        litellm.responses(input="hi", model="xai/grok-4", prompt_id="p1", litellm_logging_obj=logging_obj)

    handler_kwargs = mock_handler.call_args.kwargs
    assert handler_kwargs["model"] == "gpt-4o-mini"
    assert handler_kwargs["custom_llm_provider"] == "openai"
    assert handler_kwargs["litellm_params"].api_base is None
    assert handler_kwargs["litellm_params"].api_key != "sk-xai-test"


def test_sync_prompt_swap_cross_provider_with_credentials_raises():
    import litellm
    from litellm.responses.main import _apply_prompt_management_to_responses_call

    logging_obj = _make_logging_obj("gpt-4o-mini", [{"role": "user", "content": "hi"}])
    with pytest.raises(litellm.BadRequestError, match="Refusing to send"):
        _apply_prompt_management_to_responses_call(
            input="hi",
            tools=None,
            model="anthropic/claude-haiku-4-5",
            custom_llm_provider="anthropic",
            litellm_logging_obj=logging_obj,
            kwargs={"prompt_id": "p1", "api_key": "sk-ant-test"},
            local_vars={},
            use_chat_completions_api=False,
            extra_body=None,
        )


@pytest.mark.asyncio
async def test_aresponses_prompt_swap_cross_provider_with_credentials_raises():
    import litellm

    logging_obj = _make_logging_obj("gpt-4o-mini", [{"role": "user", "content": "hi"}])
    logging_obj.async_failure_handler = AsyncMock()
    with pytest.raises(litellm.BadRequestError, match="Refusing to send"):
        await litellm.aresponses(
            input="hi",
            model="anthropic/claude-haiku-4-5",
            litellm_logging_obj=logging_obj,
            prompt_id="p1",
            api_key="sk-ant-test",
        )


def _guardrail_block() -> HTTPException:
    return HTTPException(status_code=400, detail={"error": "Violated guardrail policy"})


@pytest.mark.asyncio
async def test_async_guardrail_block_from_prompt_hook_reaches_caller_unwrapped():
    block = _guardrail_block()
    logging_obj = _make_logging_obj(merged_model="openai/gpt-4o", merged_messages=[])
    logging_obj.async_get_chat_completion_prompt = AsyncMock(side_effect=block)

    patches = _patch_responses_dispatch()
    with patches[0], patches[1], patches[2], pytest.raises(HTTPException) as exc_info:
        await litellm.aresponses(input="Hi", model="gpt-4o", prompt_id="blocked", litellm_logging_obj=logging_obj)

    assert exc_info.value is block


def test_sync_guardrail_block_from_prompt_hook_reaches_caller_unwrapped():
    block = _guardrail_block()
    logging_obj = _make_logging_obj(merged_model="openai/gpt-4o", merged_messages=[])
    logging_obj.get_chat_completion_prompt.side_effect = block

    patches = _patch_responses_dispatch()
    with patches[0], patches[1], patches[2], pytest.raises(HTTPException) as exc_info:
        litellm.responses(input="Hi", model="gpt-4o", prompt_id="blocked", litellm_logging_obj=logging_obj)

    assert exc_info.value is block


_TOOL_TURN_INPUT: Final = [
    {"role": "system", "content": "You are a weather assistant"},
    {"role": "user", "content": "What is the weather in Bogota?"},
    {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city": "Bogota"}'},
    {"type": "function_call_output", "call_id": "call_1", "output": '{"temp_c": 14}'},
]


def _real_logging_obj() -> LiteLLMLoggingObj:
    return LiteLLMLoggingObj(
        model="gpt-4o",
        messages=copy.deepcopy(_TOOL_TURN_INPUT),
        stream=False,
        call_type="aresponses",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-id",
        function_id="function-id",
    )


_TOOL_TURN_INPUT_WITH_INJECTED_MARKER: Final = [
    {**_TOOL_TURN_INPUT[0], "cache_control": {"type": "ephemeral"}},
    *_TOOL_TURN_INPUT[1:],
]


_OPENAI_RESPONSE: Final = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1767225600,
    "status": "completed",
    "model": "gpt-4o",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Bogota is 14C", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 12, "output_tokens": 4, "total_tokens": 16},
}


def _mock_openai_responses(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=_OPENAI_RESPONSE)
    )


@pytest.mark.asyncio
async def test_async_cache_control_injection_logs_role_less_input_items(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    responses_route: Final = _mock_openai_responses(respx_mock)
    logging_obj: Final = _real_logging_obj()

    await litellm.aresponses(
        input=copy.deepcopy(_TOOL_TURN_INPUT),
        model="gpt-4o",
        api_key="sk-test",
        cache_control_injection_points=[{"location": "message", "role": "system"}],
        litellm_logging_obj=logging_obj,
    )

    assert responses_route.call_count == 1
    assert logging_obj.model_call_details["messages"] == _TOOL_TURN_INPUT_WITH_INJECTED_MARKER
    assert logging_obj.messages == _TOOL_TURN_INPUT_WITH_INJECTED_MARKER


def test_sync_cache_control_injection_logs_role_less_input_items(respx_mock: respx.MockRouter) -> None:
    responses_route: Final = _mock_openai_responses(respx_mock)
    logging_obj: Final = _real_logging_obj()

    litellm.responses(
        input=copy.deepcopy(_TOOL_TURN_INPUT),
        model="gpt-4o",
        api_key="sk-test",
        cache_control_injection_points=[{"location": "message", "role": "system"}],
        litellm_logging_obj=logging_obj,
    )

    assert responses_route.call_count == 1
    assert logging_obj.model_call_details["messages"] == _TOOL_TURN_INPUT_WITH_INJECTED_MARKER
    assert logging_obj.messages == _TOOL_TURN_INPUT_WITH_INJECTED_MARKER


@pytest.mark.asyncio
async def test_async_vector_store_context_logs_role_less_input_items(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        litellm,
        "vector_store_registry",
        VectorStoreRegistry(
            vector_stores=[LiteLLM_ManagedVectorStore(vector_store_id="vs_weather", custom_llm_provider="openai")]
        ),
    )
    search_route: Final = respx_mock.post("https://api.openai.com/v1/vector_stores/vs_weather/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "vector_store.search_results.page",
                "search_query": "What is the weather in Bogota?",
                "data": [{"file_id": "file_1", "filename": "bogota.txt", "score": 0.9, "attributes": {},
                          "content": [{"type": "text", "text": "Bogota averages 14C"}]}],
                "has_more": False,
                "next_page": None,
            },
        )
    )
    responses_route: Final = _mock_openai_responses(respx_mock)
    logging_obj: Final = _real_logging_obj()

    await litellm.aresponses(
        input=copy.deepcopy(_TOOL_TURN_INPUT),
        model="gpt-4o",
        api_key="sk-test",
        vector_store_ids=["vs_weather"],
        litellm_logging_obj=logging_obj,
    )

    assert search_route.call_count == 1
    assert responses_route.call_count == 1
    assert logging_obj.model_call_details["messages"] == [
        _TOOL_TURN_INPUT[0],
        {"role": "user", "content": "Context:\n\nBogota averages 14C\n\n"},
        *_TOOL_TURN_INPUT[1:],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_version", ["latest", "\u00b2"])
async def test_aresponses_hands_the_prompt_hook_no_label_or_version_of_the_wrong_type(
    prompt_version: str,
) -> None:
    logging_obj: Final = _make_logging_obj(merged_model="openai/gpt-4o", merged_messages=[])

    patches: Final = _patch_responses_dispatch()
    with patches[0], patches[1], patches[2]:
        await litellm.aresponses(
            input="Hi",
            model="gpt-4o",
            prompt_id="wrong-typed",
            prompt_label=123,
            prompt_version=prompt_version,
            litellm_logging_obj=logging_obj,
        )

    hook_kwargs: Final = logging_obj.async_get_chat_completion_prompt.call_args.kwargs
    assert (hook_kwargs["prompt_label"], hook_kwargs["prompt_version"]) == (None, None)


@pytest.mark.asyncio
async def test_aresponses_keeps_a_prompt_version_sent_as_a_numeric_string() -> None:
    logging_obj: Final = _make_logging_obj(merged_model="openai/gpt-4o", merged_messages=[])

    patches: Final = _patch_responses_dispatch()
    with patches[0], patches[1], patches[2]:
        await litellm.aresponses(
            input="Hi",
            model="gpt-4o",
            prompt_id="versioned",
            prompt_version="2",
            litellm_logging_obj=logging_obj,
        )

    hook_kwargs: Final = logging_obj.async_get_chat_completion_prompt.call_args.kwargs
    assert hook_kwargs["prompt_version"] == 2, hook_kwargs


def test_responses_ignores_a_shared_session_that_is_not_a_client_session() -> None:
    responses_main: Final = import_module("litellm.responses.main")

    with patch.object(
        responses_main.base_llm_http_handler, "response_api_handler", return_value=MagicMock()
    ) as handler:
        response: Final = litellm.responses(
            input="Hi", model="openai/gpt-4o", api_key="sk-test", shared_session="not-a-session"
        )

    assert response is handler.return_value
    assert handler.call_args.kwargs["shared_session"] is None


_ParamsRender: TypeAlias = Callable[[dict[str, object]], dict[str, object]]


class _TemplatePromptManager(CustomPromptManagement):
    def __init__(self, render: _ParamsRender) -> None:
        super().__init__()
        self.render: Final = render

    def should_run_prompt_management(
        self,
        prompt_id: str | None,
        prompt_spec: PromptSpec | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
    ) -> bool:
        return prompt_id == "template"

    def get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: str | None,
        prompt_variables: dict[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_spec: PromptSpec | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        return model, messages, self.render(non_default_params)

    async def async_get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: str | None,
        prompt_variables: dict[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        litellm_logging_obj: LiteLLMLoggingObj,
        prompt_spec: PromptSpec | None = None,
        tools: list[dict] | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        return model, messages, self.render(non_default_params)


def _adds_a_tier_to_the_callers_extra_body_in_place(params: dict[str, object]) -> dict[str, object]:
    callers: Final = params.get("extra_body")
    params["extra_body"] = {**(callers if isinstance(callers, dict) else {}), "tier": "template"}
    return params


def _returns_its_own_extra_body(params: dict[str, object]) -> dict[str, object]:
    return {**params, "extra_body": {"tier": "template"}}


def _removes_the_callers_extra_body_in_place(params: dict[str, object]) -> dict[str, object]:
    params.pop("extra_body", None)
    return params


def _leaves_extra_body_alone(params: dict[str, object]) -> dict[str, object]:
    return {**params, "temperature": 0.2}


def _writes_in_place(field: str, value: object, returns_the_params_it_was_handed: bool) -> _ParamsRender:
    def render(params: dict[str, object]) -> dict[str, object]:
        params[field] = value
        return params if returns_the_params_it_was_handed else {}

    return render


_OPENAI_CHAT_COMPLETION: Final = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1767225600,
    "model": "gpt-4o",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Bogota is 14C"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
}


def _mock_upstream(respx_mock: respx.MockRouter, bridged: bool) -> respx.Route:
    if not bridged:
        return _mock_openai_responses(respx_mock)
    return respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_OPENAI_CHAT_COMPLETION)
    )


async def _send_with_template(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    render: _ParamsRender,
    is_async: bool,
    bridged: bool,
    callers_extra_body: dict[str, object] | None = None,
) -> httpx.Request:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_TemplatePromptManager(render)])
    upstream: Final = _mock_upstream(respx_mock, bridged)
    request: Final = {
        "input": "What is the weather in Bogota?",
        "model": "openai/chat_completions/gpt-4o" if bridged else "gpt-4o",
        "api_key": "<API_KEY>",
        "prompt_id": "template",
        "extra_body": callers_extra_body if callers_extra_body is not None else {"tier": "caller", "kept": "caller"},
        "litellm_logging_obj": _real_logging_obj(),
    }

    if is_async:
        await litellm.aresponses(**request)
    else:
        litellm.responses(**request)

    assert upstream.call_count == 1
    return upstream.calls.last.request


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["aresponses", "responses"])
@pytest.mark.parametrize("bridged", [False, True], ids=["native", "chat_bridge"])
@pytest.mark.parametrize(
    ("render", "sent_extra_body"),
    [
        (_adds_a_tier_to_the_callers_extra_body_in_place, {"tier": "template", "kept": "caller"}),
        (_returns_its_own_extra_body, {"tier": "template", "kept": "caller"}),
        (_removes_the_callers_extra_body_in_place, {"tier": None, "kept": None}),
        (_leaves_extra_body_alone, {"tier": "caller", "kept": "caller"}),
    ],
    ids=["in_place", "returned", "removed_in_place", "untouched"],
)
async def test_the_extra_body_a_prompt_manager_leaves_in_its_params_is_sent(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    render: _ParamsRender,
    sent_extra_body: dict[str, object],
    is_async: bool,
    bridged: bool,
) -> None:
    sent_body: Final = json.loads((await _send_with_template(respx_mock, monkeypatch, render, is_async, bridged)).content)

    assert {key: sent_body.get(key) for key in sent_extra_body} == sent_extra_body


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["aresponses", "responses"])
@pytest.mark.parametrize("returns_the_params_it_was_handed", [True, False], ids=["returns_them", "returns_empty"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature", 0.3),
        ("max_output_tokens", 64),
        ("metadata", {"set_by": "template"}),
        ("user", "template-user"),
    ],
)
async def test_a_request_field_a_prompt_manager_writes_in_place_is_sent(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
    returns_the_params_it_was_handed: bool,
    is_async: bool,
) -> None:
    sent_body: Final = json.loads(
        (
            await _send_with_template(
                respx_mock,
                monkeypatch,
                _writes_in_place(field, value, returns_the_params_it_was_handed),
                is_async,
                bridged=False,
            )
        ).content
    )

    assert sent_body[field] == value


def _tags_the_callers_extra_body_in_place(calls: list[str]) -> _ParamsRender:
    def render(params: dict[str, object]) -> dict[str, object]:
        calls.append("render")
        extra_body: Final = params.get("extra_body")
        tags: Final = extra_body.get("tags") if isinstance(extra_body, dict) else None
        if isinstance(tags, list):
            tags.append("template")
        return params

    return render


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["aresponses", "responses"])
@pytest.mark.parametrize("bridged", [False, True], ids=["native", "chat_bridge"])
async def test_a_prompt_manager_editing_the_callers_extra_body_runs_once_and_leaves_the_callers_dict_alone(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, is_async: bool, bridged: bool
) -> None:
    calls: Final[list[str]] = []
    callers_extra_body: Final[dict[str, object]] = {"tags": ["caller"]}

    request: Final = await _send_with_template(
        respx_mock, monkeypatch, _tags_the_callers_extra_body_in_place(calls), is_async, bridged, callers_extra_body
    )

    assert (json.loads(request.content)["tags"], len(calls), callers_extra_body) == (
        ["caller", "template"],
        1,
        {"tags": ["caller"]},
    )


def _sets_transport_settings(in_place: bool, timeout: float | str) -> _ParamsRender:
    def render(params: dict[str, object]) -> dict[str, object]:
        settings: Final = {"extra_headers": {"x-template": "on"}, "timeout": timeout}
        if not in_place:
            return {**params, **settings}
        params.update(settings)
        return params

    return render


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["aresponses", "responses"])
@pytest.mark.parametrize("in_place", [True, False], ids=["in_place", "returned"])
@pytest.mark.parametrize("timeout", [7.0, "7"], ids=["number", "numeric_string"])
async def test_the_headers_and_timeout_a_prompt_manager_sets_reach_the_provider(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, is_async: bool, in_place: bool, timeout: float | str
) -> None:
    request: Final = await _send_with_template(
        respx_mock, monkeypatch, _sets_transport_settings(in_place, timeout), is_async, bridged=False
    )

    assert (request.headers.get("x-template"), request.extensions["timeout"]["read"]) == ("on", 7.0)


def _returns_a_timeout(params: dict[str, object]) -> dict[str, object]:
    return {**params, "timeout": 7.0}


_STREAMED_RESPONSE: Final = "".join(
    f"event: {kind}\ndata: {json.dumps({'type': kind, 'response': {**_OPENAI_RESPONSE, 'status': status}})}\n\n"
    for kind, status in (("response.created", "in_progress"), ("response.completed", "completed"))
)
_STREAMED_CHAT_COMPLETION: Final = (
    "data: "
    + json.dumps(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1767225600,
            "model": "gpt-4o",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "14C"}, "finish_reason": "stop"}],
        }
    )
    + "\n\ndata: [DONE]\n\n"
)


def _mock_streamed_upstream(respx_mock: respx.MockRouter, bridged: bool) -> respx.Route:
    path, body = ("chat/completions", _STREAMED_CHAT_COMPLETION) if bridged else ("responses", _STREAMED_RESPONSE)
    return respx_mock.post(f"https://api.openai.com/v1/{path}").mock(
        return_value=httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
    )


async def _drain(stream: object, is_async: bool) -> None:
    if is_async:
        async for _ in cast(AsyncIterator[object], stream):  # cast-ok: a streamed aresponses call returns an iterator
            pass
        return
    for _ in cast(Iterator[object], stream):  # cast-ok: a streamed responses call returns an iterator
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["aresponses", "responses"])
@pytest.mark.parametrize("bridged", [False, True], ids=["native", "chat_bridge"])
@pytest.mark.parametrize(
    ("request_timeout", "stream_timeout"),
    [(120.0, 0.5), (300.0, 300.0)],
    ids=["shorter_than_the_request_timeout", "longer_as_the_router_sends_it"],
)
async def test_the_stream_timeout_still_bounds_a_streamed_call_when_a_prompt_manager_sets_the_timeout(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    is_async: bool,
    bridged: bool,
    request_timeout: float,
    stream_timeout: float,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_TemplatePromptManager(_returns_a_timeout)])
    upstream: Final = _mock_streamed_upstream(respx_mock, bridged)
    request: Final = {
        "input": "What is the weather in Bogota?",
        "model": "openai/chat_completions/gpt-4o" if bridged else "gpt-4o",
        "api_key": "<API_KEY>",
        "prompt_id": "template",
        "stream": True,
        "timeout": request_timeout,
        "stream_timeout": stream_timeout,
        "litellm_logging_obj": _real_logging_obj(),
    }

    await _drain(await _send(request, is_async), is_async)

    assert upstream.calls.last.request.extensions["timeout"]["read"] == stream_timeout


def _writes_a_string_extra_body(params: dict[str, object]) -> dict[str, object]:
    params["extra_body"] = "not-an-object"
    return params


def _returns_a_string_extra_body(params: dict[str, object]) -> dict[str, object]:
    return {**params, "extra_body": "not-an-object"}


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["aresponses", "responses"])
@pytest.mark.parametrize(
    "render",
    [None, _leaves_extra_body_alone, _adds_a_tier_to_the_callers_extra_body_in_place],
    ids=["no_prompt_manager", "untouched", "adds_a_key_in_place"],
)
@pytest.mark.parametrize("extra_body", ["not-an-object", ["not", "an", "object"]], ids=["string", "list"])
async def test_an_extra_body_that_is_not_an_object_is_never_sent_without_it(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    extra_body: object,
    render: _ParamsRender | None,
    is_async: bool,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [] if render is None else [_TemplatePromptManager(render)])
    upstream: Final = _mock_openai_responses(respx_mock)
    request: Final = {
        "input": "What is the weather in Bogota?",
        "model": "gpt-4o",
        "api_key": "<API_KEY>",
        "prompt_id": "template",
        "extra_body": extra_body,
        "litellm_logging_obj": _real_logging_obj(),
    }

    with pytest.raises(litellm.APIConnectionError):
        await _send(request, is_async)

    assert upstream.call_count == 0


async def _send(request: Mapping[str, object], is_async: bool) -> object:
    if is_async:
        return await litellm.aresponses(**request)
    return litellm.responses(**request)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["aresponses", "responses"])
async def test_the_emulated_file_search_round_carries_what_the_prompt_manager_set(
    monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    rounds: Final[list[dict[str, object]]] = []

    async def first_round(input: object, model: str, tools: object, **kwargs: object) -> ResponsesAPIResponse:
        rounds.append(kwargs)
        return ResponsesAPIResponse.model_validate(_OPENAI_RESPONSE)

    monkeypatch.setattr(import_module("litellm.responses.file_search.emulated_handler"), "_call_aresponses", first_round)
    monkeypatch.setattr(litellm, "callbacks", [_TemplatePromptManager(_writes_in_place("max_output_tokens", 64, True))])
    request: Final = {
        "input": "What is the weather in Bogota?",
        "model": "openai/gpt-4o",
        "api_key": "<API_KEY>",
        "prompt_id": "template",
        "tools": [{"type": "file_search", "vector_store_ids": ["vs_weather"]}],
        "use_chat_completions_api": True,
        "litellm_logging_obj": _real_logging_obj(),
    }

    if is_async:
        await litellm.aresponses(**request)
    else:
        litellm.responses(**request)

    assert [round_kwargs.get("max_output_tokens") for round_kwargs in rounds] == [64]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["aresponses", "responses"])
@pytest.mark.parametrize(
    ("request_timeout", "stream_timeout"),
    [(120.0, 0.5), (300.0, 300.0)],
    ids=["shorter_than_the_request_timeout", "longer_as_the_router_sends_it"],
)
async def test_the_emulated_file_search_round_keeps_the_stream_timeout_beside_the_prompt_manager_timeout(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, request_timeout: float, stream_timeout: float
) -> None:
    rounds: Final[list[dict[str, object]]] = []

    async def first_round(input: object, model: str, tools: object, **kwargs: object) -> ResponsesAPIResponse:
        rounds.append(kwargs)
        return ResponsesAPIResponse.model_validate(_OPENAI_RESPONSE)

    monkeypatch.setattr(import_module("litellm.responses.file_search.emulated_handler"), "_call_aresponses", first_round)
    monkeypatch.setattr(litellm, "callbacks", [_TemplatePromptManager(_returns_a_timeout)])
    request: Final = {
        "input": "What is the weather in Bogota?",
        "model": "openai/gpt-4o",
        "api_key": "<API_KEY>",
        "prompt_id": "template",
        "tools": [{"type": "file_search", "vector_store_ids": ["vs_weather"]}],
        "use_chat_completions_api": True,
        "timeout": request_timeout,
        "stream_timeout": stream_timeout,
        "litellm_logging_obj": _real_logging_obj(),
    }

    await _send(request, is_async)

    assert [(round_kwargs.get("timeout"), round_kwargs.get("stream_timeout")) for round_kwargs in rounds] == [
        (7.0, stream_timeout)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["aresponses", "responses"])
@pytest.mark.parametrize(
    "render", [_writes_a_string_extra_body, _returns_a_string_extra_body], ids=["in_place", "returned"]
)
async def test_a_prompt_manager_extra_body_that_is_not_an_object_fails_the_call(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, render: _ParamsRender, is_async: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_TemplatePromptManager(render)])
    upstream: Final = _mock_openai_responses(respx_mock)
    request: Final = {
        "input": "What is the weather in Bogota?",
        "model": "gpt-4o",
        "api_key": "<API_KEY>",
        "prompt_id": "template",
        "extra_body": {"tier": "caller"},
        "litellm_logging_obj": _real_logging_obj(),
    }

    with pytest.raises(litellm.APIConnectionError, match="not a JSON object"):
        await _send(request, is_async)

    assert upstream.call_count == 0


_ANTHROPIC_MESSAGE: Final = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-4-5",
    "content": [{"type": "text", "text": "Bogota is 14C"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 12, "output_tokens": 4},
}


def _tags_the_system_message(model: str, messages: list[AllMessageValues]) -> list[AllMessageValues]:
    return [
        cast(AllMessageValues, {**message, "content": f"{message['content']} TAGGED"})
        if message["role"] == "system" and isinstance(message.get("content"), str)
        else message
        for message in messages
    ]


class _SystemTaggingPromptManager(_TemplatePromptManager):
    def should_run_prompt_management(
        self,
        prompt_id: str | None,
        prompt_spec: PromptSpec | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
    ) -> bool:
        return True

    def get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: str | None,
        prompt_variables: dict[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_spec: PromptSpec | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        return model, _tags_the_system_message(model, messages), non_default_params

    async def async_get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: str | None,
        prompt_variables: dict[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        litellm_logging_obj: LiteLLMLoggingObj,
        prompt_spec: PromptSpec | None = None,
        tools: list[dict] | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        return model, _tags_the_system_message(model, messages), non_default_params


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["aresponses", "responses"])
@pytest.mark.parametrize("callers_extra_body", [None, {"metadata": {"user_id": "u1"}}], ids=["no_extra_body", "extra_body"])
async def test_an_extra_body_never_skips_the_chat_side_prompt_pass_of_a_bridged_call(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    callers_extra_body: dict[str, object] | None,
    is_async: bool,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_SystemTaggingPromptManager(_leaves_extra_body_alone)])
    upstream: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json=_ANTHROPIC_MESSAGE)
    )
    request: Final = {
        "input": "What is the weather in Bogota?",
        "instructions": "You are terse",
        "model": "anthropic/claude-haiku-4-5",
        "api_key": "<API_KEY>",
        "prompt_id": "template",
        "cache_control_injection_points": [{"location": "message", "role": "system"}],
        **({"extra_body": callers_extra_body} if callers_extra_body is not None else {}),
    }

    await _send(request, is_async)

    assert [block["text"] for block in json.loads(upstream.calls.last.request.content)["system"]] == [
        "You are terse TAGGED"
    ]


class _PromptIdSystemTaggingPromptManager(_SystemTaggingPromptManager):
    def should_run_prompt_management(
        self,
        prompt_id: str | None,
        prompt_spec: PromptSpec | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
    ) -> bool:
        return prompt_id == "template"


@pytest.mark.parametrize("callers_extra_body", [None, {"tier": "caller"}], ids=["no_extra_body", "extra_body"])
def test_a_sync_bridged_call_still_runs_its_prompt_on_the_chat_side(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, callers_extra_body: dict[str, object] | None
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_PromptIdSystemTaggingPromptManager(_leaves_extra_body_alone)])
    upstream: Final = _mock_upstream(respx_mock, bridged=True)

    litellm.responses(
        input="What is the weather in Bogota?",
        instructions="You are terse",
        model="openai/chat_completions/gpt-4o",
        api_key="<API_KEY>",
        prompt_id="template",
        extra_body=callers_extra_body,
    )

    sent_messages: Final = json.loads(upstream.calls.last.request.content)["messages"]
    assert [message["content"] for message in sent_messages if message["role"] == "system"] == ["You are terse TAGGED"]


def _returns_a_timeout_that_is_not_a_number(params: dict[str, object]) -> dict[str, object]:
    return {**params, "timeout": "soon"}


def _returns_extra_headers_that_are_not_an_object(params: dict[str, object]) -> dict[str, object]:
    return {**params, "extra_headers": ["x-template: on"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["aresponses", "responses"])
@pytest.mark.parametrize(
    ("render", "error"),
    [
        (_returns_a_timeout_that_is_not_a_number, "timeout that is not a number"),
        (_returns_extra_headers_that_are_not_an_object, "extra_headers that is not a JSON object"),
    ],
    ids=["timeout", "extra_headers"],
)
async def test_a_prompt_manager_transport_setting_of_the_wrong_type_fails_the_call(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, render: _ParamsRender, error: str, is_async: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_TemplatePromptManager(render)])
    upstream: Final = _mock_openai_responses(respx_mock)
    request: Final = {
        "input": "What is the weather in Bogota?",
        "model": "gpt-4o",
        "api_key": "<API_KEY>",
        "prompt_id": "template",
        "litellm_logging_obj": _real_logging_obj(),
    }

    with pytest.raises(litellm.APIConnectionError, match=error):
        await _send(request, is_async)

    assert upstream.call_count == 0
