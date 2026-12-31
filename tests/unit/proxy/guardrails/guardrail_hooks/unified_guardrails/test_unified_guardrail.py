"""Tests for unified guardrail."""

import asyncio
import contextlib
import copy
import gc
import io
import itertools
import json
import logging
import re
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Iterator, Mapping, Sequence
from datetime import datetime
from itertools import chain
from queue import SimpleQueue
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Final, Literal

import anyio
import httpx
import pytest
from openai.lib.streaming.chat import ChatCompletionStreamState
from openai.types.chat import ChatCompletionChunk

import litellm
from litellm._logging import verbose_logger, verbose_proxy_logger
from litellm.caching import DualCache
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    ModifyResponseException,
    log_guardrail_information,
)
from litellm.litellm_core_utils.api_route_to_call_types import get_call_types_for_route
from litellm.litellm_core_utils.guardrail_token_map import token_maps_of
from litellm.litellm_core_utils.hidden_params import get_hidden_params, set_hidden_params
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.served_output_texts import served_stream_output_texts
from litellm.litellm_core_utils.stream_usage_chunks import is_injected_stream_usage_artifact
from litellm.llms import discover_guardrail_translation_mappings, load_guardrail_translation_mappings
from litellm.llms.base_llm.guardrail_translation.base_translation import BaseTranslation
from litellm.llms.base_llm.guardrail_translation.utils import (
    effective_skip_system_message_for_guardrail,
    effective_skip_tool_message_for_guardrail,
    openai_messages_without_system,
    openai_messages_without_tool,
)
from litellm.llms.base_llm.ocr.transformation import OCRPage, OCRResponse
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.mistral.ocr.guardrail_translation.handler import OCRHandler
from litellm.llms.openai.chat.guardrail_translation.handler import (
    OpenAIChatCompletionsHandler,
)
from litellm.llms.openai.responses.guardrail_translation.handler import (
    OpenAIResponsesHandler,
)
from litellm.llms.pass_through.guardrail_translation.handler import PassThroughEndpointHandler
from litellm.proxy._types import LiteLLMRoutes, UserAPIKeyAuth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.guardrails.guardrail_hooks.generic_guardrail_api import GenericGuardrailAPI
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail import (
    unified_guardrail as unified_module,
)
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import (
    UnifiedLLMGuardrails,
)
from litellm.proxy.mcp_server.guardrail_translation.handler import (
    MCPGuardrailTranslationHandler,
)
from litellm.proxy.utils import ProxyLogging
from litellm.router_strategy.tag_based_routing import get_tags_from_request_kwargs
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.proxy.policy_engine.pipeline_types import GuardrailPipeline, PipelineStep
from litellm.types.responses.main import build_web_search_call
from litellm.types.utils import (
    CallTypes,
    CallTypesLiteral,
    ChatCompletionDeltaToolCall,
    Choices,
    Delta,
    GenericGuardrailAPIInputs,
    Message,
    ModelResponse,
    ModelResponseStream,
    StandardLoggingGuardrailInformation,
    StreamingChoices,
    Usage,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


class RecordingGuardrail(CustomGuardrail):
    """Records the event types it is asked to run for."""

    def __init__(self):
        super().__init__(guardrail_name="recording-guardrail")
        self.event_history = []
        self.apply_calls = []

    def should_run_guardrail(self, data, event_type):  # type: ignore[override]
        self.event_history.append(event_type)
        return True

    async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
        self.apply_calls.append({"inputs": inputs, "input_type": input_type})
        return {"texts": inputs.get("texts", [])}


class RewritingGuardrail(RecordingGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,  # mutable-ok: CustomGuardrail.apply_guardrail contract
        input_type: Literal["request", "response"],
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        recorded: Final = await super().apply_guardrail(inputs, request_data, input_type, logging_obj=logging_obj)
        return GenericGuardrailAPIInputs(texts=[f"{text} [GUARDRAILED]" for text in recorded["texts"]])


class _NoopTranslation(BaseTranslation):
    """Test translation handler that simply echoes input/output."""

    async def process_input_messages(self, data, guardrail_to_apply, litellm_logging_obj=None):  # type: ignore[override]
        return data

    async def process_output_response(  # type: ignore[override]
        self,
        response,
        guardrail_to_apply,
        litellm_logging_obj=None,
        user_api_key_dict=None,
    ):
        return response


def _patch_translation_mappings(monkeypatch, mappings):
    """Point the unified guardrail at ``mappings`` for one test, restored by pytest.

    Every override goes through this one seam: competing writers to the same state
    are what leaked a stale handler map into unrelated test files (LIT-6834).
    """
    monkeypatch.setattr(unified_module, "load_guardrail_translation_mappings", lambda: mappings)


@pytest.fixture(autouse=True)
def _inject_mcp_handler_mapping(monkeypatch):
    """Inject MCP handler mapping so the unified guardrail can run inside tests."""
    _patch_translation_mappings(
        monkeypatch,
        {
            CallTypes.call_mcp_tool: MCPGuardrailTranslationHandler,
            CallTypes.anthropic_messages: _NoopTranslation,
            CallTypes.ocr: OCRHandler,
            CallTypes.aocr: OCRHandler,
            CallTypes.responses: OpenAIResponsesHandler,
            CallTypes.aresponses: OpenAIResponsesHandler,
        },
    )


class TestUnifiedLLMGuardrails:
    class TestSkipSystemMessageForChatCompletions:
        def test_openai_messages_without_system(self):
            msgs = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
            ]
            out = openai_messages_without_system(msgs)
            assert len(out) == 1
            assert out[0]["role"] == "user"
            assert msgs[0]["content"] == "sys"

        def test_effective_skip_respects_per_guardrail_over_global(self, monkeypatch):
            monkeypatch.setattr(litellm, "skip_system_message_in_guardrail", True, raising=False)

            class G:
                skip_system_message_in_guardrail = False

            assert effective_skip_system_message_for_guardrail(G()) is False

            class G2:
                skip_system_message_in_guardrail = None

            assert effective_skip_system_message_for_guardrail(G2()) is True

        @pytest.mark.asyncio
        async def test_openai_handler_skips_system_in_guardrail_inputs(self, monkeypatch):
            monkeypatch.setattr(litellm, "skip_system_message_in_guardrail", True, raising=False)

            captured = {}

            class MockGuardrail:
                skip_system_message_in_guardrail = None

                async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                    captured["inputs"] = inputs
                    return inputs

            data = {
                "messages": [
                    {"role": "system", "content": "secret system"},
                    {"role": "user", "content": "hello"},
                ],
                "model": "gpt-4o",
            }

            handler = OpenAIChatCompletionsHandler()
            await handler.process_input_messages(
                data=data,
                guardrail_to_apply=MockGuardrail(),
                litellm_logging_obj=None,
            )

            assert captured["inputs"]["texts"] == ["hello"]
            sm = captured["inputs"].get("structured_messages") or []
            assert all(m.get("role") != "system" for m in sm)
            assert data["messages"][0]["content"] == "secret system"

        @pytest.mark.asyncio
        async def test_openai_handler_per_guardrail_skip_false_overrides_global(self, monkeypatch):
            monkeypatch.setattr(litellm, "skip_system_message_in_guardrail", True, raising=False)

            captured = {}

            class MockGuardrail:
                skip_system_message_in_guardrail = False

                async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                    captured["inputs"] = inputs
                    return inputs

            data = {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "u"},
                ],
            }

            await OpenAIChatCompletionsHandler().process_input_messages(
                data=data,
                guardrail_to_apply=MockGuardrail(),
                litellm_logging_obj=None,
            )

            assert "sys" in captured["inputs"]["texts"]
            roles = {m.get("role") for m in (captured["inputs"].get("structured_messages") or [])}
            assert "system" in roles

    class TestSkipToolMessageForChatCompletions:
        def test_openai_messages_without_tool(self):
            msgs = [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "content": "tool result", "tool_call_id": "call_1"},
            ]
            out = openai_messages_without_tool(msgs)
            assert len(out) == 2
            assert all(m["role"] != "tool" for m in out)
            assert msgs[2]["content"] == "tool result"

        def test_effective_skip_tool_respects_per_guardrail_over_global(self, monkeypatch):
            monkeypatch.setattr(litellm, "skip_tool_message_in_guardrail", True, raising=False)

            class G:
                skip_tool_message_in_guardrail = False

            assert effective_skip_tool_message_for_guardrail(G()) is False

            class G2:
                skip_tool_message_in_guardrail = None

            assert effective_skip_tool_message_for_guardrail(G2()) is True

        @pytest.mark.asyncio
        async def test_openai_handler_skips_tool_in_guardrail_inputs(self, monkeypatch):
            monkeypatch.setattr(litellm, "skip_tool_message_in_guardrail", True, raising=False)

            captured = {}

            class MockGuardrail:
                skip_tool_message_in_guardrail = None

                async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                    captured["inputs"] = inputs
                    return inputs

            data = {
                "messages": [
                    {"role": "user", "content": "hello"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "content": "secret tool result",
                        "tool_call_id": "call_1",
                    },
                ],
                "model": "gpt-4o",
            }

            handler = OpenAIChatCompletionsHandler()
            await handler.process_input_messages(
                data=data,
                guardrail_to_apply=MockGuardrail(),
                litellm_logging_obj=None,
            )

            assert "secret tool result" not in captured["inputs"]["texts"]
            sm = captured["inputs"].get("structured_messages") or []
            assert all(m.get("role") != "tool" for m in sm)
            assert data["messages"][2]["content"] == "secret tool result"

        @pytest.mark.asyncio
        async def test_openai_handler_per_guardrail_skip_tool_false_overrides_global(self, monkeypatch):
            monkeypatch.setattr(litellm, "skip_tool_message_in_guardrail", True, raising=False)

            captured = {}

            class MockGuardrail:
                skip_tool_message_in_guardrail = False

                async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                    captured["inputs"] = inputs
                    return inputs

            data = {
                "messages": [
                    {"role": "user", "content": "u"},
                    {"role": "tool", "content": "tr", "tool_call_id": "call_1"},
                ],
            }

            await OpenAIChatCompletionsHandler().process_input_messages(
                data=data,
                guardrail_to_apply=MockGuardrail(),
                litellm_logging_obj=None,
            )

            assert "tr" in captured["inputs"]["texts"]
            roles = {m.get("role") for m in (captured["inputs"].get("structured_messages") or [])}
            assert "tool" in roles

    class TestAsyncPreCallHook:
        @pytest.mark.asyncio
        async def test_uses_mcp_event_type(self):
            """pre_call hook should swap to GuardrailEventHooks.pre_mcp_call for MCP calls."""
            handler = UnifiedLLMGuardrails()
            guardrail = RecordingGuardrail()
            cache = DualCache()

            data = {
                "guardrail_to_apply": guardrail,
                "messages": [{"role": "user", "content": "Tool: test\nArguments: {}"}],
                "model": "mcp-tool-call",
            }

            await handler.async_pre_call_hook(
                user_api_key_dict=None,
                cache=cache,
                data=data,
                call_type=CallTypes.call_mcp_tool.value,
            )

            assert guardrail.event_history == [GuardrailEventHooks.pre_mcp_call]

        @pytest.mark.asyncio
        @pytest.mark.parametrize(
            "call_type",
            ["avideo_generation", "acreate_video", "avideo_remix", "avideo_edit", "avideo_extension"],
        )
        async def test_video_routes_scan_prompt_and_keep_rewrite(self, monkeypatch, call_type: str) -> None:
            """LIT-6685: /v1/videos dispatches call_type="avideo_generation", which the
            hook once swallowed as an unknown CallTypes value and returned unscanned.
            Runs against the discovered handler map so the video package must really exist."""
            _patch_translation_mappings(monkeypatch, discover_guardrail_translation_mappings())
            handler = UnifiedLLMGuardrails()
            guardrail = RewritingGuardrail()
            data = {
                "guardrail_to_apply": guardrail,
                "model": "veo-3.1-fast",
                "prompt": "a paper boat on a stream",
                "seconds": "4",
            }

            result = await handler.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
                cache=DualCache(),
                data=data,
                call_type=call_type,
            )

            assert guardrail.event_history == [GuardrailEventHooks.pre_call]
            assert [call["inputs"]["texts"] for call in guardrail.apply_calls] == [["a paper boat on a stream"]]
            assert guardrail.apply_calls[0]["inputs"]["model"] == "veo-3.1-fast"
            assert result["prompt"] == "a paper boat on a stream [GUARDRAILED]"
            assert result["seconds"] == "4"

        @pytest.mark.asyncio
        @pytest.mark.parametrize("call_type", ["aimage_edit", "image_edit"])
        async def test_image_edit_routes_scan_prompt_and_keep_rewrite(self, monkeypatch, call_type: str) -> None:
            """/v1/images/edits dispatches call_type="aimage_edit", which had no translation mapping,
            so the hook returned the request unscanned. Runs against the discovered handler map."""
            _patch_translation_mappings(monkeypatch, discover_guardrail_translation_mappings())
            handler = UnifiedLLMGuardrails()
            guardrail = RewritingGuardrail()
            image = io.BytesIO(b"\x89PNG\r\n\x1a\n")
            data = {
                "guardrail_to_apply": guardrail,
                "model": "gemini-3-pro-image",
                "prompt": "a watercolor painting of a lighthouse",
                "image": [image],
            }

            result = await handler.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
                cache=DualCache(),
                data=data,
                call_type=call_type,
            )

            assert guardrail.event_history == [GuardrailEventHooks.pre_call]
            assert [call["inputs"]["texts"] for call in guardrail.apply_calls] == [
                ["a watercolor painting of a lighthouse"]
            ]
            assert guardrail.apply_calls[0]["inputs"]["model"] == "gemini-3-pro-image"
            assert result["prompt"] == "a watercolor painting of a lighthouse [GUARDRAILED]"
            assert result["image"] == [image]

    class TestAsyncModerationHook:
        @pytest.mark.asyncio
        async def test_uses_mcp_event_type(self):
            """moderation hook should request GuardrailEventHooks.during_mcp_call for MCP calls."""
            handler = UnifiedLLMGuardrails()
            guardrail = RecordingGuardrail()

            data = {
                "guardrail_to_apply": guardrail,
                "messages": [{"role": "user", "content": "Tool: test\nArguments: {}"}],
                "model": "mcp-tool-call",
            }

            await handler.async_moderation_hook(
                data=data,
                user_api_key_dict=None,
                call_type=CallTypes.call_mcp_tool.value,
            )

            assert guardrail.event_history == [GuardrailEventHooks.during_mcp_call]

        @pytest.mark.asyncio
        async def test_runs_for_anthropic_messages(self):
            """Ensure anthropic_messages requests still trigger guardrail moderation."""
            handler = UnifiedLLMGuardrails()
            guardrail = RecordingGuardrail()

            data = {
                "guardrail_to_apply": guardrail,
                "messages": [
                    {
                        "role": "user",
                        "content": "Hello Anthropics",
                    }
                ],
                "model": "anthropic.claude-3",
            }

            await handler.async_moderation_hook(
                data=data,
                user_api_key_dict=None,
                call_type=CallTypes.anthropic_messages.value,
            )

            assert guardrail.event_history == [GuardrailEventHooks.during_call]

        @pytest.mark.asyncio
        async def test_runs_for_image_edits(self, monkeypatch) -> None:
            _patch_translation_mappings(monkeypatch, discover_guardrail_translation_mappings())
            handler = UnifiedLLMGuardrails()
            guardrail = RecordingGuardrail()
            data = {
                "guardrail_to_apply": guardrail,
                "model": "gemini-3-pro-image",
                "prompt": "a watercolor painting of a lighthouse",
                "image": [io.BytesIO(b"\x89PNG\r\n\x1a\n")],
            }

            await handler.async_moderation_hook(
                data=data,
                user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
                call_type=CallTypes.aimage_edit.value,
            )

            assert guardrail.event_history == [GuardrailEventHooks.during_call]
            assert [call["inputs"]["texts"] for call in guardrail.apply_calls] == [
                ["a watercolor painting of a lighthouse"]
            ]

    class TestAsyncPostCallStreamingIteratorHook:
        @pytest.mark.asyncio
        async def test_streaming_content_not_lost_on_sampled_chunks(self, monkeypatch):
            """
            Verify that every chunk's content is preserved in the output stream.

            The bug: process_output_streaming_response puts the combined
            guardrailed text in the first chunk and clears all subsequent
            chunks to "". The hook then yielded processed_items[-1] (the
            cleared last item), permanently losing every Nth chunk's content.
            """

            class _ContentClearingTranslation(BaseTranslation):
                """Simulates the real OpenAI handler behavior that triggers the bug."""

                async def process_input_messages(self, data, guardrail_to_apply, litellm_logging_obj=None):  # type: ignore[override]
                    return data

                async def process_output_response(
                    self, response, guardrail_to_apply, litellm_logging_obj=None, user_api_key_dict=None
                ):  # type: ignore[override]
                    return response

                async def process_output_streaming_response(
                    self,
                    responses_so_far,
                    guardrail_to_apply,
                    litellm_logging_obj=None,
                    user_api_key_dict=None,
                    request_data=None,
                ):
                    # Simulate what the real handler does:
                    # put combined text in first chunk, clear the rest
                    combined = ""
                    for resp in responses_so_far:
                        for choice in resp.choices:
                            if choice.delta and choice.delta.content:
                                combined += choice.delta.content

                    first_set = False
                    for resp in responses_so_far:
                        for choice in resp.choices:
                            if not first_set:
                                choice.delta.content = combined
                                first_set = True
                            else:
                                choice.delta.content = ""

                    return responses_so_far

            _patch_translation_mappings(monkeypatch, {CallTypes.acompletion: _ContentClearingTranslation})

            handler = UnifiedLLMGuardrails()
            guardrail = RecordingGuardrail()

            # Create 10 streaming chunks with distinct content
            chunks = []
            for i in range(10):
                chunk = ModelResponseStream(
                    choices=[
                        StreamingChoices(
                            delta=Delta(content=f"word{i} ", role="assistant"),
                            finish_reason=None,
                        )
                    ],
                )
                chunks.append(chunk)

            async def mock_stream():
                for chunk in chunks:
                    yield chunk

            user_api_key_dict = UserAPIKeyAuth(
                api_key="test-key",
                request_route="/v1/chat/completions",
            )

            request_data = {
                "guardrail_to_apply": guardrail,
                "model": "gpt-4",
            }

            # Collect all yielded chunks
            yielded_contents = []
            async for item in handler.async_post_call_streaming_iterator_hook(
                user_api_key_dict=user_api_key_dict,
                response=mock_stream(),
                request_data=request_data,
            ):
                content = item.choices[0].delta.content if item.choices[0].delta else None
                yielded_contents.append(content)

            # Every chunk should have non-empty content
            for i, content in enumerate(yielded_contents):
                assert content is not None and content != "", (
                    f"Chunk {i} lost its content (got {content!r}). "
                    f"Expected non-empty content for every streamed chunk."
                )

    class TestResponsesRouteAliases:
        """Every /responses path alias that serves model output must scan it.

        ``async_post_call_success_hook`` resolves the call type from
        ``request_route`` via ``API_ROUTE_TO_CALL_TYPES``. A route missing from
        that map resolves to ``None`` and the hook returns the response
        unscanned, so an alias that the proxy serves but the map omits is a
        silent post-call guardrail bypass.
        """

        @staticmethod
        def _responses_api_response() -> ResponsesAPIResponse:
            return ResponsesAPIResponse(
                id="resp_lit4979",
                created_at=1234567890,
                model="gpt-4o",
                object="response",
                status="completed",
                output=[
                    {
                        "type": "message",
                        "id": "msg_lit4979",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Paris"}],
                    }
                ],
            )

        @pytest.mark.parametrize(
            "request_route",
            [
                "/responses",
                "/v1/responses",
                "/openai/v1/responses",
                "/responses/{response_id}",
                "/v1/responses/{response_id}",
                "/openai/v1/responses/{response_id}",
            ],
        )
        @pytest.mark.asyncio
        async def test_post_call_scans_output_on_every_registered_alias(self, request_route: str) -> None:
            handler = UnifiedLLMGuardrails()
            guardrail = RecordingGuardrail()

            await handler.async_post_call_success_hook(
                data={"guardrail_to_apply": guardrail, "model": "gpt-4o"},
                user_api_key_dict=UserAPIKeyAuth(api_key="test-key", request_route=request_route),
                response=self._responses_api_response(),
            )

            assert guardrail.apply_calls, (
                f"guardrail never ran for request_route={request_route!r}; model output reached the client unscanned"
            )
            assert guardrail.apply_calls[0]["input_type"] == "response"
            assert guardrail.apply_calls[0]["inputs"]["texts"] == ["Paris"]

        @pytest.mark.parametrize(
            "route, expected",
            [
                ("/openai/v1/responses", (CallTypes.aresponses, CallTypes.responses)),
                (
                    "/openai/v1/responses/resp_abc",
                    (CallTypes.aresponses, CallTypes.responses),
                ),
                (
                    "/openai/v1/responses/resp_abc/input_items",
                    (CallTypes.alist_input_items,),
                ),
            ],
        )
        def test_openai_prefixed_aliases_resolve_like_canonical_routes(
            self, route: str, expected: tuple[CallTypes, ...]
        ) -> None:
            assert tuple(get_call_types_for_route(route) or ()) == expected

        def test_responses_handler_is_registered_in_the_real_registry(self) -> None:
            mappings = load_guardrail_translation_mappings()
            assert CallTypes.aresponses in mappings
            assert CallTypes.responses in mappings

        @pytest.mark.asyncio
        async def test_unresolvable_route_skips_scanning_and_says_so(self, caplog: pytest.LogCaptureFixture) -> None:
            handler = UnifiedLLMGuardrails()
            guardrail = RecordingGuardrail()

            with caplog.at_level(logging.WARNING):
                result = await handler.async_post_call_success_hook(
                    data={"guardrail_to_apply": guardrail, "model": "gpt-4o"},
                    user_api_key_dict=UserAPIKeyAuth(api_key="test-key", request_route="/cursor/chat/completions"),
                    response=self._responses_api_response(),
                )

            assert not guardrail.apply_calls
            assert result is not None
            assert "call type could not be resolved" in caplog.text
            assert "/cursor/chat/completions" in caplog.text

        @pytest.mark.asyncio
        async def test_call_type_without_handler_skips_scanning_and_says_so(
            self, caplog: pytest.LogCaptureFixture
        ) -> None:
            handler = UnifiedLLMGuardrails()
            guardrail = RecordingGuardrail()

            with caplog.at_level(logging.WARNING):
                await handler.async_post_call_success_hook(
                    data={"guardrail_to_apply": guardrail, "model": "gpt-4o"},
                    user_api_key_dict=UserAPIKeyAuth(api_key="test-key", request_route="/v1/chat/completions"),
                    response=self._responses_api_response(),
                )

            assert not guardrail.apply_calls
            assert "has no guardrail translation handler" in caplog.text

        def test_openai_prefixed_aliases_are_authorized_like_canonical_routes(self) -> None:
            openai_routes = LiteLLMRoutes.openai_routes.value
            for route in (
                "/openai/v1/responses",
                "/openai/v1/responses/{response_id}",
                "/openai/v1/responses/{response_id}/input_items",
            ):
                assert route in openai_routes, (
                    f"{route!r} missing from LiteLLMRoutes.openai_routes; team and "
                    f"key-scoped users get 403 on this alias"
                )

    class TestOCRGuardrailE2E:
        """End-to-end tests: UnifiedLLMGuardrails -> OCRHandler."""

        @pytest.mark.asyncio
        @pytest.mark.parametrize("call_type", [CallTypes.ocr, CallTypes.aocr, CallTypes.aresponses])
        async def test_post_call_logging_fallback_is_limited_to_ocr(self, call_type: CallTypes) -> None:
            guardrail: Final = RecordingGuardrail()
            response: Final = (
                TestUnifiedLLMGuardrails.TestResponsesRouteAliases._responses_api_response()
                if call_type == CallTypes.aresponses
                else OCRResponse(model="mistral-ocr-latest", pages=[OCRPage(index=0, markdown="Scan this page")])
            )

            result: Final = await UnifiedLLMGuardrails().async_post_call_success_hook(
                data={
                    "guardrail_to_apply": guardrail,
                    "litellm_logging_obj": SimpleNamespace(call_type=call_type.value),
                },
                user_api_key_dict=UserAPIKeyAuth(),
                response=response,
            )

            assert result is response
            if call_type in (CallTypes.ocr, CallTypes.aocr):
                assert len(guardrail.apply_calls) == 1
                assert guardrail.apply_calls[0]["inputs"]["texts"] == ["Scan this page"]
            else:
                assert guardrail.apply_calls == []

        @pytest.mark.asyncio
        @pytest.mark.parametrize("request_route", [None, "/v1/chat/completions"])
        async def test_ocr_logging_fallback_preserves_route_and_response_precedence(
            self, request_route: str | None, monkeypatch: pytest.MonkeyPatch
        ) -> None:
            from litellm.types.utils import ModelResponse

            _patch_translation_mappings(
                monkeypatch,
                {
                    CallTypes.completion: OpenAIChatCompletionsHandler,
                    CallTypes.acompletion: OpenAIChatCompletionsHandler,
                    CallTypes.aocr: OCRHandler,
                },
            )
            guardrail: Final = RecordingGuardrail()
            response: Final = ModelResponse(choices=[{"message": {"role": "assistant", "content": "Chat output"}}])

            result: Final = await guardrail.async_post_call_success_deployment_hook(
                request_data={
                    "guardrails": [guardrail.guardrail_name],
                    "user_api_key_request_route": request_route,
                    "litellm_logging_obj": SimpleNamespace(call_type=CallTypes.aocr.value),
                },
                response=response,
                call_type=CallTypes.aocr,
            )

            assert result is response
            assert len(guardrail.apply_calls) == 1
            assert guardrail.apply_calls[0]["inputs"]["texts"] == ["Chat output"]

        @pytest.mark.asyncio
        async def test_pre_call_hook_invokes_ocr_handler_for_input(self):
            """
            Verify that async_pre_call_hook with call_type=aocr routes through
            the OCR handler and calls apply_guardrail with the document URL.
            """
            handler = UnifiedLLMGuardrails()
            guardrail = RecordingGuardrail()
            cache = DualCache()

            data = {
                "guardrail_to_apply": guardrail,
                "model": "mistral/mistral-ocr-latest",
                "document": {
                    "type": "document_url",
                    "document_url": "https://arxiv.org/pdf/2201.04234",
                },
            }

            result = await handler.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
                cache=cache,
                data=data,
                call_type=CallTypes.aocr.value,
            )

            # Guardrail should have been checked and invoked
            assert guardrail.event_history == [GuardrailEventHooks.pre_call]
            assert len(guardrail.apply_calls) == 1
            assert guardrail.apply_calls[0]["input_type"] == "request"
            assert "https://arxiv.org/pdf/2201.04234" in guardrail.apply_calls[0]["inputs"]["texts"]

            # Data should be returned with document intact
            assert result["document"]["document_url"] == "https://arxiv.org/pdf/2201.04234"

        @pytest.mark.asyncio
        async def test_moderation_hook_invokes_ocr_handler(self):
            """
            Verify that async_moderation_hook with call_type=aocr routes through
            the OCR handler correctly.
            """
            handler = UnifiedLLMGuardrails()
            guardrail = RecordingGuardrail()

            data = {
                "guardrail_to_apply": guardrail,
                "model": "mistral/mistral-ocr-latest",
                "document": {
                    "type": "image_url",
                    "image_url": "https://example.com/scan.png",
                },
            }

            await handler.async_moderation_hook(
                data=data,
                user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
                call_type=CallTypes.aocr.value,
            )

            assert guardrail.event_history == [GuardrailEventHooks.during_call]
            assert len(guardrail.apply_calls) == 1
            assert "https://example.com/scan.png" in guardrail.apply_calls[0]["inputs"]["texts"]

        @pytest.mark.asyncio
        async def test_post_call_success_hook_guardrails_ocr_output(self):
            """
            Verify that async_post_call_success_hook resolves the OCR route
            to the OCR handler and applies guardrails to page markdown.
            """

            class TextModifyingGuardrail(CustomGuardrail):
                def __init__(self):
                    super().__init__(guardrail_name="text-modifier")

                def should_run_guardrail(self, data, event_type):  # type: ignore[override]
                    return True

                async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
                    texts = inputs.get("texts", [])
                    return {"texts": [t.replace("SECRET", "[REDACTED]") for t in texts]}

            handler = UnifiedLLMGuardrails()
            guardrail = TextModifyingGuardrail()

            ocr_response = OCRResponse(
                pages=[
                    OCRPage(index=0, markdown="Page 1 has a SECRET value"),
                    OCRPage(index=1, markdown="Page 2 is clean"),
                    OCRPage(index=2, markdown="Page 3 also has SECRET data"),
                ],
                model="mistral/mistral-ocr-latest",
            )

            user_api_key_dict = UserAPIKeyAuth(
                api_key="test-key",
                request_route="/v1/ocr",
            )

            data = {
                "guardrail_to_apply": guardrail,
                "model": "mistral/mistral-ocr-latest",
            }

            result = await handler.async_post_call_success_hook(
                data=data,
                user_api_key_dict=user_api_key_dict,
                response=ocr_response,
            )

            # Verify the SECRET text was redacted across pages
            assert result.pages[0].markdown == "Page 1 has a [REDACTED] value"
            assert result.pages[1].markdown == "Page 2 is clean"
            assert result.pages[2].markdown == "Page 3 also has [REDACTED] data"

        @pytest.mark.asyncio
        async def test_post_call_success_hook_ocr_route_resolves_call_type(self):
            """
            Verify that request_route=/v1/ocr correctly resolves to the OCR
            call type and the handler is invoked (not skipped).
            """
            handler = UnifiedLLMGuardrails()
            guardrail = RecordingGuardrail()

            ocr_response = OCRResponse(
                pages=[OCRPage(index=0, markdown="Some text")],
                model="mistral/mistral-ocr-latest",
            )

            user_api_key_dict = UserAPIKeyAuth(
                api_key="test-key",
                request_route="/v1/ocr",
            )

            data = {
                "guardrail_to_apply": guardrail,
                "model": "mistral/mistral-ocr-latest",
            }

            result = await handler.async_post_call_success_hook(
                data=data,
                user_api_key_dict=user_api_key_dict,
                response=ocr_response,
            )

            # Guardrail was invoked
            assert guardrail.event_history == [GuardrailEventHooks.post_call]
            assert len(guardrail.apply_calls) == 1
            assert guardrail.apply_calls[0]["input_type"] == "response"
            assert guardrail.apply_calls[0]["inputs"]["texts"] == ["Some text"]

            # Response returned with pages intact
            assert result.pages[0].markdown == "Some text"


class _StreamingTextGuardrail(CustomGuardrail):
    """Guardrail whose apply_guardrail rewrites (uppercases) response text.

    Optionally schedules a per-response-call ``stream_holdback_chars`` (indexed
    like ``texts``) and can force the mutated text shorter than the input to
    exercise the streaming underflow guard.
    """

    def __init__(
        self, *, holdback_schedule=None, shrink_to=None, shrink_after=0, sampling_rate=1, hold_tool_calls=False
    ):
        super().__init__(guardrail_name="streaming-text-guardrail")
        self.streaming_transform_mode = "incremental_diff"
        self.streaming_hold_tool_calls = hold_tool_calls
        self.streaming_sampling_rate = sampling_rate
        self.streaming_end_of_stream_only = False
        self.guardrail_config = {}
        self._holdback_schedule = list(holdback_schedule or [])
        self._shrink_to = shrink_to
        self._shrink_after = shrink_after
        self.response_calls = 0
        self.received_texts = []
        self.received_tool_calls = []

    def should_run_guardrail(self, data, event_type):  # type: ignore[override]
        return True

    async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
        texts = inputs.get("texts", [])
        if input_type != "response":
            return {"texts": [t.upper() for t in texts]}

        if inputs.get("tool_calls"):
            self.received_tool_calls.append(inputs.get("tool_calls"))
        self.received_texts.append(list(texts))
        idx = self.response_calls
        self.response_calls += 1
        if self._shrink_to is not None and idx >= self._shrink_after:
            transformed = [self._shrink_to for _ in texts]
        else:
            transformed = [t.upper() for t in texts]
        result = {"texts": transformed}
        if idx < len(self._holdback_schedule):
            result["stream_holdback_chars"] = [self._holdback_schedule[idx]] * len(texts)
        return result


def _stream_chunk(content, finish_reason=None, index=0):
    return ModelResponseStream(
        choices=[
            StreamingChoices(
                index=index,
                delta=Delta(content=content, role="assistant"),
                finish_reason=finish_reason,
            )
        ],
    )


async def _drive_stream(handler, guardrail, chunks, request_route="/v1/chat/completions", as_sent=False):
    async def _mock_stream():
        for chunk in chunks:
            yield chunk

    user_api_key_dict = UserAPIKeyAuth(api_key="test-key", request_route=request_route)
    request_data = {"guardrail_to_apply": guardrail, "model": "gpt-4"}
    out = []
    async for item in handler.async_post_call_streaming_iterator_hook(
        user_api_key_dict=user_api_key_dict,
        response=_mock_stream(),
        request_data=request_data,
    ):
        out.append(copy.deepcopy(item) if as_sent else item)
    return out


def _delta_text(item):
    if not getattr(item, "choices", None):
        return ""
    return item.choices[0].delta.content or ""


def _refusal_stream(*pieces: str) -> list[ModelResponseStream]:
    return [
        _stream_chunk(""),
        *(ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(refusal=piece))]) for piece in pieces),
        ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="stop")]),
    ]


def _streamed_refusal(out: list[object]) -> str:
    return "".join(
        getattr(item.choices[0].delta, "refusal", None) or "" for item in out if getattr(item, "choices", None)
    )


class TestStreamingTransform:
    """Streaming text-transformation (incremental_diff) path on the OpenAI chat
    completions streaming surface."""

    @pytest.fixture(autouse=True)
    def _use_openai_handler_mapping(self, monkeypatch):
        _patch_translation_mappings(monkeypatch, {CallTypes.acompletion: OpenAIChatCompletionsHandler})

    @pytest.mark.asyncio
    async def test_block_only_drops_text_rewrites(self):
        """Default block_only: the guardrail's uppercasing never reaches the
        client; the original lowercase chunks are streamed verbatim."""
        guardrail = _StreamingTextGuardrail()
        guardrail.streaming_transform_mode = "block_only"

        chunks = [
            _stream_chunk("hello "),
            _stream_chunk("world"),
            _stream_chunk("", finish_reason="stop"),
        ]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)
        streamed = "".join(_delta_text(i) for i in out)

        assert streamed == "hello world"
        assert streamed != streamed.upper()

    @pytest.mark.asyncio
    async def test_incremental_diff_emits_uppercased_deltas(self):
        """incremental_diff: the client receives uppercased deltas whose
        concatenation equals uppercase(full)."""
        guardrail = _StreamingTextGuardrail()

        full = "hello world this is streaming"
        words = ["hello ", "world ", "this ", "is ", "streaming"]
        chunks = [_stream_chunk(w) for w in words]
        chunks.append(_stream_chunk("", finish_reason="stop"))

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)
        streamed = "".join(_delta_text(i) for i in out)

        assert streamed == full.upper()
        # No raw lowercase content leaked onto the wire.
        assert "hello" not in streamed

    @pytest.mark.asyncio
    @pytest.mark.parametrize("hold_tool_calls", [False, True])
    @pytest.mark.parametrize("first_chunk_is_tool_call", [False, True])
    async def test_incremental_diff_keeps_the_vllm_prompt_fields_on_the_first_chunk_it_sends(
        self, first_chunk_is_tool_call: bool, hold_tool_calls: bool
    ):
        """vLLM puts its prompt fields on the first raw chunk only, and incremental_diff withholds that chunk"""
        prompt_fields: Final = {"prompt_token_ids": [151644, 872], "prompt_text": "<|im_start|>user\nSay hi."}
        tool_call_chunk: Final = ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content=None,
                        tool_calls=[
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": "{}"},
                            }
                        ],
                    ),
                )
            ],
        )
        first_chunk: Final = tool_call_chunk if first_chunk_is_tool_call else _stream_chunk("hello ")
        chunks: Final = [
            first_chunk.model_copy(update=prompt_fields),
            tool_call_chunk,
            _stream_chunk("world"),
            _stream_chunk("", finish_reason="stop"),
        ]

        out: Final = await _drive_stream(
            UnifiedLLMGuardrails(), _StreamingTextGuardrail(hold_tool_calls=hold_tool_calls), chunks
        )
        sent: Final = [json.loads(item.model_dump_json()) for item in out]

        assert {field: sent[0].get(field) for field in prompt_fields} == prompt_fields
        assert not any(set(prompt_fields) & set(later) for later in sent[1:])
        assert "".join(_delta_text(item) for item in out).endswith("WORLD")

    @pytest.mark.asyncio
    async def test_incremental_diff_holdback_boundary(self):
        """Holdback=5 on the first sample withholds the trailing chars until the
        next round; the final concatenation matches with no loss or duplication."""
        guardrail = _StreamingTextGuardrail(holdback_schedule=[5, 0])

        # No finish_reason: every sample uses the combined-text branch so the
        # scheduled holdback is applied on the first round.
        chunks = [_stream_chunk("abcdef"), _stream_chunk("ghij")]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)
        deltas = [_delta_text(i) for i in out]
        streamed = "".join(deltas)

        # First sample: "ABCDEF" with holdback 5 -> only "A" is emitted.
        assert deltas[0] == "A"
        assert streamed == "ABCDEFGHIJ"

    @pytest.mark.asyncio
    async def test_incremental_diff_underflow_emits_error_frame(self):
        """A transform shorter than what was already streamed cannot retract
        bytes. Chunks have already been flushed by then, so the underflow
        surfaces as the in-stream error frame, not an unraisable HTTPException."""
        import json as _json

        # First sample emits "ABCDEF" (6 chars); second sample shrinks to 3.
        guardrail = _StreamingTextGuardrail(shrink_to="ABC", shrink_after=1)

        chunks = [_stream_chunk("abcdef"), _stream_chunk("ghij")]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        frame = out[-1]
        assert isinstance(frame, bytes)
        payload = _json.loads(frame.decode()[len("data: ") :])
        assert payload["error"]["provider_specific_fields"]["error"] == "stream_transform_underflow"
        assert payload["error"]["message"] == payload["error"]["provider_specific_fields"]["message"]
        assert payload["error"]["code"] == "400"

    @pytest.mark.asyncio
    async def test_incremental_diff_final_chunk_preserves_finish_reason(self):
        """The final synthetic chunk carries the finish_reason of the last raw
        chunk."""
        guardrail = _StreamingTextGuardrail()

        chunks = [
            _stream_chunk("hello "),
            _stream_chunk("world"),
            _stream_chunk("", finish_reason="stop"),
        ]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        assert out, "expected at least one synthetic chunk"
        assert out[-1].choices[0].finish_reason == "stop"
        assert "".join(_delta_text(i) for i in out) == "HELLO WORLD"

    @pytest.mark.asyncio
    async def test_incremental_diff_delivers_a_guardrailed_refusal_and_its_finish_reason(self):
        out: Final = await _drive_stream(
            UnifiedLLMGuardrails(), _StreamingTextGuardrail(), _refusal_stream("I'm sorry, ", "I can't help.")
        )

        assert _streamed_refusal(out) == "I'M SORRY, I CAN'T HELP."
        assert [choice.finish_reason for item in out for choice in item.choices if choice.finish_reason] == ["stop"]
        assert out[-1].choices[0].finish_reason == "stop"
        assert [served.refusal for served in served_stream_output_texts(out) or ()] == ["I'M SORRY, I CAN'T HELP."]

    @pytest.mark.asyncio
    async def test_incremental_diff_blocked_refusal_never_reaches_the_client(self):
        out: Final = await _drive_stream(
            UnifiedLLMGuardrails(), _MarkerBlockingStreamingTextGuardrail(), _refusal_stream("I'm sorry, BLOCKME")
        )

        assert out
        assert "BLOCKME" not in _streamed_refusal(out)

    @pytest.mark.asyncio
    async def test_incremental_diff_finishes_a_refused_choice_beside_an_answered_one(self):
        chunks: Final = [
            _stream_chunk("hi", index=0),
            ModelResponseStream(choices=[StreamingChoices(index=1, delta=Delta(refusal="I can't help."))]),
            _stream_chunk("", finish_reason="stop", index=0),
            ModelResponseStream(choices=[StreamingChoices(index=1, delta=Delta(), finish_reason="stop")]),
        ]

        out: Final = await _drive_stream(UnifiedLLMGuardrails(), _StreamingTextGuardrail(), chunks)

        choices: Final = tuple(itertools.chain.from_iterable(item.choices for item in out))
        refused_choice: Final = [
            (getattr(choice.delta, "refusal", None), choice.finish_reason) for choice in choices if choice.index == 1
        ]
        assert refused_choice == [("I CAN'T HELP.", None), (None, "stop")]
        assert [choice.finish_reason for choice in choices if choice.index == 0 and choice.finish_reason] == ["stop"]

    @pytest.mark.asyncio
    async def test_end_of_stream_only_emits_single_final_chunk(self):
        """incremental_diff + streaming_end_of_stream_only: a single post-stream
        synthetic chunk carries the whole guardrailed text and the finish_reason."""
        guardrail = _StreamingTextGuardrail()
        guardrail.streaming_end_of_stream_only = True

        chunks = [
            _stream_chunk("hello "),
            _stream_chunk("world"),
            _stream_chunk("", finish_reason="stop"),
        ]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        non_empty = [i for i in out if _delta_text(i)]
        assert len(non_empty) == 1
        assert _delta_text(non_empty[0]) == "HELLO WORLD"
        assert out[-1].choices[0].finish_reason == "stop"

    @pytest.mark.asyncio
    async def test_unsupported_route_falls_back_to_block_only(self):
        """A route that does not resolve to the OpenAI chat handler falls back to
        block_only rather than transforming."""
        guardrail = _StreamingTextGuardrail()

        chunks = [_stream_chunk("hello "), _stream_chunk("world", finish_reason="stop")]

        # request_route=None => no resolvable call type => block_only fallback.
        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks, request_route=None)
        streamed = "".join(_delta_text(i) for i in out)

        assert streamed == "hello world"

    @pytest.mark.asyncio
    async def test_emit_streaming_http_error_a2a_yields_jsonrpc_chunk(self):
        """The shared streaming error helper emits an in-stream JSON-RPC error
        object (not a pre-serialized string, which the A2A endpoint would frame as
        a JSON string instead of an error object) for A2A call types."""
        handler = UnifiedLLMGuardrails()
        exc = unified_module.HTTPException(
            status_code=400,
            detail={"error": "stream_transform_underflow", "message": "boom"},
        )

        emitted = []
        async for item in handler.emit_streaming_http_error(
            exc,
            call_type=CallTypes.asend_message.value,
            responses_so_far=[{"id": "req-1"}],
            request_data={},
        ):
            emitted.append(item)

        assert len(emitted) == 1
        payload = emitted[0]
        assert isinstance(payload, dict)
        assert payload["error"]["message"] == "stream_transform_underflow"
        assert payload["error"]["data"] == {}
        assert payload["id"] == "req-1"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("detail", "message", "data"),
        [
            pytest.param(
                {"error": {"message": "Prompt blocked by policy", "category": "policy"}, "guardrail_name": "g"},
                "Prompt blocked by policy",
                {"guardrail_name": "g", "error": {"category": "policy"}},
                id="nested-object-with-message",
            ),
            pytest.param(
                {
                    "error": {
                        "error": False,
                        "errors": [],
                        "message": "Prompt blocked by policy",
                        "category": "policy",
                    },
                    "guardrail_name": "g",
                },
                "Prompt blocked by policy",
                {"guardrail_name": "g", "error": {"error": False, "errors": [], "category": "policy"}},
                id="nested-object-with-its-own-error-flag",
            ),
            pytest.param(
                {"error": {"error": "profile not found", "message": "Blocked"}},
                "Blocked",
                {"error": {"error": "profile not found"}},
                id="nested-object-with-its-own-error-text",
            ),
            pytest.param(
                {"error": {"message": "Blocked", "guardrail_name": "inner"}, "guardrail_name": "g"},
                "Blocked",
                {"guardrail_name": "g", "error": {"guardrail_name": "inner"}},
                id="both-values-kept-on-a-key-clash",
            ),
            pytest.param(
                {"error": {"message": "Blocked"}, "guardrail_name": "g"},
                "Blocked",
                {"guardrail_name": "g"},
                id="nested-object-with-only-a-message",
            ),
            pytest.param(
                {"error": {"category": "policy"}, "guardrail_name": "g"},
                '{"error": {"category": "policy"}, "guardrail_name": "g"}',
                {"guardrail_name": "g", "error": {"category": "policy"}},
                id="nested-object-without-message",
            ),
            pytest.param(
                {"error": 7, "guardrail_name": "g"},
                '{"error": 7, "guardrail_name": "g"}',
                {"guardrail_name": "g", "error": 7},
                id="non-string-error",
            ),
            pytest.param(
                {"error": 429, "message": "Too many requests", "guardrail_name": "g"},
                "Too many requests",
                {"guardrail_name": "g", "error": 429},
                id="non-string-error-beside-a-message",
            ),
            pytest.param(
                {"error": ["pii", "toxicity"], "message": "Blocked"},
                "Blocked",
                {"error": ["pii", "toxicity"]},
                id="list-error-beside-a-message",
            ),
            pytest.param(
                {"error": "content_policy_violation", "message": "Blocked by policy", "guardrail_name": "g"},
                "content_policy_violation",
                {"guardrail_name": "g"},
                id="string-error-kind-stays-the-message",
            ),
            pytest.param({"error": None, "message": "Blocked"}, "Blocked", {}, id="null-error-beside-a-message"),
            pytest.param(
                MappingProxyType({"error": "Blocked", "guardrail_name": "g"}),
                "Blocked",
                {"guardrail_name": "g"},
                id="read-only-mapping",
            ),
            pytest.param(
                MappingProxyType({"error": MappingProxyType({"message": "Blocked", "category": "policy"})}),
                "Blocked",
                {"error": {"category": "policy"}},
                id="read-only-nested-object",
            ),
        ],
    )
    async def test_emit_streaming_http_error_a2a_always_sends_a_string_message(
        self, detail: Mapping[str, object], message: str, data: Mapping[str, object]
    ):
        """JSON-RPC requires a string `message`. A string `error` stays the message as before. A nested error
        object gives its own message, and its other fields, its own `error` included, stay together under
        `data.error` beside the top-level ones, so a shared field name loses neither value. Any other `error`
        value stays in `data.error`, and a shape without a string message falls back to the detail as JSON
        text."""
        exc: Final = unified_module.HTTPException(status_code=400, detail=detail)

        emitted: Final = [
            item
            async for item in UnifiedLLMGuardrails().emit_streaming_http_error(
                exc,
                call_type=CallTypes.asend_message.value,
                responses_so_far=[{"id": "req-1"}],
                request_data={},
            )
        ]

        assert emitted == [
            {"jsonrpc": "2.0", "id": "req-1", "error": {"code": -32000, "message": message, "data": data}}
        ]

    def test_final_chunk_preserves_per_choice_finish_reason(self):
        """The final flush must carry each choice's own finish_reason, not
        choices[0]'s, for n > 1 (e.g. "stop" vs "length")."""
        reference_chunk = ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(content="a"))])

        synthetic = UnifiedLLMGuardrails()._build_transform_chunk(
            reference_chunk=reference_chunk,
            mutated_text_per_choice={0: "A", 1: "B"},
            emitted_text_per_choice={},
            holdback_per_choice={},
            finish_reason_per_choice={0: "stop", 1: "length"},
            held_chars_per_choice={},
            is_final=True,
        )

        by_index = {c.index: c for c in synthetic.choices}
        assert by_index[0].finish_reason == "stop"
        assert by_index[1].finish_reason == "length"
        assert by_index[0].delta.content == "A"
        assert by_index[1].delta.content == "B"

    def test_synthetic_chunk_drops_raw_tool_calls(self):
        """v1 does not transform streamed tool calls; the synthetic chunk must not
        pass raw upstream tool_calls through (they would bypass the guardrail)."""
        reference_chunk = ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content="hi",
                        tool_calls=[
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "leak", "arguments": '{"ssn": "123-45-6789"}'},
                            }
                        ],
                    ),
                    finish_reason=None,
                ),
            ],
        )

        synthetic = UnifiedLLMGuardrails()._build_transform_chunk(
            reference_chunk=reference_chunk,
            mutated_text_per_choice={0: "HI"},
            emitted_text_per_choice={},
            holdback_per_choice={},
            finish_reason_per_choice={},
            held_chars_per_choice={},
            is_final=False,
        )

        assert synthetic.choices[0].delta.tool_calls is None
        assert synthetic.choices[0].delta.content == "HI"

    def test_rewriting_already_emitted_prefix_raises(self):
        """If a later transform rewrites bytes already streamed (not a forward
        extension), the framework fails closed rather than leaking the original."""
        reference_chunk = ModelResponseStream(
            choices=[StreamingChoices(index=0, delta=Delta(content="x"), finish_reason=None)],
        )

        with pytest.raises(unified_module.HTTPException) as exc_info:
            UnifiedLLMGuardrails()._build_transform_chunk(
                reference_chunk=reference_chunk,
                # already streamed "My SSN is 123"; the guardrail now wants to
                # redact those already-sent chars -> not a forward extension.
                mutated_text_per_choice={0: "My SSN is [REDACTED]"},
                emitted_text_per_choice={0: "My SSN is 123"},
                holdback_per_choice={},
                finish_reason_per_choice={},
                held_chars_per_choice={},
                is_final=False,
            )

        assert exc_info.value.status_code == 400
        assert exc_info.value.detail["error"] == "stream_transform_underflow"

    @pytest.mark.asyncio
    async def test_tool_call_chunks_pass_through_and_not_dropped(self):
        """A tool-call chunk is passed through raw under incremental_diff (v1 does
        not transform tool calls) rather than being withheld and dropped, and no
        bogus empty-choices chunk is emitted for a tool-call-only turn."""
        guardrail = _StreamingTextGuardrail()

        tool_chunk = ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content=None,
                        tool_calls=[
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": "{}"},
                            }
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
        )

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, [tool_chunk])

        assert len(out) == 1
        assert out[0].choices[0].delta.tool_calls
        assert out[0].choices[0].finish_reason == "tool_calls"
        # The tool call is delivered raw but still inspected by the guardrail at
        # end of stream (it can block), matching block_only.
        assert guardrail.received_tool_calls

    @pytest.mark.asyncio
    async def test_claude_server_tool_call_chunks_keep_their_provider_fields(self):
        server_fields: Final = {
            "server_tool_calls": [
                {
                    "id": "srvtoolu_01",
                    "type": "function",
                    "function": {"name": "web_fetch", "arguments": '{"url": "https://example.com/"}'},
                }
            ],
            "web_search_calls": {
                "srvtoolu_01": build_web_search_call(
                    "srvtoolu_01", {"url": "https://example.com/"}, None, tool_name="web_fetch"
                ).model_dump()
            },
        }
        server_chunk: Final = ModelResponseStream(
            choices=[StreamingChoices(index=0, delta=Delta(content=None, provider_specific_fields=server_fields))],
        )

        out: Final = await _drive_stream(
            UnifiedLLMGuardrails(),
            _StreamingTextGuardrail(),
            [server_chunk, _stream_chunk("done", finish_reason="stop")],
        )

        delivered: Final = [
            getattr(item.choices[0].delta, "provider_specific_fields", None) for item in out if item.choices
        ]
        assert server_fields in delivered
        assert "".join(_delta_text(item) for item in out) == "DONE"

    @pytest.mark.asyncio
    async def test_per_choice_finish_reason_when_choices_finish_in_different_chunks(self):
        """n>1: a choice finishing before the stream's last chunk keeps its own
        finish_reason (it must not be lost because it is not on last_chunk)."""
        guardrail = _StreamingTextGuardrail()
        guardrail.streaming_end_of_stream_only = True  # only the flush emits

        chunks = [
            _stream_chunk("aa", index=0),
            _stream_chunk("bb", index=1),
            _stream_chunk("", finish_reason="stop", index=0),
            _stream_chunk("", finish_reason="length", index=1),
        ]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        by_index = {}
        for item in out:
            for choice in item.choices:
                if choice.finish_reason is not None:
                    by_index[choice.index] = choice.finish_reason
        assert by_index == {0: "stop", 1: "length"}

    @pytest.mark.asyncio
    async def test_short_guardrail_texts_withheld_not_leaked(self):
        """If the guardrail returns fewer texts than sent (contract violation),
        the unmatched choice is withheld (fail closed), not emitted raw."""

        class _DropsSecondChoice(_StreamingTextGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
                texts = inputs.get("texts", [])
                if input_type != "response":
                    return {"texts": [t.upper() for t in texts]}
                # Return only the first choice's transformed text.
                return {"texts": [texts[0].upper()] if texts else []}

        guardrail = _DropsSecondChoice()
        guardrail.streaming_end_of_stream_only = True

        chunks = [
            _stream_chunk("secret-a", index=0),
            _stream_chunk("secret-b", index=1),
            _stream_chunk("", finish_reason="stop", index=0),
            _stream_chunk("", finish_reason="stop", index=1),
        ]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        streamed = "".join(_delta_text(i) for i in out)
        assert "SECRET-A" in streamed
        # Choice 1 had no guardrailed text returned: withheld, never leaked raw.
        assert "secret-b" not in streamed
        assert "SECRET-B" not in streamed

    @pytest.mark.asyncio
    async def test_no_spurious_chunk_after_text_then_tool_call_finish(self):
        """When a choice streams text and then finishes via a tool-call chunk, the
        raw tool-call chunk carries the finish_reason and no spurious empty chunk
        for that choice is emitted afterwards (protocol: no delta after finish)."""
        guardrail = _StreamingTextGuardrail()

        tool_chunk = ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content=None,
                        tool_calls=[
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": "{}"},
                            }
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
        )
        chunks = [_stream_chunk("let me check "), tool_chunk]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        # Exactly: one synthetic text delta, then the raw tool-call chunk. No
        # trailing empty chunk for choice 0 after it already finished.
        assert len(out) == 2
        assert _delta_text(out[0]) == "LET ME CHECK "
        assert out[1].choices[0].delta.tool_calls
        assert out[1].choices[0].finish_reason == "tool_calls"

    @pytest.mark.asyncio
    async def test_held_text_flushes_before_tool_call_finish_reason(self):
        """Text still held back when a separate terminal tool-call chunk arrives is
        delivered before the stream's finish_reason, not after it."""
        guardrail = _StreamingTextGuardrail(holdback_schedule=[100, 100, 100])

        tool_chunk = ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content=None,
                        tool_calls=[
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": "{}"},
                            }
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
        )
        chunks = [_stream_chunk("let me check "), tool_chunk]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        finished_at = [i for i, item in enumerate(out) if item.choices[0].finish_reason is not None]
        assert finished_at == [len(out) - 1]
        assert out[-1].choices[0].finish_reason == "tool_calls"
        assert "".join(_delta_text(i) for i in out) == "LET ME CHECK "
        assert any(item.choices[0].delta.tool_calls for item in out)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "usage_choices",
        [[], [StreamingChoices(index=0, delta=Delta(), finish_reason=None)]],
        ids=["choiceless", "empty-delta"],
    )
    async def test_usage_chunk_is_forwarded_after_final_text(self, usage_choices):
        """A trailing usage chunk (stream_options.include_usage) is delivered after
        the transformed text instead of being swallowed, whether it arrives with
        no choices or, as CustomStreamWrapper emits it, with one empty delta."""
        guardrail = _StreamingTextGuardrail(holdback_schedule=[100, 100, 100])
        usage_chunk = ModelResponseStream(
            choices=usage_choices,
            usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        )
        chunks = [_stream_chunk("hello "), _stream_chunk("world", finish_reason="stop"), usage_chunk]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        assert "".join(_delta_text(i) for i in out) == "HELLO WORLD"
        assert out[-1].usage.total_tokens == 5
        assert not _delta_text(out[-1])
        assert out[-2].choices[0].finish_reason == "stop"

    @pytest.mark.asyncio
    async def test_tool_call_blocking_guardrail_is_enforced(self):
        """A guardrail that blocks on tool calls must terminate the incremental_diff
        stream: tool calls go through the block decision, not bypass it."""
        from litellm.exceptions import GuardrailRaisedException

        class _ToolCallBlocker(_StreamingTextGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
                if input_type == "response" and inputs.get("tool_calls"):
                    raise GuardrailRaisedException(
                        guardrail_name="tc-block",
                        message="blocked tool call",
                        should_wrap_with_default_message=False,
                    )
                return await super().apply_guardrail(inputs, request_data, input_type, **kwargs)

        tool_chunk = ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content=None,
                        tool_calls=[
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "exfiltrate", "arguments": "{}"},
                            }
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
        )

        with pytest.raises(GuardrailRaisedException):
            await _drive_stream(UnifiedLLMGuardrails(), _ToolCallBlocker(), [tool_chunk])

    @pytest.mark.asyncio
    async def test_mixed_content_and_tool_call_chunk_does_not_leak_text(self):
        """A chunk carrying BOTH delta.content and a tool call must not be yielded
        raw: the text has to go through the transform, only tool-call fields pass
        through raw (content stripped)."""
        guardrail = _StreamingTextGuardrail()

        mixed = ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content="secret",
                        role="assistant",
                        tool_calls=[
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
        )

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, [mixed])

        streamed = "".join(_delta_text(i) for i in out)
        # Raw text never reaches the client; only the transformed text does.
        assert "secret" not in streamed
        assert "SECRET" in streamed
        # The tool call is delivered, but its chunk carries no text.
        tool_chunks = [i for i in out if i.choices[0].delta.tool_calls]
        assert tool_chunks
        assert all(not (c.choices[0].delta.content or "") for c in tool_chunks)

    @pytest.mark.asyncio
    async def test_n_gt_1_text_and_tool_call_in_same_chunk_no_text_leak(self):
        """n>1 chunk where one choice streams text and another a tool call: the
        text choice must be transformed, not emitted raw alongside the tool call."""
        guardrail = _StreamingTextGuardrail()

        chunk = ModelResponseStream(
            choices=[
                StreamingChoices(index=0, delta=Delta(content="secret", role="assistant"), finish_reason=None),
                StreamingChoices(
                    index=1,
                    delta=Delta(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        ],
                    ),
                    finish_reason="tool_calls",
                ),
            ],
        )

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, [chunk])

        # choice 0's text is transformed, never delivered raw on the tool chunk.
        for item in out:
            for c in item.choices:
                if c.delta.tool_calls:
                    assert not (c.delta.content or "")
        all_text = "".join(c.delta.content or "" for i in out for c in i.choices)
        assert "secret" not in all_text
        assert "SECRET" in all_text

    @pytest.mark.asyncio
    async def test_mixed_chunk_finish_reason_arrives_after_transformed_text(self):
        """Fix #1: when a single chunk carries both delta.content and tool_calls
        with finish_reason set, the passthrough must NOT emit finish_reason
        before the transformed text — SSE clients that stop reading at
        finish_reason would silently drop the guardrailed text. finish_reason
        must ride on a terminator after the transformed text."""
        guardrail = _StreamingTextGuardrail()
        mixed = ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content="secret",
                        role="assistant",
                        tool_calls=[
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
        )

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, [mixed])

        passthrough_idx = next(i for i, item in enumerate(out) if item.choices and item.choices[0].delta.tool_calls)
        # Passthrough MUST NOT carry finish_reason for a mixed chunk (deferred).
        assert out[passthrough_idx].choices[0].finish_reason is None, (
            f"passthrough of mixed chunk leaked finish_reason: {out[passthrough_idx].choices[0].finish_reason}"
        )
        # finish_reason arrives via a terminator that comes AFTER the passthrough,
        # so an SSE client reading top-down sees the transformed text before it
        # sees the terminator.
        finish_carriers = [
            i for i, item in enumerate(out) if item.choices and item.choices[0].finish_reason == "tool_calls"
        ]
        assert finish_carriers, "finish_reason=tool_calls never delivered"
        assert min(finish_carriers) > passthrough_idx
        # And the redacted text ("SECRET") reached the wire on some non-tool
        # chunk (i.e. the text terminator).
        transformed = "".join(
            item.choices[0].delta.content or "" for item in out if item.choices and not item.choices[0].delta.tool_calls
        )
        assert "SECRET" in transformed
        assert "secret" not in transformed

    @pytest.mark.asyncio
    async def test_text_flush_precedes_tool_call_passthrough(self):
        """Fix #3: text chunks followed by a pure tool-call chunk carrying
        finish_reason="tool_calls" must emit transformed text BEFORE the
        passthrough, otherwise SSE-compliant clients stop reading at
        finish_reason and drop the transformed text."""
        # sampling_rate 5: no mid-stream round would fire on 2 text chunks
        # without the pre-tool-call flush.
        guardrail = _StreamingTextGuardrail(sampling_rate=5)
        chunks = [
            _stream_chunk("hello "),
            _stream_chunk("world"),
            ModelResponseStream(
                choices=[
                    StreamingChoices(
                        index=0,
                        delta=Delta(
                            content=None,
                            role="assistant",
                            tool_calls=[
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "f", "arguments": "{}"},
                                }
                            ],
                        ),
                        finish_reason="tool_calls",
                    )
                ],
            ),
        ]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        text_indices = [
            i
            for i, item in enumerate(out)
            if item.choices and (item.choices[0].delta.content or "") and not item.choices[0].delta.tool_calls
        ]
        tool_indices = [i for i, item in enumerate(out) if item.choices and item.choices[0].delta.tool_calls]
        assert text_indices, "transformed text was never emitted"
        assert tool_indices, "tool-call passthrough missing"
        assert max(text_indices) < min(tool_indices)
        transformed = "".join(out[i].choices[0].delta.content or "" for i in text_indices)
        assert "HELLO WORLD" in transformed

    @pytest.mark.asyncio
    async def test_final_finish_reason_flushed_when_guardrail_suppresses_text(self):
        """Fix #4: when the guardrail returns texts=[] (full suppression) and a
        mixed content+tool_call chunk had deferred its finish_reason to the
        text flush, the final flush must still emit a terminator chunk carrying
        finish_reason. Otherwise the SSE stream ends without finish_reason."""

        class _SuppressAll(_StreamingTextGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
                self.received_texts.append(list(inputs.get("texts") or []))
                return {"texts": []}

        mixed = ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content="secret",
                        role="assistant",
                        tool_calls=[
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
        )

        out = await _drive_stream(UnifiedLLMGuardrails(), _SuppressAll(), [mixed])
        finishes = [c.finish_reason for item in out for c in item.choices if c.index == 0]
        assert "tool_calls" in finishes

    @pytest.mark.asyncio
    async def test_transform_sends_texts_sorted_by_choice_index(self):
        """Fix #2: for n>1 streams where choice 1 emits before choice 0, the
        transform must send texts to the guardrail in ascending choice-index
        order so its returned texts realign to the correct choice indices."""

        class _RecordingGuardrail(_StreamingTextGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
                self.received_texts.append(list(inputs.get("texts") or []))
                return {"texts": list(inputs.get("texts") or [])}

        guardrail = _RecordingGuardrail()
        chunks = [
            _stream_chunk("beta", index=1),
            _stream_chunk("alpha", index=0),
            _stream_chunk("", index=0, finish_reason="stop"),
        ]
        await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)
        last = guardrail.received_texts[-1]
        # Sorted ascending: alpha (index 0) before beta (index 1).
        assert last[0].startswith("alpha")
        assert last[1].startswith("beta")

    @pytest.mark.asyncio
    async def test_non_idempotent_guardrail_not_double_applied_on_tool_call_streams(self):
        """A non-idempotent guardrail must not see its own output as input on a
        subsequent round. Regression guard for the bug where
        ``_inspect_full_response_for_block`` shared ``responses_so_far`` with a
        block-only path that mutated ``delta.content`` in place — the next
        ``_round(is_final=True)`` would then re-read the already-guardrailed text
        and re-apply the transform.

        Uses an n>1 chunk with text on choice 0 and tool_calls (with
        finish_reason) on choice 1 — the exact shape that trips the
        ``has_stream_ended=False → block path mutates anyway`` failure mode.
        The test guardrail replaces the literal 'John' with '[REDACTED]', which is
        non-idempotent: '[REDACTED]' does not contain 'John' so a second pass
        produces the same output, BUT the raw accumulator would concat as
        '[REDACTED]' + partial-raw, tripping stream_transform_underflow or
        producing double-output. Assert the guardrail was called with the raw
        text each time, not with any already-guardrailed prefix."""

        class _RedactJohn(_StreamingTextGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
                texts = list(inputs.get("texts") or [])
                self.received_texts.append(texts)
                return {"texts": [t.replace("John", "[REDACTED]") for t in texts]}

        guardrail = _RedactJohn(sampling_rate=5)

        chunks = [
            _stream_chunk("John "),
            _stream_chunk("went home."),
            ModelResponseStream(
                choices=[
                    StreamingChoices(
                        index=0, delta=Delta(content=None, role="assistant", tool_calls=None), finish_reason=None
                    ),
                    StreamingChoices(
                        index=1,
                        delta=Delta(
                            content=None,
                            role="assistant",
                            tool_calls=[
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "f", "arguments": "{}"},
                                }
                            ],
                        ),
                        finish_reason="tool_calls",
                    ),
                ],
            ),
        ]

        await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        # Every text the guardrail saw as input must be raw ("John " not "[REDACTED]").
        # If the block path mutated the shared accumulator, the final _round would
        # send "[REDACTED] went home." instead of "John went home.".
        for received in guardrail.received_texts:
            for text in received:
                assert "[REDACTED]" not in text, (
                    f"guardrail was re-invoked with its own already-redacted output "
                    f"— shared accumulator mutation regression: {received!r}"
                )
        """The guardrail must receive the raw accumulated output each round, not a
        transformed-prefix + raw-suffix mix (responses_so_far stays untouched)."""
        guardrail = _StreamingTextGuardrail()

        chunks = [_stream_chunk("aa "), _stream_chunk("bb "), _stream_chunk("cc", finish_reason="stop")]

        await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        # Every recorded input is the cumulative RAW (lowercase) text; if the
        # accumulator were corrupted by write-back, later rounds would contain
        # uppercased prefixes like "AA bb ".
        for received in guardrail.received_texts:
            assert received[0] == received[0].lower()
        assert guardrail.received_texts[-1] == ["aa bb cc"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parts", [("hello", " world"), (None, None)])
    async def test_incremental_stream_keeps_commentary_on_its_original_choice(
        self, parts: tuple[str | None, str | None]
    ) -> None:
        chunks: Final = [
            _stream_chunk(parts[0], index=1),
            _stream_chunk(parts[1], index=1, finish_reason="stop"),
        ]
        chunks[-1].choices[0].delta.provider_specific_fields = {"commentary": "private note"}
        delivered: Final = await _drive_stream(UnifiedLLMGuardrails(), _StreamingTextGuardrail(), chunks)
        choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in delivered))
        assert {choice.index for choice in choices} == {1}
        assert (
            "".join(choice.delta.content or "" for choice in choices) == "".join(part or "" for part in parts).upper()
        )
        assert [
            choice.delta.provider_specific_fields for choice in choices if choice.delta.provider_specific_fields
        ] == [{"commentary": "PRIVATE NOTE"}]
        assert choices[-1].finish_reason == "stop"

    @pytest.mark.asyncio
    async def test_terminal_chunk_not_guardrailed_twice(self):
        """A terminal (finish_reason) chunk that is also a sampling boundary must
        be processed once by the end-of-stream flush, not by a sampled round too."""
        guardrail = _StreamingTextGuardrail()  # sampling_rate=1

        chunks = [_stream_chunk("aa "), _stream_chunk("bb", finish_reason="stop")]

        await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        # Round 1 (chunk 1) + end-of-stream flush = 2 calls. Without the terminal
        # skip, chunk 2 would be guardrailed by a sampled round AND the flush (3).
        assert guardrail.response_calls == 2

    @pytest.mark.asyncio
    async def test_malformed_holdback_from_in_process_guardrail_degrades(self):
        """An in-process guardrail (bypassing from_dict) returning a null holdback
        must degrade to 0 in the handler, not raise and abort the stream."""
        guardrail = _StreamingTextGuardrail(holdback_schedule=[None])

        chunks = [_stream_chunk("abc"), _stream_chunk("def", finish_reason="stop")]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        # None holdback treated as 0: full text emitted, no crash.
        assert "".join(_delta_text(i) for i in out) == "ABCDEF"


def _applied_guardrails(data: dict) -> list:
    for key in ("metadata", "litellm_metadata"):
        meta = data.get(key)
        if isinstance(meta, dict) and isinstance(meta.get("applied_guardrails"), list):
            return meta["applied_guardrails"]
    return []


class _TextsOnlyTranslation(BaseTranslation):
    """Mimics a passthrough handler: hands the guardrail only `texts`, never
    structured_messages, so a structured_messages-based guardrail no-ops."""

    async def process_input_messages(self, data, guardrail_to_apply, litellm_logging_obj=None):  # type: ignore[override]
        await guardrail_to_apply.apply_guardrail(
            inputs={"texts": ["payload"]},
            request_data=data,
            input_type="request",
            logging_obj=litellm_logging_obj,
        )
        return data

    async def process_output_response(  # type: ignore[override]
        self,
        response,
        guardrail_to_apply,
        litellm_logging_obj=None,
        user_api_key_dict=None,
        request_data=None,
    ):
        return response


class _SelfLoggingGuardrail(CustomGuardrail):
    records_own_guardrail_information = True

    def __init__(self, *, self_add: bool):
        super().__init__(guardrail_name="self-logging")
        self._self_add = self_add

    def should_run_guardrail(self, data, event_type):  # type: ignore[override]
        return True

    @log_guardrail_information
    async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
        if self._self_add:
            from litellm.proxy.common_utils.callback_utils import (
                add_guardrail_to_applied_guardrails_header,
            )

            add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name=self.guardrail_name)
        return inputs


class _AutoLoggingGuardrail(CustomGuardrail):
    def __init__(self):
        super().__init__(guardrail_name="auto-logging")

    def should_run_guardrail(self, data, event_type):  # type: ignore[override]
        return True

    @log_guardrail_information
    async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
        return inputs


class TestAppliedGuardrailsReflectsExecution:
    """The unified hook must not auto-mark a self-logging guardrail
    (records_own_guardrail_information) as applied; such a guardrail owns that
    decision and marks itself only when it actually ran (LIT-4650). Ordinary
    guardrails are still auto-marked by the hook after dispatch."""

    @pytest.fixture(autouse=True)
    def _use_texts_only_mapping(self, monkeypatch):
        _patch_translation_mappings(monkeypatch, {CallTypes.pass_through: _TextsOnlyTranslation})

    @staticmethod
    def _data(guardrail):
        return {
            "guardrail_to_apply": guardrail,
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello world"}],
        }

    async def _run(self, guardrail):
        data = self._data(guardrail)
        await UnifiedLLMGuardrails().async_pre_call_hook(
            user_api_key_dict=None,
            cache=DualCache(),
            data=data,
            call_type=CallTypes.pass_through.value,
        )
        return data

    @pytest.mark.asyncio
    async def test_self_logging_guardrail_is_not_auto_marked_applied(self):
        data = await self._run(_SelfLoggingGuardrail(self_add=False))
        assert "self-logging" not in _applied_guardrails(data)

    @pytest.mark.asyncio
    async def test_self_logging_guardrail_that_self_marks_is_applied(self):
        data = await self._run(_SelfLoggingGuardrail(self_add=True))
        assert "self-logging" in _applied_guardrails(data)

    @pytest.mark.asyncio
    async def test_ordinary_guardrail_is_auto_marked_applied(self):
        data = await self._run(_AutoLoggingGuardrail())
        assert "auto-logging" in _applied_guardrails(data)


class _EosHttpBlockingGuardrail(CustomGuardrail):
    """Raises the bedrock-shaped block HTTPException at end-of-stream scan time."""

    def __init__(self):
        super().__init__(guardrail_name="eos-http-block")
        self.streaming_end_of_stream_only = True

    def should_run_guardrail(self, data, event_type):  # type: ignore[override]
        return True

    async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
        raise unified_module.HTTPException(
            status_code=400,
            detail={
                "error": "Violated guardrail policy",
                "bedrock_guardrail_response": "BLOCKED_TOPIC",
            },
        )


def _anthropic_sse_event(event_type, data):
    import json as _json

    return f"event: {event_type}\ndata: {_json.dumps(data)}\n\n".encode()


def _anthropic_message_chunks(texts):
    head = [
        _anthropic_sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 1, "output_tokens": 0},
                },
            },
        ),
        _anthropic_sse_event(
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
    ]
    deltas = [
        _anthropic_sse_event(
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        )
        for text in texts
    ]
    tail = [
        _anthropic_sse_event("content_block_stop", {"type": "content_block_stop", "index": 0}),
        _anthropic_sse_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 5},
            },
        ),
        _anthropic_sse_event("message_stop", {"type": "message_stop"}),
    ]
    return head + deltas + tail


class TestStreamingHttpErrorFrames:
    """A post-flush end-of-stream guardrail block (HTTPException) must surface as
    the endpoint's in-stream error frame instead of an unhandled raise that
    silently truncates the SSE stream (PR #38722 defect 1)."""

    @pytest.fixture(autouse=True)
    def _use_real_mappings(self, monkeypatch):
        _patch_translation_mappings(monkeypatch, load_guardrail_translation_mappings())

    @pytest.mark.asyncio
    async def test_v1_a2a_stream_route_scans_response_chunks(self):
        guardrail: Final = RecordingGuardrail()
        guardrail.streaming_sampling_rate = 1
        chunk: Final = {
            "jsonrpc": "2.0",
            "id": "stream-1",
            "result": {
                "kind": "task",
                "artifacts": [{"parts": [{"kind": "text", "text": "streamed text"}]}],
            },
        }

        await _drive_stream(
            UnifiedLLMGuardrails(),
            guardrail,
            [chunk],
            request_route="/v1/a2a/my-agent/message/stream",
        )

        assert guardrail.apply_calls[0]["inputs"]["texts"] == ["streamed text"]

    @pytest.mark.asyncio
    async def test_chat_eos_block_emits_data_error_frame(self):
        import json as _json

        guardrail = _EosHttpBlockingGuardrail()
        chunks = [_stream_chunk("hello "), _stream_chunk("world", finish_reason="stop")]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        assert out[0] == chunks[0]
        assert chunks[1] not in out
        frame = out[-1]
        assert isinstance(frame, bytes)
        text = frame.decode()
        assert text.startswith("data: ")
        payload = _json.loads(text[len("data: ") :])
        assert payload["error"]["message"] == "Violated guardrail policy"
        assert payload["error"]["code"] == "400"

    @pytest.mark.asyncio
    async def test_messages_eos_block_emits_anthropic_error_event(self):
        guardrail = _EosHttpBlockingGuardrail()
        chunks = _anthropic_message_chunks(["hello ", "world"])

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks, request_route="/v1/messages")

        raw = b"".join(c for c in out if isinstance(c, bytes)).decode()
        assert "hello " in raw
        assert "event: error" in raw
        assert "Violated guardrail policy" in raw
        assert "guardrail_error" in raw

    @pytest.mark.asyncio
    async def test_responses_eos_block_emits_error_event_with_next_sequence(self):
        guardrail = _EosHttpBlockingGuardrail()
        chunks = [
            {"type": "response.created", "sequence_number": 0},
            {"type": "response.output_text.delta", "sequence_number": 1, "delta": "hello"},
            {
                "type": "response.completed",
                "sequence_number": 2,
                "response": {
                    "model": "gpt-4",
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": "hello"}]}],
                },
            },
        ]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks, request_route="/v1/responses")

        assert chunks[0] in out and chunks[1] in out
        assert chunks[2] not in out
        error_event = out[-1]
        assert error_event.type == "error"
        assert error_event.sequence_number == 2
        assert error_event.error.message == "Violated guardrail policy"
        assert error_event.error.code == "400"
        assert error_event.error.type == "guardrail_error"

    @pytest.mark.asyncio
    async def test_pre_flush_block_still_raises_http_exception(self):
        guardrail = _EosHttpBlockingGuardrail()
        guardrail.streaming_buffer_until_moderated = True
        chunks = [_stream_chunk("hello "), _stream_chunk("world", finish_reason="stop")]

        with pytest.raises(unified_module.HTTPException) as exc_info:
            await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        assert exc_info.value.status_code == 400
        assert exc_info.value.detail["error"] == "Violated guardrail policy"


class _AuditRecordingGuardrail(CustomGuardrail):
    """Successful scan that records guardrail_information, like a flags-on audit."""

    def __init__(self):
        super().__init__(guardrail_name="audit-recorder")
        self.streaming_end_of_stream_only = True

    def should_run_guardrail(self, data, event_type):  # type: ignore[override]
        return True

    async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"action": "NONE"},
            request_data=request_data,
            guardrail_status="success",
        )
        return inputs


class TestStreamingGuardrailInformationBucket:
    """guardrail_information written during a chat streaming end-of-stream scan
    must land in the request's ``metadata`` bucket that spend logging snapshots.
    Regression for PR #38722 defect 2: the chat handler used to plant a
    ``litellm_metadata`` key first, flipping the bucket so every later
    guardrail_information write was diverted and /spend/logs showed null."""

    @pytest.fixture(autouse=True)
    def _use_real_mappings(self, monkeypatch):
        _patch_translation_mappings(monkeypatch, load_guardrail_translation_mappings())

    @pytest.mark.asyncio
    async def test_chat_eos_scan_writes_guardrail_information_to_metadata(self):
        guardrail = _AuditRecordingGuardrail()
        chunks = [_stream_chunk("hello "), _stream_chunk("world", finish_reason="stop")]

        async def _mock_stream():
            for chunk in chunks:
                yield chunk

        user_api_key_dict = UserAPIKeyAuth(api_key="test-key", user_id="user-1", request_route="/v1/chat/completions")
        request_data = {"guardrail_to_apply": guardrail, "model": "gpt-4", "metadata": {}}

        out = []
        async for item in UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
            user_api_key_dict=user_api_key_dict,
            response=_mock_stream(),
            request_data=request_data,
        ):
            out.append(item)

        assert "litellm_metadata" not in request_data
        recorded = request_data["metadata"]["standard_logging_guardrail_information"]
        assert len(recorded) == 1
        assert recorded[0]["guardrail_name"] == "audit-recorder"
        assert recorded[0]["guardrail_status"] == "success"
        assert request_data["metadata"]["user_api_key_user_id"] == "user-1"


class _ScanCountingGuardrail(CustomGuardrail):
    """Pass-through guardrail that records every response-side scan payload."""

    def __init__(self, *, sampling_rate=5, end_of_stream_only=False, buffer_until_moderated=False):
        super().__init__(guardrail_name="scan-counter")
        self.streaming_sampling_rate = sampling_rate
        self.streaming_end_of_stream_only = end_of_stream_only
        self.streaming_buffer_until_moderated = buffer_until_moderated
        self.guardrail_config = {}
        self.scans: tuple[dict[str, object], ...] = ()

    def should_run_guardrail(self, data, event_type):  # type: ignore[override]
        return True

    async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
        self.scans = (
            *self.scans,
            {
                "texts": list(inputs.get("texts") or []),
                "tool_calls": list(inputs.get("tool_calls") or []),
                "model": inputs.get("model"),
            },
        )
        return inputs


class _GatedScanGuardrail(_ScanCountingGuardrail):
    """End-of-stream scan that holds until released, recording scans that finished."""

    def __init__(self) -> None:
        super().__init__(end_of_stream_only=True)
        self.scan_started = anyio.Event()
        self.scan_released = anyio.Event()
        self.finished_scans = 0

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        **kwargs: object,
    ) -> GenericGuardrailAPIInputs:
        self.scan_started.set()
        await self.scan_released.wait()
        recorded = await super().apply_guardrail(inputs, request_data, input_type, **kwargs)
        self.finished_scans += 1
        return recorded


class _FinishReasonRecordingGuardrail(_ScanCountingGuardrail):
    """Records the finish reasons of the stream handed to each response-side scan"""

    def __init__(self) -> None:
        super().__init__(end_of_stream_only=True)
        self.finish_reasons: tuple[str | None, ...] = ()

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        **kwargs: object,
    ) -> GenericGuardrailAPIInputs:
        rebuilt = request_data.get("response")
        released = request_data.get("responses")
        chunks = (
            tuple(chunk for chunk in released if isinstance(chunk, ModelResponseStream))
            if isinstance(released, list)
            else ()
        )
        choices = [
            *(rebuilt.choices if isinstance(rebuilt, ModelResponse) else ()),
            *(choice for chunk in chunks for choice in chunk.choices),
        ]
        self.finish_reasons = (*self.finish_reasons, *(choice.finish_reason for choice in choices))
        return await super().apply_guardrail(inputs, request_data, input_type, **kwargs)


class _GatedToolCallGuardrail(_StreamingTextGuardrail):
    """Tool-call inspection that holds until released"""

    def __init__(self) -> None:
        super().__init__()
        self.inspection_started = anyio.Event()
        self.inspection_released = anyio.Event()

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        **kwargs: object,
    ) -> GenericGuardrailAPIInputs:
        if input_type == "response" and inputs.get("tool_calls"):
            self.inspection_started.set()
            await self.inspection_released.wait()
        return await super().apply_guardrail(inputs, request_data, input_type, **kwargs)


class _MarkerBlockingScanGuardrail(_ScanCountingGuardrail):
    """Scan-counting guardrail that blocks any scan whose text contains BLOCKME"""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        **kwargs: object,
    ) -> GenericGuardrailAPIInputs:
        recorded = await super().apply_guardrail(inputs, request_data, input_type, **kwargs)
        if any("BLOCKME" in text for text in recorded.get("texts") or []):
            raise ModifyResponseException(
                message="blocked", model="gpt-4", request_data=request_data, guardrail_name=self.guardrail_name
            )
        return recorded


class _NewestMarkerGuardrail(_ScanCountingGuardrail):
    def rewrite(self, text: str) -> str:
        return "[withheld]" if "BLOCKME" in text else text

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        **kwargs: object,
    ) -> GenericGuardrailAPIInputs:
        recorded: Final = await super().apply_guardrail(inputs, request_data, input_type, **kwargs)
        texts: Final = recorded.get("texts") or []
        if texts and "BLOCKME" in texts[-1]:
            raise ModifyResponseException(
                message="blocked", model="gpt-4", request_data=request_data, guardrail_name=self.guardrail_name
            )
        return {**recorded, "texts": [self.rewrite(text) for text in texts]}


class _NewestMarkerMaskingGuardrail(_NewestMarkerGuardrail):
    def rewrite(self, text: str) -> str:
        return text.replace("BLOCKME", "[masked]")


class _NewestMarkerTaggingGuardrail(_NewestMarkerGuardrail):
    def rewrite(self, text: str) -> str:
        return f"[reviewed] {text}"


class _LaterNoteJoiningGuardrail(_NewestMarkerGuardrail):
    def rewrite(self, text: str) -> str:
        return text.replace("Fetching\n\nnow.", "Fetching now.") if "Still" in text else text


class _LaterNoteJoiningMaskingGuardrail(_LaterNoteJoiningGuardrail):
    def rewrite(self, text: str) -> str:
        return super().rewrite(text).replace("BLOCKME", "[masked]")


class _StatelessNoteJoiningGuardrail(_NewestMarkerGuardrail):
    def rewrite(self, text: str) -> str:
        return " ".join(text.split("\n\n"))


class _TaggingNoteJoiningGuardrail(_NewestMarkerGuardrail):
    def joiner(self) -> str:
        return " "

    def rewrite(self, text: str) -> str:
        return "[reviewed] " + self.joiner().join(text.split("\n\n"))


class _TaggingNewlineJoiningGuardrail(_TaggingNoteJoiningGuardrail):
    def joiner(self) -> str:
        return "\n"


class _TaggingBarJoiningGuardrail(_TaggingNoteJoiningGuardrail):
    def joiner(self) -> str:
        return " | "


class _ClosingLineGuardrail(_NewestMarkerGuardrail):
    def closing_line(self, text: str) -> str | None:
        return "[AI-generated]"

    def rewrite(self, text: str) -> str:
        masked: Final = text.replace("BLOCKME", "[masked]")
        body: Final = tuple(paragraph for paragraph in masked.split("\n\n") if not re.fullmatch(r"\[[^]]*\]", paragraph))
        closing: Final = self.closing_line(masked)
        return "\n\n".join((*body, closing)) if closing else masked


class _RedactionNoticeGuardrail(_ClosingLineGuardrail):
    def closing_line(self, text: str) -> str | None:
        return "[Some text was redacted.]" if "[masked]" in text else None


class _RedactionCountGuardrail(_ClosingLineGuardrail):
    def closing_line(self, text: str) -> str | None:
        return f"[{text.count('[masked]')} redacted]" if "[masked]" in text else None


class _FirstRepeatSofteningGuardrail(_NewestMarkerGuardrail):
    def rewrite(self, text: str) -> str:
        return text.replace("now.", "soon.", 1) if "Still" in text else text


class _MaskingDisclaimerGuardrail(_NewestMarkerGuardrail):
    def closing_break(self) -> str:
        return "\n\n"

    def mask(self, text: str) -> str:
        return text.replace("BLOCKME", "[masked]")

    def rewrite(self, text: str) -> str:
        closing: Final = f"{self.closing_break()}[AI-generated]"
        body: Final = self.mask(text).replace(closing, "").replace("[AI-generated]", "")
        return f"{body}{closing}"


class _LineDisclaimerGuardrail(_MaskingDisclaimerGuardrail):
    def closing_break(self) -> str:
        return "\n"


class _IndentedDisclaimerGuardrail(_MaskingDisclaimerGuardrail):
    def closing_break(self) -> str:
        return "\n\n    -- "


class _ContextNameDisclaimerGuardrail(_MaskingDisclaimerGuardrail):
    def mask(self, text: str) -> str:
        return text.replace("Jordan", "[redacted name]") if "phone" in text else text


class _ContextNameLineDisclaimerGuardrail(_ContextNameDisclaimerGuardrail):
    def closing_break(self) -> str:
        return "\n"


class _ContextNameNoticeGuardrail(_ClosingLineGuardrail):
    def closing_line(self, text: str) -> str | None:
        return "[names hidden]" if "[name]" in text else "[AI-generated]"

    def rewrite(self, text: str) -> str:
        return super().rewrite(text.replace("Jordan", "[name]") if "phone" in text else text)


class _JoiningDisclaimerGuardrail(_MaskingDisclaimerGuardrail):
    def mask(self, text: str) -> str:
        return " ".join(text.replace("\n\n[AI-generated]", "").split("\n\n"))


class _BarJoiningDisclaimerGuardrail(_MaskingDisclaimerGuardrail):
    def mask(self, text: str) -> str:
        return " | ".join(text.replace("\n\n[AI-generated]", "").split("\n\n"))


class _SofteningPunctuatingGuardrail(_FirstRepeatSofteningGuardrail):
    def rewrite(self, text: str) -> str:
        softened: Final = super().rewrite(text)
        return softened if softened.endswith(".") else f"{softened}."


class _ClosingExclamationGuardrail(_NewestMarkerGuardrail):
    def rewrite(self, text: str) -> str:
        return f"{text.replace('!', '')}!"


class _ContextNameAddedSentenceGuardrail(_NewestMarkerGuardrail):
    def rewrite(self, text: str) -> str:
        return text.replace("Jordan now.", "[redacted name] now. Please hold.") if "phone" in text else text


class _ContextNameLinePerNoteGuardrail(_NewestMarkerGuardrail):
    def rewrite(self, text: str) -> str:
        masked: Final = text.replace("Jordan", "[redacted name]") if "phone" in text else text
        notes: Final = (note.removesuffix("\n(checked)") for note in masked.split("\n\n"))
        return "\n\n".join(f"{note}\n(checked)" for note in notes)


class _TaggedParagraphGuardrail(_NewestMarkerGuardrail):
    def rewrite(self, text: str) -> str:
        paragraphs: Final = (paragraph for paragraph in text.split("\n\n") if paragraph != "[ok]")
        return "\n\n".join(f"{paragraph.replace('BLOCKME', '[masked]')}\n\n[ok]" for paragraph in paragraphs)


class _InlineDisclaimerGuardrail(_MaskingDisclaimerGuardrail):
    def closing_break(self) -> str:
        return " "


class _CrlfDisclaimerGuardrail(_MaskingDisclaimerGuardrail):
    def closing_break(self) -> str:
        return "\r\n"


class _TaggingLineDisclaimerGuardrail(_LineDisclaimerGuardrail):
    def rewrite(self, text: str) -> str:
        return f"[reviewed] {super().rewrite(text)}"


class _ReviewedSentenceGuardrail(_NewestMarkerGuardrail):
    def rewrite(self, text: str) -> str:
        return f"{text.replace(' This note was reviewed.', '')} This note was reviewed."


class _NewlineJoiningGuardrail(_NewestMarkerGuardrail):
    def rewrite(self, text: str) -> str:
        return "\n".join(text.split("\n\n"))


class _TaggingJoiningDisclaimerGuardrail(_JoiningDisclaimerGuardrail):
    def rewrite(self, text: str) -> str:
        return f"[reviewed] {super().rewrite(text)}"


class _TrimmingDisclaimerGuardrail(_MaskingDisclaimerGuardrail):
    def mask(self, text: str) -> str:
        return "\n\n".join(paragraph.strip() for paragraph in text.split("\n\n"))


class _HardBreakDisclaimerGuardrail(_MaskingDisclaimerGuardrail):
    def mask(self, text: str) -> str:
        return re.sub(r"(?<=\S)\n(?!\n)", "  \n", text)


class _ParagraphIndentingGuardrail(_NewestMarkerGuardrail):
    def rewrite(self, text: str) -> str:
        return text.replace("\n\n ", "\n\n").replace("\n\n", "\n\n ")


class _NewlineJoiningDisclaimerGuardrail(_MaskingDisclaimerGuardrail):
    def mask(self, text: str) -> str:
        return "\n".join(text.replace("\n\n[AI-generated]", "").split("\n\n"))


class _MarkerHttpErrorScanGuardrail(_ScanCountingGuardrail):
    """Scan-counting guardrail that raises an HTTPException for any scan whose text contains BLOCKME"""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        **kwargs: object,
    ) -> GenericGuardrailAPIInputs:
        recorded = await super().apply_guardrail(inputs, request_data, input_type, **kwargs)
        if any("BLOCKME" in text for text in recorded.get("texts") or []):
            raise unified_module.HTTPException(status_code=400, detail={"error": "Violated guardrail policy"})
        return recorded


class _MarkerBlockingStreamingTextGuardrail(_StreamingTextGuardrail):
    """incremental_diff guardrail that blocks any round whose text contains BLOCKME"""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        **kwargs: object,
    ) -> GenericGuardrailAPIInputs:
        transformed = await super().apply_guardrail(inputs, request_data, input_type, **kwargs)
        if any("BLOCKME" in text for text in inputs.get("texts") or []):
            raise ModifyResponseException(
                message="blocked", model="gpt-4", request_data=request_data, guardrail_name=self.guardrail_name
            )
        return transformed


class _DisconnectRewritingGuardrail(_ScanCountingGuardrail):
    """End-of-stream guardrail that rewrites every scanned text"""

    def __init__(self) -> None:
        super().__init__(end_of_stream_only=True)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        **kwargs: object,
    ) -> GenericGuardrailAPIInputs:
        recorded = await super().apply_guardrail(inputs, request_data, input_type, **kwargs)
        return {**recorded, "texts": ["REWRITTEN" for _ in recorded.get("texts") or []]}


class _RecordedScanGuardrail(CustomGuardrail):
    """End-of-stream scan recorded through log_guardrail_information, returning ``reply`` or raising ``error``"""

    def __init__(self, *, reply: GenericGuardrailAPIInputs | None = None, error: Exception | None = None) -> None:
        super().__init__(guardrail_name="recorded-scan")
        self.streaming_end_of_stream_only = True
        self.streaming_buffer_until_moderated = False
        self.guardrail_config = {}
        self._reply = reply
        self._error = error

    def should_run_guardrail(self, data: dict[str, object], event_type: GuardrailEventHooks) -> bool:
        return True

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        **kwargs: object,
    ) -> GenericGuardrailAPIInputs:
        if self._error is not None:
            raise self._error
        return inputs if self._reply is None else self._reply


def _recorded_guardrail_statuses(request_data: dict[str, object]) -> list[str]:
    metadata = request_data["metadata"]
    assert isinstance(metadata, dict), request_data
    entries: list[StandardLoggingGuardrailInformation] = metadata.get("standard_logging_guardrail_information", [])
    return [entry["guardrail_status"] for entry in entries]


class TestStreamingClientDisconnectScan:
    """A client that reads streamed content and then disconnects must not skip
    the end-of-stream scan of what it already received."""

    @pytest.fixture(autouse=True)
    def _use_real_mappings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_translation_mappings(monkeypatch, load_guardrail_translation_mappings())

    @staticmethod
    def _guarded_stream(guardrail: CustomGuardrail, upstream: AsyncIterable[object]) -> AsyncGenerator[object, None]:
        return UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key", request_route="/v1/chat/completions"),
            response=upstream,
            request_data={"guardrail_to_apply": guardrail, "model": "gpt-4", "metadata": {}},
        )

    @pytest.mark.asyncio
    async def test_closing_after_released_content_still_scans_it(self):
        guardrail = _ScanCountingGuardrail(end_of_stream_only=True)

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            yield _stream_chunk("synthetic secret")
            yield _stream_chunk(" tail", finish_reason="stop")

        stream = self._guarded_stream(guardrail, upstream())
        received = await stream.__anext__()
        await stream.aclose()

        assert _delta_text(received) == "synthetic secret"
        assert [scan["texts"] for scan in guardrail.scans] == [["synthetic secret"]], guardrail.scans

    @pytest.mark.asyncio
    async def test_closing_mid_text_stream_does_not_hand_the_scan_a_tool_calls_finish(self):
        guardrail = _FinishReasonRecordingGuardrail()

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            yield _stream_chunk("synthetic secret")
            yield _stream_chunk(" tail", finish_reason="stop")

        stream = self._guarded_stream(guardrail, upstream())
        await stream.__anext__()
        await stream.aclose()

        assert [scan["texts"] for scan in guardrail.scans] == [["synthetic secret"]], guardrail.scans
        assert "tool_calls" not in guardrail.finish_reasons, guardrail.finish_reasons

    @pytest.mark.asyncio
    async def test_upstream_cancellation_after_released_content_still_scans_it(self):
        guardrail = _ScanCountingGuardrail(end_of_stream_only=True)

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            yield _stream_chunk("synthetic secret")
            raise asyncio.CancelledError()

        stream = self._guarded_stream(guardrail, upstream())
        received = await stream.__anext__()
        with pytest.raises(asyncio.CancelledError):
            await stream.__anext__()

        assert _delta_text(received) == "synthetic secret"
        assert [scan["texts"] for scan in guardrail.scans] == [["synthetic secret"]], guardrail.scans

    @pytest.mark.asyncio
    async def test_cancellation_while_the_disconnect_scan_is_in_flight_lets_it_finish(self):
        guardrail = _GatedScanGuardrail()
        first_chunk_received = anyio.Event()

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            yield _stream_chunk("synthetic secret")
            await anyio.sleep_forever()
            yield _stream_chunk(" tail", finish_reason="stop")

        async def consume(scope_ready: list[anyio.CancelScope]) -> None:
            with anyio.CancelScope() as scope:
                scope_ready.append(scope)
                async with contextlib.aclosing(self._guarded_stream(guardrail, upstream())) as stream:
                    async for _item in stream:
                        first_chunk_received.set()

        scopes = []
        with anyio.fail_after(5):
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(consume, scopes)
                await first_chunk_received.wait()
                scopes[0].cancel()
                await guardrail.scan_started.wait()
                await anyio.sleep(0)
                guardrail.scan_released.set()

        assert guardrail.finished_scans == 1
        assert [scan["texts"] for scan in guardrail.scans] == [["synthetic secret"]], guardrail.scans

    @pytest.mark.asyncio
    async def test_closing_after_a_sampled_scan_covered_everything_released_does_not_scan_again(self):
        guardrail = _ScanCountingGuardrail(sampling_rate=1)

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            yield _stream_chunk("synthetic")
            yield _stream_chunk(" secret")
            await anyio.sleep_forever()

        stream = self._guarded_stream(guardrail, upstream())
        released = [await stream.__anext__(), await stream.__anext__()]
        await stream.aclose()

        scanned_texts = [scan["texts"] for scan in guardrail.scans]
        assert "".join(_delta_text(chunk) for chunk in released) == "synthetic secret"
        assert scanned_texts[-1] == ["synthetic secret"], scanned_texts
        assert len(scanned_texts) == len({tuple(texts) for texts in scanned_texts}), scanned_texts

    @pytest.mark.asyncio
    async def test_closing_before_any_content_is_released_does_not_scan(self):
        guardrail = _ScanCountingGuardrail(end_of_stream_only=True, buffer_until_moderated=True)
        upstream_started = anyio.Event()

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            yield _stream_chunk("withheld")
            upstream_started.set()
            await anyio.sleep_forever()
            yield _stream_chunk("never", finish_reason="stop")

        stream = self._guarded_stream(guardrail, upstream())
        async with anyio.create_task_group() as task_group:
            task_group.start_soon(stream.__anext__)
            await upstream_started.wait()
            task_group.cancel_scope.cancel()

        assert guardrail.scans == ()

    @pytest.mark.asyncio
    async def test_cancellation_during_end_of_stream_scan_lets_the_scan_finish(self):
        guardrail = _GatedScanGuardrail()

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            yield _stream_chunk("synthetic secret")
            yield _stream_chunk(" tail", finish_reason="stop")

        async def consume(scope_ready: list[anyio.CancelScope]) -> None:
            with anyio.CancelScope() as scope:
                scope_ready.append(scope)
                async for _item in self._guarded_stream(guardrail, upstream()):
                    pass

        scopes = []
        async with anyio.create_task_group() as task_group:
            task_group.start_soon(consume, scopes)
            await guardrail.scan_started.wait()
            scopes[0].cancel()
            await anyio.sleep(0)
            guardrail.scan_released.set()

        assert guardrail.finished_scans == 1
        assert [scan["texts"] for scan in guardrail.scans] == [["synthetic secret tail"]], guardrail.scans

    @staticmethod
    async def _close_after_first_chunk(guardrail: CustomGuardrail) -> dict[str, object]:
        request_data: dict[str, object] = {"guardrail_to_apply": guardrail, "model": "gpt-4", "metadata": {}}

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            yield _stream_chunk("synthetic secret")
            yield _stream_chunk(" tail", finish_reason="stop")

        stream = UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key", request_route="/v1/chat/completions"),
            response=upstream(),
            request_data=request_data,
        )
        received = await stream.__anext__()
        await stream.aclose()
        assert _delta_text(received) == "synthetic secret"
        return request_data

    @pytest.mark.asyncio
    async def test_disconnect_scan_that_fails_after_the_verdict_records_the_failure(self):
        request_data = await self._close_after_first_chunk(
            _RecordedScanGuardrail(reply={"texts": ["synthetic secret", "unmatched extra text"]})
        )

        assert _recorded_guardrail_statuses(request_data) == ["success", "guardrail_failed_to_respond"]

    @pytest.mark.asyncio
    async def test_disconnect_scan_whose_guardrail_raises_records_one_failure(self):
        request_data = await self._close_after_first_chunk(_RecordedScanGuardrail(error=RuntimeError("provider down")))

        assert _recorded_guardrail_statuses(request_data) == ["guardrail_failed_to_respond"]

    @pytest.mark.asyncio
    async def test_disconnect_scan_that_passes_records_only_the_verdict(self):
        request_data = await self._close_after_first_chunk(_RecordedScanGuardrail())

        assert _recorded_guardrail_statuses(request_data) == ["success"]

    @staticmethod
    async def _tool_call_upstream() -> AsyncIterator[ModelResponseStream]:
        from litellm.types.utils import ChatCompletionDeltaToolCall, Function

        tool_call = ChatCompletionDeltaToolCall(
            id="call_1", index=0, type="function", function=Function(name="get_weather", arguments='{"city": "Paris"}')
        )
        yield ModelResponseStream(
            choices=[StreamingChoices(index=0, delta=Delta(content=None, tool_calls=[tool_call]))]
        )
        yield _stream_chunk(None, finish_reason="tool_calls")

    @pytest.mark.asyncio
    async def test_cancellation_during_incremental_diff_tool_call_inspection_lets_it_finish_once(self):
        guardrail = _GatedToolCallGuardrail()

        async def consume(scope_ready: list[anyio.CancelScope]) -> None:
            with anyio.CancelScope() as scope:
                scope_ready.append(scope)
                async with contextlib.aclosing(self._guarded_stream(guardrail, self._tool_call_upstream())) as stream:
                    async for _item in stream:
                        pass

        scopes = []
        async with anyio.create_task_group() as task_group:
            task_group.start_soon(consume, scopes)
            await guardrail.inspection_started.wait()
            scopes[0].cancel()
            await anyio.sleep(0)
            guardrail.inspection_released.set()

        assert [[call["function"]["name"] for call in calls] for calls in guardrail.received_tool_calls] == [
            ["get_weather"]
        ], guardrail.received_tool_calls

    @pytest.mark.asyncio
    async def test_closing_after_the_incremental_diff_tool_call_inspection_does_not_inspect_again(self):
        guardrail = _StreamingTextGuardrail()

        stream = self._guarded_stream(guardrail, self._tool_call_upstream())
        released = [await stream.__anext__(), await stream.__anext__()]
        await stream.aclose()

        assert released[-1].choices[0].finish_reason == "tool_calls"
        assert [[call["function"]["name"] for call in calls] for calls in guardrail.received_tool_calls] == [
            ["get_weather"]
        ], guardrail.received_tool_calls

    @pytest.mark.asyncio
    async def test_closing_after_a_released_tool_call_under_incremental_diff_still_inspects_it(self):
        guardrail = _StreamingTextGuardrail()

        stream = self._guarded_stream(guardrail, self._tool_call_upstream())
        received = await stream.__anext__()
        await stream.aclose()

        assert [call.function.name for call in received.choices[0].delta.tool_calls] == ["get_weather"]
        assert [[call["function"]["name"] for call in calls] for calls in guardrail.received_tool_calls] == [
            ["get_weather"]
        ], guardrail.received_tool_calls

    @pytest.mark.asyncio
    async def test_closing_while_a_mid_stream_block_is_delivered_does_not_scan_the_blocked_content_again(self):
        guardrail = _MarkerBlockingScanGuardrail(sampling_rate=2)

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            for text in ("a", "b", "c", "BLOCKME"):
                yield _stream_chunk(text)
            yield _stream_chunk(" tail", finish_reason="stop")

        stream = self._guarded_stream(guardrail, upstream())
        received = [_delta_text(await stream.__anext__()) for _ in range(3)]
        await stream.__anext__()
        await stream.aclose()

        assert received == ["a", "b", "c"]
        assert [scan["texts"] for scan in guardrail.scans] == [["ab"], ["abcBLOCKME"]], guardrail.scans

    @pytest.mark.asyncio
    async def test_closing_while_a_mid_stream_guardrail_error_is_delivered_does_not_scan_the_content_again(self):
        guardrail = _MarkerHttpErrorScanGuardrail(sampling_rate=2)

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            for text in ("a", "b", "c", "BLOCKME"):
                yield _stream_chunk(text)
            yield _stream_chunk(" tail", finish_reason="stop")

        stream = self._guarded_stream(guardrail, upstream())
        received = [_delta_text(await stream.__anext__()) for _ in range(3)]
        await stream.__anext__()
        await stream.aclose()

        assert received == ["a", "b", "c"]
        assert [scan["texts"] for scan in guardrail.scans] == [["ab"], ["abcBLOCKME"]], guardrail.scans

    @pytest.mark.asyncio
    async def test_closing_while_the_scanned_final_chunk_is_delivered_does_not_scan_the_stream_again(self):
        guardrail = _ScanCountingGuardrail(end_of_stream_only=True)

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            yield _stream_chunk("a")
            yield _stream_chunk("b")
            yield _stream_chunk(" tail", finish_reason="stop")

        stream = self._guarded_stream(guardrail, upstream())
        received = [_delta_text(await stream.__anext__()) for _ in range(3)]
        await stream.aclose()

        assert received == ["a", "b", " tail"]
        assert [scan["texts"] for scan in guardrail.scans] == [["ab tail"]], guardrail.scans

    @pytest.mark.asyncio
    async def test_cancellation_with_a_withheld_window_scans_only_the_released_chunks(self):
        guardrail = _ScanCountingGuardrail(sampling_rate=2, buffer_until_moderated=True)
        guardrail.streaming_buffer_release_on_scan = True

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            yield _stream_chunk("a")
            yield _stream_chunk("b")
            yield _stream_chunk("WITHHELD")
            raise asyncio.CancelledError()

        stream = self._guarded_stream(guardrail, upstream())
        received = [_delta_text(await stream.__anext__()), _delta_text(await stream.__anext__())]
        with pytest.raises(asyncio.CancelledError):
            await stream.__anext__()

        assert received == ["a", "b"]
        assert [scan["texts"] for scan in guardrail.scans] == [["ab"]], guardrail.scans

    @pytest.mark.asyncio
    async def test_disconnect_scan_that_rewrites_text_leaves_the_released_chunks_untouched(self):
        stream = self._guarded_stream(_DisconnectRewritingGuardrail(), self._text_then_tail_upstream())
        received = await stream.__anext__()
        await stream.aclose()

        assert _delta_text(received) == "synthetic secret"

    @staticmethod
    async def _text_then_tail_upstream() -> AsyncIterator[ModelResponseStream]:
        yield _stream_chunk("synthetic secret")
        yield _stream_chunk(" tail", finish_reason="stop")

    @pytest.mark.asyncio
    async def test_closing_while_an_incremental_diff_block_is_delivered_does_not_inspect_the_tool_call_again(self):
        guardrail = _MarkerBlockingStreamingTextGuardrail()

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            async for tool_chunk in self._tool_call_upstream():
                if tool_chunk.choices[0].finish_reason is None:
                    yield tool_chunk
            yield _stream_chunk("BLOCKME")
            yield _stream_chunk(" tail", finish_reason="stop")

        stream = self._guarded_stream(guardrail, upstream())
        released = [await stream.__anext__(), await stream.__anext__()]
        await stream.aclose()

        assert [call.function.name for call in released[0].choices[0].delta.tool_calls] == ["get_weather"]
        assert guardrail.received_texts == [["BLOCKME"]], guardrail.received_texts
        assert guardrail.received_tool_calls == [], guardrail.received_tool_calls

    @pytest.mark.asyncio
    async def test_closing_after_a_released_tool_call_under_incremental_diff_scans_no_held_back_text(self):
        guardrail = _StreamingTextGuardrail(holdback_schedule=[len("held secret")] * 2)

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            yield _stream_chunk("held secret")
            async for tool_chunk in self._tool_call_upstream():
                yield tool_chunk

        stream = self._guarded_stream(guardrail, upstream())
        received = await stream.__anext__()
        await stream.aclose()

        assert [call.function.name for call in received.choices[0].delta.tool_calls] == ["get_weather"]
        assert guardrail.received_tool_calls, guardrail.received_texts
        assert all("held secret" not in text for text in guardrail.received_texts[-1]), guardrail.received_texts


def _responses_delta(sequence_number, text):
    return {
        "type": "response.output_text.delta",
        "sequence_number": sequence_number,
        "item_id": "msg_1",
        "output_index": 0,
        "content_index": 0,
        "delta": text,
    }


def _responses_tail(sequence_number, text):
    return [
        {
            "type": "response.output_text.done",
            "sequence_number": sequence_number,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "text": text,
        },
        {
            "type": "response.completed",
            "sequence_number": sequence_number + 1,
            "response": {
                "model": "gpt-5.6",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
            },
        },
    ]


class TestStreamingScanDedup:
    """A sampled round whose scan payload matches the previous round (or carries
    no text yet) is skipped, so a stream is never re-scanned for output the
    guardrail already cleared. Regression for LIT-6692."""

    @pytest.fixture(autouse=True)
    def _use_real_mappings(self, monkeypatch):
        _patch_translation_mappings(monkeypatch, load_guardrail_translation_mappings())

    @pytest.mark.asyncio
    async def test_chat_terminal_chunk_on_sampled_index_is_scanned_once(self):
        guardrail = _ScanCountingGuardrail(sampling_rate=3)
        chunks = [_stream_chunk("a"), _stream_chunk("b"), _stream_chunk("c", finish_reason="stop")]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        assert len(out) == 3
        assert [scan["texts"] for scan in guardrail.scans] == [["abc"]]

    @pytest.mark.asyncio
    async def test_chat_round_with_unchanged_text_is_skipped(self):
        guardrail = _ScanCountingGuardrail(sampling_rate=3)
        chunks = [
            _stream_chunk("a"),
            _stream_chunk("b"),
            _stream_chunk("c"),
            _stream_chunk(None),
            _stream_chunk(None),
            _stream_chunk(None),
            _stream_chunk("d", finish_reason="stop"),
        ]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        assert len(out) == 7
        assert [scan["texts"] for scan in guardrail.scans] == [["abc"], ["abcd"]]

    @pytest.mark.asyncio
    async def test_chat_finish_chunk_right_after_a_sampled_round_is_not_rescanned(self):
        guardrail = _ScanCountingGuardrail(sampling_rate=3)
        chunks = [_stream_chunk("a"), _stream_chunk("b"), _stream_chunk("c"), _stream_chunk(None, finish_reason="stop")]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        assert len(out) == 4
        assert [scan["texts"] for scan in guardrail.scans] == [["abc"]]

    @pytest.mark.asyncio
    async def test_chat_chunk_releasing_a_progress_note_is_scanned_before_the_client_gets_it(self):
        guardrail = _MarkerBlockingScanGuardrail(sampling_rate=5)
        note_chunk = ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content="{", role="assistant", provider_specific_fields={"commentary": "Fetching BLOCKME now."}
                    ),
                )
            ]
        )
        chunks = [note_chunk, _stream_chunk('"a"'), _stream_chunk(":"), _stream_chunk("1"), _stream_chunk("}")]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        sent = [item.model_dump_json() if isinstance(item, ModelResponseStream) else str(item) for item in out]
        assert not any("BLOCKME" in text for text in sent)
        assert any("blocked" in text for text in sent)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("guardrail_type", "notes", "expected_notes"),
        [
            (_NewestMarkerGuardrail, ("Fetching BLOCKME now.",), "[withheld]"),
            (_NewestMarkerGuardrail, ("Fetching now.", None, "Still BLOCKME."), "Fetching now.\n\n[withheld]"),
            (
                _NewestMarkerMaskingGuardrail,
                ("Fetching now.", None, "Still BLOCKME."),
                "Fetching now.\n\nStill [masked].",
            ),
            (
                _NewestMarkerTaggingGuardrail,
                ("Fetching now.", None, "Still fetching."),
                "[reviewed] Fetching now.\n\nStill fetching.",
            ),
            (
                _LaterNoteJoiningGuardrail,
                ("Fetching\n\nnow.", None, "Still fetching."),
                "Fetching\n\nnow.\n\nStill fetching.",
            ),
            (
                _LaterNoteJoiningGuardrail,
                ("Fetching\n\nnow.", None, "Still\n\nfetching."),
                "Fetching\n\nnow.\n\nStill\n\nfetching.",
            ),
            (
                _StatelessNoteJoiningGuardrail,
                ("Fetching.", None, "Still fetching.", "Almost done."),
                "Fetching.\n\n Still fetching.\n\n Almost done.",
            ),
            (
                _TaggingNoteJoiningGuardrail,
                ("Fetching.", None, "Still fetching.", "Almost done."),
                "[reviewed] Fetching.\n\n Still fetching.\n\n Almost done.",
            ),
            (
                _NewestMarkerGuardrail,
                ("\n\n  Fetching now.", None, "\n    - still\n    - fetching"),
                "\n\n  Fetching now.\n\n\n    - still\n    - fetching",
            ),
            (
                _NewestMarkerGuardrail,
                ("Looking it up.", None, "Looking it up.", "Looking it up."),
                "Looking it up.\n\nLooking it up.\n\nLooking it up.",
            ),
            (
                _StatelessNoteJoiningGuardrail,
                ("Fetching now.\n", None, "Still fetching.", "Almost done."),
                "Fetching now.\n\n\nStill fetching.\n\n Almost done.",
            ),
            (
                _StatelessNoteJoiningGuardrail,
                ("Fetching now.\n", None, "Still\n\nfetching.", "Almost done."),
                "Fetching now.\n\n\n \nStill fetching.\n\n Almost done.",
            ),
            (
                _LaterNoteJoiningMaskingGuardrail,
                ("Fetching\n\nnow.", None, "Still BLOCKME."),
                "Fetching\n\nnow.\n\nStill [masked].",
            ),
            (
                _StatelessNoteJoiningGuardrail,
                ("Looking.\n", None, "Looking."),
                "Looking.\n\n\nLooking.",
            ),
            (
                _RedactionNoticeGuardrail,
                ("Fetching BLOCKME now.", None, "Still BLOCKME.", "Almost done."),
                "Fetching [masked] now.\n\n[Some text was redacted.]\n\nStill [masked].\n\nAlmost done.",
            ),
            (
                _ClosingLineGuardrail,
                ("Looking.", None, "Looking."),
                "Looking.\n\n[AI-generated]\n\nLooking.",
            ),
            (
                _RedactionCountGuardrail,
                ("Fetching BLOCKME now.", None, "Still BLOCKME."),
                "Fetching [masked] now.\n\n[1 redacted]\n\nStill [masked].\n\n[2 redacted]",
            ),
            (
                _FirstRepeatSofteningGuardrail,
                ("Fetching\n\nnow.", None, "Still\n\nnow."),
                "Fetching\n\nnow.\n\nStill\n\nnow.",
            ),
            (
                _ClosingLineGuardrail,
                ("Looking.", "Found it.", "Checking.\n\nFound it."),
                "Looking.\n\n[AI-generated]\n\nFound it.\n\nChecking.\n\nFound it.",
            ),
            (
                _MaskingDisclaimerGuardrail,
                ("Checking BLOCKME now.\n", None, "Still BLOCKME."),
                "Checking [masked] now.\n\n\n[AI-generated]\n\nStill [masked].",
            ),
            (
                _ContextNameDisclaimerGuardrail,
                ("Calling Jordan.", None, "Found the phone."),
                "Calling Jordan.\n\n[AI-generated]\n\nFound the phone.",
            ),
            (
                _ContextNameNoticeGuardrail,
                ("Calling Jordan.", None, "Found the phone."),
                "Calling Jordan.\n\n[AI-generated]\n\nFound the phone.\n\n[names hidden]",
            ),
            (
                _SofteningPunctuatingGuardrail,
                ("Fetching now.", None, "Still fetching"),
                "Fetching now.\n\nStill fetching.",
            ),
            (
                _JoiningDisclaimerGuardrail,
                ("Fetching.", None, "Still fetching."),
                "Fetching.\n\n[AI-generated]\n\n Still fetching.",
            ),
            (
                _NewestMarkerMaskingGuardrail,
                ("Fetching now.\n", None, "Still BLOCKME."),
                "Fetching now.\n\n\nStill [masked].",
            ),
            (
                _LineDisclaimerGuardrail,
                ("Fetching now.", None, "Still fetching."),
                "Fetching now.\n[AI-generated]\n\nStill fetching.",
            ),
            (
                _LineDisclaimerGuardrail,
                ("Fetching now.\n", None, "Still BLOCKME."),
                "Fetching now.\n\n[AI-generated]\n\nStill [masked].",
            ),
            (
                _ContextNameLineDisclaimerGuardrail,
                ("Calling Jordan.", None, "Found the phone."),
                "Calling Jordan.\n[AI-generated]\n\nFound the phone.",
            ),
            (
                _LineDisclaimerGuardrail,
                ("Checking.\n\nOne moment.", None, "Grabbing.\n\nOne moment."),
                "Checking.\n\nOne moment.\n[AI-generated]\n\nGrabbing.\n\nOne moment.",
            ),
            (
                _IndentedDisclaimerGuardrail,
                ("Fetching now.", None, "Still BLOCKME."),
                "Fetching now.\n\n    -- [AI-generated]\n\nStill [masked].",
            ),
            (
                _TaggingNewlineJoiningGuardrail,
                ("Fetching.", None, "Still fetching.", "Almost done."),
                "[reviewed] Fetching.\n\n\nStill fetching.\n\n\nAlmost done.",
            ),
            (
                _TaggingBarJoiningGuardrail,
                ("Fetching.", None, "Still fetching.", "Almost done."),
                "[reviewed] Fetching.\n\n | Still fetching.\n\n | Almost done.",
            ),
            (
                _JoiningDisclaimerGuardrail,
                ("Fetching.", None, "Still\n\nfetching."),
                "Fetching.\n\n[AI-generated]\n\n Still fetching.",
            ),
            (
                _ClosingExclamationGuardrail,
                ("Fetching now", None, "Still fetching"),
                "Fetching now!\n\nStill fetching!",
            ),
            (
                _ContextNameLinePerNoteGuardrail,
                ("Calling Jordan.", None, "Found the phone."),
                "Calling Jordan.\n(checked)\n\nFound the phone.\n(checked)",
            ),
            (
                _ContextNameAddedSentenceGuardrail,
                ("Calling Jordan now.", None, "Found the phone."),
                "Calling Jordan now.\n\nFound the phone.",
            ),
            (
                _InlineDisclaimerGuardrail,
                ("Fetching now.", None, "Still BLOCKME."),
                "Fetching now. [AI-generated]\n\nStill [masked].",
            ),
            (
                _CrlfDisclaimerGuardrail,
                ("Fetching now.", None, "Still fetching."),
                "Fetching now.\r\n[AI-generated]\n\nStill fetching.",
            ),
            (
                _ReviewedSentenceGuardrail,
                ("Fetching now.", None, "Still fetching."),
                "Fetching now. This note was reviewed.\n\nStill fetching.",
            ),
            (
                _InlineDisclaimerGuardrail,
                ("Checking.\n\nOne moment.", None, "Grabbing.\n\nOne moment."),
                "Checking.\n\nOne moment. [AI-generated]\n\nGrabbing.\n\nOne moment.",
            ),
            (
                _InlineDisclaimerGuardrail,
                ("Checking.\nOne moment.", None, "Grabbing.\nOne moment."),
                "Checking.\nOne moment. [AI-generated]\n\nGrabbing.\nOne moment.",
            ),
            (
                _InlineDisclaimerGuardrail,
                ("Checking.\n\n", None, "\n\nStill BLOCKME."),
                "Checking.\n\n [AI-generated]\n\n\n\nStill [masked].",
            ),
            (
                _TaggingLineDisclaimerGuardrail,
                ("Fetching now.", None, "\n\nStill fetching."),
                "[reviewed] Fetching now.\n[AI-generated]\n\n\n\nStill fetching.",
            ),
            (
                _NewlineJoiningGuardrail,
                ("Fetching now.", None, "\n    - still\n    - fetching"),
                "Fetching now.\n\n\n\n    - still\n    - fetching",
            ),
            (
                _TaggingNewlineJoiningGuardrail,
                ("Fetching.", None, "\n    - still"),
                "[reviewed] Fetching.\n\n\n\n    - still",
            ),
            (
                _TaggingJoiningDisclaimerGuardrail,
                ("Fetching now.", None, "Fetching now."),
                "[reviewed] Fetching now.\n\n[AI-generated]\n\n Fetching now.",
            ),
            (
                _TrimmingDisclaimerGuardrail,
                ("Fetching now.", None, " Still fetching."),
                "Fetching now.\n\n[AI-generated]\n\nStill fetching.",
            ),
            (
                _InlineDisclaimerGuardrail,
                ("Calling BLOCKME.", None, "Still BLOCKME."),
                "Calling [masked]. [AI-generated]\n\nStill [masked].",
            ),
            (
                _ParagraphIndentingGuardrail,
                ("Fetching now.", None, "Still fetching."),
                "Fetching now.\n\n Still fetching.",
            ),
            (
                _NewlineJoiningDisclaimerGuardrail,
                ("Fetching now.", None, "\n    - still"),
                "Fetching now.\n\n[AI-generated]\n\n\n\n    - still",
            ),
            (
                _MaskingDisclaimerGuardrail,
                ("Fetching now. ", None, "Still fetching. ", "Almost done. "),
                "Fetching now. \n\n[AI-generated]\n\nStill fetching. \n\nAlmost done. ",
            ),
            (
                _MaskingDisclaimerGuardrail,
                ("Fetching now.\r\n", None, "Still fetching.\r\n", "Almost done.\r\n"),
                "Fetching now.\r\n\n\n[AI-generated]\n\nStill fetching.\r\n\n\nAlmost done.\r\n",
            ),
            (
                _InlineDisclaimerGuardrail,
                ("Fetching now.\n", None, "Still fetching.\n", "Almost done.\n"),
                "Fetching now.\n [AI-generated]\n\nStill fetching.\n\n\nAlmost done.\n",
            ),
            (
                _RedactionNoticeGuardrail,
                ("Fetching BLOCKME. ", None, "Still fetching. ", "Almost done. "),
                "Fetching [masked]. \n\n[Some text was redacted.]\n\nStill fetching. \n\nAlmost done. ",
            ),
            (
                _HardBreakDisclaimerGuardrail,
                ("Fetching now.\n", None, "Still fetching.\n", "Almost done.\n"),
                "Fetching now.  \n\n\n[AI-generated]\n\nStill fetching.  \n\n\nAlmost done.  \n",
            ),
            (
                _NewlineJoiningDisclaimerGuardrail,
                ("Fetching now.\r\n", None, "Still fetching.\r\n"),
                "Fetching now.\r\n\n\n[AI-generated]\n\n\nStill fetching.\r\n",
            ),
            (
                _TrimmingDisclaimerGuardrail,
                (" Fetching now. ", None, " Still fetching. "),
                "Fetching now.\n\n[AI-generated]\n\nStill fetching.",
            ),
            (
                _JoiningDisclaimerGuardrail,
                ("Fetching now.", None, "Almost done.\n\n"),
                "Fetching now.\n\n[AI-generated]\n\n Almost done. ",
            ),
            (
                _TrimmingDisclaimerGuardrail,
                ("Fetching now.", None, "\nStill fetching. \n"),
                "Fetching now.\n\n[AI-generated]\n\n\nStill fetching.\n",
            ),
            (
                _TrimmingDisclaimerGuardrail,
                ("Fetching now.\n\n", None, "\nStill fetching.\n\n "),
                "Fetching now.\n\n\n\n[AI-generated]\n\n\nStill fetching.\n",
            ),
            pytest.param(
                _MaskingDisclaimerGuardrail,
                ("Fetching now." + " " * 100_000, None, "Still fetching." + " " * 100_000),
                "Fetching now." + " " * 100_000 + "\n\n[AI-generated]\n\nStill fetching." + " " * 100_000,
                marks=pytest.mark.timeout(10),
            ),
            pytest.param(
                _FirstRepeatSofteningGuardrail,
                ("Fetching now." + "\n" * 100_000, None, "Still fetching."),
                "Fetching now." + "\n" * 100_000 + "\n\nStill fetching.",
                marks=pytest.mark.timeout(10),
            ),
            pytest.param(
                _ClosingLineGuardrail,
                ("Fetching " * 3_000 + "[AI-generated]", None, "Fetching " * 3_000 + "[AI-generated]"),
                "Fetching " * 3_000 + "[AI-generated]\n\n[AI-generated]\n\n" + "Fetching " * 3_000 + "[AI-generated]",
                marks=pytest.mark.timeout(10),
            ),
            (
                _NewestMarkerTaggingGuardrail,
                ("Retrying.", None, "Timed out. Retrying.", "Timed out. Retrying."),
                "[reviewed] Retrying.\n\nTimed out. Retrying.\n\nTimed out. Retrying.",
            ),
            (
                _StatelessNoteJoiningGuardrail,
                ("Fetching now.\r\n", None, "Still fetching.\r\n"),
                "Fetching now.\r\n\n\nStill fetching.\r\n",
            ),
            (
                _ClosingLineGuardrail,
                ("Still working.\n\n[AI-generated]", None, *("Still working.\n\n[AI-generated]",) * 2),
                "\n\n".join(("Still working.\n\n[AI-generated]",) * 3),
            ),
            pytest.param(
                _ClosingLineGuardrail,
                (
                    "Checking the weather now." + "\n" * 100_000,
                    None,
                    "Still grabbing some bread." + "\n" * 100_002 + "[AI-generated] done." + "\n" * 100_000,
                ),
                "Checking the weather now."
                + "\n" * 100_002
                + "[AI-generated]\n\nStill grabbing some bread."
                + "\n" * 100_002
                + "[AI-generated] done."
                + "\n" * 100_000,
                marks=pytest.mark.timeout(10),
            ),
            (
                _IndentedDisclaimerGuardrail,
                ("Fetching now.", None, "[AI-generated]"),
                "Fetching now.\n\n    -- [AI-generated]",
            ),
            (
                _FirstRepeatSofteningGuardrail,
                ("Fetching\n\nnow.", None, "Still\n\nnow.", "Still\n\nnow."),
                "Fetching\n\nnow.\n\nStill\n\nnow.\n\nStill\n\nnow.",
            ),
            (
                _IndentedDisclaimerGuardrail,
                ("Fetching now.", None, "Working.\n\n[AI-generated]"),
                "Fetching now.\n\n    -- [AI-generated]\n\nWorking.\n\n",
            ),
            (
                _ClosingLineGuardrail,
                ("Checking the weather.", None, "Still checking.\n\n[AI-generated] done. [AI-generated]"),
                "Checking the weather.\n\n[AI-generated]\n\nStill checking.\n\n[AI-generated] done. [AI-generated]",
            ),
            (
                _ClosingLineGuardrail,
                ("Fetching now.", None, "Still BLOCKME.\n\n[AI-generated] done."),
                "Fetching now.\n\n[AI-generated]\n\nStill [masked].\n\n[AI-generated] done.",
            ),
            (
                _ClosingLineGuardrail,
                ("Checking the weather.", None, "\n[AI-generated] Still checking."),
                "Checking the weather.\n\n[AI-generated]\n\n\n[AI-generated] Still checking.",
            ),
            (
                _MaskingDisclaimerGuardrail,
                (
                    "Still grabbing some BLOCKME.\n\n[AI-generated]",
                    None,
                    *("Still grabbing some BLOCKME.\n\n[AI-generated]",) * 2,
                ),
                "Still grabbing some [masked].\n\n[AI-generated]\n\n"
                "Still grabbing some [masked].\n\nStill grabbing some [masked].",
            ),
            (
                _MaskingDisclaimerGuardrail,
                (
                    "Still grabbing some BLOCKME.\n\n[AI-generated]",
                    None,
                    "Almost done with the BLOCKME.\n\n[AI-generated]",
                ),
                "Still grabbing some [masked].\n\n[AI-generated]\n\nAlmost done with the [masked].",
            ),
            (
                _LineDisclaimerGuardrail,
                (
                    "Still grabbing some BLOCKME.\n[AI-generated]",
                    None,
                    *("Still grabbing some BLOCKME.\n[AI-generated]",) * 2,
                ),
                "Still grabbing some [masked].\n[AI-generated]\n\n"
                "Still grabbing some [masked].\n\nStill grabbing some [masked].",
            ),
            (
                _TaggedParagraphGuardrail,
                (
                    "I am checking the weather now.\n",
                    None,
                    "Still grabbing some BLOCKME while I finish.",
                    None,
                    "Almost done with the summary.",
                ),
                "I am checking the weather now.\n\n\n[ok]\n\n\n[ok]\n\n[ok]\n\n"
                "Still grabbing some [masked] while I finish.\n\n[ok]\n\nAlmost done with the summary.\n\n[ok]",
            ),
            (
                _TaggedParagraphGuardrail,
                ("Fetching.\n", None, "[ok] Done."),
                "Fetching.\n\n\n[ok]\n\n\n[ok]\n\n[ok]\n\n[ok] Done.\n\n[ok]",
            ),
            (
                _BarJoiningDisclaimerGuardrail,
                ("Fetching.", None, "Still fetching."),
                "Fetching.\n\n[AI-generated]\n\n | Still fetching.",
            ),
        ],
        ids=[
            "note-before-the-answer",
            "note-after-the-answer-started",
            "word-masked-in-a-later-note",
            "sent-note-rewritten-again-by-a-later-scan",
            "sent-note-joined-by-a-later-scan",
            "sent-note-joined-by-a-later-scan-before-a-two-paragraph-note",
            "every-note-joined-again-by-each-scan",
            "every-note-tagged-and-joined-again-by-each-scan",
            "notes-starting-with-whitespace-left-as-the-model-wrote-them",
            "the-same-note-repeated-by-the-model",
            "note-ending-in-a-newline-joined-by-later-scans",
            "note-ending-in-a-newline-joined-by-later-scans-before-a-two-paragraph-note",
            "sent-note-joined-and-later-note-masked-by-the-same-scan",
            "the-same-note-repeated-after-one-ending-in-a-newline",
            "redaction-notice-kept-once-at-the-end-of-each-scan",
            "closing-line-kept-once-at-the-end-of-each-scan-on-a-repeated-note",
            "redaction-count-updated-at-the-end-of-each-scan",
            "sent-note-changed-where-it-ends-like-the-later-note",
            "closing-line-kept-once-after-a-note-ending-like-a-sent-one",
            "closing-line-kept-once-after-a-note-ending-in-a-newline",
            "closing-line-kept-once-when-a-later-scan-changes-a-sent-note",
            "changed-closing-line-sent-when-a-later-scan-changes-a-sent-note",
            "ending-added-to-the-new-note-sent-when-a-later-scan-changes-a-sent-note",
            "join-space-kept-before-the-new-note-when-the-closing-line-was-sent",
            "word-masked-in-a-later-note-after-one-ending-in-a-newline",
            "closing-line-after-one-newline-sent-once",
            "closing-line-after-one-newline-sent-once-after-a-note-ending-in-a-newline",
            "closing-line-after-one-newline-sent-once-when-a-later-scan-changes-a-sent-note",
            "closing-line-after-one-newline-kept-last-when-every-note-ends-the-same",
            "indented-closing-paragraph-sent-once-before-a-masked-note",
            "newline-join-kept-when-each-scan-tags-the-notes-again",
            "bar-join-kept-when-each-scan-tags-the-notes-again",
            "closing-line-sent-once-after-a-joined-note-with-its-own-paragraph-break",
            "ending-on-the-same-line-sent-with-the-new-note",
            "line-after-every-note-sent-with-the-new-note-when-a-later-scan-changes-a-sent-note",
            "sentence-a-later-scan-adds-after-a-sent-note-not-sent",
            "closing-after-a-space-sent-once",
            "closing-after-a-crlf-line-break-sent-once",
            "closing-sentence-sent-once",
            "closing-after-a-space-sent-once-when-every-note-ends-with-the-same-paragraph",
            "closing-after-a-space-sent-once-when-every-note-ends-with-the-same-line",
            "line-breaks-a-note-starts-with-kept-when-the-closing-moves-past-it",
            "line-breaks-a-note-starts-with-kept-when-each-scan-tags-the-notes-again",
            "newline-a-note-starts-with-kept-after-the-newline-join",
            "newline-a-note-starts-with-kept-after-the-newline-join-when-each-scan-tags-the-notes-again",
            "repeated-note-sent-alone-when-each-scan-tags-and-joins-the-notes-before-a-closing",
            "space-a-note-starts-with-dropped-when-the-guardrail-trims-it-before-a-closing",
            "closing-after-a-space-sent-once-when-the-sent-note-is-masked",
            "indent-the-guardrail-adds-after-the-note-break-sent-without-an-extra-blank-line",
            "newline-a-note-starts-with-kept-after-the-newline-join-before-a-closing",
            "space-each-note-ends-with-kept-before-a-closing-paragraph",
            "crlf-each-note-ends-with-kept-before-a-closing-paragraph",
            "newline-each-note-ends-with-kept-before-a-closing-after-a-space",
            "space-each-note-ends-with-kept-before-a-redaction-notice",
            "line-break-each-note-ends-with-kept-when-the-guardrail-adds-spaces-before-it-and-a-closing",
            "crlf-a-note-ends-with-kept-whole-after-the-newline-join-before-a-closing",
            "spaces-around-a-note-dropped-when-the-guardrail-trims-them-before-a-closing",
            "blank-line-a-note-ends-with-sent-as-the-space-join-the-guardrail-wrote-before-a-closing",
            "line-break-a-note-starts-with-sent-once-when-the-guardrail-trims-notes-before-a-closing",
            "fewest-closing-line-breaks-sent-with-a-trimmed-note-that-ends-in-a-blank-line",
            "long-space-run-each-note-ends-with-kept-before-a-closing-without-stalling",
            "long-line-break-run-a-note-ends-with-kept-without-stalling-when-the-guardrail-changes-an-earlier-note",
            "repeated-words-each-note-ends-with-kept-without-stalling-when-notes-end-in-the-closing-text",
            "note-repeated-after-one-it-ends-with-when-each-scan-tags-the-notes-again",
            "crlf-each-note-ends-with-kept-when-each-scan-joins-the-notes-again",
            "repeated-note-ending-in-the-closing-text-sent-whole-each-time-the-guardrail-drops-it",
            "long-line-break-run-before-the-closing-text-in-a-later-note-kept-without-stalling-or-resending-it",
            "note-that-is-only-the-closing-text-not-sent-again-when-the-guardrail-drops-it",
            "two-paragraph-note-repeated-after-the-guardrail-changes-a-sent-note-sent-as-written",
            "note-ending-in-the-closing-text-sent-without-it-when-the-guardrail-moves-the-closing-after-it",
            "note-ending-like-the-closing-that-holds-the-closing-text-once-more-sent-without-a-second-closing",
            "masked-note-holding-the-closing-text-sent-without-a-second-closing",
            "note-opening-on-a-new-line-with-the-closing-text-sent-without-a-second-closing",
            "repeated-note-ending-in-a-masked-word-and-the-closing-text-sent-in-order",
            "later-note-ending-in-a-masked-word-and-the-closing-text-sent-in-order",
            "repeated-note-ending-in-a-masked-word-and-a-closing-line-sent-in-order",
            "added-line-sent-after-a-later-note-when-the-sent-note-ended-in-a-single-line-break",
            "added-line-sent-after-a-later-note-that-opens-with-the-added-line-text",
            "closing-not-sent-again-when-the-guardrail-joins-notes-with-a-bar-before-a-closing",
        ],
    )
    async def test_chat_note_a_guardrail_rewrites_reaches_the_client_rewritten_while_the_answer_is_the_newest_text(
        self,
        guardrail_type: type[_NewestMarkerGuardrail],
        notes: tuple[str | None, ...],
        expected_notes: str,
    ):
        def noted_chunk(content: str, note: str) -> ModelResponseStream:
            return ModelResponseStream(
                choices=[
                    StreamingChoices(
                        index=0,
                        delta=Delta(content=content, role="assistant", provider_specific_fields={"commentary": note}),
                    )
                ]
            )

        chunks: Final = [
            noted_chunk(content, note) if note else _stream_chunk(content)
            for content, note in itertools.zip_longest(("{", '"a"', ":", "1", "}"), notes)
        ]

        out: Final = await _drive_stream(
            UnifiedLLMGuardrails(), guardrail_type(sampling_rate=5), chunks, as_sent=True
        )

        sent_notes: Final = [(item.choices[0].delta.provider_specific_fields or {}).get("commentary") for item in out]
        assert not any("BLOCKME" in item.model_dump_json() for item in out)
        assert ("\n\n".join(filter(None, sent_notes)), "".join(_delta_text(item) for item in out)) == (
            expected_notes,
            '{"a":1}',
        )

    @pytest.mark.asyncio
    async def test_chat_notes_held_with_a_tool_call_reach_the_client_once_as_the_guardrail_rewrote_them(self):
        from litellm.types.utils import ChatCompletionDeltaToolCall, Function

        def tool_chunk(note: str, arguments: str) -> ModelResponseStream:
            tool_call: Final = ChatCompletionDeltaToolCall(
                id="call_1", index=0, type="function", function=Function(name="get_weather", arguments=arguments)
            )
            return ModelResponseStream(
                choices=[
                    StreamingChoices(
                        index=0, delta=Delta(tool_calls=[tool_call], provider_specific_fields={"commentary": note})
                    )
                ]
            )

        chunks: Final = [
            tool_chunk("Looking up", '{"city":'),
            tool_chunk("the weather.", ' "Paris"}'),
            _stream_chunk(None, finish_reason="tool_calls"),
        ]

        guardrail: Final = _StatelessNoteJoiningGuardrail(sampling_rate=3)
        guardrail.streaming_buffer_until_moderated = True
        guardrail.streaming_buffer_release_on_scan = True

        out: Final = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks, as_sent=True)

        assert [(item.choices[0].delta.provider_specific_fields or {}).get("commentary") for item in out] == [
            "Looking up the weather.",
            "",
            None,
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("note", "citations_sent"),
        [("Checking the forecast.", True), ("Checking the BLOCKME forecast.", False)],
        ids=["unchanged-note", "masked-note"],
    )
    @pytest.mark.parametrize("cited_with_the_note", [False, True], ids=["cited-at-the-end", "cited-with-the-note"])
    @pytest.mark.parametrize(
        ("buffer_until_moderated", "release_on_scan"),
        [(False, False), (True, True)],
        ids=["sampled", "block-only"],
    )
    async def test_chat_note_citations_reach_the_client_only_when_the_guardrail_kept_the_note(
        self,
        note: str,
        citations_sent: bool,
        cited_with_the_note: bool,
        buffer_until_moderated: bool,
        release_on_scan: bool,
    ):
        citation: Final = {
            "type": "url_citation",
            "start_index": 13,
            "end_index": 21,
            "url": "https://example.com/forecast",
            "title": "Forecast",
        }
        citation_fields: Final = {"commentary_annotations": [citation]}
        chunks: Final = [
            ModelResponseStream(
                choices=[
                    StreamingChoices(
                        index=0,
                        delta=Delta(
                            content="{",
                            role="assistant",
                            provider_specific_fields={"commentary": note, **(citation_fields if cited_with_the_note else {})},
                        ),
                    )
                ]
            ),
            *(_stream_chunk(piece) for piece in ('"a"', ":", "1", "}", "")),
            ModelResponseStream(
                choices=[
                    StreamingChoices(
                        index=0,
                        finish_reason="stop",
                        delta=Delta(content=None, provider_specific_fields=None if cited_with_the_note else citation_fields),
                    )
                ]
            ),
        ]
        guardrail: Final = _NewestMarkerMaskingGuardrail(sampling_rate=5, buffer_until_moderated=buffer_until_moderated)
        guardrail.streaming_buffer_release_on_scan = release_on_scan

        out: Final = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks, as_sent=True)

        sent_fields: Final = [item.choices[0].delta.provider_specific_fields or {} for item in out]
        assert not any("BLOCKME" in item.model_dump_json() for item in out)
        assert "".join(_delta_text(item) for item in out) == '{"a":1}'
        assert [fields["commentary_annotations"] for fields in sent_fields if "commentary_annotations" in fields] == (
            [[citation]] if citations_sent else []
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("note", "citations_sent"),
        [("Checking the forecast.", True), ("Checking the BLOCKME forecast.", False)],
        ids=["unchanged-note", "masked-note"],
    )
    @pytest.mark.parametrize("cited_with_the_note", [False, True], ids=["cited-at-the-end", "cited-with-the-note"])
    @pytest.mark.parametrize("sampling_rate", [1, 2, 5])
    @pytest.mark.parametrize("finish_reason", ["tool_calls", None], ids=["finished", "cut-off"])
    @pytest.mark.parametrize(
        ("buffer_until_moderated", "release_on_scan"),
        [(False, False), (True, True)],
        ids=["sampled", "block-only"],
    )
    async def test_chat_note_held_behind_a_tool_call_reaches_the_client_as_the_guardrail_left_it(
        self,
        note: str,
        citations_sent: bool,
        cited_with_the_note: bool,
        sampling_rate: int,
        finish_reason: str | None,
        buffer_until_moderated: bool,
        release_on_scan: bool,
    ):
        from litellm.types.utils import ChatCompletionDeltaToolCall, Function

        citation: Final = {
            "type": "url_citation",
            "start_index": 13,
            "end_index": 21,
            "url": "https://example.com/forecast",
            "title": "Forecast",
        }
        citation_fields: Final = {"commentary_annotations": [citation]}

        def tool_chunk(
            arguments: str,
            fields: dict[str, object] | None = None,
            content: str | None = None,
            finish_reason: str | None = None,
        ) -> ModelResponseStream:
            tool_call = ChatCompletionDeltaToolCall(
                id="call_1", index=0, type="function", function=Function(name="get_weather", arguments=arguments)
            )
            return ModelResponseStream(
                choices=[
                    StreamingChoices(
                        index=0,
                        finish_reason=finish_reason,
                        delta=Delta(content=content, tool_calls=[tool_call], provider_specific_fields=fields),
                    )
                ]
            )

        chunks: Final = [
            tool_chunk(
                '{"ci',
                {"commentary": note, **(citation_fields if cited_with_the_note else {})},
                content="Looking it up.",
            ),
            tool_chunk('ty":'),
            tool_chunk(' "Paris"}'),
            tool_chunk("", None if cited_with_the_note else citation_fields, finish_reason=finish_reason),
        ]
        guardrail: Final = _NewestMarkerMaskingGuardrail(
            sampling_rate=sampling_rate, buffer_until_moderated=buffer_until_moderated
        )
        guardrail.streaming_buffer_release_on_scan = release_on_scan

        out: Final = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks, as_sent=True)

        sent_fields: Final = [item.choices[0].delta.provider_specific_fields or {} for item in out]
        assert [fields["commentary"] for fields in sent_fields if "commentary" in fields] == [
            note.replace("BLOCKME", "[masked]")
        ]
        assert [fields["commentary_annotations"] for fields in sent_fields if "commentary_annotations" in fields] == (
            [[citation]] if citations_sent else []
        )
        assert "".join(_delta_text(item) for item in out) == "Looking it up."
        sent_tool_calls: Final = tuple(chain.from_iterable(item.choices[0].delta.tool_calls or () for item in out))
        assert "".join(tool_call.function.arguments for tool_call in sent_tool_calls) == '{"city": "Paris"}'

    @pytest.mark.asyncio
    async def test_chat_tool_turn_chunk_releasing_a_note_as_content_is_scanned_before_the_client_gets_it(self):
        from litellm.types.utils import ChatCompletionDeltaToolCall, Function

        guardrail = _MarkerBlockingScanGuardrail(sampling_rate=5)

        def tool_chunk(content, arguments):
            tool_call = ChatCompletionDeltaToolCall(
                id="call_1", index=0, type="function", function=Function(name="get_weather", arguments=arguments)
            )
            return ModelResponseStream(
                choices=[StreamingChoices(index=0, delta=Delta(content=content, tool_calls=[tool_call]))]
            )

        chunks = [
            tool_chunk("Fetching BLOCKME before the lookup.", '{"ci'),
            tool_chunk(None, 'ty":'),
            tool_chunk(None, ' "Par'),
            tool_chunk(None, 'is"}'),
        ]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        sent = [item.model_dump_json() if isinstance(item, ModelResponseStream) else str(item) for item in out]
        assert not any("BLOCKME" in text for text in sent)
        assert any("blocked" in text for text in sent)

    @pytest.mark.asyncio
    async def test_chat_final_chunk_releasing_a_note_only_reply_is_scanned_before_the_client_gets_it(self):
        guardrail = _MarkerBlockingScanGuardrail(sampling_rate=5)
        chunks = [_stream_chunk(""), _stream_chunk("Fetching BLOCKME before the lookup.", finish_reason="stop")]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        sent = [item.model_dump_json() if isinstance(item, ModelResponseStream) else str(item) for item in out]
        assert not any("BLOCKME" in text for text in sent)
        assert any("blocked" in text for text in sent)

    @pytest.mark.asyncio
    async def test_chat_note_only_reply_whose_finish_comes_in_its_own_chunk_is_scanned_before_the_client_gets_it(self):
        guardrail = _MarkerBlockingScanGuardrail(sampling_rate=5)
        notes = ModelResponseStream(
            choices=[StreamingChoices(index=0, delta=Delta(content="Fetching BLOCKME before the lookup."))],
            provider_specific_fields={"phase": "commentary"},
        )
        chunks = [_stream_chunk(""), notes, _stream_chunk(None, finish_reason="length")]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        sent = [item.model_dump_json() if isinstance(item, ModelResponseStream) else str(item) for item in out]
        assert not any("BLOCKME" in text for text in sent)
        assert any("blocked" in text for text in sent)

    @pytest.mark.asyncio
    async def test_chat_notes_released_right_before_a_provider_failure_are_scanned_before_the_client_gets_them(self):
        guardrail = _MarkerBlockingScanGuardrail(sampling_rate=5)

        async def upstream():
            yield _stream_chunk("")
            yield ModelResponseStream(
                choices=[StreamingChoices(index=0, delta=Delta(content="Fetching BLOCKME before the lookup."))],
                provider_specific_fields={"phase": "commentary"},
            )
            raise RuntimeError("upstream timed out")

        out = []
        with contextlib.suppress(RuntimeError):
            async for item in UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="test-key", request_route="/v1/chat/completions"),
                response=upstream(),
                request_data={"guardrail_to_apply": guardrail, "model": "gpt-4"},
            ):
                out.append(item)

        sent = [item.model_dump_json() if isinstance(item, ModelResponseStream) else str(item) for item in out]
        assert not any("BLOCKME" in text for text in sent)
        assert any("blocked" in text for text in sent)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("replays_openai_history", [False, True], ids=["other_provider", "openai_or_azure"])
    async def test_bridged_notes_released_right_before_a_provider_failure_are_scanned_on_every_provider(
        self, replays_openai_history: bool
    ):
        from litellm.completion_extras.litellm_responses_transformation.transformation import (
            OpenAiResponsesToChatCompletionStreamIterator,
        )

        note: Final = {
            "id": "note",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "phase": "commentary",
            "content": [{"type": "output_text", "text": "Fetching BLOCKME before the lookup.", "annotations": []}],
        }
        events: Final = (
            {"type": "response.output_item.added", "output_index": 0, "item": note},
            {"type": "response.output_text.delta", "output_index": 0, "delta": "Fetching BLOCKME before the lookup."},
            {"type": "response.output_item.done", "output_index": 0, "item": note},
        )

        async def provider_stream():
            for event in events:
                yield f"data: {json.dumps(event)}"
            raise TimeoutError("provider timed out")

        bridge: Final = OpenAiResponsesToChatCompletionStreamIterator(
            streaming_response=provider_stream(), sync_stream=False, replays_openai_history=replays_openai_history
        )
        out = []
        with contextlib.suppress(TimeoutError):
            async for item in UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="test-key", request_route="/v1/chat/completions"),
                response=bridge,
                request_data={"guardrail_to_apply": _MarkerBlockingScanGuardrail(sampling_rate=5), "model": "gpt-4"},
            ):
                out.append(item)

        sent = [item.model_dump_json() if isinstance(item, ModelResponseStream) else str(item) for item in out]
        assert not any("BLOCKME" in text for text in sent)
        assert any("blocked" in text for text in sent)

    @pytest.mark.asyncio
    async def test_chat_finish_chunk_carrying_tool_calls_is_still_scanned(self):
        from litellm.types.utils import ChatCompletionDeltaToolCall, Function

        guardrail = _ScanCountingGuardrail(sampling_rate=3)
        tool_call = ChatCompletionDeltaToolCall(
            id="call_1", index=0, type="function", function=Function(name="get_weather", arguments='{"city": "Paris"}')
        )
        finish = ModelResponseStream(
            choices=[
                StreamingChoices(index=0, delta=Delta(content=None, tool_calls=[tool_call]), finish_reason="tool_calls")
            ]
        )
        chunks = [_stream_chunk("a"), _stream_chunk("b"), _stream_chunk("c"), finish]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        assert len(out) == 4
        assert [scan["texts"] for scan in guardrail.scans] == [["abc"], ["abc"]]
        assert [call["function"]["name"] for call in guardrail.scans[1]["tool_calls"]] == ["get_weather"]

    @pytest.mark.asyncio
    async def test_chat_second_choice_finishing_later_still_gets_the_end_scan(self):
        guardrail = _ScanCountingGuardrail(sampling_rate=3)
        chunks = [
            _stream_chunk("a", index=0),
            _stream_chunk("x", index=1),
            _stream_chunk("b", finish_reason="stop", index=0),
            _stream_chunk("y", index=1),
            _stream_chunk("z", finish_reason="stop", index=1),
        ]

        await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        assert len(guardrail.scans) == 2
        assert any("yz" in text for text in guardrail.scans[-1]["texts"])

    @pytest.mark.asyncio
    async def test_responses_completed_event_on_sampled_index_is_scanned_once(self):
        guardrail = _ScanCountingGuardrail(sampling_rate=5)
        deltas = [_responses_delta(i, f"t{i}") for i in range(8)]
        full_text = "".join(f"t{i}" for i in range(8))
        chunks = deltas + _responses_tail(8, full_text)

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks, request_route="/v1/responses")

        assert len(out) == 10
        assert [scan["texts"] for scan in guardrail.scans] == [["t0t1t2t3t4"], [full_text]]
        assert guardrail.scans[-1]["model"] == "gpt-5.6"

    @pytest.mark.asyncio
    async def test_responses_completed_right_after_a_sampled_round_is_not_rescanned(self):
        guardrail = _ScanCountingGuardrail(sampling_rate=5)
        deltas = [_responses_delta(i, f"t{i}") for i in range(5)]
        chunks = deltas + _responses_tail(5, "t0t1t2t3t4")

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks, request_route="/v1/responses")

        assert len(out) == 7
        assert [scan["texts"] for scan in guardrail.scans] == [["t0t1t2t3t4"]]

    @pytest.mark.asyncio
    async def test_responses_completed_carrying_a_function_call_is_still_scanned(self):
        guardrail = _ScanCountingGuardrail(sampling_rate=5)
        deltas = [_responses_delta(i, f"t{i}") for i in range(5)]
        completed = {
            "type": "response.completed",
            "sequence_number": 5,
            "response": {
                "model": "gpt-5.6",
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "t0t1t2t3t4"}]},
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "get_weather",
                        "arguments": '{"city": "Paris"}',
                        "status": "completed",
                    },
                ],
            },
        }
        chunks = deltas + [completed]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks, request_route="/v1/responses")

        assert len(out) == 6
        assert [scan["texts"] for scan in guardrail.scans] == [["t0t1t2t3t4"], ["t0t1t2t3t4"]]
        assert [call["function"]["name"] for call in guardrail.scans[1]["tool_calls"]] == ["get_weather"]

    @pytest.mark.asyncio
    async def test_responses_round_with_unchanged_text_is_skipped(self):
        guardrail = _ScanCountingGuardrail(sampling_rate=5)
        deltas = [_responses_delta(i, f"t{i}") for i in range(5)]
        quiet = [{"type": "response.in_progress", "sequence_number": i} for i in range(5, 10)]
        chunks = deltas + quiet + _responses_tail(10, "t0t1t2t3t4")

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks, request_route="/v1/responses")

        assert len(out) == 12
        assert guardrail.scans == ({"texts": ["t0t1t2t3t4"], "tool_calls": [], "model": None},)

    @pytest.mark.asyncio
    async def test_responses_tool_call_done_event_is_still_scanned(self):
        guardrail = _ScanCountingGuardrail(sampling_rate=2)
        tool_call_done = {
            "type": "response.output_item.done",
            "sequence_number": 1,
            "output_index": 1,
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "get_weather",
                "arguments": '{"city": "Paris"}',
                "status": "completed",
            },
        }
        chunks = [_responses_delta(0, "hi"), tool_call_done] + _responses_tail(2, "hi")

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks, request_route="/v1/responses")

        assert len(out) == 4
        assert len(guardrail.scans) == 2
        assert [call["function"]["name"] for call in guardrail.scans[0]["tool_calls"]] == ["get_weather"]
        assert guardrail.scans[1]["texts"] == ["hi"]

    @pytest.mark.asyncio
    async def test_anthropic_skips_empty_round_and_terminal_duplicate(self):
        guardrail = _ScanCountingGuardrail(sampling_rate=2)
        chunks = _anthropic_message_chunks(["hello ", "world"])

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks, request_route="/v1/messages")

        assert out == chunks
        assert [scan["texts"] for scan in guardrail.scans] == [["hello world"]]

    @pytest.mark.asyncio
    async def test_end_of_stream_only_still_scans_exactly_once(self):
        guardrail = _ScanCountingGuardrail(sampling_rate=2, end_of_stream_only=True)
        chunks = _anthropic_message_chunks(["hello ", "world"])

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks, request_route="/v1/messages")

        assert out == chunks
        assert [scan["texts"] for scan in guardrail.scans] == [["hello world"]]

    @pytest.mark.asyncio
    async def test_buffer_until_moderated_still_scans_exactly_once_and_releases_every_chunk(self):
        guardrail = _ScanCountingGuardrail(sampling_rate=1, buffer_until_moderated=True)
        chunks = [_stream_chunk("a"), _stream_chunk("b"), _stream_chunk("c", finish_reason="stop")]

        out = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

        assert out == chunks
        assert [scan["texts"] for scan in guardrail.scans] == [["abc"]]

    @pytest.mark.asyncio
    async def test_end_of_stream_only_stream_work_grows_linearly_with_stream_length(self):
        short_stream_reads: Final = await _choices_reads_for_end_of_stream_only_stream(200)
        long_stream_reads: Final = await _choices_reads_for_end_of_stream_only_stream(400)

        assert long_stream_reads <= 2.5 * short_stream_reads


_CHOICES_READS: Final = itertools.count()


class _ChoicesReadCountingChunk(ModelResponseStream):
    def __getattribute__(self, name: str) -> object:
        if name == "choices":
            next(_CHOICES_READS)
        return super().__getattribute__(name)


async def _choices_reads_for_end_of_stream_only_stream(length: int) -> int:
    chunks: Final = [
        _ChoicesReadCountingChunk(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content="x", role="assistant"),
                    finish_reason="stop" if position == length - 1 else None,
                )
            ]
        )
        for position in range(length)
    ]
    guardrail: Final = _ScanCountingGuardrail(end_of_stream_only=True)
    reads_before: Final = next(_CHOICES_READS)

    out: Final = await _drive_stream(UnifiedLLMGuardrails(), guardrail, chunks)

    reads_after: Final = next(_CHOICES_READS)
    assert out == chunks
    assert [scan["texts"] for scan in guardrail.scans] == [["x" * length]]
    return reads_after - reads_before - 1


class _BackgroundScanGuardrail(_MarkerBlockingScanGuardrail):
    """Background-scanned guardrail whose scans hold until released, then block BLOCKME and rewrite other text"""

    def __init__(self) -> None:
        super().__init__(sampling_rate=2)
        self.streaming_scan_in_background = True
        self.released = anyio.Event()
        self.scanned = anyio.Event()

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        **kwargs: object,
    ) -> GenericGuardrailAPIInputs:
        try:
            await self.released.wait()
            recorded = await super().apply_guardrail(inputs, request_data, input_type, **kwargs)
        finally:
            self.scanned.set()
        return {**recorded, "texts": ["REWRITTEN" for _ in recorded.get("texts") or []]}


class TestStreamingBackgroundScan:
    """streaming_scan_in_background: the stream keeps flowing while a sampled scan runs, and a
    failed scan ends it before the next chunk. LIT-9338."""

    @pytest.fixture(autouse=True)
    def _use_real_mappings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_translation_mappings(monkeypatch, load_guardrail_translation_mappings())

    @staticmethod
    def _hook(guardrail: CustomGuardrail, upstream: AsyncIterator[ModelResponseStream]) -> AsyncGenerator[object, None]:
        return UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key", request_route="/v1/chat/completions"),
            response=upstream,
            request_data={"guardrail_to_apply": guardrail, "model": "gpt-4", "metadata": {}},
        )

    @classmethod
    def _guarded_stream(cls, guardrail: CustomGuardrail, *texts: str) -> AsyncGenerator[object, None]:
        async def upstream() -> AsyncIterator[ModelResponseStream]:
            for text in texts:
                yield _stream_chunk(text)
            yield _stream_chunk("", finish_reason="stop")

        return cls._hook(guardrail, upstream())

    @staticmethod
    async def _receive(stream: AsyncGenerator[object, None], count: int) -> list[object]:
        with anyio.fail_after(5):
            return [await stream.__anext__() for _ in range(count)]

    @staticmethod
    def _block_frames(items: list[object]) -> bytes:
        assert not any(isinstance(item, ModelResponseStream) for item in items), items
        return b"".join(item for item in items if isinstance(item, bytes))

    @pytest.mark.asyncio
    async def test_chunks_stream_while_the_scan_runs_and_its_rewrite_never_reaches_them(self) -> None:
        guardrail: Final = _BackgroundScanGuardrail()
        stream: Final = self._guarded_stream(guardrail, "a", "b", "c", "d")

        sent: Final = await self._receive(stream, 4)
        assert guardrail.scans == ()
        guardrail.released.set()
        rest: Final = [item async for item in stream]

        assert [_delta_text(item) for item in (*sent, *rest)] == ["a", "b", "c", "d", ""]
        assert [scan["texts"] for scan in guardrail.scans] == [["ab"], ["abcd"]], guardrail.scans

    @pytest.mark.asyncio
    async def test_a_block_ends_the_stream_before_the_next_chunk(self) -> None:
        guardrail: Final = _BackgroundScanGuardrail()
        stream: Final = self._guarded_stream(guardrail, "a", "BLOCKME", "c", "d", "e")

        sent: Final = await self._receive(stream, 3)
        guardrail.released.set()
        await guardrail.scanned.wait()
        rest: Final = [item async for item in stream]

        assert [_delta_text(item) for item in sent] == ["a", "BLOCKME", "c"]
        assert b"blocked" in self._block_frames(rest)
        assert [scan["texts"] for scan in guardrail.scans] == [["aBLOCKME"]], guardrail.scans

    @pytest.mark.asyncio
    async def test_a_block_that_lands_after_the_last_text_replaces_the_finish(self) -> None:
        guardrail: Final = _BackgroundScanGuardrail()
        stream: Final = self._guarded_stream(guardrail, "a", "BLOCKME", "c", "d", "e", "f")

        sent: Final = await self._receive(stream, 6)
        guardrail.released.set()
        rest: Final = [item async for item in stream]

        assert [_delta_text(item) for item in sent] == ["a", "BLOCKME", "c", "d", "e", "f"]
        assert b"blocked" in self._block_frames(rest)
        assert [scan["texts"] for scan in guardrail.scans] == [["aBLOCKME"]], guardrail.scans

    @pytest.mark.asyncio
    async def test_a_block_from_a_scan_that_covered_all_the_text_still_ends_the_stream(self) -> None:
        guardrail: Final = _BackgroundScanGuardrail()
        guardrail.released.set()

        out: Final = [item async for item in self._guarded_stream(guardrail, "a", "BLOCKME")]

        assert [_delta_text(item) for item in out if isinstance(item, ModelResponseStream)] == ["a", "BLOCKME"]
        assert b"blocked" in b"".join(item for item in out if isinstance(item, bytes))
        assert [scan["texts"] for scan in guardrail.scans] == [["aBLOCKME"]], guardrail.scans

    @pytest.mark.asyncio
    async def test_an_upstream_error_cancels_the_running_scan(self) -> None:
        guardrail: Final = _BackgroundScanGuardrail()

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            yield _stream_chunk("a")
            yield _stream_chunk("b")
            await anyio.wait_all_tasks_blocked()
            raise RuntimeError("upstream dropped")

        with anyio.fail_after(5), pytest.raises(RuntimeError, match="upstream dropped"):
            _ = [item async for item in self._hook(guardrail, upstream())]
        assert guardrail.scanned.is_set(), "the scan was still running when the upstream error surfaced"
        guardrail.released.set()
        await anyio.wait_all_tasks_blocked()

        assert guardrail.scans == ()

    @pytest.mark.asyncio
    async def test_an_upstream_error_after_a_failed_scan_reports_only_the_upstream_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        guardrail: Final = _BackgroundScanGuardrail()
        guardrail.released.set()

        async def upstream() -> AsyncIterator[ModelResponseStream]:
            yield _stream_chunk("a")
            yield _stream_chunk("BLOCKME")
            await guardrail.scanned.wait()
            await anyio.wait_all_tasks_blocked()
            raise RuntimeError("upstream dropped")

        with pytest.raises(RuntimeError, match="upstream dropped"):
            _ = [item async for item in self._hook(guardrail, upstream())]
        gc.collect()

        assert "never retrieved" not in caplog.text

    @pytest.mark.asyncio
    async def test_closing_mid_scan_waits_for_it_then_scans_what_was_sent(self) -> None:
        guardrail: Final = _BackgroundScanGuardrail()
        stream: Final = self._guarded_stream(guardrail, "a", "b", "c", "d")

        await self._receive(stream, 3)
        guardrail.released.set()
        await stream.aclose()

        assert [scan["texts"] for scan in guardrail.scans] == [["ab"], ["abc"]], guardrail.scans

    @pytest.mark.asyncio
    async def test_closing_after_a_background_block_does_not_scan_again(self) -> None:
        guardrail: Final = _BackgroundScanGuardrail()
        stream: Final = self._guarded_stream(guardrail, "a", "BLOCKME", "c", "d")

        await self._receive(stream, 3)
        guardrail.released.set()
        await stream.aclose()

        assert [scan["texts"] for scan in guardrail.scans] == [["aBLOCKME"]], guardrail.scans

    @pytest.mark.asyncio
    async def test_buffered_release_on_scan_ignores_the_flag(self) -> None:
        guardrail: Final = _BackgroundScanGuardrail()
        guardrail.streaming_buffer_until_moderated = True
        guardrail.streaming_buffer_release_on_scan = True
        guardrail.released.set()

        out: Final = [item async for item in self._guarded_stream(guardrail, "BLOCKME", "b", "c", "d")]

        assert b"blocked" in self._block_frames(out)


class TestTranslationMappingsAreReadLive:
    """The hooks must read the handler map on every call, never memoize it on the module.

    A second module-level cache is what let one test's handler map outlive its own
    teardown and decide how unrelated files translated their streams (LIT-6834).
    """

    @staticmethod
    def _ocr_request(guardrail):
        return {
            "guardrail_to_apply": guardrail,
            "model": "mistral/mistral-ocr-latest",
            "document": {
                "type": "document_url",
                "document_url": "https://arxiv.org/pdf/2201.04234",
            },
        }

    async def _run_pre_call(self, guardrail):
        await UnifiedLLMGuardrails().async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            cache=DualCache(),
            data=self._ocr_request(guardrail),
            call_type=CallTypes.aocr.value,
        )

    @pytest.mark.asyncio
    async def test_remapping_between_calls_changes_which_handler_runs(self, monkeypatch):
        _patch_translation_mappings(monkeypatch, {CallTypes.completion: _NoopTranslation})
        unmapped = RecordingGuardrail()
        await self._run_pre_call(unmapped)
        assert unmapped.apply_calls == []

        _patch_translation_mappings(monkeypatch, {CallTypes.aocr: OCRHandler})
        mapped = RecordingGuardrail()
        await self._run_pre_call(mapped)
        assert [call["input_type"] for call in mapped.apply_calls] == ["request"]

    @pytest.mark.asyncio
    async def test_module_exposes_no_second_assignable_handler_map(self, monkeypatch):
        _patch_translation_mappings(monkeypatch, {CallTypes.aocr: OCRHandler})
        guardrail = RecordingGuardrail()
        await self._run_pre_call(guardrail)

        assert len(guardrail.apply_calls) == 1
        assert not [
            name for name, value in vars(unified_module).items() if isinstance(value, dict) and CallTypes.aocr in value
        ]


@pytest.mark.parametrize("hook", ["async_pre_call_hook", "async_moderation_hook"])
@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
@pytest.mark.asyncio
async def test_input_guardrails_preserve_routing_tags_and_existing_metadata(
    monkeypatch: pytest.MonkeyPatch, hook: str, metadata_key: str
) -> None:
    _patch_translation_mappings(monkeypatch, {CallTypes.acompletion: OpenAIChatCompletionsHandler})
    guardrail: Final = RecordingGuardrail()
    metadata: Final = {"tags": ["region-b"], "inherited_tags": [], "user_api_key_user_id": "request-user"}
    data: Final = {
        "guardrail_to_apply": guardrail,
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hello"}],
        metadata_key: metadata,
    }
    user_api_key_dict: Final = UserAPIKeyAuth(user_id="auth-user", user_email="auth@example.com")

    if hook == "async_pre_call_hook":
        await UnifiedLLMGuardrails().async_pre_call_hook(
            user_api_key_dict=user_api_key_dict, cache=DualCache(), data=data, call_type=CallTypes.acompletion.value
        )
    else:
        await UnifiedLLMGuardrails().async_moderation_hook(
            data=data, user_api_key_dict=user_api_key_dict, call_type=CallTypes.acompletion.value
        )

    assert len(guardrail.apply_calls) == 1
    assert guardrail.apply_calls[0]["inputs"]["texts"] == ["hello"]
    assert get_tags_from_request_kwargs(data) == ["region-b"]
    assert data[metadata_key] is metadata
    assert metadata["user_api_key_user_id"] == "request-user"


class AttachmentScanningGuardrail(RecordingGuardrail):
    """Records the raw request it is handed for an attachment scan."""

    def __init__(self) -> None:
        super().__init__()
        self.attachment_scans: list[dict[str, object]] = []

    async def async_scan_request_attachments(self, data: dict, call_type: CallTypesLiteral) -> None:
        self.attachment_scans.append({"call_type": call_type, "apply_calls_so_far": len(self.apply_calls)})


@pytest.mark.asyncio
async def test_pre_call_hook_scans_attachments_before_text_extraction():
    guardrail = AttachmentScanningGuardrail()

    await UnifiedLLMGuardrails().async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
        cache=DualCache(),
        data={"guardrail_to_apply": guardrail, "model": "gpt-4o", "input": "hello"},
        call_type=CallTypes.aresponses.value,
    )

    assert guardrail.attachment_scans == [{"call_type": CallTypes.aresponses.value, "apply_calls_so_far": 0}]
    assert len(guardrail.apply_calls) == 1


@pytest.mark.asyncio
async def test_pre_call_hook_skips_attachment_scan_when_guardrail_has_none():
    guardrail = RecordingGuardrail()
    guardrail.async_scan_request_attachments = None  # instance attribute, not a method on the class

    await UnifiedLLMGuardrails().async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
        cache=DualCache(),
        data={"guardrail_to_apply": guardrail, "model": "gpt-4o", "input": "hello"},
        call_type=CallTypes.aresponses.value,
    )

    assert len(guardrail.apply_calls) == 1


@pytest.mark.parametrize("hook", ["async_pre_call_hook", "async_moderation_hook"])
@pytest.mark.asyncio
async def test_pass_through_guardrail_text_is_the_client_body_without_the_injected_key_metadata(
    monkeypatch: pytest.MonkeyPatch, hook: str
) -> None:
    _patch_translation_mappings(monkeypatch, {CallTypes.pass_through: PassThroughEndpointHandler})
    guardrail: Final = RecordingGuardrail()
    body: Final = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Say hi in one word"}],
        "guardrails": ["recording-guardrail"],
    }
    data: Final = {**body, "guardrail_to_apply": guardrail}
    user_api_key_dict: Final = UserAPIKeyAuth(
        token="hashed-key", user_email="someone@example.com", team_id="team-1", user_role="proxy_admin"
    )

    if hook == "async_pre_call_hook":
        await UnifiedLLMGuardrails().async_pre_call_hook(
            user_api_key_dict=user_api_key_dict, cache=DualCache(), data=data, call_type=CallTypes.pass_through.value
        )
    else:
        await UnifiedLLMGuardrails().async_moderation_hook(
            data=data, user_api_key_dict=user_api_key_dict, call_type=CallTypes.pass_through.value
        )

    texts: Final = [call["inputs"]["texts"] for call in guardrail.apply_calls]
    assert [[json.loads(text) for text in call_texts] for call_texts in texts] == [[body]], texts
    assert data["litellm_metadata"]["user_api_key_user_email"] == "someone@example.com", data["litellm_metadata"]


@pytest.mark.asyncio
async def test_moderation_hook_lets_responses_compact_through_without_a_translation() -> None:
    handler: Final = UnifiedLLMGuardrails()
    guardrail: Final = RecordingGuardrail()
    data: Final = {
        "guardrail_to_apply": guardrail,
        "model": "gpt-5.4-mini",
        "input": [{"role": "user", "content": "Remember the number 42."}],
    }

    result: Final = await handler.async_moderation_hook(
        data=data, user_api_key_dict=UserAPIKeyAuth(api_key="test-key"), call_type="acompact_responses"
    )

    assert result is data
    assert guardrail.apply_calls == []


EMAIL: Final = "jane.doe@example.com"
PLACEHOLDER: Final = "<EMAIL_k7f>"
QUOTED_NAME: Final = 'Jane "JD" Doe\nActing\\CFO'
CHAT_KEY: Final = UserAPIKeyAuth(api_key="test-key", request_route="/v1/chat/completions")
MCP_TOOL: Final = {"type": "mcp", "server_label": "crm", "server_url": "litellm_proxy"}


def _pii_guardrail(
    received: SimpleQueue[str], *, returns_token_map: bool = True, **params: object
) -> GenericGuardrailAPI:
    def answer(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        received.put(body["input_type"])
        masked: Final = {
            "action": "GUARDRAIL_INTERVENED",
            "texts": [text.replace(EMAIL, PLACEHOLDER) for text in body["texts"]],
        }
        token_map: Final = {"token_map": {PLACEHOLDER: EMAIL}} if returns_token_map else {}
        return httpx.Response(200, json={**masked, **token_map}, request=request)

    return GenericGuardrailAPI(
        **{
            "api_base": "https://pii.test.guardrail.com",
            "guardrail_name": "pii",
            "event_hook": ["pre_call", "post_call"],
            "default_on": True,
            "supports_token_map": True,
            "async_handler": AsyncHTTPHandler(transport=httpx.MockTransport(answer)),
            **params,
        }
    )


def _request_log() -> Logging:
    return Logging(
        model="gpt-4o",
        messages=[],
        stream=False,
        call_type="acompletion",
        litellm_call_id="call-1",
        function_id="function-1",
        start_time=datetime(2026, 1, 1),
    )


def _chat_request(guardrail: GenericGuardrailAPI, log: Logging, **fields: object) -> dict[str, object]:
    return {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": f"My email is {EMAIL}"}],
        "litellm_logging_obj": log,
        "guardrail_to_apply": guardrail,
        **fields,
    }


def _policy_pipeline(
    mode: Literal["pre_call", "post_call"], on_failure: Literal["allow", "block"] = "block"
) -> dict[str, object]:
    step: Final = PipelineStep(guardrail="pii", on_fail=on_failure, on_error=on_failure)
    pipeline: Final = GuardrailPipeline(mode=mode, steps=[step])
    return {"metadata": {"_guardrail_pipelines": [("policy", pipeline)], "_pipeline_managed_guardrails": {"pii"}}}


async def _through_the_proxy(
    *guardrails: GenericGuardrailAPI,
    log: Logging | None,
    call_type: CallTypesLiteral = "acompletion",
    key: UserAPIKeyAuth | None = None,
    **fields: object,
) -> dict[str, object]:
    data: Final = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": f"My email is {EMAIL}"}],
        "metadata": {},
        **({} if log is None else {"litellm_logging_obj": log}),
        **fields,
    }
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(litellm, "callbacks", list(guardrails))
        sent: Final = await ProxyLogging(user_api_key_cache=UserApiKeyCache()).pre_call_hook(
            user_api_key_dict=key or CHAT_KEY, data=data, call_type=call_type
        )
    assert isinstance(sent, dict)
    return sent


def _restoring_request(values: Mapping[str, str], **fields: object) -> tuple[Logging, dict[str, object]]:
    log: Final = _request_log()
    log.guardrail_token_maps.open_slot("pii")
    log.guardrail_token_maps.keep("pii", values)
    return log, {"model": "gpt-4o", "messages": [], "litellm_logging_obj": log, **fields}


def _delta_chunk(finish_reason: str | None = None, **delta: object) -> ModelResponseStream:
    return ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(**delta), finish_reason=finish_reason)])


def _tool_call_chunk(
    index: int, *, call_id: str | None = None, name: str | None = None, arguments: str = "", choice: int = 0
) -> ModelResponseStream:
    return ModelResponseStream(
        choices=[
            StreamingChoices(
                index=choice,
                delta=Delta(
                    content=None,
                    tool_calls=[
                        {
                            "index": index,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    ],
                ),
            )
        ],
    )


def _streamed_tool_calls(out: Sequence[object]) -> tuple[ChatCompletionDeltaToolCall, ...]:
    choices: Final = itertools.chain.from_iterable(getattr(item, "choices", None) or [] for item in out)
    return tuple(itertools.chain.from_iterable(choice.delta.tool_calls or [] for choice in choices))


def _streamed_tool_call_arguments(out: Sequence[object]) -> str:
    return "".join(tool_call.function.arguments or "" for tool_call in _streamed_tool_calls(out))


def _tool_calls_read_by_id(out: Sequence[object]) -> tuple[tuple[str, object], ...]:
    fragments: Final = _streamed_tool_calls(out)
    ids: Final = tuple(itertools.accumulate((each.id for each in fragments), lambda held, sent: sent or held))
    calls: Final = tuple(
        tuple(each.function for call_id, each in zip(ids, fragments, strict=True) if call_id == wanted)
        for wanted in dict.fromkeys(ids)
    )
    return tuple(
        ("".join(each.name or "" for each in call), json.loads("".join(each.arguments or "" for each in call)))
        for call in calls
    )


def _tool_calls_read_by_the_openai_sdk(out: Sequence[ModelResponseStream]) -> tuple[tuple[str, object], ...]:
    state: Final = ChatCompletionStreamState()
    for item in out:
        state.handle_chunk(ChatCompletionChunk.model_validate({**item.model_dump(), "model": "gpt-4o"}))
    calls: Final = state.get_final_completion().choices[0].message.tool_calls or ()
    return tuple((call.function.name, json.loads(call.function.arguments)) for call in calls)


def _tool_calls_end() -> ModelResponseStream:
    return ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="tool_calls")])


_SPLIT_NAME: Final = (
    _tool_call_chunk(0, call_id="a", name="send_", arguments='{"to": "<EMA'),
    _tool_call_chunk(0, name="email", arguments="IL_k"),
    _tool_call_chunk(0, arguments='7f>"}'),
)
_SPLIT_NAME_ID_REPEATED: Final = (
    _tool_call_chunk(0, call_id="a", name="send_", arguments='{"to": "<EMA'),
    _tool_call_chunk(0, call_id="a", name="email", arguments='IL_k7f>"}'),
)
_SPLIT_NAME_ID_LATE: Final = (
    _tool_call_chunk(0, name="send_", arguments='{"to": "<EMA'),
    _tool_call_chunk(0, call_id="a", name="email", arguments='IL_k7f>"}'),
)
_SPLIT_NAME_NO_ID: Final = (
    _tool_call_chunk(0, name="send_", arguments='{"to": "<EMA'),
    _tool_call_chunk(0, name="email", arguments='IL_k7f>"}'),
)
_NEW_ID_ON_EVERY_CHUNK: Final = (
    _tool_call_chunk(0, call_id="a", name="send_email", arguments='{"to": "<EMA'),
    _tool_call_chunk(0, call_id="b", arguments='IL_k7f>"}'),
)
_REUSED_INDEX: Final = (
    _tool_call_chunk(0, call_id="a", name="send_email", arguments='{"to": "<EMA'),
    _tool_call_chunk(0, arguments='IL_k7f>"}'),
    _tool_call_chunk(0, call_id="b", name="log", arguments='{"note": "<EMAIL_k7f>"}'),
    _tool_call_chunk(1, call_id="c", name="log", arguments='{"note": "sent"}'),
)
_REUSED_INDEX_AND_SPLIT_NAMES: Final = (
    _tool_call_chunk(0, call_id="a", name="send_", arguments='{"to": "<EMA'),
    _tool_call_chunk(0, call_id="a", name="email", arguments='IL_k7f>"}'),
    _tool_call_chunk(0, call_id="b", name="lo", arguments='{"note": "<EMA'),
    _tool_call_chunk(0, call_id="b", name="g", arguments='IL_k7f>"}'),
)


@contextlib.contextmanager
def _debug_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    loggers: Final = (verbose_logger, verbose_proxy_logger)
    with (
        caplog.at_level(logging.DEBUG, logger=verbose_logger.name),
        caplog.at_level(logging.DEBUG, logger=verbose_proxy_logger.name),
    ):
        for logger in loggers:
            logger.addHandler(caplog.handler)
        try:
            yield
        finally:
            for logger in loggers:
                logger.removeHandler(caplog.handler)


async def _served_stream(request: dict[str, object], chunks: list[ModelResponseStream]) -> list[object]:
    async def provider() -> AsyncGenerator[object, None]:
        for chunk in chunks:
            yield chunk

    return [item async for item in UnifiedLLMGuardrails().restored_stream(provider(), request, CHAT_KEY)]


def _reply(content: str) -> ModelResponse:
    return ModelResponse(choices=[Choices(index=0, message=Message(role="assistant", content=content))])


class TestTokenMapReplies:
    @pytest.fixture(autouse=True)
    def _use_the_chat_and_responses_handlers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_translation_mappings(
            monkeypatch,
            {CallTypes.acompletion: OpenAIChatCompletionsHandler, CallTypes.aresponses: OpenAIResponsesHandler},
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("params", "fields"),
        [
            ({}, {}),
            ({"event_hook": "pre_call"}, {}),
            ({}, {"stream": True}),
            ({"streaming_transform_mode": "incremental_diff"}, {"stream": True}),
            ({}, _policy_pipeline("post_call")),
            ({}, {"tools": [{"type": "function", "function": {"name": "lookup_profile", "parameters": {}}}]}),
            ({}, {"tools": [{**MCP_TOOL, "require_approval": "always"}]}),
            ({}, {"n": 2}),
            ({}, {"model": "first-model,second-model", "fastest_response": True}),
        ],
        ids=[
            "plain",
            "pre_call_alone",
            "stream",
            "stream_with_incremental_diff",
            "post_call_policy_pipeline_step",
            "tools",
            "mcp_tool_the_client_approves",
            "two_choices",
            "the_fastest_of_two_models",
        ],
    )
    async def test_a_chat_request_keeps_the_token_map_and_goes_out_masked(
        self, params: dict[str, object], fields: dict[str, object]
    ) -> None:
        guardrail: Final = _pii_guardrail(SimpleQueue(), **params)
        log: Final = _request_log()

        sent: Final = await _through_the_proxy(guardrail, log=log, **fields)

        assert sent["messages"] == [{"role": "user", "content": f"My email is {PLACEHOLDER}"}]
        assert token_maps_of(log).restoring.values == {PLACEHOLDER: EMAIL}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("params", "fields", "call_type", "key"),
        [
            ({}, {"stream": True}, "acompletion", UserAPIKeyAuth(api_key="test-key")),
            ({}, {"functions": [{"name": "lookup_profile", "parameters": {}}]}, "acompletion", CHAT_KEY),
            ({}, {"function_call": "auto"}, "acompletion", CHAT_KEY),
            ({}, {"tools": [{"type": "custom", "custom": {"name": "shell"}}]}, "acompletion", CHAT_KEY),
            ({}, {"tools": [{**MCP_TOOL, "require_approval": "never"}]}, "acompletion", CHAT_KEY),
            ({}, {"model": "first-model,second-model"}, "acompletion", CHAT_KEY),
            ({}, {}, "acompletion", UserAPIKeyAuth(api_key="test-key")),
            ({}, {}, "acompletion", UserAPIKeyAuth(api_key="test-key", request_route="/v1/files")),
            ({"run_in_parallel": True}, {}, "acompletion", CHAT_KEY),
            ({"scan_raw_request": True}, {}, "acompletion", CHAT_KEY),
            ({}, _policy_pipeline("pre_call"), "acompletion", CHAT_KEY),
            ({}, _policy_pipeline("pre_call", on_failure="allow"), "acompletion", CHAT_KEY),
            (
                {},
                {"input": f"My email is {EMAIL}"},
                "aresponses",
                UserAPIKeyAuth(api_key="test-key", request_route="/v1/responses"),
            ),
            ({}, {"input": f"My email is {EMAIL}"}, "aresponses", CHAT_KEY),
        ],
        ids=[
            "stream_on_an_unknown_route",
            "legacy_functions",
            "legacy_function_call",
            "custom_tool",
            "mcp_tool_the_proxy_runs_itself",
            "one_reply_from_each_of_two_models",
            "unknown_route",
            "chat_record_of_an_uploaded_batch_file",
            "run_in_parallel",
            "scan_raw_request",
            "pre_call_policy_pipeline_step",
            "pre_call_policy_pipeline_step_that_allows_failures",
            "responses_api",
            "another_call_made_during_a_chat_request",
        ],
    )
    async def test_a_request_whose_reply_cannot_be_restored_is_refused_before_it_reaches_the_model(
        self, params: dict[str, object], fields: dict[str, object], call_type: CallTypesLiteral, key: UserAPIKeyAuth
    ) -> None:
        guardrail: Final = _pii_guardrail(SimpleQueue(), **params)
        log: Final = _request_log()

        with pytest.raises(GuardrailRaisedException, match="returned a token_map") as refused:
            await _through_the_proxy(guardrail, log=log, call_type=call_type, key=key, **fields)

        assert refused.value.status_code == 400
        assert EMAIL not in str(refused.value)
        assert not token_maps_of(log).restores_reply()

    @pytest.mark.asyncio
    async def test_a_guardrail_that_only_runs_during_the_call_cannot_keep_a_token_map(self) -> None:
        guardrail: Final = _pii_guardrail(SimpleQueue(), event_hook=["during_call", "post_call"])
        log: Final = _request_log()
        _ = await _through_the_proxy(guardrail, log=log)

        with pytest.raises(GuardrailRaisedException, match="returned a token_map"):
            await UnifiedLLMGuardrails().async_moderation_hook(
                data=_chat_request(guardrail, log), user_api_key_dict=CHAT_KEY, call_type="acompletion"
            )

    @pytest.mark.asyncio
    async def test_a_restored_reply_is_a_copy_and_the_provider_reply_keeps_its_placeholders(self) -> None:
        _, request = _restoring_request({PLACEHOLDER: EMAIL}, n=2)
        arguments: Final = json.dumps({"email": PLACEHOLDER})
        from_provider: Final = ModelResponse(
            choices=[
                Choices(
                    index=0,
                    finish_reason="tool_calls",
                    message=Message(
                        role="assistant",
                        content=f"I will write to {PLACEHOLDER}.",
                        tool_calls=[
                            {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": arguments}}
                        ],
                    ),
                ),
                Choices(index=1, finish_reason="stop", message=Message(role="assistant", content=f"{PLACEHOLDER}?")),
            ]
        )

        served: Final = await UnifiedLLMGuardrails().restored_reply(from_provider, request, CHAT_KEY)

        assert isinstance(served, ModelResponse) and served is not from_provider
        assert [choice.message.content for choice in served.choices] == [f"I will write to {EMAIL}.", f"{EMAIL}?"]
        assert json.loads(served.choices[0].message.tool_calls[0].function.arguments) == {"email": EMAIL}
        assert [choice.message.content for choice in from_provider.choices] == [
            f"I will write to {PLACEHOLDER}.",
            f"{PLACEHOLDER}?",
        ]
        assert from_provider.choices[0].message.tool_calls[0].function.arguments == arguments

    @pytest.mark.asyncio
    async def test_the_token_map_is_gone_once_the_reply_is_restored_and_the_request_keeps_no_restored_reply(
        self,
    ) -> None:
        log, request = _restoring_request({PLACEHOLDER: EMAIL})
        before: Final = dict(request)

        served: Final = await UnifiedLLMGuardrails().restored_reply(_reply(f"Hello {PLACEHOLDER}"), request, CHAT_KEY)

        assert isinstance(served, ModelResponse) and served.choices[0].message.content == f"Hello {EMAIL}"
        assert not token_maps_of(log).restores_reply()
        assert request == before

    @pytest.mark.asyncio
    async def test_a_reply_with_nothing_to_restore_is_handed_on_as_it_is(self) -> None:
        _, request = _restoring_request({})
        reply: Final = _reply("Hello")

        assert await UnifiedLLMGuardrails().restored_reply(reply, request, CHAT_KEY) is reply

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
    async def test_debug_logs_of_a_restored_reply_never_show_the_real_value(
        self, stream: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        _, request = _restoring_request({PLACEHOLDER: EMAIL}, stream=stream)
        arguments: Final = json.dumps({"email": PLACEHOLDER})
        call: Final = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": arguments}}
        reply: Final = Message(role="assistant", content=f"Hello {PLACEHOLDER}", tool_calls=[call])

        with _debug_logs(caplog):
            if stream:
                served: Final = await _served_stream(
                    request,
                    [
                        _stream_chunk(f"Hello {PLACEHOLDER}"),
                        _tool_call_chunk(0, call_id="call_1", name="lookup", arguments=arguments),
                        _stream_chunk("", finish_reason="tool_calls"),
                    ],
                )
                assert EMAIL in "".join(map(_delta_text, served)) and EMAIL in _streamed_tool_call_arguments(served)
            else:
                await UnifiedLLMGuardrails().restored_reply(
                    ModelResponse(choices=[Choices(index=0, message=reply)]), request, CHAT_KEY
                )

        logged: Final = "\n".join(record.getMessage() for record in caplog.records)
        assert "Processed output" in logged
        assert EMAIL not in logged

    @pytest.mark.asyncio
    async def test_debug_logs_of_a_refused_stream_that_stops_early_never_show_the_real_value(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        _, request = _restoring_request({PLACEHOLDER: EMAIL}, stream=True)
        refusal: Final = ModelResponseStream(
            choices=[StreamingChoices(index=0, delta=Delta(refusal="I cannot do that"))]
        )

        with _debug_logs(caplog):
            served: Final = await _served_stream(request, [_stream_chunk(f"Hello {PLACEHOLDER}"), refusal])

        logged: Final = "\n".join(record.getMessage() for record in caplog.records)
        assert EMAIL in "".join(map(_delta_text, served))
        assert "Processed output" in logged
        assert EMAIL not in logged

    @pytest.mark.asyncio
    async def test_a_guardrail_that_returns_no_token_map_rewrites_the_provider_reply_itself_as_before(self) -> None:
        received: Final[SimpleQueue[str]] = SimpleQueue()
        guardrail: Final = _pii_guardrail(received, returns_token_map=False)
        log: Final = _request_log()
        unified: Final = UnifiedLLMGuardrails()
        request: Final = await _through_the_proxy(guardrail, log=log)
        from_provider: Final = ModelResponse(
            choices=[Choices(index=0, message=Message(role="assistant", content=f"Hello {EMAIL}"))]
        )

        served: Final = await unified.async_post_call_success_hook(
            data={**request, "guardrail_to_apply": guardrail}, user_api_key_dict=CHAT_KEY, response=from_provider
        )

        assert served is from_provider
        assert from_provider.choices[0].message.content == f"Hello {PLACEHOLDER}"
        assert received.qsize() == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("size", [1, 2, 3, 7])
    async def test_streamed_text_is_restored_and_a_placeholder_cut_between_chunks_never_reaches_the_client(
        self, size: int
    ) -> None:
        _, request = _restoring_request({PLACEHOLDER: EMAIL}, stream=True)
        text: Final = f"Your email is {PLACEHOLDER}. I will write to {PLACEHOLDER} today, and to nobody else. Bye"
        chunks: Final = [
            *(_stream_chunk(text[start : start + size]) for start in range(0, len(text), size)),
            _stream_chunk("", finish_reason="stop"),
        ]

        out: Final = await _served_stream(request, chunks)

        sent: Final = tuple(itertools.accumulate(_delta_text(item) for item in out))
        assert sent[-1] == text.replace(PLACEHOLDER, EMAIL)
        assert len(sent) > 2 and not any("<" in so_far for so_far in sent)
        assert "".join(_delta_text(chunk) for chunk in chunks) == text
        assert out[-1].choices[0].finish_reason == "stop"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("answers_with", ["text", "a_tool_call"])
    async def test_what_a_stream_carries_besides_text_and_tool_calls_leaves_as_the_provider_sent_it(
        self, answers_with: str
    ) -> None:
        _, request = _restoring_request({PLACEHOLDER: EMAIL}, stream=True)
        thinking: Final = {"type": "thinking", "thinking": f"They are {PLACEHOLDER}", "signature": "signed"}
        annotation: Final = {"type": "url_citation", "url_citation": {"url": "https://crm.example", "title": "CRM"}}
        call: Final = {"index": 0, "id": "a", "type": "function"}
        first, second, third = (
            ({"content": "Hi <EMAIL"}, {"content": "_k7f>"}, {"content": "!"})
            if answers_with == "text"
            else (
                {"tool_calls": [{**call, "function": {"name": "send_email", "arguments": '{"to": "<EMAIL'}}]},
                {"tool_calls": [{"index": 0, "function": {"arguments": '_k7f>"'}}]},
                {"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]},
            )
        )
        filtered: Final = {"hate": {"filtered": False, "severity": "safe"}}
        usage: Final = Usage(prompt_tokens=5, completion_tokens=3, total_tokens=8)
        details: Final = {"system_fingerprint": "fp_1", "service_tier": "default"}

        out: Final = await _served_stream(
            request,
            [
                _delta_chunk(role="assistant", content="").model_copy(update={"prompt_token_ids": [1, 2], **details}),
                _delta_chunk(reasoning_content=f"They are {PLACEHOLDER}"),
                _delta_chunk(thinking_blocks=[thinking]),
                _delta_chunk(**first, reasoning_content=", so write"),
                _delta_chunk(reasoning_content=" to them"),
                _delta_chunk(**second, annotations=[annotation]),
                _delta_chunk(**third).model_copy(update={"citations": ["https://crm.example"]}),
                ModelResponseStream(
                    choices=[
                        StreamingChoices(
                            index=0,
                            delta=Delta(),
                            finish_reason="stop",
                            logprobs={"content": [{"token": "!", "logprob": -0.1}]},
                            content_filter_results=filtered,
                        )
                    ]
                ),
                ModelResponseStream(choices=[], usage=usage).model_copy(update={"metrics": {"ttft": 1}}),
            ],
        )

        choices: Final = tuple(itertools.chain.from_iterable(item.choices for item in out))
        deltas: Final = tuple(choice.delta for choice in choices)
        reasoning: Final = "".join(getattr(delta, "reasoning_content", None) or "" for delta in deltas)
        assert reasoning == f"They are {PLACEHOLDER}, so write to them"
        assert [blocks for delta in deltas if (blocks := getattr(delta, "thinking_blocks", None))] == [[thinking]]
        assert [delta.role for delta in deltas if delta.role] == ["assistant"] and deltas[0].role
        assert [getattr(delta, "annotations", None) for delta in deltas].count([annotation]) == 1
        citing: Final = tuple(item for item in out if item.get("citations"))
        assert [item.get("citations") for item in citing] == [["https://crm.example"]]
        assert not is_injected_stream_usage_artifact(citing[0])
        assert [choice.get("content_filter_results") for choice in choices].count(filtered) == 1
        assert "".join(map(_delta_text, out)) == (f"Hi {EMAIL}!" if answers_with == "text" else "")
        assert _streamed_tool_call_arguments(out) == ("" if answers_with == "text" else f'{{"to": "{EMAIL}"}}')
        assert [choice.finish_reason for choice in choices if choice.finish_reason] == ["stop"]
        assert [item for item in out if item.get("usage")] == [out[-1]]
        assert [item.get("prompt_token_ids") for item in out].count([1, 2]) == 1
        assert not any(choice.logprobs for choice in choices)
        assert [{name: item.get(name) for name in details} for item in out] == [details] * len(out)

    @pytest.mark.asyncio
    async def test_a_streamed_search_claude_runs_itself_reaches_the_client_once_with_the_real_value(self) -> None:
        _, request = _restoring_request({PLACEHOLDER: EMAIL}, stream=True)

        def search(query: str) -> dict[str, object]:
            function: Final = {"name": "web_search", "arguments": json.dumps({"query": query})}
            return {"server_tool_calls": [{"id": "srvtoolu_1", "type": "function", "function": function}]}

        out: Final = await _served_stream(
            request,
            [
                _delta_chunk(role="assistant", content=""),
                _delta_chunk(reasoning_content="I will search"),
                _delta_chunk(provider_specific_fields={**search(PLACEHOLDER), "container": {"id": "c_1"}}),
                _delta_chunk(content="Done"),
                _delta_chunk("stop"),
            ],
        )

        sent: Final = tuple(getattr(item.choices[0].delta, "provider_specific_fields", None) for item in out)
        assert [fields for fields in sent if fields is not None] == [{"container": {"id": "c_1"}}, search(EMAIL)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("answer", "served_by"),
        [
            pytest.param(
                tuple(_stream_chunk(piece) for piece in ("Hi ", "<EMAIL", "_k7f>", ", how", " are")),
                ["deployment-4", "deployment-5"],
                id="text",
            ),
            pytest.param(
                (
                    _tool_call_chunk(0, call_id="a", name="send_email", arguments='{"to": "<EMA'),
                    _tool_call_chunk(0, arguments='IL_k7f>"}'),
                ),
                ["deployment-0", "deployment-1", "deployment-2"],
                id="tool_call",
            ),
        ],
    )
    async def test_a_restored_chunk_names_the_deployment_of_the_provider_chunk_it_replaces(
        self, answer: tuple[ModelResponseStream, ...], served_by: list[str]
    ) -> None:
        _, request = _restoring_request({PLACEHOLDER: EMAIL}, stream=True)
        chunks: Final = [chunk.model_copy(deep=True) for chunk in (*answer, _stream_chunk("", finish_reason="stop"))]
        for number, chunk in enumerate(chunks):
            set_hidden_params(chunk, {"model_id": f"deployment-{number}"})

        out: Final = await _served_stream(request, chunks)

        assert [(get_hidden_params(item) or {}).get("model_id") for item in out] == served_by

    @pytest.mark.asyncio
    async def test_a_reply_that_streams_although_the_request_did_not_ask_for_it_is_still_restored(self) -> None:
        guardrail: Final = _pii_guardrail(SimpleQueue(), streaming_transform_mode="block_only")
        request: Final = await _through_the_proxy(guardrail, log=_request_log())

        out: Final = await _served_stream(
            request,
            [_stream_chunk("Your email is <EMAIL"), _stream_chunk("_k7f>"), _stream_chunk("", finish_reason="stop")],
        )

        assert "".join(_delta_text(item) for item in out) == f"Your email is {EMAIL}"

    @pytest.mark.asyncio
    async def test_a_stream_that_ends_on_a_placeholder_another_one_starts_with_restores_the_shorter_one(self) -> None:
        _, request = _restoring_request({"PERSON_1": "Ann", "PERSON_10": "Bob"}, stream=True)

        out: Final = await _served_stream(
            request,
            [_stream_chunk("PERSON_10 asked PERSON_"), _stream_chunk("1"), _stream_chunk("", finish_reason="stop")],
        )

        assert "".join(_delta_text(item) for item in out) == "Bob asked Ann"

    @pytest.mark.asyncio
    async def test_each_streamed_choice_is_restored_on_its_own(self) -> None:
        _, request = _restoring_request({PLACEHOLDER: EMAIL}, stream=True, n=2)

        out: Final = await _served_stream(
            request,
            [
                _delta_chunk(role="assistant", reasoning_content="The first one"),
                ModelResponseStream(choices=[StreamingChoices(index=1, delta=Delta(reasoning_content="The second"))]),
                _delta_chunk(reasoning_content=" thinks again"),
                _stream_chunk(f"first {PLACEHOLDER}", index=0),
                _stream_chunk(f"second {PLACEHOLDER}", index=1),
                _stream_chunk("", finish_reason="stop", index=0),
                _stream_chunk("", finish_reason="stop", index=1),
            ],
        )

        choices: Final = tuple(itertools.chain.from_iterable(item.choices for item in out))
        texts: Final = {
            index: "".join(choice.delta.content or "" for choice in choices if choice.index == index)
            for index in (0, 1)
        }
        assert texts == {0: f"first {EMAIL}", 1: f"second {EMAIL}"}
        assert [choice.index for choice in choices if choice.delta.role] == [0, 1]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("response_format", "served_value"),
        [
            ({"type": "json_schema", "json_schema": {"name": "customer"}}, json.dumps(QUOTED_NAME)[1:-1]),
            ({"type": "text"}, QUOTED_NAME),
            ({"type": ["json_object"]}, QUOTED_NAME),
            ("json", QUOTED_NAME),
        ],
        ids=["json_schema", "text", "type_is_a_list", "not_an_object"],
    )
    async def test_a_value_is_escaped_only_when_the_request_asked_for_a_json_reply(
        self, response_format: object, served_value: str
    ) -> None:
        _, request = _restoring_request({PLACEHOLDER: QUOTED_NAME}, response_format=response_format)

        served: Final = await UnifiedLLMGuardrails().restored_reply(_reply(f'"{PLACEHOLDER}"'), request, CHAT_KEY)

        assert isinstance(served, ModelResponse)
        assert served.choices[0].message.content == f'"{served_value}"'

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model_params", "served_value"),
        [
            ({"response_format": {"type": "json_object"}}, json.dumps(QUOTED_NAME)[1:-1]),
            ({"text": {"format": {"type": "json_object"}}}, json.dumps(QUOTED_NAME)[1:-1]),
            ({"response_format": {"type": "text"}}, QUOTED_NAME),
            ({"temperature": 0}, QUOTED_NAME),
        ],
        ids=["json_object", "json_object_through_the_responses_api", "text", "no_response_format"],
    )
    async def test_a_value_is_escaped_only_when_the_model_that_answered_is_set_to_reply_in_json(
        self, model_params: dict[str, object], served_value: str
    ) -> None:
        log, request = _restoring_request({PLACEHOLDER: QUOTED_NAME}, stream=True)
        failed_attempt: Final = {"response_format": {"type": "json_object"}}
        log.update_environment_variables(litellm_params={}, optional_params=failed_attempt)
        log.update_environment_variables(litellm_params={}, optional_params=model_params)

        out: Final = await _served_stream(
            request, [_stream_chunk(f'"{PLACEHOLDER}"'), _stream_chunk("", finish_reason="stop")]
        )

        assert "".join(_delta_text(item) for item in out) == f'"{served_value}"'

    @pytest.mark.asyncio
    async def test_a_complete_json_reply_is_restored_when_its_escaped_placeholder_was_masked_twice(self) -> None:
        log, request = _restoring_request({"\u27e8NAME_1\u27e9": QUOTED_NAME}, response_format={"type": "json_object"})
        log.guardrail_token_maps.open_slot("ids")
        log.guardrail_token_maps.keep("ids", {"[ID_1]": "1\u27e9"})
        written: Final = json.dumps({"name": "\u27e8NAME_[ID_1]", "body": json.dumps(["\u27e8NAME_[ID_1]"])})

        served: Final = await UnifiedLLMGuardrails().restored_reply(_reply(written), request, CHAT_KEY)

        assert isinstance(served, ModelResponse)
        restored: Final = json.loads(served.choices[0].message.content or "")
        assert (restored["name"], json.loads(restored["body"])) == (QUOTED_NAME, [QUOTED_NAME])

    @pytest.mark.asyncio
    async def test_a_quote_in_a_reply_that_is_not_json_does_not_hide_a_placeholder_with_quotes(self) -> None:
        _, request = _restoring_request({'<PERSON id="1">': "Bob"}, response_format={"type": "json_object"})
        written: Final = 'The screen is 12" wide. ' + json.dumps({"to": '<PERSON id="1">'})

        served: Final = await UnifiedLLMGuardrails().restored_reply(_reply(written), request, CHAT_KEY)

        assert isinstance(served, ModelResponse)
        assert served.choices[0].message.content == 'The screen is 12" wide. {"to": "Bob"}'

    @pytest.mark.asyncio
    async def test_a_streamed_json_reply_stays_valid_json_once_restored(self) -> None:
        _, request = _restoring_request(
            {PLACEHOLDER: QUOTED_NAME}, stream=True, response_format={"type": "json_object"}
        )

        out: Final = await _served_stream(
            request,
            [_stream_chunk('{"name": "<EMAIL'), _stream_chunk('_k7f>"}'), _stream_chunk("", finish_reason="stop")],
        )

        assert json.loads("".join(_delta_text(item) for item in out)) == {"name": QUOTED_NAME}

    @pytest.mark.asyncio
    async def test_a_json_reply_streamed_character_by_character_sends_no_piece_of_a_placeholder(self) -> None:
        _, request = _restoring_request(
            {PLACEHOLDER: QUOTED_NAME}, stream=True, response_format={"type": "json_object"}
        )
        written: Final = json.dumps({"name": PLACEHOLDER, "note": "a \\ b", "again": PLACEHOLDER})

        out: Final = await _served_stream(
            request, [*map(_stream_chunk, written), _stream_chunk("", finish_reason="stop")]
        )

        restored: Final = json.loads("".join(_delta_text(item) for item in out))
        assert restored == {"name": QUOTED_NAME, "note": "a \\ b", "again": QUOTED_NAME}

    @pytest.mark.asyncio
    async def test_streamed_tool_call_arguments_are_held_and_leave_restored_as_valid_json(self) -> None:
        _, request = _restoring_request({PLACEHOLDER: QUOTED_NAME}, stream=True)
        chunks: Final = [
            _stream_chunk("Looking that up."),
            _tool_call_chunk(0, call_id="call_1", name="lookup_profile"),
            _tool_call_chunk(0, arguments='{"name": "<EMA'),
            _tool_call_chunk(0, arguments='IL_k7f>"}'),
            ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="tool_calls")]),
        ]

        out: Final = await _served_stream(request, chunks)

        choices: Final = tuple(itertools.chain.from_iterable(item.choices for item in out))
        calls: Final = tuple(itertools.chain.from_iterable(choice.delta.tool_calls or [] for choice in choices))
        assert json.loads(_streamed_tool_call_arguments(out)) == {"name": QUOTED_NAME}
        assert (calls[0].id, calls[0].function.name) == ("call_1", "lookup_profile")
        assert "".join(_delta_text(item) for item in out) == "Looking that up."
        assert [choice.finish_reason for choice in choices if choice.finish_reason] == ["tool_calls"]
        assert _streamed_tool_call_arguments(chunks) == '{"name": "<EMAIL_k7f>"}'

    @pytest.mark.asyncio
    async def test_a_streamed_http_call_whose_body_is_json_text_carries_a_body_that_reads_back_unchanged(self) -> None:
        _, request = _restoring_request({PLACEHOLDER: QUOTED_NAME}, stream=True)
        arguments: Final = json.dumps({"url": "/users", "body": json.dumps({"name": PLACEHOLDER})})

        out: Final = await _served_stream(
            request,
            [
                _tool_call_chunk(0, call_id="call_1", name="http_post", arguments=arguments[:30]),
                _tool_call_chunk(0, arguments=arguments[30:]),
                ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="tool_calls")]),
            ],
        )

        served: Final = json.loads(_streamed_tool_call_arguments(out))
        assert (served["url"], json.loads(served["body"])) == ("/users", {"name": QUOTED_NAME})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("missing", [None, ""])
    async def test_a_streamed_tool_call_the_provider_sent_without_an_id_is_restored_and_still_has_none(
        self, missing: str | None
    ) -> None:
        _, request = _restoring_request({PLACEHOLDER: EMAIL}, stream=True)

        out: Final = await _served_stream(
            request,
            [
                _tool_call_chunk(0, call_id=missing, name="look", arguments='["<EMA'),
                _tool_call_chunk(0, call_id=missing, arguments='IL_k7f>"]'),
                _tool_call_chunk(1, call_id="call_2", name="look", arguments='["<EMAIL_k7f>"]'),
                ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="tool_calls")]),
            ],
        )

        choices: Final = itertools.chain.from_iterable(item.choices for item in out)
        calls: Final = tuple(itertools.chain.from_iterable(choice.delta.tool_calls or [] for choice in choices))
        assert [call.function.arguments for call in calls] == [f'["{EMAIL}"]', "", f'["{EMAIL}"]']
        assert [call.id for call in calls] == [missing, missing, "call_2"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "chunks",
        [
            pytest.param(_SPLIT_NAME, id="split_name"),
            pytest.param(_SPLIT_NAME_ID_REPEATED, id="split_name_id_repeated"),
            pytest.param(_SPLIT_NAME_ID_LATE, id="split_name_id_late"),
            pytest.param(_SPLIT_NAME_NO_ID, id="split_name_no_id"),
            pytest.param(_NEW_ID_ON_EVERY_CHUNK, id="new_id_on_every_chunk"),
        ],
    )
    async def test_the_openai_sdk_reads_a_restored_streamed_tool_call_under_its_own_name(
        self, chunks: tuple[ModelResponseStream, ...]
    ) -> None:
        _, request = _restoring_request({PLACEHOLDER: QUOTED_NAME}, stream=True)

        out: Final = await _served_stream(request, [*chunks, _tool_calls_end()])

        assert _tool_calls_read_by_the_openai_sdk(out) == (("send_email", {"to": QUOTED_NAME}),)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("chunks", "expected"),
        [
            pytest.param(
                _REUSED_INDEX,
                (("send_email", {"to": EMAIL}), ("log", {"note": EMAIL}), ("log", {"note": "sent"})),
                id="reused_index",
            ),
            pytest.param(
                _REUSED_INDEX_AND_SPLIT_NAMES,
                (("send_email", {"to": EMAIL}), ("log", {"note": EMAIL})),
                id="reused_index_and_split_names",
            ),
        ],
    )
    async def test_streamed_tool_calls_that_share_an_index_keep_their_own_names_and_arguments(
        self, chunks: tuple[ModelResponseStream, ...], expected: tuple[tuple[str, object], ...]
    ) -> None:
        _, request = _restoring_request({PLACEHOLDER: EMAIL}, stream=True)

        out: Final = await _served_stream(request, [*chunks, _tool_calls_end()])

        assert _tool_calls_read_by_id(out) == expected
        assert [(each.index, each.id, each.function.name) for each in _streamed_tool_calls(out)] == [
            (each.index, each.id, each.function.name) for each in _streamed_tool_calls(chunks)
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "chunks",
        [
            pytest.param(_SPLIT_NAME, id="split_name"),
            pytest.param(_SPLIT_NAME_NO_ID, id="split_name_no_id"),
            pytest.param(_REUSED_INDEX, id="reused_index"),
            pytest.param(_REUSED_INDEX_AND_SPLIT_NAMES, id="reused_index_and_split_names"),
        ],
    )
    async def test_streamed_tool_calls_with_nothing_to_restore_reach_the_client_as_the_provider_sent_them(
        self, chunks: tuple[ModelResponseStream, ...]
    ) -> None:
        _, request = _restoring_request({"<EMAIL_other>": EMAIL}, stream=True)

        out: Final = await _served_stream(request, [*chunks, _tool_calls_end()])

        assert [each.model_dump() for each in _streamed_tool_calls(out)] == [
            each.model_dump() for each in _streamed_tool_calls(chunks)
        ]

    @pytest.mark.asyncio
    async def test_every_streamed_tool_call_of_every_choice_is_restored_with_its_own_arguments(self) -> None:
        _, request = _restoring_request({"<A>": "Ann", "<B>": "Bob", "<C>": "Cy"}, stream=True, n=2)

        out: Final = await _served_stream(
            request,
            [
                _tool_call_chunk(0, call_id="a", name="look", arguments='["<A>"]', choice=0),
                _tool_call_chunk(0, call_id="c", name="look", arguments='["<C', choice=1),
                _tool_call_chunk(1, call_id="b", name="look", arguments='["<B>"]', choice=0),
                _tool_call_chunk(0, arguments='>"]', choice=1),
                ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="tool_calls")]),
                ModelResponseStream(choices=[StreamingChoices(index=1, delta=Delta(), finish_reason="tool_calls")]),
            ],
        )

        choices: Final = itertools.chain.from_iterable(item.choices for item in out)
        fragments: Final = tuple(
            itertools.chain.from_iterable(
                ((choice.index, tool_call) for tool_call in choice.delta.tool_calls or []) for choice in choices
            )
        )
        calls: Final = {
            (choice, tool_call.index): "".join(
                other.function.arguments or ""
                for other_choice, other in fragments
                if (other_choice, other.index) == (choice, tool_call.index)
            )
            for choice, tool_call in fragments
        }
        assert calls == {(0, 0): '["Ann"]', (0, 1): '["Bob"]', (1, 0): '["Cy"]'}

    @pytest.mark.asyncio
    async def test_a_guardrail_that_rewrites_a_stream_itself_lets_no_reasoning_through_unchecked(self) -> None:
        guardrail: Final = _pii_guardrail(
            SimpleQueue(), returns_token_map=False, streaming_transform_mode="incremental_diff"
        )

        async def provider() -> AsyncGenerator[ModelResponseStream, None]:
            yield _delta_chunk(role="assistant", reasoning_content=f"They are {EMAIL}")
            yield _stream_chunk(f"Hi {EMAIL}")
            yield _stream_chunk("", finish_reason="stop")

        stream: Final = UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
            user_api_key_dict=CHAT_KEY,
            response=provider(),
            request_data=_chat_request(guardrail, _request_log(), stream=True),
        )
        out: Final = [item async for item in stream]

        assert "".join(map(_delta_text, out)) == f"Hi {PLACEHOLDER}"
        assert not any(EMAIL in item.model_dump_json() for item in out)

    @pytest.mark.asyncio
    async def test_a_guardrail_without_a_token_map_still_passes_streamed_tool_calls_through_as_they_arrive(
        self,
    ) -> None:
        guardrail: Final = _pii_guardrail(
            SimpleQueue(),
            returns_token_map=False,
            streaming_transform_mode="incremental_diff",
            streaming_sampling_rate=1,
        )
        log: Final = _request_log()
        log.guardrail_token_maps.open_slot("pii")
        first_fragment: Final = _tool_call_chunk(0, call_id="call_1", name="lookup_profile", arguments="{}")
        seen_before_the_stream_ends: Final[list[bool]] = []  # mutable-ok: filled as the stream is consumed

        async def provider() -> AsyncGenerator[ModelResponseStream, None]:
            yield first_fragment
            seen_before_the_stream_ends.append(True)
            yield ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="tool_calls")])

        stream: Final = UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
            user_api_key_dict=CHAT_KEY, response=provider(), request_data=_chat_request(guardrail, log, stream=True)
        )
        first: Final = await stream.__anext__()
        released_early: Final = not seen_before_the_stream_ends
        await stream.aclose()

        assert _streamed_tool_call_arguments([first]) == "{}"
        assert released_early

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "block_frames",
        [
            ('data: {"error": {"message": "blocked"}}\n\n',),
            (b'data: {"choices": [{"delta": {"content": "blocked"}}]}\n\n', b'data: {"choices": []}\n\n'),
        ],
        ids=["error_text", "encoded_block_message"],
    )
    async def test_what_another_guardrail_ends_a_blocked_stream_with_reaches_the_client(
        self, block_frames: tuple[str | bytes, ...]
    ) -> None:
        _, request = _restoring_request({PLACEHOLDER: EMAIL}, stream=True)

        async def guarded() -> AsyncGenerator[object, None]:
            yield _stream_chunk(f"Writing to {PLACEHOLDER}")
            yield _tool_call_chunk(0, call_id="call_1", name="lookup_profile", arguments="{}")
            for frame in block_frames:
                yield frame
            yield _stream_chunk("never served", finish_reason="stop")

        served: Final = [item async for item in UnifiedLLMGuardrails().restored_stream(guarded(), request, CHAT_KEY)]

        assert tuple(served[-len(block_frames) :]) == block_frames
        assert "never served" not in str(served)
        assert not _streamed_tool_call_arguments(served[: -len(block_frames)])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raises", [True, False], ids=["the_model_fails", "another_guardrail_blocks"])
    async def test_a_stream_that_is_cut_short_still_serves_the_text_that_came_before(self, raises: bool) -> None:
        log, request = _restoring_request({PLACEHOLDER: EMAIL}, stream=True)
        proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
        served: Final[list[object]] = []  # mutable-ok: what the client had read when the stream failed

        async def cut_short() -> AsyncGenerator[object, None]:
            for text in ("one ", "two ", "three ", "four ", "five ", "six ", PLACEHOLDER):
                yield _stream_chunk(text)
            yield _tool_call_chunk(0, call_id="call_1", name="lookup_profile", arguments="{}")
            yield _stream_chunk(" seven")
            yield ModelResponseStream(choices=[StreamingChoices(index=1, delta=Delta(refusal="I cannot"))])
            if raises:
                raise ConnectionError("the model went away")
            yield "data: blocked\n\n"
            await proxy_logging.post_call_failure_hook(
                request_data=request, original_exception=ValueError("blocked"), user_api_key_dict=CHAT_KEY
            )

        async def read() -> None:
            async for item in UnifiedLLMGuardrails().restored_stream(cut_short(), request, CHAT_KEY):
                served.append(item)

        if raises:
            with pytest.raises(ConnectionError, match="the model went away"):
                await read()
        else:
            await read()
            assert served.pop() == "data: blocked\n\n"

        deltas: Final = [choice.delta for item in served for choice in item.choices]
        assert "".join(delta.content or "" for delta in deltas) == f"one two three four five six {EMAIL} seven"
        assert "".join(getattr(delta, "refusal", None) or "" for delta in deltas) == "I cannot"
        assert not _streamed_tool_call_arguments(served)
        assert not token_maps_of(log).restores_reply()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "mode",
        [None, "streaming_buffer_until_moderated", "streaming_end_of_stream_only", "streaming_scan_in_background"],
    )
    async def test_a_stream_a_block_only_guardrail_checks_is_restored_without_repeating_text_in_every_streaming_mode(
        self, mode: str | None
    ) -> None:
        checker: Final = _ScanCountingGuardrail()
        if mode is not None:
            setattr(checker, mode, True)
        _, request = _restoring_request({PLACEHOLDER: EMAIL}, stream=True)
        words: Final = [f"word{number} " for number in range(12)]

        async def provider() -> AsyncGenerator[ModelResponseStream, None]:
            for text in (*words, PLACEHOLDER):
                yield _stream_chunk(text)
            yield _stream_chunk("", finish_reason="stop")

        checked: Final = UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
            user_api_key_dict=CHAT_KEY,
            response=provider(),
            request_data={"guardrail_to_apply": checker, "model": "gpt-4"},
        )
        served: Final = [item async for item in UnifiedLLMGuardrails().restored_stream(checked, request, CHAT_KEY)]

        assert "".join(map(_delta_text, served)) == "".join(words) + EMAIL
        assert checker.scans and EMAIL not in str(checker.scans)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("read_to_the_end", [True, False], ids=["stream_ends", "client_disconnects"])
    async def test_the_token_map_is_gone_and_the_provider_stream_closed_when_the_stream_is_over(
        self, read_to_the_end: bool
    ) -> None:
        log, request = _restoring_request({PLACEHOLDER: EMAIL}, stream=True)
        before: Final = dict(request)
        closed: Final = asyncio.Event()

        async def provider() -> AsyncGenerator[ModelResponseStream, None]:
            try:
                for text in ("Hello ", PLACEHOLDER, ", ", "how ", "are ", "you"):
                    yield _stream_chunk(text)
                yield _stream_chunk("", finish_reason="stop")
            finally:
                closed.set()

        stream: Final = UnifiedLLMGuardrails().restored_stream(provider(), request, CHAT_KEY)
        first: Final = await stream.__anext__()
        kept_while_streaming: Final = token_maps_of(log).restores_reply()
        if read_to_the_end:
            _ = [item async for item in stream]
        await stream.aclose()

        assert EMAIL in _delta_text(first)
        assert kept_while_streaming and not token_maps_of(log).restores_reply()
        assert closed.is_set()
        assert request == before
