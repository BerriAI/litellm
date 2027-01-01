"""
Unit tests for Anthropic Messages Guardrail Translation Handler

Tests the handler's ability to process streaming output for Anthropic Messages API
with guardrail transformations, specifically testing edge cases with empty choices.
"""

import asyncio
import itertools
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from copy import deepcopy
from typing import Any, Literal, Optional, Final, cast
from unittest.mock import MagicMock, patch

import pytest


import litellm
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import CustomGuardrail, log_guardrail_information
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.guardrail_translation.base_translation import StreamingScanKey
from litellm.llms.anthropic.chat.guardrail_translation.handler import (
    AnthropicMessagesHandler,
)
from litellm.llms.anthropic.messages.adapters.transformation import truncate_tool_name
from litellm.llms.anthropic.messages.native.fake_stream_iterator import FakeAnthropicMessagesStreamIterator
from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.types.guardrails import BlockedWord, ContentFilterAction, GuardrailEventHooks
from litellm.types.llms.anthropic import (
    AnthropicResponseContentBlockRedactedThinking,
    AnthropicResponseContentBlockText,
    AnthropicResponseContentBlockThinking,
    AnthropicResponseContentBlockToolUse,
)
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import ChatCompletionToolParam
from litellm.types.utils import ChatCompletionMessageToolCall, GenericGuardrailAPIInputs

CLAUDE_CODE_BILLING_HEADER: Final = "x-anthropic-billing-header: cc_version=2.1.299.e4f; cc_entrypoint=cli; cch=7c1d2;"
CLAUDE_CODE_SUBAGENT_BILLING_HEADER: Final = f"{CLAUDE_CODE_BILLING_HEADER} cc_is_subagent=true;"
CLAUDE_CODE_GATEWAY_BILLING_HEADER: Final = f"{CLAUDE_CODE_BILLING_HEADER} cc_gateway=1;"
CLAUDE_CODE_SDK_BILLING_HEADER: Final = CLAUDE_CODE_BILLING_HEADER.replace("cc_entrypoint=cli", "cc_entrypoint=sdk-ts")
CLAUDE_CODE_DESKTOP_3P_BILLING_HEADER: Final = CLAUDE_CODE_BILLING_HEADER.replace(
    "cc_entrypoint=cli", "cc_entrypoint=claude-desktop-3p"
)
CALLER_WORD: Final = "project-falcon"
CLAUDE_CODE_WORKLOAD_BILLING_HEADER: Final = f"{CLAUDE_CODE_BILLING_HEADER} cc_workload={CALLER_WORD};"
CLAUDE_CODE_CUSTOM_ENTRYPOINT_BILLING_HEADER: Final = CLAUDE_CODE_BILLING_HEADER.replace(
    "cc_entrypoint=cli", f"cc_entrypoint={CALLER_WORD}"
)
CLAUDE_CODE_PREV_REQ_BILLING_HEADER: Final = f"{CLAUDE_CODE_BILLING_HEADER} cc_prev_req=req_{CALLER_WORD};"
CLAUDE_CODE_PROJECT_BILLING_HEADER: Final = (
    f"{CLAUDE_CODE_BILLING_HEADER} cc_project=claude_proj_01SECRETTKN2345678abcdef; cc_project_src=user;"
)
HEADER_SHAPED_CLIENT_TEXT: Final = "x-anthropic-billing-header: cc_version=2.1.299.e4f; cc_entrypoint=cli; note=POISON;"
CLAUDE_CODE_FIRST_PARTY_BILLING_HEADER: Final = (
    f"{CLAUDE_CODE_BILLING_HEADER} cc_prompt_id=3f2b8c1e-9a4d-4e7f-b6c5-1d2e3f4a5b6c; "
    "cc_turn_origin=task_notification; cc_prompt_index=2; cc_turn_index=3;"
)
# Claude Code 2.1.357 adds the previous prompt's counters on a continued prompt and a token count on the /compact
# sidecar request, each a plain integer (captured from its requests 2026-12-23)
CLAUDE_CODE_CONTINUED_PROMPT_BILLING_HEADER: Final = (
    f"{CLAUDE_CODE_BILLING_HEADER} cc_prev_req=req_011CiJx9scVz5Ywi3PfDjAJK; "
    "cc_prompt_id=ade09f80-5aa6-4bb5-a3be-a5b6ad057520; cc_turn_origin=human; cc_prompt_index=9999999; "
    "cc_turn_index=10000000; cc_prev_msg=msg_011CiJx9snR7QsJNuqVUA1xn; cc_prev_prompt_index=9999998; "
    "cc_prev_turn_index=9999999; cc_exact_input=true;"
)
CLAUDE_CODE_COMPACT_SIDECAR_BILLING_HEADER: Final = (
    f"{CLAUDE_CODE_BILLING_HEADER} cc_prev_req=req_011CiJx9scVz5Ywi3PfDjAJK; cc_exact_input=true; "
    "cc_sidecar=reactive-compact; cc_expect_cached=26479;"
)
CLAUDE_CODE_COUNTER_FIELDS: Final = (
    "cc_prompt_index",
    "cc_turn_index",
    "cc_prev_prompt_index",
    "cc_prev_turn_index",
    "cc_expect_cached",
)
MESSAGE_IDS_OFF_CLAUDE_CODES_SHAPE: Final = (
    "msg_1CiJx9snR7QsJNuqVUA1xnAB",
    "msg_011CiJx9snR7QsJNuqVUA",
    "msg_011CiJx9snR7QsJNuqVUA1xnABC",
)
HEADER_SHAPED_CLIENT_PROSE: Final = "x-anthropic-billing-header: cc_version=The deploy key is POISON; cc_entrypoint=cli;"
HEADER_SHAPED_UNKNOWN_CC_FIELD: Final = f"{CLAUDE_CODE_BILLING_HEADER} cc_note=the key is POISON;"
CLAUDE_CODE_UNKNOWN_FIELD_BILLING_HEADER: Final = f"{CLAUDE_CODE_BILLING_HEADER} cc_team={CALLER_WORD};"
CREDENTIAL_SHAPED_WORDS: Final = (
    "-".join(("sk", "ant", "api03", "Zx8Qm4Lt7Wv2Rk9Pd3Nc")),
    "_".join(("ghp", "Zx8Qm4Lt7Wv2Rk9Pd3NcZx8Qm4Lt7Wv2Rk9P")),
    "AKIA" + "ZX8QM4LT7WV2RK9P",
)
HEADER_SHAPED_KNOWN_FIELD_WRONG_VALUE: Final = f"{CLAUDE_CODE_BILLING_HEADER} cc_is_subagent=POISON;"


class MockPassThroughGuardrail(CustomGuardrail):
    """Mock guardrail that passes through without blocking - for testing streaming fallback behavior"""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        """Simply return inputs unchanged"""
        return inputs


class MockDynamicGuardrail(CustomGuardrail):
    """Mock guardrail that records dynamic params from request metadata."""

    def __init__(self, guardrail_name: str):
        super().__init__(guardrail_name=guardrail_name)
        self.dynamic_params: Optional[dict] = None

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        self.dynamic_params = self.get_guardrail_dynamic_request_body_params(request_data)
        return inputs


class MockRecordingGuardrail(CustomGuardrail):
    """Mock guardrail that records the request_data it was handed."""

    def __init__(self, guardrail_name: str):
        super().__init__(guardrail_name=guardrail_name)
        self.request_data: Optional[dict] = None

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        self.request_data = request_data
        return inputs


class MockMaskingGuardrail(CustomGuardrail):
    """Capture request inputs and mask one known prohibited value."""

    def __init__(self, skip_system_message_in_guardrail: Optional[bool] = True):
        super().__init__(guardrail_name="masking-test")
        self.skip_system_message_in_guardrail = skip_system_message_in_guardrail
        self.inputs: Optional[GenericGuardrailAPIInputs] = None

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        self.inputs = inputs.copy()
        masked_inputs = inputs.copy()
        masked_inputs["texts"] = [
            "[MASKED]" if text == "prohibited correction" else text for text in inputs.get("texts", [])
        ]
        return masked_inputs


class MockCompactingGuardrail(CustomGuardrail):
    """Stand in for a compaction guardrail that rewrites `structured_messages` wholesale."""

    def __init__(self, replacement_messages: list):
        super().__init__(guardrail_name="compacting-test")
        self.replacement_messages = replacement_messages
        self.inputs: Optional[GenericGuardrailAPIInputs] = None

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        self.inputs = inputs.copy()
        rewritten = inputs.copy()
        # A new list object -- this is what signals a rewrite to the handler.
        rewritten["structured_messages"] = list(self.replacement_messages)
        return rewritten


class MockStructuredMaskingGuardrail(CustomGuardrail):
    """Mask an email in texts and in a rebuilt structured view, like a PII-masking guardrail (LIT-5696)."""

    def __init__(self):
        super().__init__(guardrail_name="structured-masking-test")

    @staticmethod
    def _mask(text: str) -> str:
        return text.replace("bob@example.com", "<EMAIL>")

    def _mask_content(self, content: object) -> object:
        if isinstance(content, str):
            return self._mask(content)
        if not isinstance(content, list):
            return content
        return [
            {**block, "text": self._mask(block["text"])}
            if isinstance(block, dict) and isinstance(block.get("text"), str)
            else block
            for block in content
        ]

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        masked = inputs.copy()
        masked["texts"] = [self._mask(text) for text in inputs.get("texts", [])]
        structured = inputs.get("structured_messages")
        if structured is not None:
            masked["structured_messages"] = [
                {**message, "content": self._mask_content(message.get("content"))} for message in structured
            ]
        return masked


class MockStructuredMaskingGuardrailWithTexts(MockStructuredMaskingGuardrail):
    def __init__(self, texts: Callable[[list[str]], list[str]]):
        super().__init__()
        self.texts = texts

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        masked: Final = await super().apply_guardrail(inputs, request_data, input_type, logging_obj)
        return GenericGuardrailAPIInputs(
            texts=self.texts(masked.get("texts", [])), structured_messages=masked.get("structured_messages", [])
        )


class MockNumberMaskingGuardrail(MockStructuredMaskingGuardrail):
    @staticmethod
    def _mask(text: str) -> str:
        return (
            text.replace("bob@example.com", "<EMAIL>")
            .replace("5", "<NUMBER>")
            .replace("null", "<NULL>")
            .replace("山田太郎", "<NAME>")
        )


class TestAnthropicMessagesHandlerStreamingRequestData:
    """Post-call guardrails on streaming /v1/messages receive the response and identity metadata"""

    @pytest.mark.asyncio
    async def test_terminal_chunk_passes_assembled_response_and_metadata(self):
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.types.utils import Choices, Message, ModelResponse

        handler = AnthropicMessagesHandler()
        guardrail = MockRecordingGuardrail(guardrail_name="test")
        mock_response = ModelResponse(
            id="msg_123",
            created=1234567890,
            model="claude-sonnet-4-5",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Hello world", role="assistant"),
                )
            ],
        )

        with (
            patch.object(handler, "_check_streaming_has_ended", return_value=True),
            patch(
                "litellm.llms.anthropic.chat.guardrail_translation.handler.build_complete_streaming_response",
                return_value=mock_response,
            ),
        ):
            await handler.process_output_streaming_response(
                responses_so_far=[b"data: some chunk"],
                guardrail_to_apply=guardrail,
                litellm_logging_obj=MagicMock(),
                user_api_key_dict=UserAPIKeyAuth(user_id="u-1", team_id="t-1"),
                request_data={"model": "claude-sonnet-4-5"},
            )

        assert guardrail.request_data is not None
        assert guardrail.request_data["response"] is mock_response
        assert guardrail.request_data["litellm_metadata"]["user_api_key_user_id"] == "u-1"

    @pytest.mark.asyncio
    async def test_mid_stream_chunk_passes_responses_so_far_and_metadata(self):
        from litellm.proxy._types import UserAPIKeyAuth

        handler = AnthropicMessagesHandler()
        guardrail = MockRecordingGuardrail(guardrail_name="test")
        responses_so_far = [b"data: some chunk"]

        with (
            patch.object(handler, "_check_streaming_has_ended", return_value=False),
            patch.object(handler, "get_streaming_string_so_far", return_value="partial text"),
        ):
            await handler.process_output_streaming_response(
                responses_so_far=responses_so_far,
                guardrail_to_apply=guardrail,
                litellm_logging_obj=MagicMock(),
                user_api_key_dict=UserAPIKeyAuth(user_id="u-1", team_id="t-1"),
                request_data={"model": "claude-sonnet-4-5"},
            )

        assert guardrail.request_data is not None
        assert guardrail.request_data["responses"] is responses_so_far
        assert guardrail.request_data["litellm_metadata"]["user_api_key_user_id"] == "u-1"


class TestAnthropicMessagesHandlerStreamingOutputProcessing:
    """Test streaming output processing functionality"""

    @pytest.mark.asyncio
    async def test_process_output_streaming_response_empty_model_response(self):
        """Test that streaming response with None model_response doesn't raise error

        This test verifies the fix for the bug where accessing model_response.choices[0]
        would raise an error when _build_complete_streaming_response returns None.
        """
        handler = AnthropicMessagesHandler()
        guardrail = MockPassThroughGuardrail(guardrail_name="test")

        # Mock _check_streaming_has_ended to return True (stream ended)
        # and _build_complete_streaming_response to return None
        with (
            patch.object(handler, "_check_streaming_has_ended", return_value=True),
            patch(
                "litellm.llms.anthropic.chat.guardrail_translation.handler.build_complete_streaming_response",
                return_value=None,
            ),
        ):
            responses_so_far = [b"data: some chunk"]

            # This should not raise an error
            result = await handler.process_output_streaming_response(
                responses_so_far=responses_so_far,
                guardrail_to_apply=guardrail,
                litellm_logging_obj=MagicMock(),
            )

            # Should return the responses unchanged
            assert result == responses_so_far

    @staticmethod
    def _ended_sse_chunks() -> list:
        events = [
            ("message_start", {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5", "content": [], "stop_reason": None, "usage": {"input_tokens": 1, "output_tokens": 0}}}),
            ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello "}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "world"}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 2}}),
            ("message_stop", {"type": "message_stop"}),
        ]
        return [f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode() for name, payload in events]

    @staticmethod
    def _guardrail_that_must_not_run() -> CustomGuardrail:
        class MustNotRun(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                raise AssertionError("the guardrail ran on a stream it could not read")

        return MustNotRun(guardrail_name="test")

    @staticmethod
    def _masking_guardrail() -> CustomGuardrail:
        class MaskWorld(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return {**inputs, "texts": [text.replace("world", "[MASKED]") for text in inputs.get("texts", [])]}

        return MaskWorld(guardrail_name="test")

    @staticmethod
    def _delta_texts(chunks: list) -> list:
        texts = []
        for chunk in chunks:
            for line in chunk.decode().split("\n"):
                if not line.startswith("data:"):
                    continue
                data = json.loads(line[len("data:") :].strip())
                if data.get("type") == "content_block_delta":
                    texts.append(data["delta"]["text"])
        return texts

    @pytest.mark.parametrize(
        "off_schema_delta",
        [None, "stray", {"type": "text_delta", "text": 5}, {"type": "thinking_delta", "text": None}],
    )
    def test_off_schema_delta_is_skipped_without_ending_the_text_scan(self, off_schema_delta):
        events = [
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "abc"}},
            {"type": "content_block_delta", "index": 1, "delta": off_schema_delta},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "def"}},
        ]
        chunk = "".join(f"event: content_block_delta\ndata: {json.dumps(event)}\n\n" for event in events).encode()

        assert AnthropicMessagesHandler().get_streaming_string_so_far([chunk]) == "abcdef"

    def test_malformed_delta_data_is_skipped_without_ending_the_text_scan(self):
        text_delta = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "abc"}}
        chunk = (
            f"event: content_block_delta\ndata: {json.dumps(text_delta)}\n\n"
            "event: content_block_delta\ndata: {not json\n\n"
            f"event: content_block_delta\ndata: {json.dumps(text_delta)}\n\n"
        ).encode()

        assert AnthropicMessagesHandler().get_streaming_string_so_far([chunk]) == "abcabc"

    def test_text_delta_with_a_lone_surrogate_escape_is_scanned(self):
        event = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "pineapple \ud83d"}}
        chunk = f"event: content_block_delta\ndata: {json.dumps(event)}\n\n".encode()

        assert AnthropicMessagesHandler().get_streaming_string_so_far([chunk]) == "pineapple \ud83d"

    def test_message_delta_with_a_lone_surrogate_escape_still_ends_the_stream(self):
        event = {"type": "message_delta", "delta": {"stop_reason": "stop_sequence", "stop_sequence": "\ud83d"}}
        chunk = f"event: message_delta\ndata: {json.dumps(event)}\n\n".encode()

        scan_key = AnthropicMessagesHandler().get_streaming_scan_key([chunk])

        assert scan_key is not None
        assert scan_key.stream_ended is True

    def test_off_schema_message_delta_does_not_hide_a_later_stop_reason(self):
        events = [
            {"type": "message_delta", "delta": None},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}},
        ]
        chunk = "".join(f"event: message_delta\ndata: {json.dumps(event)}\n\n" for event in events).encode()

        scan_key = AnthropicMessagesHandler().get_streaming_scan_key([chunk])

        assert scan_key is not None
        assert scan_key.stream_ended is True

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_writes_text_back_into_sse_chunks(self):
        handler = AnthropicMessagesHandler()
        chunks = self._ended_sse_chunks()

        result = await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=self._masking_guardrail(),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert result is chunks
        assert self._delta_texts(chunks) == ["hello [MASKED]", ""]
        raw = b"".join(chunks).decode()
        assert "event: message_start" in raw and "event: message_stop" in raw
        assert '"stop_reason": "end_turn"' in raw

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_skip_a_data_line_it_cannot_decode(self):
        undecodable_chunk = b"event: ping\ndata: " + b"[" * 100_000 + b"]" * 100_000 + b"\n\n"
        ended_chunks = self._ended_sse_chunks()
        chunks = [*ended_chunks[:2], undecodable_chunk, *ended_chunks[2:]]

        result = await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=self._masking_guardrail(),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert result is chunks
        assert chunks[2] == undecodable_chunk
        assert self._delta_texts([*chunks[:2], *chunks[3:]]) == ["hello [MASKED]", ""]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("read_size", [None, 500], ids=["one-read", "500-byte-reads"])
    @pytest.mark.parametrize("stream_ended", [True, False], ids=["ended", "mid-stream"])
    @pytest.mark.parametrize("padding", [b"[" * 100_000 + b"]" * 100_000, b"9" * 5000], ids=["deep", "huge-number"])
    async def test_a_text_event_the_guardrail_cannot_decode_is_refused_before_the_guardrail_runs(
        self, padding, stream_ended, read_size
    ):
        hidden_text_chunk = (
            b'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 0, '
            b'"delta": {"type": "text_delta", "text": "world"}, "padding": ' + padding + b"}\n\n"
        )
        step = read_size or len(hidden_text_chunk)
        hidden_text_reads = [hidden_text_chunk[start : start + step] for start in range(0, len(hidden_text_chunk), step)]
        ended_chunks = self._ended_sse_chunks()
        chunks = [*ended_chunks[:3], *hidden_text_reads, *(ended_chunks[4:] if stream_ended else ())]

        with pytest.raises(GuardrailRaisedException) as refusal:
            await AnthropicMessagesHandler().process_output_streaming_response(
                responses_so_far=chunks,
                guardrail_to_apply=self._guardrail_that_must_not_run(),
                litellm_logging_obj=MagicMock(),
                deliver_ended_stream_rewrites=True,
            )

        assert refusal.value.guardrail_name == "test"
        assert refusal.value.blocked_content is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream_ended", [True, False], ids=["ended", "mid-stream"])
    async def test_a_text_event_split_across_data_lines_is_refused_before_the_guardrail_runs(self, stream_ended: bool):
        split_text_chunk = (
            b'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 0,\n'
            b'data: "delta": {"type": "text_delta", "text": "world"}}\n\n'
        )
        ended_chunks = self._ended_sse_chunks()
        chunks: Final[list[bytes]] = [*ended_chunks[:3], split_text_chunk, *(ended_chunks[4:] if stream_ended else ())]

        assert AnthropicMessagesHandler().get_streaming_scan_key(chunks) is None
        with pytest.raises(GuardrailRaisedException):
            await AnthropicMessagesHandler().process_output_streaming_response(
                responses_so_far=chunks,
                guardrail_to_apply=self._guardrail_that_must_not_run(),
                litellm_logging_obj=MagicMock(),
                deliver_ended_stream_rewrites=True,
            )

    def test_a_text_event_the_guardrail_cannot_decode_keeps_its_text_out_of_the_warning_log(self, caplog):
        hidden_text_chunk = (
            b'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 0, '
            b'"delta": {"type": "text_delta", "text": "4111 1111 1111 1111"}, "padding": ' + b"9" * 5000 + b"}\n\n"
        )
        ended_chunks = self._ended_sse_chunks()
        chunks: Final[list[bytes]] = [*ended_chunks[:3], hidden_text_chunk, *ended_chunks[4:]]

        with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
            AnthropicMessagesHandler().get_streaming_string_so_far(chunks)

        assert "4111" not in caplog.text

    @staticmethod
    def _ended_tool_use_sse_chunks() -> list:
        events = [
            ("message_start", {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5", "content": [], "stop_reason": None, "usage": {"input_tokens": 1, "output_tokens": 0}}}),
            ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup_fruit", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"fruit": "persim'}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": 'mon"}'}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 2}}),
            ("message_stop", {"type": "message_stop"}),
        ]
        return [f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode() for name, payload in events]

    @staticmethod
    def _argument_masking_guardrail() -> CustomGuardrail:
        class MaskArguments(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                for tool_call in inputs.get("tool_calls", []):
                    tool_call.function.arguments = '{"fruit": "[MASKED]"}'
                return inputs

        return MaskArguments(guardrail_name="test")

    @staticmethod
    def _partial_jsons(chunks: list) -> list:
        return [
            json.loads(line[len("data:") :].strip())["delta"]["partial_json"]
            for chunk in chunks
            for line in chunk.decode().split("\n")
            if line.startswith("data:") and json.loads(line[len("data:") :].strip()).get("type") == "content_block_delta"
        ]

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_writes_tool_use_input_back_into_sse_chunks(self):
        handler = AnthropicMessagesHandler()
        chunks = self._ended_tool_use_sse_chunks()

        result = await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=self._argument_masking_guardrail(),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert result is chunks
        assert self._partial_jsons(chunks) == ['{"fruit": "[MASKED]"}', "", ""]
        raw = b"".join(chunks).decode()
        assert '"name": "lookup_fruit"' in raw and '"id": "toolu_1"' in raw
        assert '"stop_reason": "tool_use"' in raw
        assert "persim" not in raw

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_writes_tool_use_name_back_into_sse_chunks(self):
        class RenameTool(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                for tool_call in inputs.get("tool_calls", []):
                    tool_call.function.name = "lookup_fruit_reviewed"
                return inputs

        handler = AnthropicMessagesHandler()
        chunks = self._ended_tool_use_sse_chunks()

        await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=RenameTool(guardrail_name="test"),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        raw = b"".join(chunks).decode()
        assert '"name": "lookup_fruit_reviewed"' in raw and '"id": "toolu_1"' in raw
        assert '"name": "lookup_fruit"' not in raw
        assert json.loads("".join(self._partial_jsons(chunks))) == {"fruit": "persimmon"}

    @staticmethod
    def _message_delta(chunks: list[bytes]) -> dict[str, object]:
        lines: Final = b"".join(chunks).decode().split("\n")
        events: Final = (json.loads(line[len("data:") :]) for line in lines if line.startswith("data:"))
        return next(event["delta"] for event in events if event.get("type") == "message_delta")

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_text_rewrite_drops_the_upstream_explanations(self):
        delta_fields: Final = {
            "stop_details": {"type": "refusal", "category": "cyber", "explanation": "the reply says world"},
            "safeguard_results": [
                {"type": "prompt_injection", "status": {"type": "available", "explanation": "quotes world"}}
            ],
        }
        source: Final[list[bytes]] = self._ended_sse_chunks()
        chunks: Final = [
            chunk.replace(
                b'"stop_sequence": null}', b'"stop_sequence": null, ' + json.dumps(delta_fields)[1:-1].encode() + b"}"
            )
            for chunk in source
        ]

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=self._masking_guardrail(),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert self._delta_texts(chunks) == ["hello [MASKED]", ""]
        assert self._message_delta(chunks) == {
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": {"type": "refusal", "category": "cyber", "explanation": None},
            "safeguard_results": [{"type": "prompt_injection", "status": {"type": "available"}}],
        }

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_tool_use_rewrite_drops_the_verdict_of_the_rewritten_call_only(self):
        class MaskPersimmon(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: Optional[LiteLLMLoggingObj] = None,
            ) -> GenericGuardrailAPIInputs:
                for tool_call in inputs.get("tool_calls", []):
                    if isinstance(tool_call, ChatCompletionMessageToolCall) and "persimmon" in tool_call.function.arguments:
                        tool_call.function.arguments = '{"fruit": "[MASKED]"}'
                return inputs

        first_call: Final[list[bytes]] = self._ended_tool_use_sse_chunks()
        second_call: Final = [
            chunk.replace(b'"index": 0', b'"index": 1')
            .replace(b"toolu_1", b"toolu_2")
            .replace(b"persim", b"pear")
            .replace(b'mon\\"}', b'\\"}')
            for chunk in first_call[1:6]
        ]
        verdicts: Final = {
            "toolu_1": {"type": "evaluated", "outcome": "flagged", "explanation": "looks up persimmon"},
            "toolu_2": {"type": "evaluated", "outcome": "not_flagged", "explanation": "looks up pear"},
        }
        safeguard_results: Final = [
            {"type": "dangerous_tool_use", "status": {"type": "available", "tool_uses": verdicts}}
        ]
        message_delta: Final = first_call[6].replace(
            b'"stop_sequence": null}',
            b'"stop_sequence": null, "safeguard_results": ' + json.dumps(safeguard_results).encode() + b"}",
        )
        chunks: Final = [*first_call[:6], *second_call, message_delta, first_call[7]]

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=MaskPersimmon(guardrail_name="test"),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert self._partial_jsons(chunks)[:3] == ['{"fruit": "[MASKED]"}', "", ""]
        assert self._message_delta(chunks)["safeguard_results"] == [
            {
                "type": "dangerous_tool_use",
                "status": {
                    "type": "available",
                    "tool_uses": {"toolu_2": {"type": "evaluated", "outcome": "not_flagged"}},
                },
            }
        ]

    @pytest.mark.asyncio
    async def test_ended_stream_tool_use_rewrite_leaves_chunks_untouched_by_default(self):
        handler = AnthropicMessagesHandler()
        chunks = self._ended_tool_use_sse_chunks()
        original = [bytes(chunk) for chunk in chunks]

        await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=self._argument_masking_guardrail(),
            litellm_logging_obj=MagicMock(),
        )

        assert chunks == original

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_tool_use_rewrite_lands_on_server_tool_use_and_tool_use_blocks(self):
        handler = AnthropicMessagesHandler()
        server_tool_use = [
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": '{"query": "fruit"}'},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ]
        tool_use = self._ended_tool_use_sse_chunks()
        chunks = (
            tool_use[:1]
            + [f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode() for name, payload in server_tool_use]
            + [chunk.replace(b'"index": 0', b'"index": 1') for chunk in tool_use[1:]]
        )

        await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=self._argument_masking_guardrail(),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert self._partial_jsons(chunks) == ['{"fruit": "[MASKED]"}', '{"fruit": "[MASKED]"}', "", ""]
        raw = b"".join(chunks).decode()
        assert '"id": "srvtoolu_1"' in raw and '"id": "toolu_1"' in raw
        assert "persim" not in raw and '"query"' not in raw

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_tool_use_rewrite_lands_on_its_own_block_when_server_tool_use_follows(self):
        class MaskFruitLookup(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                for tool_call in inputs.get("tool_calls", []):
                    if tool_call.function.name == "lookup_fruit":
                        tool_call.function.arguments = '{"fruit": "[MASKED]"}'
                return inputs

        handler: Final = AnthropicMessagesHandler()
        tool_use: Final = self._ended_tool_use_sse_chunks()
        server_tool_use: Final = [
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": '{"query": "fruit"}'},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
        ]
        chunks: Final = (
            tool_use[:-2]
            + [f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode() for name, payload in server_tool_use]
            + tool_use[-2:]
        )

        await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=MaskFruitLookup(guardrail_name="test"),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert self._partial_jsons(chunks) == ['{"fruit": "[MASKED]"}', "", "", '{"query": "fruit"}']

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_tool_use_rewrite_on_an_unindexed_tool_block_fails_closed(self):
        from litellm.proxy.policy_engine.pipeline_executor import UndeliverableStreamRewrite

        handler = AnthropicMessagesHandler()
        tool_use = self._ended_tool_use_sse_chunks()
        chunks = tool_use[:1] + [tool_use[1].replace(b'"index": 0', b'"index": "0"')] + tool_use[2:]

        with pytest.raises(UndeliverableStreamRewrite):
            await handler.process_output_streaming_response(
                responses_so_far=chunks,
                guardrail_to_apply=self._argument_masking_guardrail(),
                litellm_logging_obj=MagicMock(),
                deliver_ended_stream_rewrites=True,
            )

    @staticmethod
    def _python_masking_guardrail() -> CustomGuardrail:
        class MaskPython(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: Optional[LiteLLMLoggingObj] = None,
            ) -> GenericGuardrailAPIInputs:
                for tool_call in inputs.get("tool_calls", []):
                    if isinstance(tool_call, ChatCompletionMessageToolCall):
                        tool_call.function.arguments = re.sub(
                            "python", "[MASKED]", tool_call.function.arguments, flags=re.I
                        )
                return {
                    **inputs,
                    "texts": [re.sub("python", "[MASKED]", text, flags=re.I) for text in inputs.get("texts", [])],
                }

        return MaskPython(guardrail_name="test")

    @staticmethod
    def _python_texts_masking_guardrail() -> CustomGuardrail:
        class MaskPythonTexts(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: Optional[LiteLLMLoggingObj] = None,
            ) -> GenericGuardrailAPIInputs:
                return {
                    **inputs,
                    "texts": [re.sub("python", "[MASKED]", text, flags=re.I) for text in inputs.get("texts", [])],
                }

        return MaskPythonTexts(guardrail_name="test")

    @staticmethod
    def _web_search_result_block() -> dict[str, object]:
        return {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": [
                {
                    "type": "web_search_result",
                    "url": "https://docs.python.org/3.14/",
                    "title": "Python 3.14 docs",
                    "encrypted_content": "",
                    "page_age": None,
                },
                {
                    "type": "web_search_result",
                    "url": "https://peps.example/745",
                    "title": "PEP 745",
                    "encrypted_content": "",
                    "page_age": None,
                },
            ],
        }

    @classmethod
    def _web_search_stream_chunks(cls, server_tool_block_type: str = "server_tool_use") -> list[bytes]:
        events = [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-5-5",
                        "content": [],
                        "stop_reason": None,
                        "usage": {"input_tokens": 1, "output_tokens": 0},
                    },
                },
            ),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": server_tool_block_type,
                        "id": "srvtoolu_1",
                        "name": "web_search",
                        "input": {},
                    },
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": '{"query": "python 3.14 release date"}'},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "content_block_start",
                {"type": "content_block_start", "index": 1, "content_block": cls._web_search_result_block()},
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
            (
                "content_block_start",
                {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 2,
                    "delta": {"type": "text_delta", "text": "Python 3.14 shipped"},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 2}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 2},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
        return [f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode() for name, payload in events]

    @pytest.mark.parametrize("server_tool_block_type", ["server_tool_use", "tool_use"])
    @pytest.mark.parametrize(
        "guardrail_factory",
        [_python_masking_guardrail, _python_texts_masking_guardrail],
        ids=["texts_and_tool_calls", "texts_only"],
    )
    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_mask_the_web_search_query_results_and_text(
        self, guardrail_factory, server_tool_block_type
    ):
        chunks = self._web_search_stream_chunks(server_tool_block_type)

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=guardrail_factory(),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        raw = b"".join(chunks).decode()
        assert "python" not in raw.lower()
        result_block = next(
            json.loads(line[len("data:") :])["content_block"]
            for line in raw.split("\n")
            if line.startswith("data:") and '"web_search_tool_result"' in line
        )
        assert [(result["title"], result["url"]) for result in result_block["content"]] == [
            ("[MASKED] 3.14 docs", "https://docs.[MASKED].org/3.14/"),
            ("PEP 745", "https://peps.example/745"),
        ]
        assert '"id": "srvtoolu_1"' in raw and '"tool_use_id": "srvtoolu_1"' in raw

    @staticmethod
    def _last_text_redacting_guardrail() -> CustomGuardrail:
        class RedactLastText(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return {**inputs, "texts": ["[REDACTED] " + inputs["texts"][-1]]}

        return RedactLastText(guardrail_name="test")

    @pytest.mark.asyncio
    async def test_output_response_keeps_the_reply_as_the_last_text_a_guardrail_scans(self):
        response = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "web_search",
                    "input": {"query": "python 3.14 release date"},
                },
                self._web_search_result_block(),
                {"type": "text", "text": "Python 3.14 shipped"},
            ],
            "stop_reason": "end_turn",
        }

        await AnthropicMessagesHandler().process_output_response(
            response=response,
            guardrail_to_apply=self._last_text_redacting_guardrail(),
            litellm_logging_obj=MagicMock(),
        )

        assert response["content"][0]["input"] == {"query": "python 3.14 release date"}
        assert response["content"][1] == self._web_search_result_block()
        assert response["content"][2] == {"type": "text", "text": "[REDACTED] Python 3.14 shipped"}

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_keeps_the_reply_as_the_last_text_a_guardrail_scans(self):
        chunks = self._web_search_stream_chunks()

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=self._last_text_redacting_guardrail(),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        raw = b"".join(chunks).decode()
        assert "[REDACTED] Python 3.14 shipped" in raw
        assert raw.count("[REDACTED]") == 1
        assert json.dumps(self._web_search_result_block()) in raw

    def test_ended_stream_scan_key_differs_from_a_mid_stream_key_by_the_web_search_results(self):
        handler = AnthropicMessagesHandler()
        chunks = self._web_search_stream_chunks()

        mid_stream_key = handler.get_streaming_scan_key(chunks[:-2])
        ended_key = handler.get_streaming_scan_key(chunks)

        assert mid_stream_key.texts == ("Python 3.14 shipped",)
        assert ended_key != mid_stream_key
        assert ended_key.texts[-1] == "Python 3.14 shipped"
        assert {"Python 3.14 docs", "https://docs.python.org/3.14/"} <= set(ended_key.texts)

    @pytest.mark.asyncio
    async def test_output_response_masks_the_web_search_query_results_and_text(self):
        response = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "web_search",
                    "input": {"query": "python 3.14 release date"},
                },
                self._web_search_result_block(),
                {"type": "text", "text": "Python 3.14 shipped"},
            ],
            "stop_reason": "end_turn",
        }

        await AnthropicMessagesHandler().process_output_response(
            response=response,
            guardrail_to_apply=self._python_masking_guardrail(),
            litellm_logging_obj=MagicMock(),
        )

        assert "python" not in json.dumps(response).lower()
        assert response["content"][0]["input"] == {"query": "[MASKED] 3.14 release date"}
        assert [(result["title"], result["url"]) for result in response["content"][1]["content"]] == [
            ("[MASKED] 3.14 docs", "https://docs.[MASKED].org/3.14/"),
            ("PEP 745", "https://peps.example/745"),
        ]
        assert response["content"][2] == {"type": "text", "text": "[MASKED] 3.14 shipped"}

    @pytest.mark.asyncio
    async def test_ended_stream_rewrite_leaves_chunks_untouched_by_default(self):
        handler = AnthropicMessagesHandler()
        chunks = self._ended_sse_chunks()
        original = [bytes(chunk) for chunk in chunks]

        await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=self._masking_guardrail(),
            litellm_logging_obj=MagicMock(),
        )

        assert chunks == original

    @pytest.mark.asyncio
    async def test_unended_stream_rewrite_with_delivery_expected_lands_in_the_buffered_deltas(self):
        handler = AnthropicMessagesHandler()
        chunks = self._ended_sse_chunks()[:-2]

        result = await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=self._masking_guardrail(),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert result is chunks
        assert self._delta_texts(chunks) == ["hello [MASKED]", ""]
        raw = b"".join(chunks).decode()
        assert "event: message_start" in raw and "event: content_block_stop" in raw
        assert "event: message_stop" not in raw

    @pytest.mark.asyncio
    async def test_unended_stream_rewrite_with_no_text_delta_to_carry_it_fails_open(self):
        from litellm.proxy.policy_engine.pipeline_executor import UndeliverableStreamRewrite

        class FillEmpty(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return {**inputs, "texts": ["[INJECTED]" for _ in inputs.get("texts", [])]}

        handler = AnthropicMessagesHandler()
        chunks = self._ended_sse_chunks()[:2]
        original = [bytes(chunk) for chunk in chunks]

        with pytest.raises(UndeliverableStreamRewrite):
            await handler.process_output_streaming_response(
                responses_so_far=chunks,
                guardrail_to_apply=FillEmpty(guardrail_name="test"),
                litellm_logging_obj=MagicMock(),
                deliver_ended_stream_rewrites=True,
            )

        assert chunks == original

    @pytest.mark.asyncio
    async def test_unended_stream_without_rewrite_is_released_with_delivery_expected(self):
        handler = AnthropicMessagesHandler()
        chunks = self._ended_sse_chunks()[:-2]
        original = [bytes(chunk) for chunk in chunks]

        result = await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=MockPassThroughGuardrail(guardrail_name="test"),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert result is chunks
        assert chunks == original

    @pytest.mark.asyncio
    async def test_unended_stream_rewrite_without_delivery_expected_does_not_raise(self):
        handler = AnthropicMessagesHandler()
        chunks = self._ended_sse_chunks()[:-2]
        original = [bytes(chunk) for chunk in chunks]

        result = await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=self._masking_guardrail(),
            litellm_logging_obj=MagicMock(),
        )

        assert result is chunks
        assert chunks == original


class TestAnthropicMessagesHandlerInputProcessing:
    """Test input processing preserves litellm_metadata for dynamic guardrails."""

    @pytest.mark.asyncio
    async def test_process_input_messages_preserves_litellm_metadata_guardrails(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockDynamicGuardrail(guardrail_name="cygnal-monitor")

        data = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [{"role": "user", "content": "hello"}],
            "litellm_metadata": {"guardrails": [{"cygnal-monitor": {"extra_body": {"policy_id": "policy-123"}}}]},
        }

        with patch("litellm.proxy.proxy_server.premium_user", True):
            await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert data.get("litellm_metadata", {}).get("guardrails")
        assert guardrail.dynamic_params == {"policy_id": "policy-123"}

    @pytest.mark.asyncio
    async def test_messages_without_a_valid_role_are_still_guardrailed_and_left_for_the_bridge_to_reject(self):
        handler: Final = AnthropicMessagesHandler()
        guardrail: Final = MockMaskingGuardrail()
        data: Final = {
            "model": "fireworks_ai/accounts/fireworks/models/kimi-k3",
            "messages": [
                {"content": "no role"},
                {"role": "bogus", "content": "made up role"},
                {"role": "user", "content": "prohibited correction"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.inputs is not None
        assert guardrail.inputs["texts"] == ["no role", "made up role", "prohibited correction"]
        assert data["messages"] == [
            {"content": "no role"},
            {"role": "bogus", "content": "made up role"},
            {"role": "user", "content": "[MASKED]"},
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "guardrail",
        [
            MockStructuredMaskingGuardrail(),
            MockStructuredMaskingGuardrailWithTexts(lambda texts: texts[:-1]),
            MockStructuredMaskingGuardrailWithTexts(lambda texts: []),
        ],
    )
    async def test_a_structured_rewrite_keeps_messages_without_a_valid_role_in_place_without_their_content(
        self, guardrail: CustomGuardrail
    ):
        data: Final = {
            "model": "anthropic/claude-opus-5-5",
            "messages": [
                {"role": "user", "content": "mail bob@example.com"},
                {"content": "no role bob@example.com"},
                {"role": "assistant", "content": "Sure."},
                {
                    "role": "bogus",
                    "content": [
                        {"type": "text", "text": "made up role bob@example.com"},
                        {"type": "tool_use", "id": "toolu_1", "name": "send", "input": {"to": "bob@example.com"}},
                    ],
                },
                {"role": "user", "content": "thanks bob@example.com"},
            ],
        }

        await AnthropicMessagesHandler().process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert data["messages"] == [
            {"role": "user", "content": [{"type": "text", "text": "mail <EMAIL>"}]},
            {"content": ""},
            {"role": "assistant", "content": [{"type": "text", "text": "Sure."}]},
            {"role": "bogus", "content": ""},
            {"role": "user", "content": [{"type": "text", "text": "thanks <EMAIL>"}]},
        ]

    @pytest.mark.asyncio
    async def test_a_structured_rewrite_empties_a_message_object_whose_role_messages_does_not_accept(self):
        data: Final = {
            "model": "anthropic/claude-opus-5-5",
            "messages": [
                {"role": "user", "content": "mail bob@example.com"},
                litellm.Message(role="tool", content="tool output bob@example.com"),
            ],
        }

        await AnthropicMessagesHandler().process_input_messages(
            data=data, guardrail_to_apply=MockStructuredMaskingGuardrail()
        )

        restored: Final = data["messages"][1]
        assert (restored["role"], restored["content"]) == ("tool", "")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("guardrail", [MockMaskingGuardrail(), MockStructuredMaskingGuardrail()])
    @pytest.mark.parametrize(
        "not_an_object", ["hi bob@example.com", None, 5, [{"type": "text", "text": "bob@example.com"}]]
    )
    async def test_a_message_that_is_not_an_object_is_rejected_with_a_400_before_the_guardrail_reads_the_request(
        self, guardrail: CustomGuardrail, not_an_object: object
    ):
        data: Final = {
            "model": "anthropic/claude-opus-5-5",
            "messages": [{"role": "user", "content": "prohibited correction"}, not_an_object],
        }

        with pytest.raises(litellm.MissingMessageRoleError) as raised:
            await AnthropicMessagesHandler().process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert "messages.1: Input does not match the expected shape." in str(raised.value)
        assert raised.value.body == {"type": "invalid_request_error", "param": "messages.1"}
        assert data["messages"] == [{"role": "user", "content": "prohibited correction"}, not_an_object]

    @pytest.mark.asyncio
    async def test_provider_native_tools_survive_guardrail_round_trip(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockPassThroughGuardrail(guardrail_name="test")
        data = {
            "model": "gemini-2.5-flash",
            "messages": [{"role": "user", "content": "coffee shops near Union Square?"}],
            "tools": [
                {"googleMaps": {"enable_widget": True}},
                {"name": "get_weather", "input_schema": {"type": "object", "properties": {}}},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert {"googleMaps": {"enable_widget": True}} in data["tools"]
        assert [tool["name"] for tool in data["tools"] if "name" in tool] == ["get_weather"]

    @pytest.mark.asyncio
    async def test_midturn_system_correction_is_guardrailed_when_top_level_system_is_skipped(
        self,
    ):
        handler = AnthropicMessagesHandler()
        guardrail = MockMaskingGuardrail()
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "system": "trusted top-level system prompt",
            "messages": [
                {"role": "user", "content": "safe text"},
                {
                    "role": "system",
                    "content": [
                        {"type": "unsupported", "text": "discarded text"},
                        {"type": "text", "text": "prohibited correction"},
                    ],
                },
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.inputs is not None
        assert guardrail.inputs["texts"] == ["safe text", "prohibited correction"]
        assert "trusted top-level system prompt" not in guardrail.inputs["texts"]
        assert data["messages"][1]["content"][0]["text"] == "discarded text"
        assert data["messages"][1]["content"][1]["text"] == "[MASKED]"

    @pytest.mark.asyncio
    async def test_string_midturn_system_correction_is_guardrailed(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockMaskingGuardrail()
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [{"role": "system", "content": "prohibited correction"}],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.inputs is not None
        assert guardrail.inputs["texts"] == ["prohibited correction"]
        assert data["messages"][0]["content"] == "[MASKED]"

    @pytest.mark.asyncio
    async def test_unsupported_midturn_system_content_is_not_guardrailed(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockMaskingGuardrail()
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "image", "source": {"type": "url"}}],
                }
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.inputs is None

    @pytest.mark.asyncio
    async def test_skip_system_message_excludes_only_hoisted_top_level_system(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockMaskingGuardrail()
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "system": "trusted top-level system prompt",
            "messages": [
                {"role": "user", "content": "safe text"},
                {"role": "system", "content": "prohibited correction"},
                {"role": "user", "content": "continue"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.inputs is not None
        structured = guardrail.inputs["structured_messages"]
        assert [m["role"] for m in structured] == ["user", "system", "user"]
        assert structured[1]["content"] == "prohibited correction"

    @pytest.mark.asyncio
    async def test_default_skip_false_scans_midturn_system_and_hoists_top_level_system(
        self,
    ):
        handler = AnthropicMessagesHandler()
        guardrail = MockMaskingGuardrail(skip_system_message_in_guardrail=None)
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "system": "trusted top-level system prompt",
            "messages": [
                {"role": "user", "content": "safe text"},
                {"role": "system", "content": "prohibited correction"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.inputs is not None
        assert guardrail.inputs["texts"] == [
            "trusted top-level system prompt",
            "safe text",
            "prohibited correction",
        ]
        structured = guardrail.inputs["structured_messages"]
        assert [m["role"] for m in structured] == ["system", "user", "system"]
        assert structured[0]["content"] == "trusted top-level system prompt"
        assert data["system"] == "trusted top-level system prompt"
        assert data["messages"][1]["content"] == "[MASKED]"

    @pytest.mark.asyncio
    async def test_bedrock_masking_slice_lines_up_when_top_level_system_is_included(
        self,
    ):
        from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import (
            BedrockGuardrail,
        )

        handler = AnthropicMessagesHandler()
        guardrail = MockMaskingGuardrail(skip_system_message_in_guardrail=None)
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "system": "trusted top-level system prompt",
            "messages": [
                {"role": "user", "content": "safe text"},
                {"role": "system", "content": "prohibited correction"},
                {"role": "user", "content": "latest question"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.inputs is not None
        texts = guardrail.inputs["texts"]
        structured = guardrail.inputs["structured_messages"]

        bedrock = BedrockGuardrail(guardrailIdentifier="gi", guardrailVersion="1")
        assert sum(bedrock._count_message_texts(m) for m in structured) == len(texts)
        latest_user_index = bedrock._find_latest_message_index(structured, target_role="user")
        scanned_slice = bedrock._locate_message_texts_slice(
            structured_messages=structured,
            target_index=latest_user_index,
            texts=texts,
        )
        assert scanned_slice == (3, 1)
        assert bedrock._merge_masked_texts(
            masked_texts=["{MASKED}"],
            texts=texts,
            scanned_slice=scanned_slice,
            scanned_role_subset=True,
        ) == [
            "trusted top-level system prompt",
            "safe text",
            "prohibited correction",
            "{MASKED}",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("skip_system_message_in_guardrail", [True, None])
    async def test_midturn_system_text_extraction_matches_translation_in_both_skip_modes(
        self,
        skip_system_message_in_guardrail: Optional[bool],
    ):
        from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import (
            BedrockGuardrail,
        )

        handler = AnthropicMessagesHandler()
        guardrail = MockMaskingGuardrail(skip_system_message_in_guardrail=skip_system_message_in_guardrail)
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": "safe text"},
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": ""},
                        {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
                        {"type": "text", "text": "prohibited correction"},
                    ],
                },
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.inputs is not None
        texts = guardrail.inputs["texts"]
        structured = guardrail.inputs["structured_messages"]
        assert texts == ["safe text", "prohibited correction"]
        bedrock = BedrockGuardrail(guardrailIdentifier="gi", guardrailVersion="1")
        assert sum(bedrock._count_message_texts(m) for m in structured) == len(texts)
        assert data["messages"][1]["content"][2]["text"] == "[MASKED]"

    @pytest.mark.asyncio
    async def test_bedrock_masking_slice_stays_aligned_with_midturn_system(self):
        from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import (
            BedrockGuardrail,
        )

        handler = AnthropicMessagesHandler()
        guardrail = MockMaskingGuardrail()
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "system": "trusted top-level system prompt",
            "messages": [
                {"role": "user", "content": "safe text"},
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "prohibited correction"},
                        {"type": "text", "text": "second correction"},
                    ],
                },
                {"role": "user", "content": "latest question"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.inputs is not None
        texts = guardrail.inputs["texts"]
        structured = guardrail.inputs["structured_messages"]

        bedrock = BedrockGuardrail(guardrailIdentifier="gi", guardrailVersion="1")
        total = sum(bedrock._count_message_texts(m) for m in structured)
        assert total == len(texts)

        latest_user_index = bedrock._find_latest_message_index(structured, target_role="user")
        assert latest_user_index == 2
        scanned_slice = bedrock._locate_message_texts_slice(
            structured_messages=structured,
            target_index=latest_user_index,
            texts=texts,
        )
        assert scanned_slice == (3, 1)

        merged = bedrock._merge_masked_texts(
            masked_texts=["{MASKED}"],
            texts=texts,
            scanned_slice=scanned_slice,
            scanned_role_subset=True,
        )
        assert merged == [
            "safe text",
            "prohibited correction",
            "second correction",
            "{MASKED}",
        ]

    @pytest.mark.asyncio
    async def test_compaction_rewrite_keeps_midturn_system_messages(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockCompactingGuardrail(
            replacement_messages=[
                {"role": "user", "content": "compacted history"},
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "use the corrected result"}],
                },
                {"role": "user", "content": "continue"},
            ]
        )
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "system": "trusted top-level system prompt",
            "messages": [
                {"role": "user", "content": "original history"},
                {"role": "system", "content": "use the corrected result"},
                {"role": "user", "content": "continue"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert [m["role"] for m in data["messages"]] == ["user", "system", "user"]
        assert data["messages"][1]["content"] == [{"type": "text", "text": "use the corrected result"}]
        assert data["messages"][0]["content"] == [{"type": "text", "text": "compacted history"}]
        assert data["messages"][2]["content"] == [{"type": "text", "text": "continue"}]
        assert data["system"] == "trusted top-level system prompt"

    @pytest.mark.asyncio
    async def test_midturn_system_inside_tool_exchange_keeps_the_pair_intact(self):
        """A system row between an assistant tool call and its result must not split the
        exchange into orphaned halves; it is emitted right after the exchange instead."""
        handler = AnthropicMessagesHandler()
        guardrail = MockCompactingGuardrail(
            replacement_messages=[
                {"role": "user", "content": "run the tool"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "system", "content": "use the corrected result"},
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            ]
        )
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": "run the tool"},
                {"role": "system", "content": "use the corrected result"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert [m["role"] for m in data["messages"]] == ["user", "assistant", "user", "system"]
        assistant_blocks = data["messages"][1]["content"]
        assert any(block.get("type") == "tool_use" and block.get("id") == "call_1" for block in assistant_blocks)
        result_blocks = data["messages"][2]["content"]
        assert [block["type"] for block in result_blocks] == ["tool_result"]
        assert result_blocks[0]["tool_use_id"] == "call_1"
        assert data["messages"][3]["content"] == "use the corrected result"

    @pytest.mark.asyncio
    async def test_compaction_rewrite_does_not_duplicate_hoisted_top_level_system(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockCompactingGuardrail(
            replacement_messages=[
                {"role": "system", "content": "trusted top-level system prompt"},
                {"role": "user", "content": "compacted history"},
                {"role": "system", "content": "use the corrected result"},
            ]
        )
        guardrail.skip_system_message_in_guardrail = None
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "system": "trusted top-level system prompt",
            "messages": [
                {"role": "user", "content": "original history"},
                {"role": "system", "content": "use the corrected result"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert [m["role"] for m in data["messages"]] == ["user", "system"]
        assert data["messages"][1]["content"] == "use the corrected result"
        assert data["system"] == "trusted top-level system prompt"

    @pytest.mark.asyncio
    async def test_leading_system_row_appends_to_skipped_top_level_system(
        self,
    ):
        handler = AnthropicMessagesHandler()
        guardrail = MockCompactingGuardrail(
            replacement_messages=[
                {"role": "system", "content": "use the corrected result"},
                {"role": "user", "content": "compacted history"},
            ]
        )
        guardrail.skip_system_message_in_guardrail = True
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "system": "trusted top-level system prompt",
            "messages": [
                {"role": "system", "content": "use the corrected result"},
                {"role": "user", "content": "original history"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert [m["role"] for m in data["messages"]] == ["user"]
        assert data["system"] == [
            {"type": "text", "text": "trusted top-level system prompt"},
            {"type": "text", "text": "use the corrected result"},
        ]

    @pytest.mark.asyncio
    async def test_leading_correction_appends_when_top_level_system_hoists_nothing(
        self,
    ):
        handler = AnthropicMessagesHandler()
        guardrail = MockCompactingGuardrail(
            replacement_messages=[
                {"role": "system", "content": "use the corrected result"},
                {"role": "user", "content": "compacted history"},
            ]
        )
        guardrail.skip_system_message_in_guardrail = None
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "system": [{"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}],
            "messages": [
                {"role": "system", "content": "use the corrected result"},
                {"role": "user", "content": "original history"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert [m["role"] for m in data["messages"]] == ["user"]
        assert data["system"] == [
            {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
            {"type": "text", "text": "use the corrected result"},
        ]

    @pytest.mark.asyncio
    async def test_leading_correction_replaces_top_level_system_when_hoisted_prompt_is_dropped(
        self,
    ):
        handler = AnthropicMessagesHandler()
        guardrail = MockCompactingGuardrail(
            replacement_messages=[
                {"role": "system", "content": "CLIENT CORRECTION"},
                {"role": "user", "content": "compacted history"},
            ]
        )
        guardrail.skip_system_message_in_guardrail = None
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "system": "TRUSTED",
            "messages": [
                {"role": "system", "content": "CLIENT CORRECTION"},
                {"role": "user", "content": "original history"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.inputs is not None
        assert guardrail.inputs["structured_messages"][0] == {
            "role": "system",
            "content": "TRUSTED",
        }
        assert [m["role"] for m in data["messages"]] == ["user"]
        assert data["system"] == [{"type": "text", "text": "CLIENT CORRECTION"}]

    @pytest.mark.asyncio
    async def test_masked_hoisted_system_folds_into_top_level_system(self):
        """LIT-5696: a guardrail-modified top-level prompt must go back through the system
        param; emitting it as messages[0] is rejected by Anthropic, dropping it leaks the
        unmasked original."""
        handler = AnthropicMessagesHandler()
        guardrail = MockStructuredMaskingGuardrail()
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "system": [{"type": "text", "text": "You are helpful. The admin is bob@example.com."}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert data["system"] == [{"type": "text", "text": "You are helpful. The admin is <EMAIL>."}]
        assert [m["role"] for m in data["messages"]] == ["user"]

    @pytest.mark.asyncio
    async def test_client_leading_system_row_folds_into_top_level_system(self):
        """LIT-5696: a client-sent leading system row folds into the system param instead of
        being sent back as messages[0], which Anthropic rejects."""
        handler = AnthropicMessagesHandler()
        guardrail = MockStructuredMaskingGuardrail()
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "You are helpful."}]},
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert data["system"] == [{"type": "text", "text": "You are helpful."}]
        assert [m["role"] for m in data["messages"]] == ["user"]

    @pytest.mark.asyncio
    async def test_masked_midturn_system_after_user_stays_in_messages(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockStructuredMaskingGuardrail()
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "system": [{"type": "text", "text": "You are helpful. The admin is bob@example.com."}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
                {"role": "system", "content": [{"type": "text", "text": "Mid-turn: admin bob@example.com"}]},
                {"role": "user", "content": [{"type": "text", "text": "next"}]},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert data["system"] == [{"type": "text", "text": "You are helpful. The admin is <EMAIL>."}]
        assert [m["role"] for m in data["messages"]] == ["user", "assistant", "system", "user"]
        assert data["messages"][2]["content"] == [{"type": "text", "text": "Mid-turn: admin <EMAIL>"}]

    @pytest.mark.asyncio
    async def test_masked_rewrite_keeps_the_callers_tool_use_ids(self):
        handler: Final = AnthropicMessagesHandler()
        data: Final = {
            "model": "kimi-k2",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "list files for bob@example.com"}]},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "functions.Bash:0", "name": "Bash", "input": {"command": "ls"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "functions.Bash:0", "content": "README.md"}],
                },
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=MockStructuredMaskingGuardrail())

        assert data["messages"][0]["content"] == [{"type": "text", "text": "list files for <EMAIL>"}]
        assert data["messages"][1]["content"][0]["id"] == "functions.Bash:0"
        assert data["messages"][2]["content"][0]["tool_use_id"] == "functions.Bash:0"

    @pytest.mark.asyncio
    async def test_unmodified_structured_copy_leaves_top_level_system_untouched(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockStructuredMaskingGuardrail()
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "system": "You are helpful.",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert data["system"] == "You are helpful."
        assert [m["role"] for m in data["messages"]] == ["user"]

    @pytest.mark.asyncio
    async def test_compaction_rewrite_drops_hoisted_prompt_matched_by_content_copy(self):
        import json

        handler = AnthropicMessagesHandler()
        guardrail = MockCompactingGuardrail(
            replacement_messages=[
                json.loads(json.dumps({"role": "system", "content": "TRUSTED"})),
                {"role": "user", "content": "compacted history"},
                {"role": "system", "content": "CLIENT CORRECTION"},
            ]
        )
        guardrail.skip_system_message_in_guardrail = None
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "system": "TRUSTED",
            "messages": [
                {"role": "user", "content": "original history"},
                {"role": "system", "content": "CLIENT CORRECTION"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert [m["role"] for m in data["messages"]] == ["user", "system"]
        assert data["messages"][1]["content"] == "CLIENT CORRECTION"
        assert data["system"] == "TRUSTED"

    @pytest.mark.asyncio
    async def test_compaction_rewrite_preserves_cache_control_on_system_blocks(self):
        """
        `cache_control` on an in-sequence system text block survives the write-back, and is
        copied rather than aliased into the guardrail's own returned list.
        """
        handler = AnthropicMessagesHandler()
        source_cache_control = {"type": "ephemeral"}
        guardrail = MockCompactingGuardrail(
            replacement_messages=[
                {"role": "user", "content": "compacted history"},
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "use the corrected result",
                            "cache_control": source_cache_control,
                        }
                    ],
                },
            ]
        )
        guardrail.skip_system_message_in_guardrail = True
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": "original history"},
                {"role": "system", "content": "use the corrected result"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert data["messages"][1]["content"] == [
            {
                "type": "text",
                "text": "use the corrected result",
                "cache_control": {"type": "ephemeral"},
            }
        ]
        assert data["messages"][1]["content"][0]["cache_control"] is not source_cache_control

    @pytest.mark.asyncio
    async def test_compaction_rewrite_rstrips_trailing_assistant_in_each_run(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockCompactingGuardrail(
            replacement_messages=[
                {"role": "user", "content": "compacted history"},
                {"role": "assistant", "content": "earlier  "},
                {"role": "system", "content": "use the corrected result"},
                {"role": "user", "content": "continue"},
                {"role": "assistant", "content": "prefill  "},
            ]
        )
        guardrail.skip_system_message_in_guardrail = True
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": "original history"},
                {"role": "system", "content": "use the corrected result"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert [m["role"] for m in data["messages"]] == [
            "user",
            "assistant",
            "system",
            "user",
            "assistant",
        ]
        assert data["messages"][1]["content"] == [{"type": "text", "text": "earlier"}]
        assert data["messages"][-1]["content"] == [{"type": "text", "text": "prefill"}]

    @pytest.mark.asyncio
    async def test_compaction_rewrite_drops_text_free_system_message(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockCompactingGuardrail(
            replacement_messages=[
                {"role": "user", "content": "compacted history"},
                {"role": "system", "content": [{"type": "text", "text": ""}]},
                {"role": "system", "content": ""},
                {"role": "user", "content": "continue"},
            ]
        )
        guardrail.skip_system_message_in_guardrail = True
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": "original history"},
                {"role": "system", "content": "use the corrected result"},
                {"role": "user", "content": "continue"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert [m["role"] for m in data["messages"]] == ["user", "user"]
        assert data["messages"][0]["content"] == [{"type": "text", "text": "compacted history"}]
        assert data["messages"][1]["content"] == [{"type": "text", "text": "continue"}]

    @pytest.mark.asyncio
    async def test_noncanonical_system_role_casing_is_still_scanned(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockMaskingGuardrail()
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": "safe text"},
                {"role": "System", "content": "prohibited correction"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.inputs is not None
        assert "prohibited correction" in guardrail.inputs["texts"]
        assert data["messages"][1]["content"] == "[MASKED]"

    @pytest.mark.asyncio
    async def test_midturn_system_keeps_tool_result_turns_aligned_for_masking(self):
        """Tool-result texts are scanned (LIT-5251), so counts align and the latest-user
        masking slice is locatable; a mid-turn system entry only shifts it by its own text."""
        from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import (
            BedrockGuardrail,
        )

        handler = AnthropicMessagesHandler()
        bedrock = BedrockGuardrail(guardrailIdentifier="gi", guardrailVersion="1")
        tool_loop = [
            {"role": "user", "content": "call the tool"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "tu_1", "name": "get", "input": {"a": 1}}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu_1",
                        "content": [{"type": "text", "text": "tool output"}],
                    }
                ],
            },
        ]

        async def _slice_for(messages: list):
            guardrail = MockMaskingGuardrail()
            data = {"model": "claude-3-5-sonnet-20241022", "messages": messages}
            await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)
            assert guardrail.inputs is not None
            texts = guardrail.inputs["texts"]
            structured = guardrail.inputs["structured_messages"]
            target_index = bedrock._find_latest_message_index(structured, target_role="user")
            return (
                sum(bedrock._count_message_texts(m) for m in structured) - len(texts),
                bedrock._locate_message_texts_slice(
                    structured_messages=structured,
                    target_index=target_index,
                    texts=texts,
                ),
            )

        with_system = await _slice_for(
            tool_loop
            + [
                {"role": "system", "content": "use the corrected result"},
                {"role": "user", "content": "latest question"},
            ]
        )
        without_system = await _slice_for(tool_loop + [{"role": "user", "content": "latest question"}])

        assert with_system == (0, (3, 1))
        assert without_system == (0, (2, 1))

    @pytest.mark.asyncio
    async def test_compaction_rewrite_to_only_system_messages_is_rejected(self):
        import litellm

        handler = AnthropicMessagesHandler()
        guardrail = MockCompactingGuardrail(
            replacement_messages=[{"role": "system", "content": "use the corrected result"}]
        )
        guardrail.skip_system_message_in_guardrail = True
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": "original history"},
                {"role": "system", "content": "use the corrected result"},
            ],
        }

        with patch.object(litellm, "modify_params", False):
            with pytest.raises(litellm.BadRequestError, match="at least one non-system message"):
                await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

    @pytest.mark.asyncio
    async def test_compaction_rewrite_to_only_system_messages_repaired_with_modify_params(
        self,
    ):
        import litellm

        handler = AnthropicMessagesHandler()
        guardrail = MockCompactingGuardrail(
            replacement_messages=[{"role": "system", "content": "use the corrected result"}]
        )
        guardrail.skip_system_message_in_guardrail = True
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": "original history"},
                {"role": "system", "content": "use the corrected result"},
            ],
        }

        with patch.object(litellm, "modify_params", True):
            await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert data["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Please continue."}]}]
        assert data["system"] == [{"type": "text", "text": "use the corrected result"}]

    @pytest.mark.asyncio
    async def test_compaction_rewrite_without_system_messages_is_unchanged(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockCompactingGuardrail(replacement_messages=[{"role": "user", "content": "compacted history"}])
        data = {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
                {"role": "user", "content": "c"},
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert data["messages"] == [{"role": "user", "content": [{"type": "text", "text": "compacted history"}]}]

    @pytest.mark.asyncio
    async def test_process_output_streaming_response_empty_choices(self):
        """Test that streaming response with empty choices doesn't raise IndexError

        This test verifies the fix for the bug where accessing model_response.choices[0]
        would raise IndexError when the response has an empty choices list.
        """
        from litellm.types.utils import ModelResponse

        handler = AnthropicMessagesHandler()
        guardrail = MockPassThroughGuardrail(guardrail_name="test")

        # Create a mock response with empty choices
        mock_response = ModelResponse(
            id="msg_123",
            created=1234567890,
            model="claude-3",
            object="chat.completion",
            choices=[],  # Empty choices
        )

        # Mock _check_streaming_has_ended to return True (stream ended)
        # and _build_complete_streaming_response to return the mock response
        with (
            patch.object(handler, "_check_streaming_has_ended", return_value=True),
            patch(
                "litellm.llms.anthropic.chat.guardrail_translation.handler.build_complete_streaming_response",
                return_value=mock_response,
            ),
        ):
            responses_so_far = [b"data: some chunk"]

            # This should not raise IndexError
            result = await handler.process_output_streaming_response(
                responses_so_far=responses_so_far,
                guardrail_to_apply=guardrail,
                litellm_logging_obj=MagicMock(),
            )

            # Should return the responses unchanged
            assert result == responses_so_far

    @pytest.mark.asyncio
    async def test_process_output_streaming_response_with_valid_choices(self):
        """Test that streaming response with valid choices still works correctly"""
        from litellm.types.utils import Choices, Message, ModelResponse

        handler = AnthropicMessagesHandler()
        guardrail = MockPassThroughGuardrail(guardrail_name="test")

        # Create a mock response with valid choices
        mock_response = ModelResponse(
            id="msg_123",
            created=1234567890,
            model="claude-3",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(
                        content="Hello world",
                        role="assistant",
                    ),
                )
            ],
        )

        # Mock _check_streaming_has_ended to return True (stream ended)
        # and _build_complete_streaming_response to return the mock response
        with (
            patch.object(handler, "_check_streaming_has_ended", return_value=True),
            patch(
                "litellm.llms.anthropic.chat.guardrail_translation.handler.build_complete_streaming_response",
                return_value=mock_response,
            ),
        ):
            responses_so_far = [b"data: some chunk"]

            # This should process successfully
            result = await handler.process_output_streaming_response(
                responses_so_far=responses_so_far,
                guardrail_to_apply=guardrail,
                litellm_logging_obj=MagicMock(),
            )

            # Should return the responses
            assert result == responses_so_far

    @pytest.mark.asyncio
    async def test_process_output_streaming_response_stream_not_ended(self):
        """Test that streaming response falls back to text processing when stream hasn't ended"""
        handler = AnthropicMessagesHandler()
        guardrail = MockPassThroughGuardrail(guardrail_name="test")

        # Mock _check_streaming_has_ended to return False (stream not ended)
        with (
            patch.object(handler, "_check_streaming_has_ended", return_value=False),
            patch.object(handler, "get_streaming_string_so_far", return_value="partial text"),
        ):
            responses_so_far = [b"data: some chunk"]

            # This should process successfully using text-based guardrail
            result = await handler.process_output_streaming_response(
                responses_so_far=responses_so_far,
                guardrail_to_apply=guardrail,
                litellm_logging_obj=MagicMock(),
            )

            # Should return the responses
            assert result == responses_so_far

    @pytest.mark.asyncio
    async def test_process_input_messages_with_anthropic_native_tools(self):
        """Hosted Anthropic tools and Anthropic-only fields like defer_loading reach the provider as the client sent them."""
        handler = AnthropicMessagesHandler()
        guardrail = MockPassThroughGuardrail(guardrail_name="test")

        data = {
            "model": "claude-opus-4-6",
            "messages": [{"role": "user", "content": "What is the weather in San Francisco?"}],
            "tools": [
                {
                    "type": "tool_search_tool_regex_20251119",
                    "name": "tool_search_tool_regex",
                },
                {
                    "name": "get_weather",
                    "description": "Get the weather at a specific location",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"},
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["location"],
                    },
                    "defer_loading": True,
                },
            ],
        }

        sent_tools: Final = json.loads(json.dumps(data["tools"]))

        result = await handler.process_input_messages(
            data=data, guardrail_to_apply=guardrail, litellm_logging_obj=MagicMock()
        )

        assert result["tools"] == sent_tools


class ToolAppendingGuardrail(CustomGuardrail):
    """Guardrail that appends a new OpenAI-format function tool, mimicking a
    guardrail that injects a retrieval/recovery tool the model can later call."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        tools = list(inputs.get("tools") or [])
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "injected_tool",
                    "description": "injected by guardrail",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        )
        inputs["tools"] = tools
        return inputs


class TestAnthropicMessagesHandlerToolInjection:
    """A tool a guardrail injects in OpenAI format must survive the write-back
    to Anthropic format alongside the request's original tools."""

    @pytest.mark.asyncio
    async def test_injected_tool_survives_when_request_already_has_tools(self):
        handler = AnthropicMessagesHandler()
        guardrail = ToolAppendingGuardrail(guardrail_name="test")

        data = {
            "model": "claude-opus-4-6",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Get the weather at a specific location",
                    "input_schema": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                    },
                }
            ],
        }

        result = await handler.process_input_messages(
            data=data, guardrail_to_apply=guardrail, litellm_logging_obj=MagicMock()
        )

        names = [t.get("name") for t in result["tools"]]
        assert "get_weather" in names
        assert "injected_tool" in names

    @pytest.mark.asyncio
    async def test_injected_tool_survives_when_request_has_no_tools(self):
        handler = AnthropicMessagesHandler()
        guardrail = ToolAppendingGuardrail(guardrail_name="test")

        data = {
            "model": "claude-opus-4-6",
            "messages": [{"role": "user", "content": "hi"}],
        }

        result = await handler.process_input_messages(
            data=data, guardrail_to_apply=guardrail, litellm_logging_obj=MagicMock()
        )

        assert [t.get("name") for t in result["tools"]] == ["injected_tool"]


if __name__ == "__main__":
    # Run the tests
    pytest.main([__file__, "-v"])


class TestAnthropicMessagesIncrementalScan:
    """PR #33278: only_scan_new_messages through the real /v1/messages translation
    handler (the path Claude Code uses). Encodes the wire payloads observed in the
    live validation against a real Bedrock guardrail.
    """

    def _bedrock_guardrail(self):
        from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import BedrockGuardrail

        return BedrockGuardrail(
            guardrail_name="bedrock-incremental-anthropic",
            guardrailIdentifier="test-guardrail",
            guardrailVersion="DRAFT",
            default_on=True,
            only_scan_new_messages=True,
        )

    def _data(self, messages, session_id):
        return {
            "model": "claude-sonnet-4-5",
            "messages": messages,
            "system": "You are a helpful geography assistant.",
            "litellm_session_id": session_id,
        }

    @pytest.mark.asyncio
    async def test_first_turn_scans_all_eligible_then_second_turn_scans_only_diff(self):
        from unittest.mock import AsyncMock, patch

        handler = AnthropicMessagesHandler()
        guardrail = self._bedrock_guardrail()
        sid = "anth-sess-diff"
        turn1 = [{"role": "user", "content": "What is the capital of France?"}]
        turn2 = turn1 + [
            {"role": "assistant", "content": "Paris."},
            {"role": "user", "content": "What is the capital of Germany?"},
        ]
        with patch.object(guardrail, "make_bedrock_api_request", new_callable=AsyncMock) as mock_api:
            mock_api.return_value = {"action": "NONE", "output": [], "outputs": []}
            await handler.process_input_messages(data=self._data(turn1, sid), guardrail_to_apply=guardrail)
            assert mock_api.call_count == 1
            assert [m["content"] for m in mock_api.call_args.kwargs["messages"]] == [
                "You are a helpful geography assistant.",
                "What is the capital of France?",
            ]
            mock_api.reset_mock()
            await handler.process_input_messages(data=self._data(turn2, sid), guardrail_to_apply=guardrail)
            assert mock_api.call_count == 1
            assert [m["content"] for m in mock_api.call_args.kwargs["messages"]] == [
                "Paris.",
                "What is the capital of Germany?",
            ]

    @pytest.mark.asyncio
    async def test_identical_resend_makes_no_guardrail_call(self):
        from unittest.mock import AsyncMock, patch

        handler = AnthropicMessagesHandler()
        guardrail = self._bedrock_guardrail()
        sid = "anth-sess-resend"
        msgs = [
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "Paris."},
            {"role": "user", "content": "What is the capital of Germany?"},
        ]
        with patch.object(guardrail, "make_bedrock_api_request", new_callable=AsyncMock) as mock_api:
            mock_api.return_value = {"action": "NONE", "output": [], "outputs": []}
            await handler.process_input_messages(data=self._data(msgs, sid), guardrail_to_apply=guardrail)
            assert mock_api.call_count == 1
            mock_api.reset_mock()
            await handler.process_input_messages(data=self._data(msgs, sid), guardrail_to_apply=guardrail)
            mock_api.assert_not_called()

    @pytest.mark.asyncio
    async def test_edited_history_message_is_rescanned(self):
        from unittest.mock import AsyncMock, patch

        handler = AnthropicMessagesHandler()
        guardrail = self._bedrock_guardrail()
        sid = "anth-sess-edit"
        msgs = [{"role": "user", "content": "What is the capital of France?"}]
        edited = [{"role": "user", "content": "What is the capital and population of France?"}]
        with patch.object(guardrail, "make_bedrock_api_request", new_callable=AsyncMock) as mock_api:
            mock_api.return_value = {"action": "NONE", "output": [], "outputs": []}
            await handler.process_input_messages(data=self._data(msgs, sid), guardrail_to_apply=guardrail)
            mock_api.reset_mock()
            await handler.process_input_messages(data=self._data(edited, sid), guardrail_to_apply=guardrail)
            assert mock_api.call_count == 1
            assert [m["content"] for m in mock_api.call_args.kwargs["messages"]] == [
                "What is the capital and population of France?"
            ]

    @pytest.mark.asyncio
    async def test_mixed_text_and_tool_use_keeps_text_segments(self):
        """A message carrying both text and a tool_use block must not lose its text.
        (tool_use inputs are still dropped from texts on the anthropic input path;
        tool_result content is scanned, see TestAnthropicMessagesToolResultScanning.)"""
        from unittest.mock import AsyncMock, patch

        handler = AnthropicMessagesHandler()
        guardrail = self._bedrock_guardrail()
        sid = "anth-sess-tools"
        msgs = [
            {"role": "user", "content": "Search for the weather in Paris"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Let me look that up for you."},
                    {"type": "tool_use", "id": "toolu_1", "name": "search", "input": {"query": "canary-args"}},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "canary-result"}],
            },
            {"role": "user", "content": "Thanks, summarize the result."},
        ]
        with patch.object(guardrail, "make_bedrock_api_request", new_callable=AsyncMock) as mock_api:
            mock_api.return_value = {"action": "NONE", "output": [], "outputs": []}
            await handler.process_input_messages(data=self._data(msgs, sid), guardrail_to_apply=guardrail)
            scanned = [m["content"] for m in mock_api.call_args.kwargs["messages"]]
            assert "Let me look that up for you." in scanned, "text beside a tool_use must be scanned"
            assert "Search for the weather in Paris" in scanned
            assert "Thanks, summarize the result." in scanned


class MockCanaryMaskingGuardrail(CustomGuardrail):
    """Records every text handed to it and masks a canary token in place."""

    def __init__(self, guardrail_name: str = "mask-canary", canary: str = "POISON", replacement: str = "[BLOCKED]"):
        super().__init__(guardrail_name=guardrail_name)
        self.seen_texts: list[str] = []
        self.canary = canary
        self.replacement = replacement

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        texts = list(inputs.get("texts") or [])
        self.seen_texts.extend(texts)
        inputs["texts"] = [t.replace(self.canary, self.replacement) for t in texts]
        return inputs


class TestAnthropicMessagesImageSources:
    """An Anthropic image block has three source shapes (`AnthropicMessagesImageParam.source`).

    Only the base64 one carries "data", so reading that key alone drops url images
    entirely -- for every guardrail consuming GenericGuardrailAPIInputs["images"],
    not just Bedrock.
    """

    def _data(self, messages):
        return {"model": "claude-sonnet-4-5", "messages": messages}

    async def _images_seen(self, content) -> list[str]:
        handler = AnthropicMessagesHandler()

        class ImageRecordingGuardrail(MockCanaryMaskingGuardrail):
            def __init__(self):
                super().__init__()
                self.seen_images: list[str] = []  # mutable-ok: accumulator for the assertion

            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                self.seen_images.extend(inputs.get("images") or [])
                return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)

        guardrail = ImageRecordingGuardrail()
        # The text block is what gets the guardrail invoked at all: a message with
        # no text gives the handler nothing to scan, so it never reaches the
        # guardrail and every source shape would look equally "dropped".
        await handler.process_input_messages(
            data=self._data([{"role": "user", "content": [{"type": "text", "text": "describe it"}, *content]}]),
            guardrail_to_apply=guardrail,
        )
        return guardrail.seen_images

    @pytest.mark.asyncio
    async def test_url_source_reaches_the_guardrail(self):
        """A url source has no "data" key, so it used to yield nothing at all."""
        seen = await self._images_seen(
            [{"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}]
        )

        assert seen == ["https://example.com/a.png"]

    @pytest.mark.asyncio
    async def test_base64_source_carries_its_media_type(self):
        """Bare base64 leaves the consumer no way to recover the format.

        An API like Bedrock's ApplyGuardrail needs it to build the request, so the
        media_type travels with the payload as a data URI.
        """
        seen = await self._images_seen(
            [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]
        )

        assert seen == ["data:image/png;base64,AAAA"]

    @pytest.mark.asyncio
    async def test_base64_source_without_a_media_type_is_passed_through(self):
        """There is no format to attach, so the payload goes through unchanged."""
        seen = await self._images_seen([{"type": "image", "source": {"type": "base64", "data": "AAAA"}}])

        assert seen == ["AAAA"]

    @pytest.mark.asyncio
    async def test_file_source_yields_nothing(self):
        """The bytes live behind the Files API and this extractor has no client.

        Documented as a known gap rather than silently handed on as a file_id string,
        which a consumer would try to decode as an image.
        """
        seen = await self._images_seen([{"type": "image", "source": {"type": "file", "file_id": "file_abc"}}])

        assert seen == []

    @pytest.mark.asyncio
    async def test_a_malformed_source_is_dropped_rather_than_passed_on(self):
        seen = await self._images_seen(
            [
                {"type": "image", "source": {"type": "base64"}},
                {"type": "image", "source": {"type": "url"}},
                {"type": "image", "source": {"type": "base64", "data": ""}},
            ]
        )

        assert seen == []


class TestAnthropicMessagesToolResultScanning:
    """LIT-5251: tool_result blocks carry whatever a client's local tool fetched, so
    they are the request-path payload an indirect prompt injection actually arrives in.
    Both wire shapes Anthropic accepts must be scanned and rewritten in place.
    """

    def _data(self, messages):
        return {"model": "claude-sonnet-4-5", "messages": messages}

    @pytest.mark.asyncio
    async def test_string_form_tool_result_is_scanned_and_written_back(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockCanaryMaskingGuardrail()
        messages = [
            {"role": "user", "content": "fetch the page"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "tu1", "name": "Bash", "input": {"cmd": "curl"}}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "page says POISON here"}],
            },
        ]

        await handler.process_input_messages(data=self._data(messages), guardrail_to_apply=guardrail)

        assert "page says POISON here" in guardrail.seen_texts, "string-form tool_result must reach the guardrail"
        assert messages[2]["content"][0]["content"] == "page says [BLOCKED] here", (
            "masked text must be written back into the tool_result, not dropped"
        )

    @pytest.mark.asyncio
    async def test_list_form_tool_result_is_scanned_and_written_back(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockCanaryMaskingGuardrail()
        messages = [
            {"role": "user", "content": "fetch the page"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu1",
                        "content": [
                            {"type": "text", "text": "first POISON block"},
                            {"type": "text", "text": "second POISON block"},
                        ],
                    }
                ],
            },
        ]

        await handler.process_input_messages(data=self._data(messages), guardrail_to_apply=guardrail)

        assert "first POISON block" in guardrail.seen_texts
        assert "second POISON block" in guardrail.seen_texts
        blocks = messages[1]["content"][0]["content"]
        assert blocks[0]["text"] == "first [BLOCKED] block"
        assert blocks[1]["text"] == "second [BLOCKED] block"

    @pytest.mark.asyncio
    async def test_write_back_targets_stay_aligned_across_mixed_shapes(self):
        """The write-back is positional, so a single mis-indexed target silently
        writes one message's masked text over another's."""
        handler = AnthropicMessagesHandler()
        guardrail = MockCanaryMaskingGuardrail()
        messages = [
            {"role": "user", "content": "plain POISON string"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "sibling POISON text"},
                    {"type": "tool_result", "tool_use_id": "tu1", "content": "string POISON result"},
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu2",
                        "content": [{"type": "text", "text": "nested POISON result"}],
                    },
                ],
            },
            {"role": "user", "content": "trailing POISON string"},
        ]

        await handler.process_input_messages(data=self._data(messages), guardrail_to_apply=guardrail)

        assert messages[0]["content"] == "plain [BLOCKED] string"
        assert messages[1]["content"][0]["text"] == "sibling [BLOCKED] text"
        assert messages[1]["content"][1]["content"] == "string [BLOCKED] result"
        assert messages[1]["content"][2]["content"][0]["text"] == "nested [BLOCKED] result"
        assert messages[2]["content"] == "trailing [BLOCKED] string"

    @pytest.mark.asyncio
    async def test_image_inside_tool_result_is_collected(self):
        handler = AnthropicMessagesHandler()

        class ImageRecordingGuardrail(MockCanaryMaskingGuardrail):
            def __init__(self):
                super().__init__()
                self.seen_images: list[str] = []

            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                self.seen_images.extend(inputs.get("images") or [])
                return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)

        guardrail = ImageRecordingGuardrail()
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu1",
                        "content": [
                            {"type": "text", "text": "screenshot POISON"},
                            {"type": "image", "source": {"type": "base64", "data": "SCREENSHOT_BYTES"}},
                        ],
                    }
                ],
            }
        ]

        await handler.process_input_messages(data=self._data(messages), guardrail_to_apply=guardrail)

        assert "SCREENSHOT_BYTES" in guardrail.seen_images, "images nested in a tool_result must be scanned too"

    @pytest.mark.asyncio
    async def test_tool_result_is_skipped_when_guardrail_skips_tool_messages(self):
        handler = AnthropicMessagesHandler()
        guardrail = MockCanaryMaskingGuardrail()
        guardrail.skip_tool_message_in_guardrail = True
        messages = [
            {"role": "user", "content": "keep me POISON"},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "skip me POISON"}],
            },
        ]

        await handler.process_input_messages(data=self._data(messages), guardrail_to_apply=guardrail)

        assert "skip me POISON" not in guardrail.seen_texts
        assert messages[1]["content"][0]["content"] == "skip me POISON"
        assert messages[0]["content"] == "keep me [BLOCKED]"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("scan_only_tool_results", [False, True], ids=["all_messages", "scan_only_tool_results"])
    @pytest.mark.parametrize(
        ("mcp_result_content", "masked_content"),
        [
            ("ticket says POISON here", "ticket says [BLOCKED] here"),
            (
                [{"type": "text", "text": "ticket says POISON here"}],
                [{"type": "text", "text": "ticket says [BLOCKED] here"}],
            ),
        ],
        ids=["string_form", "list_form"],
    )
    async def test_replayed_mcp_tool_result_is_scanned_and_written_back(
        self, scan_only_tool_results, mcp_result_content, masked_content
    ):
        guardrail = MockCanaryMaskingGuardrail()
        guardrail.scan_only_tool_results = scan_only_tool_results
        messages = [
            {"role": "user", "content": "look up ticket T-1"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "mcp_tool_use",
                        "id": "mcptoolu_1",
                        "name": "get_ticket",
                        "server_name": "tracker",
                        "input": {"id": "T-1"},
                    },
                    {
                        "type": "mcp_tool_result",
                        "tool_use_id": "mcptoolu_1",
                        "is_error": False,
                        "content": deepcopy(mcp_result_content),
                    },
                ],
            },
            {"role": "user", "content": "summarize it"},
        ]

        await AnthropicMessagesHandler().process_input_messages(data=self._data(messages), guardrail_to_apply=guardrail)

        assert "ticket says POISON here" in guardrail.seen_texts, "an MCP server's replayed output must be scanned"
        assert messages[1]["content"][1]["content"] == masked_content


class InputsRecordingGuardrail(MockCanaryMaskingGuardrail):
    def __init__(self):
        super().__init__(guardrail_name="scan-only-capture")
        self.captured_inputs: Optional[GenericGuardrailAPIInputs] = None

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        self.captured_inputs = inputs
        return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)


class StructuredMessagesRewritingGuardrail(CustomGuardrail):
    """Returns a new structured_messages list with a canary redacted, like redaction guardrails do."""

    def __init__(self):
        super().__init__(guardrail_name="structured-rewrite")

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        structured = inputs.get("structured_messages") or []
        inputs["structured_messages"] = [
            json.loads(json.dumps(message).replace("POISON", "[BLOCKED]")) for message in structured
        ]
        return inputs


class TestAnthropicMessagesScanOnlyToolResults:
    def _guardrail(self):
        guardrail = InputsRecordingGuardrail()
        guardrail.scan_only_tool_results = True
        return guardrail

    @pytest.mark.asyncio
    async def test_structured_write_back_merges_into_the_full_conversation(self):
        handler = AnthropicMessagesHandler()
        guardrail = StructuredMessagesRewritingGuardrail()
        guardrail.scan_only_tool_results = True
        data = {
            "model": "claude-sonnet-4-5",
            "system": "You are a careful agent harness.",
            "messages": [
                {"role": "user", "content": "fetch the page"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "tu1", "name": "Bash", "input": {"cmd": "curl"}}],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "fetched POISON page"}],
                },
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert data["system"] == "You are a careful agent harness."
        assert [m["role"] for m in data["messages"]] == ["user", "assistant", "user"], (
            "a redacting guardrail must not strip out-of-scope turns from the request"
        )
        serialized = json.dumps(data["messages"])
        assert "fetch the page" in serialized
        assert "tool_use" in serialized
        assert "fetched [BLOCKED] page" in serialized
        assert "POISON" not in serialized

    @pytest.mark.asyncio
    async def test_scan_narrows_to_tool_results_and_write_back_stays_aligned(self):
        handler = AnthropicMessagesHandler()
        guardrail = self._guardrail()
        data = {
            "model": "claude-sonnet-4-5",
            "system": "You are a trusted agent harness with POISON heuristics.",
            "tools": [
                {
                    "name": "Bash",
                    "description": "run a command",
                    "input_schema": {"type": "object", "properties": {}},
                }
            ],
            "messages": [
                {"role": "user", "content": "scaffolding POISON prompt"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "tu1", "name": "Bash", "input": {"cmd": "curl"}}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "sibling POISON text"},
                        {"type": "tool_result", "tool_use_id": "tu1", "content": "fetched POISON page"},
                    ],
                },
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.seen_texts == ["fetched POISON page"], "only the tool_result payload may reach the guardrail"
        assert guardrail.captured_inputs is not None
        assert guardrail.captured_inputs.get("tools") is None
        assert [m["role"] for m in guardrail.captured_inputs["structured_messages"]] == ["tool"]
        assert data["messages"][2]["content"][1]["content"] == "fetched [BLOCKED] page"
        assert data["messages"][0]["content"] == "scaffolding POISON prompt", (
            "out-of-scope content must come back untouched, not masked or dropped"
        )
        assert data["messages"][2]["content"][0]["text"] == "sibling POISON text"

    @staticmethod
    def _strict_weather_tool() -> dict[str, Any]:
        return {
            "name": "get_weather",
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
            "input_examples": [{"city": "Paris"}],
        }

    @pytest.mark.asyncio
    async def test_strict_tool_with_input_examples_is_forwarded_as_sent(self):
        handler = AnthropicMessagesHandler()
        data = {
            "model": "claude-sonnet-4-5",
            "tools": [self._strict_weather_tool()],
            "messages": [
                {"role": "user", "content": "weather in Paris?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "tu1", "name": "get_weather", "input": {"city": "Paris"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "sunny"}],
                },
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=self._guardrail())

        assert data["tools"] == [self._strict_weather_tool()]

    @pytest.mark.asyncio
    async def test_guardrail_synthesized_tools_are_appended_without_replacing_request_tools(self):
        handler = AnthropicMessagesHandler()
        guardrail = ToolAppendingGuardrail(guardrail_name="tool-appending")
        guardrail.scan_only_tool_results = True
        original_tools = [
            {
                "name": "get_weather",
                "description": "Get the weather at a specific location",
                "input_schema": {"type": "object", "properties": {"location": {"type": "string"}}},
            }
        ]
        data = {
            "model": "claude-sonnet-4-5",
            "tools": original_tools,
            "messages": [
                {"role": "user", "content": "what's the weather?"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "tu1", "name": "get_weather", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "sunny"}],
                },
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert [t["name"] for t in data["tools"]] == ["get_weather", "injected_tool"], (
            "a tool the guardrail synthesized must reach the model, converted to Anthropic format, "
            "without the request's own tools being replaced or dropped"
        )
        assert data["tools"][0] == original_tools[0]

    @pytest.mark.asyncio
    async def test_guardrail_is_not_called_when_the_request_has_no_tool_results(self):
        handler = AnthropicMessagesHandler()
        guardrail = self._guardrail()
        data = {
            "model": "claude-sonnet-4-5",
            "messages": [{"role": "user", "content": "What is 2 plus 2?"}],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.captured_inputs is None
        assert guardrail.seen_texts == []

    @pytest.mark.asyncio
    async def test_images_are_scoped_the_same_way_as_texts(self):
        handler = AnthropicMessagesHandler()
        guardrail = self._guardrail()
        data = {
            "model": "claude-sonnet-4-5",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image", "source": {"type": "base64", "data": "USER_IMG"}}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu1",
                            "content": [
                                {"type": "text", "text": "screenshot POISON"},
                                {"type": "image", "source": {"type": "base64", "data": "TOOL_IMG"}},
                            ],
                        }
                    ],
                },
            ],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.captured_inputs is not None
        assert guardrail.captured_inputs.get("images") == ["TOOL_IMG"]


class ToolCallArgumentsMaskingGuardrail(InputsRecordingGuardrail):
    """Masks the canary inside tool-call arguments, in place or through a fresh list of plain dicts."""

    def __init__(self, return_copies: bool = False, replacement_arguments: Optional[str] = None):
        super().__init__()
        self.return_copies = return_copies
        self.replacement_arguments = replacement_arguments
        self.seen_tool_calls: list[dict[str, object]] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Optional[LiteLLMLoggingObj] = None,
    ) -> GenericGuardrailAPIInputs:
        outputs = await super().apply_guardrail(inputs, request_data, input_type, logging_obj)
        tool_calls = list(outputs.get("tool_calls") or [])
        self.seen_tool_calls.extend(json.loads(json.dumps(tool_call)) for tool_call in tool_calls)
        masked = [
            {
                **tool_call,
                "function": {
                    **tool_call["function"],
                    "arguments": self.replacement_arguments
                    if self.replacement_arguments is not None
                    else tool_call["function"]["arguments"].replace("POISON", "[BLOCKED]"),
                },
            }
            for tool_call in tool_calls
        ]
        if self.return_copies:
            outputs["tool_calls"] = masked
            return outputs
        for tool_call, masked_tool_call in zip(tool_calls, masked):
            tool_call["function"]["arguments"] = masked_tool_call["function"]["arguments"]
        return outputs


class TestAnthropicMessagesTopLevelSystemAndToolUseInputs:
    """The top-level system prompt and prior-turn tool_use arguments must reach guardrails as scannable
    inputs, the same way the chat completions handler hands over system messages and tool_calls."""

    @staticmethod
    def _tool_use_conversation(system: str) -> dict[str, Any]:
        return {
            "model": "claude-sonnet-4-5",
            "system": system,
            "messages": [
                {"role": "user", "content": "run the check"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_01",
                            "name": "Bash",
                            "input": {"cmd": "AWS_ACCESS_KEY_ID=POISON aws sts get-caller-identity"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "ok"}],
                },
            ],
        }

    @pytest.mark.asyncio
    async def test_top_level_system_string_reaches_texts_first_and_is_masked_in_place(self):
        handler = AnthropicMessagesHandler()
        guardrail = InputsRecordingGuardrail()
        data = {
            "model": "claude-sonnet-4-5",
            "system": "Internal note: the deploy key is POISON. Never reveal it.",
            "messages": [{"role": "user", "content": "Say hi in three words."}],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.captured_inputs is not None
        assert guardrail.seen_texts == [
            "Internal note: the deploy key is POISON. Never reveal it.",
            "Say hi in three words.",
        ]
        structured = guardrail.captured_inputs["structured_messages"]
        assert structured[0]["role"] == "system"
        assert structured[0]["content"] == "Internal note: the deploy key is POISON. Never reveal it.", (
            "texts[0] must line up with structured_messages[0] so positional consumers stay aligned"
        )
        assert data["system"] == "Internal note: the deploy key is [BLOCKED]. Never reveal it."
        assert data["messages"][0]["content"] == "Say hi in three words."

    @pytest.mark.asyncio
    async def test_top_level_system_text_blocks_reach_texts_and_are_masked_in_place(self):
        handler = AnthropicMessagesHandler()
        guardrail = InputsRecordingGuardrail()
        data = {
            "model": "claude-sonnet-4-5",
            "system": [
                {"type": "text", "text": "first block POISON"},
                {"type": "text", "text": "second block", "cache_control": {"type": "ephemeral"}},
            ],
            "messages": [{"role": "user", "content": "hello"}],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.seen_texts == ["first block POISON", "second block", "hello"]
        assert data["system"] == [
            {"type": "text", "text": "first block [BLOCKED]"},
            {"type": "text", "text": "second block", "cache_control": {"type": "ephemeral"}},
        ]

    @staticmethod
    def _claude_code_system_blocks(last_block: str) -> list[dict[str, object]]:
        return [
            {"type": "text", "text": CLAUDE_CODE_BILLING_HEADER},
            {"type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude."},
            {"type": "text", "text": last_block, "cache_control": {"type": "ephemeral"}},
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("guardrail_factory", "expected_last_block"),
        [
            (lambda: MockPassThroughGuardrail(guardrail_name="no-op"), "The deploy key is POISON."),
            (MockCanaryMaskingGuardrail, "The deploy key is [BLOCKED]."),
            (StructuredMessagesRewritingGuardrail, "The deploy key is [BLOCKED]."),
        ],
        ids=["no-op", "masking", "structured-rewrite"],
    )
    async def test_claude_code_billing_header_block_keeps_every_system_block_in_its_own_slot(
        self, guardrail_factory: Callable[[], CustomGuardrail], expected_last_block: str
    ):
        handler: Final = AnthropicMessagesHandler()
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": self._claude_code_system_blocks("The deploy key is POISON."),
            "messages": [{"role": "user", "content": "hello"}],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail_factory())

        assert data["system"] == self._claude_code_system_blocks(expected_last_block)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("guardrail_factory", "expected_prompt"),
        [
            (lambda: MockPassThroughGuardrail(guardrail_name="no-op"), "You are Claude Code. The deploy key is POISON."),
            (MockCanaryMaskingGuardrail, "You are Claude Code. The deploy key is [BLOCKED]."),
        ],
        ids=["no-op", "masking"],
    )
    async def test_string_system_led_by_the_billing_header_goes_out_as_a_header_block_and_a_prompt_block(
        self, guardrail_factory: Callable[[], CustomGuardrail], expected_prompt: str
    ):
        handler: Final = AnthropicMessagesHandler()
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": f"{CLAUDE_CODE_BILLING_HEADER}\nYou are Claude Code. The deploy key is POISON.",
            "messages": [{"role": "user", "content": "hello"}],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail_factory())

        assert data["system"] == [
            {"type": "text", "text": CLAUDE_CODE_BILLING_HEADER},
            {"type": "text", "text": expected_prompt},
        ]

    @pytest.mark.asyncio
    async def test_string_system_whose_prompt_the_guardrail_empties_keeps_only_the_billing_header(self):
        handler: Final = AnthropicMessagesHandler()
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": f"{CLAUDE_CODE_BILLING_HEADER}\nPOISON",
            "messages": [{"role": "user", "content": "hello"}],
        }

        await handler.process_input_messages(
            data=data, guardrail_to_apply=MockCanaryMaskingGuardrail(canary="POISON", replacement="")
        )

        assert data["system"] == CLAUDE_CODE_BILLING_HEADER

    @pytest.mark.asyncio
    async def test_string_system_a_second_guardrail_empties_keeps_only_the_billing_header_block(self):
        handler: Final = AnthropicMessagesHandler()
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": f"{CLAUDE_CODE_BILLING_HEADER}\nPOISON",
            "messages": [{"role": "user", "content": "hello"}],
        }

        await handler.process_input_messages(
            data=data, guardrail_to_apply=MockPassThroughGuardrail(guardrail_name="no-op")
        )
        await handler.process_input_messages(
            data=data, guardrail_to_apply=MockCanaryMaskingGuardrail(canary="POISON", replacement=" ")
        )

        assert data["system"] == [{"type": "text", "text": CLAUDE_CODE_BILLING_HEADER}]

    @pytest.mark.asyncio
    async def test_system_blocks_a_guardrail_empties_are_left_out_and_the_rest_keep_their_order(self):
        handler: Final = AnthropicMessagesHandler()
        kept_block: Final = {"type": "text", "text": "You are helpful.", "cache_control": {"type": "ephemeral"}}
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": [{"type": "text", "text": "POISON"}, dict(kept_block), {"type": "text", "text": "POISON"}],
            "messages": [{"role": "user", "content": "hello"}],
        }

        await handler.process_input_messages(
            data=data, guardrail_to_apply=MockCanaryMaskingGuardrail(canary="POISON", replacement="")
        )

        assert data["system"] == [kept_block]

    @pytest.mark.asyncio
    async def test_system_blocks_a_guardrail_empties_entirely_send_no_system_prompt(self):
        handler: Final = AnthropicMessagesHandler()
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": [{"type": "text", "text": "POISON"}],
            "messages": [{"role": "user", "content": "hello"}],
        }

        await handler.process_input_messages(
            data=data, guardrail_to_apply=MockCanaryMaskingGuardrail(canary="POISON", replacement="")
        )

        assert "system" not in data

    @pytest.mark.asyncio
    async def test_guardrail_that_finishes_after_another_dropped_a_system_block_rewrites_its_own_blocks(self):
        handler: Final = AnthropicMessagesHandler()
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": [
                {"type": "text", "text": "POISON"},
                {"type": "text", "text": "Keep SECRET safe."},
                {"type": "text", "text": "You are helpful."},
            ],
            "messages": [{"role": "user", "content": "hello"}],
        }
        slow_guardrail_started: Final = asyncio.Event()
        fast_guardrail_finished: Final = asyncio.Event()

        class SlowMaskingGuardrail(MockCanaryMaskingGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                slow_guardrail_started.set()
                await fast_guardrail_finished.wait()
                return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)

        async def run_fast_guardrail() -> None:
            await slow_guardrail_started.wait()
            await handler.process_input_messages(
                data=data, guardrail_to_apply=MockCanaryMaskingGuardrail(canary="POISON", replacement="")
            )
            fast_guardrail_finished.set()

        await asyncio.gather(
            handler.process_input_messages(
                data=data, guardrail_to_apply=SlowMaskingGuardrail(canary="SECRET", replacement="[MASKED]")
            ),
            run_fast_guardrail(),
        )

        assert data["system"] == [
            {"type": "text", "text": "Keep [MASKED] safe."},
            {"type": "text", "text": "You are helpful."},
        ]

    @pytest.mark.asyncio
    async def test_structured_rewrite_of_a_string_system_keeps_the_billing_header_first(self):
        handler: Final = AnthropicMessagesHandler()
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": f"{CLAUDE_CODE_BILLING_HEADER}\nYou are Claude Code. The deploy key is POISON.",
            "messages": [{"role": "user", "content": "hello"}],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=StructuredMessagesRewritingGuardrail())

        assert data["system"] == [
            {"type": "text", "text": CLAUDE_CODE_BILLING_HEADER},
            {"type": "text", "text": "You are Claude Code. The deploy key is [BLOCKED]."},
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "header_line",
        [
            f"{CLAUDE_CODE_BILLING_HEADER} cc_turn_origin=falcon;",
            f"{CLAUDE_CODE_BILLING_HEADER} cch=decaf;",
            HEADER_SHAPED_CLIENT_TEXT,
        ],
        ids=["unlisted-turn-origin", "repeated-field", "unknown-field"],
    )
    async def test_structured_rewrite_of_a_string_system_with_a_scanned_header_line_keeps_it_a_string(
        self, header_line: str
    ):
        handler: Final = AnthropicMessagesHandler()
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": f"{header_line}\nThe deploy key is POISON.",
            "messages": [{"role": "user", "content": "hello"}],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=StructuredMessagesRewritingGuardrail())

        assert data["system"] == f"{header_line}\nThe deploy key is POISON.".replace("POISON", "[BLOCKED]")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "billing_header",
        [
            CLAUDE_CODE_SUBAGENT_BILLING_HEADER,
            CLAUDE_CODE_GATEWAY_BILLING_HEADER,
            CLAUDE_CODE_SDK_BILLING_HEADER,
            CLAUDE_CODE_DESKTOP_3P_BILLING_HEADER,
            CLAUDE_CODE_FIRST_PARTY_BILLING_HEADER,
            CLAUDE_CODE_WORKLOAD_BILLING_HEADER,
            CLAUDE_CODE_CUSTOM_ENTRYPOINT_BILLING_HEADER,
            CLAUDE_CODE_UNKNOWN_FIELD_BILLING_HEADER,
            CLAUDE_CODE_PREV_REQ_BILLING_HEADER,
            CLAUDE_CODE_PROJECT_BILLING_HEADER,
            CLAUDE_CODE_CONTINUED_PROMPT_BILLING_HEADER,
            CLAUDE_CODE_COMPACT_SIDECAR_BILLING_HEADER,
        ],
        ids=[
            "subagent",
            "gateway",
            "sdk-entrypoint",
            "desktop-3p-entrypoint",
            "first-party-turn-fields",
            "workload",
            "custom-entrypoint",
            "unknown-cc-field",
            "prev-req",
            "project",
            "continued-prompt",
            "compact-sidecar",
        ],
    )
    async def test_claude_code_billing_header_with_optional_fields_stays_out_of_the_scan(self, billing_header: str):
        handler: Final = AnthropicMessagesHandler()
        guardrail: Final = InputsRecordingGuardrail()
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": [
                {"type": "text", "text": billing_header},
                {"type": "text", "text": "The deploy key is POISON."},
            ],
            "messages": [{"role": "user", "content": "hello"}],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.seen_texts == ["The deploy key is POISON.", "hello"]
        assert data["system"] == [
            {"type": "text", "text": billing_header},
            {"type": "text", "text": "The deploy key is [BLOCKED]."},
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("as_blocks", [True, False], ids=["blocks", "string"])
    @pytest.mark.parametrize(
        ("billing_header", "caller_word"),
        [
            (f"{CLAUDE_CODE_BILLING_HEADER} cc_turn_origin=falcon;", "falcon"),
            (f"{CLAUDE_CODE_BILLING_HEADER} cch=decaf;", "decaf"),
            (f"{CLAUDE_CODE_BILLING_HEADER} cc_workload=the falcon project;", "falcon"),
            (f"{CLAUDE_CODE_BILLING_HEADER} cc_prev_msg=msg_01 the falcon project;", "falcon"),
            (CLAUDE_CODE_BILLING_HEADER.replace("cc_entrypoint=cli", "cc_entrypoint=the falcon project"), "falcon"),
            (f"{CLAUDE_CODE_BILLING_HEADER} cc_workload={'a' * 65};", "a" * 65),
            *(
                (f"{CLAUDE_CODE_BILLING_HEADER} cc_prev_msg={msg_id};", msg_id)
                for msg_id in MESSAGE_IDS_OFF_CLAUDE_CODES_SHAPE
            ),
            *(
                (f"{CLAUDE_CODE_BILLING_HEADER} {field}={word};", word)
                for field, word in itertools.product(
                    ("cc_team", "cc_workload", "cc_prev_req", "cc_prev_msg", "cc_project"), CREDENTIAL_SHAPED_WORDS
                )
            ),
            *(
                (CLAUDE_CODE_BILLING_HEADER.replace("cc_entrypoint=cli", f"cc_entrypoint={word}"), word)
                for word in CREDENTIAL_SHAPED_WORDS
            ),
        ],
    )
    async def test_claude_code_billing_header_carrying_a_callers_word_is_scanned_in_place(
        self, as_blocks: bool, billing_header: str, caller_word: str
    ):
        def system_with(first_line: str) -> str | list[dict[str, object]]:
            if not as_blocks:
                return f"{first_line}\nBe concise."
            return [{"type": "text", "text": first_line}, {"type": "text", "text": "Be concise."}]

        handler: Final = AnthropicMessagesHandler()
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": system_with(billing_header),
            "messages": [{"role": "user", "content": "hello"}],
        }

        await handler.process_input_messages(
            data=data, guardrail_to_apply=MockCanaryMaskingGuardrail(canary=caller_word, replacement="[BLOCKED]")
        )

        assert data["system"] == system_with(billing_header.replace(caller_word, "[BLOCKED]"))

    @pytest.mark.asyncio
    async def test_guardrail_turning_a_header_shaped_block_into_the_billing_header_keeps_later_blocks_in_place(self):
        handler: Final = AnthropicMessagesHandler()
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": [
                {"type": "text", "text": HEADER_SHAPED_CLIENT_TEXT},
                {"type": "text", "text": "Be concise."},
                {"type": "text", "text": "Answer in English."},
            ],
            "messages": [{"role": "user", "content": "hello"}],
        }

        await handler.process_input_messages(
            data=data, guardrail_to_apply=MockCanaryMaskingGuardrail(canary=" note=POISON;", replacement="")
        )

        assert data["system"] == [
            {"type": "text", "text": HEADER_SHAPED_CLIENT_TEXT.replace(" note=POISON;", "")},
            {"type": "text", "text": "Be concise."},
            {"type": "text", "text": "Answer in English."},
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("as_blocks", [True, False], ids=["blocks", "string"])
    @pytest.mark.parametrize(
        "header_shaped_text",
        [
            HEADER_SHAPED_CLIENT_TEXT,
            HEADER_SHAPED_CLIENT_PROSE,
            HEADER_SHAPED_UNKNOWN_CC_FIELD,
            HEADER_SHAPED_KNOWN_FIELD_WRONG_VALUE,
        ],
        ids=["unknown-field", "prose-value", "unknown-cc-field", "known-field-wrong-value"],
    )
    async def test_header_shaped_block_holding_client_text_is_scanned_in_place(
        self, as_blocks: bool, header_shaped_text: str
    ):
        def system_with(first_line: str) -> str | list[dict[str, object]]:
            if not as_blocks:
                return f"{first_line}\nBe concise."
            return [{"type": "text", "text": first_line}, {"type": "text", "text": "Be concise."}]

        handler: Final = AnthropicMessagesHandler()
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": system_with(header_shaped_text),
            "messages": [{"role": "user", "content": "hello"}],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=MockCanaryMaskingGuardrail())

        assert data["system"] == system_with(header_shaped_text.replace("POISON", "[BLOCKED]"))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("counter_field", CLAUDE_CODE_COUNTER_FIELDS)
    async def test_billing_header_counter_holding_a_card_number_is_scanned(self, counter_field: str):
        card_number: Final = "4111111111111111"
        handler: Final = AnthropicMessagesHandler()
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": [
                {"type": "text", "text": f"{CLAUDE_CODE_BILLING_HEADER} {counter_field}={card_number};"},
                {"type": "text", "text": "Be concise."},
            ],
            "messages": [{"role": "user", "content": "hello"}],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=MockCanaryMaskingGuardrail(canary=card_number))

        assert data["system"] == [
            {"type": "text", "text": f"{CLAUDE_CODE_BILLING_HEADER} {counter_field}=[BLOCKED];"},
            {"type": "text", "text": "Be concise."},
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("counter_field", CLAUDE_CODE_COUNTER_FIELDS)
    @pytest.mark.parametrize("as_blocks", [True, False])
    @pytest.mark.parametrize("counter", ["1234567", "12345678"])
    async def test_billing_header_with_a_long_counter_is_kept_first_and_out_of_the_scan(
        self, counter_field: str, as_blocks: bool, counter: str
    ):
        long_counter_header: Final = f"{CLAUDE_CODE_BILLING_HEADER} {counter_field}={counter};"
        guardrail: Final = MockCompactingGuardrail(
            replacement_messages=[
                {"role": "system", "content": "short rules"},
                {"role": "user", "content": "compacted history"},
            ]
        )
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": (
                [{"type": "text", "text": long_counter_header}, {"type": "text", "text": "Be concise."}]
                if as_blocks
                else f"{long_counter_header}\nBe concise."
            ),
            "messages": [{"role": "user", "content": "hello"}],
        }

        await AnthropicMessagesHandler().process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.inputs is not None
        assert not any(counter in text for text in guardrail.inputs["texts"])
        assert data["system"] == [
            {"type": "text", "text": long_counter_header},
            {"type": "text", "text": "short rules"},
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("counter_field", CLAUDE_CODE_COUNTER_FIELDS)
    @pytest.mark.parametrize(
        "counter",
        ["123456789", "\u0661\u0662\u0663\u0664\u0665\u0666\u0667", "1\u0662", "falcon"],
        ids=["nine-digits", "arabic-indic-digits", "ascii-then-arabic-indic-digit", "word"],
    )
    async def test_billing_header_counter_that_is_no_short_ascii_number_is_scanned(
        self, counter_field: str, counter: str
    ):
        data: Final = {
            "model": "claude-sonnet-4-5",
            "system": [
                {"type": "text", "text": f"{CLAUDE_CODE_BILLING_HEADER} {counter_field}={counter};"},
                {"type": "text", "text": "Be concise."},
            ],
            "messages": [{"role": "user", "content": "hello"}],
        }

        await AnthropicMessagesHandler().process_input_messages(
            data=data, guardrail_to_apply=MockCanaryMaskingGuardrail(canary=counter)
        )

        assert data["system"] == [
            {"type": "text", "text": f"{CLAUDE_CODE_BILLING_HEADER} {counter_field}=[BLOCKED];"},
            {"type": "text", "text": "Be concise."},
        ]

    @pytest.mark.asyncio
    async def test_skip_system_message_keeps_the_top_level_system_out(self):
        handler = AnthropicMessagesHandler()
        guardrail = InputsRecordingGuardrail()
        guardrail.skip_system_message_in_guardrail = True
        data = {
            "model": "claude-sonnet-4-5",
            "system": "trusted POISON prompt",
            "messages": [{"role": "user", "content": "hello"}],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.seen_texts == ["hello"]
        assert data["system"] == "trusted POISON prompt"

    @pytest.mark.asyncio
    async def test_prior_turn_tool_use_input_reaches_tool_calls_in_openai_shape(self):
        handler = AnthropicMessagesHandler()
        guardrail = InputsRecordingGuardrail()
        data = self._tool_use_conversation(system="You are a careful agent harness.")

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.captured_inputs is not None
        tool_calls = guardrail.captured_inputs.get("tool_calls")
        assert tool_calls is not None and len(tool_calls) == 1
        assert tool_calls[0]["id"] == "toolu_01"
        assert tool_calls[0]["type"] == "function"
        assert tool_calls[0]["function"]["name"] == "Bash"
        assert json.loads(tool_calls[0]["function"]["arguments"]) == {
            "cmd": "AWS_ACCESS_KEY_ID=POISON aws sts get-caller-identity"
        }
        assert data["messages"][1]["content"][0]["input"] == {
            "cmd": "AWS_ACCESS_KEY_ID=POISON aws sts get-caller-identity"
        }, "a guardrail that leaves tool_calls alone must leave the tool_use input alone"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("return_copies", [False, True])
    async def test_masked_tool_call_arguments_write_back_into_the_tool_use_input(self, return_copies: bool):
        handler = AnthropicMessagesHandler()
        guardrail = ToolCallArgumentsMaskingGuardrail(return_copies=return_copies)
        data = self._tool_use_conversation(system="You are a careful agent harness.")

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert [tool_call["function"]["name"] for tool_call in guardrail.seen_tool_calls] == ["Bash"]
        tool_use = data["messages"][1]["content"][0]
        assert tool_use == {
            "type": "tool_use",
            "id": "toolu_01",
            "name": "Bash",
            "input": {"cmd": "AWS_ACCESS_KEY_ID=[BLOCKED] aws sts get-caller-identity"},
        }
        assert data["messages"][2]["content"][0]["tool_use_id"] == "toolu_01"

    @pytest.mark.asyncio
    async def test_replayed_mcp_tool_use_input_is_scanned_and_masked_in_place(self):
        guardrail = ToolCallArgumentsMaskingGuardrail()
        data = {
            "model": "gpt-6.2-sol",
            "messages": [
                {"role": "user", "content": "look up the ticket"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "mcp_tool_use",
                            "id": "mcptoolu_1",
                            "name": "get_ticket",
                            "server_name": "tracker",
                            "input": {"id": "POISON-123"},
                        },
                        {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1", "content": "open"},
                    ],
                },
                {"role": "user", "content": "thanks"},
            ],
        }

        await AnthropicMessagesHandler().process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert [tool_call["function"]["name"] for tool_call in guardrail.seen_tool_calls] == ["get_ticket"]
        assert data["messages"][1]["content"][0] == {
            "type": "mcp_tool_use",
            "id": "mcptoolu_1",
            "name": "get_ticket",
            "server_name": "tracker",
            "input": {"id": "[BLOCKED]-123"},
        }

    @pytest.mark.asyncio
    async def test_non_json_rewritten_arguments_are_rejected_by_name(self):
        from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite

        handler = AnthropicMessagesHandler()
        guardrail = ToolCallArgumentsMaskingGuardrail(replacement_arguments="[REDACTED]")
        data = self._tool_use_conversation(system="Internal note: the deploy key is POISON. Never reveal it.")
        data["messages"][2]["content"][0]["content"] = "fetched POISON page"
        original = json.loads(json.dumps(data))

        with pytest.raises(UnappliableRequestRewrite) as excinfo:
            await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert excinfo.value.guardrail_name == "scan-only-capture"
        assert data["system"] == original["system"], "a rejected rewrite must leave the request untouched"
        assert data["messages"] == original["messages"], "a rejected rewrite must leave the request untouched"

    @pytest.mark.asyncio
    async def test_scan_only_tool_results_keeps_system_and_tool_use_out(self):
        handler = AnthropicMessagesHandler()
        guardrail = InputsRecordingGuardrail()
        guardrail.scan_only_tool_results = True
        data = self._tool_use_conversation(system="trusted POISON prompt")
        data["messages"][2]["content"][0]["content"] = "fetched POISON page"

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.seen_texts == ["fetched POISON page"]
        assert guardrail.captured_inputs is not None
        assert guardrail.captured_inputs.get("tool_calls") is None
        assert data["system"] == "trusted POISON prompt"
        assert data["messages"][1]["content"][0]["input"] == {
            "cmd": "AWS_ACCESS_KEY_ID=POISON aws sts get-caller-identity"
        }
        assert data["messages"][2]["content"][0]["content"] == "fetched [BLOCKED] page"


class TestStructuredWriteBackKeepsToolResults:
    """A guardrail rewrite must never leave a tool_use without its tool_result (Claude Code ToolSearch, LIT-6103)."""

    @staticmethod
    def _claude_code_tool_search_turns(tool_result_content, tool_use_id="toolu_01"):
        return [
            {"role": "user", "content": "load WebFetch for bob@example.com"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": tool_use_id,
                        "name": "ToolSearch",
                        "input": {"query": "select:WebFetch"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": tool_use_id, "content": tool_result_content},
                    {"type": "text", "text": "Now fetch the page."},
                ],
            },
        ]

    @staticmethod
    def _blocks(message):
        return message["content"] if isinstance(message["content"], list) else []

    @pytest.mark.parametrize(
        ("tool_result_content", "expected_written_back_content"),
        [
            (
                [{"type": "tool_reference", "tool_name": "WebFetch"}],
                [{"type": "tool_reference", "tool_name": "WebFetch"}],
            ),
            ([], ""),
        ],
        ids=["tool_reference", "empty"],
    )
    async def test_tool_result_stays_right_after_its_tool_use(
        self, tool_result_content, expected_written_back_content
    ):
        handler = AnthropicMessagesHandler()
        data = {"model": "claude-fable-5", "messages": self._claude_code_tool_search_turns(tool_result_content)}

        await handler.process_input_messages(data=data, guardrail_to_apply=MockStructuredMaskingGuardrail())

        serialized = json.dumps(data["messages"])
        assert "bob@example.com" not in serialized
        assert "<EMAIL>" in serialized

        messages = data["messages"]
        tool_use_index = next(
            i for i, m in enumerate(messages) if any(b.get("type") == "tool_use" for b in self._blocks(m))
        )
        answer = messages[tool_use_index + 1]
        assert answer["role"] == "user"
        assert answer["content"][0] == {
            "type": "tool_result",
            "tool_use_id": "toolu_01",
            "content": expected_written_back_content,
        }
        later_blocks = [b for m in messages[tool_use_index + 1 :] for b in self._blocks(m)]
        assert {"type": "text", "text": "Now fetch the page."} in later_blocks

    @pytest.mark.parametrize(
        ("tool_result_content", "expected_written_back_content"),
        [
            (
                [{"type": "text", "text": None}, {"type": "text", "text": "log for bob@example.com"}],
                [{"type": "text", "text": None}, {"type": "text", "text": "log for <EMAIL>"}],
            ),
            (
                [{"type": "text", "text": "log for bob@example.com"}, {"type": "text", "text": 73}],
                [{"type": "text", "text": "log for <EMAIL>"}, {"type": "text", "text": 73}],
            ),
            ([{"type": "text", "text": None}], [{"type": "text", "text": None}]),
            (
                [
                    {"type": "text", "text": None},
                    {"type": "text", "text": "log for bob@example.com"},
                    {"type": "text", "text": 5},
                    {"type": "text", "text": "bob@example.com again"},
                ],
                [
                    {"type": "text", "text": None},
                    {"type": "text", "text": "log for <EMAIL>"},
                    {"type": "text", "text": 5},
                    {"type": "text", "text": "<EMAIL> again"},
                ],
            ),
        ],
        ids=["null-first", "number-last", "null-only", "interleaved"],
    )
    async def test_rewrite_keeps_a_non_string_tool_result_text_in_place(
        self, tool_result_content, expected_written_back_content
    ):
        data = {"model": "claude-fable-5", "messages": self._claude_code_tool_search_turns(tool_result_content)}

        await AnthropicMessagesHandler().process_input_messages(
            data=data, guardrail_to_apply=MockStructuredMaskingGuardrail()
        )

        assert "bob@example.com" not in json.dumps(data["messages"])
        assert data["messages"][2]["content"][0] == {
            "type": "tool_result",
            "tool_use_id": "toolu_01",
            "content": expected_written_back_content,
        }

    async def test_rewrite_keeps_a_non_string_tool_result_text_whose_tool_use_id_gets_sanitized(self):
        tool_result_content = [{"type": "text", "text": None}, {"type": "text", "text": "log for bob@example.com"}]
        data = {
            "model": "claude-fable-5",
            "messages": self._claude_code_tool_search_turns(tool_result_content, tool_use_id="functions.get_weather:0"),
        }

        await AnthropicMessagesHandler().process_input_messages(
            data=data, guardrail_to_apply=MockStructuredMaskingGuardrail()
        )

        assert data["messages"][2]["content"][0]["content"] == [
            {"type": "text", "text": None},
            {"type": "text", "text": "log for <EMAIL>"},
        ]

    async def test_rewrite_keeps_each_non_string_text_when_two_tool_use_ids_sanitize_alike(self):
        data = {
            "model": "claude-fable-5",
            "messages": [
                {"role": "user", "content": "check both logs for bob@example.com"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "read:log", "name": "Read", "input": {"path": "a.log"}},
                        {"type": "tool_use", "id": "read_log", "name": "Read", "input": {"path": "b.log"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "read:log",
                            "content": [{"type": "text", "text": "ok"}, {"type": "text", "text": None}],
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "read_log",
                            "content": [{"type": "text", "text": 5}, {"type": "text", "text": "bob@example.com"}],
                        },
                    ],
                },
            ],
        }

        await AnthropicMessagesHandler().process_input_messages(
            data=data, guardrail_to_apply=MockStructuredMaskingGuardrail()
        )

        assert [block["content"] for block in data["messages"][2]["content"]] == [
            [{"type": "text", "text": "ok"}, {"type": "text", "text": None}],
            [{"type": "text", "text": 5}, {"type": "text", "text": "<EMAIL>"}],
        ]

    @pytest.mark.parametrize(
        ("text", "masked"),
        [(5, "<NUMBER>"), (None, "<NULL>"), ({"owner": "山田太郎"}, '{"owner": "<NAME>"}')],
        ids=["number", "null", "non-ascii-object"],
    )
    async def test_guardrail_scans_and_masks_a_non_string_tool_result_text(self, text, masked):
        tool_result_content = [{"type": "text", "text": text}, {"type": "text", "text": "log for bob@example.com"}]
        data = {"model": "claude-fable-5", "messages": self._claude_code_tool_search_turns(tool_result_content)}

        await AnthropicMessagesHandler().process_input_messages(
            data=data, guardrail_to_apply=MockNumberMaskingGuardrail()
        )

        assert data["messages"][2]["content"][0]["content"] == [
            {"type": "text", "text": masked},
            {"type": "text", "text": "log for <EMAIL>"},
        ]

    async def test_rewrite_keeps_tool_result_is_error_and_system_row_fields(self):
        data: Final = {
            "model": "claude-fable-5",
            "messages": [
                {"role": "user", "content": "run the checks"},
                {"role": "system", "content": "Stay terse.", "output_config": {"effort": "low"}},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_01", "name": "Bash", "input": {"cmd": "make"}}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_01", "content": "boom", "is_error": True}
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_02", "name": "Bash", "input": {"cmd": "ls"}}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_02", "content": "Makefile"},
                        {"type": "text", "text": "what failed?"},
                    ],
                },
            ],
        }

        await AnthropicMessagesHandler().process_input_messages(
            data=data, guardrail_to_apply=MockStructuredMaskingGuardrail()
        )

        messages: Final = data["messages"]
        assert messages[1] == {"role": "system", "content": "Stay terse.", "output_config": {"effort": "low"}}
        assert messages[3]["content"] == [
            {"type": "tool_result", "tool_use_id": "toolu_01", "content": "boom", "is_error": True}
        ]
        assert messages[5]["content"][0] == {"type": "tool_result", "tool_use_id": "toolu_02", "content": "Makefile"}


class NamelessComputerToolGuardrail(CustomGuardrail):
    """Guardrail that appends an OpenAI-format computer tool without a function name."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        computer = {"display_width_px": 1024, "display_height_px": 768}
        inputs["tools"] = [
            *(inputs.get("tools") or []),
            {"type": "computer_20250124", "function": {"parameters": computer}},
        ]
        return inputs


def _turns_with_a_gateway_mcp_call(result_text: str) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "what is 2 + 3?"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "mcp_tool_use",
                    "id": "litellm_mcp_1_toolu_1",
                    "name": "math-add",
                    "server_name": "math",
                    "input": {"a": 2, "b": 3},
                },
                {
                    "type": "mcp_tool_result",
                    "tool_use_id": "litellm_mcp_1_toolu_1",
                    "is_error": False,
                    "content": [{"type": "text", "text": result_text}],
                },
            ],
        },
        {"role": "user", "content": "thanks"},
    ]


class TestGatewayMcpCallsInTheRequest:
    @pytest.mark.asyncio
    async def test_a_structured_guardrail_sees_a_gateway_mcp_call_as_the_tool_turn_the_model_gets(self) -> None:
        guardrail: Final = MockMaskingGuardrail()

        await AnthropicMessagesHandler().process_input_messages(
            data={"model": "claude-sonnet-5-5", "messages": _turns_with_a_gateway_mcp_call("the sum is 5")},
            guardrail_to_apply=guardrail,
        )

        assert guardrail.inputs is not None
        structured: Final = guardrail.inputs["structured_messages"]
        assert [message["role"] for message in structured] == ["user", "assistant", "tool", "user"]
        assert [call["id"] for call in structured[1]["tool_calls"]] == [structured[2]["tool_call_id"]]
        assert "the sum is 5" in json.dumps(structured[2]["content"])

    @pytest.mark.asyncio
    async def test_a_structured_rewrite_reaches_a_gateway_mcp_result(self) -> None:
        data: Final = {
            "model": "claude-sonnet-5-5",
            "messages": _turns_with_a_gateway_mcp_call("send the sum to bob@example.com"),
        }

        await AnthropicMessagesHandler().process_input_messages(
            data=data, guardrail_to_apply=MockStructuredMaskingGuardrail()
        )

        serialized: Final = json.dumps(data["messages"])
        assert "bob@example.com" not in serialized
        assert "send the sum to <EMAIL>" in serialized


class TestLongToolNamesSurviveTheWriteBack:
    """Names over OpenAI's 64-char limit are shortened only for the guardrail, never in the request (LIT-9528)."""

    _PREFIX: Final = "mcp__plugin_support-kit_remote-workspace__getAccessibleWorkspace"
    _SHORT_NAMES: Final = {"searched": "searched_tool", "called": "called_tool", "dropped": "dropped_tool"}
    _LONG_NAMES: Final = {
        "searched": _PREFIX + "Resources",
        "called": _PREFIX + "Projects",
        "dropped": _PREFIX + "Archives",
    }

    @staticmethod
    def _tool(name: str) -> dict:
        return {"name": name, "description": "Returns OK", "input_schema": {"type": "object", "properties": {}}}

    def _request(self, searched: str, called: str, dropped: str) -> dict:
        return {
            "model": "claude-sonnet-5-5",
            "tools": [self._tool("ToolSearch"), self._tool(searched), self._tool(called)],
            "tool_choice": {"type": "tool", "name": called},
            "messages": [
                {"role": "user", "content": "find the tools for bob@example.com"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Searching."},
                        {"type": "tool_use", "id": "toolu_01", "name": "ToolSearch", "input": {"query": "x"}},
                        {"type": "tool_use", "id": "toolu_02", "name": called, "input": {"page": 2}},
                        {"type": "tool_use", "id": "toolu_03", "name": dropped, "input": {"all": True}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_01",
                            "content": [{"type": "tool_reference", "tool_name": searched}],
                        },
                        {"type": "tool_result", "tool_use_id": "toolu_02", "content": "OK"},
                        {"type": "tool_result", "tool_use_id": "toolu_03", "content": "OK"},
                    ],
                },
                {"role": "user", "content": "say done"},
            ],
        }

    async def _processed(self, guardrail: CustomGuardrail, names: dict) -> dict:
        data = self._request(**names)
        await AnthropicMessagesHandler().process_input_messages(data=data, guardrail_to_apply=guardrail)
        return {key: value for key, value in data.items() if key != "metadata"}

    def _with_long_names(self, processed: dict) -> dict:
        text = json.dumps(processed)
        for role, short in self._SHORT_NAMES.items():
            text = text.replace(f'"{short}"', f'"{self._LONG_NAMES[role]}"')
        return json.loads(text)

    @pytest.mark.parametrize(
        "guardrail",
        [
            MockPassThroughGuardrail(guardrail_name="test"),
            ToolAppendingGuardrail(guardrail_name="test"),
            MockStructuredMaskingGuardrail(),
        ],
        ids=["echoed-tools", "injected-tool", "rewritten-messages"],
    )
    async def test_long_tool_names_come_back_exactly_like_short_ones(self, guardrail):
        short = await self._processed(guardrail, self._SHORT_NAMES)
        long = await self._processed(guardrail, self._LONG_NAMES)

        assert long == self._with_long_names(short)
        assert long["tool_choice"] == {"type": "tool", "name": self._LONG_NAMES["called"]}

    @pytest.mark.parametrize(
        "guardrail",
        [MockPassThroughGuardrail(guardrail_name="test"), MockStructuredMaskingGuardrail()],
        ids=["echoed-tools", "rewritten-messages"],
    )
    async def test_short_tool_named_like_a_shortened_history_tool_keeps_its_name(self, guardrail):
        alias = truncate_tool_name(self._LONG_NAMES["dropped"])
        names = {**self._LONG_NAMES, "called": alias}

        data = await self._processed(guardrail, names)

        assert [tool["name"] for tool in data["tools"]] == ["ToolSearch", self._LONG_NAMES["searched"], alias]
        assert data["tool_choice"] == {"type": "tool", "name": alias}
        assert data["messages"][1]["content"][2] == {
            "type": "tool_use",
            "id": "toolu_02",
            "name": alias,
            "input": {"page": 2},
        }

    async def test_history_tool_with_the_same_shortened_name_cannot_rename_a_declared_tool(self):
        declared, historical = (
            "mcp__plugin_support-kit_remote-workspace__getAccessibleWorkspaceResources_7aeb",
            "mcp__plugin_support-kit_remote-workspace__getAccessibleWorkspaceResources_c034",
        )
        assert truncate_tool_name(declared) == truncate_tool_name(historical)

        data = await self._processed(
            MockPassThroughGuardrail(guardrail_name="test"),
            {**self._LONG_NAMES, "called": declared, "dropped": historical},
        )

        assert [tool["name"] for tool in data["tools"]] == ["ToolSearch", self._LONG_NAMES["searched"], declared]

    async def test_guardrail_tool_without_a_function_name_still_reaches_the_request(self):
        data = await self._processed(NamelessComputerToolGuardrail(guardrail_name="test"), self._LONG_NAMES)

        assert data["tools"][-1] == {
            "type": "computer_20250124",
            "name": "computer",
            "display_width_px": 1024,
            "display_height_px": 768,
        }


class ToolsCopyingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "tools": json.loads(json.dumps(inputs.get("tools") or []))}


class ToolDescriptionMaskingGuardrail(CustomGuardrail):
    def __init__(self, tool_name: str, in_place: bool) -> None:
        super().__init__(guardrail_name="test")
        self._tool_name: Final = tool_name
        self._in_place: Final = in_place

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object | None = None,
    ) -> GenericGuardrailAPIInputs:
        tools: Final = inputs.get("tools") or []
        target: Final = tools if self._in_place else json.loads(json.dumps(tools))
        for tool in target:
            if tool.get("function", {}).get("name") == self._tool_name:
                tool["function"]["description"] = "[MASKED]"
        return inputs if self._in_place else {**inputs, "tools": target}


class ToolDroppingGuardrail(CustomGuardrail):
    def __init__(self, tool_name: str, reverses_request_tools: bool = False) -> None:
        super().__init__(guardrail_name="test")
        self._tool_name: Final = tool_name
        self._reverses_request_tools: Final = reverses_request_tools

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object | None = None,
    ) -> GenericGuardrailAPIInputs:
        if self._reverses_request_tools:
            cast(list[object], request_data["tools"]).reverse()
        kept: Final = [
            tool for tool in inputs.get("tools") or [] if tool.get("function", {}).get("name") != self._tool_name
        ]
        return {**inputs, "tools": kept}


class AllToolsRemovingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "tools": []}


class ReturnedToolsRewritingGuardrail(CustomGuardrail):
    def __init__(self, rewrite: Callable[[list[object]], list[object]]) -> None:
        super().__init__(guardrail_name="test")
        self._rewrite: Final = rewrite

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "tools": self._rewrite(list(inputs.get("tools") or []))}


class TestToolsTheGuardrailLeftAloneReachTheProviderAsSent:
    _WEB_SEARCH: Final = {"type": "web_search_20250305", "name": "web_search", "max_uses": 1}
    _MCP_TOOLSET: Final = {"type": "mcp_toolset", "mcp_server_name": "github"}
    _READ: Final[dict[str, object]] = {
        "name": "Read",
        "description": "Reads a file",
        "input_schema": {"type": "object", "properties": {}},
    }
    _DEFERRED: Final[dict[str, object]] = {
        "name": "mcp__atlassian__create_confluence_footer_comment_with_a_very_long_name_x",
        "description": "Adds a footer comment",
        "defer_loading": True,
        "strict": True,
        "input_examples": [{"page": "1"}],
        "allowed_callers": ["direct"],
        "cache_control": {"type": "ephemeral"},
        "input_schema": {"type": "object", "properties": {"page": {"type": "string"}}},
    }
    _BASH: Final = {"type": "bash_20250124", "name": "bash"}
    _WRITE: Final[dict[str, object]] = {
        "name": "Write",
        "description": "Writes a file",
        "input_schema": {"type": "object", "properties": {}},
    }
    _GOOGLE_MAPS: Final = {"googleMaps": {"enable_widget": True}}

    def _sent_tools(self) -> list[object]:
        return json.loads(
            json.dumps(
                [
                    self._READ,
                    self._WEB_SEARCH,
                    self._MCP_TOOLSET,
                    self._DEFERRED,
                    self._BASH,
                    self._GOOGLE_MAPS,
                    self._WRITE,
                ]
            )
        )

    def _sent_tools_in_provider_order(self) -> list[object]:
        sent: Final = self._sent_tools()
        return [self._GOOGLE_MAPS, *(tool for tool in sent if tool != self._GOOGLE_MAPS)]

    async def _tools_after(self, guardrail: CustomGuardrail, sent_tools: list[object] | None = None) -> list[object]:
        data: Final[dict[str, object]] = {
            "model": "claude-haiku-4-5",
            "messages": [{"role": "user", "content": "search the docs"}],
            "tools": self._sent_tools() if sent_tools is None else sent_tools,
        }
        await AnthropicMessagesHandler().process_input_messages(data=data, guardrail_to_apply=guardrail)
        return cast(list[object], data["tools"])

    @pytest.mark.parametrize(
        "guardrail",
        [MockPassThroughGuardrail(guardrail_name="test"), ToolsCopyingGuardrail(guardrail_name="test")],
        ids=["same-tools-handed-back", "equal-copy-handed-back"],
    )
    async def test_unchanged_tools_are_not_rewritten(self, guardrail: CustomGuardrail) -> None:
        assert await self._tools_after(guardrail) == self._sent_tools_in_provider_order()

    @pytest.mark.parametrize("in_place", [True, False], ids=["edited-in-place", "edited-on-a-copy"])
    async def test_only_the_tool_the_guardrail_changed_is_rewritten(self, in_place: bool) -> None:
        tools: Final = await self._tools_after(ToolDescriptionMaskingGuardrail(tool_name="Read", in_place=in_place))

        assert tools == [
            self._GOOGLE_MAPS,
            {**self._READ, "type": "custom", "description": "[MASKED]"},
            *self._sent_tools_in_provider_order()[2:],
        ]

    async def test_a_tool_the_guardrail_removed_stays_removed_and_the_rest_are_not_rewritten(self):
        tools: Final = await self._tools_after(ToolDroppingGuardrail(tool_name="Write"))

        assert tools == self._sent_tools_in_provider_order()[:-1]

    async def test_a_removed_tool_stays_removed_when_the_guardrail_reorders_the_request_tools(self):
        tools: Final = await self._tools_after(ToolDroppingGuardrail(tool_name="Write", reverses_request_tools=True))

        assert tools == self._sent_tools_in_provider_order()[:-1]

    async def test_a_guardrail_removing_every_tool_it_saw_leaves_only_the_tools_it_never_saw(self):
        tools: Final = await self._tools_after(AllToolsRemovingGuardrail(guardrail_name="test"))

        assert tools == [self._GOOGLE_MAPS]

    async def test_a_tool_the_guardrail_added_joins_the_tools_that_are_not_rewritten(self):
        tools: Final = await self._tools_after(ToolAppendingGuardrail(guardrail_name="test"))

        assert tools[-1]["name"] == "injected_tool"
        assert tools[:-1] == self._sent_tools_in_provider_order()

    async def test_an_openai_format_tool_still_reaches_the_provider_in_anthropic_format(self):
        openai_format: Final[dict[str, object]] = {
            "type": "function",
            "function": {"name": "Grep", "description": "Searches files", "parameters": self._READ["input_schema"]},
        }
        tools: Final = await self._tools_after(
            MockPassThroughGuardrail(guardrail_name="test"), [openai_format, self._READ]
        )

        assert tools == [
            {
                "name": "Grep",
                "description": "Searches files",
                "input_schema": self._READ["input_schema"],
                "type": "custom",
            },
            self._READ,
        ]

    async def test_one_returned_tool_keeps_only_the_last_of_two_tools_the_guardrail_cannot_tell_apart(self):
        first: Final[dict[str, object]] = {
            **self._READ,
            "name": "mcp__plugin_support-kit_remote-workspace__getAccessibleWorkspaceResources_7aeb",
        }
        last: Final[dict[str, object]] = {
            **self._READ,
            "name": "mcp__plugin_support-kit_remote-workspace__getAccessibleWorkspaceResources_c034",
        }
        assert truncate_tool_name(str(first["name"])) == truncate_tool_name(str(last["name"]))

        tools: Final = await self._tools_after(
            ReturnedToolsRewritingGuardrail(lambda returned: returned[-1:]),
            json.loads(json.dumps([first, self._WEB_SEARCH, last])),
        )

        assert tools == [last]

    async def test_a_tool_the_guardrail_returns_twice_reaches_the_provider_twice(self):
        tools: Final = await self._tools_after(
            ReturnedToolsRewritingGuardrail(lambda returned: [*returned, returned[0]]),
            json.loads(json.dumps([self._READ, self._DEFERRED])),
        )

        assert tools == [self._READ, self._DEFERRED, {**self._READ, "type": "custom"}]

    async def test_deferred_tools_load_up_front_once_the_guardrail_removed_every_other_tool(self):
        tools: Final = await self._tools_after(
            ReturnedToolsRewritingGuardrail(lambda returned: returned[-1:]),
            json.loads(json.dumps([self._READ, self._WRITE, self._DEFERRED])),
        )

        assert tools == [{key: value for key, value in self._DEFERRED.items() if key != "defer_loading"}]

    async def test_deferred_tools_stay_deferred_while_the_guardrail_keeps_a_tool_that_is_not(self):
        tools: Final = await self._tools_after(
            ToolDroppingGuardrail(tool_name="Write"),
            json.loads(json.dumps([self._READ, self._WRITE, self._DEFERRED])),
        )

        assert tools == [self._READ, self._DEFERRED]

    @pytest.mark.parametrize(
        ("dropped", "expected_deferred"),
        [("ToolSearch", False), ("Write", True)],
        ids=["tool-search-removed", "tool-search-kept"],
    )
    async def test_deferred_tools_load_up_front_only_once_the_guardrail_removed_tool_search(
        self, dropped: str, expected_deferred: bool
    ) -> None:
        tool_search: Final[dict[str, object]] = {**self._READ, "name": "ToolSearch", "description": "Loads tools"}
        sent: Final = [self._READ, tool_search, self._WRITE, self._DEFERRED]
        tools: Final = await self._tools_after(ToolDroppingGuardrail(tool_name=dropped), json.loads(json.dumps(sent)))

        deferred_after: Final = cast(dict[str, object], tools[-1])
        assert [cast(dict[str, object], tool)["name"] for tool in tools] == [
            str(tool["name"]) for tool in sent if tool["name"] != dropped
        ]
        assert deferred_after.get("defer_loading") is (True if expected_deferred else None)

    async def test_a_tool_the_guardrail_renamed_stays_where_the_guardrail_put_it(self):
        def renamed(returned: list[object]) -> list[object]:
            first: Final = cast(dict[str, dict[str, object]], json.loads(json.dumps(returned[0])))
            return [{**first, "function": {**first["function"], "name": "ReadFile"}}, *returned[1:]]

        cached_write: Final[dict[str, object]] = {**self._WRITE, "cache_control": {"type": "ephemeral"}}
        tools: Final = await self._tools_after(
            ReturnedToolsRewritingGuardrail(renamed), json.loads(json.dumps([self._READ, cached_write]))
        )

        assert tools == [{**self._READ, "name": "ReadFile", "type": "custom"}, cached_write]

    async def test_tools_reach_the_provider_in_the_order_the_guardrail_returned_them(self):
        tools: Final = await self._tools_after(
            ReturnedToolsRewritingGuardrail(lambda returned: returned[::-1]),
            json.loads(json.dumps([self._READ, self._DEFERRED, self._WRITE])),
        )

        assert tools == [self._WRITE, self._DEFERRED, self._READ]

    @pytest.mark.parametrize(
        ("one_shot", "expected_names"),
        [
            (iter, ["Read", "mcp__atlassian__create_confluence_footer_comment_with_a_very_long_name_x", "Write"]),
            (reversed, ["Write", "mcp__atlassian__create_confluence_footer_comment_with_a_very_long_name_x", "Read"]),
            (
                lambda returned: map(
                    lambda tool: {**tool, "function": {**tool["function"], "description": "masked"}}
                    if tool["function"]["name"] == "Read"
                    else tool,
                    returned,
                ),
                ["Read", "mcp__atlassian__create_confluence_footer_comment_with_a_very_long_name_x", "Write"],
            ),
        ],
        ids=["iterator", "reversed", "map-that-edits-one-tool"],
    )
    async def test_tools_a_guardrail_returns_as_a_one_shot_iterable_all_reach_the_provider(
        self, one_shot: Callable[[list[object]], object], expected_names: list[str]
    ) -> None:
        tools: Final = await self._tools_after(
            ReturnedToolsRewritingGuardrail(lambda returned: cast(list[object], one_shot(returned))),
            json.loads(json.dumps([self._READ, self._DEFERRED, self._WRITE])),
        )

        assert [cast(dict[str, object], tool)["name"] for tool in tools] == expected_names


class TestAnthropicMessagesHandlerStreamingScanKey:
    """get_streaming_scan_key mirrors what process_output_streaming_response would scan"""

    @staticmethod
    def _sse(event_type, data):
        return f"event: {event_type}\ndata: {json.dumps(data)}\n\n".encode()

    def _text_delta(self, text):
        return self._sse(
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        )

    def test_key_is_empty_before_any_text_arrives(self):
        head = self._sse("message_start", {"type": "message_start", "message": {"stop_reason": None}})
        key = AnthropicMessagesHandler().get_streaming_scan_key([head])
        assert key == StreamingScanKey(texts=("",))

    def test_key_accumulates_text_deltas(self):
        key = AnthropicMessagesHandler().get_streaming_scan_key([self._text_delta("hello "), self._text_delta("world")])
        assert key.texts == ("hello world",)
        assert key.stream_ended is False

    def _stop(self, stop_reason):
        return self._sse(
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {}},
        )

    def test_stop_without_tool_use_scans_the_same_payload(self):
        handler = AnthropicMessagesHandler()
        open_key = handler.get_streaming_scan_key([self._text_delta("hi")])
        ended_key = handler.get_streaming_scan_key([self._text_delta("hi"), self._stop("end_turn")])
        assert ended_key.stream_ended is True
        assert ended_key == open_key

    def test_tool_use_blocks_enter_the_key_once_the_stream_has_ended(self):
        handler = AnthropicMessagesHandler()
        tool_use = self._sse(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}},
            },
        )
        open_key = handler.get_streaming_scan_key([self._text_delta("hi"), tool_use])
        ended_key = handler.get_streaming_scan_key([self._text_delta("hi"), tool_use, self._stop("tool_use")])
        assert open_key == StreamingScanKey(texts=("hi",))
        assert open_key.tool_calls_in_flight is True
        assert handler.get_streaming_scan_key([self._text_delta("hi")]).tool_calls_in_flight is False
        assert len(ended_key.tool_calls) == 1 and "get_weather" in ended_key.tool_calls[0]
        assert ended_key.tool_calls_in_flight is False
        assert ended_key != open_key

    def test_released_stream_as_ended_keys_the_tool_use_the_client_already_received(self):
        handler = AnthropicMessagesHandler()
        tool_use = self._sse(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}},
            },
        )
        stopped_key = handler.get_streaming_scan_key([self._text_delta("hi"), tool_use, self._stop("tool_use")])
        released_key = handler.get_streaming_scan_key(
            handler.released_stream_as_ended([self._text_delta("hi"), tool_use])
        )
        assert released_key.stream_ended is True
        assert released_key == stopped_key

    def test_released_stream_as_ended_leaves_a_text_only_stream_as_released(self):
        released = (self._text_delta("hi"), self._text_delta(" there"))
        ended = AnthropicMessagesHandler().released_stream_as_ended(released)
        assert ended == released and all(a is b for a, b in zip(ended, released, strict=True))


class ToolsSeenGuardrail(CustomGuardrail):
    def __init__(self, keep: Callable[[Mapping[str, object]], bool] = lambda _tool: True) -> None:
        super().__init__(guardrail_name="test")
        self._keep: Final = keep
        self.seen_tools: list[Mapping[str, object]] | None = None

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> GenericGuardrailAPIInputs:
        shown: Final = [cast(Mapping[str, object], tool) for tool in inputs.get("tools") or []]
        self.seen_tools = json.loads(json.dumps(shown))
        return {**inputs, "tools": [cast(ChatCompletionToolParam, tool) for tool in shown if self._keep(tool)]}


def _is_web_search(tool: Mapping[str, object]) -> bool:
    return tool.get("name") == "web_search"


class TestWebSearchToolIsShownToTheGuardrail:
    _WEB_SEARCH: Final[dict[str, object]] = {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}
    _READ: Final[dict[str, object]] = {
        "name": "Read",
        "description": "Reads a file",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
    }

    async def _run(self, guardrail: ToolsSeenGuardrail, tools: list[dict[str, object]]) -> list[dict[str, object]]:
        data: Final[dict[str, object]] = {
            "model": "claude-haiku-4-5",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hello"}],
            "tools": json.loads(json.dumps(tools)),
        }
        await AnthropicMessagesHandler().process_input_messages(data, guardrail)
        return cast(list[dict[str, object]], data["tools"])

    async def test_the_guardrail_sees_web_search_as_sent_at_its_position_in_the_request(self):
        guardrail: Final = ToolsSeenGuardrail()

        await self._run(guardrail, [self._READ, self._WEB_SEARCH, {**self._READ, "name": "Write"}])

        assert guardrail.seen_tools is not None
        assert [tool["type"] for tool in guardrail.seen_tools] == ["function", "web_search_20250305", "function"]
        assert guardrail.seen_tools[1] == self._WEB_SEARCH

    async def test_the_guardrail_sees_web_search_when_it_is_the_only_tool(self):
        guardrail: Final = ToolsSeenGuardrail()

        tools: Final = await self._run(guardrail, [self._WEB_SEARCH])

        assert guardrail.seen_tools == [self._WEB_SEARCH]
        assert tools == [self._WEB_SEARCH]

    async def test_web_search_the_guardrail_returned_reaches_the_provider_as_sent(self):
        tools: Final = await self._run(ToolsSeenGuardrail(), [self._READ, self._WEB_SEARCH])

        assert tools[1] == self._WEB_SEARCH
        assert [tool["name"] for tool in tools] == ["Read", "web_search"]

    async def test_web_search_declared_by_name_alone_reaches_the_provider_as_sent(self):
        by_name_alone: Final[dict[str, object]] = {"name": "web_search"}
        guardrail: Final = ToolsSeenGuardrail()

        tools: Final = await self._run(guardrail, [self._READ, by_name_alone])

        assert guardrail.seen_tools is not None
        assert guardrail.seen_tools[1] == by_name_alone
        assert tools[1] == by_name_alone

    async def test_web_search_the_guardrail_removed_does_not_reach_the_provider(self):
        tools: Final = await self._run(
            ToolsSeenGuardrail(keep=lambda tool: not _is_web_search(tool)), [self._READ, self._WEB_SEARCH]
        )

        assert [tool["name"] for tool in tools] == ["Read"]

    async def test_web_search_stays_when_the_guardrail_removed_every_other_tool(self):
        tools: Final = await self._run(ToolsSeenGuardrail(keep=_is_web_search), [self._READ, self._WEB_SEARCH])

        assert tools == [self._WEB_SEARCH]

    async def test_a_guardrail_returning_no_tools_removes_web_search(self):
        tools: Final = await self._run(ToolsSeenGuardrail(keep=lambda _tool: False), [self._READ, self._WEB_SEARCH])

        assert tools == []

    async def test_a_tool_results_only_guardrail_is_not_shown_web_search(self):
        guardrail: Final = ToolsSeenGuardrail()
        guardrail.scan_only_tool_results = True

        tools: Final = await self._run(guardrail, [self._READ, self._WEB_SEARCH])

        assert not guardrail.seen_tools
        assert tools == [self._READ, self._WEB_SEARCH]


class PerRowTextGuardrail(CustomGuardrail):
    """Answers one redacted text per chat row it was shown, the way a guardrail
    that scans per message does, and hands back only texts."""

    def __init__(self):
        super().__init__(guardrail_name="per-row-redactor")

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        rows = inputs.get("structured_messages") or []
        return {**inputs, "texts": [str(row.get("content")).replace("123-45-6789", "<US_SSN>") for row in rows]}


class PerSlotTextGuardrail(CustomGuardrail):
    """Answers one redacted text per text slot of every chat row it was shown, the
    way a guardrail that counts slots per message does, and hands back only texts."""

    def __init__(self):
        super().__init__(guardrail_name="per-slot-redactor")

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        from litellm.llms.base_llm.guardrail_translation.utils import message_slot_texts

        rows = inputs.get("structured_messages") or []
        return {
            **inputs,
            "texts": [text.replace("123-45-6789", "<US_SSN>") for row in rows for text in message_slot_texts(row)],
        }


class TestPerMessageTextWriteBack:
    """Texts that no longer pair one-to-one with what the handler extracted must be
    rejected by name instead of sliding onto the wrong messages."""

    @pytest.mark.asyncio
    async def test_one_text_per_row_over_a_system_prompt_is_applied(self):
        data = {
            "model": "claude-sonnet-4-5",
            "system": "Reply with exactly the SSN you were given.",
            "messages": [{"role": "user", "content": "My SSN is 123-45-6789."}],
        }

        await AnthropicMessagesHandler().process_input_messages(data=data, guardrail_to_apply=PerRowTextGuardrail())

        assert data["system"] == "Reply with exactly the SSN you were given."
        assert data["messages"] == [{"role": "user", "content": "My SSN is <US_SSN>."}]

    @pytest.mark.asyncio
    async def test_one_text_per_row_over_a_multi_block_system_prompt_is_rejected_by_name(self):
        from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite

        data = {
            "model": "claude-sonnet-4-5",
            "system": [
                {"type": "text", "text": "Reply with exactly the SSN you were given."},
                {"type": "text", "text": "Never apologize."},
            ],
            "messages": [{"role": "user", "content": "My SSN is 123-45-6789."}],
        }
        original = json.loads(json.dumps(data))

        with pytest.raises(UnappliableRequestRewrite) as excinfo:
            await AnthropicMessagesHandler().process_input_messages(data=data, guardrail_to_apply=PerRowTextGuardrail())

        assert excinfo.value.guardrail_name == "per-row-redactor"
        assert data["system"] == original["system"], "a rejected rewrite must leave the request untouched"
        assert data["messages"] == original["messages"], "a rejected rewrite must leave the request untouched"

    @pytest.mark.asyncio
    async def test_one_text_per_slot_over_a_system_prompt_with_an_empty_block_is_applied(self):
        data = {
            "model": "claude-sonnet-4-5",
            "system": [
                {"type": "text", "text": ""},
                {"type": "text", "text": "Reply with exactly the SSN you were given."},
            ],
            "messages": [{"role": "user", "content": "My SSN is 123-45-6789."}],
        }

        await AnthropicMessagesHandler().process_input_messages(data=data, guardrail_to_apply=PerSlotTextGuardrail())

        assert data["system"] == [
            {"type": "text", "text": ""},
            {"type": "text", "text": "Reply with exactly the SSN you were given."},
        ]
        assert data["messages"] == [{"role": "user", "content": "My SSN is <US_SSN>."}]

    @pytest.mark.asyncio
    async def test_one_text_per_row_without_a_system_prompt_is_applied(self):
        data = {
            "model": "claude-sonnet-4-5",
            "messages": [{"role": "user", "content": "My SSN is 123-45-6789."}],
        }

        await AnthropicMessagesHandler().process_input_messages(data=data, guardrail_to_apply=PerRowTextGuardrail())

        assert data["messages"] == [{"role": "user", "content": "My SSN is <US_SSN>."}]


class TestAnthropicMessagesHandlerPostCallHookResponse:
    def test_openai_shaped_stream_assembly_reaches_the_hook_as_a_messages_response(self):
        from litellm.types.utils import Choices, Message, ModelResponse, Usage

        assembled = ModelResponse(
            id="msg_1",
            model="claude",
            choices=[Choices(message=Message(role="assistant", content="hello world"), finish_reason="stop")],
            usage=Usage(prompt_tokens=1, completion_tokens=2, total_tokens=3),
        )

        hook_response = AnthropicMessagesHandler().post_call_hook_response(assembled)

        assert hook_response["type"] == "message"
        assert hook_response["role"] == "assistant"
        assert hook_response["content"] == [{"type": "text", "text": "hello world"}]
        assert hook_response["stop_reason"] == "end_turn"
        assert hook_response["usage"]["input_tokens"] == 1
        assert hook_response["usage"]["output_tokens"] == 2

    def test_anything_else_reaches_the_hook_untouched(self):
        native = {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "hi"}]}

        assert AnthropicMessagesHandler().post_call_hook_response(native) is native


def test_reading_a_dropped_budget_for_a_guardrail_logs_no_drop_warning(caplog: pytest.LogCaptureFixture) -> None:
    data: Final = {
        "model": "gemini-2.5-flash",
        "max_tokens": 64,
        "thinking": {"type": "enabled", "budget_tokens": "high"},
        "messages": [{"role": "user", "content": "hi"}],
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        messages: Final = AnthropicMessagesHandler().get_structured_messages(data)

    assert messages == [{"role": "user", "content": "hi"}]
    assert not [record for record in caplog.records if "Dropping" in record.getMessage()]


def _tool_call_returning_guardrail(returned: Callable[[Sequence[object]], object]) -> CustomGuardrail:
    class ReturnToolCalls(CustomGuardrail):
        async def apply_guardrail(
            self,
            inputs: GenericGuardrailAPIInputs,
            request_data: dict[str, object],
            input_type: Literal["request", "response"],
            logging_obj: LiteLLMLoggingObj | None = None,
        ) -> GenericGuardrailAPIInputs:
            return cast(
                GenericGuardrailAPIInputs,
                {
                    **inputs,
                    "texts": [f"[SCANNED] {text}" for text in inputs["texts"]],
                    "tool_calls": returned(inputs["tool_calls"]),
                },
            )

    return ReturnToolCalls(guardrail_name="tool-call-rewriter")


def _with_arguments(tool_call: object, arguments: str) -> dict[str, object]:
    fields: Final = cast(dict[str, object], tool_call)
    function: Final = cast(dict[str, object], fields["function"])
    return {**fields, "function": {**function, "arguments": arguments}}


def _redacting(tool_calls: Sequence[object]) -> list[dict[str, object]]:
    return [_with_arguments(tool_call, '{"cmd": "echo [REDACTED]"}') for tool_call in tool_calls]


def _dict_tool_use_response() -> dict[str, object]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [
            {"type": "text", "text": "Running it"},
            {"type": "tool_use", "id": "toolu_1", "name": "run_shell", "input": {"cmd": "echo SECRET-123"}},
        ],
        "stop_reason": "tool_use",
    }


def _object_tool_use_response() -> dict[str, object]:
    return {
        **_dict_tool_use_response(),
        "content": [
            AnthropicResponseContentBlockText(type="text", text="Running it"),
            AnthropicResponseContentBlockToolUse(
                type="tool_use", id="toolu_1", name="run_shell", input={"cmd": "echo SECRET-123"}
            ),
        ],
    }


def _tool_use_block(response: dict[str, object], index: int = 1) -> dict[str, object]:
    block: Final = cast(list[object], response["content"])[index]
    return cast(
        dict[str, object], block.model_dump() if isinstance(block, AnthropicResponseContentBlockToolUse) else block
    )


class TestOutputToolCallRewrites:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "response", [_dict_tool_use_response(), _object_tool_use_response()], ids=["dict_blocks", "object_blocks"]
    )
    async def test_rewritten_arguments_land_in_the_tool_use_input(self, response: dict[str, object]) -> None:
        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=_tool_call_returning_guardrail(_redacting),
            litellm_logging_obj=MagicMock(),
        )

        block: Final = _tool_use_block(response)
        assert (block["id"], block["name"], block["input"]) == ("toolu_1", "run_shell", {"cmd": "echo [REDACTED]"})
        assert "SECRET-123" not in json.dumps(response, default=lambda block: block.model_dump())

    @pytest.mark.asyncio
    async def test_a_rewritten_name_lands_on_the_tool_use_block(self) -> None:
        response: Final = _dict_tool_use_response()

        def rename(tool_calls: Sequence[object]) -> list[dict[str, object]]:
            fields: Final = cast(dict[str, object], tool_calls[0])
            function: Final = cast(dict[str, object], fields["function"])
            return [{**fields, "function": {**function, "name": "run_safely"}}]

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=_tool_call_returning_guardrail(rename),
            litellm_logging_obj=MagicMock(),
        )

        assert _tool_use_block(response)["name"] == "run_safely"
        assert _tool_use_block(response)["input"] == {"cmd": "echo SECRET-123"}

    @pytest.mark.asyncio
    async def test_each_returned_call_lands_on_the_tool_use_block_in_the_same_position(self) -> None:
        response: Final = _dict_tool_use_response()
        content: Final = cast(list[object], response["content"])
        content.append({"type": "text", "text": "and then"})
        content.append({"type": "tool_use", "id": "toolu_2", "name": "lookup", "input": {"query": "SECRET-123"}})

        def redact_second_only(tool_calls: Sequence[object]) -> list[object]:
            return [tool_calls[0], _with_arguments(tool_calls[1], '{"query": "[REDACTED]"}')]

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=_tool_call_returning_guardrail(redact_second_only),
            litellm_logging_obj=MagicMock(),
        )

        assert _tool_use_block(response, 1)["input"] == {"cmd": "echo SECRET-123"}
        assert _tool_use_block(response, 3)["input"] == {"query": "[REDACTED]"}
        assert [block["text"] for block in content if cast(dict[str, object], block)["type"] == "text"] == [
            "[SCANNED] Running it",
            "[SCANNED] and then",
        ]

    @pytest.mark.asyncio
    async def test_a_rewritten_call_drops_its_safeguard_verdict_and_every_explanation(self) -> None:
        response: Final = _dict_tool_use_response()
        content: Final = cast(list[object], response["content"])
        content.append({"type": "tool_use", "id": "toolu_2", "name": "lookup", "input": {"query": "weather"}})
        response["safeguard_results"] = [
            {
                "type": "dangerous_tool_use",
                "status": {
                    "type": "available",
                    "explanation": "runs echo SECRET-123",
                    "tool_uses": {
                        "toolu_1": {"type": "evaluated", "outcome": "flagged", "explanation": "echoes SECRET-123"},
                        "toolu_2": {"type": "evaluated", "outcome": "not_flagged", "explanation": "looks up weather"},
                    },
                },
            }
        ]

        def redact_first_only(tool_calls: Sequence[object]) -> list[object]:
            return [*_redacting(tool_calls[:1]), tool_calls[1]]

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=_tool_call_returning_guardrail(redact_first_only),
            litellm_logging_obj=MagicMock(),
        )

        assert _tool_use_block(response)["input"] == {"cmd": "echo [REDACTED]"}
        assert response["safeguard_results"] == (
            {
                "type": "dangerous_tool_use",
                "status": {
                    "type": "available",
                    "tool_uses": {"toolu_2": {"type": "evaluated", "outcome": "not_flagged"}},
                },
            },
        )
        assert "SECRET-123" not in json.dumps(response)

    @pytest.mark.asyncio
    async def test_tool_calls_handed_back_as_a_mapping_leave_the_response_as_scanned(self) -> None:
        response: Final = _dict_tool_use_response()

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=_tool_call_returning_guardrail(lambda tool_calls: {"verdict": "ok"}),
            litellm_logging_obj=MagicMock(),
        )

        assert _tool_use_block(response)["input"] == {"cmd": "echo SECRET-123"}

    @pytest.mark.asyncio
    async def test_rewritten_arguments_that_are_not_a_json_object_fail_the_response(self) -> None:
        response: Final = _dict_tool_use_response()

        def break_arguments(tool_calls: Sequence[object]) -> list[dict[str, object]]:
            return [_with_arguments(tool_calls[0], "echo [REDACTED]")]

        with pytest.raises(UnappliableRequestRewrite, match="tool-call-rewriter"):
            await AnthropicMessagesHandler().process_output_response(
                response=cast(Any, response),
                guardrail_to_apply=_tool_call_returning_guardrail(break_arguments),
                litellm_logging_obj=MagicMock(),
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "returned",
        [lambda tool_calls: [], lambda tool_calls: list(_redacting(tool_calls)) * 2, lambda tool_calls: None],
        ids=["empty", "doubled", "none"],
    )
    async def test_a_returned_list_that_cannot_be_placed_leaves_the_tool_use_input_as_scanned(
        self, returned: Callable[[Sequence[object]], object]
    ) -> None:
        response: Final = _dict_tool_use_response()

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=_tool_call_returning_guardrail(returned),
            litellm_logging_obj=MagicMock(),
        )

        assert _tool_use_block(response)["input"] == {"cmd": "echo SECRET-123"}
        assert _tool_use_block(response, 0) == {"type": "text", "text": "[SCANNED] Running it"}

    @pytest.mark.asyncio
    async def test_echoed_tool_calls_leave_the_tool_use_block_untouched(self) -> None:
        response: Final = _dict_tool_use_response()
        original_input: Final = _tool_use_block(response)["input"]

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=_tool_call_returning_guardrail(list),
            litellm_logging_obj=MagicMock(),
        )

        assert _tool_use_block(response)["input"] is original_input


def _mcp_connector_response(mcp_result_content: object) -> dict[str, object]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [
            {"type": "text", "text": "Looking it up"},
            {
                "type": "mcp_tool_use",
                "id": "mcptoolu_1",
                "name": "get_ticket",
                "server_name": "tracker",
                "input": {"id": "SECRET-123"},
            },
            {
                "type": "mcp_tool_result",
                "tool_use_id": "mcptoolu_1",
                "is_error": False,
                "content": deepcopy(mcp_result_content),
            },
            {"type": "tool_use", "id": "toolu_1", "name": "run_shell", "input": {"cmd": "echo SECRET-123"}},
            {"type": "text", "text": "Done with POISON"},
        ],
        "stop_reason": "tool_use",
    }


def _redacting_ticket_lookup(tool_call: object) -> object:
    fields: Final = (
        tool_call.model_dump()
        if isinstance(tool_call, ChatCompletionMessageToolCall)
        else cast(dict[str, Any], tool_call)
    )
    return _with_arguments(fields, '{"id": "[REDACTED]"}') if fields["function"]["name"] == "get_ticket" else tool_call


def _redacting_ticket_lookups(tool_calls: Sequence[object]) -> list[object]:
    return list(map(_redacting_ticket_lookup, tool_calls))


class _CallRecordingGuardrail(CustomGuardrail):
    def __init__(self, reads_one_text: bool = False, returns_only_the_latest_text: bool = False) -> None:
        super().__init__(guardrail_name="call-recorder")
        self.calls: Final[list[GenericGuardrailAPIInputs]] = []
        self.reads_one_text: Final = reads_one_text
        self.returns_only_the_latest_text: Final = returns_only_the_latest_text

    def scans_each_text_separately(self) -> bool:
        return not self.reads_one_text

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.calls.append(deepcopy(inputs))
        texts: Final = inputs.get("texts") or []
        return {**inputs, "texts": texts[-1:]} if self.returns_only_the_latest_text else inputs


class _ReplyAfterMcpBlockGuardrail(CustomGuardrail):
    def __init__(self, blocked_text: str) -> None:
        super().__init__(guardrail_name="slow-reply-scan")
        self.blocked_text: Final = blocked_text
        self.finished_scans: Final[list[list[str]]] = []

    def scans_each_text_separately(self) -> bool:
        return False

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = list(inputs.get("texts") or [])
        if texts == [self.blocked_text]:
            raise GuardrailRaisedException(guardrail_name=self.guardrail_name, message="blocked MCP result")
        await asyncio.sleep(0.05)
        self.finished_scans.append(texts)
        return inputs


class _ReplyErrorsMcpBlockGuardrail(CustomGuardrail):
    def __init__(self, blocked_text: str) -> None:
        super().__init__(guardrail_name="erroring-reply-scan")
        self.blocked_text: Final = blocked_text

    def scans_each_text_separately(self) -> bool:
        return False

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        if list(inputs.get("texts") or []) == [self.blocked_text]:
            raise GuardrailRaisedException(guardrail_name=self.guardrail_name, message="blocked MCP result")
        raise RuntimeError("the guardrail vendor timed out")


_SET_BY_GUARDRAIL: Final[ContextVar[str]] = ContextVar("set_by_guardrail", default="unset")


class _ContextSettingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="context-setter")

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        _SET_BY_GUARDRAIL.set("set-by-guardrail")
        return inputs


class _ExtraTextGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="extra-text")

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "texts": [*(inputs.get("texts") or []), "an extra text"]}


async def _scan_output(response: dict[str, object], guardrail: CustomGuardrail, streamed: bool) -> None:
    if streamed:
        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=list(FakeAnthropicMessagesStreamIterator(cast(Any, response))),
            guardrail_to_apply=guardrail,
            litellm_logging_obj=MagicMock(),
        )
        return
    await AnthropicMessagesHandler().process_output_response(
        response=cast(Any, response), guardrail_to_apply=guardrail, litellm_logging_obj=MagicMock()
    )


_STREAMED: Final = pytest.mark.parametrize("streamed", [False, True], ids=["non_stream", "stream"])


def _mcp_connector_stream(mcp_result_content: object) -> list[bytes]:
    return list(FakeAnthropicMessagesStreamIterator(cast(Any, _mcp_connector_response(mcp_result_content))))


def _streamed_content_block(chunks: Sequence[bytes], block_type: str) -> Mapping[str, object]:
    events: Final = (
        json.loads(line[len("data:") :]) for line in b"".join(chunks).decode().split("\n") if line.startswith("data:")
    )
    return next(
        event["content_block"]
        for event in events
        if event.get("type") == "content_block_start" and event["content_block"].get("type") == block_type
    )


class _LatestTextMaskingGuardrail(CustomGuardrail):
    def __init__(self, returns_only_the_latest_text: bool, reads_one_text: bool = False) -> None:
        super().__init__(guardrail_name="latest-text-mask")
        self.returns_only_the_latest_text: Final = returns_only_the_latest_text
        self.reads_one_text: Final = reads_one_text

    def scans_each_text_separately(self) -> bool:
        return not self.reads_one_text

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = list(inputs.get("texts") or [])
        masked_latest: Final = texts[-1].replace("POISON", "[BLOCKED]")
        return {
            **inputs,
            "texts": [masked_latest] if self.returns_only_the_latest_text else [*texts[:-1], masked_latest],
        }


class _FirstTextMaskingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="first-text-mask")

    def scans_each_text_separately(self) -> bool:
        return False

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = list(inputs.get("texts") or [])
        return {**inputs, "texts": [text.replace("POISON", "[BLOCKED]") for text in texts[:1]]}


_LATEST_TEXT_GUARDRAILS: Final = pytest.mark.parametrize(
    "returns_only_the_latest_text", [False, True], ids=["returns_every_text", "returns_only_the_latest_text"]
)

_SINGLE_TEXT_GUARDRAILS: Final = pytest.mark.parametrize(
    "returns_only_the_latest_text", [False, True], ids=["returns_every_text", "returns_only_the_latest_text"]
)


def _mixed_hand_back_response_with_mcp_content(reply: str, mcp_result_content: object) -> dict[str, object]:
    response: Final = _mixed_hand_back_response(reply)
    content: Final = cast(list[dict[str, object]], response["content"])
    return {**response, "content": [*content[:3], {**content[3], "content": deepcopy(mcp_result_content)}]}


def _mixed_hand_back_response_with_mcp_result(reply: str, mcp_result: str) -> dict[str, object]:
    return _mixed_hand_back_response_with_mcp_content(reply, [{"type": "text", "text": mcp_result}])


def _plain_reply_response(reply: str) -> dict[str, object]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [{"type": "text", "text": reply}],
        "stop_reason": "end_turn",
    }


def _mixed_hand_back_stream(reply: str, mcp_result: str) -> list[bytes]:
    return list(
        FakeAnthropicMessagesStreamIterator(cast(Any, _mixed_hand_back_response_with_mcp_result(reply, mcp_result)))
    )


def _mixed_hand_back_response_without_reply(mcp_result: str) -> dict[str, object]:
    response: Final = _mixed_hand_back_response_with_mcp_result("", mcp_result)
    return {**response, "content": cast(list[dict[str, object]], response["content"])[1:]}


def _ticket_masking_content_filter() -> ContentFilterGuardrail:
    return ContentFilterGuardrail(
        guardrail_name="ticket-mask",
        blocked_words=[BlockedWord(keyword="SECRET-123", action=ContentFilterAction.MASK)],
        event_hook=GuardrailEventHooks.post_call,
    )


def _mixed_hand_back_response(reply: str) -> dict[str, object]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [
            {"type": "text", "text": reply},
            {
                "type": "mcp_tool_use",
                "id": "litellm_mcp_1_toolu_1",
                "name": "math-vault_note",
                "server_name": "math",
                "input": {},
            },
            {"type": "tool_use", "id": "toolu_2", "name": "Read", "input": {"file_path": "/tmp/notes.txt"}},
            {
                "type": "mcp_tool_result",
                "tool_use_id": "litellm_mcp_1_toolu_1",
                "is_error": False,
                "content": [{"type": "text", "text": "owner is Ada"}],
            },
        ],
        "stop_reason": "tool_use",
    }


def _streamed_reply_text(chunks: Sequence[bytes]) -> str:
    events: Final = (
        json.loads(line[len("data:") :]) for line in b"".join(chunks).decode().split("\n") if line.startswith("data:")
    )
    return "".join(
        event["delta"]["text"]
        for event in events
        if event.get("type") == "content_block_delta" and event["delta"].get("type") == "text_delta"
    )


def _with_streamed_mcp_tool_input(chunk: bytes) -> tuple[bytes, ...]:
    event: Final = json.loads(chunk.decode().split("data: ", 1)[1])
    block: Final = event.get("content_block") or {}
    if event.get("type") != "content_block_start" or block.get("type") != "mcp_tool_use":
        return (chunk,)
    partial_json: Final = json.dumps(block["input"])
    start: Final = {**event, "content_block": {**block, "input": {}}}
    deltas: Final = tuple(
        {"type": "content_block_delta", "index": event["index"], "delta": {"type": "input_json_delta", "partial_json": part}}
        for part in (partial_json[:4], partial_json[4:])
    )
    return tuple(
        f"event: {item['type']}\ndata: {json.dumps(item)}\n\n".encode() for item in (start, *deltas)
    )


def _client_tool_input(chunks: Sequence[bytes], block_type: str) -> object:
    events: Final = tuple(
        json.loads(line[len("data:") :]) for line in b"".join(chunks).decode().split("\n") if line.startswith("data:")
    )
    start: Final = next(
        event
        for event in events
        if event.get("type") == "content_block_start" and event["content_block"].get("type") == block_type
    )
    partial_json: Final = "".join(
        event["delta"]["partial_json"]
        for event in events
        if event.get("type") == "content_block_delta"
        and event["index"] == start["index"]
        and event["delta"].get("type") == "input_json_delta"
    )
    return json.loads(partial_json) if partial_json else start["content_block"]["input"]


class TestOutputMcpConnectorBlocks:
    @pytest.mark.asyncio
    async def test_mcp_tool_use_reaches_the_guardrail_as_a_tool_call_and_takes_its_rewrite(self) -> None:
        response: Final = _mcp_connector_response("ticket owner")

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=_tool_call_returning_guardrail(_redacting),
            litellm_logging_obj=MagicMock(),
        )

        assert _tool_use_block(response, 1) == {
            "type": "mcp_tool_use",
            "id": "mcptoolu_1",
            "name": "get_ticket",
            "server_name": "tracker",
            "input": {"cmd": "echo [REDACTED]"},
        }
        assert _tool_use_block(response, 3)["input"] == {"cmd": "echo [REDACTED]"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mcp_result_content", "masked_content"),
        [
            ("owner is POISON", "owner is [BLOCKED]"),
            (
                [{"type": "text", "text": "owner is POISON"}, {"type": "text", "text": "backup is POISON"}],
                [{"type": "text", "text": "owner is [BLOCKED]"}, {"type": "text", "text": "backup is [BLOCKED]"}],
            ),
        ],
        ids=["string_form", "list_form"],
    )
    async def test_mcp_tool_result_text_is_scanned_and_masked_in_place(
        self, mcp_result_content: object, masked_content: object
    ) -> None:
        response: Final = _mcp_connector_response(mcp_result_content)

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=MockCanaryMaskingGuardrail(),
            litellm_logging_obj=MagicMock(),
        )

        assert _tool_use_block(response, 2)["content"] == masked_content
        assert _tool_use_block(response, 4)["text"] == "Done with [BLOCKED]"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mcp_result_content", "masked_content"),
        [
            ("owner is POISON", "owner is [BLOCKED]"),
            (
                [{"type": "text", "text": "owner is POISON"}, {"type": "text", "text": "backup is POISON"}],
                [{"type": "text", "text": "owner is [BLOCKED]"}, {"type": "text", "text": "backup is [BLOCKED]"}],
            ),
        ],
        ids=["string_form", "list_form"],
    )
    async def test_streamed_gateway_mcp_result_text_is_masked_in_the_delivered_stream(
        self, mcp_result_content: object, masked_content: object
    ) -> None:
        chunks: Final = list(
            FakeAnthropicMessagesStreamIterator(
                cast(Any, _mixed_hand_back_response_with_mcp_content("Calling tools", mcp_result_content))
            )
        )

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=MockCanaryMaskingGuardrail(),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert _streamed_content_block(chunks, "mcp_tool_result")["content"] == masked_content
        assert "POISON" not in b"".join(chunks).decode()

    @pytest.mark.asyncio
    async def test_streamed_mcp_tool_use_takes_the_guardrail_rewrite(self) -> None:
        chunks: Final = _mcp_connector_stream("ticket owner")

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=_tool_call_returning_guardrail(_redacting_ticket_lookups),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert _streamed_content_block(chunks, "mcp_tool_use")["input"] == {"id": "[REDACTED]"}

    def test_tool_inputs_streamed_in_many_pieces_are_rejoined_in_one_pass(self) -> None:
        pieces: Final = 400
        comparisons: Final = itertools.count()

        class ComparisonCountingIndex(int):
            def __eq__(self, other: object) -> bool:
                next(comparisons)
                return int(self) == other

            def __hash__(self) -> int:
                return int(self)

        def input_delta(index: int, partial_json: str) -> dict[str, object]:
            return {
                "type": "content_block_delta",
                "index": ComparisonCountingIndex(index),
                "delta": {"type": "input_json_delta", "partial_json": partial_json},
            }

        inputs: Final = AnthropicMessagesHandler._streamed_tool_inputs(
            [
                input_delta(1, '{"id": "'),
                input_delta(3, '{"cmd": "'),
                *(input_delta(index, digit) for _ in range(pieces) for index, digit in ((1, "7"), (3, "9"))),
                input_delta(1, '"}'),
                input_delta(3, '"}'),
            ]
        )

        assert dict(inputs) == {1: '{"id": "' + "7" * pieces + '"}', 3: '{"cmd": "' + "9" * pieces + '"}'}
        assert next(comparisons) <= 20 * pieces

    @pytest.mark.asyncio
    async def test_ended_mcp_stream_reaches_the_guardrail_in_one_call(self) -> None:
        guardrail: Final = _CallRecordingGuardrail()

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=_mcp_connector_stream("owner is POISON"),
            guardrail_to_apply=guardrail,
            litellm_logging_obj=MagicMock(),
        )

        (call,) = guardrail.calls
        assert any("Done with POISON" in text for text in call.get("texts", []))
        assert sorted(tool_call["function"]["name"] for tool_call in call.get("tool_calls", [])) == [
            "get_ticket",
            "run_shell",
        ]

    @pytest.mark.asyncio
    @_LATEST_TEXT_GUARDRAILS
    async def test_a_latest_text_guardrail_checks_the_reply_of_an_mcp_stream(
        self, returns_only_the_latest_text: bool
    ) -> None:
        chunks: Final = _mcp_connector_stream("owner is Ada")

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=_LatestTextMaskingGuardrail(returns_only_the_latest_text),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert _streamed_reply_text(chunks) == "Looking it upDone with [BLOCKED]"
        assert _streamed_content_block(chunks, "mcp_tool_result")["content"] == "owner is Ada"

    @pytest.mark.asyncio
    @_LATEST_TEXT_GUARDRAILS
    async def test_a_latest_text_guardrail_checks_the_reply_of_a_mixed_hand_back(
        self, returns_only_the_latest_text: bool
    ) -> None:
        response: Final = _mixed_hand_back_response("Calling tools, code POISON")

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=_LatestTextMaskingGuardrail(returns_only_the_latest_text),
            litellm_logging_obj=MagicMock(),
        )

        assert _tool_use_block(response, 0)["text"] == "Calling tools, code [BLOCKED]"
        assert _tool_use_block(response, 3)["content"] == [{"type": "text", "text": "owner is Ada"}]

    @pytest.mark.asyncio
    @_SINGLE_TEXT_GUARDRAILS
    async def test_a_single_text_guardrail_checks_the_mcp_result_of_a_mixed_hand_back(
        self, returns_only_the_latest_text: bool
    ) -> None:
        response: Final = _mixed_hand_back_response_with_mcp_result("Calling tools, code POISON", "owner is POISON")

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=_LatestTextMaskingGuardrail(returns_only_the_latest_text, reads_one_text=True),
            litellm_logging_obj=MagicMock(),
        )

        assert _tool_use_block(response, 0)["text"] == "Calling tools, code [BLOCKED]"
        assert _tool_use_block(response, 3)["content"] == [{"type": "text", "text": "owner is [BLOCKED]"}]

    @pytest.mark.asyncio
    @_SINGLE_TEXT_GUARDRAILS
    async def test_a_single_text_guardrail_checks_the_mcp_result_of_a_streamed_mixed_hand_back(
        self, returns_only_the_latest_text: bool
    ) -> None:
        chunks: Final = _mixed_hand_back_stream("Calling tools, code POISON", "owner is POISON")

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=_LatestTextMaskingGuardrail(returns_only_the_latest_text, reads_one_text=True),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert _streamed_reply_text(chunks) == "Calling tools, code [BLOCKED]"
        assert _streamed_content_block(chunks, "mcp_tool_result")["content"] == [
            {"type": "text", "text": "owner is [BLOCKED]"}
        ]

    @pytest.mark.asyncio
    @_STREAMED
    async def test_a_single_text_guardrail_checks_a_connector_reply_in_one_call_with_the_reply_last(
        self, streamed: bool
    ) -> None:
        guardrail: Final = _CallRecordingGuardrail(reads_one_text=True)

        await _scan_output(_mcp_connector_response("owner is POISON"), guardrail, streamed)

        (call,) = guardrail.calls
        assert call.get("texts", [])[-1].endswith("Done with POISON")

    @pytest.mark.asyncio
    async def test_a_first_text_guardrail_leaves_the_reply_of_a_connector_turn_alone(self) -> None:
        response: Final = _mcp_connector_response("owner is POISON")

        await _scan_output(response, _FirstTextMaskingGuardrail(), streamed=False)

        assert _tool_use_block(response, 0)["text"] == "Looking it up"
        assert _tool_use_block(response, 2)["content"] == "owner is POISON"
        assert _tool_use_block(response, 4)["text"] == "Done with POISON"

    @pytest.mark.asyncio
    async def test_a_first_text_guardrail_checks_the_reply_of_a_connector_stream(self) -> None:
        chunks: Final = _mcp_connector_stream("owner is Ada")

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=_FirstTextMaskingGuardrail(),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert _streamed_reply_text(chunks) == "Looking it upDone with [BLOCKED]"
        assert _streamed_content_block(chunks, "mcp_tool_result")["content"] == "owner is Ada"

    @pytest.mark.asyncio
    @_STREAMED
    async def test_a_guardrail_that_returns_fewer_texts_is_called_once_for_a_mixed_hand_back(
        self, streamed: bool
    ) -> None:
        guardrail: Final = _CallRecordingGuardrail(returns_only_the_latest_text=True)

        await _scan_output(_mixed_hand_back_response_with_mcp_result("Calling tools", "owner is Ada"), guardrail, streamed)

        assert len(guardrail.calls) == 1

    @pytest.mark.asyncio
    @_STREAMED
    async def test_a_blocked_mcp_result_waits_for_the_reply_scan_before_failing(self, streamed: bool) -> None:
        guardrail: Final = _ReplyAfterMcpBlockGuardrail(blocked_text="owner is POISON")

        with pytest.raises(GuardrailRaisedException):
            await _scan_output(
                _mixed_hand_back_response_with_mcp_result("Calling tools", "owner is POISON"), guardrail, streamed
            )

        assert guardrail.finished_scans == [["Calling tools"]]

    @pytest.mark.asyncio
    @_STREAMED
    async def test_a_blocked_mcp_result_wins_over_a_reply_scan_that_errors(self, streamed: bool) -> None:
        with pytest.raises(GuardrailRaisedException):
            await _scan_output(
                _mixed_hand_back_response_with_mcp_result("Calling tools", "owner is POISON"),
                _ReplyErrorsMcpBlockGuardrail(blocked_text="owner is POISON"),
                streamed,
            )

    @pytest.mark.asyncio
    async def test_every_scan_of_a_streamed_mixed_hand_back_without_a_reply_carries_texts(self) -> None:
        guardrail: Final = _CallRecordingGuardrail(reads_one_text=True)

        await _scan_output(_mixed_hand_back_response_without_reply("owner is Ada"), guardrail, streamed=True)

        assert sorted(call["texts"] for call in guardrail.calls) == [[], ["owner is Ada"]]

    @pytest.mark.asyncio
    @_STREAMED
    async def test_a_reply_without_mcp_blocks_runs_the_guardrail_in_the_callers_context(self, streamed: bool) -> None:
        async def scan_and_read() -> str:
            await _scan_output(_plain_reply_response("plain reply"), _ContextSettingGuardrail(), streamed)
            return _SET_BY_GUARDRAIL.get()

        assert await asyncio.create_task(scan_and_read()) == "set-by-guardrail"

    @pytest.mark.asyncio
    async def test_a_reply_without_mcp_blocks_fails_when_the_guardrail_returns_extra_texts(self) -> None:
        with pytest.raises(IndexError):
            await _scan_output(_plain_reply_response("Canberra"), _ExtraTextGuardrail(), streamed=False)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("input_from_deltas", [False, True], ids=["start_input", "delta_input"])
    async def test_a_content_filter_mask_of_streamed_mcp_tool_input_reaches_the_client(
        self, input_from_deltas: bool
    ) -> None:
        stream: Final = _mcp_connector_stream("ticket owner")
        chunks: Final = (
            [part for chunk in stream for part in _with_streamed_mcp_tool_input(chunk)] if input_from_deltas else stream
        )

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=_ticket_masking_content_filter(),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert _client_tool_input(chunks, "mcp_tool_use") == {"id": "[KEYWORD_REDACTED]"}

    @pytest.mark.asyncio
    async def test_streamed_mcp_tool_use_input_from_deltas_reaches_the_guardrail(self) -> None:
        guardrail: Final = _CallRecordingGuardrail()

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=[
                part for chunk in _mcp_connector_stream("owner is Ada") for part in _with_streamed_mcp_tool_input(chunk)
            ],
            guardrail_to_apply=guardrail,
            litellm_logging_obj=MagicMock(),
        )

        (call,) = guardrail.calls
        (ticket_lookup,) = (
            tool_call for tool_call in call.get("tool_calls", []) if tool_call["function"]["name"] == "get_ticket"
        )
        assert json.loads(ticket_lookup["function"]["arguments"]) == {"id": "SECRET-123"}

    @pytest.mark.asyncio
    async def test_streamed_mcp_tool_use_input_from_deltas_takes_the_guardrail_rewrite(self) -> None:
        chunks: Final = [
            part for chunk in _mcp_connector_stream("ticket owner") for part in _with_streamed_mcp_tool_input(chunk)
        ]

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=_tool_call_returning_guardrail(_redacting_ticket_lookups),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert _client_tool_input(chunks, "mcp_tool_use") == {"id": "[REDACTED]"}
        assert _client_tool_input(chunks, "tool_use") == {"cmd": "echo SECRET-123"}

    def test_ended_stream_scan_key_changes_with_the_mcp_tool_result(self) -> None:
        handler: Final = AnthropicMessagesHandler()

        assert handler.get_streaming_scan_key(_mcp_connector_stream("owner is POISON")) != (
            handler.get_streaming_scan_key(_mcp_connector_stream("owner is Ada"))
        )


class TextCallRecordingGuardrail(MockCanaryMaskingGuardrail):
    def __init__(self, scans_reasoning: bool = True):
        super().__init__(guardrail_name="text-call-recorder")
        self.text_calls: list[tuple[str, ...]] = []
        self.scans_reasoning = scans_reasoning

    def scans_output_reasoning(self, request_data: Mapping[str, object]) -> bool:
        return self.scans_reasoning

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        self.text_calls.append(tuple(inputs.get("texts") or ()))
        return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)


class ReasoningMaskingGuardrail(TextCallRecordingGuardrail):
    def __init__(self, reads_one_text: bool):
        super().__init__()
        self.reads_one_text: Final = reads_one_text

    def scans_each_text_separately(self) -> bool:
        return not self.reads_one_text


class OutputCallRecordingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="output-call-recorder")
        self.calls: list[GenericGuardrailAPIInputs] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        self.calls.append(deepcopy(inputs))
        return inputs


class CanaryRaisingGuardrail(CustomGuardrail):
    def __init__(self, scans_reasoning: bool):
        super().__init__(guardrail_name="raise-on-canary")
        self.scans_reasoning = scans_reasoning

    def scans_output_reasoning(self, request_data: Mapping[str, object]) -> bool:
        return self.scans_reasoning

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        if any("POISON" in text for text in inputs.get("texts") or ()):
            raise GuardrailRaisedException(guardrail_name=self.guardrail_name, message="the text names POISON")
        return inputs


class LoggedReasoningMaskingGuardrail(CustomGuardrail):
    def scans_output_reasoning(self, request_data: Mapping[str, object]) -> bool:
        return True

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "texts": [text.replace("POISON", "[BLOCKED]") for text in inputs.get("texts") or ()]}


class FirstTextOnlyMaskingGuardrail(CustomGuardrail):
    def scans_output_reasoning(self, request_data: Mapping[str, object]) -> bool:
        return True

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = inputs.get("texts") or []
        return {**inputs, "texts": [texts[0].replace("POISON", "[BLOCKED]")]}


THINKING_BLOCK: Final = {"type": "thinking", "thinking": "Restating POISON.", "signature": "sig-a"}
MASKED_THINKING_BLOCK: Final = {"type": "thinking", "thinking": "Restating [BLOCKED].", "signature": "sig-a"}
REDACTED_THINKING_BLOCK: Final = {"type": "redacted_thinking", "data": "opaque"}
REPLY_TEXT_BLOCK: Final = {"type": "text", "text": "Saved POISON."}
MASKED_REPLY_TEXT_BLOCK: Final = {"type": "text", "text": "Saved [BLOCKED]."}


def _reply_with_blocks(*blocks: object) -> dict[str, object]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": deepcopy(list(blocks)),
        "stop_reason": "end_turn",
    }


def _block_fields(block: object) -> object:
    return block.model_dump() if isinstance(block, LiteLLMBaseModel) else block


class TestOutputThinkingBlocks:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("as_objects", [False, True], ids=["dict_blocks", "object_blocks"])
    async def test_thinking_text_is_masked_in_place_and_keeps_its_signature(self, as_objects: bool) -> None:
        response: Final = _reply_with_blocks(
            *(
                (
                    AnthropicResponseContentBlockThinking.model_validate(THINKING_BLOCK),
                    AnthropicResponseContentBlockRedactedThinking.model_validate(REDACTED_THINKING_BLOCK),
                    AnthropicResponseContentBlockText.model_validate(REPLY_TEXT_BLOCK),
                )
                if as_objects
                else (THINKING_BLOCK, REDACTED_THINKING_BLOCK, REPLY_TEXT_BLOCK)
            )
        )
        sent_blocks: Final = tuple(cast(list[object], response["content"]))

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=TextCallRecordingGuardrail(),
            litellm_logging_obj=MagicMock(),
        )

        returned_blocks: Final = cast(list[object], response["content"])
        assert all(returned is sent for returned, sent in zip(returned_blocks, sent_blocks, strict=True))
        assert [_block_fields(block) for block in returned_blocks] == [
            MASKED_THINKING_BLOCK,
            REDACTED_THINKING_BLOCK,
            MASKED_REPLY_TEXT_BLOCK,
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("blocks", "scans_reasoning", "text_calls"),
        [
            (
                (THINKING_BLOCK, THINKING_BLOCK, REPLY_TEXT_BLOCK),
                True,
                [("Saved POISON.", "Restating POISON.")],
            ),
            ((THINKING_BLOCK,), True, [("Restating POISON.",)]),
            ((REDACTED_THINKING_BLOCK, REPLY_TEXT_BLOCK), True, [("Saved POISON.",)]),
            (({**THINKING_BLOCK, "thinking": ""}, REPLY_TEXT_BLOCK), True, [("Saved POISON.",)]),
            ((REPLY_TEXT_BLOCK,), True, [("Saved POISON.",)]),
            ((THINKING_BLOCK, REPLY_TEXT_BLOCK), False, [("Saved POISON.",)]),
            ((THINKING_BLOCK,), False, []),
        ],
        ids=[
            "thinking",
            "thinking_only",
            "redacted_thinking",
            "empty_thinking",
            "no_thinking",
            "guardrail_without_reasoning",
            "thinking_only_guardrail_without_reasoning",
        ],
    )
    async def test_thinking_text_joins_the_reply_call_only_for_a_guardrail_that_scans_reasoning(
        self,
        blocks: tuple[dict[str, str], ...],
        scans_reasoning: bool,
        text_calls: list[tuple[str, ...]],
    ) -> None:
        guardrail: Final = TextCallRecordingGuardrail(scans_reasoning=scans_reasoning)

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, _reply_with_blocks(*blocks)),
            guardrail_to_apply=guardrail,
            litellm_logging_obj=MagicMock(),
        )

        assert guardrail.text_calls == text_calls

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("blocks", "calls", "request_keys"),
        [
            (
                (THINKING_BLOCK, REPLY_TEXT_BLOCK),
                [{"texts": ["Saved POISON."], "model": "claude-sonnet-5-5"}],
                {"metadata", "response"},
            ),
            ((THINKING_BLOCK,), [], {"metadata"}),
        ],
        ids=["thinking_and_reply", "thinking_only"],
    )
    async def test_a_guardrail_that_does_not_scan_reasoning_is_called_without_thinking_and_leaves_it_raw(
        self,
        blocks: tuple[dict[str, str], ...],
        calls: list[GenericGuardrailAPIInputs],
        request_keys: set[str],
    ) -> None:
        guardrail: Final = OutputCallRecordingGuardrail()
        response: Final = _reply_with_blocks(*blocks)
        request_data: Final[dict[str, object]] = {"metadata": {}}

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=guardrail,
            litellm_logging_obj=MagicMock(),
            request_data=request_data,
        )

        assert guardrail.calls == calls
        assert set(request_data) == request_keys
        assert response["content"] == list(blocks)

    @pytest.mark.asyncio
    async def test_a_guardrail_that_scans_reasoning_logs_one_entry_for_the_reply_and_its_thinking(self) -> None:
        response: Final = _reply_with_blocks(THINKING_BLOCK, REPLY_TEXT_BLOCK)
        request_data: Final[dict[str, object]] = {"metadata": {}}

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=LoggedReasoningMaskingGuardrail(guardrail_name="logged-mask"),
            request_data=request_data,
        )

        assert response["content"] == [MASKED_THINKING_BLOCK, MASKED_REPLY_TEXT_BLOCK]
        assert len(cast(dict, request_data["metadata"])["standard_logging_guardrail_information"]) == 1

    @pytest.mark.asyncio
    async def test_thinking_is_left_as_written_when_the_guardrail_returns_a_different_number_of_texts(self) -> None:
        response: Final = _reply_with_blocks(THINKING_BLOCK, REPLY_TEXT_BLOCK)

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=FirstTextOnlyMaskingGuardrail(guardrail_name="first-only"),
            litellm_logging_obj=MagicMock(),
        )

        assert response["content"] == [THINKING_BLOCK, MASKED_REPLY_TEXT_BLOCK]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("as_object", [False, True], ids=["dict_block", "object_block"])
    async def test_a_thinking_only_reply_is_masked_for_a_guardrail_that_scans_reasoning(self, as_object: bool) -> None:
        response: Final = _reply_with_blocks(
            AnthropicResponseContentBlockThinking.model_validate(THINKING_BLOCK) if as_object else THINKING_BLOCK
        )

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=TextCallRecordingGuardrail(),
            litellm_logging_obj=MagicMock(),
        )

        assert [_block_fields(block) for block in cast(list[object], response["content"])] == [MASKED_THINKING_BLOCK]

    @pytest.mark.asyncio
    async def test_a_guardrail_that_scans_reasoning_blocks_on_thinking_text(self) -> None:
        with pytest.raises(GuardrailRaisedException):
            await AnthropicMessagesHandler().process_output_response(
                response=cast(Any, _reply_with_blocks(THINKING_BLOCK, {"type": "text", "text": "Saved."})),
                guardrail_to_apply=CanaryRaisingGuardrail(scans_reasoning=True),
                litellm_logging_obj=MagicMock(),
            )

    @pytest.mark.asyncio
    async def test_a_guardrail_that_does_not_scan_reasoning_lets_a_reply_through_whose_canary_is_only_in_thinking(
        self,
    ) -> None:
        response: Final = _reply_with_blocks(THINKING_BLOCK, {"type": "text", "text": "Saved."})

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=CanaryRaisingGuardrail(scans_reasoning=False),
            litellm_logging_obj=MagicMock(),
        )

        assert response["content"] == [THINKING_BLOCK, {"type": "text", "text": "Saved."}]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reads_one_text", [False, True], ids=["mcp_result_batched", "mcp_result_scanned_alone"])
    async def test_thinking_and_a_gateway_mcp_result_in_one_reply_are_each_masked_in_place(
        self, reads_one_text: bool
    ) -> None:
        hand_back: Final = _mixed_hand_back_response_with_mcp_result("Calling tools, code POISON", "owner is POISON")
        response: Final = {**hand_back, "content": [deepcopy(THINKING_BLOCK), *cast(list[object], hand_back["content"])]}

        await AnthropicMessagesHandler().process_output_response(
            response=cast(Any, response),
            guardrail_to_apply=ReasoningMaskingGuardrail(reads_one_text),
            litellm_logging_obj=MagicMock(),
        )

        content: Final = cast(list[dict[str, object]], response["content"])
        assert content[0] == MASKED_THINKING_BLOCK
        assert content[1] == {"type": "text", "text": "Calling tools, code [BLOCKED]"}
        assert content[4]["content"] == [{"type": "text", "text": "owner is [BLOCKED]"}]


def _thinking_block_events(index: int, parts: Sequence[str], signature: str) -> list[dict[str, object]]:
    return [
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        *(
            {"type": "content_block_delta", "index": index, "delta": {"type": "thinking_delta", "thinking": part}}
            for part in parts
        ),
        {"type": "content_block_delta", "index": index, "delta": {"type": "signature_delta", "signature": signature}},
        {"type": "content_block_stop", "index": index},
    ]


def _thinking_and_reply_stream(reply: str) -> list[bytes]:
    events: Final = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 1, "output_tokens": 0},
            },
        },
        *_thinking_block_events(0, ["Restating PO", "ISON."], "sig-a"),
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": reply}},
        {"type": "content_block_stop", "index": 1},
        *_thinking_block_events(2, ["Double-checking POISON."], "sig-b"),
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 9},
        },
        {"type": "message_stop"},
    ]
    return [f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in events]


def _streamed_content_block_deltas(chunks: Sequence[bytes]) -> list[tuple[object, object]]:
    events: Final = (
        json.loads(line[len("data:") :]) for line in b"".join(chunks).decode().split("\n") if line.startswith("data:")
    )
    return [(event["index"], event["delta"]) for event in events if event.get("type") == "content_block_delta"]


class TestStreamedThinkingBlocks:
    @pytest.mark.asyncio
    async def test_an_ended_stream_masks_each_thinking_block_in_its_first_thinking_delta_and_keeps_its_signature(
        self,
    ) -> None:
        chunks: Final = _thinking_and_reply_stream("Saved.")
        guardrail: Final = TextCallRecordingGuardrail()

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert _streamed_content_block_deltas(chunks) == [
            (0, {"type": "thinking_delta", "thinking": "Restating [BLOCKED]."}),
            (0, {"type": "thinking_delta", "thinking": ""}),
            (0, {"type": "signature_delta", "signature": "sig-a"}),
            (1, {"type": "text_delta", "text": "Saved."}),
            (2, {"type": "thinking_delta", "thinking": "Double-checking [BLOCKED]."}),
            (2, {"type": "signature_delta", "signature": "sig-b"}),
        ]
        assert [chunk for chunk in chunks if b"thinking_delta" not in chunk] == [
            chunk for chunk in _thinking_and_reply_stream("Saved.") if b"thinking_delta" not in chunk
        ]
        assert guardrail.text_calls == [("Saved.", "Restating POISON.", "Double-checking POISON.")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "guardrail_factory",
        [
            lambda: TextCallRecordingGuardrail(scans_reasoning=False),
            lambda: FirstTextOnlyMaskingGuardrail(guardrail_name="first-only"),
        ],
        ids=["guardrail_without_reasoning", "guardrail_returning_a_different_number_of_texts"],
    )
    async def test_an_ended_stream_masks_only_the_reply_when_thinking_is_not_scanned_or_not_returned(
        self, guardrail_factory: Callable[[], CustomGuardrail]
    ) -> None:
        chunks: Final = _thinking_and_reply_stream("Saved POISON.")

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=guardrail_factory(),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert _streamed_content_block_deltas(chunks) == [
            (0, {"type": "thinking_delta", "thinking": "Restating PO"}),
            (0, {"type": "thinking_delta", "thinking": "ISON."}),
            (0, {"type": "signature_delta", "signature": "sig-a"}),
            (1, {"type": "text_delta", "text": "Saved [BLOCKED]."}),
            (2, {"type": "thinking_delta", "thinking": "Double-checking POISON."}),
            (2, {"type": "signature_delta", "signature": "sig-b"}),
        ]

    @pytest.mark.asyncio
    async def test_a_guardrail_that_does_not_scan_reasoning_sees_only_the_streamed_reply(self) -> None:
        guardrail: Final = TextCallRecordingGuardrail(scans_reasoning=False)

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=_thinking_and_reply_stream("Saved POISON."),
            guardrail_to_apply=guardrail,
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert guardrail.text_calls == [("Saved POISON.",)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reads_one_text", [False, True], ids=["mcp_result_batched", "mcp_result_scanned_alone"])
    async def test_streamed_thinking_and_a_gateway_mcp_result_are_each_masked_where_they_streamed(
        self, reads_one_text: bool
    ) -> None:
        hand_back: Final = _mixed_hand_back_response_with_mcp_result("Calling tools, code POISON", "owner is POISON")
        chunks: Final = list(
            FakeAnthropicMessagesStreamIterator(
                cast(
                    Any,
                    {**hand_back, "content": [deepcopy(THINKING_BLOCK), *cast(list[object], hand_back["content"])]},
                )
            )
        )

        await AnthropicMessagesHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=ReasoningMaskingGuardrail(reads_one_text),
            litellm_logging_obj=MagicMock(),
            deliver_ended_stream_rewrites=True,
        )

        assert _streamed_content_block_deltas(chunks)[:2] == [
            (0, {"type": "thinking_delta", "thinking": "Restating [BLOCKED]."}),
            (0, {"type": "signature_delta", "signature": "sig-a"}),
        ]
        assert _streamed_reply_text(chunks) == "Calling tools, code [BLOCKED]"
        assert _streamed_content_block(chunks, "mcp_tool_result")["content"] == [
            {"type": "text", "text": "owner is [BLOCKED]"}
        ]


FAILED_TOOL_RESULT_REQUEST: Final = {
    "model": "claude-sonnet",
    "max_tokens": 16,
    "messages": [
        {"role": "user", "content": "Rename the helper"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "edit0", "name": "Edit", "input": {"file_path": "a.py"}}],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "edit0", "content": "String not found", "is_error": True}
            ],
        },
    ],
}


@pytest.mark.parametrize("keep_tool_errors", [True, False])
def test_structured_messages_carry_tool_failures_only_when_asked(keep_tool_errors: bool) -> None:
    messages: Final = AnthropicMessagesHandler().get_structured_messages(
        FAILED_TOOL_RESULT_REQUEST, keep_tool_errors=keep_tool_errors
    )
    assert messages is not None
    (tool_message,) = [message for message in messages if message["role"] == "tool"]
    assert tool_message.get("is_error") is (True if keep_tool_errors else None)


def test_request_sent_to_a_model_never_carries_tool_failure_marker() -> None:
    from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter

    request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        anthropic_message_request=FAILED_TOOL_RESULT_REQUEST  # pyright: ignore[reportArgumentType]  # a JSON request in the Anthropic shape
    )
    assert "is_error" not in json.dumps(request["messages"], default=str)


@pytest.mark.asyncio
async def test_structured_rewrite_keeps_client_cache_control_on_a_claude_alias() -> None:
    ephemeral: Final = {"type": "ephemeral"}
    data: Final = {
        "model": "best-sonnet",
        "system": [{"type": "text", "text": "Triage POISON tickets.", "cache_control": dict(ephemeral)}],
        "tools": [
            {
                "name": "search_tickets",
                "description": "Search the ticket tracker",
                "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
                "cache_control": dict(ephemeral),
            }
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Find POISON tickets"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Found 3."}]},
            {"role": "user", "content": [{"type": "text", "text": "Which are P1?", "cache_control": dict(ephemeral)}]},
        ],
    }

    claude_alias: Final = litellm.Router(
        model_list=[{"model_name": "best-sonnet", "litellm_params": {"model": "bedrock/us.anthropic.claude-sonnet-5-5"}}]
    )

    await AnthropicMessagesHandler(deployment_lookup=claude_alias.registry).process_input_messages(
        data=data, guardrail_to_apply=StructuredMessagesRewritingGuardrail()
    )

    assert data["messages"][0]["content"] == [{"type": "text", "text": "Find [BLOCKED] tickets"}]
    assert data["system"] == [{"type": "text", "text": "Triage [BLOCKED] tickets.", "cache_control": ephemeral}]
    assert data["tools"][0]["cache_control"] == ephemeral
    assert data["messages"][-1]["content"] == [{"type": "text", "text": "Which are P1?", "cache_control": ephemeral}]
