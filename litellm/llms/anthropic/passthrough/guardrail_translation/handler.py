"""Guardrail translation for Anthropic ``/v1/messages`` passthrough.

Native Anthropic deployments and ``/anthropic/v1/messages`` streams are relayed as
raw SSE. Without this handler the passthrough dispatcher skips post-call restore,
so ``output_parse_pii`` leaves placeholders in the client stream. Placeholders are
often split across ``text_delta`` events, so restore runs on the assembled block
text and is written back into the original frames.
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, Optional, cast

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.anthropic.chat.guardrail_translation.handler import AnthropicMessagesHandler
from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter
from litellm.llms.anthropic.messages.stream_assembly import assemble_anthropic_sse_stream
from litellm.llms.base_llm.guardrail_translation.base_translation import BaseTranslation
from litellm.proxy.guardrails.anthropic_sse import (
    AnthropicSseBlock,
    anthropic_sse_blocks,
    anthropic_sse_chunks_rewritten,
)
from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse
from litellm.types.utils import ModelResponse

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

_EVENT_STREAM_CONTENT_TYPE: Final = "text/event-stream"
_MESSAGES_HANDLER: Final = AnthropicMessagesHandler()
_ADAPTER: Final = LiteLLMAnthropicMessagesAdapter()


def _endpoint_path(endpoint: object) -> str:
    if not isinstance(endpoint, str):
        return ""
    return endpoint.split("?", 1)[0].strip("/")


def is_anthropic_messages_endpoint(endpoint: object) -> bool:
    """True for Anthropic Messages create, excluding token counting and batches."""
    path: Final = _endpoint_path(endpoint)
    if not path or "count_tokens" in path or "count-tokens" in path or "batches" in path:
        return False
    return path == "messages" or path == "v1/messages" or path.endswith("/v1/messages")


def _messages_body(data: Mapping[str, object]) -> dict[str, object] | None:
    nested: Final = data.get("data")
    if isinstance(nested, dict) and isinstance(nested.get("messages"), list):
        return nested
    if isinstance(data.get("messages"), list):
        return dict(data)
    return None


def _content_blocks(response: object) -> Sequence[object]:
    mapping: Final = as_str_mapping(response)
    if mapping is None:
        return ()
    content: Final = mapping.get("content")
    return content if isinstance(content, list) else ()


def _block_text(block: object) -> str | None:
    mapping: Final = as_str_mapping(block)
    if mapping is None or mapping.get("type") != "text":
        return None
    text: Final = mapping.get("text")
    return text if isinstance(text, str) else ""


def _rewritten_sse_blocks(
    source_blocks: Sequence[AnthropicSseBlock], processed: object
) -> tuple[AnthropicSseBlock, ...] | None:
    processed_blocks: Final = _content_blocks(processed)
    if len(processed_blocks) != len(source_blocks):
        text_blocks: Final = tuple(text for block in processed_blocks if (text := _block_text(block)) is not None)
        source_text_indexes: Final = tuple(
            index for index, block in enumerate(source_blocks) if block.text or not block.tool_input
        )
        if len(text_blocks) != len(source_text_indexes):
            return None
        rewritten: Final = list(source_blocks)
        for source_index, text in zip(source_text_indexes, text_blocks, strict=True):
            source: Final = rewritten[source_index]
            rewritten[source_index] = AnthropicSseBlock(
                index=source.index,
                text=text,
                tool_input=source.tool_input,
                replaces_start_input=source.replaces_start_input,
            )
        return tuple(rewritten)

    rewritten_blocks: list[AnthropicSseBlock] = []
    for source, processed_block in zip(source_blocks, processed_blocks, strict=True):
        text: Final = _block_text(processed_block)
        rewritten_blocks.append(
            source
            if text is None
            else AnthropicSseBlock(
                index=source.index,
                text=text,
                tool_input=source.tool_input,
                replaces_start_input=source.replaces_start_input,
            )
        )
    return tuple(rewritten_blocks)


def _as_anthropic_response(processed: object) -> object:
    if isinstance(processed, ModelResponse):
        return _ADAPTER.translate_openai_response_to_anthropic(processed)
    return processed


class AnthropicPassthroughGuardrailHandler(BaseTranslation):
    @staticmethod
    def is_event_stream_content_type(content_type: str) -> bool:
        return _EVENT_STREAM_CONTENT_TYPE in content_type

    @staticmethod
    def event_stream_media_type() -> str:
        return _EVENT_STREAM_CONTENT_TYPE

    @staticmethod
    def event_stream_endpoint_is_de_anonymizable(endpoint: str, model: str, body: object) -> bool:
        return is_anthropic_messages_endpoint(endpoint)

    async def process_input_messages(
        self,
        data: dict,
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> Mapping[str, object]:
        if not is_anthropic_messages_endpoint(data.get("endpoint")):
            return data
        body: Final = _messages_body(data)
        if body is None:
            return data
        await _MESSAGES_HANDLER.process_input_messages(
            data=body,
            guardrail_to_apply=guardrail_to_apply,
            litellm_logging_obj=litellm_logging_obj,
            request_data=data,
        )
        return data

    async def process_output_response(
        self,
        response: object,
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: Optional["LiteLLMLoggingObj"] = None,
        user_api_key_dict: Optional["UserAPIKeyAuth"] = None,
        request_data: dict[str, object] | None = None,
    ) -> object:
        endpoint: Final = (request_data or {}).get("endpoint", "")
        if endpoint and not is_anthropic_messages_endpoint(endpoint):
            return response
        if not isinstance(response, dict):
            return response
        return await _MESSAGES_HANDLER.process_output_response(
            response=cast(AnthropicMessagesResponse, response),
            guardrail_to_apply=guardrail_to_apply,
            litellm_logging_obj=litellm_logging_obj,
            user_api_key_dict=user_api_key_dict,
            request_data=request_data,
        )

    @staticmethod
    async def de_anonymize_event_stream(
        body_bytes: bytes,
        proxy_logging_obj: "ProxyLogging",
        user_api_key_dict: "UserAPIKeyAuth",
        data: dict[str, object],
    ) -> bytes:
        if not is_anthropic_messages_endpoint(data.get("endpoint")):
            return body_bytes

        source_chunks: Final = (body_bytes,)
        source_blocks: Final = anthropic_sse_blocks(source_chunks)
        assembled: Final = assemble_anthropic_sse_stream(source_chunks, restore_identity=True)
        if source_blocks is None or assembled is None:
            verbose_proxy_logger.debug(
                "AnthropicPassthroughGuardrailHandler: could not assemble messages stream, leaving it unmodified"
            )
            return body_bytes

        anthropic_response: Final = _ADAPTER.translate_openai_response_to_anthropic(assembled)
        processed: Final = await proxy_logging_obj.post_call_success_hook(
            data=data,
            user_api_key_dict=user_api_key_dict,
            response=anthropic_response,
        )
        rewritten_blocks: Final = _rewritten_sse_blocks(source_blocks, _as_anthropic_response(processed))
        if rewritten_blocks is None:
            verbose_proxy_logger.debug(
                "AnthropicPassthroughGuardrailHandler: post-call response shape did not match the stream blocks"
            )
            return body_bytes

        rewritten_chunks: Final = anthropic_sse_chunks_rewritten(
            source_chunks, source_blocks, rewritten_blocks, error_data={}
        )
        return b"".join(chunk if isinstance(chunk, bytes) else str(chunk).encode() for chunk in rewritten_chunks)
