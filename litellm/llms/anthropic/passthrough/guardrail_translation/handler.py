"""Guardrail translation for Anthropic ``/v1/messages`` passthrough.

``allm_passthrough_route`` can still dispatch Anthropic streams through this
handler. Native ``/v1/messages`` restore lives on the Presidio streaming path;
this handler keeps the buffered passthrough rewrite correct when that route is
used: text, thinking, and tool_use blocks stay distinct, post-call hooks always
run, and request mutations write back onto the body the provider receives.
"""

import json
from collections.abc import Mapping, Sequence
from functools import reduce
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
    anthropic_sse_started_blocks,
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
_GUARDRAIL_REWRITABLE_BODY_KEYS: Final = frozenset(("messages", "system", "tools", "tool_choice"))
_TEXT_BLOCK_TYPES: Final = frozenset(("text",))
_THINKING_BLOCK_TYPES: Final = frozenset(("thinking", "redacted_thinking"))
_TOOL_BLOCK_TYPES: Final = frozenset(("tool_use", "server_tool_use"))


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


def _nested_messages_body(data: Mapping[str, object]) -> dict[str, object] | None:
    nested: Final = data.get("data")
    if isinstance(nested, dict) and isinstance(nested.get("messages"), list):
        return nested
    return None


def _messages_body(data: dict[str, object]) -> dict[str, object] | None:
    nested: Final = _nested_messages_body(data)
    if nested is not None:
        return nested
    if isinstance(data.get("messages"), list):
        return data
    return None


def _body_level_request_data(passthrough_request: Mapping[str, object]) -> dict[str, object]:
    body: Final = as_str_mapping(passthrough_request.get("data")) or {}
    proxy_keys: Final = {key: value for key, value in passthrough_request.items() if key != "data"}
    return {**body, **proxy_keys}


def _request_data_rewrites(
    sent: Mapping[str, object], request_data: Mapping[str, object]
) -> tuple[Mapping[str, object], tuple[str, ...]]:
    return (
        {
            key: request_data[key]
            for key, value in sent.items()
            if key in request_data and request_data[key] is not value
        },
        tuple(key for key in sent if key not in request_data),
    )


def _content_blocks(response: object) -> Sequence[object]:
    mapping: Final = as_str_mapping(response)
    if mapping is None:
        return ()
    content: Final = mapping.get("content")
    return content if isinstance(content, list) else ()


def _block_mapping(block: object) -> Mapping[str, object] | None:
    return as_str_mapping(block)


def _block_type(block: object) -> str:
    mapping: Final = _block_mapping(block)
    block_type: Final = mapping.get("type") if mapping is not None else None
    return block_type if isinstance(block_type, str) else ""


def _block_text(block: object) -> str | None:
    mapping: Final = _block_mapping(block)
    if mapping is None or mapping.get("type") != "text":
        return None
    text: Final = mapping.get("text")
    return text if isinstance(text, str) else ""


def _thinking_text(block: object) -> str | None:
    mapping: Final = _block_mapping(block)
    if mapping is None or mapping.get("type") not in _THINKING_BLOCK_TYPES:
        return None
    thinking: Final = mapping.get("thinking")
    if isinstance(thinking, str):
        return thinking
    text: Final = mapping.get("text")
    return text if isinstance(text, str) else ""


def _tool_input_json(block: object) -> str | None:
    mapping: Final = _block_mapping(block)
    if mapping is None or mapping.get("type") not in _TOOL_BLOCK_TYPES:
        return None
    tool_input: Final = mapping.get("input")
    if isinstance(tool_input, str):
        return tool_input
    if tool_input is None:
        return ""
    return json.dumps(tool_input, ensure_ascii=False)


def _started_block_type(started: Mapping[int, Mapping[str, object]], block: AnthropicSseBlock) -> str:
    started_block: Final = started.get(block.index) or {}
    block_type: Final = started_block.get("type")
    if isinstance(block_type, str) and block_type:
        return block_type
    if block.tool_input:
        return "tool_use"
    return "text"


def _source_indexes_of_type(
    source_blocks: Sequence[AnthropicSseBlock],
    started: Mapping[int, Mapping[str, object]],
    block_types: frozenset[str],
) -> tuple[int, ...]:
    return tuple(
        index
        for index, block in enumerate(source_blocks)
        if _started_block_type(started, block) in block_types
    )


def _parsed_tool_input(tool_input: str) -> object:
    if not tool_input:
        return {}
    try:
        return json.loads(tool_input)
    except json.JSONDecodeError:
        return tool_input


def _anthropic_response_from_sse(
    source_chunks: Sequence[object],
    source_blocks: Sequence[AnthropicSseBlock],
    assembled: object,
) -> dict[str, object]:
    started: Final = anthropic_sse_started_blocks(source_chunks)
    assembled_mapping: Final = as_str_mapping(assembled) or {}
    content: list[dict[str, object]] = []
    for block in source_blocks:
        started_block: Final = dict(started.get(block.index) or {})
        block_type: Final = _started_block_type(started, block)
        if block_type in _TOOL_BLOCK_TYPES:
            content.append(
                {
                    **started_block,
                    "type": block_type,
                    "input": _parsed_tool_input(block.tool_input),
                }
            )
            continue
        if block_type in _THINKING_BLOCK_TYPES:
            thinking_key: Final = "thinking" if block_type == "thinking" else "data"
            content.append(
                {
                    **started_block,
                    "type": block_type,
                    thinking_key: block.text or started_block.get(thinking_key, ""),
                }
            )
            continue
        content.append({**started_block, "type": "text", "text": block.text})
    return {
        "id": assembled_mapping.get("id") or "msg_passthrough",
        "type": "message",
        "role": "assistant",
        "model": assembled_mapping.get("model") or "",
        "content": content,
        "stop_reason": assembled_mapping.get("stop_reason"),
        "usage": assembled_mapping.get("usage") or {},
    }


def _fallback_anthropic_response(source_chunks: Sequence[object], body_bytes: bytes) -> dict[str, object]:
    source_blocks: Final = anthropic_sse_blocks(source_chunks)
    if source_blocks is not None:
        return _anthropic_response_from_sse(source_chunks, source_blocks, {})
    text: Final = body_bytes.decode("utf-8", errors="replace")
    return {
        "id": "msg_passthrough",
        "type": "message",
        "role": "assistant",
        "model": "",
        "content": [{"type": "text", "text": text}],
        "stop_reason": None,
        "usage": {},
    }


def _rewrite_block(
    source: AnthropicSseBlock,
    started: Mapping[int, Mapping[str, object]],
    processed_block: object | None,
    fallback_text: str | None = None,
    fallback_tool_input: str | None = None,
) -> AnthropicSseBlock:
    block_type: Final = _started_block_type(started, source)
    if block_type in _TOOL_BLOCK_TYPES:
        tool_input: Final = fallback_tool_input if processed_block is None else _tool_input_json(processed_block)
        return AnthropicSseBlock(
            index=source.index,
            text=source.text,
            tool_input=source.tool_input if tool_input is None else tool_input,
            replaces_start_input=source.replaces_start_input
            or (tool_input is not None and tool_input != source.tool_input),
        )
    if block_type in _THINKING_BLOCK_TYPES:
        # The SSE rewriter emits ``text_delta`` for ``block.text``. Thinking
        # content lives in ``thinking_delta``, so leave those frames untouched.
        return source
    text: Final = fallback_text if processed_block is None else _block_text(processed_block)
    return AnthropicSseBlock(
        index=source.index,
        text=source.text if text is None else text,
        tool_input=source.tool_input,
        replaces_start_input=source.replaces_start_input,
    )


def _rewritten_sse_blocks(
    source_blocks: Sequence[AnthropicSseBlock],
    processed: object,
    started: Mapping[int, Mapping[str, object]],
) -> tuple[AnthropicSseBlock, ...] | None:
    processed_blocks: Final = _content_blocks(processed)
    if not processed_blocks:
        return None
    if len(processed_blocks) == len(source_blocks):
        return tuple(
            _rewrite_block(source, started, processed_block)
            for source, processed_block in zip(source_blocks, processed_blocks, strict=True)
        )

    text_blocks: Final = tuple(text for block in processed_blocks if (text := _block_text(block)) is not None)
    thinking_blocks: Final = tuple(text for block in processed_blocks if (text := _thinking_text(block)) is not None)
    tool_blocks: Final = tuple(tool for block in processed_blocks if (tool := _tool_input_json(block)) is not None)
    source_text_indexes: Final = _source_indexes_of_type(source_blocks, started, _TEXT_BLOCK_TYPES)
    source_thinking_indexes: Final = _source_indexes_of_type(source_blocks, started, _THINKING_BLOCK_TYPES)
    source_tool_indexes: Final = _source_indexes_of_type(source_blocks, started, _TOOL_BLOCK_TYPES)

    if (
        len(text_blocks) not in (0, len(source_text_indexes))
        or len(thinking_blocks) not in (0, len(source_thinking_indexes))
        or len(tool_blocks) not in (0, len(source_tool_indexes))
    ):
        if len(text_blocks) == 1 and len(source_text_indexes) > 1:
            return None
        if not text_blocks and not thinking_blocks and not tool_blocks:
            return None

    rewritten: Final = list(source_blocks)
    if len(text_blocks) == len(source_text_indexes):
        for source_index, text in zip(source_text_indexes, text_blocks, strict=True):
            rewritten[source_index] = _rewrite_block(rewritten[source_index], started, None, fallback_text=text)
    elif len(text_blocks) == 1 and len(source_text_indexes) == 1:
        rewritten[source_text_indexes[0]] = _rewrite_block(
            rewritten[source_text_indexes[0]], started, None, fallback_text=text_blocks[0]
        )
    if len(tool_blocks) == len(source_tool_indexes):
        for source_index, tool_input in zip(source_tool_indexes, tool_blocks, strict=True):
            rewritten[source_index] = _rewrite_block(
                rewritten[source_index], started, None, fallback_tool_input=tool_input
            )
    return tuple(rewritten)


def _as_anthropic_response(processed: object) -> object:
    if isinstance(processed, ModelResponse):
        try:
            return _ADAPTER.translate_openai_response_to_anthropic(processed)
        except (AttributeError, TypeError, ValueError):
            return processed
    return processed


def _pii_tokens_from_request(data: Mapping[str, object]) -> Mapping[str, str]:
    metadata: Final = data.get("metadata")
    nested: Final = data.get("data")
    nested_metadata: Final = nested.get("metadata") if isinstance(nested, dict) else None
    raw_tokens: Final = (
        metadata.get("pii_tokens")
        if isinstance(metadata, dict)
        else nested_metadata.get("pii_tokens")
        if isinstance(nested_metadata, dict)
        else None
    )
    if not isinstance(raw_tokens, dict):
        return {}
    return {
        token: original
        for token, original in raw_tokens.items()
        if isinstance(token, str) and isinstance(original, str)
    }


def _unmask_source_text_blocks(
    source_blocks: Sequence[AnthropicSseBlock],
    started: Mapping[int, Mapping[str, object]],
    data: Mapping[str, object],
) -> tuple[AnthropicSseBlock, ...]:
    pii_tokens: Final = _pii_tokens_from_request(data)
    if not pii_tokens:
        return tuple(source_blocks)
    return tuple(
        AnthropicSseBlock(
            index=block.index,
            text=reduce(lambda done, token: done.replace(token, pii_tokens[token]), pii_tokens, block.text)
            if _started_block_type(started, block) in _TEXT_BLOCK_TYPES
            else block.text,
            tool_input=block.tool_input,
            replaces_start_input=block.replaces_start_input,
        )
        for block in source_blocks
    )


def _generic_passthrough_handler() -> BaseTranslation:
    from litellm.llms.pass_through.guardrail_translation.handler import PassThroughEndpointHandler

    return PassThroughEndpointHandler()


class AnthropicPassthroughGuardrailHandler(BaseTranslation):
    @staticmethod
    def is_event_stream_content_type(content_type: str) -> bool:
        return _EVENT_STREAM_CONTENT_TYPE in content_type.lower()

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
            return await _generic_passthrough_handler().process_input_messages(
                data=data,
                guardrail_to_apply=guardrail_to_apply,
                litellm_logging_obj=litellm_logging_obj,
            )
        body: Final = _messages_body(data)
        if body is None:
            return data
        nested: Final = _nested_messages_body(data) is not None
        request_data: Final = _body_level_request_data(data) if nested else data
        body_as_sent: Final = {
            key: value
            for key, value in body.items()
            if key in _GUARDRAIL_REWRITABLE_BODY_KEYS and request_data.get(key) is value
        }
        await _MESSAGES_HANDLER.process_input_messages(
            data=body,
            guardrail_to_apply=guardrail_to_apply,
            litellm_logging_obj=litellm_logging_obj,
            request_data=request_data,
        )
        if nested:
            rewrites, dropped = _request_data_rewrites(body_as_sent, request_data)
            body.update(rewrites)
            for key in dropped:
                _ = body.pop(key, None)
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
            return await _generic_passthrough_handler().process_output_response(
                response=response,
                guardrail_to_apply=guardrail_to_apply,
                litellm_logging_obj=litellm_logging_obj,
                user_api_key_dict=user_api_key_dict,
                request_data=request_data,
            )
        if not isinstance(response, dict):
            return response
        body_request: Final = (
            _body_level_request_data(request_data)
            if request_data is not None and "data" in request_data
            else request_data
        )
        return await _MESSAGES_HANDLER.process_output_response(
            response=cast(AnthropicMessagesResponse, response),
            guardrail_to_apply=guardrail_to_apply,
            litellm_logging_obj=litellm_logging_obj,
            user_api_key_dict=user_api_key_dict,
            request_data=body_request,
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
        started: Final = anthropic_sse_started_blocks(source_chunks)
        anthropic_response: Final = (
            _anthropic_response_from_sse(source_chunks, source_blocks, assembled)
            if source_blocks is not None
            else _fallback_anthropic_response(source_chunks, body_bytes)
        )
        processed: Final = await proxy_logging_obj.post_call_success_hook(
            data=data,
            user_api_key_dict=user_api_key_dict,
            response=anthropic_response,
        )
        if source_blocks is None:
            verbose_proxy_logger.debug(
                "AnthropicPassthroughGuardrailHandler: scanned an unassembled messages stream after post-call hooks"
            )
            return body_bytes

        rewritten_blocks: Final = _rewritten_sse_blocks(source_blocks, _as_anthropic_response(processed), started)
        restored_blocks: Final = (
            rewritten_blocks
            if rewritten_blocks is not None
            else _unmask_source_text_blocks(source_blocks, started, data)
        )
        if rewritten_blocks is None:
            verbose_proxy_logger.debug(
                "AnthropicPassthroughGuardrailHandler: post-call response shape did not match the stream blocks"
            )

        rewritten_chunks: Final = anthropic_sse_chunks_rewritten(
            source_chunks, source_blocks, restored_blocks, error_data={}
        )
        return b"".join(chunk if isinstance(chunk, bytes) else str(chunk).encode() for chunk in rewritten_chunks)
