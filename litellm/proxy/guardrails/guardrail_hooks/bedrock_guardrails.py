# +-------------------------------------------------------------+
#
#           Use Bedrock Guardrails for your LLM calls
#
# +-------------------------------------------------------------+
#  Thank you users! We ❤️ you! - Krrish & Ishaan

import os
import sys

sys.path.insert(0, os.path.abspath("../.."))  # Adds the parent directory to the system path
import asyncio
import contextlib
import contextvars
import copy
import json
import re
import sys
import time
from collections.abc import AsyncGenerator, AsyncIterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import accumulate, chain, groupby
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, NamedTuple, Optional, Protocol, TypeAlias, cast

import httpx
from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm._logging import redact_aws_sigv4_echoes, verbose_proxy_logger
from litellm.caching import DualCache
from litellm.constants import BEDROCK_APPLY_GUARDRAIL_CHUNK_BUDGET_CHARS
from litellm.cost.shared.guardrail_cost import (
    bedrock_guardrail_cost_by_unit,
    guardrail_cost_total,
)
from litellm.exceptions import ModifyResponseException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.api_route_to_call_types import is_responses_api_route
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    decoded_json_object,
    iter_items,
    redact_nested_match_and_regex_keys,
)
from litellm.litellm_core_utils.litellm_logging import (
    get_masked_values,
)
from litellm.llms.anthropic.chat.guardrail_translation.handler import AnthropicMessagesHandler
from litellm.llms.base_llm.guardrail_translation.utils import (
    choice_refusal,
    effective_scan_only_tool_results_for_guardrail,
    effective_skip_system_message_for_guardrail,
    effective_skip_tool_message_for_guardrail,
    message_speech_styles,
    message_with_speech_styles_as_texts,
    scoped_structured_message_indices,
)
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM, bedrock_bearer_token, run_aws_signing
from litellm.llms.bedrock.guardrail_attachments import find_request_attachments
from litellm.llms.bedrock.guardrail_tool_calls import (
    ToolCallText,
    block_texts,
    maskable_value_prefixes,
    masked_tool_calls,
    tool_call_scan_key,
    tool_call_text,
)
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_request_processing import serialize_http_exception_detail
from litellm.proxy.common_utils.sse_keepalive import keepalive_ping_has_fired
from litellm.proxy.guardrails.anthropic_sse import (
    anthropic_sse_chunks_as_scanned,
    anthropic_sse_chunks_from_response,
    anthropic_sse_error_frames,
    assemble_anthropic_sse_stream,
    is_raw_sse_stream,
    model_response_text,
)
from litellm.proxy.mcp_server.utils import MAX_STRUCTURED_CONTENT_SCAN_DEPTH
from litellm.types.guardrails import (
    BedrockChecksConfigModel,
    BedrockGuardrailOutputScope,
    BedrockGuardrailStreamingParams,
    GuardrailEventHooks,
    LitellmParams,
)
from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolCallChunk, ChatCompletionUserMessage
from litellm.types.proxy.guardrails.guardrail_hooks.bedrock_guardrails import (
    BedrockChecksMessage,
    BedrockChecksViolation,
    BedrockContentItem,
    BedrockGuardrailChecksResponse,
    BedrockGuardrailOutput,
    BedrockGuardrailQualifier,
    BedrockGuardrailResponse,
    BedrockGuardrailUsage,
    BedrockImageContent,
    BedrockImageSource,
    BedrockRequest,
    BedrockTextContent,
)
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from botocore.awsrequest import AWSPreparedRequest
    from botocore.credentials import Credentials

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.base_llm.guardrail_translation.base_translation import BaseTranslation

from litellm.types.utils import (
    CallTypes,
    CallTypesLiteral,
    Choices,
    GuardrailStatus,
    GuardrailTracingDetail,
    LLMResponseTypes,
    Message,
    ModelResponse,
    StreamingChoices,
    TextChoices,
)

GUARDRAIL_NAME: Final = "bedrock"
_BEDROCK_DYNAMIC_BODY_DENYLIST: Final = frozenset({"content", "source"})
_BEDROCK_TOO_LARGE_ERROR_SUBSTRINGS: Final = (
    "text unit",
    "maximum input size",
    "content size",
    "too long",
    "too large",
    "exceeds the maximum",
)
_BEDROCK_RATE_LIMIT_ERROR_SUBSTRINGS: Final = ("per second", "too many requests")
_BEDROCK_TEXT_UNITS_PER_SECOND_ERROR_SUBSTRING: Final = "text units per second"
_BEDROCK_APPLY_GUARDRAIL_MAX_THROTTLE_RETRIES: Final = 3
_BEDROCK_APPLY_GUARDRAIL_BASE_BACKOFF_SECONDS: Final = 0.5
_BEDROCK_WHITESPACE: Final = re.compile(r"\s")
_DECODED_JSON: Final = TypeAdapter(object)
_NO_TRACING_DETAIL: Final[GuardrailTracingDetail] = {}
_logging_only_scan_guardrail: Final[contextvars.ContextVar["BedrockGuardrail | None"]] = contextvars.ContextVar(
    "litellm_bedrock_logging_only_scan", default=None
)
# Resource-less, detect-only InvokeGuardrailChecks API (no guardrail resource required).
_BEDROCK_INVOKE_GUARDRAIL_CHECKS_PATH: Final = "/guardrail-checks/invoke"
# InvokeGuardrailChecks accepts at most 10 content blocks per message. A message with
# more text blocks is split across multiple messages so ALL content is scanned --
# never truncated (truncation would let a user hide content past the limit).
_BEDROCK_CHECKS_MAX_CONTENT_BLOCKS: Final = 10
_BEDROCK_APPLY_GUARDRAIL_MAX_IMAGES: Final = 20
_BEDROCK_CHECKS_KNOWN_KEYS: Final = frozenset({"contentFilter", "promptAttack", "sensitiveInformation"})
# Keys in a sensitiveInformation result that pinpoint the PII location. They are
# stripped before the response is handed to standard logging / telemetry so the
# detected PII span cannot be reconstructed from logs.
_BEDROCK_CHECKS_PII_LOCATION_KEYS: Final = (
    "beginOffset",
    "endOffset",
    "messageIndex",
    "contentIndex",
)

# Maps an OpenAI message content-block ``type`` to the Bedrock guardrail qualifier
# it represents, so callers can drive contextual grounding by tagging their content.
# The model response is qualified as ``guard_content`` directly by the OUTPUT builder;
# the existing ``guarded_text`` marker is intentionally left unmapped here so its
# guardrail-hook payload is unchanged by this feature.
_CONTENT_TYPE_TO_QUALIFIER: Final[dict[str, BedrockGuardrailQualifier]] = {
    "grounding_source": "grounding_source",
    "query": "query",
}

# Roles whose ``grounding_source`` blocks are trusted as reference material for the
# contextual-grounding check. Only app-authored roles qualify: ``tool``/``function``
# results and ``user`` content can carry caller- or externally-influenced text, which
# must not be graded against as if it were the application's own source material.
_GROUNDING_SOURCE_TRUSTED_ROLES: Final = frozenset({"system", "developer"})


class QualifiedTextBlock(NamedTuple):
    """A piece of message text paired with its Bedrock grounding qualifier (if any)."""

    text: str
    qualifier: BedrockGuardrailQualifier | None


class GuardrailMessageFilterResult(NamedTuple):
    payload_messages: list[AllMessageValues] | None
    original_messages: list[AllMessageValues] | None
    target_indices: list[int] | None


class BedrockContentChunkResult(NamedTuple):
    """One chunk's ApplyGuardrail response, paired with enough bookkeeping to
    reconstruct global masked-output positions once every chunk is back.

    `content` is the exact content items this chunk was called with -- needed
    so an all-clear chunk (empty `outputs`) can still contribute one unmasked
    placeholder per item it covers, keeping every later chunk's masked text
    aligned to its original global position. `fragment_group_size` is 1 for an
    ordinary chunk, and otherwise the total number of consecutive chunk results
    that together make up ONE original content item's own text (split because a
    list of length 1 could not be bisected by list length). All of them must be
    concatenated back into that one item's masked output rather than treated as
    separate items. It is a count rather than a boolean because one item can be
    bisected more than once: two levels of splitting produce four fragments for
    a single item, not two, and grouping them in fixed pairs would emit two
    outputs for one message and shift every later message's masked text.
    """

    response: BedrockGuardrailResponse
    content: tuple[BedrockContentItem, ...]
    fragment_group_size: int


@dataclass(frozen=True, slots=True)
class _TextSpan:
    start: int
    end: int


class ApplyGuardrailMessageSelection(NamedTuple):
    """Messages selected for an apply_guardrail scan + write-back metadata."""

    filtered_messages: list[AllMessageValues] | None
    # Slice of the flat `texts` list actually scanned (offset, length),
    # used to write masked content back to the right positions. None = whole list.
    scanned_slice: tuple[int, int] | None
    # True when messages were selected by their original role.
    scanned_role_subset: bool
    # True when there is nothing to scan (e.g. no user-role message).
    skip_scan: bool = False
    scanned_span: _TextSpan | None = None


def _joined_strings(texts: Sequence[object]) -> str | None:
    strings: Final = tuple(text for text in texts if isinstance(text, str))
    return "".join(strings) if len(strings) == len(texts) else None


def _redact_pii_matches(response_json: dict[str, object]) -> dict[str, object]:
    """
    Redact match-like fields from a Bedrock ApplyGuardrail JSON payload.

    Delegates to :func:`redact_nested_match_and_regex_keys` (same rules as spend
    logging). Kept as a Bedrock-module entry point for existing unit tests.
    """
    redacted: Final = redact_nested_match_and_regex_keys(response_json)
    return redacted if isinstance(redacted, dict) else response_json


def _redact_assessment_match_fields(assessments: list[dict[str, object]]) -> list[dict[str, object]]:
    """
    Redact sensitive match-like fields from blocked assessment summaries.

    This is used for customer-visible error payloads (HTTPException.detail) where
    we want to preserve policy/type/action metadata without echoing raw matched
    content.
    """
    redacted: Final = redact_nested_match_and_regex_keys(assessments)
    return redacted if isinstance(redacted, list) else assessments


def _redacted_payload(payload: object) -> object:
    if isinstance(payload, (dict, list)):
        return redact_nested_match_and_regex_keys(payload)
    return payload


_EMBEDDING_CALL_TYPES: Final = frozenset({CallTypes.embedding.value, CallTypes.aembedding.value})


def _without_image_bytes(content: Sequence[BedrockContentItem]) -> tuple[BedrockContentItem, ...]:
    return tuple(
        BedrockContentItem(
            image=BedrockImageContent(
                format=item["image"]["format"],
                source=BedrockImageSource(bytes=f"<{len(item['image']['source']['bytes'])} base64 chars>"),
            )
        )
        if "image" in item
        else item
        for item in content
    )


def bedrock_error_type(response: BedrockGuardrailResponse) -> str | None:
    error_type: Final = str((response.get("Output") or {}).get("__type", ""))
    return error_type if "Exception" in error_type else None


def _apply_guardrail_status(response: BedrockGuardrailResponse, images_sent: int) -> GuardrailStatus:
    if bedrock_error_type(response) is not None:
        return "guardrail_failed_to_respond"
    images: Final = (response.get("guardrailCoverage") or {}).get("images") or {}
    return "not_run" if images.get("guarded", 0) < images_sent else "success"


def _allowed_dynamic_body_params(params: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in params.items() if key not in _BEDROCK_DYNAMIC_BODY_DENYLIST}


def _request_messages(
    request_data: Mapping[str, object],
) -> "list[AllMessageValues] | None":  # mutable-ok: the type make_bedrock_api_request takes
    return cast(  # cast-ok: chat messages of the request body
        "list[AllMessageValues] | None", request_data.get("messages")
    )


def _response_tool_calls(response: ModelResponse) -> list[object]:  # mutable-ok: built here for the scan
    """Tool calls of every choice, the deprecated `function_call` included."""
    messages: Final = [choice.message for choice in response.choices]
    legacy_calls: Final = ({"function": message.function_call} for message in messages if message.function_call)
    return [*chain.from_iterable(message.tool_calls or [] for message in messages), *legacy_calls]


@dataclass(frozen=True, slots=True)
class _MaskAnywhere:
    pass


@dataclass(frozen=True, slots=True)
class _MaskOnlyAt:
    value_prefixes: Mapping[int, str]


_MaskPolicy: TypeAlias = _MaskAnywhere | _MaskOnlyAt
_MASK_ANYWHERE: Final = _MaskAnywhere()


def _content_text(item: BedrockContentItem) -> str | None:
    return item["text"].get("text") if "text" in item else None


def _masks_outside_policy(
    policy: _MaskPolicy, response: BedrockGuardrailResponse, content: Sequence[BedrockContentItem]
) -> bool:
    match policy:
        case _MaskAnywhere():
            return False
        case _MaskOnlyAt(value_prefixes=value_prefixes):
            if response.get("action") != "GUARDRAIL_INTERVENED":
                return False
            outputs: Final = response.get("outputs") or []
            if len(outputs) != len(content):
                return True
            return any(
                output.get("text") != _content_text(item)
                and not _keeps_prefix(output.get("text"), value_prefixes.get(index))
                for index, (output, item) in enumerate(zip(outputs, content, strict=True))
            )


def _keeps_prefix(text: str | None, prefix: str | None) -> bool:
    return text is not None and prefix is not None and text.startswith(prefix)


def _one_output_per_line(response: BedrockGuardrailResponse) -> BedrockGuardrailResponse:
    texts: Final = (output.get("text") or "" for output in response.get("outputs") or [])
    return {**response, "outputs": [BedrockGuardrailOutput(text="\n".join(texts))]}


def _surfaced_scan_error(error: Exception) -> Exception:
    verbose_proxy_logger.error("Bedrock Guardrail: Failed to apply guardrail: %s", str(error))
    return Exception(f"Bedrock guardrail failed: {error}")


def _masked_block_texts(response: BedrockGuardrailResponse, blocks: Sequence[str]) -> tuple[str, ...]:
    outputs: Final = response.get("outputs") or []
    texts: Final = (output.get("text") for output in outputs)
    return tuple(block if text is None else text for text, block in zip(texts, blocks, strict=True))


def _overridden(guardrail: object, name: str) -> bool:
    return getattr(getattr(guardrail, name, None), "__func__", None) is not getattr(BedrockGuardrail, name)


def overrides_bedrock_call(guardrail: object) -> bool:
    return _overridden(guardrail, "apply_guardrail") or _overridden(guardrail, "make_bedrock_api_request")


class _JsonResponse(Protocol):
    def json(self) -> object: ...


def _json_body(response: _JsonResponse) -> object:
    return response.json()


def _bedrock_guardrail_error_message(response: httpx.Response) -> str:
    message: Final = "Bedrock guardrail request failed"
    try:
        body: Final = _json_body(response)
    except Exception:
        text: Final = getattr(response, "text", None) or ""
        if isinstance(text, str) and text.strip():
            return text.strip()
        return message
    if isinstance(body, dict):
        if isinstance(body.get("message"), str):
            return body["message"]
        err: Final = body.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return err["message"]
        if isinstance(err, str):
            return err
    return message


class BedrockGuardrail(CustomGuardrail, BaseAWSLLM):
    # During-call must use async_moderation_hook (not unified apply_guardrail), otherwise
    # OpenAI translation always passes input_type="request" and spend/UI show PRE-CALL.
    use_native_during_call_hook: ClassVar[bool] = True

    def __init__(
        self,
        guardrailIdentifier: str | None = None,
        guardrailVersion: str | None = None,
        disable_exception_on_block: bool | None = False,
        checks: BedrockChecksConfigModel | Mapping[str, object] | None = None,
        content_filter_threshold: float | None = 0.5,
        prompt_attack_threshold: float | None = 0.5,
        pii_confidence_threshold: float | None = 0.5,
        chunk_budget_chars: int = BEDROCK_APPLY_GUARDRAIL_CHUNK_BUDGET_CHARS,
        contextual_grounding_from_messages: bool = False,
        streaming_buffer_until_moderated: bool | None = None,
        streaming_sampling_rate: int | None = None,
        streaming_end_of_stream_only: bool | None = None,
        streaming_buffer_release_on_scan: bool | None = None,
        streaming_scan_in_background: bool | None = None,
        async_handler: AsyncHTTPHandler | None = None,
        outputScope: BedrockGuardrailOutputScope | None = None,
        **kwargs,
    ):
        self.async_handler = async_handler or get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback
        )
        self._set_streaming_params(
            BedrockGuardrailStreamingParams.from_extras(
                MappingProxyType(
                    {
                        "streaming_buffer_until_moderated": streaming_buffer_until_moderated,
                        "streaming_sampling_rate": streaming_sampling_rate,
                        "streaming_end_of_stream_only": streaming_end_of_stream_only,
                        "streaming_buffer_release_on_scan": streaming_buffer_release_on_scan,
                        "streaming_scan_in_background": streaming_scan_in_background,
                    }
                )
            )
        )
        self.guardrailIdentifier = guardrailIdentifier
        self.guardrailVersion = guardrailVersion
        self.outputScope = outputScope
        self.guardrail_provider = "bedrock"
        self.chunk_budget_chars = chunk_budget_chars
        self.contextual_grounding_from_messages = contextual_grounding_from_messages
        self.experimental_use_latest_role_message_only = bool(kwargs.get("experimental_use_latest_role_message_only"))
        self.skip_unscannable_attachments: Final = kwargs.get("skip_unscannable_attachments") is True

        # Resource-less, detect-only InvokeGuardrailChecks mode. Present `checks`
        # routes the guardrail to InvokeGuardrailChecks; absent => ApplyGuardrail.
        self.checks: dict[str, object] | None = self._normalize_checks(checks)
        # Per-check block thresholds; a score >= threshold blocks. None => the
        # check is detect-only (logged, never blocks).
        self.content_filter_threshold = content_filter_threshold
        self.prompt_attack_threshold = prompt_attack_threshold
        self.pii_confidence_threshold = pii_confidence_threshold

        # store kwargs as optional_params
        self.optional_params = kwargs

        self.disable_exception_on_block: bool = disable_exception_on_block or False
        """
        If True, will not raise an exception when the guardrail is blocked.
        """

        # `checks` (InvokeGuardrailChecks) and `guardrailIdentifier`/`guardrailVersion`
        # (ApplyGuardrail) are two different APIs; configuring both is ambiguous.
        if self.checks is not None and (self.guardrailIdentifier is not None or self.guardrailVersion is not None):
            raise ValueError(
                "Bedrock guardrail accepts either 'guardrailIdentifier'/'guardrailVersion' (ApplyGuardrail) "
                "or 'checks' (InvokeGuardrailChecks), not both."
            )

        # Set supported event hooks to include MCP hooks
        kwargs.setdefault("supported_event_hooks", list(self.get_supported_event_hooks()))

        super().__init__(**kwargs)
        BaseAWSLLM.__init__(self)

        # InvokeGuardrailChecks is detect-only: it never returns rewritten content,
        # so masking has no effect in checks mode.
        if self.checks is not None and (
            getattr(self, "mask_request_content", False) or getattr(self, "mask_response_content", False)
        ):
            verbose_proxy_logger.warning(
                "Bedrock Guardrail: mask_request_content/mask_response_content have no "
                "effect with 'checks' (InvokeGuardrailChecks is detect-only)."
            )

        verbose_proxy_logger.debug(
            "Bedrock Guardrail initialized with guardrailIdentifier: %s, guardrailVersion: %s, checks: %s",
            self.guardrailIdentifier,
            self.guardrailVersion,
            list(self.checks.keys()) if self.checks else None,
        )

    def _set_streaming_params(self, streaming_params: BedrockGuardrailStreamingParams) -> None:
        self.streaming_buffer_until_moderated = streaming_params.streaming_buffer_until_moderated
        self.streaming_sampling_rate = streaming_params.streaming_sampling_rate
        self.streaming_end_of_stream_only = streaming_params.streaming_end_of_stream_only
        self.streaming_buffer_release_on_scan = streaming_params.streaming_buffer_release_on_scan
        self.streaming_scan_in_background = streaming_params.streaming_scan_in_background

    def update_in_memory_litellm_params(self, litellm_params: LitellmParams) -> None:
        super().update_in_memory_litellm_params(litellm_params)
        self._set_streaming_params(BedrockGuardrailStreamingParams.from_extras(litellm_params.model_extra))

    def _streams_incrementally(self) -> bool:
        if self.mask_response_content:
            return False
        if not self.streaming_buffer_until_moderated:
            return True
        return self.streaming_buffer_release_on_scan and not self.streaming_end_of_stream_only

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.pre_mcp_call,
            GuardrailEventHooks.during_mcp_call,
        ]

    @staticmethod
    def _normalize_checks(checks: BedrockChecksConfigModel | Mapping[str, object] | None) -> dict[str, object] | None:
        """Normalize the configured `checks` into a plain dict for the API body.

        Accepts a pydantic ``BedrockChecksConfigModel`` or a raw dict; drops None /
        unknown keys. Returns None when no usable check is configured (=> ApplyGuardrail).
        """
        if checks is None:
            return None
        raw = checks.model_dump(exclude_none=True) if isinstance(checks, BedrockChecksConfigModel) else dict(checks)
        unknown_keys: Final = set(raw.keys()) - _BEDROCK_CHECKS_KNOWN_KEYS
        if unknown_keys:
            verbose_proxy_logger.warning(
                "BedrockGuardrail: unrecognized check key(s) %s will be ignored; "
                "recognized keys will still be used for InvokeGuardrailChecks. "
                "Known keys: %s.",
                sorted(unknown_keys),
                sorted(_BEDROCK_CHECKS_KNOWN_KEYS),
            )
        cleaned = {key: value for key, value in raw.items() if key in _BEDROCK_CHECKS_KNOWN_KEYS and value is not None}
        if not cleaned and raw:
            raise ValueError(
                f"BedrockGuardrail: 'checks' block contained only unrecognized or empty keys {sorted(raw.keys())}. "
                f"Known keys: {sorted(_BEDROCK_CHECKS_KNOWN_KEYS)}. "
                "Fix the guardrail config or remove the 'checks' block to use ApplyGuardrail mode."
            )
        return cleaned or None

    def _create_bedrock_input_content_request(self, messages: list[AllMessageValues] | None) -> BedrockRequest:
        """
        Create a bedrock request for the input content - the LLM request.
        """
        bedrock_request: Final[BedrockRequest] = BedrockRequest(source="INPUT")
        bedrock_request_content: Final[list[BedrockContentItem]] = []
        if messages is None:
            return bedrock_request
        for message in messages:
            blocks = self.get_content_items_for_message(message=message)
            if blocks is None:
                continue
            for block in blocks:
                # INPUT scans send plain text only. Grounding qualifiers are attached
                # exclusively when assembling the OUTPUT request, so a caller cannot use
                # a grounding_source/query tag to change how input-safety policies treat
                # their content (which would be an input-guardrail bypass).
                bedrock_request_content.append(BedrockContentItem(text=BedrockTextContent(text=block.text)))

        bedrock_request["content"] = bedrock_request_content
        return bedrock_request

    def _create_bedrock_output_content_request(
        self,
        response: object,
        messages: list[AllMessageValues] | None = None,
    ) -> BedrockRequest:
        """
        Create a bedrock request for the output content - the LLM response.

        Contextual grounding grades the response against the reference source and
        the user query from the request. When the request tagged any
        ``grounding_source``/``query`` blocks, they are emitted first and the
        response is qualified as ``guard_content`` so Bedrock can score grounding.
        Without such tags the payload is the legacy single response block.
        """
        bedrock_request: Final[BedrockRequest] = BedrockRequest(source="OUTPUT")
        grounding_blocks: Final = self._collect_grounding_blocks(messages)
        bedrock_request_content: Final[list[BedrockContentItem]] = [
            self._build_content_item(block) for block in grounding_blocks
        ]
        has_grounding: Final = len(bedrock_request_content) > 0
        # Append the response (the content to guard) after any grounding blocks; assign
        # unconditionally so harvested grounding blocks survive a non-ModelResponse input.
        bedrock_request_content.extend(self._build_response_content_items(response, has_grounding=has_grounding))
        bedrock_request["content"] = bedrock_request_content
        return bedrock_request

    def _build_response_content_items(self, response: object, has_grounding: bool) -> list[BedrockContentItem]:
        """Build content item(s) from the model response. When the request supplied
        grounding, the response is qualified ``guard_content`` so Bedrock can score it.
        """
        items: Final[list[BedrockContentItem]] = []
        if not isinstance(response, litellm.ModelResponse):
            return items
        for choice in response.choices:
            if (
                isinstance(choice, litellm.Choices)
                and isinstance(choice.message.content, str)
                and choice.message.content
            ):
                block = QualifiedTextBlock(
                    text=choice.message.content,
                    qualifier="guard_content" if has_grounding else None,
                )
                items.append(self._build_content_item(block))
            if (refusal := choice_refusal(choice)) is not None:
                items.append(
                    self._build_content_item(
                        QualifiedTextBlock(text=refusal, qualifier="guard_content" if has_grounding else None)
                    )
                )
        return items

    def convert_to_bedrock_format(
        self,
        source: Literal["INPUT", "OUTPUT"],
        messages: list[AllMessageValues] | None = None,
        response: object | None = None,
    ) -> BedrockRequest:
        """
        Convert the litellm messages/response to the bedrock request format.

        If source is "INPUT", then messages is required.
        If source is "OUTPUT", then response is required.

        Returns:
            BedrockRequest: The bedrock request object.
        """
        bedrock_request: BedrockRequest = BedrockRequest(source=source)
        if source == "INPUT":
            bedrock_request = self._create_bedrock_input_content_request(messages=messages)
        elif source == "OUTPUT":
            bedrock_request = self._create_bedrock_output_content_request(response=response, messages=messages)
        return bedrock_request

    def get_content_items_for_message(self, message: AllMessageValues) -> list[QualifiedTextBlock] | None:
        """
        Flatten a message into text blocks, preserving any contextual-grounding
        qualifier carried by the content-block ``type`` (grounding_source / query).
        Untagged text keeps ``qualifier=None``; the OUTPUT scan decides whether to
        derive grounding qualifiers from it.
        """
        content: Final = message.get("content")
        if content is None:
            return None
        blocks: Final[list[QualifiedTextBlock]] = []
        if isinstance(content, str):
            blocks.append(QualifiedTextBlock(text=content, qualifier=None))
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and "text" in item:
                    qualifier = _CONTENT_TYPE_TO_QUALIFIER.get(item.get("type", ""))
                    blocks.append(QualifiedTextBlock(text=item["text"], qualifier=qualifier))
                elif isinstance(item, str):
                    blocks.append(QualifiedTextBlock(text=item, qualifier=None))
        return blocks

    def _message_texts(self, messages: Sequence[AllMessageValues]) -> tuple[str, ...]:
        return tuple(
            block.text
            for block in chain.from_iterable(self.get_content_items_for_message(message) or () for message in messages)
        )

    def _anthropic_texts_missing_from_messages(
        self, data: Mapping[str, object], messages: Sequence[AllMessageValues]
    ) -> tuple[str, ...]:
        """Texts pre_call scans in a ``/v1/messages`` request that its raw ``messages`` do not carry, which are the
        top-level ``system`` prompt and the ``tool_result`` blocks"""
        try:
            structured: Final = AnthropicMessagesHandler().get_structured_messages(dict(data)) or ()
        except Exception as e:  # noqa: BLE001  # a request the translation cannot read is still scanned as before
            verbose_proxy_logger.warning(
                "Bedrock Guardrail %s: could not read the /v1/messages request as pre_call does (%s); "
                "scanning its message texts only",
                self.guardrail_name,
                e,
            )
            return ()
        scoped: Final = tuple(
            structured[index]
            for index in scoped_structured_message_indices(
                structured,
                scan_only_tool_results=effective_scan_only_tool_results_for_guardrail(self),
                skip_system=effective_skip_system_message_for_guardrail(self),
                skip_tool=effective_skip_tool_message_for_guardrail(self),
            )
            if structured[index]["role"] in ("system", "tool")
        )
        carried: Final = frozenset(self._message_texts(messages))
        return tuple(text for text in self._message_texts(scoped) if text not in carried)

    def _build_content_item(self, block: QualifiedTextBlock) -> BedrockContentItem:
        """Build a Bedrock content item, attaching qualifiers only when present."""
        text_content: Final = BedrockTextContent(text=block.text)
        if block.qualifier is not None:
            text_content["qualifiers"] = [block.qualifier]
        return BedrockContentItem(text=text_content)

    def _collect_grounding_blocks(self, messages: list[AllMessageValues] | None) -> list[QualifiedTextBlock]:
        """Harvest grounding_source/query blocks from the request for an OUTPUT scan.

        ``grounding_source`` is honored only from app-authored roles (system /
        developer). A grounding_source tag on a ``user``, ``tool`` or ``function``
        message is ignored, so neither a forwarded end-user message nor a tool/function
        result carrying externally-influenced content can supply fake evidence for the
        contextual-grounding check to grade the response against. ``query`` is accepted
        from any role (it is the user's question).

        With ``contextual_grounding_from_messages`` on, a request with no tagged blocks
        falls back to the plain messages: system / developer text is the grounding
        source and the latest user message is the query.
        """
        grounding: Final[list[QualifiedTextBlock]] = []
        for message in messages or []:
            role = message.get("role")
            for block in self.get_content_items_for_message(message=message) or []:
                if (
                    block.qualifier == "query"
                    or block.qualifier == "grounding_source"
                    and role in _GROUNDING_SOURCE_TRUSTED_ROLES
                ):
                    grounding.append(block)
        if grounding or not self.contextual_grounding_from_messages:
            return grounding
        return self._derive_grounding_blocks_from_plain_messages(messages)

    def _derive_grounding_blocks_from_plain_messages(
        self, messages: list[AllMessageValues] | None
    ) -> list[QualifiedTextBlock]:
        if not messages:
            return []
        latest_user_index: Final = self._find_latest_message_index(messages, target_role="user")
        if latest_user_index is None:
            return []
        sources: Final = tuple(
            QualifiedTextBlock(text=block.text, qualifier="grounding_source")
            for message in messages
            if message.get("role") in _GROUNDING_SOURCE_TRUSTED_ROLES
            for block in self.get_content_items_for_message(message=message) or []
            if block.text
        )
        queries: Final = tuple(
            QualifiedTextBlock(text=block.text, qualifier="query")
            for block in self.get_content_items_for_message(message=messages[latest_user_index]) or []
            if block.text
        )
        if not sources or not queries:
            return []
        return [*sources, *queries]

    def supports_scan_only_tool_results(self) -> bool:
        return self.experimental_use_latest_role_message_only is not True

    def _supports_tool_text_scans(self) -> bool:
        """The tool text scans run in apply_guardrail, which the native during_call hook never reaches."""
        return self.experimental_use_latest_role_message_only is not True and not self._event_hook_is_event_type(
            GuardrailEventHooks.during_call
        )

    def supports_scan_tool_descriptions_as_text(self) -> bool:
        return self._supports_tool_text_scans()

    def supports_scan_tool_calls_as_text(self) -> bool:
        return self._supports_tool_text_scans()

    def supports_structured_messages(self) -> bool:
        return False

    def scans_each_text_separately(self) -> bool:
        return self.experimental_use_latest_role_message_only is not True

    def _prepare_guardrail_messages_for_role(
        self,
        messages: list[AllMessageValues] | None,
    ) -> GuardrailMessageFilterResult:
        """Return payload + merge metadata for the latest user message."""
        # NOTE: This logic probably belongs in CustomGuardrail once other guardrails adopt the feature.

        if messages is None:
            return GuardrailMessageFilterResult(None, None, None)

        if self.experimental_use_latest_role_message_only is not True:
            return GuardrailMessageFilterResult(messages, None, None)

        latest_index: Final = self._find_latest_message_index(messages, target_role="user")
        if latest_index is None:
            return GuardrailMessageFilterResult(None, None, None)

        original_messages: Final = list(messages)
        payload_messages: Final = [messages[latest_index]]
        return GuardrailMessageFilterResult(
            payload_messages=payload_messages,
            original_messages=original_messages,
            target_indices=[latest_index],
        )

    def _find_latest_message_index(self, messages: list[AllMessageValues], target_role: str) -> int | None:
        for index in range(len(messages) - 1, -1, -1):
            if messages[index].get("role", None) == target_role:
                return index
        return None

    @staticmethod
    def _count_message_texts(message: AllMessageValues, speech_styles_in_texts: bool = False) -> int:
        """Count the text segments the guardrail translation layer extracts from a message."""
        content: Final = message.get("content")
        if isinstance(content, str):
            return 1
        if isinstance(content, list):
            styles: Final = len(message_speech_styles(message)) if speech_styles_in_texts else 0
            return styles + sum(1 for item in content if isinstance(item, dict) and item.get("text") is not None)
        return 0

    def _speech_styles_in_texts(self, structured_messages: Sequence[AllMessageValues], texts: Sequence[str]) -> bool:
        """The chat translation layer adds each speech style ahead of its message's texts, other layers do not."""
        return sum(self._count_message_texts(message, True) for message in structured_messages) == len(texts)

    def _locate_message_texts_slice(
        self,
        structured_messages: Sequence[AllMessageValues],
        target_index: int,
        texts: Sequence[str],
        speech_styles_in_texts: bool = False,
    ) -> tuple[int, int] | None:
        """
        Map one message's text segments to their (offset, length) slice in the
        flat `texts` list built by the guardrail translation handler.

        Returns None when the reconstruction does not line up with `texts`
        (the caller must then avoid positional write-back).
        """
        offset = 0
        total = 0
        target_count = 0
        for index, message in enumerate(structured_messages):
            count = self._count_message_texts(message, speech_styles_in_texts)
            if index < target_index:
                offset += count
            elif index == target_index:
                target_count = count
            total += count
        if total != len(texts) or target_count == 0:
            return None
        return offset, target_count

    def _locate_message_text_span(
        self, structured_messages: Sequence[AllMessageValues], target_index: int, texts: Sequence[str]
    ) -> _TextSpan | None:
        if len(texts) != 1:
            return None
        joined: Final = tuple(_joined_strings(self._message_texts((message,))) for message in structured_messages)
        message_texts: Final = tuple(text for text in joined if text is not None)
        if len(message_texts) != len(joined) or "".join(message_texts) != texts[0]:
            return None
        start: Final = sum(map(len, message_texts[:target_index]))
        return _TextSpan(start=start, end=start + len(message_texts[target_index]))

    def _select_messages_for_apply_guardrail(
        self,
        texts: Sequence[str],
        inputs: "GenericGuardrailAPIInputs",
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
    ) -> ApplyGuardrailMessageSelection:
        """
        Decide which messages an apply_guardrail scan should cover.

        With ``experimental_use_latest_role_message_only`` enabled, request
        scans must select by the ORIGINAL message roles. The flat `texts` list
        has no role information, and wrapping it in role="user" mock messages
        makes the latest-user filter degenerate to "latest text of any role",
        leaking tool/assistant content to the INPUT scan
        (https://github.com/BerriAI/litellm/issues/23476).
        """
        mock_messages: list[AllMessageValues] = [ChatCompletionUserMessage(role="user", content=text) for text in texts]

        if self.experimental_use_latest_role_message_only is not True:
            return ApplyGuardrailMessageSelection(
                filtered_messages=mock_messages,
                scanned_slice=None,
                scanned_role_subset=False,
            )

        # Prefer inputs["structured_messages"]: it is built alongside `texts` by
        # the translation handler and stays aligned with it even when
        # skip_system_message_in_guardrail / skip_tool_message_in_guardrail drop
        # messages. The fallback to request_data["messages"] is the *unfiltered*
        # list, so it only lines up with `texts` when no skip flags are active.
        # When a skip flag is set and we land on this fallback (direct
        # apply_guardrail callers with no structured_messages),
        # _locate_message_texts_slice will detect the length mismatch and return
        # None, and the write-back guard below safely skips masking rather than
        # corrupting positions.
        structured_messages: Final = cast(
            list[AllMessageValues] | None,
            inputs.get("structured_messages") or request_data.get("messages"),
        )
        if input_type != "request" or not structured_messages:
            # No role information available (e.g. raw-text callers like
            # /guardrails/apply_guardrail) — keep the legacy behavior of
            # scanning the latest text only.
            filter_result: Final = self._prepare_guardrail_messages_for_role(messages=mock_messages)
            return ApplyGuardrailMessageSelection(
                filtered_messages=filter_result.payload_messages or mock_messages,
                scanned_slice=None,
                scanned_role_subset=False,
            )

        latest_user_index: Final = self._find_latest_message_index(structured_messages, target_role="user")
        if latest_user_index is None:
            if effective_scan_only_tool_results_for_guardrail(self):
                verbose_proxy_logger.warning(
                    "Bedrock Guardrail: experimental_use_latest_role_message_only scans only the latest "
                    "user message, so scan_only_tool_results leaves nothing to scan for this request"
                )
            verbose_proxy_logger.debug("Bedrock Guardrail: no user-role message in request, skipping INPUT scan")
            return ApplyGuardrailMessageSelection(None, None, True, skip_scan=True)

        selected_message: Final = structured_messages[latest_user_index]
        speech_styles_in_texts: Final = self._speech_styles_in_texts(structured_messages, texts)
        if self._count_message_texts(selected_message, speech_styles_in_texts) == 0:
            verbose_proxy_logger.debug(
                "Bedrock Guardrail: latest user message has no text content, skipping INPUT scan"
            )
            return ApplyGuardrailMessageSelection(None, None, True, skip_scan=True)

        scanned_slice: Final = self._locate_message_texts_slice(
            structured_messages=structured_messages,
            target_index=latest_user_index,
            texts=texts,
            speech_styles_in_texts=speech_styles_in_texts,
        )
        return ApplyGuardrailMessageSelection(
            filtered_messages=[
                message_with_speech_styles_as_texts(selected_message) if speech_styles_in_texts else selected_message
            ],
            scanned_slice=scanned_slice,
            scanned_role_subset=True,
            scanned_span=(
                self._locate_message_text_span(structured_messages, latest_user_index, texts)
                if scanned_slice is None
                else None
            ),
        )

    def _merge_masked_texts(
        self,
        masked_texts: list[str],
        texts: list[str],
        scanned_slice: tuple[int, int] | None,
        scanned_role_subset: bool,
        scanned_span: _TextSpan | None = None,
    ) -> list[str]:
        """
        Reconcile the guardrail's masked output with the flat `texts` list.

        - No masked output: keep the originals (guardrail allowed content as-is).
        - A slice was scanned: write masked content back to those positions only,
          keeping the list aligned with the caller's message↔text mappings.
        - The scanned message is one part of the one text joined from every
          message, as an image prompt is (scanned_span): write its masked text
          over that part only.
        - A role-selected subset was scanned but could not be mapped back to
          flat-text positions (scanned_slice is None): keep the originals rather
          than misapply masked content to the wrong message. Guarding on
          scanned_slice rather than a length comparison also covers the case
          where the masked subset happens to match len(texts) (e.g. both length
          1).
        - Otherwise (whole list scanned): use the masked output as-is.
        """
        if not masked_texts:
            return texts
        if scanned_slice is not None:
            offset, length = scanned_slice
            merged_texts: Final = list(texts)
            for masked_index, masked_text in enumerate(masked_texts[:length]):
                merged_texts[offset + masked_index] = masked_text
            return merged_texts
        if scanned_span is not None:
            return [texts[0][: scanned_span.start] + "".join(masked_texts) + texts[0][scanned_span.end :]]
        if scanned_role_subset:
            verbose_proxy_logger.warning(
                "Bedrock Guardrail: could not align masked texts with request texts, skipping masking write-back"
            )
            return texts
        return masked_texts

    def _merge_filtered_messages(
        self,
        original_messages: Sequence[AllMessageValues] | None,
        updated_target_messages: list[AllMessageValues],
        target_indices: Sequence[int] | None,
    ) -> list[AllMessageValues]:
        if not target_indices:
            return updated_target_messages

        if not original_messages:
            original_messages = []

        merged_messages = list(original_messages)
        if not merged_messages:
            merged_messages = list(updated_target_messages)
        for replacement_index, updated_message in zip(target_indices, updated_target_messages):
            if replacement_index < len(merged_messages):
                merged_messages[replacement_index] = updated_message

        return merged_messages

    # NOTE: Consider moving these helpers to CustomGuardrail when the filtering
    # logic becomes shared across providers.

    #### CALL HOOKS - proxy only ####
    def _load_credentials(self, api_key: str | None = None):
        try:
            from botocore.credentials import Credentials
        except ImportError:
            raise ImportError("Missing boto3 to call bedrock. Run 'pip install boto3'.")
        ## CREDENTIALS ##
        aws_secret_access_key: Final = self.optional_params.get("aws_secret_access_key", None)
        aws_access_key_id: Final = self.optional_params.get("aws_access_key_id", None)
        aws_session_token: Final = self.optional_params.get("aws_session_token", None)
        aws_region_name = self.optional_params.get("aws_region_name", None)
        aws_role_name: Final = self.optional_params.get("aws_role_name", None)
        aws_session_name: Final = self.optional_params.get("aws_session_name", None)
        aws_profile_name: Final = self.optional_params.get("aws_profile_name", None)
        aws_web_identity_token: Final = self.optional_params.get("aws_web_identity_token", None)
        aws_sts_endpoint: Final = self.optional_params.get("aws_sts_endpoint", None)
        aws_external_id: Final = self.optional_params.get("aws_external_id", None)

        ### SET REGION NAME ###
        aws_region_name = self.get_aws_region_name_for_non_llm_api_calls(
            aws_region_name=aws_region_name,
        )

        credentials: Final[Credentials | None] = (
            None
            if bedrock_bearer_token(api_key) is not None
            else self.get_credentials(
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key,
                aws_session_token=aws_session_token,
                aws_region_name=aws_region_name,
                aws_session_name=aws_session_name,
                aws_profile_name=aws_profile_name,
                aws_role_name=aws_role_name,
                aws_web_identity_token=aws_web_identity_token,
                aws_sts_endpoint=aws_sts_endpoint,
                aws_external_id=aws_external_id,
            )
        )
        return credentials, aws_region_name

    @staticmethod
    def _request_api_key_is_a_bedrock_credential(request_data: Mapping[str, object] | None) -> bool:
        """Whether ``request_data["api_key"]`` can be a Bedrock credential at all.

        That field holds the key for the **LLM** call, not for this guardrail's own
        ApplyGuardrail request. Credential-override routing
        (``_apply_credential_overrides_from_model_config``) writes the caller's BYOK
        provider key into it, so on a non-Bedrock deployment it is someone else's
        secret: signing with it fails, and it would be sent to AWS as a bearer token.

        Only a request that is itself Bedrock-routed can carry a key that is also
        valid here. A bare proxy alias is resolved through the deployment it routes
        to, and when that is unknown the guardrail's own credentials win. A request
        with no model has no LLM key to confuse, so its key is still used.
        """
        if not request_data:
            return False
        litellm_params: Final = as_str_mapping(request_data.get("litellm_params"))
        nested_provider: Final = litellm_params.get("custom_llm_provider") if litellm_params else None
        provider: Final = request_data.get("custom_llm_provider") or nested_provider
        if provider:
            return provider == "bedrock"
        model: Final = request_data.get("model")
        if not isinstance(model, str) or not model:
            return True
        if "/" in model:
            return model.startswith("bedrock/")
        from litellm.proxy.litellm_pre_call_utils import (
            _resolve_provider_from_deployment,  # pyright: ignore[reportPrivateUsage]  # credential overrides use it too
        )
        from litellm.proxy.proxy_server import llm_router

        return llm_router is not None and _resolve_provider_from_deployment(llm_router, model) == "bedrock"

    def _prepare_request(
        self,
        credentials,
        data: Mapping[str, object],
        optional_params: object,
        aws_region_name: str,
        api_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        request_path: str | None = None,
    ):
        headers = {"Content-Type": "application/json"}
        if extra_headers is not None:
            headers = {"Content-Type": "application/json", **extra_headers}

        aws_bedrock_runtime_endpoint: Final = self.optional_params.get("aws_bedrock_runtime_endpoint", None)
        _, proxy_endpoint_url = self.get_runtime_endpoint(
            api_base=None,
            aws_bedrock_runtime_endpoint=aws_bedrock_runtime_endpoint,
            aws_region_name=aws_region_name,
        )
        # Default to the ApplyGuardrail resource path. Callers pass an explicit
        # request_path for the resource-less InvokeGuardrailChecks endpoint (where
        # guardrailIdentifier/guardrailVersion are None and must not be interpolated).
        if request_path is None:
            request_path = f"/guardrail/{self.guardrailIdentifier}/version/{self.guardrailVersion}/apply"
        proxy_endpoint_url = f"{proxy_endpoint_url}{request_path}"
        encoded_data: Final = json.dumps(data).encode("utf-8")

        aws_bearer_token: Final = bedrock_bearer_token(api_key)

        if aws_bearer_token is not None:
            try:
                from botocore.awsrequest import AWSRequest
            except ImportError:
                raise ImportError("Missing boto3 to call bedrock. Run 'pip install boto3'.")
            headers["Authorization"] = f"Bearer {aws_bearer_token}"
            request = AWSRequest(
                method="POST",
                url=proxy_endpoint_url,
                data=encoded_data,
                headers=headers,
            )
        else:
            try:
                from botocore.auth import SigV4Auth
                from botocore.awsrequest import AWSRequest
            except ImportError:
                raise ImportError("Missing boto3 to call bedrock. Run 'pip install boto3'.")

            sigv4: Final = SigV4Auth(credentials, "bedrock", aws_region_name)
            request = AWSRequest(
                method="POST",
                url=proxy_endpoint_url,
                data=encoded_data,
                headers=headers,
            )
            sigv4.add_auth(request)
            if (
                extra_headers is not None and "Authorization" in extra_headers
            ):  # prevent sigv4 from overwriting the auth header
                request.headers["Authorization"] = extra_headers["Authorization"]
        prepped_request: Final = request.prepare()

        return prepped_request

    async def make_bedrock_api_request(
        self,
        source: Literal["INPUT", "OUTPUT"],
        messages: list[AllMessageValues] | None = None,
        response: litellm.ModelResponse | None = None,
        request_data: dict[str, object] | None = None,
        logging_event_type: GuardrailEventHooks | None = None,
        mask_policy: _MaskPolicy = _MASK_ANYWHERE,
    ) -> BedrockGuardrailResponse:
        """Dispatch to the configured Bedrock guardrail API.

        ``checks`` selects the resource-less, detect-only InvokeGuardrailChecks API;
        otherwise the ApplyGuardrail API is used. Both return a ``BedrockGuardrailResponse``
        (the checks path returns an empty one on a pass, which downstream masking treats
        as a no-op) and raise on a blocked request.
        """
        if self.checks is not None:
            return await self._make_invoke_guardrail_checks_request(
                source=source,
                messages=messages,
                response=response,
                request_data=request_data,
                logging_event_type=logging_event_type,
            )
        return await self._make_apply_guardrail_request(
            source=source,
            messages=messages,
            response=response,
            request_data=request_data,
            logging_event_type=logging_event_type,
            mask_policy=mask_policy,
        )

    async def _make_apply_guardrail_request(
        self,
        source: Literal["INPUT", "OUTPUT"],
        messages: list[AllMessageValues] | None = None,
        response: litellm.ModelResponse | None = None,
        request_data: dict | None = None,
        logging_event_type: GuardrailEventHooks | None = None,
        mask_policy: _MaskPolicy = _MASK_ANYWHERE,
    ) -> BedrockGuardrailResponse:
        """Scan `messages`/`response` with ApplyGuardrail, chunking if it is too large.

        Content is bin-packed into budget-sized batches and each batch posted
        sequentially, every batch independently falling back to bisection if AWS
        rejects it. The per-batch responses are merged so callers cannot tell whether
        chunking happened.

        Content using contextual grounding opts out of chunking entirely: grounding is
        scored holistically against the whole reference source, so bisecting it would
        fragment that evaluation and yield misleading scores. Such a request keeps the
        old behavior of surfacing a too-large error rather than being split.

        `logging_event_type` drives what UI and spend logs report. It is distinct from
        Bedrock's `source`, which is INPUT vs OUTPUT for the API body and must not be
        confused with the proxy hook (pre_call / during_call / post_call); when omitted,
        the legacy source-derived mapping is kept for backward compatibility.

        A guardrail *block* is logged where it happens, in
        `_post_apply_guardrail_content`, because chunking stops immediately and there is
        no later merged response to log instead. Everything else that fails out of the
        chunking flow (an unrecoverable too-large error, a non-size validation error,
        exhausted throttle retries) is a genuine end-to-end failure of this one logical
        guardrail call and is logged exactly once here.
        """
        start_time: Final = datetime.now(timezone.utc)
        bedrock_request_data: Final[dict] = dict(
            self.convert_to_bedrock_format(source=source, messages=messages, response=response)
        )
        api_key: str | None = None
        if request_data:
            dynamic_request_body_params = self.get_guardrail_dynamic_request_body_params(request_data=request_data)
            bedrock_request_data.update(
                {
                    key: value
                    for key, value in dynamic_request_body_params.items()
                    if key not in _BEDROCK_DYNAMIC_BODY_DENYLIST
                }
            )
            if request_data.get("api_key") is not None and self._request_api_key_is_a_bedrock_credential(
                cast(Mapping[str, object], request_data)  # cast-ok: the request body is an untyped dict
            ):
                api_key = request_data["api_key"]

        event_type: Final = (
            logging_event_type
            if logging_event_type is not None
            else (GuardrailEventHooks.pre_call if source == "INPUT" else GuardrailEventHooks.post_call)
        )

        content: Final[tuple[BedrockContentItem, ...]] = tuple(bedrock_request_data.get("content") or ())
        if not content:
            # ApplyGuardrail rejects an empty content list with a 400, so a turn this extractor
            # found no text in is skipped rather than turned into a failed request
            verbose_proxy_logger.debug(
                "Bedrock Guardrail %s: no %s content to scan, skipping ApplyGuardrail",
                self.guardrail_name,
                source,
            )
            return BedrockGuardrailResponse()
        return await self._apply_guardrail_to_content(
            content=content,
            bedrock_request_data=bedrock_request_data,
            api_key=api_key,
            request_data=request_data,
            event_type=event_type,
            start_time=start_time,
            allow_chunking=not self._content_uses_contextual_grounding(content),
            mask_policy=mask_policy,
        )

    async def _apply_guardrail_to_content(
        self,
        content: Sequence[BedrockContentItem],
        bedrock_request_data: Mapping[str, object],
        api_key: str | None,
        request_data: dict[str, object] | None,  # mutable-ok: proxy request body dict, mutated by the logging helper
        event_type: GuardrailEventHooks,
        start_time: "datetime",
        allow_chunking: bool,
        mask_policy: _MaskPolicy = _MASK_ANYWHERE,
    ) -> BedrockGuardrailResponse:
        credentials, aws_region_name = await run_aws_signing(self._load_credentials, api_key=api_key)

        completed_chunk_usages: Final[list[BedrockGuardrailUsage]] = []  # mutable-ok: billed-chunk usage accumulator
        try:
            responses: Final = await self._apply_guardrail_content_with_chunking(
                content=content,
                base_request_data=bedrock_request_data,
                credentials=credentials,
                aws_region_name=aws_region_name,
                api_key=api_key,
                request_data=request_data,
                event_type=event_type,
                start_time=start_time,
                allow_chunking=allow_chunking,
                completed_chunk_usages=completed_chunk_usages,
            )
        except HTTPException as exc:
            if not isinstance(exc.detail, dict):
                self._log_apply_guardrail_failure(
                    detail=exc.detail,
                    request_data=request_data,
                    event_type=event_type,
                    start_time=start_time,
                    aws_region_name=aws_region_name,
                    completed_chunk_usages=completed_chunk_usages,
                )
            raise
        merged_response: Final = self._merge_bedrock_guardrail_responses(responses)
        blocked: Final = _masks_outside_policy(mask_policy, merged_response, content)
        self._log_apply_guardrail_success(
            merged_response=merged_response,
            guardrail_status=(
                _apply_guardrail_status(merged_response, sum(1 for item in content if "image" in item))
                if not blocked
                else "guardrail_intervened"
            ),
            request_data=request_data,
            event_type=event_type,
            start_time=start_time,
            aws_region_name=aws_region_name,
        )
        if blocked:
            raise self._get_http_exception_for_blocked_guardrail(_one_output_per_line(merged_response), request_data)
        return merged_response

    async def _apply_guardrail_content_with_chunking(
        self,
        content: Sequence[BedrockContentItem],
        base_request_data: Mapping[str, object],
        credentials: "Credentials | None",
        aws_region_name: str,
        api_key: str | None,
        request_data: dict[str, object] | None,  # mutable-ok: proxy request body dict, mutated by the logging helper
        event_type: GuardrailEventHooks,
        start_time: "datetime",
        allow_chunking: bool,
        completed_chunk_usages: list[BedrockGuardrailUsage],  # mutable-ok: billed-chunk usage accumulator
    ) -> tuple[BedrockContentChunkResult, ...]:
        """Post `content` to ApplyGuardrail, chunking only if AWS rejects it as too large.

        Tries `content` as a single call first. AWS's per-request "maximum input
        size in text units" quota is account/region/policy-dependent and cannot be
        predicted ahead of time, so it is only ever discovered reactively: on an
        error whose message indicates the input was too large (a ThrottlingException
        in practice, a ValidationException per the docs -- see
        ``_is_input_too_large_error``), the content is re-sent in smaller pieces.

        Probing with the whole payload first is what keeps a request AWS would have
        accepted at exactly one call. Packing into fixed batches up front instead
        would split conversations AWS was happy to take whole, multiplying billed
        calls and guardrail latency on traffic that never had a size problem, and
        no fixed budget can avoid that because the real cap is unknown here.

        Once a rejection proves the payload is over the cap, a multi-item payload is
        re-sent as ``chunk_budget_chars``-sized batches rather than bisected: that
        reaches a working size in one step instead of paying an O(log n) ladder of
        rejected calls. Bisection remains the fallback for anything bin-packing
        cannot make smaller, which is what makes the recursion terminate: a batch
        already inside the budget packs back to itself, so it falls through to the
        split below. A single oversized
        content item (one very long message) is split by its own text instead of
        by list length, since a list of length 1 has no items left to bisect --
        the resulting fragments all carry a ``fragment_group_size`` so the merge
        step can recombine them into the one content item they came from, rather
        than treating each fragment as its own item when reconstructing positions
        for masking. That count covers however many fragments the item ended up
        split into, not just two, since it can be bisected repeatedly: the
        outermost single-item split stamps the total leaf count on every leaf
        below it, overwriting any smaller count an inner split had set. A real
        guardrail block on any (sub-)chunk raises immediately
        -- callers must not lose that signal by continuing to post the remaining
        chunks.
        """
        try:
            response: Final = await self._post_apply_guardrail_content_with_retry(
                content=content,
                base_request_data=base_request_data,
                credentials=credentials,
                aws_region_name=aws_region_name,
                api_key=api_key,
                request_data=request_data,
                event_type=event_type,
                start_time=start_time,
                completed_chunk_usages=completed_chunk_usages,
                allow_chunking=allow_chunking,
            )
            return (
                BedrockContentChunkResult(
                    response=response,
                    content=tuple(content),
                    fragment_group_size=1,
                ),
            )
        except HTTPException as exc:
            if allow_chunking and self._needs_smaller_pieces(exc.detail, content, can_split=True):
                batches: Final = self._bin_pack_bedrock_content(content, budget=self.chunk_budget_chars)
                if len(batches) > 1:
                    verbose_proxy_logger.warning(
                        "Bedrock Guardrail: ApplyGuardrail rejected %d content item(s) as too large; "
                        "re-sending as %d batches of at most %d characters",
                        len(content),
                        len(batches),
                        self.chunk_budget_chars,
                    )
                    batch_results: Final = [
                        await self._apply_guardrail_content_with_chunking(
                            content=batch,
                            base_request_data=base_request_data,
                            credentials=credentials,
                            aws_region_name=aws_region_name,
                            api_key=api_key,
                            request_data=request_data,
                            event_type=event_type,
                            start_time=start_time,
                            allow_chunking=allow_chunking,
                            completed_chunk_usages=completed_chunk_usages,
                        )
                        for batch in batches
                    ]
                    return tuple(result for results in batch_results for result in results)
                split_content: Final = self._split_bedrock_content(content)
                if split_content is None:
                    raise
                first_half, second_half = split_content
                is_single_item_text_split: Final = len(content) == 1
                verbose_proxy_logger.warning(
                    "Bedrock Guardrail: ApplyGuardrail rejected %d content item(s) as too large; "
                    "splitting into %d + %d and retrying each",
                    len(content),
                    len(first_half),
                    len(second_half),
                )
                first_results: Final = await self._apply_guardrail_content_with_chunking(
                    content=first_half,
                    base_request_data=base_request_data,
                    credentials=credentials,
                    aws_region_name=aws_region_name,
                    api_key=api_key,
                    request_data=request_data,
                    event_type=event_type,
                    start_time=start_time,
                    allow_chunking=allow_chunking,
                    completed_chunk_usages=completed_chunk_usages,
                )
                second_results: Final = await self._apply_guardrail_content_with_chunking(
                    content=second_half,
                    base_request_data=base_request_data,
                    credentials=credentials,
                    aws_region_name=aws_region_name,
                    api_key=api_key,
                    request_data=request_data,
                    event_type=event_type,
                    start_time=start_time,
                    allow_chunking=allow_chunking,
                    completed_chunk_usages=completed_chunk_usages,
                )
                combined_results: Final = tuple(first_results) + tuple(second_results)
                if is_single_item_text_split:
                    return tuple(
                        result._replace(fragment_group_size=len(combined_results)) for result in combined_results
                    )
                return combined_results
            raise

    async def _post_apply_guardrail_content_with_retry(
        self,
        content: Sequence[BedrockContentItem],
        base_request_data: Mapping[str, object],
        credentials: "Credentials | None",
        aws_region_name: str,
        api_key: str | None,
        request_data: dict[str, object] | None,  # mutable-ok: proxy request body dict, mutated by the logging helper
        event_type: GuardrailEventHooks,
        start_time: "datetime",
        completed_chunk_usages: list[BedrockGuardrailUsage],  # mutable-ok: passed through to the single-call layer
        allow_chunking: bool,
    ) -> BedrockGuardrailResponse:
        """Post one ApplyGuardrail call for `content`, retrying with exponential
        backoff on AWS ThrottlingException (HTTP 429).

        Chunking already trades one oversized call for several smaller ones, so
        retries here are capped low -- they must not multiply per-request latency
        by an order of magnitude when the account's per-second text-unit quota is
        the binding constraint rather than the per-request size quota.

        A too-large rejection is deliberately excluded from the retry. AWS reports
        it as a ThrottlingException (429), not only as a ValidationException, but
        unlike a genuine throttle it is not transient: re-posting the same
        oversized content can never succeed. Retrying it would burn every backoff
        sleep and every (billed) attempt before the caller's bisection gets a
        chance to split the content, at every level of the recursion.

        A text-units-per-second throttle on content over the chunk budget skips
        the retry the same way, but only when the caller may split it
        (`allow_chunking`). Content that cannot be split keeps every retry.
        """
        for attempt in range(_BEDROCK_APPLY_GUARDRAIL_MAX_THROTTLE_RETRIES + 1):
            try:
                return await self._post_apply_guardrail_content(
                    content=content,
                    base_request_data=base_request_data,
                    credentials=credentials,
                    aws_region_name=aws_region_name,
                    api_key=api_key,
                    request_data=request_data,
                    event_type=event_type,
                    start_time=start_time,
                    completed_chunk_usages=completed_chunk_usages,
                )
            except HTTPException as exc:
                if (
                    exc.status_code != 429
                    or self._needs_smaller_pieces(exc.detail, content, can_split=allow_chunking)
                    or attempt >= _BEDROCK_APPLY_GUARDRAIL_MAX_THROTTLE_RETRIES
                ):
                    raise
                await asyncio.sleep(_BEDROCK_APPLY_GUARDRAIL_BASE_BACKOFF_SECONDS * (1 << attempt))
        raise HTTPException(status_code=500, detail="Bedrock guardrail throttle retries exhausted")

    async def _post_apply_guardrail_content(
        self,
        content: Sequence[BedrockContentItem],
        base_request_data: Mapping[str, object],
        credentials: "Credentials | None",
        aws_region_name: str,
        api_key: str | None,
        request_data: dict[str, object] | None,  # mutable-ok: proxy request body dict, mutated by the logging helper
        event_type: GuardrailEventHooks,
        start_time: "datetime",
        completed_chunk_usages: list[BedrockGuardrailUsage],  # mutable-ok: billed-chunk usage accumulator
    ) -> BedrockGuardrailResponse:
        """Make exactly one signed ApplyGuardrail HTTP call for `content` and
        parse the result. Raises HTTPException on a guardrail block or any
        non-200 response (including 429, handled by the retry wrapper above).

        AWS also reports some failures inside a 200 body, tagging ``Output.__type``
        with an Exception marker. Those deliberately do NOT raise: the request proceeds,
        matching the behaviour of this code before chunking existed. The marker survives
        the merge, so the one consolidated log entry still records
        ``guardrail_failed_to_respond`` rather than a success. Making that path fail
        closed is a separate change, tracked apart from this PR, and belongs behind the
        existing ``unreachable_fallback`` setting rather than a hardcoded status.

        A block is logged here rather than by the caller: it ends the whole chunking
        flow immediately, with no further chunks attempted, so there is no later
        merged response for the caller to log instead. The logged usage still spans
        the whole logical request: chunks that passed before the block appended what
        AWS billed them to ``completed_chunk_usages``, and the attempt log sums those
        with the blocking call's own usage.
        """
        bedrock_request_data: Final = dict(base_request_data)
        bedrock_request_data["content"] = content
        if self.outputScope is not None and "outputScope" not in bedrock_request_data:
            bedrock_request_data["outputScope"] = self.outputScope.value
        prepared_request: Final = await run_aws_signing(
            self._prepare_request,
            credentials=credentials,
            data=bedrock_request_data,
            optional_params=self.optional_params,
            aws_region_name=aws_region_name,
            api_key=api_key,
        )
        headers_dict: Final = dict(prepared_request.headers)
        verbose_proxy_logger.debug(
            "Bedrock AI request body: %s, url %s, headers: %s",
            {**bedrock_request_data, "content": _without_image_bytes(content)}
            if any("image" in item for item in content)
            else bedrock_request_data,
            prepared_request.url,
            get_masked_values(headers_dict),
        )

        httpx_response: Final = await self._sign_and_post(
            prepared_request=prepared_request,
            request_data=request_data,
            event_type=event_type,
            start_time=start_time,
            log_transport_failure=False,
        )

        if httpx_response.status_code == 200:
            _json_response: Final[BedrockGuardrailResponse] = httpx_response.json()
            # check if the response was flagged
            verbose_proxy_logger.debug(
                "Bedrock AI response : %s",
                _redacted_payload(_json_response),
            )
            bedrock_guardrail_response = BedrockGuardrailResponse(**_json_response)
            if self._should_raise_guardrail_blocked_exception(bedrock_guardrail_response):
                self._log_apply_guardrail_attempt(
                    httpx_response=httpx_response,
                    json_response=_json_response,
                    request_data=request_data,
                    event_type=event_type,
                    start_time=start_time,
                    aws_region_name=aws_region_name,
                    completed_chunk_usages=completed_chunk_usages,
                )
                raise self._get_http_exception_for_blocked_guardrail(
                    bedrock_guardrail_response, request_data=request_data
                )
            response_usage: Final = bedrock_guardrail_response.get("usage")
            if isinstance(response_usage, dict):
                completed_chunk_usages.append(response_usage)
            return bedrock_guardrail_response

        status_code, detail_message = self._parse_bedrock_guardrail_error_response(httpx_response)
        verbose_proxy_logger.error(
            "Bedrock AI: error in response. Status code: %s, response: %s",
            httpx_response.status_code,
            httpx_response.text,
        )
        raise HTTPException(status_code=status_code, detail=detail_message)

    def _log_apply_guardrail_attempt(
        self,
        httpx_response: httpx.Response,
        json_response: BedrockGuardrailResponse,
        request_data: dict[str, object] | None,  # mutable-ok: proxy request body dict, mutated by the logging helper
        event_type: GuardrailEventHooks,
        start_time: "datetime",
        aws_region_name: str | None,
        completed_chunk_usages: Sequence[BedrockGuardrailUsage],
    ) -> None:
        """Log the blocking ApplyGuardrail attempt, which ends the whole chunking
        flow immediately. Its status derives from its own response, but its usage
        (and so its cost) spans every billed call of the logical request: the
        chunks that passed before the block plus the blocking call itself."""
        blocking_usage: Final = json_response.get("usage")
        billed_usages: Final[tuple[BedrockGuardrailUsage, ...]] = tuple(completed_chunk_usages) + (
            (blocking_usage,) if isinstance(blocking_usage, dict) else ()
        )
        logged_json_response: Final[BedrockGuardrailResponse] = (
            {
                **json_response,
                "usage": self._sum_usage_counters(billed_usages),
            }
            if completed_chunk_usages
            else json_response
        )
        tracing_detail: Final = self._build_tracing_detail(
            BedrockGuardrailResponse(**logged_json_response), aws_region_name=aws_region_name
        )
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_provider=self.guardrail_provider,
            guardrail_json_response=logged_json_response,
            request_data=request_data if request_data is not None else {},
            guardrail_status=self._get_bedrock_guardrail_response_status(response=httpx_response),
            start_time=start_time.timestamp(),
            end_time=datetime.now(timezone.utc).timestamp(),
            duration=(datetime.now(timezone.utc) - start_time).total_seconds(),
            event_type=event_type,
            tracing_detail=tracing_detail or None,
        )

    def _log_apply_guardrail_success(
        self,
        merged_response: BedrockGuardrailResponse,
        guardrail_status: GuardrailStatus,
        request_data: dict[str, object] | None,  # mutable-ok: proxy request body dict, mutated by the logging helper
        event_type: GuardrailEventHooks,
        start_time: "datetime",
        aws_region_name: str | None,
    ) -> None:
        """Log one logical ApplyGuardrail call -- possibly several chunk calls
        under the hood -- using its final merged response, so a chunked
        request produces exactly one telemetry entry, the same as an
        unchunked one would.

        AWS can report a failure inside an HTTP 200 body by tagging
        ``Output.__type`` with an exception marker. That marker survives the merge,
        so the status is derived from the merged response rather than assumed to be
        a success, which is what the pre-chunking code reported for that shape."""
        tracing_detail: Final = self._build_tracing_detail(merged_response, aws_region_name=aws_region_name)
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_provider=self.guardrail_provider,
            guardrail_json_response=dict(merged_response),
            request_data=request_data if request_data is not None else {},
            guardrail_status=guardrail_status,
            start_time=start_time.timestamp(),
            end_time=datetime.now(timezone.utc).timestamp(),
            duration=(datetime.now(timezone.utc) - start_time).total_seconds(),
            event_type=event_type,
            tracing_detail=tracing_detail or None,
        )

    def _log_apply_guardrail_failure(
        self,
        detail: object,
        request_data: dict[str, object] | None,  # mutable-ok: proxy request body dict, mutated by the logging helper
        event_type: GuardrailEventHooks,
        start_time: "datetime",
        aws_region_name: str | None,
        completed_chunk_usages: Sequence[BedrockGuardrailUsage],
    ) -> None:
        """Log one logical ApplyGuardrail call that failed end-to-end (an
        unrecoverable too-large error, a non-size validation error, or
        exhausted throttle retries) as a single failure, rather than logging
        every failed attempt chunking made along the way. Chunk calls AWS
        billed before the failure still carry their usage and cost."""
        billed_usage: Final = self._sum_usage_counters(completed_chunk_usages) if completed_chunk_usages else None
        error_payload: Final = {"error": str(detail)}
        json_response: Final = {**error_payload, "usage": billed_usage} if billed_usage is not None else error_payload
        tracing_detail: Final = (
            self._build_tracing_detail(BedrockGuardrailResponse(usage=billed_usage), aws_region_name=aws_region_name)
            if billed_usage is not None
            else None
        )
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_provider=self.guardrail_provider,
            guardrail_json_response=json_response,
            request_data=request_data if request_data is not None else {},
            guardrail_status="guardrail_failed_to_respond",
            start_time=start_time.timestamp(),
            end_time=datetime.now(timezone.utc).timestamp(),
            duration=(datetime.now(timezone.utc) - start_time).total_seconds(),
            event_type=event_type,
            tracing_detail=tracing_detail or None,
        )

    @staticmethod
    def _content_uses_contextual_grounding(content: Sequence[BedrockContentItem]) -> bool:
        """True if any content item carries a contextual-grounding qualifier
        (``grounding_source``, ``query``, or the ``guard_content`` the response
        itself is tagged with once grounding is present)."""
        for item in content:
            if (item.get("text") or {}).get("qualifiers"):
                return True
        return False

    @staticmethod
    def _bin_pack_bedrock_content(
        content: Sequence[BedrockContentItem],
        budget: int,
    ) -> tuple[tuple[BedrockContentItem, ...], ...]:
        """Pack whole content items, in order, into batches whose combined text
        length stays within `budget`, in a single pass that carries the running
        total rather than re-summing the open batch per item.

        This is the fast-path half of the hybrid chunking strategy: bin-packing
        at a conservative fixed budget keeps the common case at O(n / budget)
        ApplyGuardrail calls instead of the O(log n) round trips pure reactive
        bisection pays on every oversized request. An item whose own text
        already exceeds `budget` is not split here -- it becomes its own
        (still oversized) batch and is sent as-is; if AWS rejects that batch as
        too large, `_apply_guardrail_content_with_chunking`'s existing
        recursive-bisection fallback takes over for that batch only.

        `budget` comes from the guardrail's ``chunk_budget_chars`` setting and
        defaults to 25,000, matching ApplyGuardrail's default quota of 25 text
        units (roughly 1,000 characters each) per second. Packing to that size and
        posting sequentially is what keeps chunking from tripping the rate quota
        and trading a size error for a throttle. Accounts with raised quotas can
        configure a larger budget to spend fewer calls.

        The budget is not a correctness dependency either way. AWS's effective cap
        varies by account, region, and policy, is not a fixed character count, and
        cannot be read from config, so any batch it still rejects falls back to
        bisection, which self-corrects however wrong the value was. An over-large
        budget therefore costs one extra probe-and-bisect round trip rather than
        failing the request.
        """
        if not content:
            return (tuple(content),)

        lengths: Final = tuple(len((item.get("text") or BedrockTextContent()).get("text") or "") for item in content)

        def assign(carried: tuple[int, int], length: int) -> tuple[int, int]:
            batch_index, used = carried
            if used + length <= budget:
                return batch_index, used + length
            return batch_index + 1, length

        batch_numbers: Final = (index for index, _ in tuple(accumulate(lengths, assign, initial=(0, 0)))[1:])
        return tuple(
            tuple(item for _, item in group)
            for _, group in groupby(zip(batch_numbers, content), key=lambda pair: pair[0])
        )

    @staticmethod
    def _split_bedrock_content(
        content: Sequence[BedrockContentItem],
    ) -> tuple[tuple[BedrockContentItem, ...], tuple[BedrockContentItem, ...]] | None:
        """Bisect `content` into two roughly-equal, non-empty halves.

        When `content` already holds more than one item, it is split by list
        length. When it holds exactly one item, that item's own text is split
        instead (a list of length 1 has no items left to bisect, but one very
        long message is still a single content item) -- at the whitespace
        character nearest the midpoint rather than a raw character index, so
        the cut never lands inside a word/token. This is a plain, lossless
        cut with no overlap: concatenating the two fragments in order always
        reproduces the original text exactly, so merging back at
        ``_merge_logical_unit_outputs`` needs no reconciliation step.

        Known, accepted limitation: whitespace splitting only guards against
        *accidentally* severing a single token (one denied word, one PII
        pattern) across the cut. It does not, and cannot without an overlap
        window, stop a *multi-word* denied phrase deliberately positioned to
        straddle the boundary -- each fragment can scan clean on its own and
        still reassemble into the flagged phrase. AWS's own guidance on this
        API acknowledges the same gap for input chunking ("a critical piece of
        text could span two (or more) chunks if not carefully divided") with
        no documented resolution, and overlap-and-reconcile was evaluated and
        rejected for this PR: AWS's masking output has no documented
        length-preservation guarantee, so reconciling an overlap region against
        masked text is not sound in general. Out of scope for this PR.

        Returns None when there is nothing left to split -- a single item
        whose text is too short to halve into two non-empty pieces -- so the
        caller can give up and propagate the original too-large error instead
        of recursing forever.
        """
        if len(content) > 1:
            midpoint: Final = max(1, len(content) // 2)
            return tuple(content[:midpoint]), tuple(content[midpoint:])

        text_content: Final = content[0].get("text") or BedrockTextContent()
        text: Final = text_content.get("text") or ""
        if len(text) < 2:
            return None
        split_at: Final = BedrockGuardrail._nearest_whitespace_split_index(text)
        qualifiers: Final = text_content.get("qualifiers")

        def fragment(piece: str) -> BedrockContentItem:
            block: Final = (
                BedrockTextContent(text=piece, qualifiers=qualifiers) if qualifiers else BedrockTextContent(text=piece)
            )
            return BedrockContentItem(text=block)

        return (fragment(text[:split_at]),), (fragment(text[split_at:]),)

    @staticmethod
    def _nearest_whitespace_split_index(text: str) -> int:
        """Return the index nearest `text`'s midpoint that falls on a whitespace
        boundary, so splitting `text[:i]` / `text[i:]` there never severs a word.

        Any Unicode whitespace counts, not just an ASCII space. Matching only `" "`
        would leave the boundary unguarded for exactly the payloads that get large
        enough to need splitting: JSON lines, source code, logs and transcripts are
        newline or tab delimited, so a deny-listed word sitting at the midpoint of
        one would be cut in half, scan clean on both fragments, and reassemble
        intact.

        The returned index always leaves both sides non-empty, which is what makes
        the caller's recursion terminate. A boundary that would put the split at 0
        or at ``len(text)`` is discarded: it would hand back a fragment identical to
        the text just rejected as too large, AWS would reject that again, and each
        retry would re-split it into the same unchanged fragment until the stack ran
        out. The dangerous shape is a text whose only space at or after the midpoint
        is its final character.

        Falls back to the raw midpoint when no usable whitespace boundary exists, either
        because `text` has none at all (a single giant token) or because the only
        candidates were degenerate. That is still a correct, lossless split, just no
        longer guaranteed word-safe for those cases. `text` must be at least two
        characters, which `_split_bedrock_content` guarantees, so the midpoint itself
        is never degenerate.
        """
        midpoint: Final = len(text) // 2
        before: Final = max((found.end() for found in _BEDROCK_WHITESPACE.finditer(text, 0, midpoint)), default=None)
        after_match: Final = _BEDROCK_WHITESPACE.search(text, midpoint)
        candidates: Final = sorted(
            (split for split in (before, after_match.end() if after_match else None) if split is not None),
            key=lambda split: abs(split - midpoint),
        )
        return next((split for split in candidates if 0 < split < len(text)), midpoint)

    def _needs_smaller_pieces(self, detail: object, content: Sequence[BedrockContentItem], can_split: bool) -> bool:
        """True when re-posting `content` whole cannot succeed, so it must be split.

        That is a too-large rejection, or a text-units-per-second throttle on
        content longer than ``chunk_budget_chars``. AWS words that throttle the
        same whether the account is busy or this one call alone is over the
        per-second quota (25 text units by default, which the budget matches). A
        call over the budget is taken as the second case: waiting never brings it
        under the quota, while budget-sized pieces posted one after another pass.
        Content within the budget keeps the backoff retry, so a busy account is
        not sent extra calls, and so does content the caller cannot split
        (`can_split` false), since the retry is then its only way through.
        """
        if self._is_input_too_large_error(detail):
            return True
        if not can_split:
            return False
        if not isinstance(detail, str) or _BEDROCK_TEXT_UNITS_PER_SECOND_ERROR_SUBSTRING not in detail.lower():
            return False
        return (
            sum(len((item.get("text") or BedrockTextContent()).get("text") or "") for item in content)
            > self.chunk_budget_chars
        )

    @staticmethod
    def _is_input_too_large_error(detail: object) -> bool:
        """True if `detail` is an AWS error message for input exceeding the
        per-request text-unit quota.

        Matched on the message rather than the status code on purpose: AWS is not
        consistent about which error it raises for this. Observed against a live
        guardrail with an active content-filter policy, an oversized request comes
        back as a *ThrottlingException* (429) reading ``Input text size (3273 text
        units) exceeds the maximum allowed (1000 text units) for the content filter
        policy (Classic tier)``, while the documented failure mode is a
        ValidationException (400). Keying off the message covers both.

        A guardrail *block* is also raised as an HTTPException with status 400,
        but its ``detail`` is always a dict (built by
        ``_get_http_exception_for_blocked_guardrail``); a non-200 API error's
        ``detail`` is always the plain string returned by
        ``_parse_bedrock_guardrail_error_response``. Checking ``isinstance(detail,
        str)`` is therefore sufficient to never mistake a real block for a
        too-large error.

        The per-second text-unit quota also mentions text units (``Too many
        requests sent to ApplyGuardrail: ... text units per second limit
        exceeded``) but is a transient throttle that smaller pieces cannot fix,
        so it is never treated as too large.
        """
        if not isinstance(detail, str):
            return False
        lowered: Final = detail.lower()
        if any(substring in lowered for substring in _BEDROCK_RATE_LIMIT_ERROR_SUBSTRINGS):
            return False
        return any(substring in lowered for substring in _BEDROCK_TOO_LARGE_ERROR_SUBSTRINGS)

    @staticmethod
    def _merge_bedrock_guardrail_responses(
        chunk_results: Sequence[BedrockContentChunkResult],
    ) -> BedrockGuardrailResponse:
        """Merge the per-chunk ApplyGuardrail responses of a chunked request into
        one, so a caller cannot tell whether chunking happened.

        Only ever called with responses that all passed (a block raises
        immediately from ``_apply_guardrail_content_with_chunking`` and is never
        added to this list). ``action`` is only set on the merged response when
        at least one chunk's raw response included it, and left absent otherwise
        -- mirroring a real single-call response and matching what
        ``_build_tracing_detail`` treats as "Bedrock didn't report an action".

        Fields this merge has no opinion on (``actionReason``, ``guardrailCoverage``,
        ``blockedResponse``, anything AWS adds later) are carried over from the chunk
        responses rather than dropped, so the response and the logged telemetry keep
        the shape a single unchunked call returned. The merged keys below win.

        Per AWS's documented ApplyGuardrail contract, a single call's ``outputs``
        is positionally parallel to the ``content`` items *of that call*: an
        entry per item when anything in the call was masked, or an empty list
        when nothing in the whole call was masked. Downstream masking
        (``_apply_masking_to_messages``) walks the merged ``outputs`` by a single
        running index across the *original, unchunked* message list, so a later
        chunk's masked text must land at the same global position it would have
        if chunking had never happened. Naively concatenating each chunk's
        ``outputs`` breaks that whenever a chunk had nothing masked (its empty
        list would otherwise silently swallow its items' slots, shifting every
        later chunk's masked text left onto the wrong message). So every
        item -- masked or not -- always contributes exactly one entry here,
        falling back to that item's own original (unmasked) text when its
        chunk returned no output for it; a wholly-untouched result is then
        collapsed back to an empty ``outputs`` list to match a real single-call
        no-op response. A chunk that returns a nonzero output count not equal
        to its item count is passed through as-is instead of guessed at, since
        AWS's docs don't cover partial masking within one multi-item call.
        """
        logical_units: Final = BedrockGuardrail._group_fragment_units(chunk_results)
        per_unit_outputs: Final = tuple(BedrockGuardrail._merge_logical_unit_outputs(unit) for unit in logical_units)
        merged_outputs: Final = [output for outputs, _ in per_unit_outputs for output in outputs]
        any_masked: Final = any(masked for _, masked in per_unit_outputs)

        actions: Final = tuple(
            chunk_result.response.get("action")
            for chunk_result in chunk_results
            if isinstance(chunk_result.response.get("action"), str)
        )
        merged_action: Final = (
            "GUARDRAIL_INTERVENED" if "GUARDRAIL_INTERVENED" in actions else (actions[-1] if actions else None)
        )
        merged_assessments: Final = [
            assessment
            for chunk_result in chunk_results
            for assessment in (chunk_result.response.get("assessments") or [])
        ]
        any_usage_reported: Final = any(chunk_result.response.get("usage") for chunk_result in chunk_results)

        merged: Final[BedrockGuardrailResponse] = cast(  # cast-ok: TypedDict assembled from a comprehension
            BedrockGuardrailResponse,
            {key: value for chunk_result in chunk_results for key, value in chunk_result.response.items()},
        )
        if merged_action is not None:
            merged["action"] = merged_action
        if merged_outputs and any_masked:
            merged["outputs"] = merged_outputs
            merged["output"] = merged_outputs
        if merged_assessments:
            merged["assessments"] = merged_assessments
        if any_usage_reported:
            merged["usage"] = BedrockGuardrail._sum_bedrock_guardrail_usage(chunk_results)
        return merged

    @staticmethod
    def _sum_bedrock_guardrail_usage(
        chunk_results: Sequence[BedrockContentChunkResult],
    ) -> BedrockGuardrailUsage:
        """Sum each chunk's ``usage`` counters field-by-field into one totals dict.

        Keys are taken from the responses rather than from a fixed list, so a counter
        this code does not know about (AWS has added several) is still summed and
        reported instead of being silently dropped to zero."""
        return BedrockGuardrail._sum_usage_counters(
            tuple(chunk_result.response.get("usage") or {} for chunk_result in chunk_results)
        )

    @staticmethod
    def _sum_usage_counters(usages: Sequence[BedrockGuardrailUsage]) -> BedrockGuardrailUsage:
        return cast(  # cast-ok: TypedDict assembled from a comprehension
            BedrockGuardrailUsage,
            {
                key: sum(usage.get(key) or 0 for usage in usages)
                for key in dict.fromkeys(key for usage in usages for key in usage)
            },
        )

    @staticmethod
    def _group_fragment_units(
        chunk_results: Sequence[BedrockContentChunkResult],
    ) -> tuple[tuple[BedrockContentChunkResult, ...], ...]:
        """Group consecutive text-fragment chunk results back into the one content
        item each group came from, leaving every ordinary chunk result as a unit of
        one.

        The group size is read off the results themselves rather than assumed,
        because a single content item can be bisected repeatedly: two levels of
        splitting yield four fragments for one item, not two. Assuming a fixed pair
        here would emit two outputs for one message and shift every later message's
        masked text onto the wrong message."""

        def advance(carried: tuple[int, bool], result: BedrockContentChunkResult) -> tuple[int, bool]:
            remaining, _ = carried
            if remaining == 0:
                return max(1, result.fragment_group_size) - 1, True
            return remaining - 1, False

        starts: Final = tuple(
            index
            for index, (_, starts_unit) in enumerate(tuple(accumulate(chunk_results, advance, initial=(0, False)))[1:])
            if starts_unit
        )
        return tuple(tuple(chunk_results[start:end]) for start, end in zip(starts, starts[1:] + (len(chunk_results),)))

    @staticmethod
    def _merge_logical_unit_outputs(
        unit: tuple[BedrockContentChunkResult, ...],
    ) -> tuple[tuple[BedrockGuardrailOutput, ...], bool]:
        """Reduce one logical unit (a fragment group of any size, or a single chunk
        result) to the ``BedrockGuardrailOutput`` entries it contributes to the
        merged response, plus whether any masking actually happened in it.

        Per AWS's documented ApplyGuardrail contract, a single call's
        ``outputs`` is positionally parallel to the ``content`` items *of that
        call*: an entry per item when anything in the call was masked, or an
        empty list when nothing in the whole call was masked. Downstream
        masking (``_apply_masking_to_messages``) walks the merged ``outputs``
        by a single running index across the *original, unchunked* message
        list, so a later chunk's masked text must land at the same global
        position it would have if chunking had never happened. So every item
        -- masked or not -- always contributes exactly one entry here, falling
        back to that item's own original (unmasked) text when its chunk
        returned no output for it. A chunk that returns a nonzero output count
        not equal to its item count is passed through as-is instead of guessed
        at, since AWS's docs don't cover partial masking within one multi-item
        call.

        A unit holding more than one result is a fragment group: every result in it
        is one fragment of a single content item's text, so the group collapses to
        one entry built from each fragment's masked text (or that fragment's own
        original text where it came back unmasked), concatenated in order. This
        holds for any group size, not only two.
        """
        if len(unit) > 1:

            def fragment_outputs(result: BedrockContentChunkResult) -> tuple[BedrockGuardrailOutput, ...]:
                return tuple(result.response.get("outputs") or result.response.get("output") or ())

            def fragment_text(result: BedrockContentChunkResult) -> str:
                source: Final = (result.content[0].get("text") or {}).get("text") or ""
                outputs: Final = fragment_outputs(result)
                masked: Final = outputs[0].get("text") if outputs else None
                return masked if masked is not None else source

            merged_text: Final = "".join(fragment_text(result) for result in unit)
            any_masked: Final = any(fragment_outputs(result) for result in unit)
            return (BedrockGuardrailOutput(text=merged_text),), any_masked

        (chunk_result,) = unit
        chunk_outputs: Final = chunk_result.response.get("outputs") or chunk_result.response.get("output") or ()
        if len(chunk_outputs) == len(chunk_result.content):
            return tuple(chunk_outputs), bool(chunk_outputs)
        if not chunk_outputs:
            return tuple(
                BedrockGuardrailOutput(text=(item.get("text") or {}).get("text") or "") for item in chunk_result.content
            ), False
        return tuple(chunk_outputs), True

    async def _sign_and_post(
        self,
        prepared_request: "AWSPreparedRequest",
        request_data: dict[str, object] | None,
        event_type: GuardrailEventHooks,
        start_time: "datetime",
        log_transport_failure: bool = True,
    ) -> httpx.Response:
        """POST a signed Bedrock request, logging+raising on network/HTTP errors.

        Shared by both the ApplyGuardrail and InvokeGuardrailChecks paths so their
        transport-error handling cannot drift. Returns the raw ``httpx.Response`` on
        success (including non-2xx that httpx did not raise on); the 200-path logging,
        status and tracing stay with each caller because the two APIs report differently.

        ``log_transport_failure=False`` suppresses the ``guardrail_failed_to_respond``
        entry for a non-200 that is re-raised as an ``HTTPException``, for callers that
        own consolidated per-request logging. The ApplyGuardrail path needs this:
        ``AsyncHTTPHandler.post`` calls ``raise_for_status()``, so every non-200 lands
        in this handler, and one logical request can legitimately produce several of
        them (a too-large probe, then each rejected bisection level) while still
        succeeding overall. Logging per attempt would report a recovered request as
        several failures plus a success.

        The connection-level branch below (timeout, endpoint down) still logs
        unconditionally: it re-raises the original exception rather than an
        ``HTTPException``, so no consolidating caller catches it, and suppressing it
        would drop the only record of the failure.
        """
        try:
            return await self.async_handler.post(
                url=prepared_request.url,
                data=prepared_request.body,
                headers=prepared_request.headers,
                timeout=self.timeout,
            )
        except HTTPException:
            # Propagate HTTPException (e.g. from non-200 path) as-is
            raise
        except Exception as e:
            # If this is an HTTP error with a response body (e.g. httpx.HTTPStatusError),
            # extract the AWS error message and propagate it
            err_response: Final = getattr(e, "response", None)
            if isinstance(err_response, httpx.Response):
                try:
                    (
                        status_code,
                        detail_message,
                    ) = self._parse_bedrock_guardrail_error_response(err_response)
                    if log_transport_failure:
                        self.add_standard_logging_guardrail_information_to_request_data(
                            guardrail_provider=self.guardrail_provider,
                            guardrail_json_response={"error": detail_message},
                            request_data=request_data if request_data is not None else {},
                            guardrail_status="guardrail_failed_to_respond",
                            start_time=start_time.timestamp(),
                            end_time=datetime.now(timezone.utc).timestamp(),
                            duration=(datetime.now(timezone.utc) - start_time).total_seconds(),
                            event_type=event_type,
                        )
                    raise HTTPException(status_code=status_code, detail=detail_message) from e
                except HTTPException:
                    raise
            # Endpoint down, timeout, or other HTTP/network errors
            verbose_proxy_logger.error("Bedrock AI: failed to make guardrail request: %s", str(e))
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_provider=self.guardrail_provider,
                guardrail_json_response={"error": str(e)},
                request_data=request_data if request_data is not None else {},
                guardrail_status="guardrail_failed_to_respond",
                start_time=start_time.timestamp(),
                end_time=datetime.now(timezone.utc).timestamp(),
                duration=(datetime.now(timezone.utc) - start_time).total_seconds(),
                event_type=event_type,
            )
            raise

    ###########  InvokeGuardrailChecks (resource-less, detect-only) ############

    @staticmethod
    def _chunk_texts_into_checks_messages(
        role: Literal["user", "assistant", "system"], texts: Sequence[str]
    ) -> list[BedrockChecksMessage]:
        """Group ``texts`` into role-tagged messages of <= the API content-block cap.

        A source message with more text blocks than the per-message limit is split
        across multiple messages so EVERY block is scanned. Truncating instead would
        let a user hide prohibited content past the limit (guardrail bypass).
        """
        cap: Final = _BEDROCK_CHECKS_MAX_CONTENT_BLOCKS
        return [
            BedrockChecksMessage(
                role=role,
                content=[{"text": text} for text in texts[start : start + cap]],
            )
            for start in range(0, len(texts), cap)
        ]

    def _build_invoke_guardrail_checks_messages(
        self,
        source: Literal["INPUT", "OUTPUT"],
        messages: list[AllMessageValues] | None = None,
        response: litellm.ModelResponse | None = None,
    ) -> list[BedrockChecksMessage]:
        """Build the role-tagged `messages` array for InvokeGuardrailChecks.

        INPUT scans the request messages, OUTPUT scans the model response as an
        ``assistant`` turn. Every non-empty text block of every message is scanned;
        messages exceeding the per-message content-block cap are split into multiple
        messages rather than truncated.

        INPUT content is tagged ``user`` regardless of the caller-supplied role.
        Bedrock excludes ``system`` content from prompt-attack evaluation, so
        trusting a caller's ``system``/``developer`` label would let an injection
        avoid the promptAttack check. At the proxy every INPUT message is
        caller-controlled, so all of it is treated as untrusted user input, matching
        AWS guidance to tag untrusted content as user input.
        """
        if source == "OUTPUT":
            # Reuse the ApplyGuardrail output extractor (single source of truth for
            # pulling assistant text out of a ModelResponse), then re-tag as an
            # assistant turn for the role-based InvokeGuardrailChecks payload.
            output_request: Final = self._create_bedrock_output_content_request(response=response)
            output_texts: Final = [
                text for item in output_request.get("content") or [] if (text := (item.get("text") or {}).get("text"))
            ]
            return self._chunk_texts_into_checks_messages("assistant", output_texts)

        return [
            checks_message
            for message in messages or []
            for checks_message in self._chunk_texts_into_checks_messages(
                "user",
                [block.text for block in self.get_content_items_for_message(message) or [] if block.text],
            )
        ]

    async def _make_invoke_guardrail_checks_request(
        self,
        source: Literal["INPUT", "OUTPUT"],
        messages: list[AllMessageValues] | None = None,
        response: litellm.ModelResponse | None = None,
        request_data: dict | None = None,
        logging_event_type: GuardrailEventHooks | None = None,
    ) -> BedrockGuardrailResponse:
        """Run the resource-less InvokeGuardrailChecks API and enforce thresholds.

        Detect-only: the API returns scores, never rewritten content. We map scores
        to a block decision via the configured thresholds. On a pass we return an
        empty ``BedrockGuardrailResponse`` (downstream masking treats it as a no-op).
        """
        start_time: Final = datetime.now(timezone.utc)

        checks_messages: Final = self._build_invoke_guardrail_checks_messages(
            source=source, messages=messages, response=response
        )
        if not checks_messages:
            # Nothing to scan (e.g. tool-only turn) -> allow, like ApplyGuardrail does.
            return BedrockGuardrailResponse()

        api_key: Final[str | None] = (
            request_data.get("api_key")
            if request_data
            and self._request_api_key_is_a_bedrock_credential(
                cast(Mapping[str, object], request_data)  # cast-ok: the request body is an untyped dict
            )
            else None
        )
        credentials, aws_region_name = await run_aws_signing(self._load_credentials, api_key=api_key)
        body: Final[dict[str, object]] = {"messages": checks_messages, "checks": self.checks}

        prepared_request: Final = await run_aws_signing(
            self._prepare_request,
            credentials=credentials,
            data=body,
            optional_params=self.optional_params,
            aws_region_name=aws_region_name,
            api_key=api_key,
            request_path=_BEDROCK_INVOKE_GUARDRAIL_CHECKS_PATH,
        )
        verbose_proxy_logger.debug("Bedrock InvokeGuardrailChecks request url: %s", prepared_request.url)

        event_type: Final = logging_event_type or (
            GuardrailEventHooks.pre_call if source == "INPUT" else GuardrailEventHooks.post_call
        )

        httpx_response: Final = await self._sign_and_post(
            prepared_request=prepared_request,
            request_data=request_data,
            event_type=event_type,
            start_time=start_time,
        )

        if httpx_response.status_code != 200:
            status_code, detail_message = self._parse_bedrock_guardrail_error_response(httpx_response)
            verbose_proxy_logger.error(
                "Bedrock InvokeGuardrailChecks: error response. Status %s: %s",
                httpx_response.status_code,
                detail_message,
            )
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_provider=self.guardrail_provider,
                guardrail_json_response={"error": detail_message},
                request_data=request_data if request_data is not None else {},
                guardrail_status="guardrail_failed_to_respond",
                start_time=start_time.timestamp(),
                end_time=datetime.now(timezone.utc).timestamp(),
                duration=(datetime.now(timezone.utc) - start_time).total_seconds(),
                event_type=event_type,
            )
            raise HTTPException(status_code=status_code, detail=detail_message)

        try:
            json_response: Final = TypeAdapter(BedrockGuardrailChecksResponse).validate_python(httpx_response.json())
        except (ValidationError, ValueError) as e:
            verbose_proxy_logger.error("Bedrock InvokeGuardrailChecks: unparseable 200 response: %s", str(e))
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_provider=self.guardrail_provider,
                guardrail_json_response={"error": str(e)},
                request_data=request_data if request_data is not None else {},
                guardrail_status="guardrail_failed_to_respond",
                start_time=start_time.timestamp(),
                end_time=datetime.now(timezone.utc).timestamp(),
                duration=(datetime.now(timezone.utc) - start_time).total_seconds(),
                event_type=event_type,
            )
            raise HTTPException(
                status_code=500,
                detail={"error": "Bedrock InvokeGuardrailChecks returned an unexpected response shape"},
            ) from e
        violations: Final = self._collect_invoke_checks_violations(json_response)

        # Log a copy with PII location offsets stripped: offsets + the (separately
        # logged) request messages would otherwise reconstruct the detected PII span.
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_provider=self.guardrail_provider,
            guardrail_json_response=self._sanitize_invoke_checks_response_for_logging(json_response),
            request_data=request_data if request_data is not None else {},
            guardrail_status=self._get_invoke_checks_status(bool(violations)),
            start_time=start_time.timestamp(),
            end_time=datetime.now(timezone.utc).timestamp(),
            duration=(datetime.now(timezone.utc) - start_time).total_seconds(),
            event_type=event_type,
            tracing_detail=self._build_invoke_checks_tracing_detail(violations) if violations else None,
        )

        if violations:
            raise self._get_block_exception_for_checks(violations, request_data=request_data)

        return BedrockGuardrailResponse()

    def _collect_invoke_checks_violations(
        self, response: BedrockGuardrailChecksResponse | None
    ) -> list[BedrockChecksViolation]:
        """Return the check results whose score meets/exceeds the configured threshold.

        Only checks present in the configured ``checks`` block are evaluated; a
        threshold of ``None`` makes that check detect-only (never contributes a
        violation). A truncated sensitiveInformation result counts as a violation
        (fail closed: omitted detections were never scored). Only the non-sensitive
        label (category/type) and the numeric score are kept -- never offsets or
        matched text.
        """
        results: Final = (response or {}).get("results") or {}
        score_checks: Final = (
            ("contentFilter", results.get("contentFilter"), self.content_filter_threshold),
            ("promptAttack", results.get("promptAttack"), self.prompt_attack_threshold),
        )

        configured_checks: Final = self.checks or {}
        violations: Final[list[BedrockChecksViolation]] = []
        for check_key, score_result, threshold in score_checks:
            if threshold is None or check_key not in configured_checks:
                continue
            for entry in (score_result or {}).get("results") or []:
                score = entry.get("severityScore")
                if isinstance(score, (int, float)) and float(score) >= threshold:
                    violations.append(
                        {"check": check_key, "category": entry.get("category"), "severityScore": float(score)}
                    )
        pii_threshold: Final = self.pii_confidence_threshold
        if pii_threshold is not None and "sensitiveInformation" in configured_checks:
            pii_result: Final = results.get("sensitiveInformation") or {}
            if pii_result.get("truncated"):
                violations.append({"check": "sensitiveInformation", "truncated": True})
            for pii_entry in pii_result.get("results") or []:
                confidence = pii_entry.get("confidenceScore")
                if isinstance(confidence, (int, float)) and float(confidence) >= pii_threshold:
                    violations.append(
                        {
                            "check": "sensitiveInformation",
                            "type": pii_entry.get("type"),
                            "confidenceScore": float(confidence),
                        }
                    )
        return violations

    @staticmethod
    def _sanitize_invoke_checks_response_for_logging(
        response: BedrockGuardrailChecksResponse,
    ) -> dict[str, object]:
        """Strip PII location offsets from a checks response before it is logged."""
        sanitized: Final = copy.deepcopy(dict(response))
        sensitive: Final = decoded_json_object(
            decoded_json_object(sanitized.get("results") or {}).get("sensitiveInformation") or {}
        )
        for entry in iter_items(sensitive.get("results") or []):
            if isinstance(pii_entry := as_str_mapping(entry), dict):
                for key in _BEDROCK_CHECKS_PII_LOCATION_KEYS:
                    pii_entry.pop(key, None)
        return sanitized

    @staticmethod
    def _get_invoke_checks_status(over_threshold: bool) -> GuardrailStatus:
        return "guardrail_intervened" if over_threshold else "success"

    @staticmethod
    def _build_invoke_checks_tracing_detail(
        violations: Sequence[BedrockChecksViolation],
    ) -> GuardrailTracingDetail:
        tracing_detail: Final[GuardrailTracingDetail] = {}
        categories: Final = [
            label
            for label in (v.get("category") or v.get("type") for v in violations)
            if isinstance(label, str) and label
        ]
        if categories:
            tracing_detail["violation_categories"] = categories
        tracing_detail["guardrail_action"] = "GUARDRAIL_INTERVENED" if violations else "NONE"
        return tracing_detail

    def _get_block_exception_for_checks(
        self, violations: Sequence[BedrockChecksViolation], request_data: dict | None = None
    ) -> HTTPException | ModifyResponseException:
        """Build the block exception for an over-threshold InvokeGuardrailChecks result.

        Mirrors ``_get_http_exception_for_blocked_guardrail``'s return-type branching.
        The detail carries only non-sensitive labels + scores (no offsets / raw input).
        """
        if self.disable_exception_on_block is True:
            _request_data: Final = request_data or {}
            return ModifyResponseException(
                message="Violated guardrail policy",
                model=_request_data.get("model", "bedrock-guardrail"),
                request_data=_request_data,
                guardrail_name=self.guardrail_name,
            )
        return HTTPException(
            status_code=400,
            detail={
                "error": "Violated guardrail policy",
                "bedrock_guardrail_checks": violations,
            },
        )

    def _check_bedrock_response_for_exception(self, response: object) -> bool:
        """
        Return True if the Bedrock ApplyGuardrail response indicates an exception.

        Works with real httpx.Response objects and MagicMock responses used in tests.
        """
        payload = None

        try:
            json_method: Final = getattr(response, "json", None)
            if callable(json_method):
                payload = json_method()
        except Exception:
            payload = None

        if payload is None:
            try:
                raw: Final = getattr(response, "content", None)
                if isinstance(raw, (bytes, bytearray)):
                    payload = _DECODED_JSON.validate_python(json.loads(raw.decode("utf-8")))
                else:
                    text: Final = getattr(response, "text", None)
                    if isinstance(text, str):
                        payload = _DECODED_JSON.validate_python(json.loads(text))
            except Exception:
                # Can't parse -> assume no explicit Exception marker
                return False

        if not isinstance(payload, dict):
            return False

        return "Exception" in payload.get("Output", {}).get("__type", "")

    def _get_bedrock_guardrail_response_status(self, response: httpx.Response) -> GuardrailStatus:
        """
        Get the status of the bedrock guardrail response.

        Returns:
            "success": Content allowed through with no violations
            "guardrail_intervened": Content blocked due to policy violations
            "guardrail_failed_to_respond": Technical error or API failure
        """
        if response.status_code == 200:
            if self._check_bedrock_response_for_exception(response):
                return "guardrail_failed_to_respond"

            # Check if the guardrail would block content
            try:
                _json_response: Final[BedrockGuardrailResponse] = response.json()
                bedrock_guardrail_response: Final = BedrockGuardrailResponse(**_json_response)
                if self._should_raise_guardrail_blocked_exception(bedrock_guardrail_response):
                    return "guardrail_intervened"
            except Exception:
                pass

            return "success"
        return "guardrail_failed_to_respond"

    def _parse_bedrock_guardrail_error_response(self, response: httpx.Response) -> tuple[int, str]:
        """
        Parse AWS Bedrock guardrail error response body to extract status code and message.

        AWS may return shapes like {"message": "..."} or {"error": {"message": "..."}}.
        Returns (status_code, message) for use in HTTPException.
        """
        return (response.status_code, redact_aws_sigv4_echoes(_bedrock_guardrail_error_message(response)))

    def _build_tracing_detail(
        self, response: BedrockGuardrailResponse, aws_region_name: str | None
    ) -> GuardrailTracingDetail:
        """
        Build the tracing detail from the raw Bedrock response, before
        redaction, so downstream loggers (OTEL, Langfuse, ...) get the
        actual category names rather than the "[REDACTED]" sentinel that
        replaces customWords.match later. Bedrock's top-level ``action``
        field ("GUARDRAIL_INTERVENED" or "NONE") is also surfaced so the
        OTEL integration can expose it as a queryable span attribute
        without re-parsing the redacted guardrail_response blob.
        """
        violation_categories: Final = self._extract_violation_category_names(response)
        bedrock_action: Final = response.get("action")
        categories_detail: Final[GuardrailTracingDetail] = {"violation_categories": violation_categories}
        action_detail: Final[GuardrailTracingDetail] = {"guardrail_action": bedrock_action}
        tracing_detail: Final[GuardrailTracingDetail] = {
            **(categories_detail if violation_categories else _NO_TRACING_DETAIL),
            **(action_detail if isinstance(bedrock_action, str) else _NO_TRACING_DETAIL),
            **self._usage_tracing_detail(response.get("usage"), aws_region_name),
        }
        return tracing_detail

    @staticmethod
    def _usage_tracing_detail(
        usage: BedrockGuardrailUsage | None, aws_region_name: str | None
    ) -> GuardrailTracingDetail:
        if not isinstance(usage, dict):
            return _NO_TRACING_DETAIL
        usage_units: Final = {key: value for key, value in usage.items() if isinstance(value, int)}
        if not usage_units:
            return _NO_TRACING_DETAIL
        cost_by_unit: Final = bedrock_guardrail_cost_by_unit(usage_units=usage_units, aws_region_name=aws_region_name)
        priced_detail: Final[GuardrailTracingDetail] = {"guardrail_cost_by_unit": cost_by_unit}
        usage_detail: Final[GuardrailTracingDetail] = {
            "guardrail_usage": usage_units,
            "guardrail_cost": guardrail_cost_total(cost_by_unit),
            **(priced_detail if cost_by_unit is not None else _NO_TRACING_DETAIL),
        }
        return usage_detail

    def _extract_violation_category_names(self, response: BedrockGuardrailResponse) -> list[str]:
        """
        Flatten the BLOCKED assessments into a list of human-readable category
        names suitable for queryable OTEL / standard-logging attributes.

        SECURITY: only emits the non-sensitive policy *label* (topic name,
        content-filter type, PII entity type, named-regex name). The raw
        ``match`` field is intentionally NOT used — it carries the user's
        original input that triggered the rule (e.g. a credit-card number
        that hit a regex, or the literal custom word). Surfacing it to
        telemetry would re-introduce the sensitive content the guardrail
        was supposed to keep out. Entries that only have a ``match`` (bare
        customWords, unnamed regexes) are therefore skipped — operators
        can still see the count in ``_extract_blocked_assessments`` which
        feeds the HTTP error detail.
        """
        names: Final[list[str]] = []
        for block in self._extract_blocked_assessments(response):
            for match in block.get("matches", []) or []:
                # Allow-list non-sensitive labels only. Never fall back to
                # `match.get("match")` — that's user-submitted content.
                label = match.get("name") or match.get("type")
                if isinstance(label, str) and label:
                    names.append(label)
        return names

    def _extract_blocked_assessments(self, response: BedrockGuardrailResponse) -> list[dict]:
        """
        Walk the Bedrock guardrail response and emit a structured list of
        BLOCKED assessment entries describing exactly which policies fired.

        Mirrors the iteration in `_should_raise_guardrail_blocked_exception()`
        but produces a list of `{policy, matches}` dicts instead of a bool.
        Each `match` carries the originating subcategory, type, action, and
        matched term where available, so the client can render a precise
        explanation of the violation.
        """
        blocked: Final[list[dict[str, object]]] = []
        assessments: Final = response.get("assessments", []) or []

        for assessment in assessments:
            # Topic policy
            topic_policy = assessment.get("topicPolicy")
            if topic_policy:
                topic_matches = [
                    {
                        "category": "topics",
                        "name": t.get("name"),
                        "type": t.get("type"),
                        "action": t.get("action"),
                    }
                    for t in (topic_policy.get("topics") or [])
                    if t.get("action") == "BLOCKED"
                ]
                if topic_matches:
                    blocked.append({"policy": "topicPolicy", "matches": topic_matches})

            # Content policy
            content_policy = assessment.get("contentPolicy")
            if content_policy:
                content_matches = [
                    {
                        "category": "filters",
                        "type": f.get("type"),
                        "confidence": f.get("confidence"),
                        "filterStrength": f.get("filterStrength"),
                        "action": f.get("action"),
                    }
                    for f in (content_policy.get("filters") or [])
                    if f.get("action") == "BLOCKED"
                ]
                if content_matches:
                    blocked.append({"policy": "contentPolicy", "matches": content_matches})

            # Word policy
            word_policy = assessment.get("wordPolicy")
            if word_policy:
                word_matches: list[dict[str, object]] = []
                for w in word_policy.get("customWords") or []:
                    if w.get("action") == "BLOCKED":
                        word_matches.append(
                            {
                                "category": "customWords",
                                "match": w.get("match"),
                                "action": w.get("action"),
                            }
                        )
                for mw in word_policy.get("managedWordLists") or []:
                    if mw.get("action") == "BLOCKED":
                        word_matches.append(
                            {
                                "category": "managedWordLists",
                                "type": mw.get("type"),
                                "match": mw.get("match"),
                                "action": mw.get("action"),
                            }
                        )
                if word_matches:
                    blocked.append({"policy": "wordPolicy", "matches": word_matches})

            # Sensitive information policy (PII)
            sensitive_info = assessment.get("sensitiveInformationPolicy")
            if sensitive_info:
                pii_matches: list[dict[str, object]] = []
                for p in sensitive_info.get("piiEntities") or []:
                    if p.get("action") == "BLOCKED":
                        pii_matches.append(
                            {
                                "category": "piiEntities",
                                "type": p.get("type"),
                                "match": p.get("match"),
                                "action": p.get("action"),
                            }
                        )
                for r in sensitive_info.get("regexes") or []:
                    if r.get("action") == "BLOCKED":
                        pii_matches.append(
                            {
                                "category": "regexes",
                                "name": r.get("name"),
                                "regex": r.get("regex"),
                                "match": r.get("match"),
                                "action": r.get("action"),
                            }
                        )
                if pii_matches:
                    blocked.append(
                        {
                            "policy": "sensitiveInformationPolicy",
                            "matches": pii_matches,
                        }
                    )

            # Contextual grounding policy
            contextual = assessment.get("contextualGroundingPolicy")
            if contextual:
                grounding_matches = [
                    {
                        "category": "filters",
                        "type": f.get("type"),
                        "threshold": f.get("threshold"),
                        "score": f.get("score"),
                        "action": f.get("action"),
                    }
                    for f in (contextual.get("filters") or [])
                    if f.get("action") == "BLOCKED"
                ]
                if grounding_matches:
                    blocked.append(
                        {
                            "policy": "contextualGroundingPolicy",
                            "matches": grounding_matches,
                        }
                    )

        return blocked

    def _get_http_exception_for_blocked_guardrail(
        self, response: BedrockGuardrailResponse, request_data: dict | None = None
    ) -> HTTPException | ModifyResponseException:
        """
        Get the HTTP exception for a blocked guardrail.
        """
        bedrock_guardrail_output_text: str = ""
        outputs: Final[list[BedrockGuardrailOutput] | None] = response.get("outputs", []) or []
        if outputs:
            for output in outputs:
                if output.get("text"):
                    bedrock_guardrail_output_text += output.get("text") or ""

        if self.disable_exception_on_block is True:
            _request_data: Final = request_data or {}
            return ModifyResponseException(
                message=bedrock_guardrail_output_text,
                model=_request_data.get("model", "bedrock-guardrail"),
                request_data=_request_data,
                guardrail_name=self.guardrail_name,
            )

        detail: Final[dict[str, object]] = {
            "error": "Violated guardrail policy",
            "bedrock_guardrail_response": bedrock_guardrail_output_text,
        }
        if self.guardrailIdentifier:
            detail["guardrailIdentifier"] = self.guardrailIdentifier
        if self.guardrailVersion:
            detail["guardrailVersion"] = self.guardrailVersion

        assessments: Final = self._extract_blocked_assessments(response)
        if assessments:
            detail["assessments"] = _redact_assessment_match_fields(assessments)

        return HTTPException(status_code=400, detail=detail)

    def _should_raise_guardrail_blocked_exception(self, response: BedrockGuardrailResponse) -> bool:
        """
        Only raise exception for "BLOCKED" actions, not for "ANONYMIZED" actions.

        If `self.mask_request_content` or `self.mask_response_content` is set to `True`,
        then use the output from the guardrail to mask the request or response content.

        However, even with masking enabled, content with action="BLOCKED" should still
        raise an exception, only content with action="ANONYMIZED" should be masked.
        """

        # if no intervention, return False
        if response.get("action") != "GUARDRAIL_INTERVENED":
            return False

        # Check assessments to determine if any actions were BLOCKED (vs ANONYMIZED)
        # NOTE: Use `.get("k") or []` not `.get("k", [])` — Bedrock can return explicit
        # JSON null; dict.get("k", []) then yields None, and `for x in None` raises.
        assessments: Final = response.get("assessments") or []
        if not assessments:
            return False

        for assessment in assessments:
            # Check topic policy
            topic_policy = assessment.get("topicPolicy")
            if topic_policy:
                topics = topic_policy.get("topics") or []
                for topic in topics:
                    if topic.get("action") == "BLOCKED":
                        return True

            # Check content policy
            content_policy = assessment.get("contentPolicy")
            if content_policy:
                filters = content_policy.get("filters") or []
                for filter_item in filters:
                    if filter_item.get("action") == "BLOCKED":
                        return True

            # Check word policy
            word_policy = assessment.get("wordPolicy")
            if word_policy:
                custom_words = word_policy.get("customWords") or []
                for custom_word in custom_words:
                    if custom_word.get("action") == "BLOCKED":
                        return True
                managed_words = word_policy.get("managedWordLists") or []
                for managed_word in managed_words:
                    if managed_word.get("action") == "BLOCKED":
                        return True

            # Check sensitive information policy
            sensitive_info_policy = assessment.get("sensitiveInformationPolicy")
            if sensitive_info_policy:
                pii_entities = sensitive_info_policy.get("piiEntities") or []
                if pii_entities:
                    for pii_entity in pii_entities:
                        if pii_entity.get("action") == "BLOCKED":
                            return True
                regexes = sensitive_info_policy.get("regexes") or []
                if regexes:
                    for regex in regexes:
                        if regex.get("action") == "BLOCKED":
                            return True

            # Check contextual grounding policy
            contextual_grounding_policy = assessment.get("contextualGroundingPolicy")
            if contextual_grounding_policy:
                grounding_filters = contextual_grounding_policy.get("filters") or []
                for grounding_filter in grounding_filters:
                    if grounding_filter.get("action") == "BLOCKED":
                        return True

        # If we got here, intervention occurred but no BLOCKED actions found
        # This means all actions were ANONYMIZED or NONE, so don't raise exception
        return False

    async def async_scan_request_attachments(
        self,
        data: dict[str, object],  # mutable-ok: proxy request body dict, mutated by the logging helper
        call_type: CallTypesLiteral,
        event_type: GuardrailEventHooks = GuardrailEventHooks.pre_call,
    ) -> None:
        if overrides_bedrock_call(self):
            return
        attachments: Final = find_request_attachments(
            data,
            call_type,
            skip_tool_messages=effective_skip_tool_message_for_guardrail(self),
            latest_user_message_only=self.experimental_use_latest_role_message_only,
            scan_only_tool_results=effective_scan_only_tool_results_for_guardrail(self),
        )
        images: Final = attachments.images if self.checks is None else ()
        unscannable: Final = attachments.unscannable + tuple("image" for _ in attachments.images if self.checks)
        if unscannable:
            if not self.skip_unscannable_attachments:
                raise self._unscannable_attachments_exception(unscannable, request_data=data, event_type=event_type)
            verbose_proxy_logger.warning(
                "Bedrock Guardrail %s: letting %d unscannable attachment(s) through unscanned because "
                "skip_unscannable_attachments is enabled",
                self.guardrail_name,
                len(unscannable),
            )
        if attachments.document_texts:
            await self._scan_document_texts(attachments.document_texts, request_data=data, event_type=event_type)
        if not images:
            return
        try:
            for start in range(0, len(images), _BEDROCK_APPLY_GUARDRAIL_MAX_IMAGES):
                await self.async_scan_images(
                    images[start : start + _BEDROCK_APPLY_GUARDRAIL_MAX_IMAGES],
                    request_data=data,
                    source="INPUT",
                    event_type=event_type,
                )
        except (HTTPException, ModifyResponseException):
            raise
        except Exception as e:
            if event_type != GuardrailEventHooks.pre_call:
                raise
            verbose_proxy_logger.error("Bedrock Guardrail: Failed to scan attachments: %s", str(e))
            raise Exception(f"Bedrock guardrail failed: {e}") from e  # noqa: TRY002  # same error the text scan raises

    async def async_scan_images(
        self,
        images: Sequence[BedrockContentItem],
        request_data: dict[str, object],  # mutable-ok: proxy request body dict, mutated by the logging helper
        source: Literal["INPUT", "OUTPUT"],
        event_type: GuardrailEventHooks,
    ) -> BedrockGuardrailResponse:
        api_key: Final = (
            request_data.get("api_key") if self._request_api_key_is_a_bedrock_credential(request_data) else None
        )
        return await self._apply_guardrail_to_content(
            content=images,
            bedrock_request_data={
                "source": source,
                **_allowed_dynamic_body_params(
                    self.get_guardrail_dynamic_request_body_params(request_data=request_data)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]  # the base helper returns an untyped dict
                ),
            },
            api_key=api_key if isinstance(api_key, str) else None,
            request_data=request_data,
            event_type=event_type,
            start_time=datetime.now(timezone.utc),
            allow_chunking=False,
        )

    async def _scan_document_texts(
        self,
        document_texts: Sequence[str],
        request_data: dict[str, object],  # mutable-ok: proxy request body dict, mutated by the logging helper
        event_type: GuardrailEventHooks,
    ) -> None:
        response: Final = await self.make_bedrock_api_request(
            source="INPUT",
            messages=[{"role": "user", "content": text} for text in document_texts],
            request_data=request_data,
            logging_event_type=event_type,
        )
        if response.get("action") == "GUARDRAIL_INTERVENED":
            raise self._unscannable_attachments_exception(
                tuple("document (text the guardrail would mask)" for _ in document_texts),
                request_data=request_data,
                event_type=event_type,
            )

    def _unscannable_attachments_exception(
        self,
        unscannable: Sequence[str],
        request_data: dict[str, object],  # mutable-ok: proxy request body dict, mutated by the logging helper
        event_type: GuardrailEventHooks,
    ) -> HTTPException | ModifyResponseException:
        return self._logged_policy_block_exception(
            reason=(
                f"Bedrock guardrail cannot scan {len(unscannable)} attachment(s) "
                f"({', '.join(sorted(frozenset(unscannable)))}), so the request was blocked"
            ),
            guardrail_json_response={"unscannable_attachments": list(unscannable)},
            request_data=request_data,
            event_type=event_type,
        )

    def _logged_policy_block_exception(
        self,
        reason: str,
        guardrail_json_response: dict[str, object],  # mutable-ok: the logging helper's payload type
        request_data: dict[str, object],  # mutable-ok: proxy request body dict, mutated by the logging helper
        event_type: GuardrailEventHooks,
    ) -> HTTPException | ModifyResponseException:
        self._log_policy_block(guardrail_json_response, request_data, event_type)
        return self._policy_block_exception(reason, request_data)

    def _log_policy_block(
        self,
        guardrail_json_response: dict[str, object],  # mutable-ok: the logging helper's payload type
        request_data: dict[str, object],  # mutable-ok: proxy request body dict, mutated by the logging helper
        event_type: GuardrailEventHooks,
    ) -> None:
        now: Final = datetime.now(timezone.utc).timestamp()
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_provider=self.guardrail_provider,
            guardrail_json_response=guardrail_json_response,
            request_data=request_data,
            guardrail_status="guardrail_intervened",
            start_time=now,
            end_time=now,
            duration=0.0,
            event_type=event_type,
        )

    def _policy_block_exception(
        self,
        reason: str,
        request_data: dict[str, object] | None,  # mutable-ok: proxy request body dict the exception carries
    ) -> HTTPException | ModifyResponseException:
        if self.disable_exception_on_block is True:
            block_request_data: Final = request_data if request_data is not None else {}
            model: Final = block_request_data.get("model", "bedrock-guardrail")
            return ModifyResponseException(
                message=reason,
                model=model if isinstance(model, str) else "bedrock-guardrail",
                request_data=block_request_data,
                guardrail_name=self.guardrail_name,
            )
        identifiers: Final = {
            key: value
            for key, value in (
                ("guardrailIdentifier", self.guardrailIdentifier),
                ("guardrailVersion", self.guardrailVersion),
            )
            if value
        }
        return HTTPException(
            status_code=400, detail={"error": "Violated guardrail policy", "reason": reason, **identifiers}
        )

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],  # mutable-ok: the hook writes the guarded messages back into the request
        call_type: CallTypesLiteral,
    ) -> Exception | str | dict[str, object] | None:
        verbose_proxy_logger.debug("Inside Bedrock Pre-Call Hook for call_type: %s", call_type)

        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        event_type: Final[GuardrailEventHooks] = GuardrailEventHooks.pre_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            return data
        await self.async_scan_request_attachments(data=data, call_type=call_type, event_type=event_type)

        new_messages: Final = self.get_guardrails_messages_for_call_type(
            call_type=cast(CallTypes, call_type),
            data=data,
        )

        # Handle None case
        if new_messages is None:
            verbose_proxy_logger.debug("No messages found for call_type, skipping guardrail")
            return data

        filter_result: Final = self._prepare_guardrail_messages_for_role(messages=new_messages)

        filtered_messages: Final = filter_result.payload_messages
        if not filtered_messages:
            verbose_proxy_logger.debug("No user-role messages available for guardrail payload")
            return data

        #########################################################
        ########## 1. Make the Bedrock API request ##########
        #########################################################
        # A block with disable_exception_on_block=True raises ModifyResponseException
        # from make_bedrock_api_request; that propagates to the endpoint handler,
        # which returns a 200 whose message is the guardrail's blockedInputMessaging.
        bedrock_guardrail_response: Final = await self.make_bedrock_api_request(
            source="INPUT",
            messages=filtered_messages,
            request_data=data,
            logging_event_type=GuardrailEventHooks.pre_call,
        )
        #########################################################

        #########################################################
        ########## 2. Update the messages with the guardrail response ##########
        #########################################################
        updated_subset: Final = self._update_messages_with_updated_bedrock_guardrail_response(
            messages=filtered_messages,
            bedrock_guardrail_response=bedrock_guardrail_response,
        )
        if call_type not in _EMBEDDING_CALL_TYPES:
            data["messages"] = self._merge_filtered_messages(
                original_messages=filter_result.original_messages or new_messages,
                updated_target_messages=updated_subset,
                target_indices=filter_result.target_indices,
            )

        #########################################################
        ########## 3. Add the guardrail to the applied guardrails header ##########
        #########################################################
        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
        return data

    async def async_moderation_hook(
        self,
        data: dict[str, object],  # mutable-ok: the hook writes the guarded messages back into the request
        user_api_key_dict: UserAPIKeyAuth,
        call_type: CallTypesLiteral,
    ):
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        event_type: GuardrailEventHooks = GuardrailEventHooks.during_call
        if call_type == CallTypes.call_mcp_tool.value:
            event_type = GuardrailEventHooks.during_mcp_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            return

        await self.async_scan_request_attachments(data=data, call_type=call_type, event_type=event_type)

        new_messages: Final = self.get_guardrails_messages_for_call_type(
            call_type=cast(CallTypes, call_type),
            data=data,
        )

        if new_messages is None:
            verbose_proxy_logger.warning("Bedrock AI: not running guardrail. No messages in data")
            return

        filter_result: Final = self._prepare_guardrail_messages_for_role(messages=new_messages)
        filtered_messages: Final = filter_result.payload_messages
        if not filtered_messages:
            verbose_proxy_logger.debug("Bedrock AI: not running guardrail. No user-role messages")
            return

        scanned_messages: Final = (
            [
                *filtered_messages,
                *(
                    ChatCompletionUserMessage(role="user", content=text)
                    for text in self._anthropic_texts_missing_from_messages(data, filtered_messages)
                ),
            ]
            if call_type == CallTypes.anthropic_messages.value
            and self.experimental_use_latest_role_message_only is not True
            else filtered_messages
        )
        session_scan: Final = await self._scanned_only_new_texts(
            texts=self._message_texts(scanned_messages),
            request_data=data,
            logging_event_type=event_type,
            log_when_nothing_new=True,
        )
        if session_scan is True:
            if call_type not in _EMBEDDING_CALL_TYPES:
                unchanged_messages: Final = self._merge_filtered_messages(
                    original_messages=filter_result.original_messages or new_messages,
                    updated_target_messages=filtered_messages,
                    target_indices=filter_result.target_indices,
                )
                data["messages"] = unchanged_messages  # rebind-ok: post_call reads the request messages back
            add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
            return data

        #########################################################
        ########## 1. Make the Bedrock API request ##########
        #########################################################
        # A block with disable_exception_on_block=True raises ModifyResponseException
        # from make_bedrock_api_request. Because during_call runs in an asyncio.gather
        # alongside the LLM call (common_request_processing.py), swallowing the
        # exception here to set data["mock_response"] was ineffective: route_request
        # unpacked kwargs before this hook ran, and the LLM task's response was taken
        # unconditionally. Letting the exception propagate cancels the LLM task and
        # the endpoint handler returns the block response.
        bedrock_guardrail_response: Final = session_scan or await self.make_bedrock_api_request(
            source="INPUT",
            messages=scanned_messages,
            request_data=data,
            logging_event_type=event_type,
        )
        #########################################################

        #########################################################
        ########## 2. Update the messages with the guardrail response ##########
        #########################################################
        own_texts: Final = self._message_texts(filtered_messages)
        updated_subset: Final = (
            filtered_messages
            if tuple(self._extract_masked_texts_from_response(bedrock_guardrail_response)[: len(own_texts)])
            == own_texts
            else self._update_messages_with_updated_bedrock_guardrail_response(
                messages=filtered_messages,
                bedrock_guardrail_response=bedrock_guardrail_response,
            )
        )
        if call_type not in _EMBEDDING_CALL_TYPES:
            data["messages"] = self._merge_filtered_messages(
                original_messages=filter_result.original_messages or new_messages,
                updated_target_messages=updated_subset,
                target_indices=filter_result.target_indices,
            )

        #########################################################
        ########## 3. Add the guardrail to the applied guardrails header ##########
        #########################################################
        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)

        return data

    async def async_post_call_success_hook(
        self,
        data: dict[str, object],  # mutable-ok: proxy request body dict, mutated by the logging helper
        user_api_key_dict: UserAPIKeyAuth,
        response: LLMResponseTypes,
    ):
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )
        from litellm.types.guardrails import GuardrailEventHooks

        if self.should_run_guardrail(data=data, event_type=GuardrailEventHooks.post_call) is not True:
            return

        new_messages: Final = _request_messages(data)
        if new_messages is None:
            verbose_proxy_logger.warning("Bedrock AI: not running guardrail. No messages in data")
            return

        # Check if the ModelResponse has text content in its choices
        # to avoid sending empty content to Bedrock (e.g., during tool calls)
        if isinstance(response, litellm.ModelResponse):
            has_text_content = False
            for choice in response.choices:
                if isinstance(choice, litellm.Choices):
                    if (choice.message.content and isinstance(choice.message.content, str)) or choice_refusal(choice):
                        has_text_content = True
                        break

            if not has_text_content:
                verbose_proxy_logger.warning("Bedrock AI: not running guardrail. No output text in response")
                return

        #########################################################
        ########## 1. Make Bedrock API requests ##########
        #########################################################
        # post_call is the response-validation hook by definition — only scan
        # OUTPUT. Input scanning belongs to pre_call / during_call hooks, which
        # users should configure if they want input validation. Running an
        # extra INPUT scan here produced a duplicate post-call entry in the
        # trace and made no semantic sense for a "post-call" event.
        # A block with disable_exception_on_block=True raises ModifyResponseException
        # from make_bedrock_api_request; that propagates to the endpoint handler,
        # which returns a 200 whose message is the guardrail's blockedInputMessaging.
        # Attach the LLM response to original_response so the synthetic block reply
        # reports the real token usage the upstream call consumed instead of zero.
        try:
            output_content_bedrock: Final = await self.make_bedrock_api_request(
                source="OUTPUT",
                response=response,
                messages=new_messages,
                request_data=data,
                logging_event_type=GuardrailEventHooks.post_call,
            )
        except ModifyResponseException as e:
            if e.original_response is None:
                e.original_response = response
            raise

        #########################################################
        ########## 2. Apply masking to response with output guardrail response ##########
        #########################################################
        if output_content_bedrock is not None:
            self._apply_masking_to_response(
                response=response,
                bedrock_guardrail_response=output_content_bedrock,
            )

        #########################################################
        ########## 3. Add the guardrail to the applied guardrails header ##########
        #########################################################
        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)

    ###########  HELPER FUNCTIONS for bedrock guardrails ############################
    ##############################################################################
    ##############################################################################
    def _update_messages_with_updated_bedrock_guardrail_response(
        self,
        messages: list[AllMessageValues],
        bedrock_guardrail_response: BedrockGuardrailResponse,
    ) -> list[AllMessageValues]:
        """
        Use the output from the bedrock guardrail to mask sensitive content in messages.

        Args:
            messages: Original list of messages
            bedrock_guardrail_response: Response from Bedrock guardrail containing masked content

        Returns:
            List of messages with content masked according to guardrail response
        """
        # Get masked texts from guardrail response
        masked_texts: Final = self._extract_masked_texts_from_response(bedrock_guardrail_response)

        # If guardrail provided masked output, use it regardless of masking flags
        # because the guardrail has already determined this content needs anonymization
        if masked_texts:
            verbose_proxy_logger.debug("Bedrock guardrail provided masked output, applying to messages")
            return self._apply_masking_to_messages(messages=messages, masked_texts=masked_texts)

        # If masking is enabled but no masked texts available, still try to apply
        # (this maintains backward compatibility for edge cases)
        if self.mask_request_content or self.mask_response_content:
            verbose_proxy_logger.debug(
                "Masking enabled but no masked output from guardrail, returning original messages"
            )

        return messages

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterable[object],
        request_data: dict[str, object],
    ) -> AsyncGenerator[object, None]:
        """
        Process streaming response chunks.

        Collect content from the stream and run the bedrock OUTPUT scan
        (post_call only validates the response).
        """
        if self._streams_incrementally():
            from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import (
                UnifiedLLMGuardrails,
            )

            async with contextlib.aclosing(
                UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
                    user_api_key_dict=user_api_key_dict,
                    response=response,
                    request_data=request_data,
                    guardrail_to_apply=self,
                    buffer_until_moderated_default=False,
                )
            ) as guarded:
                async for streamed_chunk in guarded:
                    yield streamed_chunk
            return

        # Responses-API events are neither chat-completions chunks nor raw
        # Anthropic SSE, so the assembly below cannot scan them; the unified
        # guardrail's translation layer can, with buffering semantics kept.
        if is_responses_api_route(user_api_key_dict.request_route):
            from litellm.llms.openai.responses.guardrail_translation.handler import (
                rewrite_buffered_responses_stream,
            )
            from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import (
                UnifiedLLMGuardrails,
            )

            if self.mask_response_content:
                for masked_event in await rewrite_buffered_responses_stream(response, self, request_data):
                    yield masked_event
                return

            async for translated_chunk in UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
                user_api_key_dict=user_api_key_dict,
                response=response,
                request_data=request_data,
                guardrail_to_apply=self,
                buffer_until_moderated_default=True,
            ):
                yield translated_chunk
            return

        # Import here to avoid circular imports
        from litellm.llms.base_llm.base_model_iterator import MockResponseIterator
        from litellm.main import stream_chunk_builder
        from litellm.types.utils import TextCompletionResponse

        # Collect all chunks to process them together
        started_at: Final = time.monotonic()
        all_chunks: Final[list[object]] = []
        async for chunk in response:
            all_chunks.append(chunk)

        # /v1/messages arrives as SSE frames, which stream_chunk_builder cannot assemble
        raw_sse: Final = is_raw_sse_stream(all_chunks)
        assembled_model_response: ModelResponse | TextCompletionResponse | None = (
            assemble_anthropic_sse_stream(all_chunks, restore_identity=True)
            if raw_sse
            else stream_chunk_builder(chunks=all_chunks)
        )
        if isinstance(assembled_model_response, ModelResponse):
            pre_guardrail_text: Final = model_response_text(assembled_model_response)
            _pre_block_response: Final = assembled_model_response
            ####################################################################
            ########## 1. Make Bedrock Apply Guardrail API request ##########
            #
            # post_call only scans OUTPUT — input scanning belongs to
            # pre_call / during_call. Bedrock will raise if the response
            # violates the guardrail policy.
            ###################################################################
            # A block with disable_exception_on_block=True raises ModifyResponseException
            # from make_bedrock_api_request. Non-streaming paths let it propagate so
            # the endpoint handler turns it into a 200. Streaming can't do that: the
            # SSE response headers are already flushed, so a raise would be serialized
            # as an error frame by async_streaming_data_generator. Instead, replace
            # the assembled response with the synthetic block content in-place and
            # yield it as a normal stream, matching the shape a non-streaming block
            # produces.
            try:
                output_guardrail_response = await self._scan_assembled_response(assembled_model_response, request_data)
            except HTTPException as block_exc:
                block_detail: Final = block_exc.detail
                # A policy block is the only 400 carrying a structured detail; a service failure
                # either details a plain string or reports a non-400 status. Re-raising a service
                # failure keeps its real status, but only while the headers are unflushed: past the
                # first keepalive ping the raise reaches nobody, so it has to travel as a frame too
                is_block: Final = raw_sse and block_exc.status_code == 400 and isinstance(block_detail, Mapping)
                headers_flushed: Final = keepalive_ping_has_fired(
                    time.monotonic() - started_at, litellm.anthropic_sse_ping_interval_seconds
                )
                if not raw_sse or (not is_block and not headers_flushed):
                    raise
                block_message, _ = serialize_http_exception_detail(block_detail)
                for error_frame in anthropic_sse_error_frames(
                    block_message if is_block else f"{block_exc.status_code}: {block_message}"
                ):
                    yield error_frame
                return
            except ModifyResponseException as e:
                if raw_sse:
                    e.model = _pre_block_response.model or e.model
                    if e.original_response is None:
                        e.original_response = _pre_block_response
                    for block_chunk in AnthropicMessagesHandler().build_block_sse_chunks(e, stream_started=False):
                        yield block_chunk
                    return
                # Preserve upstream usage from the LLM call we already
                # consumed. Non-streaming blocks carry it via
                # ModifyResponseException.original_response +
                # _blocked_response_usage; streaming has to do the copy
                # itself since the exception can't escape this generator.
                _original_usage: Final = getattr(assembled_model_response, "usage", None)
                assembled_model_response = ModelResponse(
                    choices=[
                        Choices(
                            index=0,
                            message=Message(role="assistant", content=e.message),
                            finish_reason="content_filter",
                        )
                    ],
                    model=e.model,
                )
                if _original_usage is not None:
                    assembled_model_response.usage = _original_usage
                output_guardrail_response = None

            #########################################################################
            ########## 2. Apply masking to response with output guardrail response ##########
            #########################################################################
            if output_guardrail_response is not None:
                self._apply_masking_to_response(
                    response=assembled_model_response,
                    bedrock_guardrail_response=output_guardrail_response,
                )

            #########################################################################
            ########## 3. Return the (potentially masked) chunks ##########
            #########################################################################
            if raw_sse:
                for sse_chunk in (
                    anthropic_sse_chunks_from_response(assembled_model_response, all_chunks)
                    if model_response_text(assembled_model_response) != pre_guardrail_text
                    else anthropic_sse_chunks_as_scanned(assembled_model_response, all_chunks)
                ):
                    yield sse_chunk
                return

            mock_response: Final = MockResponseIterator(model_response=assembled_model_response)

            # Return the reconstructed stream
            async for chunk in mock_response:
                yield chunk
        else:
            for unassembled_chunk in (
                # Forwarding an unscannable stream would silently disable the guardrail, so fail closed.
                # A raise cannot reach the client once a keepalive ping has flushed the headers, so the
                # refusal travels as a frame, matching how a block is delivered above
                anthropic_sse_error_frames(
                    f"{self.guardrail_name}: streamed response could not be assembled for scanning, blocking it"
                )
                if raw_sse
                else all_chunks
            ):
                yield unassembled_chunk

    async def _scan_assembled_response(
        self,
        response: ModelResponse,
        request_data: dict[str, object],  # mutable-ok: proxy request body dict, mutated by the logging helper
    ) -> BedrockGuardrailResponse:
        await self._scan_tool_calls_as_text(
            tool_calls=_response_tool_calls(response), request_data=request_data, input_type="response"
        )
        return await self.make_bedrock_api_request(
            source="OUTPUT",
            response=response,
            messages=_request_messages(request_data),
            request_data=request_data,
            logging_event_type=GuardrailEventHooks.post_call,
        )

    def _extract_masked_texts_from_response(self, bedrock_guardrail_response: BedrockGuardrailResponse) -> list[str]:
        """
        Extract all masked text outputs from the guardrail response.

        Args:
            bedrock_guardrail_response: Response from Bedrock guardrail

        Returns:
            List of masked text strings
        """
        masked_output_text: Final[list[str]] = []
        masked_outputs: Final[list[BedrockGuardrailOutput] | None] = bedrock_guardrail_response.get("outputs", []) or []
        if not masked_outputs:
            verbose_proxy_logger.debug("No masked outputs found in guardrail response")
            return []

        for output in masked_outputs:
            text_content: str | None = output.get("text")
            if text_content is not None:
                masked_output_text.append(text_content)

        return masked_output_text

    def _apply_masking_to_messages(
        self, messages: list[AllMessageValues], masked_texts: Sequence[str]
    ) -> list[AllMessageValues]:
        """
        Apply masked texts to message content using index tracking.

        Args:
            messages: Original messages
            masked_texts: List of masked text strings from guardrail

        Returns:
            Updated messages with masked content
        """
        updated_messages: Final = []
        masking_index = 0

        for message in messages:
            new_message = message.copy()
            content = new_message.get("content")

            # Skip messages with no content
            if content is None:
                updated_messages.append(new_message)
                continue

            # Handle string content
            if isinstance(content, str):
                if masking_index < len(masked_texts):
                    new_message["content"] = masked_texts[masking_index]
                    masking_index += 1
            # Handle list content
            elif isinstance(content, list):
                new_message["content"], masking_index = self._mask_content_list(
                    content_list=content,
                    masked_texts=masked_texts,
                    masking_index=masking_index,
                )

            updated_messages.append(new_message)

        return updated_messages

    def _mask_content_list(
        self, content_list: Sequence[object], masked_texts: Sequence[str], masking_index: int
    ) -> tuple[list[Any], int]:
        """
        Apply masking to a list of content items.

        Args:
            content_list: List of content items
            masked_texts: List of masked text strings
            starting_index: Starting index in the masked_texts list

        Returns:
            Updated content list with masked items
        """
        new_content: Final[list[dict[str, object] | str]] = []
        for item in content_list:
            if isinstance(item, dict) and "text" in item:
                new_item = item.copy()
                if masking_index < len(masked_texts):
                    new_item["text"] = masked_texts[masking_index]
                    masking_index += 1
                new_content.append(new_item)
            elif isinstance(item, str):
                if masking_index < len(masked_texts):
                    item = masked_texts[masking_index]
                    masking_index += 1
                if item is not None:
                    new_content.append(item)

        return new_content, masking_index

    def _apply_masking_to_response(
        self,
        response: object,
        bedrock_guardrail_response: BedrockGuardrailResponse,
    ) -> None:
        """
        Apply masked content from bedrock guardrail to the response object.

        Args:
            response: The response object to modify
            bedrock_guardrail_response: Response from Bedrock guardrail containing masked content
        """
        # Get masked texts from guardrail response
        masked_texts: Final = self._extract_masked_texts_from_response(bedrock_guardrail_response)

        if not masked_texts:
            verbose_proxy_logger.debug("No masked outputs found, skipping response masking")
            return

        verbose_proxy_logger.debug("Applying masking to response with %d masked texts", len(masked_texts))

        # Apply masking to ModelResponse
        if isinstance(response, litellm.ModelResponse):
            self._apply_masking_to_model_response(response, masked_texts)
        else:
            verbose_proxy_logger.warning("Unsupported response type for masking: %s", type(response))

    def _apply_masking_to_model_response(self, response: litellm.ModelResponse, masked_texts: list[str]) -> None:
        """
        Apply masked texts to a ModelResponse object.

        Args:
            response: The ModelResponse object to modify in-place
            masked_texts: List of masked text strings from guardrail
        """
        masking_index = 0

        for choice in response.choices:
            if isinstance(choice, Choices):
                # For chat completions
                if choice.message.content and isinstance(choice.message.content, str):
                    if masking_index < len(masked_texts):
                        choice.message.content = masked_texts[masking_index]
                        masking_index += 1
                        verbose_proxy_logger.debug("Applied masking to choice message content")
                if choice_refusal(choice) and masking_index < len(masked_texts):
                    choice.message.refusal = masked_texts[masking_index]
                    masking_index += 1
            elif isinstance(choice, StreamingChoices):
                # For streaming responses, modify delta content
                if choice.delta.content and isinstance(choice.delta.content, str):
                    if masking_index < len(masked_texts):
                        choice.delta.content = masked_texts[masking_index]
                        masking_index += 1
                        verbose_proxy_logger.debug("Applied masking to choice delta content")
            elif isinstance(choice, TextChoices):
                # For text completions
                if choice.text and isinstance(choice.text, str):
                    if masking_index < len(masked_texts):
                        choice.text = masked_texts[masking_index]
                        masking_index += 1
                        verbose_proxy_logger.debug("Applied masking to choice text content")

    @staticmethod
    def _incremental_scan_cache() -> DualCache:
        """Resolve the cache used to remember which segments a session already scanned.

        Prefers the proxy's shared cache (``internal_usage_cache.dual_cache``), which is
        backed by Redis when the deployment configures it, so incremental state is shared
        across proxy instances. Falls back to a process-local ``DualCache`` singleton when
        the proxy is not running (e.g. unit tests), where sharing does not apply.
        """
        from litellm.integrations.custom_guardrail import dc as fallback_cache

        try:
            from litellm.proxy.proxy_server import proxy_logging_obj as _proxy_logging
        except Exception:  # noqa: BLE001  # proxy not importable outside the server; use local fallback
            return fallback_cache
        if _proxy_logging is not None:
            return _proxy_logging.internal_usage_cache.dual_cache
        return fallback_cache

    def _bedrock_response_has_masked_output(self, response: BedrockGuardrailResponse) -> bool:
        """Return True if the guardrail rewrote (masked/anonymized) any scanned text.

        Bedrock returns non-empty ``output``/``outputs`` text only when it changed the
        content; an ``action == "NONE"`` response leaves both empty.
        """
        for field in ("output", "outputs"):
            items = response.get(field) or []
            if any(isinstance(item, dict) and item.get("text") for item in items):
                return True
        return False

    async def _scanned_only_new_texts(
        self,
        texts: Sequence[str],
        request_data: dict[str, object],  # mutable-ok: proxy request body dict, mutated by the logging helper
        logging_event_type: GuardrailEventHooks,
        log_when_nothing_new: bool = False,
    ) -> BedrockGuardrailResponse | bool:
        """Scan only the text segments not already seen earlier in this session.

        Returns ``True`` when this settles the request: nothing was new, the new
        segments passed, or Bedrock reported the scan as failed inside a 200, which
        lets the request through as the full scan does. Returns ``False`` when the
        caller must run the normal full scan: incremental scanning is inactive
        (feature off, no session id, masking enabled, or cache unavailable), or
        Bedrock masked text while segments were skipped, since masking cannot apply
        to skipped context. A masked scan that skipped nothing is returned itself,
        as it already is the full scan. Only a passing scan records its segments.

        ``log_when_nothing_new`` records a passing guardrail entry when nothing was
        sent, for callers that no logging wrapper records for: ``apply_guardrail``
        is recorded by its wrapper, ``async_moderation_hook`` is not.
        """
        start_time: Final = datetime.now(timezone.utc)
        cache: Final = self._incremental_scan_cache()

        new_texts: Final = await self.filter_new_texts_for_session(
            texts=list(texts),
            request_data=request_data,
            cache=cache,
        )
        if new_texts is None:
            return False

        if not new_texts:
            verbose_proxy_logger.debug("Bedrock Guardrail: no new messages to scan for this session, skipping API call")
            if log_when_nothing_new:
                self.add_standard_logging_guardrail_information_to_request_data(  # pyright: ignore[reportUnknownMemberType]  # the base helper takes an untyped request dict
                    guardrail_provider=self.guardrail_provider,
                    guardrail_json_response="allow",
                    request_data=request_data,
                    guardrail_status="success",
                    start_time=start_time.timestamp(),
                    end_time=datetime.now(timezone.utc).timestamp(),
                    duration=(datetime.now(timezone.utc) - start_time).total_seconds(),
                    event_type=logging_event_type,
                )
            return True

        bedrock_response: Final = await self.make_bedrock_api_request(
            source="INPUT",
            messages=[ChatCompletionUserMessage(role="user", content=text) for text in new_texts],
            request_data=request_data,
            logging_event_type=logging_event_type,
        )

        if bedrock_error_type(bedrock_response) is not None:
            return True

        masked: Final = self._bedrock_response_has_masked_output(bedrock_response)
        if masked and len(new_texts) == len(texts):
            return bedrock_response

        if masked:
            verbose_proxy_logger.warning(
                "Bedrock Guardrail %s: guardrail returned masked/anonymized content; "
                "only_scan_new_messages cannot apply masking to skipped context, falling back to a full-context scan",
                self.guardrail_name,
            )
            return False

        await self.mark_texts_scanned(
            texts=list(texts),
            request_data=request_data,
            cache=cache,
        )
        return True

    async def _scan_tool_calls_as_text(
        self,
        tool_calls: Sequence[object],
        request_data: dict[str, object],  # mutable-ok: proxy request body dict, mutated by the logging helper
        input_type: Literal["request", "response"],
    ) -> Sequence[object]:
        """Scan tool-call names and arguments as text blocks, each scalar value in one block with its key.

        A request tool call gets masked values written back into its arguments. A mask
        the arguments cannot carry (a name, a key, a generated tool call) blocks instead.
        """
        if self.scan_tool_calls_as_text is not True or not tool_calls:
            return tool_calls
        event_type: Final = GuardrailEventHooks.pre_call if input_type == "request" else GuardrailEventHooks.post_call
        texts: Final = tuple(tool_call_text(tool_call, MAX_STRUCTURED_CONTENT_SCAN_DEPTH) for tool_call in tool_calls)
        scannable: Final = tuple(text for text in texts if text is not None)
        if len(scannable) != len(texts):
            self._log_policy_block({"unscannable_tool_calls": len(texts) - len(scannable)}, request_data, event_type)
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Content blocked: tool call arguments exceed the maximum nesting depth of "
                    f"{MAX_STRUCTURED_CONTENT_SCAN_DEPTH} and cannot be scanned by the configured guardrail"
                },
            )
        if input_type == "response":
            await self._scan_tool_call_blocks(scannable, MappingProxyType({}), request_data, input_type)
            return tool_calls
        return await self._scan_request_tool_calls(tool_calls, scannable, request_data)

    async def _scan_request_tool_calls(
        self,
        tool_calls: Sequence[object],
        scannable: Sequence[ToolCallText],
        request_data: dict[str, object],  # mutable-ok: proxy request body dict, mutated by the logging helper
    ) -> Sequence[object]:
        cache: Final = self._incremental_scan_cache()
        keys: Final = [tool_call_scan_key(tool_call) for tool_call in scannable]
        new_keys: Final = await self.filter_new_texts_for_session(
            texts=keys, request_data=request_data, cache=cache, cache_scope="tool_calls"
        )
        new_key_set: Final = None if new_keys is None else frozenset(new_keys)
        scan_indices: Final = tuple(
            index for index, key in enumerate(keys) if new_key_set is None or key in new_key_set
        )
        to_scan: Final = tuple(scannable[index] for index in scan_indices)
        response: Final = await self._scan_tool_call_blocks(
            to_scan, maskable_value_prefixes(to_scan), request_data, "request"
        )
        if response.get("action") != "GUARDRAIL_INTERVENED":
            if bedrock_error_type(response) is None:
                await self.mark_texts_scanned(
                    texts=keys, request_data=request_data, cache=cache, cache_scope="tool_calls"
                )
            return tool_calls
        masked: Final = MappingProxyType(
            dict(
                zip(
                    scan_indices,
                    masked_tool_calls(to_scan, _masked_block_texts(response, block_texts(to_scan))),
                    strict=True,
                )
            )
        )
        return [masked.get(index, tool_call) for index, tool_call in enumerate(tool_calls)]

    async def _scan_tool_call_blocks(
        self,
        tool_calls: Sequence[ToolCallText],
        value_prefixes: Mapping[int, str],
        request_data: dict[str, object],  # mutable-ok: proxy request body dict, mutated by the logging helper
        input_type: Literal["request", "response"],
    ) -> BedrockGuardrailResponse:
        blocks: Final = block_texts(tool_calls)
        if not blocks:
            return BedrockGuardrailResponse()
        mask_policy: Final = _MaskOnlyAt(value_prefixes=value_prefixes)
        if input_type == "response":
            return await self.make_bedrock_api_request(
                source="OUTPUT",
                response=ModelResponse(
                    choices=[
                        Choices(index=index, message=Message(role="assistant", content=text), finish_reason="stop")
                        for index, text in enumerate(blocks)
                    ]
                ),
                request_data=request_data,
                logging_event_type=GuardrailEventHooks.post_call,
                mask_policy=mask_policy,
            )
        return await self.make_bedrock_api_request(
            source="INPUT",
            messages=[ChatCompletionUserMessage(role="user", content=text) for text in blocks],
            request_data=request_data,
            logging_event_type=GuardrailEventHooks.pre_call,
            mask_policy=mask_policy,
        )

    async def apply_guardrail(
        self,
        inputs: "GenericGuardrailAPIInputs",
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> "GenericGuardrailAPIInputs":
        """
        Apply Bedrock guardrail to a batch of texts for testing purposes.

        This method allows users to test Bedrock guardrails without making actual LLM calls.
        It creates mock messages to test the guardrail functionality.

        Args:
            inputs: Dictionary containing texts and optional images
            request_data: Request data dictionary for logging metadata
            input_type: Whether this is a "request" or "response"
            logging_obj: Optional logging object

        Returns:
            GenericGuardrailAPIInputs - processed_texts may be masked, images unchanged

        Raises:
            Exception: If content is blocked by Bedrock guardrail
        """
        tool_calls: Final = inputs.get("tool_calls") or []
        try:
            scanned_tool_calls: Final = await self._scan_tool_calls_logging_texts_on_failure(
                inputs=inputs, tool_calls=tool_calls, request_data=request_data, input_type=input_type
            )
            guarded_inputs: Final = await self._apply_guardrail_to_texts(
                inputs=inputs, request_data=request_data, input_type=input_type
            )
        except (HTTPException, ModifyResponseException):
            raise
        except Exception as error:
            raise _surfaced_scan_error(error) from error
        if scanned_tool_calls is tool_calls:
            return guarded_inputs
        return {
            **guarded_inputs,
            "tool_calls": cast(  # cast-ok: masked copies keep the shape of the tool calls they replace
                "list[ChatCompletionToolCallChunk]", scanned_tool_calls
            ),
        }

    async def _scan_tool_calls_logging_texts_on_failure(
        self,
        inputs: "GenericGuardrailAPIInputs",
        tool_calls: Sequence[object],
        request_data: dict[str, object],  # mutable-ok: proxy request body dict, mutated by the logging helper
        input_type: Literal["request", "response"],
    ) -> Sequence[object]:
        try:
            return await self._scan_tool_calls_as_text(
                tool_calls=tool_calls, request_data=request_data, input_type=input_type
            )
        except Exception:
            if _logging_only_scan_guardrail.get() is self:
                with contextlib.suppress(Exception):
                    await self._apply_guardrail_to_texts(
                        inputs=inputs, request_data=request_data, input_type=input_type
                    )
            raise

    async def _scan_logged_call(
        self,
        kwargs: dict[str, object],  # mutable-ok: CustomLogger.async_logging_hook contract
        response: object | None,
        translation: "BaseTranslation",
        output_translation: "BaseTranslation",
        scratch_metadata: dict[str, object],  # mutable-ok: apply_guardrail records its verdict into request metadata
    ) -> None:
        token: Final = _logging_only_scan_guardrail.set(self)
        try:
            await super()._scan_logged_call(kwargs, response, translation, output_translation, scratch_metadata)
        finally:
            _logging_only_scan_guardrail.reset(token)

    async def _apply_guardrail_to_texts(
        self,
        inputs: "GenericGuardrailAPIInputs",
        request_data: dict[str, object],  # mutable-ok: the proxy request body the guardrail logs onto
        input_type: Literal["request", "response"],
    ) -> "GenericGuardrailAPIInputs":
        # NOTE: Use `or []` to handle case where inputs["texts"] is explicitly None.
        # dict.get("texts", []) would return None if the key exists with a None value.
        texts: Final = inputs.get("texts") or []
        verbose_proxy_logger.debug("Bedrock Guardrail: Applying guardrail to %s text(s)", len(texts))

        if (
            input_type == "request"
            and await self._scanned_only_new_texts(
                texts=texts, request_data=request_data, logging_event_type=GuardrailEventHooks.pre_call
            )
            is True
        ):
            return inputs

        masked_texts = []

        selection: Final = self._select_messages_for_apply_guardrail(
            texts=texts,
            inputs=inputs,
            request_data=request_data,
            input_type=input_type,
        )
        if selection.skip_scan:
            return inputs
        filtered_messages: Final = selection.filtered_messages
        scanned_slice: Final = selection.scanned_slice
        scanned_role_subset: Final = selection.scanned_role_subset

        # Bedrock will throw an error if there is no text to process
        if filtered_messages:
            _log_hook = GuardrailEventHooks.pre_call if input_type == "request" else GuardrailEventHooks.post_call
            # Map the abstract input_type to the Bedrock source parameter.
            # "request"  -> INPUT  (scan user-supplied content)
            # "response" -> OUTPUT (scan model-generated content)
            # Bedrock guardrail policies are often configured differently
            # for Input vs Output (e.g. PII blocking only on Output), so
            # the source MUST match where the text originated.
            bedrock_source: Final[Literal["INPUT", "OUTPUT"]] = "OUTPUT" if input_type == "response" else "INPUT"
            if bedrock_source == "OUTPUT":
                # Build a synthetic ModelResponse whose choices carry the
                # text(s) to scan, so _create_bedrock_output_content_request
                # can produce the correct Bedrock OUTPUT payload.
                synthetic_response: Final = ModelResponse(
                    choices=[
                        Choices(
                            index=_idx,
                            message=Message(
                                role="assistant",
                                content=str(_msg.get("content") or ""),
                            ),
                            finish_reason="stop",
                        )
                        for _idx, _msg in enumerate(filtered_messages)
                    ]
                )
                bedrock_response = await self.make_bedrock_api_request(
                    source="OUTPUT",
                    response=synthetic_response,
                    messages=_request_messages(request_data),
                    request_data=request_data,
                    logging_event_type=_log_hook,
                )
            else:
                bedrock_response = await self.make_bedrock_api_request(
                    source="INPUT",
                    messages=filtered_messages,
                    request_data=request_data,
                    logging_event_type=_log_hook,
                )

            # Apply any masking that was applied by the guardrail
            output_list: Final = bedrock_response.get("output")
            if output_list:
                # If the guardrail returned modified content, use that
                for output_item in output_list:
                    text_content = output_item.get("text")
                    if text_content:
                        masked_text = str(text_content)
                        masked_texts.append(masked_text)
            else:
                outputs_list: Final = bedrock_response.get("outputs")
                if outputs_list:
                    # Fallback to outputs field if output is not available
                    for output_item in outputs_list:
                        text_content = output_item.get("text")
                        if text_content:
                            masked_text = str(text_content)
                            masked_texts.append(masked_text)

        # Reconcile masked output with the flat `texts` list (write back to
        # the scanned slice only, or skip if it can't be aligned).
        masked_texts = self._merge_masked_texts(
            masked_texts=masked_texts,
            texts=texts,
            scanned_slice=scanned_slice,
            scanned_role_subset=scanned_role_subset,
            scanned_span=selection.scanned_span,
        )

        verbose_proxy_logger.debug("Bedrock Guardrail: Successfully applied guardrail")

        inputs["texts"] = masked_texts
        return inputs
