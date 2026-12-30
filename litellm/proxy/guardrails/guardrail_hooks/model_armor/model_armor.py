import contextlib
import time
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable, Generator, Iterable, Mapping, Sequence
from enum import Enum, auto
from itertools import accumulate, chain, repeat
from typing import TYPE_CHECKING, ClassVar, Final, Literal, Protocol, runtime_checkable

import httpx
from fastapi import HTTPException
from pydantic import ConfigDict, RootModel, TypeAdapter, with_config
from typing_extensions import NotRequired, ReadOnly, TypedDict

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler
    from litellm.types.proxy.guardrails.guardrail_hooks.model_armor import ModelArmorGuardrailConfigModel

import json

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.caching import DualCache
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    get_metadata_variable_name_from_kwargs,
    get_or_create_metadata_bucket,
)
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    convert_content_list_to_str,
    get_last_user_message,
)
from litellm.llms.anthropic.messages.native.utils import filtered_safeguard_results, redacted_stop_details
from litellm.llms.base_llm.guardrail_translation.utils import (
    choice_refusal,
    effective_scan_only_tool_results_for_guardrail,
)
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.anthropic_sse import (
    anthropic_sse_assembles_every_tool_input,
    anthropic_sse_chunks_as_scanned,
    anthropic_sse_chunks_from_response,
    anthropic_sse_error_frames,
    anthropic_sse_reads_alike,
    assemble_anthropic_sse_stream,
    is_anthropic_sse_stream,
    is_raw_sse_stream,
    is_sse_error_stream,
)
from litellm.proxy.guardrails.guardrail_hooks.model_armor.file_scanning import (
    MODEL_ARMOR_MAX_FILE_SIZE_BYTES,
    plan_file_scans,
)
from litellm.types.guardrails import GuardrailEventHooks, LitellmParams
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionToolCallChunk,
    ResponsesAPIResponse,
    ResponsesAPIStreamEvents,
)
from litellm.types.llms.vertex_ai import VERTEX_CREDENTIALS_TYPES
from litellm.types.utils import (
    CallTypes,
    CallTypesLiteral,
    Choices,
    GenericGuardrailAPIInputs,
    GuardrailStatus,
    LLMResponseTypes,
    ModelResponse,
    ModelResponseStream,
    StandardLoggingGuardrailInformation,
    TextCompletionResponse,
)

GUARDRAIL_NAME: Final = "model_armor"
_RESPONSE_JSON: Final = TypeAdapter(object)
_FILTER_RESULT_FIELDS: Final = TypeAdapter(Mapping[str, object])


def _first_difference(original: Iterable[str], redacted: Iterable[str], default: int) -> int:
    return next((index for index, (line, other) in enumerate(zip(original, redacted)) if line != other), default)


def _changed_line_indexes(original: Sequence[str], redacted: Sequence[str]) -> range:
    prefix: Final = _first_difference(original, redacted, min(len(original), len(redacted)))
    suffix: Final = _first_difference(
        reversed(original[prefix:]), reversed(redacted[prefix:]), min(len(original), len(redacted)) - prefix
    )
    return range(prefix, len(original) - suffix)


def _redaction_by_position(texts: Sequence[str], redaction: str) -> tuple[str, ...] | None:
    lines: Final = redaction.split("\n")
    counts: Final = tuple(text.count("\n") + 1 for text in texts)
    if len(lines) != sum(counts):
        return None
    starts: Final = accumulate(counts, initial=0)
    return tuple("\n".join(lines[start : start + count]) for start, count in zip(starts, counts))


def _redaction_by_text(texts: Sequence[str], redaction: str) -> Mapping[str, str] | None:
    by_position: Final = _redaction_by_position(texts, redaction)
    return None if by_position is None else dict(zip(texts, by_position))


def _texts_changed_by(texts: Sequence[str], redacted: str) -> frozenset[str]:
    owners: Final = tuple(chain.from_iterable(repeat(text, text.count("\n") + 1) for text in texts))
    changed: Final = _changed_line_indexes(tuple("\n".join(texts).split("\n")), tuple(redacted.split("\n")))
    return frozenset(owners[index] for index in changed)


_ANTHROPIC_TOOL_CALL_BLOCK_TYPES: Final = frozenset({"tool_use", "server_tool_use", "mcp_tool_use"})


def _anthropic_message_blocks(response: object) -> Sequence[object] | None:
    """Content blocks of a non-streaming ``/v1/messages`` reply, which reaches this hook as the Messages body."""
    message: Final = as_str_mapping(response)
    if message is None or message.get("type") != "message":
        return None
    return as_object_list(message.get("content"))


def _anthropic_text_blocks(blocks: Sequence[object]) -> tuple[tuple[int, Mapping[str, object], str], ...]:
    fields_by_index: Final = ((index, as_str_mapping(block)) for index, block in enumerate(blocks))
    return tuple(
        (index, fields, text)
        for index, fields in fields_by_index
        if fields is not None and fields.get("type") == "text" and isinstance(text := fields.get("text"), str)
    )


def _anthropic_message_text(blocks: Sequence[object]) -> str:
    return "\n".join(text for _, _, text in _anthropic_text_blocks(blocks))


def _rewritten_text_block(fields: Mapping[str, object], text: str, rewrite: str) -> Mapping[str, object] | None:
    if rewrite == text:
        return fields
    if not rewrite.strip():
        return None
    return {key: value for key, value in fields.items() if key != "citations"} | {"text": rewrite}


def _anthropic_masked_blocks(blocks: Sequence[object], redaction: str) -> list[object]:  # mutable-ok: a JSON array
    """``blocks`` with each text block rewritten to its own lines of ``redaction``, which covers them all joined.

    A rewritten block loses its citations, as a masked stream does, since each quotes source text the redaction
    may have just replaced, and one rewritten to only whitespace is dropped, since Anthropic rejects such a text
    block on the next turn. A redaction that no longer lines up with the blocks goes whole on the first one instead.
    """
    text_blocks: Final = _anthropic_text_blocks(blocks)
    texts: Final = tuple(text for _, _, text in text_blocks)
    rewrites: Final = _redaction_by_position(texts, redaction) or (redaction, *repeat("", len(texts) - 1))
    rewritten: Final = {
        index: _rewritten_text_block(fields, text, rewrite)
        for (index, fields, text), rewrite in zip(text_blocks, rewrites)
    }
    delivered: Final = (rewritten.get(index, block) for index, block in enumerate(blocks))
    return [block for block in delivered if block is not None]


def _anthropic_tool_use_ids(blocks: Sequence[object]) -> frozenset[str]:
    tool_calls: Final = (fields for block in blocks if (fields := as_str_mapping(block)) is not None)
    return frozenset(
        tool_use_id
        for fields in tool_calls
        if fields.get("type") in _ANTHROPIC_TOOL_CALL_BLOCK_TYPES and isinstance(tool_use_id := fields.get("id"), str)
    )


def _anthropic_tool_call_text(block: object) -> str | None:
    fields: Final = as_str_mapping(block)
    if fields is None or fields.get("type") not in _ANTHROPIC_TOOL_CALL_BLOCK_TYPES:
        return None
    return json.dumps(dict(fields), default=str)


def _anthropic_reply_text(blocks: Sequence[object]) -> str:
    """Text to scan in a Messages reply: what chat scans for the same turn, its text then its tool calls."""
    tool_calls: Final = map(_anthropic_tool_call_text, blocks)
    return "\n".join(filter(None, (_anthropic_message_text(blocks), *tool_calls)))


_THINKING_BLOCK_TYPES: Final = frozenset({"thinking", "redacted_thinking"})


def _delivers_content(blocks: Sequence[object]) -> bool:
    """Whether a reply holds anything but thinking, which a client cannot use as an answer on its own."""
    return any(
        (fields := as_str_mapping(block)) is not None and fields.get("type") not in _THINKING_BLOCK_TYPES
        for block in blocks
    )


@runtime_checkable
class _AwaitableJSON(Protocol):
    def __await__(self) -> Generator[object, None, object]: ...


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _MatchResult(TypedDict):
    matchState: NotRequired[ReadOnly[str]]


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _DeidentifyData(TypedDict):
    text: NotRequired[ReadOnly[str]]


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _DeidentifyResult(TypedDict):
    matchState: NotRequired[ReadOnly[str]]
    data: NotRequired[ReadOnly[_DeidentifyData]]


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _SdpResult(TypedDict):
    inspectResult: NotRequired[ReadOnly[_MatchResult]]
    deidentifyResult: NotRequired[ReadOnly[_DeidentifyResult]]


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _Filter(TypedDict):
    raiFilterResult: NotRequired[ReadOnly[_MatchResult]]
    piAndJailbreakFilterResult: NotRequired[ReadOnly[_MatchResult]]
    maliciousUriFilterResult: NotRequired[ReadOnly[_MatchResult]]
    csamFilterFilterResult: NotRequired[ReadOnly[_MatchResult]]
    virusScanFilterResult: NotRequired[ReadOnly[_MatchResult]]
    sdpFilterResult: NotRequired[ReadOnly[_SdpResult | None]]


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _SanitizationResult(TypedDict):
    filterResults: NotRequired[ReadOnly[Mapping[str, _Filter] | Sequence[_Filter] | str | int | float | bool | None]]


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _ModelArmorResponse(TypedDict):
    sanitizationResult: NotRequired[ReadOnly[_SanitizationResult]]
    sanitizedText: NotRequired[ReadOnly[str | None]]
    text: NotRequired[ReadOnly[str | None]]


def _removed_every_finding(filt: _Filter) -> bool:
    sdp: Final = filt.get("sdpFilterResult")
    deidentify: Final = sdp.get("deidentifyResult") if sdp else None
    data: Final = deidentify.get("data") if deidentify else None
    return (
        deidentify is not None
        and deidentify.get("matchState") == "MATCH_FOUND"
        and data is not None
        and data.get("text") == ""
    )


class _ModelArmorResponseRoot(RootModel[_ModelArmorResponse]):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)


# Only these carry the finished output; response.created carries an empty body
_RESPONSES_TERMINAL_EVENT_TYPES: Final = frozenset({"response.completed", "response.incomplete", "response.failed"})

# Every event whose ``delta`` is model output already on its way to the client. Read off the event
# enum rather than listed, so an event added there cannot quietly fall out of the scan
_RESPONSES_DELTA_EVENT_TYPES: Final = frozenset(
    event.value for event in ResponsesAPIStreamEvents if event.value.endswith(".delta")
)

# What makes two delta events part of the same field of the turn, rather than two fields that merely
# streamed next to each other
_RESPONSES_DELTA_FIELD_ATTRS: Final = ("type", "item_id", "output_index", "content_index", "summary_index")


class _StreamSurface(Enum):
    """Wire format of a buffered streaming response, which decides how it is read and how it is refused."""

    CHAT_COMPLETIONS = auto()
    ANTHROPIC_MESSAGES = auto()
    RESPONSES = auto()
    OPAQUE_SSE = auto()


class ModelArmorAPIError(Exception):
    """Model Armor API failure (non-2xx), distinct from a content-block decision so
    hooks can honor fail_on_error. The detail is already sanitized per configuration."""

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


_SCANNED_CONTENT_KEYS: Final = frozenset({"text", "sanitizedText", "findings", "maliciousUriMatchedItems"})


def _redact_scanned_content(payload: object, depth: int = 0) -> object:
    if depth >= DEFAULT_MAX_RECURSE_DEPTH:
        return "[REDACTED]"
    if isinstance(payload, dict):
        return {
            key: "[REDACTED]" if key in _SCANNED_CONTENT_KEYS else _redact_scanned_content(value, depth + 1)
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [_redact_scanned_content(item, depth + 1) for item in payload]
    return payload


class ModelArmorGuardrail(CustomGuardrail, VertexBase):
    """
    Google Cloud Model Armor Guardrail integration for LiteLLM.

    Supports:
    - Pre-call sanitization (sanitizeUserPrompt)
    - Post-call sanitization (sanitizeModelResponse)
    - logging_only: scans the completed response after it reaches the client and
      records the verdict in spend logs without blocking
    """

    use_native_lifecycle_hooks: ClassVar[bool] = True

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.pre_mcp_call,
            GuardrailEventHooks.during_mcp_call,
            GuardrailEventHooks.post_mcp_call,
            GuardrailEventHooks.logging_only,
        ]

    def __init__(
        self,
        template_id: str | None = None,
        project_id: str | None = None,
        location: str | None = None,
        credentials: VERTEX_CREDENTIALS_TYPES | None = None,
        api_endpoint: str | None = None,
        sanitize_error_detail: "bool | None" = True,
        async_handler: AsyncHTTPHandler | None = None,
        access_token_provider: Callable[[], Awaitable[tuple[str, str]]] | None = None,
        **kwargs,
    ):
        # Set supported event hooks if not already provided
        if "event_hook" not in kwargs:
            kwargs["event_hook"] = [
                GuardrailEventHooks.pre_call,
                GuardrailEventHooks.during_call,
                GuardrailEventHooks.post_call,
            ]
        kwargs.setdefault("supported_event_hooks", list(self.get_supported_event_hooks()))

        # Initialize parent classes first
        super().__init__(**kwargs)
        VertexBase.__init__(self)

        # Then set our attributes (this ensures project_id is not overwritten)
        self.async_handler = async_handler or get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback
        )
        self.access_token_provider = access_token_provider
        self.template_id = template_id
        self.project_id = project_id
        self.location = location or "us-central1"
        self.credentials = credentials
        self.api_endpoint = api_endpoint
        self.sanitize_error_detail = sanitize_error_detail is not False

        # Store optional params
        self.optional_params = kwargs

        verbose_proxy_logger.debug(
            "Model Armor Guardrail initialized with template_id: %s, project_id: %s, location: %s",
            self.template_id,
            self.project_id,
            self.location,
        )

    def _get_api_endpoint(self) -> str:
        """Get the API endpoint for Model Armor."""
        if self.api_endpoint:
            return self.api_endpoint
        return f"https://modelarmor.{self.location}.rep.googleapis.com"

    def _create_sanitize_request(
        self, content: str, source: Literal["user_prompt", "model_response"]
    ) -> dict[str, object]:
        """Create request body for Model Armor API with correct camelCase field names."""
        if source == "user_prompt":
            return {"userPromptData": {"text": content}}
        else:
            return {"modelResponseData": {"text": content}}

    def _extract_content_from_response(self, response: object) -> str:
        """
        Extract text content from model response.

        Returns empty string for non-text responses (TTS, images, etc.) to skip guardrail processing.
        """
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            get_content_from_model_response,
        )

        # Handle ModelResponse objects
        if isinstance(response, litellm.ModelResponse):
            refusals: Final = tuple(refusal for choice in response.choices if (refusal := choice_refusal(choice)))
            return "\n".join(part for part in (get_content_from_model_response(response), *refusals) if part)

        # For non-ModelResponse types (e.g., TTS, images), return empty string
        # These response types are not text-based and shouldn't be processed by text guardrails
        verbose_proxy_logger.debug("Model Armor: Skipping non-ModelResponse type: %s", type(response).__name__)
        return ""

    def _build_api_error_detail(self, status_code: int, response_text: str) -> str:
        if self.sanitize_error_detail:
            return f"Model Armor API error (upstream {status_code})"
        return f"Model Armor API error (upstream {status_code}): {response_text}"

    def _build_block_error_detail(self, message: str, armor_response: Mapping[str, object]) -> dict[str, object]:
        if self.sanitize_error_detail:
            return {"error": message}
        return {"error": message, "model_armor_response": armor_response}

    def _build_logging_response(self, armor_response: Mapping[str, object]) -> object:
        if self.sanitize_error_detail:
            return _redact_scanned_content(armor_response)
        return armor_response

    def _raise_if_fail_closed(self, e: ModelArmorAPIError) -> None:
        if self.optional_params.get("fail_on_error", True):
            raise e from None

    def update_in_memory_litellm_params(self, litellm_params: LitellmParams) -> None:
        super().update_in_memory_litellm_params(litellm_params)
        self.sanitize_error_detail = self.sanitize_error_detail is not False

    def _log_request_debug(
        self,
        url: str,
        body: Mapping[str, object],
        file_bytes: "bytes | None",
        file_type: "str | None",
    ) -> None:
        # Never log byteData: it is the full base64 of the scanned document. Log only its
        # type and size so debug deployments cannot leak the contents the guardrail inspects.
        if file_bytes is not None and file_type is not None:
            verbose_proxy_logger.debug(
                "Model Armor file request - URL: %s, byteDataType: %s, bytes: %d",
                url,
                file_type,
                len(file_bytes),
            )
        elif self.sanitize_error_detail:
            verbose_proxy_logger.debug("Model Armor request - URL: %s", url)
        else:
            verbose_proxy_logger.debug(
                "Model Armor request - URL: %s, Body: %s",
                url,
                body,
            )

    def _log_response_debug(self, status_code: int, response_text: str) -> None:
        if self.sanitize_error_detail:
            verbose_proxy_logger.debug(
                "Model Armor response - Status: %s",
                status_code,
            )
        else:
            verbose_proxy_logger.debug(
                "Model Armor response - Status: %s, Body: %s",
                status_code,
                response_text,
            )

    async def make_model_armor_request(
        self,
        content: str | None = None,
        source: Literal["user_prompt", "model_response"] = "user_prompt",
        request_data: Mapping[str, object] | None = None,
        file_bytes: bytes | None = None,
        file_type: str | None = None,
    ) -> _ModelArmorResponse:
        """
        Make request to Model Armor API. Supports both text and file prompt sanitization.
        If file_bytes and file_type are provided, file prompt sanitization is performed.
        """
        # Get access token using VertexBase auth
        if self.access_token_provider is not None:
            access_token, resolved_project_id = await self.access_token_provider()
        else:
            access_token, resolved_project_id = await self._ensure_access_token_async(
                credentials=self.credentials,
                project_id=self.project_id,
                custom_llm_provider="vertex_ai",
            )

        # Use resolved project ID if not explicitly set
        if not self.project_id and resolved_project_id:
            self.project_id = resolved_project_id

        # Construct URL
        endpoint: Final = self._get_api_endpoint()
        if source == "user_prompt":
            url = f"{endpoint}/v1/projects/{self.project_id}/locations/{self.location}/templates/{self.template_id}:sanitizeUserPrompt"
        else:
            url = f"{endpoint}/v1/projects/{self.project_id}/locations/{self.location}/templates/{self.template_id}:sanitizeModelResponse"

        # Create request body
        if file_bytes is not None and file_type is not None:
            body = self.sanitize_file_prompt(file_bytes, file_type, source)
        elif content is not None:
            body = self._create_sanitize_request(content, source)
        else:
            raise ValueError("Either content or file_bytes and file_type must be provided.")

        # Set headers
        headers: Final = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {access_token}",
        }

        self._log_request_debug(url=url, body=body, file_bytes=file_bytes, file_type=file_type)

        # Make request
        if self.async_handler is None:
            raise ValueError("Async handler not initialized")

        try:
            response: Final = await self.async_handler.post(
                url=url,
                json=body,
                headers=headers,
                timeout=self.timeout,
            )
        except httpx.HTTPStatusError as e:
            detail = self._build_api_error_detail(e.response.status_code, e.response.text)
            verbose_proxy_logger.error(
                "Model Armor API error - Status: %s, Detail: %s",
                e.response.status_code,
                detail,
            )
            raise ModelArmorAPIError(detail) from None

        self._log_response_debug(status_code=response.status_code, response_text=response.text)

        if response.status_code != 200:
            detail = self._build_api_error_detail(response.status_code, response.text)
            verbose_proxy_logger.error(
                "Model Armor API error - Status: %s, Detail: %s",
                response.status_code,
                detail,
            )
            raise ModelArmorAPIError(detail)

        json_response: Final = _RESPONSE_JSON.validate_python(response.json())
        return _ModelArmorResponseRoot.model_validate(
            await json_response if isinstance(json_response, _AwaitableJSON) else json_response
        ).root

    def sanitize_file_prompt(self, file_bytes: bytes, file_type: str, source: str = "user_prompt") -> dict[str, object]:
        """
        Helper to build the request body for file prompt sanitization for Model Armor.
        file_type should be one of: PLAINTEXT_UTF8, PDF, WORD_DOCUMENT, EXCEL_DOCUMENT, POWERPOINT_DOCUMENT, TXT, CSV
        Returns the request body dict.
        """
        import base64

        base64_data: Final = base64.b64encode(file_bytes).decode("utf-8")
        if source == "user_prompt":
            return {"userPromptData": {"byteItem": {"byteDataType": file_type, "byteData": base64_data}}}
        else:
            return {"modelResponseData": {"byteItem": {"byteDataType": file_type, "byteData": base64_data}}}

    def _should_block_content(self, armor_response: _ModelArmorResponse, allow_sanitization: bool = False) -> bool:
        """Check if Model Armor response indicates content should be blocked, including both inspectResult and deidentifyResult."""
        for filt in self._filter_result_items(armor_response):
            # Check RAI, PI/Jailbreak, Malicious URI, CSAM, Virus scan as before
            if filt.get("raiFilterResult", {}).get("matchState") == "MATCH_FOUND":
                return True
            if filt.get("piAndJailbreakFilterResult", {}).get("matchState") == "MATCH_FOUND":
                return True
            if filt.get("maliciousUriFilterResult", {}).get("matchState") == "MATCH_FOUND":
                return True
            if filt.get("csamFilterFilterResult", {}).get("matchState") == "MATCH_FOUND":
                return True
            if filt.get("virusScanFilterResult", {}).get("matchState") == "MATCH_FOUND":
                return True
            # Check sdpFilterResult for both inspectResult and deidentifyResult
            sdp = filt.get("sdpFilterResult")
            if sdp:
                if sdp.get("inspectResult", {}).get("matchState") == "MATCH_FOUND":
                    return True
                # Only block on deidentifyResult if sanitization is not allowed
                if sdp.get("deidentifyResult", {}).get("matchState") == "MATCH_FOUND":
                    if not allow_sanitization:
                        return True
        # Fallback dict code removed; all cases handled above
        return False

    def _get_sanitized_content(self, armor_response: _ModelArmorResponse) -> str | None:
        """
        Get the sanitized content from a Model Armor response, if available.
        Looks for sanitized text in deidentifyResult, and falls back to root-level fields if not found.
        """
        filters: Final = self._filter_result_items(armor_response)

        # Prefer sanitized text from deidentifyResult if present
        for filter_entry in filters:
            sdp = filter_entry.get("sdpFilterResult")
            if sdp:
                deid = sdp.get("deidentifyResult", {})
                sanitized = deid.get("data", {}).get("text", "")
                # If Model Armor found something and returned a sanitized version, use it
                if deid.get("matchState") == "MATCH_FOUND" and sanitized:
                    return sanitized

        # If no deidentifyResult, optionally check for inspectResult (rare, but could have findings)
        for filter_entry in filters:
            sdp = filter_entry.get("sdpFilterResult")
            if sdp:
                inspect = sdp.get("inspectResult", {})
                # If Model Armor flagged something but didn't sanitize, return None
                if inspect.get("matchState") == "MATCH_FOUND":
                    return None

        # Fallback: if Model Armor put sanitized text at the root, use it
        return armor_response.get("sanitizedText") or armor_response.get("text")

    @staticmethod
    def _filter_result_items(armor_response: _ModelArmorResponse) -> Sequence[_Filter]:
        """Every filter result in a scan response.

        filterResults is a dict of named filters on most templates and a list on some, so both
        shapes are flattened to the same list of filter entries.
        """
        filter_results: Final = armor_response.get("sanitizationResult", {}).get("filterResults", {})
        if isinstance(filter_results, dict):
            return list(filter_results.values())
        if isinstance(filter_results, list):
            return filter_results
        return []

    @staticmethod
    def _execution_skipped(result: object) -> bool:
        if not isinstance(result, Mapping):
            return False
        fields: Final = _FILTER_RESULT_FIELDS.validate_python(result)
        return fields.get("executionState") == "EXECUTION_SKIPPED" or any(
            map(ModelArmorGuardrail._execution_skipped, fields.values())
        )

    def _skipped_a_filter(self, armor_response: _ModelArmorResponse) -> bool:
        return any(map(self._execution_skipped, self._filter_result_items(armor_response)))

    def _incomplete_scan_error(
        self, scan: _ModelArmorResponse, *, skipped_filter_fails: bool, owes_a_rewrite: bool
    ) -> ModelArmorAPIError | None:
        if self._should_block_content(scan, allow_sanitization=True):
            return None
        if skipped_filter_fails and self._skipped_a_filter(scan):
            return ModelArmorAPIError("Model Armor skipped a filter, so the content was not fully scanned")
        if owes_a_rewrite and not self._get_sanitized_content(scan) and self._has_deidentify_match(scan):
            return ModelArmorAPIError("Model Armor matched sensitive data but returned no rewrite")
        return None

    def _has_deidentify_match(self, armor_response: _ModelArmorResponse) -> bool:
        """Whether an SDP de-identify filter matched, i.e. Model Armor owes this response a redaction."""
        for filter_entry in self._filter_result_items(armor_response):
            sdp = filter_entry.get("sdpFilterResult")
            if sdp and sdp.get("deidentifyResult", {}).get("matchState") == "MATCH_FOUND":
                return True
        return False

    def _resolve_streaming_outcome(
        self,
        armor_response: _ModelArmorResponse,
        assembled_response: object,
        content: str,
        stream_events: Sequence[object],
    ) -> tuple[bool, str | None]:
        """Whether to block the buffered stream, and the rewrite to emit when it is not blocked.

        A de-identify match only reaches here unblocked because masking is on, so the redaction it
        stands for has to be both resolvable and emittable. Where it is neither, the buffered
        original still carries what Model Armor matched on, so this fails closed instead of
        releasing it.
        """
        if self._should_block_content(armor_response, allow_sanitization=self.mask_response_content):
            return True, None
        if not self.mask_response_content:
            return False, None

        sanitized_content: Final = self._get_sanitized_content(armor_response)
        if not sanitized_content:
            # No rewrite to apply. Harmless unless a match is outstanding, in which case applying
            # nothing would hand back the very content that matched
            return self._has_deidentify_match(armor_response), None
        if sanitized_content == content:
            return False, None
        if self._stream_rewrite_is_placeable(assembled_response, content, stream_events):
            return False, sanitized_content
        verbose_proxy_logger.warning(
            "Model Armor: sanitized content cannot be re-emitted on this streaming endpoint, "
            "blocking the response instead"
        )
        return True, None

    def _stream_rewrite_is_placeable(
        self, assembled_response: object, content: str, stream_events: Sequence[object]
    ) -> bool:
        if isinstance(assembled_response, ModelResponse):
            return True
        return (
            isinstance(assembled_response, ResponsesAPIResponse)
            and self._responses_message_text(assembled_response) == content
            and self._responses_handler().stream_text_fits_message_parts(assembled_response, stream_events)
        )

    @staticmethod
    def _append_armor_response(existing: object, armor_response: object) -> object:
        """Accumulate scan responses so a later text scan does not drop an earlier file scan.

        Returns the single response on its own (backward compatible) and a list once a request
        carries more than one scan. A list (not a tuple) is required because the guardrail logging
        pipeline (redact_nested_match_and_regex_keys and the StandardLoggingGuardrailInformation
        dict | list[dict] contract) only recurses into dicts and lists when redacting and serializing.
        """
        if existing is None:
            return armor_response
        if isinstance(existing, list):
            return [*existing, armor_response]
        return [existing, armor_response]

    def _process_response(
        self,
        response: dict[str, object] | None,
        request_data: dict,
        start_time: float | None = None,
        end_time: float | None = None,
        duration: float | None = None,
        event_type: GuardrailEventHooks | None = None,
        original_inputs: dict[str, object] | None = None,
    ):
        """
        Override to store only the Model Armor API response, not the entire data dict.
        This prevents circular references in logging.
        """
        metadata: Final = (
            request_data.get(get_metadata_variable_name_from_kwargs(request_data)) or {}
            if isinstance(request_data, dict)
            else {}
        )
        guardrail_response: Final = metadata.get("_model_armor_response", {})

        # Determine status – default to "success" but prefer the explicit value if present.
        guardrail_status: Final[GuardrailStatus] = metadata.get("_model_armor_status", "success")

        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=guardrail_response,
            request_data=request_data,
            guardrail_status=guardrail_status,
            duration=duration,
            start_time=start_time,
            end_time=end_time,
            event_type=event_type,
        )
        return response

    @staticmethod
    def _unscannable_block_error(reason: str) -> HTTPException:
        return HTTPException(
            status_code=400,
            detail={"error": f"Model Armor could not scan an attachment and blocked the request: {reason}"},
        )

    async def _scan_request_files(self, messages: Sequence[AllMessageValues], data: dict[str, object]) -> None:
        """Submit inline document/file attachments to Model Armor and block on any findings.

        Each attachment is sent through the byte API and a MATCH_FOUND raises a 400 before the
        request reaches the LLM. File scanning does not support masking (Model Armor returns
        findings, not a sanitized document), so it only blocks. A file_id or remote URL reference
        with no inline bytes and a document over the 4 MB byte limit are guardrail failures that
        block unless the operator has opted into fail-open via fail_on_error=False.

        skip_unscannable_attachments decouples reference-only attachments from fail_on_error: when
        enabled, attachments Model Armor cannot scan (file_id, gs://, or http(s) references with no
        inline bytes, and inline content whose base64 will not decode) pass through instead of
        blocking, while fail_on_error still governs real Model Armor API errors.
        """
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        plan: Final = plan_file_scans(messages)
        attachments: Final = plan.attachments
        skip_unscannable: Final = bool(self.optional_params.get("skip_unscannable_attachments", False))
        if skip_unscannable and plan.unscannable_count > 0:
            verbose_proxy_logger.warning(
                "Model Armor: allowing %d unscannable attachment(s) through because "
                "skip_unscannable_attachments is enabled",
                plan.unscannable_count,
            )
        unscannable_references: Final = 0 if skip_unscannable else plan.unscannable_count
        if not attachments and unscannable_references == 0:
            return

        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
        # Use the same metadata bucket the header helper writes to, so the logged Model Armor
        # payload and status land where _process_response reads them on every route.
        _, metadata = get_or_create_metadata_bucket(data)
        fail_on_error: Final = bool(self.optional_params.get("fail_on_error", True))

        if unscannable_references > 0:
            reason = (
                f"{unscannable_references} attachment(s) reference a document with no inline bytes "
                "(file_id or remote URL) that Model Armor cannot scan"
            )
            verbose_proxy_logger.warning("Model Armor: %s", reason)
            if fail_on_error:
                metadata["_model_armor_status"] = "blocked"
                raise self._unscannable_block_error(reason)

        for attachment in attachments:
            if len(attachment.file_bytes) > MODEL_ARMOR_MAX_FILE_SIZE_BYTES:
                reason = (
                    f"attachment of {len(attachment.file_bytes)} bytes exceeds Model Armor's "
                    f"{MODEL_ARMOR_MAX_FILE_SIZE_BYTES} byte scan limit"
                )
                verbose_proxy_logger.warning("Model Armor: %s", reason)
                if not fail_on_error:
                    continue
                metadata["_model_armor_status"] = "blocked"
                raise self._unscannable_block_error(reason)

            try:
                armor_response = await self.make_model_armor_request(
                    source="user_prompt",
                    request_data=data,
                    file_bytes=attachment.file_bytes,
                    file_type=attachment.byte_data_type,
                )
            except ModelArmorAPIError as e:
                self._raise_if_fail_closed(e)
                continue
            except HTTPException:
                raise
            except Exception as e:
                # Isolate transient errors per attachment so one failure does not leave the
                # remaining attachments in the same request unscanned.
                verbose_proxy_logger.error("Model Armor file scan error: %s", str(e), exc_info=True)
                if fail_on_error:
                    raise
                continue

            # Model Armor returns findings for documents, not a sanitized file, so there is no
            # masking fallback. Any finding must block, even when mask_request_content is enabled,
            # otherwise a PII-only (SDP deidentify) document would pass through unscrubbed.
            blocked = self._should_block_content(armor_response, allow_sanitization=False)
            metadata["_model_armor_response"] = self._append_armor_response(
                metadata.get("_model_armor_response"),
                self._build_logging_response(armor_response),
            )
            if blocked or metadata.get("_model_armor_status") == "blocked":
                metadata["_model_armor_status"] = "blocked"
            else:
                metadata["_model_armor_status"] = "success"

            if blocked:
                raise HTTPException(
                    status_code=400,
                    detail=self._build_block_error_detail("Content blocked by Model Armor", armor_response),
                )

    @log_guardrail_information
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: CallTypesLiteral,
    ) -> Exception | str | dict | None:
        """Pre-call hook to sanitize user prompts."""
        verbose_proxy_logger.debug("Inside Model Armor Pre-Call Hook")

        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        event_type = GuardrailEventHooks.pre_call
        if call_type == CallTypes.call_mcp_tool.value:
            event_type = GuardrailEventHooks.pre_mcp_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            return data

        messages: Final = data.get("messages")
        if not messages:
            verbose_proxy_logger.warning("Model Armor: not running guardrail. No messages in data")
            return data

        # Extract content from messages using helper from common_utils
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            get_last_user_message,
        )

        await self._scan_request_files(messages=messages, data=data)

        content: Final = get_last_user_message(messages)
        if not content:
            return data

        # Make Model Armor request
        try:
            armor_response: Final = await self.make_model_armor_request(
                content=content,
                source="user_prompt",
                request_data=data,
            )

            # Store the armor response for logging
            # Attach Model Armor response + evaluation status directly to the per-request metadata to avoid
            #   race-conditions between concurrent requests which share the same guardrail instance.
            #   This ensures each request logs its own Model Armor response instead of a potentially stale value
            #   overwritten by another coroutine.
            blocked: Final = self._should_block_content(armor_response, allow_sanitization=self.mask_request_content)
            if isinstance(data, dict):
                _, metadata = get_or_create_metadata_bucket(data)  # ensures metadata exists and is unique per request
                # Accumulate so a prior file scan on the same request is not overwritten by this text scan.
                metadata["_model_armor_response"] = self._append_armor_response(
                    metadata.get("_model_armor_response"),
                    self._build_logging_response(armor_response),
                )
                # Pre-compute guardrail status for downstream logging. A blocked response will eventually raise
                #   an HTTPException, however in scenarios where the caller decides to ignore the exception (e.g.
                #   fail_on_error=False) we still want the correct status reflected.
                if blocked or metadata.get("_model_armor_status") == "blocked":
                    metadata["_model_armor_status"] = "blocked"
                else:
                    metadata["_model_armor_status"] = "success"

            # Add guardrail to applied_guardrails BEFORE potential blocking
            # This ensures guardrail is recorded even when it blocks the request
            add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)

            # Check if content should be blocked
            if blocked:
                raise HTTPException(
                    status_code=400,
                    detail=self._build_block_error_detail("Content blocked by Model Armor", armor_response),
                )

            # If mask_request_content is enabled, update messages with sanitized content
            if self.mask_request_content:
                sanitized_content: Final = self._get_sanitized_content(armor_response)
                if sanitized_content and sanitized_content != content:
                    # Use the helper to set the last user message with sanitized content
                    from litellm.litellm_core_utils.prompt_templates.common_utils import (
                        set_last_user_message,
                    )

                    data["messages"] = set_last_user_message(messages, sanitized_content)

        except ModelArmorAPIError as e:
            self._raise_if_fail_closed(e)
        except HTTPException:
            raise
        except Exception as e:
            verbose_proxy_logger.error("Model Armor pre-call error: %s", str(e), exc_info=True)
            # Depending on configuration, either fail or continue
            if self.optional_params.get("fail_on_error", True):
                raise

        return data

    @log_guardrail_information
    async def async_moderation_hook(
        self,
        data: dict,
        user_api_key_dict: UserAPIKeyAuth,
        call_type: CallTypesLiteral,
    ) -> Exception | str | dict[str, object] | None:
        """During-call hook to sanitize user prompts in parallel with LLM call."""
        verbose_proxy_logger.debug("Inside Model Armor Moderation Hook")

        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        event_type = GuardrailEventHooks.during_call
        if call_type == CallTypes.call_mcp_tool.value:
            event_type = GuardrailEventHooks.during_mcp_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            return data

        messages: Final = data.get("messages")
        if not messages:
            verbose_proxy_logger.warning("Model Armor: not running guardrail. No messages in data")
            return data

        # Extract content from messages
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            get_last_user_message,
        )

        await self._scan_request_files(messages=messages, data=data)

        content: Final = get_last_user_message(messages)
        if not content:
            return data

        # Make Model Armor request
        try:
            armor_response: Final = await self.make_model_armor_request(
                content=content,
                source="user_prompt",
                request_data=data,
            )

            blocked: Final = self._should_block_content(armor_response, allow_sanitization=self.mask_request_content)
            # Store the armor response for logging
            if isinstance(data, dict):
                _, metadata = get_or_create_metadata_bucket(data)
                # Accumulate so a prior file scan on the same request is not overwritten by this text scan.
                metadata["_model_armor_response"] = self._append_armor_response(
                    metadata.get("_model_armor_response"),
                    self._build_logging_response(armor_response),
                )
                if blocked or metadata.get("_model_armor_status") == "blocked":
                    metadata["_model_armor_status"] = "blocked"
                else:
                    metadata["_model_armor_status"] = "success"

            # Add guardrail to applied_guardrails BEFORE potential blocking
            # This ensures guardrail is recorded even when it blocks the request
            add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)

            # Check if content should be blocked
            if blocked:
                raise HTTPException(
                    status_code=400,
                    detail=self._build_block_error_detail("Content blocked by Model Armor", armor_response),
                )

            # If mask_request_content is enabled, update messages with sanitized content
            if self.mask_request_content:
                sanitized_content: Final = self._get_sanitized_content(armor_response)
                if sanitized_content and sanitized_content != content:
                    from litellm.litellm_core_utils.prompt_templates.common_utils import (
                        set_last_user_message,
                    )

                    data["messages"] = set_last_user_message(messages, sanitized_content)

        except ModelArmorAPIError as e:
            self._raise_if_fail_closed(e)
        except HTTPException:
            raise
        except Exception as e:
            verbose_proxy_logger.error("Model Armor moderation error: %s", str(e), exc_info=True)
            if self.optional_params.get("fail_on_error", True):
                raise

        return data

    @log_guardrail_information
    async def async_post_call_success_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        response: LLMResponseTypes,
    ):
        """Post-call hook to sanitize model responses."""
        from litellm.proxy.common_utils.callback_utils import add_guardrail_to_applied_guardrails_header

        if self.should_run_guardrail(data=data, event_type=GuardrailEventHooks.post_call) is not True:
            return

        content: Final = self._response_content(response)
        if not content:
            verbose_proxy_logger.debug("Model Armor: No text content to process in response, skipping guardrail")
            return

        request_data: Final[Mapping[str, object]] = data
        # Make Model Armor request
        try:
            armor_response: Final = await self.make_model_armor_request(
                content=content,
                source="model_response",
                request_data=request_data,
            )

            anthropic_blocks: Final = _anthropic_message_blocks(response)
            blocked: Final = (
                self._blocks_unmaskable_response(armor_response)
                if isinstance(response, ResponsesAPIResponse)
                else self._should_block_content(armor_response, allow_sanitization=self.mask_response_content)
                if anthropic_blocks is None
                else self._blocks_messages_reply(armor_response, anthropic_blocks, content)
            )
            self._log_post_call_armor_response(data, armor_response, blocked=blocked)

            # Add guardrail to applied_guardrails BEFORE potential blocking
            # This ensures guardrail is recorded even when it blocks the request
            add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)

            # Check if content should be blocked
            if blocked:
                raise HTTPException(
                    status_code=400,
                    detail=self._build_block_error_detail("Response blocked by Model Armor", armor_response),
                )

            # If mask_response_content is enabled, update response with sanitized content
            if self.mask_response_content and anthropic_blocks is not None:
                messages_rewrite: Final = self._messages_rewrite(armor_response)
                if messages_rewrite is not None and messages_rewrite != content:
                    await self._mask_anthropic_message_text(response, content, messages_rewrite, request_data)
            elif self.mask_response_content:
                sanitized_content: Final = self._get_sanitized_content(armor_response)
                if sanitized_content and sanitized_content != content:
                    if isinstance(response, ResponsesAPIResponse):
                        await self._mask_responses_message_text(response, content, sanitized_content, request_data)
                    if isinstance(response, litellm.ModelResponse):
                        self._apply_sanitized_content(response, sanitized_content)

        except ModelArmorAPIError as e:
            self._raise_if_fail_closed(e)
        except HTTPException:
            raise
        except Exception as e:
            verbose_proxy_logger.error("Model Armor post-call error: %s", str(e), exc_info=True)
            if self.optional_params.get("fail_on_error", True):
                raise

        return response

    @staticmethod
    def _is_terminal_error_stream(all_chunks: Sequence[object]) -> bool:
        """Whether the buffered stream is only the refusal an earlier guardrail in the chain emitted.

        post_call guardrails are composed, so this hook can be handed the terminal error items a
        preceding one produced. They carry no message to scan, and replacing them would hide the
        refusal the client is owed.
        """
        if all(getattr(chunk, "type", None) == "error" for chunk in all_chunks):
            return True
        return is_sse_error_stream(all_chunks)

    @staticmethod
    def _classify_stream(all_chunks: Sequence[object]) -> _StreamSurface:
        """Wire format the buffered chunks belong to."""
        if is_raw_sse_stream(all_chunks):
            return (
                _StreamSurface.ANTHROPIC_MESSAGES if is_anthropic_sse_stream(all_chunks) else _StreamSurface.OPAQUE_SSE
            )
        if any(
            isinstance(event_type := getattr(chunk, "type", None), str) and event_type.startswith("response.")
            for chunk in all_chunks
        ):
            return _StreamSurface.RESPONSES
        return _StreamSurface.CHAT_COMPLETIONS

    @staticmethod
    def _final_responses_api_response(all_chunks: Sequence[object]) -> ResponsesAPIResponse | None:
        """Response body carried by a terminal ``/v1/responses`` event.

        A stream cut short before it completes has to read as unassembled rather than as a clean
        empty response: ``response.created`` also carries a body, but an empty one, and scanning
        that would release every buffered delta unscanned.
        """
        return next(
            (
                body
                for chunk in reversed(all_chunks)
                if getattr(chunk, "type", None) in _RESPONSES_TERMINAL_EVENT_TYPES
                and isinstance(body := getattr(chunk, "response", None), ResponsesAPIResponse)
            ),
            None,
        )

    @staticmethod
    def _responses_handler() -> "OpenAIResponsesHandler":
        from litellm.llms.openai.responses.guardrail_translation.handler import (
            OpenAIResponsesHandler,
        )

        return OpenAIResponsesHandler()

    async def _mask_responses_message_text(
        self, response: ResponsesAPIResponse, scanned: str, sanitized: str, request_data: Mapping[str, object]
    ) -> None:
        message_text: Final = self._responses_message_text(response)
        if not message_text:
            return
        message_sanitized: Final = (
            sanitized if message_text == scanned else await self._rescanned_message_text(message_text, request_data)
        )
        if message_sanitized and message_sanitized != message_text:
            await self._responses_handler().spread_text_rewrite(response, message_sanitized)

    async def _mask_anthropic_message_text(
        self, response: object, scanned: str, sanitized: str, request_data: Mapping[str, object]
    ) -> None:
        message: Final = as_str_mapping(response)
        blocks: Final = _anthropic_message_blocks(response)
        if message is None or blocks is None or not isinstance(response, dict):
            return
        message_text: Final = _anthropic_message_text(blocks)
        if not message_text:
            return
        message_sanitized: Final = (
            sanitized if message_text == scanned else await self._rescanned_messages_text(message_text, request_data)
        )
        if message_sanitized is None or message_sanitized == message_text:
            return
        response["content"] = _anthropic_masked_blocks(blocks, message_sanitized)  # rebind-ok: the masked reply
        if "stop_details" in message:
            response["stop_details"] = redacted_stop_details(  # rebind-ok: its explanation can quote the masked text
                message["stop_details"], keep_explanations=False
            )
        if message.get("safeguard_results") is not None:
            response["safeguard_results"] = filtered_safeguard_results(  # rebind-ok: same as stop_details
                message["safeguard_results"], _anthropic_tool_use_ids(blocks), keep_explanations=False
            )

    def _log_post_call_armor_response(
        self, data: Mapping[str, object], armor_response: _ModelArmorResponse, *, blocked: bool
    ) -> None:
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy.common_utils.callback_utils import add_guardrail_response_to_standard_logging_object

        logging_obj: Final = data.get("litellm_logging_obj")
        start_time: Final = data.get("start_time")
        add_guardrail_response_to_standard_logging_object(
            litellm_logging_obj=logging_obj if isinstance(logging_obj, Logging) else None,
            guardrail_response=StandardLoggingGuardrailInformation(
                guardrail_name=self.guardrail_name,
                guardrail_provider="model_armor",
                guardrail_mode=GuardrailEventHooks.post_call,
                guardrail_response={
                    "model_armor_response": self._build_logging_response(armor_response),
                    "model_armor_status": "blocked" if blocked else "success",
                },
                guardrail_status="success",
                start_time=start_time if isinstance(start_time, float) else None,
            ),
        )

    async def _rescanned_message_text(self, message_text: str, request_data: Mapping[str, object]) -> str | None:
        armor_response: Final = await self.make_model_armor_request(
            content=message_text, source="model_response", request_data=request_data
        )
        blocked: Final = self._blocks_unmaskable_response(armor_response)
        self._log_post_call_armor_response(request_data, armor_response, blocked=blocked)
        if blocked:
            raise HTTPException(
                status_code=400,
                detail=self._build_block_error_detail("Response blocked by Model Armor", armor_response),
            )
        return self._get_sanitized_content(armor_response)

    def _blocks_unmaskable_response(self, armor_response: _ModelArmorResponse) -> bool:
        return self._should_block_content(armor_response, allow_sanitization=self.mask_response_content) or (
            not self._get_sanitized_content(armor_response) and self._has_deidentify_match(armor_response)
        )

    def _messages_rewrite(self, armor_response: _ModelArmorResponse) -> str | None:
        """Model Armor's rewrite of a Messages reply, an empty string when it removed every finding, else None."""
        sanitized: Final = self._get_sanitized_content(armor_response)
        if sanitized:
            return sanitized
        return "" if any(map(_removed_every_finding, self._filter_result_items(armor_response))) else None

    def _blocks_unmaskable_messages_scan(self, armor_response: _ModelArmorResponse) -> bool:
        return self._should_block_content(armor_response, allow_sanitization=self.mask_response_content) or (
            self._has_deidentify_match(armor_response) and self._messages_rewrite(armor_response) is None
        )

    def _blocks_messages_reply(
        self, armor_response: _ModelArmorResponse, blocks: Sequence[object], scanned: str
    ) -> bool:
        """Whether a Messages reply is refused: a finding masking cannot rewrite, or a rewrite that leaves the client
        nothing but thinking. A reply whose scan took in a tool call always keeps that call, so it is never empty."""
        if self._blocks_unmaskable_messages_scan(armor_response):
            return True
        rewrite: Final = self._messages_rewrite(armor_response) if self.mask_response_content else None
        if rewrite is None or _anthropic_message_text(blocks) != scanned:
            return False
        return not _delivers_content(_anthropic_masked_blocks(blocks, rewrite))

    async def _rescanned_messages_text(self, message_text: str, request_data: Mapping[str, object]) -> str | None:
        armor_response: Final = await self.make_model_armor_request(
            content=message_text, source="model_response", request_data=request_data
        )
        blocked: Final = self._blocks_unmaskable_messages_scan(armor_response)
        self._log_post_call_armor_response(request_data, armor_response, blocked=blocked)
        if blocked:
            raise HTTPException(
                status_code=400,
                detail=self._build_block_error_detail("Response blocked by Model Armor", armor_response),
            )
        return self._messages_rewrite(armor_response)

    @staticmethod
    def _responses_message_text(response: ResponsesAPIResponse) -> str:
        """Message text of a Responses API response, every part joined as Model Armor scans it."""
        return "".join(ModelArmorGuardrail._responses_handler().message_part_texts(response).values())

    @staticmethod
    def _responses_api_response_text(response: ResponsesAPIResponse) -> str:
        """Text to scan in a Responses API response, tool-call arguments included.

        Tool calls are folded in because ``get_content_from_model_response`` folds them into what
        the chat surface scans, and a Responses turn can carry its whole payload in them.
        """
        texts: Final[list[str]] = []  # mutable-ok: the shared extractor below appends into caller-owned lists
        tool_calls: Final[list[ChatCompletionToolCallChunk]] = []  # mutable-ok: the same extractor's tool-call sink
        handler: Final = ModelArmorGuardrail._responses_handler()
        for output_idx, output_item in enumerate(response.output or ()):
            handler._extract_output_text_and_images(  # pyright: ignore[reportPrivateUsage]  # the shared Responses output extractor; forking it would duplicate per-item parsing
                output_item=output_item,
                output_idx=output_idx,
                texts_to_check=texts,
                images_to_check=[],
                task_mappings=[],
                tool_calls_to_check=tool_calls,
            )
        return "".join((*texts, *(json.dumps(tool_call) for tool_call in tool_calls)))

    def _response_content(self, response: object) -> str:
        if isinstance(response, ResponsesAPIResponse):
            return self._responses_api_response_text(response)
        anthropic_blocks: Final = _anthropic_message_blocks(response)
        if anthropic_blocks is not None:
            return _anthropic_reply_text(anthropic_blocks)
        return self._extract_content_from_response(response)

    @staticmethod
    def _latest_turn_text(messages: Sequence[AllMessageValues]) -> str:
        roles: Final = tuple(message["role"] for message in messages)
        if roles[-1] in ("user", "tool", "function"):
            return get_last_user_message(list(messages)) or ""
        latest_user: Final = max((index for index, role in enumerate(roles) if role == "user"), default=0)
        turn_start: Final = next((index + 1 for index in range(latest_user - 1, -1, -1) if roles[index] != "user"), 0)
        return "\n".join(filter(None, map(convert_content_list_to_str, messages[turn_start:])))

    def _logged_content(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        texts: tuple[str, ...],
    ) -> str:
        if input_type == "request":
            messages: Final = inputs.get("structured_messages")
            return self._latest_turn_text(messages) if messages else "\n".join(texts)
        response: Final = request_data.get("response")
        legacy_function_call: Final = isinstance(response, litellm.ModelResponse) and any(
            choice.message.function_call for choice in response.choices
        )
        scans_calls: Final = bool(inputs.get("tool_calls")) or legacy_function_call
        if not scans_calls or not isinstance(response, (litellm.ModelResponse, ResponsesAPIResponse)):
            return "\n".join(texts)
        reply: Final = self._response_content(response)
        return "\n".join((reply, *(text for text in texts if text not in reply)))

    def _extract_streaming_content(self, assembled_response: object) -> str:
        """Text to scan from an assembled stream, for every endpoint shape this hook serves."""
        if isinstance(assembled_response, ResponsesAPIResponse):
            return self._responses_api_response_text(assembled_response)
        return self._extract_content_from_response(assembled_response)

    @staticmethod
    def _responses_delta_field(chunk: object) -> tuple[str, ...]:
        """Which field of the turn a delta event belongs to."""
        return tuple(str(getattr(chunk, attr, None)) for attr in _RESPONSES_DELTA_FIELD_ATTRS)

    @staticmethod
    def _responses_delta_field_texts(all_chunks: Sequence[object]) -> tuple[str, ...]:
        """Text each field of a ``/v1/responses`` turn has already spelled out in its delta events.

        One field's deltas are joined as they streamed, since a finding can be split across them,
        and separate fields stay apart, so a reasoning summary running into the visible answer
        cannot spell out a finding that neither of them carries.
        """
        deltas: Final = tuple(
            (ModelArmorGuardrail._responses_delta_field(chunk), delta)
            for chunk in all_chunks
            if getattr(chunk, "type", None) in _RESPONSES_DELTA_EVENT_TYPES
            and isinstance(delta := getattr(chunk, "delta", None), str)
        )
        return tuple(
            "".join(delta for field, delta in deltas if field == streamed_field)
            for streamed_field in dict.fromkeys(field for field, _ in deltas)
        )

    def _streaming_content_to_scan(
        self,
        assembled_response: object,
        all_chunks: Sequence[object],
        surface: _StreamSurface,
    ) -> str:
        """Text to scan for a buffered stream, which is everything the client is about to receive.

        A ``/v1/responses`` stream also spells out reasoning summaries and tool-call arguments in
        delta events that its terminal body never repeats, so every delta field the body does not
        already carry is scanned after it.
        """
        content: Final = self._extract_streaming_content(assembled_response)
        if surface is not _StreamSurface.RESPONSES:
            return content
        unscanned: Final = tuple(text for text in self._responses_delta_field_texts(all_chunks) if text not in content)
        return "\n".join(part for part in (content, *unscanned) if part)

    @staticmethod
    def _apply_sanitized_content(assembled_response: ModelResponse, sanitized_content: str) -> None:
        """Replace every non-empty choice message with the Model Armor sanitized text."""
        message_choices: Final = tuple(choice for choice in assembled_response.choices if isinstance(choice, Choices))
        for choice in message_choices:
            if choice_refusal(choice):
                choice.message.refusal = "" if choice.message.content else sanitized_content
            if choice.message.content:
                choice.message.content = sanitized_content

    @staticmethod
    def _assemble_chat_completion_stream(
        all_chunks: list[object],  # mutable-ok: stream_chunk_builder only accepts a mutable list
    ) -> ModelResponse | TextCompletionResponse | None:
        """Assemble chat-completion chunks, returning ``None`` when they cannot be assembled."""
        from litellm.main import stream_chunk_builder

        try:
            return stream_chunk_builder(chunks=all_chunks)
        except Exception as exc:
            verbose_proxy_logger.warning("Model Armor: chat-completion stream assembly failed (%s)", exc)
            return None

    def _assemble_stream(
        self, all_chunks: Sequence[object], surface: _StreamSurface
    ) -> ModelResponse | TextCompletionResponse | ResponsesAPIResponse | None:
        """Assemble the buffered stream into the scannable response its surface produces.

        A ``/v1/messages`` stream some client reads differently from assembly cannot be scanned in full,
        since that client could read text the scan never saw. Failing open still scans what it can.
        """
        if surface is _StreamSurface.ANTHROPIC_MESSAGES:
            scans_every_text: Final = anthropic_sse_reads_alike(
                all_chunks
            ) and anthropic_sse_assembles_every_tool_input(all_chunks)
            return (
                assemble_anthropic_sse_stream(all_chunks, restore_identity=True)
                if scans_every_text or not self.optional_params.get("fail_on_error", True)
                else None
            )
        if surface is _StreamSurface.RESPONSES:
            return self._final_responses_api_response(all_chunks)
        if surface is _StreamSurface.OPAQUE_SSE:
            return None
        return self._assemble_chat_completion_stream(list(all_chunks))

    @staticmethod
    def _unsanitized_stream(
        all_chunks: Sequence[object],
        assembled_response: ModelResponse | TextCompletionResponse | ResponsesAPIResponse,
        surface: _StreamSurface,
    ) -> Sequence[object]:
        if surface is _StreamSurface.ANTHROPIC_MESSAGES and isinstance(assembled_response, ModelResponse):
            return anthropic_sse_chunks_as_scanned(assembled_response, all_chunks)
        return all_chunks

    @staticmethod
    def _error_payload(exc: HTTPException) -> Mapping[str, object]:
        """Error object for a terminal stream item, carrying the status the frame would otherwise lose."""
        detail: Final = exc.detail if isinstance(exc.detail, Mapping) else {"message": str(exc.detail)}
        error_value: Final = detail.get("error", detail)
        return {
            **(dict(error_value) if isinstance(error_value, Mapping) else {"message": str(error_value)}),
            "code": str(exc.status_code),
        }

    @staticmethod
    def _build_responses_error_items(exc: HTTPException) -> Sequence[object] | None:
        """Responses API error events for a failure discovered after the stream started."""
        from litellm.llms.openai.responses.guardrail_translation.handler import (
            OpenAIResponsesHandler,
        )

        return OpenAIResponsesHandler().build_stream_error_items(exc, responses_so_far=None)

    def _stream_error_items(self, exc: HTTPException, *, surface: _StreamSurface) -> Sequence[object]:
        """Frame a guardrail failure as terminal stream items in this endpoint's wire format."""
        payload: Final = self._error_payload(exc)
        if surface is _StreamSurface.ANTHROPIC_MESSAGES:
            return anthropic_sse_error_frames(str(payload.get("message", "")))
        if surface is _StreamSurface.RESPONSES and (responses_items := self._build_responses_error_items(exc)):
            return responses_items
        # Also the fallback when a surface cannot frame its own error: create_response() reads the
        # status back out of this form, so the refusal keeps its code instead of arriving as a 200
        return (f"data: {json.dumps({'error': payload})}\n\n",)

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterable[object],
        request_data: dict[str, object],
    ) -> AsyncGenerator[ModelResponseStream, None]:
        """Process streaming response chunks."""
        async with contextlib.aclosing(self._moderated_stream(response, request_data)) as moderated:
            async for moderated_item in moderated:
                yield moderated_item

    async def _moderated_stream(
        self, response: AsyncIterable[object], request_data: dict[str, object]
    ) -> AsyncGenerator[object, None]:
        from litellm.llms.base_llm.base_model_iterator import MockResponseIterator
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        if self.should_run_guardrail(data=request_data, event_type=GuardrailEventHooks.post_call) is not True:
            async for chunk in response:
                yield chunk
            return

        all_chunks: Final[Sequence[object]] = tuple([chunk async for chunk in response])

        if not all_chunks or self._is_terminal_error_stream(all_chunks):
            for chunk in all_chunks:
                yield chunk
            return

        surface: Final = self._classify_stream(all_chunks)

        # Build complete response
        assembled_response: Final = self._assemble_stream(all_chunks, surface)

        if assembled_response is None:
            if not self.optional_params.get("fail_on_error", True):
                verbose_proxy_logger.warning(
                    "Model Armor: streamed response could not be assembled for scanning, "
                    "forwarding it unscanned because fail_on_error is disabled"
                )
                for chunk in all_chunks:
                    yield chunk
                return

            # Forwarding an unscannable stream would silently disable the guardrail, so fail closed
            add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name=self.guardrail_name)
            for error_item in self._stream_error_items(
                HTTPException(
                    status_code=500,
                    detail=f"{self.guardrail_name}: streamed response could not be assembled for scanning, blocking it",
                ),
                surface=surface,
            ):
                yield error_item
            return

        # Extract content
        content: Final = self._streaming_content_to_scan(
            assembled_response=assembled_response, all_chunks=all_chunks, surface=surface
        )

        if not content:
            verbose_proxy_logger.debug("Model Armor: No text content in streaming response, skipping guardrail")
            for chunk in self._unsanitized_stream(all_chunks, assembled_response, surface):
                yield chunk
            return

        try:
            # Check with Model Armor
            armor_response: Final = await self.make_model_armor_request(
                content=content,
                source="model_response",
                request_data=request_data,
            )

            # Decide the outcome before recording it. Mirrors the non-streaming sibling: with
            # masking on, a de-identify match is a redaction to apply rather than a refusal, but
            # that only holds while the redaction can actually be delivered
            blocked, sanitized_content = self._resolve_streaming_outcome(
                armor_response=armor_response,
                assembled_response=assembled_response,
                content=content,
                stream_events=all_chunks,
            )

            # Attach Model Armor response & status to this request's metadata to avoid race conditions
            if isinstance(request_data, dict):
                _, metadata = get_or_create_metadata_bucket(request_data)
                metadata["_model_armor_response"] = self._build_logging_response(armor_response)
                metadata["_model_armor_status"] = "blocked" if blocked else "success"

            # Add guardrail to applied_guardrails BEFORE potential blocking
            # This ensures guardrail is recorded even when it blocks the request
            add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name=self.guardrail_name)

            if blocked:
                raise HTTPException(
                    status_code=400,
                    detail=self._build_block_error_detail(
                        "Streaming response blocked by Model Armor",
                        armor_response,
                    ),
                )

            if sanitized_content is not None and isinstance(assembled_response, ResponsesAPIResponse):
                await self._responses_handler().spread_text_rewrite(
                    assembled_response, sanitized_content, stream_events=all_chunks
                )

            if sanitized_content is not None and isinstance(assembled_response, ModelResponse):
                self._apply_sanitized_content(assembled_response, sanitized_content)

                # Return sanitized stream
                if surface is _StreamSurface.ANTHROPIC_MESSAGES:
                    for sse_chunk in anthropic_sse_chunks_from_response(assembled_response, all_chunks):
                        yield sse_chunk
                    return
                mock_response: Final = MockResponseIterator(model_response=assembled_response)
                async for chunk in mock_response:
                    yield chunk
                return

        except ModelArmorAPIError as e:
            if self.optional_params.get("fail_on_error", True):
                for error_item in self._stream_error_items(
                    HTTPException(status_code=500, detail=e.detail), surface=surface
                ):
                    yield error_item
                return
        except HTTPException as e:
            # Yield the error as a terminal stream item so create_response() detects it and returns
            # a proper JSON error response with the correct status code. Raising from a generator
            # instead hits create_response's generic except and becomes a 500.
            for error_item in self._stream_error_items(e, surface=surface):
                yield error_item
            return
        except Exception as e:
            verbose_proxy_logger.error("Model Armor streaming error: %s", str(e), exc_info=True)
            if self.optional_params.get("fail_on_error", True):
                raise

        # Return original chunks if no sanitization needed
        for chunk in self._unsanitized_stream(all_chunks, assembled_response, surface):
            yield chunk

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        logging_only: Final = self._event_hook_is_event_type(GuardrailEventHooks.logging_only)
        unique_texts: Final = tuple(dict.fromkeys(text for text in inputs.get("texts") or () if text.strip()))
        content: Final = (
            self._logged_content(inputs, request_data, input_type, unique_texts)
            if logging_only and not effective_scan_only_tool_results_for_guardrail(self)
            else "\n".join(unique_texts)
        )
        if not content:
            return inputs

        source: Final[Literal["user_prompt", "model_response"]] = (
            "user_prompt" if input_type == "request" else "model_response"
        )
        start_time: Final = time.time()
        fails_open_on_error: Final = not self.optional_params.get("fail_on_error", True)

        def fails_open(error: Exception) -> bool:
            error_end_time: Final = time.time()
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_json_response=str(error),
                request_data=request_data,
                guardrail_status="guardrail_failed_to_respond",
                guardrail_provider="model_armor",
                start_time=start_time,
                end_time=error_end_time,
                duration=error_end_time - start_time,
            )
            return fails_open_on_error or logging_only

        fails_on_a_skipped_filter: Final = input_type == "response" and self._event_hook_is_event_type(
            GuardrailEventHooks.post_mcp_call
        )

        mask: Final = input_type == "response" and self.mask_response_content and not logging_only

        async def scanned(text: str, *, rescan: bool = False) -> _ModelArmorResponse:
            scan: Final = await self.make_model_armor_request(content=text, source=source, request_data=request_data)
            incomplete: Final = self._incomplete_scan_error(
                scan,
                skipped_filter_fails=fails_on_a_skipped_filter
                and not (fails_open_on_error and (rescan or self._has_deidentify_match(scan))),
                owes_a_rewrite=mask and not rescan,
            )
            if incomplete is not None:
                verbose_proxy_logger.error(str(incomplete))
                raise incomplete
            return scan

        try:
            armor_response: Final = await scanned(content)
        except Exception as e:
            if not fails_open(e):
                raise
            return inputs

        flagged: Final = self._should_block_content(armor_response, allow_sanitization=mask)
        partly_scanned: Final = fails_on_a_skipped_filter and self._skipped_a_filter(armor_response)
        end_time: Final = time.time()
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=self._build_logging_response(armor_response),
            request_data=request_data,
            guardrail_status="guardrail_flagged"
            if flagged
            else "guardrail_failed_to_respond"
            if partly_scanned
            else "success",
            guardrail_provider="model_armor",
            start_time=start_time,
            end_time=end_time,
            duration=end_time - start_time,
        )
        if flagged and not logging_only:
            raise HTTPException(
                status_code=400,
                detail=self._build_block_error_detail(
                    "Response blocked by Model Armor" if input_type == "response" else "Content blocked by Model Armor",
                    armor_response,
                ),
            )
        redaction: Final = self._get_sanitized_content(armor_response) or content
        if flagged or not mask or redaction == content:
            return inputs

        async def sanitized(text: str) -> str:
            return self._get_sanitized_content(await scanned(text, rescan=True)) or text

        sliced: Final = _redaction_by_text(unique_texts, redaction)
        if sliced is not None:
            return {**inputs, "texts": [sliced.get(text, text) for text in inputs.get("texts") or ()]}

        rescanned: Final = _texts_changed_by(unique_texts, redaction)
        try:
            rewrites: Final = {text: await sanitized(text) if text in rescanned else text for text in unique_texts}
        except Exception as e:
            if not fails_open(e):
                raise
            return inputs
        if "\n".join(rewrites.values()) != redaction:
            mismatch_end_time: Final = time.time()
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_json_response=self._build_logging_response(armor_response),
                request_data=request_data,
                guardrail_status="guardrail_flagged",
                guardrail_provider="model_armor",
                start_time=start_time,
                end_time=mismatch_end_time,
                duration=mismatch_end_time - start_time,
            )
            raise HTTPException(
                status_code=400,
                detail=self._build_block_error_detail("Response blocked by Model Armor", armor_response),
            )
        return {**inputs, "texts": [rewrites.get(text, text) for text in inputs.get("texts") or ()]}

    @staticmethod
    def get_config_model() -> type["ModelArmorGuardrailConfigModel"] | None:
        """
        Get the config model for the Model Armor guardrail.
        """
        from litellm.types.proxy.guardrails.guardrail_hooks.model_armor import (
            ModelArmorGuardrailConfigModel,
        )

        return ModelArmorGuardrailConfigModel
