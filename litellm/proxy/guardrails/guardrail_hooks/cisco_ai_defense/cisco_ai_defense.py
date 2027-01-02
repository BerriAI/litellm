"""
Cisco AI Defense guardrail integration for LiteLLM.

Cisco AI Defense exposes two distinct inspection surfaces, each with its own
endpoint:

* Chat inspection:  POST <base>/api/v1/inspect/chat   — LLM conversations
* MCP inspection:   POST <base>/api/v1/inspect/mcp    — MCP tool calls

Each guardrail instance targets exactly one surface, chosen via the
``inspection_type`` dropdown:

* ``chat`` — scan LLM model traffic only
* ``mcp``  — scan MCP tool-call traffic only

Configure two separate guardrails if you need both surfaces scanned. Each
request is sent with the ``X-Cisco-AI-Defense-API-Key`` header.
"""

import asyncio
import json
import os
import re
from bisect import bisect_right
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from itertools import accumulate, chain, pairwise
from typing import TYPE_CHECKING, Final, Literal

import httpx
from fastapi import HTTPException
from pydantic import TypeAdapter
from typing_extensions import TypedDict, Unpack

from litellm import DualCache
from litellm._logging import verbose_proxy_logger
from litellm._version import version as litellm_version
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.api_route_to_call_types import get_call_types_for_route
from litellm.litellm_core_utils.core_helpers import as_object_list, iter_items, str_param
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import is_system_message, parts_of
from litellm.llms.anthropic.common_utils import (
    anthropic_server_tool_call_params,
    tool_calls_with_server_tool_calls,
)
from litellm.llms.base_llm.guardrail_translation.utils import (
    effective_skip_system_message_for_guardrail,
    hosted_web_tool_arguments,
)
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.callback_utils import (
    add_guardrail_to_applied_guardrails_header,
)
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.utils import (
    Choices,
    LLMResponseTypes,
    Message,
    ModelResponse,
    ModelResponseStream,
    TextChoices,
    TextCompletionResponse,
)

from .cisco_ai_defense_mcp import (  # noqa: F401  # legacy module exports
    CiscoAIDefenseMcpMixin,
    _CiscoAIDefenseMcpMixin,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
)

if TYPE_CHECKING:
    from litellm.types.proxy.guardrails.guardrail_hooks.cisco_ai_defense import CiscoAIDefenseGuardrailConfigModel


CISCO_DEFAULT_API_BASE: Final = "https://us.api.inspect.aidefense.security.cisco.com"
_DECODED_JSON: Final = TypeAdapter(object)
_REDACTION_MASK: Final = re.compile(r"\[[A-Z][A-Z0-9_ ]{0,63}\]")
CISCO_CHAT_INSPECT_PATH: Final = "/api/v1/inspect/chat"
CISCO_MCP_INSPECT_PATH: Final = "/api/v1/inspect/mcp"
CISCO_API_KEY_HEADER: Final = "X-Cisco-AI-Defense-API-Key"
DEFAULT_TIMEOUT_SECONDS: Final = 10.0

SUPPORTED_INSPECTION_TYPES: Final[tuple[str, ...]] = ("chat", "mcp")
DEFAULT_INSPECTION_TYPE: Final = "chat"

# LiteLLM marks MCP guardrail calls with these call_type values; the proxy
# routes pre_mcp_call / during_mcp_call events through async_pre_call_hook /
# async_moderation_hook with the call_type set accordingly.
_MCP_CALL_TYPES: Final[tuple[str, ...]] = ("mcp_call", "call_mcp_tool")

# Action vocabulary Cisco AI Defense can return.
_ACTION_BLOCK: Final = "block"
_ACTION_REDACT: Final = "redact"
_ACTION_ALLOW: Final = "allow"
_ACTIONS_BY_STRICTNESS: Final = (_ACTION_ALLOW, _ACTION_REDACT, _ACTION_BLOCK)


def _strictness(action: object) -> int:
    return next((rank for rank, known in enumerate(_ACTIONS_BY_STRICTNESS) if known == action), -1)


@dataclass(frozen=True, slots=True)
class _ChatScan:
    """One finished chat inspection request, before its verdict is applied."""

    outcome: object
    message_order: tuple[int, ...]
    start_time: datetime
    end_time: datetime


@dataclass(frozen=True, slots=True)
class _ScanContext:
    """The surface (``chat`` / ``mcp``) and direction (``input`` / ``output``) a scan targets."""

    surface: str
    direction: str
    call_type: str | None = None
    message_order: tuple[int, ...] = ()
    keep_stricter_verdict: bool = False
    event_type: str | None = None
    includes_request_history: bool = True


@dataclass(frozen=True, slots=True)
class _CiscoVerdict:
    """Parsed Cisco AI Defense decision plus any sanitized rewrites it carries."""

    is_safe: object
    classifications: object
    severity: object
    rules: object
    explanation: object
    event_id: object
    action: str | None = None
    sanitized_text: str | None = None
    sanitized_messages: list[dict[str, object]] | None = None
    sanitized_mcp_arguments: dict[str, object] | None = None
    sanitized_mcp_payload: Mapping[str, object] | None = None
    detected_spans: Sequence[object] = ()


class CiscoAIDefenseGuardrailMissingSecrets(Exception):
    """Raised when the Cisco AI Defense API key is missing."""


class CiscoAIDefenseGuardrailAPIError(Exception):
    """Raised when there is an error talking to the Cisco AI Defense API."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class _CustomGuardrailOptions(TypedDict, total=False, extra_items=object):
    """Base-class constructor options this guardrail forwards untouched to CustomGuardrail."""


def _streamed_choice_index(choice: object) -> int:
    index: Final[object] = getattr(choice, "index", None)
    return index if isinstance(index, int) else 0


class CiscoAIDefenseGuardrail(CiscoAIDefenseMcpMixin, CustomGuardrail):
    """
    Cisco AI Defense guardrail integration.

    Each instance scans exactly one inspection surface (``chat`` or ``mcp``)
    via the corresponding Cisco AI Defense Inspection API endpoint.

    MCP-specific hooks and helpers live on ``_CiscoAIDefenseMcpMixin`` in
    ``cisco_ai_defense_mcp.py``.
    """

    SUPPORTED_ON_FLAGGED_ACTIONS: tuple[str, ...] = ("block", "monitor")
    DEFAULT_ON_FLAGGED_ACTION: str = "block"
    SUPPORTED_FALLBACK_ACTIONS: tuple[str, ...] = ("allow", "block")
    DEFAULT_FALLBACK_ON_ERROR: str = "block"

    _PROVIDER_NAME = "cisco_ai_defense"

    def __init__(
        self,
        guardrail_name: str | None = "cisco-ai-defense",
        api_key: str | None = None,
        api_base: str | None = None,
        inspection_type: str | None = None,
        inspect_path: str | None = None,
        enabled_rules: Sequence[object] | None = None,
        integration_profile_id: str | None = None,
        integration_profile_version: str | None = None,
        integration_tenant_id: str | None = None,
        integration_type: str | None = None,
        on_flagged_action: str | None = None,
        fallback_on_error: str | None = None,
        timeout: float | None = None,
        **kwargs: Unpack[_CustomGuardrailOptions],
    ) -> None:
        resolved_api_key: Final = api_key or os.environ.get("CISCO_AI_DEFENSE_API_KEY")
        if not resolved_api_key:
            raise CiscoAIDefenseGuardrailMissingSecrets(
                "Cisco AI Defense API key is required. Set "
                "`CISCO_AI_DEFENSE_API_KEY` in the environment or pass "
                "`api_key` in the guardrail config."
            )
        self.api_key: str = resolved_api_key

        self.api_base: str = (api_base or os.environ.get("CISCO_AI_DEFENSE_API_BASE") or CISCO_DEFAULT_API_BASE).rstrip(
            "/"
        )

        self.inspection_type: str = self._resolve_choice(
            value=inspection_type,
            env_var="CISCO_AI_DEFENSE_INSPECTION_TYPE",
            allowed=SUPPORTED_INSPECTION_TYPES,
            default=DEFAULT_INSPECTION_TYPE,
            setting_name="inspection_type",
        )

        inferred: Final = self._infer_inspection_type_from_mode(kwargs.get("event_hook"), self.inspection_type)
        if inferred != self.inspection_type:
            verbose_proxy_logger.info(
                "Cisco AI Defense: inferred inspection_type=%s from MCP-only event_hook configuration (was %s)",
                inferred,
                self.inspection_type,
            )
            self.inspection_type = inferred

        if inspect_path:
            self.inspect_path = inspect_path if inspect_path.startswith("/") else f"/{inspect_path}"
        else:
            self.inspect_path = CISCO_MCP_INSPECT_PATH if self.inspection_type == "mcp" else CISCO_CHAT_INSPECT_PATH

        self.enabled_rules = [self._normalize_rule(rule) for rule in enabled_rules] if enabled_rules else None
        self.integration_profile_id = integration_profile_id
        self.integration_profile_version = integration_profile_version
        self.integration_tenant_id = integration_tenant_id
        self.integration_type = integration_type

        self.on_flagged_action = self._resolve_choice(
            value=on_flagged_action,
            env_var="CISCO_AI_DEFENSE_ON_FLAGGED_ACTION",
            allowed=self.SUPPORTED_ON_FLAGGED_ACTIONS,
            default=self.DEFAULT_ON_FLAGGED_ACTION,
            setting_name="on_flagged_action",
        )

        self.fallback_on_error = self._resolve_choice(
            value=fallback_on_error,
            env_var="CISCO_AI_DEFENSE_FALLBACK_ON_ERROR",
            allowed=self.SUPPORTED_FALLBACK_ACTIONS,
            default=self.DEFAULT_FALLBACK_ON_ERROR,
            setting_name="fallback_on_error",
        )
        resolved_timeout: float | None
        if timeout is not None:
            resolved_timeout = self._coerce_timeout(timeout)
        else:
            env_timeout: Final = os.environ.get("CISCO_AI_DEFENSE_TIMEOUT")
            resolved_timeout = self._coerce_timeout(env_timeout) if env_timeout is not None else None
        self.async_handler = get_async_httpx_client(llm_provider=httpxSpecialProvider.GuardrailCallback)

        # Register broadly; runtime filtering happens in ``_surface_matches``.
        super().__init__(
            guardrail_name=guardrail_name,
            supported_event_hooks=list(self.get_supported_event_hooks()),
            **kwargs,
        )
        self.timeout = resolved_timeout if resolved_timeout is not None else DEFAULT_TIMEOUT_SECONDS

        self._warn_if_mode_surface_mismatch(kwargs.get("event_hook"))

        verbose_proxy_logger.debug(
            "Cisco AI Defense guardrail initialized: name=%s, "
            "inspection_type=%s, url=%s%s, on_flagged_action=%s, "
            "fallback_on_error=%s, timeout=%ss",
            guardrail_name,
            self.inspection_type,
            self.api_base,
            self.inspect_path,
            self.on_flagged_action,
            self.fallback_on_error,
            self.timeout,
        )

    # ------------------------------------------------------------------
    # Configuration helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_choice(
        value: str | None,
        env_var: str,
        allowed: tuple[str, ...],
        default: str,
        setting_name: str,
    ) -> str:
        candidate: Final = value if value is not None else os.environ.get(env_var)
        if candidate is None:
            return default
        if candidate in allowed:
            return candidate
        verbose_proxy_logger.warning(
            "Cisco AI Defense guardrail: invalid value '%s' for %s, falling back to default '%s'. Allowed values: %s",
            candidate,
            setting_name,
            default,
            ", ".join(allowed),
        )
        return default

    @staticmethod
    def _coerce_timeout(value: str | float) -> float | None:
        try:
            parsed: Final = float(value)
        except (TypeError, ValueError):
            verbose_proxy_logger.warning(
                "Cisco AI Defense guardrail: invalid timeout value '%s', using default %ss",
                value,
                DEFAULT_TIMEOUT_SECONDS,
            )
            return None
        if parsed < 1.0:
            return 1.0
        if parsed > 60.0:
            return 60.0
        return parsed

    @staticmethod
    def _is_mcp_call_type(call_type: str | None) -> bool:
        return bool(call_type) and call_type in _MCP_CALL_TYPES

    # ------------------------------------------------------------------
    # Hook methods
    # ------------------------------------------------------------------

    @log_guardrail_information
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: Literal[
            "completion",
            "text_completion",
            "embeddings",
            "image_generation",
            "moderation",
            "audio_transcription",
            "pass_through_endpoint",
            "rerank",
            "mcp_call",
            "anthropic_messages",
        ],
    ) -> Exception | str | dict[str, object] | None:
        # Trust proxy call_type, not caller-controlled request shape.
        is_mcp: Final = self._is_mcp_call_type(call_type)

        if not self._surface_matches(is_mcp):
            verbose_proxy_logger.debug(
                "Cisco AI Defense guardrail: call_type=%s does not match configured inspection_type=%s, skipping",
                call_type,
                self.inspection_type,
            )
            return data

        event_type: Final = GuardrailEventHooks.pre_mcp_call if is_mcp else GuardrailEventHooks.pre_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            return data

        if is_mcp:
            await self._inspect_mcp_request(data=data, user_api_key_dict=user_api_key_dict)
        else:
            messages: Final = self._extract_inspect_messages_from_request(data, call_type=call_type)
            if not messages:
                verbose_proxy_logger.debug(
                    "Cisco AI Defense guardrail: no scannable messages in pre-call request, skipping"
                )
                return data
            await self._inspect_chat(
                messages=messages,
                request_data=data,
                user_api_key_dict=user_api_key_dict,
                call_type=call_type,
            )

        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
        return data

    @log_guardrail_information
    async def async_moderation_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        call_type: Literal[
            "completion",
            "embeddings",
            "image_generation",
            "moderation",
            "audio_transcription",
            "responses",
            "mcp_call",
            "anthropic_messages",
        ],
    ) -> Exception | str | dict[str, object] | None:
        is_mcp: Final = self._is_mcp_call_type(call_type)

        if not self._surface_matches(is_mcp):
            return data

        event_type: Final = GuardrailEventHooks.during_mcp_call if is_mcp else GuardrailEventHooks.during_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            return data

        if is_mcp:
            await self._inspect_mcp_request(data=data, user_api_key_dict=user_api_key_dict)
        else:
            messages: Final = self._extract_inspect_messages_from_request(data, call_type=call_type)
            if not messages:
                return data
            await self._inspect_chat(
                messages=messages,
                request_data=data,
                user_api_key_dict=user_api_key_dict,
                call_type=call_type,
                event_type="during_call",
            )

        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
        return data

    @log_guardrail_information
    async def async_post_call_success_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        response: LLMResponseTypes,
    ) -> LLMResponseTypes:
        if self.inspection_type != "chat":
            return response

        if self.should_run_guardrail(data=data, event_type=GuardrailEventHooks.post_call) is not True:
            return response

        response_messages: Final = self._extract_response_messages(response)
        custom_tool_calls: Final = tuple(
            item
            for item in (self._field_list(response, "output") if isinstance(response, ResponsesAPIResponse) else ())
            if self._field(item, "type") == "custom_tool_call" and self._field(item, "input")
        )
        if not response_messages and not custom_tool_calls:
            verbose_proxy_logger.debug(
                "Cisco AI Defense guardrail: no response content to scan, skipping post-call analysis"
            )
            return response

        call_type: Final = self._call_type_from_request_route(user_api_key_dict.request_route)
        if response_messages:
            request_messages: Final = self._extract_inspect_messages_from_request(data, call_type=call_type)
            await self._inspect_chat(
                messages=request_messages + response_messages,
                request_data=data,
                user_api_key_dict=user_api_key_dict,
                direction="output",
                response_obj=response,
                call_type=call_type,
            )
        await self._inspect_custom_tool_inputs(custom_tool_calls, data, user_api_key_dict)

        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
        return response

    async def _inspect_custom_tool_inputs(
        self,
        custom_tool_calls: Sequence[object],
        request_data: dict[str, object],  # mutable-ok: the shared inspection records its verdict on the request
        user_api_key_dict: UserAPIKeyAuth,
    ) -> None:
        inputs: Final = tuple(
            (custom_tool_call, text)
            for custom_tool_call in custom_tool_calls
            if isinstance(text := self._field(custom_tool_call, "input"), str)
        )
        scans: Final = await asyncio.gather(
            *(
                self._send_chat_inspection(
                    [{"role": "assistant", "content": text}], request_data, user_api_key_dict, "output"
                )
                for _, text in inputs
            )
        )
        errors: Final = tuple(
            self._apply_custom_tool_scan(custom_tool_call, text, scan, request_data)
            for (custom_tool_call, text), scan in zip(inputs, scans)
        )
        first_error: Final = next((error for error in errors if error is not None), None)
        if first_error is not None:
            raise first_error

    def _apply_custom_tool_scan(
        self,
        custom_tool_call: object,
        text: str,
        scan: _ChatScan,
        request_data: dict[str, object],  # mutable-ok: the shared inspection records its verdict on the request
    ) -> HTTPException | None:
        message: Final = Message(content=text)
        try:
            self._apply_chat_scan(
                scan,
                request_data,
                _ScanContext(
                    surface="chat", direction="output", keep_stricter_verdict=True, includes_request_history=False
                ),
                ModelResponse(choices=[Choices(message=message)]),
            )
        except HTTPException as error:
            return error
        if message.content != text:
            self._set_field(custom_tool_call, "input", message.content)
        return None

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterator[object],
        request_data: dict[str, object],
    ):
        """Buffer and inspect streaming chat output before delivery."""
        from litellm.llms.base_llm.base_model_iterator import MockResponseIterator
        from litellm.main import stream_chunk_builder

        if self.inspection_type != "chat":
            async for chunk in response:
                yield chunk
            return

        if self.should_run_guardrail(data=request_data, event_type=GuardrailEventHooks.post_call) is not True:
            async for chunk in response:
                yield chunk
            return

        verbose_proxy_logger.debug(
            "Cisco AI Defense guardrail (%s): scanning streaming chat response.",
            self.guardrail_name,
        )

        all_chunks: Final[list[object]] = []
        try:
            async for chunk in response:
                all_chunks.append(chunk)
        except Exception as exc:
            verbose_proxy_logger.error(
                "Cisco AI Defense guardrail: upstream streaming failed: %s",
                exc,
            )
            raise

        if not all_chunks:
            return

        if not isinstance(all_chunks[0], (ModelResponse, ModelResponseStream)):
            verbose_proxy_logger.warning(
                "Cisco AI Defense guardrail (%s): unsupported streaming chunk shape (%s) — failing closed.",
                self.guardrail_name,
                type(all_chunks[0]).__name__,
            )
            yield f"data: {json.dumps({'error': {'message': 'Cisco AI Defense: unsupported streaming format — response withheld for safety', 'type': 'guardrail_unsupported_stream', 'code': 400, 'guardrail': self.guardrail_name}})}\n\n"
            return

        assembled: Final = stream_chunk_builder(chunks=all_chunks)
        if assembled is None:
            for chunk in all_chunks:
                yield chunk
            return
        if not isinstance(assembled, ModelResponse):
            verbose_proxy_logger.warning(
                "Cisco AI Defense guardrail (%s): assembled streaming "
                "response has unsupported shape (%s) — failing closed.",
                self.guardrail_name,
                type(assembled).__name__,
            )
            yield f"data: {json.dumps({'error': {'message': 'Cisco AI Defense: unsupported streaming format — response withheld for safety', 'type': 'guardrail_unsupported_stream', 'code': 400, 'guardrail': self.guardrail_name}})}\n\n"
            return

        response_messages: Final = self._extract_response_messages(assembled)
        original_stream_text: Final = self._extract_streaming_chunk_scan_text(all_chunks)
        assembled_text: Final = " ".join(m.get("content", "") for m in response_messages if isinstance(m, dict))
        if original_stream_text and original_stream_text not in assembled_text:
            response_messages.append({"role": "assistant", "content": original_stream_text})
        if not response_messages:
            for chunk in all_chunks:
                yield chunk
            return

        call_type: Final = self._call_type_from_request_route(user_api_key_dict.request_route)
        request_messages: Final = self._extract_inspect_messages_from_request(request_data, call_type=call_type)
        conversation: Final = request_messages + response_messages

        try:
            await self._inspect_chat(
                messages=conversation,
                request_data=request_data,
                user_api_key_dict=user_api_key_dict,
                direction="output",
                response_obj=assembled,
                call_type=call_type,
            )
        except HTTPException as exc:
            error_obj: dict[str, object] = self._http_exception_to_error_obj(exc)
            verbose_proxy_logger.warning(
                "Cisco AI Defense guardrail (%s): streaming response "
                "blocked — emitting SSE error event instead of "
                "delivering buffered chunks.",
                self.guardrail_name,
            )
            yield f"data: {json.dumps({'error': error_obj})}\n\n"
            return
        except Exception as exc:
            verbose_proxy_logger.error(
                "Cisco AI Defense guardrail (%s): streaming response scan failed: %s",
                self.guardrail_name,
                exc,
            )
            error_obj = {
                "message": "Cisco AI Defense streaming scan failed — response withheld.",
                "type": "guardrail_scan_error",
                "code": 500,
                "guardrail": self.guardrail_name,
            }
            yield f"data: {json.dumps({'error': error_obj})}\n\n"
            return

        add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name=self.guardrail_name)

        if self._streaming_content_was_modified(all_chunks, assembled):
            mock_iterator: Final = MockResponseIterator(model_response=assembled)
            async for chunk in mock_iterator:
                yield chunk
        else:
            for chunk in all_chunks:
                yield chunk

    def _build_block_payload(self, context: _ScanContext, verdict: _CiscoVerdict) -> dict[str, object]:
        """Canonical block payload used across all four block paths.

        Same dict is the ``HTTPException.detail`` for chat / MCP request
        and chat response blocks, the ``error`` value in the streaming
        SSE event, and (JSON-encoded) the text content of the synthetic
        MCP response object. Keeps the customer-facing format identical
        regardless of which transport carries the block.
        """
        return {
            "error": "Blocked by Cisco AI Defense Guardrail",
            "message": "Blocked by Cisco AI Defense Guardrail",
            "provider": self._PROVIDER_NAME,
            "guardrail": self.guardrail_name,
            "surface": context.surface,
            "direction": context.direction,
            "action": "block",
            "classifications": list(iter_items(verdict.classifications)),
            "severity": verdict.severity,
            "rules": [r.get("rule_name") for r in iter_items(verdict.rules) if is_str_keyed_dict(r)],
            "explanation": verdict.explanation,
            "event_id": verdict.event_id,
        }

    def _http_exception_to_error_obj(self, exc: HTTPException) -> dict[str, object]:
        """Wrap an ``HTTPException`` detail into the SSE ``error`` payload.

        For Cisco's own blocks the detail is already the canonical block
        payload, so this is a near-passthrough that just adds ``code``
        / ``guardrail`` defaults for non-Cisco / unstructured details.
        """
        error_obj: dict[str, object] = {**exc.detail} if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
        error_obj.setdefault("message", error_obj.get("error", "Guardrail block"))
        error_obj.setdefault("code", exc.status_code)
        error_obj.setdefault("guardrail", self.guardrail_name)
        return error_obj

    @classmethod
    def _streaming_content_was_modified(cls, original_chunks: Sequence[object], assembled: ModelResponse) -> bool:
        """Decide whether redact changed content or tool/function arguments."""
        original_text: Final = cls._extract_streaming_chunk_scan_text(original_chunks)
        assembled_text: Final = " ".join(m.get("content", "") for m in cls._extract_response_messages(assembled))
        return original_text != assembled_text

    @classmethod
    def _extract_streaming_chunk_scan_text(cls, chunks: Sequence[object]) -> str:
        streamed_choices: Final = tuple(
            choice
            for choice in chain.from_iterable(getattr(chunk, "choices", None) or () for chunk in chunks)
            if getattr(choice, "delta", None) is not None
        )
        choice_indices: Final = sorted(frozenset(map(_streamed_choice_index, streamed_choices)))
        choice_texts: Final = (
            cls._extract_streamed_deltas_scan_text(
                tuple(
                    getattr(choice, "delta", None)
                    for choice in streamed_choices
                    if _streamed_choice_index(choice) == index
                )
            )
            for index in choice_indices
        )
        return " ".join(text for text in choice_texts if text)

    @classmethod
    def _extract_streamed_deltas_scan_text(cls, deltas: Sequence[object]) -> str:
        original_text = ""
        argument_text = ""
        reasoning_text = ""  # rebind-ok: streaming reasoning is carried across chunks
        for delta in deltas:
            text = getattr(delta, "content", None)
            if isinstance(text, str):
                original_text += text
            reasoning_text += " ".join(cls._extract_message_reasoning_parts(delta))
            for tc in getattr(delta, "tool_calls", None) or []:
                args = cls._extract_tool_call_arguments(tc)
                if args:
                    argument_text += args
            fc: object | None = getattr(delta, "function_call", None)
            if fc is not None:
                args = cls._extract_function_call_arguments(fc)
                if args:
                    argument_text += args
        return " ".join(part for part in (original_text, reasoning_text, argument_text) if part)

    # ------------------------------------------------------------------
    # MCP post-tool-call hook lives on ``_CiscoAIDefenseMcpMixin`` in
    # ``cisco_ai_defense_mcp.py``. The mixin's methods are inherited via
    # the class declaration above (multiple-inheritance with
    # ``_CiscoAIDefenseMcpMixin`` placed first).
    # ------------------------------------------------------------------

    def _surface_matches(self, is_mcp_traffic: bool) -> bool:
        """Return True when the traffic surface matches the configured type."""
        if self.inspection_type == "mcp":
            return is_mcp_traffic
        return not is_mcp_traffic

    @staticmethod
    def _normalize_event_hooks(event_hook: object) -> set:
        """Coerce a ``mode`` arg (str, enum, or list of either) to a set of values."""

        def _norm(hook: object) -> str | None:
            value: Final = getattr(hook, "value", None)
            if isinstance(value, str):
                return value
            if isinstance(hook, str):
                return hook
            return None

        if event_hook is None:
            return set()
        if isinstance(event_hook, list):
            values = {_norm(h) for h in event_hook}
        else:
            values = {_norm(event_hook)}
        values.discard(None)
        return values

    @staticmethod
    def _infer_inspection_type_from_mode(event_hook: object, current: str) -> str:
        """Return ``mcp`` when ``event_hook`` is exclusively MCP-typed.

        ``pre_mcp_call`` and ``during_mcp_call`` only fire for MCP traffic,
        so a user who picks them clearly wants MCP inspection — auto-flip
        the surface so they don't also have to toggle ``inspection_type``.
        """
        configured: Final = CiscoAIDefenseGuardrail._normalize_event_hooks(event_hook)
        if not configured:
            return current
        mcp_hooks: Final = {"pre_mcp_call", "during_mcp_call"}
        chat_hooks: Final = {"pre_call", "during_call", "post_call"}
        has_mcp: Final = bool(configured & mcp_hooks)
        has_chat: Final = bool(configured & chat_hooks)
        # Exclusively MCP → mcp; exclusively chat → chat; mixed → keep
        # current so the user retains control over the dual-surface case.
        if has_mcp and not has_chat:
            return "mcp"
        if has_chat and not has_mcp:
            return "chat"
        return current

    def _log_decision(
        self,
        context: _ScanContext,
        verdict: _CiscoVerdict,
        duration_ms: float,
        request_data: dict[str, object],
    ) -> None:
        """Emit a single visible log line per scan.

        Mirrors the reference plugin's ``AI_DEFENSE_DECISION`` line so
        operators can observe scans without bumping log levels. INFO for
        allow, WARNING for intervened/redacted, ERROR is left for
        upstream API failures.
        """
        fields: Final[dict[str, object]] = {
            "guardrail": self.guardrail_name,
            "surface": context.surface,
            "direction": context.direction,
            "action": verdict.action,
            "is_safe": verdict.is_safe,
            "severity": verdict.severity,
            "classifications": (list(iter_items(verdict.classifications)) if verdict.classifications else []),
            "rule_violations": sorted(
                {
                    rule.get("rule_name")
                    for rule in iter_items(verdict.rules)
                    if is_str_keyed_dict(rule)
                    and rule.get("rule_name")
                    and rule.get("classification") not in (None, "NONE_VIOLATION")
                }
            ),
            "event_id": verdict.event_id,
            "duration_ms": round(duration_ms, 1),
        }
        # Best-effort request context — useful when correlating with model
        # / MCP-tool calls. None values are dropped for log-line brevity.
        for source_key, target_key in (
            ("model", "model"),
            ("litellm_call_id", "call_id"),
            ("mcp_tool_name", "mcp_tool"),
            ("mcp_server_name", "mcp_server"),
        ):
            value = request_data.get(source_key)
            if value:
                fields[target_key] = value

        payload: Final = {k: v for k, v in fields.items() if v not in (None, [], "")}
        line = "CISCO_AI_DEFENSE_DECISION " + json.dumps(payload, default=str, sort_keys=True, separators=(",", ":"))

        if verdict.action == _ACTION_ALLOW:
            verbose_proxy_logger.info(line)
        else:
            verbose_proxy_logger.warning(line)

    def _warn_if_mode_surface_mismatch(self, event_hook: object) -> None:
        """Log a warning only when ``mode`` mixes both surfaces.

        Auto-inference in ``_infer_inspection_type_from_mode`` handles the
        "exclusively MCP" and "exclusively chat" cases, so this warning
        fires only for genuinely mixed configurations where we can't tell
        which surface the user wants and have to honour their explicit
        ``inspection_type``.
        """
        configured: Final = self._normalize_event_hooks(event_hook)
        mcp_hooks: Final = configured & {"pre_mcp_call", "during_mcp_call"}
        chat_hooks: Final = configured & {"pre_call", "during_call", "post_call"}
        if not (mcp_hooks and chat_hooks):
            return

        unused_hooks: Final = mcp_hooks if self.inspection_type == "chat" else chat_hooks
        verbose_proxy_logger.warning(
            "Cisco AI Defense guardrail '%s' (inspection_type=%s) has mixed "
            "mode %s — the %s event hooks won't fire because this guardrail "
            "only inspects %s traffic. Configure two guardrails (one per "
            "surface) for full coverage, or drop the cross-surface modes.",
            self.guardrail_name,
            self.inspection_type,
            sorted(configured),
            sorted(unused_hooks),
            self.inspection_type,
        )

    # ------------------------------------------------------------------
    # Chat inspection
    # ------------------------------------------------------------------

    async def _inspect_chat(
        self,
        messages: list[dict[str, str]],
        request_data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        direction: str = "input",
        response_obj: object = None,
        call_type: str | None = None,
        event_type: str | None = None,
    ) -> object:
        scan: Final = await self._send_chat_inspection(messages, request_data, user_api_key_dict, direction)
        context: Final = _ScanContext(surface="chat", direction=direction, call_type=call_type, event_type=event_type)
        return self._apply_chat_scan(scan, request_data, context, response_obj)

    async def _send_chat_inspection(
        self,
        messages: list[dict[str, str]],  # mutable-ok: the shared payload builder takes a list
        request_data: dict[str, object],  # mutable-ok: the shared payload builder takes a dict
        user_api_key_dict: UserAPIKeyAuth,
        direction: str,
    ) -> _ChatScan:
        message_order: Final = (
            self._instructions_first_order(messages) if direction == "input" else tuple(range(len(messages)))
        )
        payload: Final = self._build_chat_payload(
            [messages[index] for index in message_order], request_data, user_api_key_dict
        )
        start_time: Final = datetime.now(timezone.utc)
        outcome: Final = await self._chat_inspection_outcome(payload)
        return _ChatScan(outcome, message_order, start_time, datetime.now(timezone.utc))

    async def _chat_inspection_outcome(
        self,
        payload: dict[str, object],  # mutable-ok: the shared request sender takes a dict
    ) -> object:
        try:
            return await self._post_inspection(
                url=f"{self.api_base}{self.inspect_path}", payload=payload, surface="chat"
            )
        except Exception as exc:
            return exc

    def _apply_chat_scan(
        self,
        scan: _ChatScan,
        request_data: dict[str, object],  # mutable-ok: the verdict is recorded on the request
        context: _ScanContext,
        response_obj: object,
    ) -> object:
        if isinstance(scan.outcome, HTTPException):
            raise scan.outcome
        if isinstance(scan.outcome, Exception):
            return self._handle_api_error(
                scan.outcome,
                request_data=request_data,
                start_time=scan.start_time,
                surface=context.surface,
                direction=context.direction,
                end_time=scan.end_time,
            )
        return self._finalize_inspection(
            inspect_response=scan.outcome,
            request_data=request_data,
            context=replace(context, message_order=scan.message_order),
            start_time=scan.start_time,
            response_obj=response_obj,
            end_time=scan.end_time,
        )

    def _build_chat_payload(
        self,
        messages: list[dict[str, str]],
        request_data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
    ) -> dict[str, object]:
        return {
            "messages": messages,
            "metadata": self._build_metadata(request_data, user_api_key_dict),
            "config": self._build_config(),
        }

    # ------------------------------------------------------------------
    # Shared HTTP / metadata helpers
    # ------------------------------------------------------------------

    async def _post_inspection(
        self,
        url: str,
        payload: dict[str, object],
        surface: str,
    ) -> object:
        headers: Final = self._build_headers()
        verbose_proxy_logger.debug(
            "Cisco AI Defense guardrail: posting %s inspection to %s",
            surface,
            url,
        )
        try:
            request: Final = self.async_handler.client.build_request(
                "POST",
                url,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
            response: Final = await self.async_handler.client.send(
                request,
                follow_redirects=False,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status_code: Final = exc.response.status_code if exc.response is not None else 0
            body_snippet = ""
            try:
                body_snippet = exc.response.text[:500] if exc.response else ""
            except Exception:
                body_snippet = ""
            raise CiscoAIDefenseGuardrailAPIError(
                f"Cisco AI Defense {surface} API returned HTTP {status_code}: {body_snippet}",
                status_code=status_code,
            ) from exc
        except httpx.TimeoutException as exc:
            raise CiscoAIDefenseGuardrailAPIError(
                f"Cisco AI Defense {surface} API call timed out after {self.timeout}s"
            ) from exc
        except httpx.RequestError as exc:
            raise CiscoAIDefenseGuardrailAPIError(f"Cisco AI Defense {surface} API request failed: {exc}") from exc

        try:
            return _DECODED_JSON.validate_python(response.json())
        except ValueError as exc:
            raise CiscoAIDefenseGuardrailAPIError(
                f"Cisco AI Defense {surface} API returned a non-JSON response"
            ) from exc

    def _build_headers(self) -> dict[str, str]:
        return {
            CISCO_API_KEY_HEADER: self.api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"litellm/{litellm_version}",
        }

    def _build_metadata(
        self,
        request_data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
    ) -> dict[str, object]:
        metadata: Final[dict[str, object]] = {}

        user: Final = request_data.get("user") or getattr(user_api_key_dict, "user_id", None)
        if user:
            metadata["user"] = str(user)

        litellm_call_id: Final = request_data.get("litellm_call_id")
        if litellm_call_id:
            metadata["client_transaction_id"] = str(litellm_call_id)

        request_metadata: Final = request_data.get("metadata") or {}
        if isinstance(request_metadata, dict):
            for src_key in (
                "src_app",
                "dst_app",
                "src_ip",
                "dst_ip",
                "dst_host",
                "sni",
                "user_agent",
            ):
                value = request_metadata.get(src_key)
                if value:
                    metadata[src_key] = str(value)

        return metadata

    def _build_config(self) -> dict[str, object]:
        config: Final[dict[str, object]] = {}
        if self.enabled_rules:
            config["enabled_rules"] = self.enabled_rules
        if self.integration_profile_id:
            config["integration_profile_id"] = self.integration_profile_id
        if self.integration_profile_version:
            config["integration_profile_version"] = self.integration_profile_version
        if self.integration_tenant_id:
            config["integration_tenant_id"] = self.integration_tenant_id
        if self.integration_type:
            config["integration_type"] = self.integration_type
        return config

    @staticmethod
    def _normalize_rule(rule: object) -> dict[str, object]:
        """Coerce a user-supplied rule into the wire-shape dict Cisco expects.

        Accepts ``str``, ``dict``, and Pydantic model inputs.
        """
        if isinstance(rule, str):
            return {"rule_name": rule}

        if not isinstance(rule, dict):
            # Pydantic BaseModel (CiscoAIDefenseRule and friends): dump
            # to a dict and re-enter the dict branch. Anything else
            # falls through to the explicit raise so misconfig still
            # surfaces clearly at startup instead of mid-request.
            model_dump: Final = getattr(rule, "model_dump", None)
            if callable(model_dump):
                try:
                    dumped = model_dump(exclude_none=True)
                except TypeError:
                    dumped = model_dump()
                if isinstance(dumped, dict):
                    rule = dumped

        if isinstance(rule, dict):
            normalized: Final[dict[str, object]] = {}
            rule_name: Final = rule.get("rule_name")
            if rule_name:
                normalized["rule_name"] = rule_name
            entity_types: Final = rule.get("entity_types")
            if entity_types:
                normalized["entity_types"] = list(entity_types)
            rule_id: Final = rule.get("rule_id")
            if rule_id is not None:
                normalized["rule_id"] = rule_id
            classification: Final = rule.get("classification")
            if classification:
                normalized["classification"] = classification
            return normalized

        raise ValueError(f"Cisco AI Defense guardrail: invalid rule definition: {rule!r}")

    # ------------------------------------------------------------------
    # Response processing
    # ------------------------------------------------------------------

    def _finalize_inspection(
        self,
        inspect_response: object,
        request_data: dict[str, object],
        context: _ScanContext,
        start_time: datetime,
        response_obj: object = None,
        end_time: datetime | None = None,
    ) -> object:
        """Parse, log, and (optionally) raise/redact on the Cisco verdict.

        ``context.direction`` is ``"input"`` for request scans and ``"output"``
        for response scans (used for metadata namespacing and response headers).
        ``response_obj`` is the LiteLLM response object (or MCP tool-call
        response) used when applying a ``redact`` action to outputs.

        Cisco AI Defense returns two different envelope shapes depending on
        the endpoint:

        * ``/api/v1/inspect/chat`` — top-level verdict
          ``{"is_safe": ..., "classifications": [...], "action": ..., ...}``
        * ``/api/v1/inspect/mcp`` — JSON-RPC wrapper
          ``{"jsonrpc": "2.0", "id": ..., "result": {<same verdict>}}``

        We unwrap the JSON-RPC ``result`` so both endpoints feed the same
        downstream code path. The error envelope detection below already
        handles ``error`` at either level.
        """
        # Surface JSON-RPC error envelopes (HTTP 200 + Cisco-side error) the
        # same way as transport errors: fail-open or fail-closed.
        jsonrpc_error: Final = self._extract_jsonrpc_error(inspect_response)
        if jsonrpc_error is not None:
            verbose_proxy_logger.warning(
                "Cisco AI Defense guardrail: API returned JSON-RPC error envelope (code=%s message=%s)",
                jsonrpc_error.get("code"),
                jsonrpc_error.get("message"),
            )
            return self._handle_api_error(
                CiscoAIDefenseGuardrailAPIError(
                    f"AI Defense error code={jsonrpc_error.get('code')} message={jsonrpc_error.get('message')}"
                ),
                request_data=request_data,
                start_time=start_time,
                surface=context.surface,
                direction=context.direction,
                end_time=end_time,
            )

        # Unwrap the JSON-RPC ``result`` envelope used by the MCP inspect
        # endpoint. The chat endpoint returns the verdict at the top
        # level and isn't wrapped, so this is a no-op there.
        verdict_dict: Final = self._unwrap_verdict_envelope(inspect_response)

        # OpenAPI spec lists `classification` as required (singular) but
        # examples & SDK return `classifications` (plural). Accept both.
        classifications: Final = (
            verdict_dict.get("classifications")
            or ([verdict_dict["classification"]] if verdict_dict.get("classification") else [])
            or []
        )
        verdict = _CiscoVerdict(
            is_safe=verdict_dict.get("is_safe"),
            classifications=classifications,
            severity=verdict_dict.get("severity"),
            rules=verdict_dict.get("rules") or [],
            explanation=verdict_dict.get("explanation"),
            event_id=verdict_dict.get("event_id"),
            sanitized_text=self._extract_sanitized_text(verdict_dict),
            sanitized_messages=self._extract_sanitized_messages(
                verdict_dict,
                include_redacted_content=context.surface == "chat",
            ),
            sanitized_mcp_arguments=self._extract_sanitized_mcp_arguments(verdict_dict),
            sanitized_mcp_payload=self._extract_sanitized_mcp_payload(verdict_dict),
            detected_spans=as_object_list(verdict_dict.get("detected_spans")) or (),
        )

        action_raw: Final = verdict_dict.get("action")
        if isinstance(action_raw, str) and action_raw.strip():
            action = self._normalize_action(action_raw)
        else:
            action = _ACTION_ALLOW
        verdict = replace(verdict, action=action)

        finished_at: Final = end_time or datetime.now()
        duration: Final = (finished_at - start_time).total_seconds()

        if context.surface == "mcp":
            logging_event_type = (
                GuardrailEventHooks.during_mcp_call
                if context.direction == "output"
                else GuardrailEventHooks.pre_mcp_call
            )
        else:
            logging_event_type = (
                GuardrailEventHooks.post_call if context.direction == "output" else GuardrailEventHooks.pre_call
            )

        # A during-call scan happens after the model has already consumed the
        # original request. Rewriting request_data here cannot undo that
        # exposure, so a Redact verdict must block instead of returning 200.
        redacted: Final = (
            action == _ACTION_REDACT
            and context.event_type != "during_call"
            and self._apply_redaction(request_data, response_obj, context, verdict)
        )
        applied_action: Final = self._applied_action(action, redacted)

        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_provider=self._PROVIDER_NAME,
            guardrail_json_response=self._sanitize_response_for_logging(
                inspect_response, surface=context.surface, action=action, message_order=context.message_order
            ),
            request_data=request_data,
            guardrail_status=("guardrail_intervened" if action in (_ACTION_BLOCK, _ACTION_REDACT) else "success"),
            start_time=start_time.timestamp(),
            end_time=finished_at.timestamp(),
            duration=duration,
            masked_entity_count=self._extract_masked_entity_count(verdict.rules),
            event_type=logging_event_type,
            tracing_detail={"guardrail_action": applied_action},
        )

        self._stash_verdict_on_request(request_data, context, verdict)

        self._log_decision(context, verdict, duration * 1000, request_data)

        if redacted:
            verbose_proxy_logger.info(
                "Cisco AI Defense guardrail (%s): redaction applied (event_id=%s)",
                context.surface,
                verdict.event_id,
            )
        elif action == _ACTION_REDACT:
            verbose_proxy_logger.warning(
                "Cisco AI Defense guardrail (%s): redact requested but no safe rewrite was available — blocking",
                context.surface,
            )
        if applied_action == "blocked":
            raise HTTPException(
                status_code=400,
                detail=self._build_block_payload(context, verdict),
            )
        if applied_action == "flagged":
            verbose_proxy_logger.info(
                "Cisco AI Defense guardrail (%s): violation in monitor mode — request allowed to proceed (event_id=%s)",
                context.surface,
                verdict.event_id,
            )
        return inspect_response

    def _applied_action(self, action: str, redacted: bool) -> Literal["passed", "masked", "blocked", "flagged"]:
        if action == _ACTION_ALLOW:
            return "passed"
        if action == _ACTION_REDACT:
            # Never forward content AI Defense asked us to redact when the
            # rewrite could not be applied, including in monitor mode.
            return "masked" if redacted else "blocked"
        if self.on_flagged_action == "block":
            return "blocked"
        return "flagged"

    @staticmethod
    def _stash_verdict_on_request(
        request_data: dict[str, object], context: _ScanContext, verdict: _CiscoVerdict
    ) -> None:
        """Surface the Cisco verdict on the request metadata for observability."""
        metadata_store: Final = request_data.setdefault("metadata", {})
        if not isinstance(metadata_store, dict):
            return
        prefix: Final = f"cisco_ai_defense_{context.surface}_{context.direction}"
        stored_action: Final = CiscoAIDefenseGuardrail._field(request_data.get("metadata"), f"{prefix}_action")
        if context.keep_stricter_verdict and _strictness(stored_action) >= _strictness(verdict.action):
            return
        metadata_store[f"{prefix}_is_safe"] = verdict.is_safe
        if verdict.action:
            metadata_store[f"{prefix}_action"] = verdict.action
        if verdict.classifications:
            metadata_store[f"{prefix}_classifications"] = list(iter_items(verdict.classifications))
        if verdict.severity:
            metadata_store[f"{prefix}_severity"] = verdict.severity
        if verdict.rules:
            metadata_store[f"{prefix}_rules"] = [
                rule.get("rule_name") for rule in iter_items(verdict.rules) if is_str_keyed_dict(rule)
            ]
        if verdict.event_id:
            metadata_store[f"{prefix}_event_id"] = verdict.event_id

    _REDACTED_LOG_KEYS = frozenset(
        {
            "raw_request",
            "sanitized_payload",
            "sanitizedPayload",
            "modified_payload",
            "modifiedPayload",
            "redacted_content",
            "redactedContent",
        }
    )

    @classmethod
    def _sanitize_response_for_logging(
        cls,
        inspect_response: object,
        surface: str,
        action: str | None = None,
        message_order: tuple[int, ...] = (),
    ) -> dict[str, object]:
        """Drop bulky / privacy-sensitive fields, recursing into nested dicts.

        MCP verdicts are commonly nested under ``result``, so a
        top-level-only strip would leave ``result.raw_request`` or
        ``result.sanitized_payload`` in the logging metadata.
        """
        if not is_str_keyed_dict(inspect_response):
            return {"surface": surface, **({"action": action} if action else {})}
        sanitized: Final = cls._strip_sensitive_keys(inspect_response, message_order)
        sanitized["surface"] = surface
        if action:
            sanitized["action"] = action
        return sanitized

    @classmethod
    def _strip_sensitive_keys(cls, d: Mapping[str, object], message_order: tuple[int, ...] = ()) -> dict[str, object]:
        """Recursively strip privacy-sensitive keys from a verdict dict."""
        out: Final[dict[str, object]] = {}
        for key, value in d.items():
            if key.startswith("_") or key in cls._REDACTED_LOG_KEYS:
                continue
            if isinstance(value, dict):
                out[key] = cls._strip_sensitive_keys(value, message_order)
            elif key in cls._MESSAGE_FINDING_KEYS and (findings := parts_of(value)):
                out[key] = [cls._finding_in_request_order(finding, message_order) for finding in findings]
            else:
                out[key] = value
        return out

    _MESSAGE_FINDING_KEYS = frozenset({"detected_spans", "detected_pii"})

    @classmethod
    def _finding_in_request_order(cls, finding: object, message_order: tuple[int, ...]) -> object:
        if not is_str_keyed_dict(finding):
            return finding
        index: Final = finding.get("message_index")
        position: Final = cls._message_position(index)
        if position is None or position >= len(message_order):
            return finding
        request_index: Final = message_order[position]
        return {**finding, "message_index": str(request_index) if isinstance(index, str) else request_index}

    @staticmethod
    def _message_position(index: object) -> int | None:
        if isinstance(index, str) and index.isascii() and index.isdigit():
            return int(index)
        if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
            return index
        return None

    # ------------------------------------------------------------------
    # Verdict extraction helpers (sanitized content + JSON-RPC errors)
    # ------------------------------------------------------------------

    _DECISION_FIELDS: tuple[str, ...] = (
        "action",
        "allowed",
        "blocked",
        "safe",
        "is_safe",
        "decision",
        "verdict",
        "status",
        "score",
        "risk_score",
        "confidence",
        "categories",
        "classifications",
        "violations",
        "threats",
        "policies",
        "reason",
        "rules",
        "sanitized_text",
        "sanitizedText",
        "sanitized_payload",
    )

    @classmethod
    def _has_decision_fields(cls, payload: object) -> bool:
        if not isinstance(payload, dict):
            return False
        return any(key in payload for key in cls._DECISION_FIELDS)

    @classmethod
    def _unwrap_verdict_envelope(cls, inspect_response: object) -> dict[str, object]:
        """Return the dict that actually holds is_safe / action / rules.

        Cisco AI Defense returns the verdict at different nesting depths
        depending on the endpoint and SDK version:

        * ``/api/v1/inspect/chat`` — verdict is at the top level.
        * ``/api/v1/inspect/mcp`` — JSON-RPC envelope wraps the verdict
          under ``result``.
        * Some SDKs nest under ``data`` / ``inspection`` / ``ai_defense``.

        Mirrors the reference plugin's ``_decision_payload`` so the
        handler tolerates every shape Cisco's own tested integration
        already supports.
        """
        if not is_str_keyed_dict(inspect_response):
            return {}

        if cls._has_decision_fields(inspect_response):
            return inspect_response

        for key in ("result", "data", "inspection", "ai_defense", "aiDefense"):
            value = inspect_response.get(key)
            if is_str_keyed_dict(value) and cls._has_decision_fields(value):
                return value

        result: Final = inspect_response.get("result")
        if is_str_keyed_dict(result):
            for key in ("data", "inspection", "ai_defense", "aiDefense"):
                value = result.get(key)
                if is_str_keyed_dict(value) and cls._has_decision_fields(value):
                    return value

        return inspect_response

    @staticmethod
    def _extract_jsonrpc_error(
        inspect_response: object,
    ) -> dict[str, object] | None:
        """Detect a JSON-RPC error envelope inside an HTTP 200 response.

        The Cisco Inspect API can return ``{"error": {...}}`` (or nest one
        under ``"result"``) inside a 200. We treat that the same as a
        transport error so the configured ``fallback_on_error`` policy
        applies.
        """
        if not is_str_keyed_dict(inspect_response):
            return None
        error: Final = inspect_response.get("error")
        if isinstance(error, dict):
            return error
        result: Final = inspect_response.get("result")
        if isinstance(result, dict):
            inner: Final = result.get("error")
            if isinstance(inner, dict):
                return inner
        return None

    @staticmethod
    def _normalize_action(raw_action: str) -> str:
        """Map Cisco/reference-plugin action vocabulary to ours."""
        normalized: Final = raw_action.strip().lower()
        if normalized in {
            "deny",
            "denied",
            "block",
            "blocked",
            "reject",
            "rejected",
            "unsafe",
            "malicious",
        }:
            return _ACTION_BLOCK
        if normalized in {"redact", "redacted", "sanitize", "sanitized", "mask"}:
            return _ACTION_REDACT
        if normalized in {"allow", "allowed", "safe", "ok"}:
            return _ACTION_ALLOW
        verbose_proxy_logger.warning(
            "Cisco AI Defense guardrail: unrecognized action %r treated as block",
            raw_action,
        )
        return _ACTION_BLOCK

    @staticmethod
    def _extract_sanitized_text(
        inspect_response: Mapping[str, object],
    ) -> str | None:
        """Pull ``sanitized_text`` (or camelCase variant) off the verdict."""
        for key in ("sanitized_text", "sanitizedText"):
            value = inspect_response.get(key)
            if isinstance(value, str) and value:
                return value
        result: Final = inspect_response.get("result")
        if isinstance(result, dict):
            for key in ("sanitized_text", "sanitizedText"):
                value = result.get(key)
                if isinstance(value, str) and value:
                    return value
        return None

    @staticmethod
    def _extract_sanitized_messages(
        inspect_response: Mapping[str, object],
        *,
        include_redacted_content: bool = True,
    ) -> list[dict[str, object]] | None:
        """Pull a sanitized OpenAI-format messages array off the verdict.

        Cisco can return the rewrite under several keys; we accept any of
        the common variants and stop at the first non-empty match.
        """
        containers: Final = (
            inspect_response,
            *(
                container
                for container in (inspect_response.get("result"), inspect_response.get("data"))
                if is_str_keyed_dict(container)
            ),
        )

        for container in containers:
            for key in (
                "sanitized_messages",
                "sanitizedMessages",
                "modified_messages",
                "modifiedMessages",
            ):
                if messages := CiscoAIDefenseGuardrail._sanitized_message_list(container.get(key)):
                    return messages
        for container in containers:
            for key in (
                "sanitized_payload",
                "sanitizedPayload",
                "modified_payload",
                "modifiedPayload",
            ):
                payload = container.get(key)
                if is_str_keyed_dict(payload) and (
                    messages := CiscoAIDefenseGuardrail._sanitized_message_list(payload.get("messages"))
                ):
                    return messages
        if include_redacted_content:
            return CiscoAIDefenseGuardrail._messages_from_redacted_content(containers)
        return None

    @staticmethod
    def _sanitized_message_list(value: object) -> list[dict[str, object]]:
        return [message for message in as_object_list(value) or () if is_str_keyed_dict(message)]

    @classmethod
    def _messages_from_redacted_content(
        cls, containers: Sequence[Mapping[str, object]]
    ) -> list[dict[str, object]] | None:
        for container in containers:
            for encoded in map(container.get, ("redacted_content", "redactedContent")):
                if messages := cls._decode_redacted_messages(encoded):
                    return messages
        return None

    @classmethod
    def _decode_redacted_messages(cls, encoded: object) -> list[dict[str, object]]:
        try:
            decoded: Final[object] = json.loads(encoded) if isinstance(encoded, str) else encoded
        except json.JSONDecodeError:
            return []
        return cls._sanitized_message_list(decoded.get("messages") if is_str_keyed_dict(decoded) else decoded)

    def _apply_redaction(
        self,
        request_data: dict[str, object],
        response_obj: object,
        context: _ScanContext,
        verdict: _CiscoVerdict,
    ) -> bool:
        """Apply a Cisco-supplied rewrite to the request/response in place.

        Returns True when a rewrite was applied; False when there was no
        suitable surface to rewrite (caller then blocks the redaction verdict).
        """
        if context.surface == "mcp" and context.direction == "input":
            return self._redact_mcp_input(
                request_data,
                verdict.sanitized_text,
                verdict.sanitized_mcp_arguments,
                verdict.sanitized_mcp_payload,
                self._build_mcp_request_payload(request_data),
            )
        if context.surface == "mcp" and context.direction == "output":
            if response_obj is None:
                return False
            return self._redact_mcp_tool_response(request_data, response_obj, verdict.sanitized_mcp_payload)
        if context.surface == "chat" and context.direction == "input":
            sanitized_messages: Final = verdict.sanitized_messages
            if sanitized_messages is None:
                return self._redact_chat_input(request_data, verdict.sanitized_text, None, call_type=context.call_type)
            return self._redact_chat_input(
                request_data,
                verdict.sanitized_text,
                [
                    sanitized_messages[position]
                    for position in self._reply_positions(context.message_order, len(sanitized_messages))
                ],
                call_type=context.call_type,
                detected_spans=verdict.detected_spans,
            )
        if context.surface == "chat" and context.direction == "output":
            return self._redact_chat_output(
                request_data if context.includes_request_history else {},
                response_obj,
                verdict.sanitized_text,
                verdict.sanitized_messages,
                call_type=context.call_type,
            )
        return False

    def _redact_mcp_input(
        self,
        request_data: dict,
        sanitized_text: str | None,
        sanitized_mcp_arguments: dict[str, object] | None,
        sanitized_mcp_payload: Mapping[str, object] | None,
        inspected_payload: Mapping[str, object] | None,
    ) -> bool:
        """Apply MCP argument masks only when the inspected call shape is preserved."""
        original_args: Final = self._mcp_argument_candidates(request_data)
        if sanitized_mcp_arguments is not None:
            if not original_args or any(
                not self._mcp_values_only_changed(original, sanitized_mcp_arguments)
                or not self._mcp_has_string_change(original, sanitized_mcp_arguments)
                for original in original_args
            ):
                return False
            if sanitized_mcp_payload is not None and not self._mcp_request_payload_is_aligned(
                inspected_payload, sanitized_mcp_payload, sanitized_mcp_arguments
            ):
                return False
            self._set_redacted_mcp_arguments(request_data, sanitized_mcp_arguments)
            return True
        if sanitized_text:
            if len(original_args) != 1:
                return False
            rewritten: Final = self._replace_single_mcp_string(original_args[0], sanitized_text)
            if rewritten is None or not self._mcp_has_string_change(original_args[0], rewritten):
                return False
            self._set_redacted_mcp_arguments(request_data, rewritten)
            return True
        return False

    @staticmethod
    def _set_redacted_mcp_arguments(
        request_data: dict[str, object],  # mutable-ok: the pre-call dispatcher reads the updated arguments
        arguments: object,
    ) -> None:
        params: Final = request_data.get("params")
        if is_str_keyed_dict(params):
            params["arguments"] = arguments
        request_data.update(
            mcp_arguments=arguments,
            modified_arguments=arguments,
            **({"arguments": arguments} if is_str_keyed_dict(request_data.get("arguments")) else {}),
        )

    @staticmethod
    def _mcp_argument_candidates(request_data: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
        params: Final = request_data.get("params")
        values: Final = (
            request_data.get("mcp_arguments"),
            request_data.get("arguments"),
            params.get("arguments") if is_str_keyed_dict(params) else None,
        )
        return tuple(
            value
            for index, value in enumerate(values)
            if is_str_keyed_dict(value) and all(value is not previous for previous in values[:index])
        )

    @classmethod
    def _mcp_values_only_changed(cls, original: object, sanitized: object) -> bool:
        """Allow string masks while requiring every container and non-string value to match."""
        if isinstance(original, str) and isinstance(sanitized, str):
            return original == sanitized or cls._mcp_string_is_token_substitution(original, sanitized)
        if type(original) is not type(sanitized):
            return False
        if is_str_keyed_dict(original) and is_str_keyed_dict(sanitized):
            return original.keys() == sanitized.keys() and all(
                cls._mcp_values_only_changed(original[key], sanitized[key]) for key in original
            )
        if isinstance(original, (list, tuple)) and isinstance(sanitized, (list, tuple)):
            original_items: Final[Sequence[object]] = original
            sanitized_items: Final[Sequence[object]] = sanitized
            return len(original_items) == len(sanitized_items) and all(
                cls._mcp_values_only_changed(left, right) for left, right in zip(original_items, sanitized_items)
            )
        return original == sanitized

    @staticmethod
    def _mcp_string_is_token_substitution(original: str, sanitized: str) -> bool:
        """Require each changed MCP string to differ only by bracketed mask tokens."""
        if original == sanitized:
            return False
        matches: Final = tuple(re.finditer(r"\[[^\[\]\r\n]+\]", sanitized))
        if not matches:
            return False
        first, last = sanitized[: matches[0].start()], sanitized[matches[-1].end() :]
        if not original.startswith(first) or len(first) + len(last) > len(original):
            return False
        if last and not original.endswith(last):
            return False
        limit: Final = len(original) - len(last)
        literals: Final = (sanitized[previous.end() : following.start()] for previous, following in pairwise(matches))
        search_from = len(first)  # rebind-ok: subsequent literals must match later in the original text
        for literal in filter(None, literals):
            if (position := original.find(literal, search_from, limit)) < 0:
                return False
            search_from = position + len(literal)
        return True

    @classmethod
    def _mcp_has_string_change(cls, original: object, sanitized: object) -> bool:
        if isinstance(original, str) and isinstance(sanitized, str):
            return original != sanitized
        if is_str_keyed_dict(original) and is_str_keyed_dict(sanitized):
            return any(cls._mcp_has_string_change(original[key], sanitized[key]) for key in original)
        if (
            type(original) is type(sanitized)
            and isinstance(original, (list, tuple))
            and isinstance(sanitized, (list, tuple))
        ):
            original_items: Final[Sequence[object]] = original
            sanitized_items: Final[Sequence[object]] = sanitized
            return any(cls._mcp_has_string_change(left, right) for left, right in zip(original_items, sanitized_items))
        return False

    @classmethod
    def _replace_single_mcp_string(cls, value: object, replacement: str) -> object | None:
        """Rewrite only when the argument map contains exactly one string leaf."""
        if isinstance(value, str):
            return replacement
        if is_str_keyed_dict(value):
            if cls._count_mcp_strings(value) != 1:
                return None
            return {
                key: cls._replace_single_mcp_string(item, replacement) if cls._count_mcp_strings(item) else item
                for key, item in value.items()
            }
        items: Final = as_object_list(value)
        if items is not None:
            if cls._count_mcp_strings(items) != 1:
                return None
            return [
                cls._replace_single_mcp_string(item, replacement) if cls._count_mcp_strings(item) else item
                for item in items
            ]
        return None

    @classmethod
    def _count_mcp_strings(cls, value: object) -> int:
        if isinstance(value, str):
            return 1
        if is_str_keyed_dict(value):
            return sum(cls._count_mcp_strings(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            items: Final[Sequence[object]] = value
            return sum(cls._count_mcp_strings(item) for item in items)
        return 0

    @classmethod
    def _mcp_request_payload_is_aligned(
        cls,
        original: Mapping[str, object] | None,
        sanitized: Mapping[str, object],
        sanitized_arguments: Mapping[str, object],
    ) -> bool:
        if original is None or sanitized.keys() != original.keys():
            return False
        for key in ("jsonrpc", "id", "method"):
            if original.get(key) != sanitized.get(key):
                return False
        original_params: Final = original.get("params")
        sanitized_params: Final = sanitized.get("params")
        if not is_str_keyed_dict(original_params) or not is_str_keyed_dict(sanitized_params):
            return False
        if original_params.keys() != sanitized_params.keys():
            return False
        for key in original_params:
            if key == "arguments":
                if sanitized_params[key] != sanitized_arguments or not cls._mcp_values_only_changed(
                    original_params[key], sanitized_arguments
                ):
                    return False
            elif original_params[key] != sanitized_params[key]:
                return False
        return True

    def _redact_chat_input(
        self,
        request_data: dict[str, object],
        sanitized_text: str | None,
        sanitized_messages: Sequence[Mapping[str, object]] | None,
        *,
        call_type: str | None = None,
        detected_spans: Sequence[object] = (),
    ) -> bool:
        """Rewrite chat request input (``messages`` or ``input``)."""
        uses_input: Final = "input" in request_data and "messages" not in request_data
        request_input: Final[object] = request_data.get("input")
        is_anthropic_messages: Final = self._is_anthropic_messages_request(call_type)
        system_field: Final = "system" if is_anthropic_messages else "instructions"
        skip_system_message: Final = effective_skip_system_message_for_guardrail(self)
        if is_anthropic_messages and not skip_system_message:
            system_parts: Final = as_object_list(request_data.get("system")) or ()
            block_text: Final = tuple(
                (index, block, text)
                for index, block in enumerate(system_parts)
                if is_str_keyed_dict(block) and block.get("type") == "text" and (text := str_param(block, "text"))
            )
            if len(block_text) > 1:
                return self._redact_anthropic_system_blocks(
                    request_data, system_parts, block_text, sanitized_messages, detected_spans
                )
        has_system_content: Final = (
            bool(self._normalize_message_content(request_data.get(system_field))) and not skip_system_message
        )
        if has_system_content and sanitized_messages and self._has_explicit_instruction_messages(request_data):
            inspected_messages: Final = self._extract_inspect_messages_from_request(request_data, call_type=call_type)
            if len(inspected_messages) != len(sanitized_messages) or any(
                not self._redaction_roles_match(original.get("role"), sanitized.get("role"))
                for original, sanitized in zip(inspected_messages, sanitized_messages)
            ):
                return False
        instructions_redacted: Final = has_system_content and self._redact_responses_instructions(
            request_data, sanitized_text, sanitized_messages, system_field=system_field
        )
        remaining_messages: Final = (
            self._drop_first_instruction_message(sanitized_messages, allow_assistant_first=True)
            if instructions_redacted
            else sanitized_messages
        )
        if has_system_content and not remaining_messages:
            return (
                instructions_redacted
                and not uses_input
                and not any(key in request_data for key in ("messages", "prompt"))
            )
        if remaining_messages:
            if uses_input:
                rewritten: Final = self._merge_redacted_responses_input(
                    request_input,
                    remaining_messages,
                    skip_system_messages=skip_system_message,
                )
                if rewritten is not None:
                    request_data["input"] = rewritten  # rebind-ok: the pre-call hook forwards this request object
                    return True
                return False
            original_messages: Final = request_data.get("messages")
            merged_messages: Final = self._merge_redacted_messages(
                original_messages,
                remaining_messages,
                skip_system_messages=skip_system_message and not is_anthropic_messages,
            )
            if merged_messages is None:
                return False
            request_data["messages"] = merged_messages
            return True
        if sanitized_text:
            if uses_input:
                rewritten_input: Final = self._rewrite_responses_input_text(
                    request_input, sanitized_text, skip_system_messages=skip_system_message
                )
                if rewritten_input is not None:
                    request_data["input"] = rewritten_input
                    return True
                return False
            return self._rewrite_single_chat_user_message(request_data, sanitized_text)
        return False

    @classmethod
    def _redact_anthropic_system_blocks(
        cls,
        request_data: dict[str, object],  # mutable-ok: the pre-call hook forwards this request object
        system_parts: Sequence[object],
        blocks: Sequence[tuple[int, Mapping[str, object], str]],
        sanitized_messages: Sequence[Mapping[str, object]] | None,
        detected_spans: Sequence[object],
    ) -> bool:
        if not sanitized_messages or not cls._matches_instruction_message(sanitized_messages[0], allow_assistant=True):
            return False
        masked_text: Final = str_param(sanitized_messages[0], "content")
        text_blocks: Final = tuple(text for _, _, text in blocks)
        original_text: Final = " ".join(text_blocks)
        if masked_text is None or original_text != cls._normalize_message_content(request_data.get("system")):
            return False

        # The combined system prompt is the first inspection message, including after role sorting.
        boundaries: Final = tuple(accumulate((len(text) + 1 for text in text_blocks), initial=0))
        spans: Final = cls._flat_system_spans(detected_spans)
        if spans is None or any(
            end > len(original_text) or end >= boundaries[bisect_right(boundaries, start)] for start, end in spans
        ):
            return False
        shifts: Final = cls._verified_system_mask_shifts(original_text, masked_text, spans)
        if shifts is None:
            return False
        end_offsets: Final = tuple(end for _, end in spans)
        projected: Final = (
            (start + shifts[bisect_right(end_offsets, start)], end + shifts[bisect_right(end_offsets, end)])
            for start, end in zip(boundaries, (boundary - 1 for boundary in boundaries[1:]))
        )
        replacements: Final = {
            index: {**block, "text": masked_text[start:end]}
            for (index, block, _), (start, end) in zip(blocks, projected)
        }
        messages: Final = cls._merge_redacted_messages(request_data.get("messages"), sanitized_messages[1:])
        if messages is None:
            return False
        request_data.update(
            system=[replacements.get(index, part) for index, part in enumerate(system_parts)],
            messages=messages,
        )
        return True

    @classmethod
    def _flat_system_spans(cls, detected_spans: Sequence[object]) -> tuple[tuple[int, int], ...] | None:
        system_spans: Final = tuple(
            finding
            for finding in detected_spans
            if is_str_keyed_dict(finding) and cls._message_position(finding.get("message_index")) == 0
        )
        if any(finding.get("content_part_index") is not None for finding in system_spans):
            return None
        offsets: Final = tuple(
            (cls._message_position(finding.get("start_index")), cls._message_position(finding.get("end_index")))
            for finding in system_spans
        )
        valid_spans: Final = tuple(
            (start, end) for start, end in offsets if start is not None and end is not None and start < end
        )
        return tuple(sorted(set(valid_spans))) if len(valid_spans) == len(offsets) else None

    @staticmethod
    def _verified_system_mask_shifts(
        original: str, masked: str, spans: Sequence[tuple[int, int]]
    ) -> tuple[int, ...] | None:
        """Verify the exact verdict text and track the offset shift after each mask."""
        shifts: Final = [0]
        original_offset = 0  # rebind-ok: each validated span advances the original text cursor
        for start, end in spans:
            if start < original_offset or not masked.startswith(
                original[original_offset:start], original_offset + shifts[-1]
            ):
                return None
            if not (mask := _REDACTION_MASK.match(masked, start + shifts[-1])) or original[start:end] == mask.group():
                return None
            shifts.append(mask.end() - end)
            original_offset = end
        return tuple(shifts) if masked[original_offset + shifts[-1] :] == original[original_offset:] else None

    @classmethod
    def _merge_redacted_messages(
        cls,
        original_messages: object,
        sanitized_messages: Sequence[Mapping[str, object]],
        *,
        skip_system_messages: bool = False,
    ) -> Sequence[object] | None:
        """Apply sanitized text while preserving the original message structure.

        AI Defense's chat inspection payload is flattened to role/content pairs.
        Only merge that representation when inspected messages align by role.
        Uninspected empty messages stay in place. Tool-call messages are kept
        only when their flattened inspected text is unchanged.
        """
        messages: Final = as_object_list(original_messages)
        if messages is None:
            return None

        scanned: Final = (cls._scanned_chat_message(message, skip_system_messages) for message in messages)
        eligible: Final = tuple((index, scan) for index, scan in enumerate(scanned) if scan is not None)
        if len(eligible) != len(sanitized_messages):
            return None

        merged: Final = list(messages)
        for (index, (original, scanned_content, has_tool_arguments)), sanitized in zip(eligible, sanitized_messages):
            if not is_str_keyed_dict(sanitized) or not cls._redaction_roles_match(
                original.get("role"), sanitized.get("role")
            ):
                return None
            if not isinstance(sanitized_content := sanitized.get("content"), str):
                return None
            if sanitized_content == scanned_content:
                continue
            if has_tool_arguments or original.get("tool_calls") or original.get("function_call"):
                return None
            if (content := cls._replace_single_text_part(original.get("content"), sanitized_content)) is None:
                return None
            merged[index] = {**original, "content": content}
        return merged

    @classmethod
    def _scanned_chat_message(
        cls, message: object, skip_system_messages: bool
    ) -> tuple[Mapping[str, object], str, bool] | None:
        if not is_str_keyed_dict(message):
            return None
        role: Final = str_param(message, "role")
        if role is None or (skip_system_messages and role.lower() == "system"):
            return None
        tool_arguments: Final = cls._extract_message_tool_argument_parts(message)
        text: Final = cls._normalize_message_content(message.get("content"))
        scanned: Final = " ".join((*((text,) if text else ()), *tool_arguments))
        return (message, scanned, bool(tool_arguments)) if scanned else None

    @staticmethod
    def _redaction_roles_match(original_role: object, sanitized_role: object) -> bool:
        """Accept Cisco's assistant label for a system message by position."""
        if original_role == sanitized_role:
            return True
        return (
            isinstance(original_role, str)
            and original_role.lower() == "system"
            and isinstance(sanitized_role, str)
            and sanitized_role.lower() == "assistant"
        )

    @classmethod
    def _replace_single_text_part(cls, original_content: object, sanitized_text: str) -> object | None:
        """Replace scanned text while retaining original structured content."""
        if isinstance(original_content, str):
            return sanitized_text
        parts: Final = as_object_list(original_content)
        if parts is None:
            return None
        text_indices: Final = [
            index
            for index, part in enumerate(parts)
            if is_str_keyed_dict(part)
            and part.get("type") in cls._TEXT_PART_TYPES
            and isinstance(part.get("text"), str)
        ]
        if len(text_indices) != 1:
            return None
        text_index: Final = text_indices[0]
        if any(index != text_index and cls._normalize_message_content([part]) for index, part in enumerate(parts)):
            return None
        original_part: Final = parts[text_index]
        if not is_str_keyed_dict(original_part):
            return None
        return [
            ({**original_part, "text": sanitized_text} if index == text_index else part)
            for index, part in enumerate(parts)
        ]

    @classmethod
    def _merge_redacted_responses_input(
        cls,
        original_input: object,
        sanitized_messages: Sequence[Mapping[str, object]],
        *,
        skip_system_messages: bool = False,
    ) -> object | None:
        """Merge sanitized text into Responses API input without dropping fields."""
        input_items: Final = as_object_list(original_input)
        if input_items is not None and any(is_str_keyed_dict(item) and "role" in item for item in input_items):
            return cls._merge_redacted_responses_items(input_items, sanitized_messages, skip_system_messages)
        if len(sanitized_messages) != 1 or sanitized_messages[0].get("role") != "user":
            return None
        text: Final = str_param(sanitized_messages[0], "content")
        return cls._replace_single_text_part(original_input, text) if text is not None else None

    @classmethod
    def _merge_redacted_responses_items(
        cls,
        input_items: Sequence[object],
        sanitized_messages: Sequence[Mapping[str, object]],
        skip_system_messages: bool,
    ) -> Sequence[object] | None:
        inspected: Final = (
            (index, item, cls._normalize_message_content([item]))
            for index, item in enumerate(input_items)
            if is_str_keyed_dict(item) and not (skip_system_messages and is_system_message(item))
        )
        eligible: Final = tuple((index, item, str_param(item, "role"), text) for index, item, text in inspected if text)
        if len(eligible) != len(sanitized_messages):
            return None
        merged: Final = list(input_items)
        for (index, item, role, scanned), sanitized in zip(eligible, sanitized_messages):
            if (role if role is not None else "user") != sanitized.get("role"):
                return None
            if (text := str_param(sanitized, "content")) is None:
                return None
            if text == scanned:
                continue
            if (
                rewritten := (
                    cls._replace_roleless_responses_input_text(item, scanned, text)
                    if role is None
                    else cls._replace_responses_message_text(item, text)
                )
            ) is None:
                return None
            merged[index] = rewritten
        return merged

    @classmethod
    def _replace_responses_message_text(cls, item: Mapping[str, object], text: str) -> Mapping[str, object] | None:
        is_tool_output: Final = item.get("type") == "function_call_output"
        if is_tool_output and cls._normalize_message_content(item.get("content")):
            return None
        if not is_tool_output and "output" in item:
            return None
        target_field: Final = "output" if is_tool_output else "content"
        rewritten: Final = cls._replace_single_text_part(item.get(target_field), text)
        return {**item, target_field: rewritten} if rewritten is not None else None

    @classmethod
    def _replace_roleless_responses_input_text(
        cls,
        item: Mapping[str, object],
        scanned_content: str,
        sanitized_text: str,
    ) -> Mapping[str, object] | None:
        """Rewrite a roleless Responses function item only when one field was scanned."""
        if cls._contains_input_json_part(item):
            return None
        candidates: Final = [
            key for key in ("arguments", "output") if isinstance(item.get(key), str) and item[key] == scanned_content
        ]
        if len(candidates) != 1:
            return None
        return {**item, candidates[0]: sanitized_text}

    @staticmethod
    def _rewrite_single_chat_user_message(request_data: Mapping[str, object], sanitized_text: str) -> bool:
        """Use text-only chat rewrites only when the inspected source is unambiguous."""
        messages: Final = as_object_list(request_data.get("messages"))
        if messages is None or len(messages) != 1:
            return False
        message: Final = messages[0]
        if not is_str_keyed_dict(message) or message.get("role") != "user":
            return False
        if not isinstance(message.get("content"), str) or message.get("tool_calls") or message.get("function_call"):
            return False
        message["content"] = sanitized_text
        return True

    @classmethod
    def _redact_responses_instructions(
        cls,
        request_data: dict[str, object],
        sanitized_text: str | None,
        sanitized_messages: Sequence[Mapping[str, object]] | None,
        *,
        system_field: str = "instructions",
    ) -> bool:
        original_system: Final = request_data.get(system_field)
        original_text: Final = cls._normalize_message_content(original_system)
        instruction_text: Final = cls._instruction_text_from_messages(
            sanitized_messages or (), allow_assistant_first=bool(original_text)
        )
        if instruction_text and original_text == instruction_text:
            return True
        text: Final = instruction_text or (
            sanitized_text if not any(key in request_data for key in ("input", "messages", "prompt")) else None
        )
        if not text:
            return False
        rewritten: Final = cls._replace_single_text_part(original_system, text)
        if rewritten is None:
            return False
        request_data[system_field] = rewritten  # rebind-ok: the pre-call hook forwards this request object
        return True

    @classmethod
    def _instruction_text_from_messages(
        cls, messages: Sequence[Mapping[str, object]], *, allow_assistant_first: bool = False
    ) -> str | None:
        for index, message in enumerate(messages):
            if cls._matches_instruction_message(message, allow_assistant=allow_assistant_first and index == 0) and (
                text := cls._normalize_message_content(message.get("content"))
            ):
                return text
        return None

    @classmethod
    def _drop_first_instruction_message(
        cls, messages: Sequence[Mapping[str, object]] | None, *, allow_assistant_first: bool = False
    ) -> Sequence[Mapping[str, object]] | None:
        if messages is None:
            return None
        for index, message in enumerate(messages):
            if cls._matches_instruction_message(message, allow_assistant=allow_assistant_first and index == 0):
                return (*messages[:index], *messages[index + 1 :])
        return messages

    @staticmethod
    def _matches_instruction_message(message: Mapping[str, object], *, allow_assistant: bool) -> bool:
        role: Final = str_param(message, "role") if is_str_keyed_dict(message) else None
        return role is not None and role.lower() in (("system", "assistant") if allow_assistant else ("system",))

    @classmethod
    def _has_explicit_instruction_messages(cls, request_data: Mapping[str, object]) -> bool:
        return any(
            is_str_keyed_dict(item) and cls._is_instruction_role(item.get("role"))
            for item in chain(
                as_object_list(request_data.get("messages")) or (), as_object_list(request_data.get("input")) or ()
            )
        )

    @staticmethod
    def _instructions_first_order(messages: Sequence[Mapping[str, str]]) -> tuple[int, ...]:
        """AI Defense reads a conversation ending in a system message as a model response and skips prompt rules."""
        return tuple(
            sorted(
                range(len(messages)),
                key=lambda index: not CiscoAIDefenseGuardrail._is_instruction_role(messages[index].get("role")),
            )
        )

    @staticmethod
    def _reply_positions(message_order: tuple[int, ...], reply_length: int) -> tuple[int, ...]:
        if reply_length != len(message_order):
            return tuple(range(reply_length))
        return tuple(sorted(range(reply_length), key=message_order.__getitem__))

    @staticmethod
    def _is_instruction_role(role: object) -> bool:
        return isinstance(role, str) and role.lower() in {"system", "developer"}

    def _redact_chat_output(
        self,
        request_data: Mapping[str, object],
        response_obj: object,
        sanitized_text: str | None,
        sanitized_messages: list[dict[str, object]] | None,
        *,
        call_type: str | None = None,
    ) -> bool:
        """Rewrite chat response (``ModelResponse`` or ``ResponsesAPIResponse``)."""
        if response_obj is None:
            return False
        history_assistant_count: Final = sum(
            message["role"].lower() == "assistant"
            for message in self._extract_inspect_messages_from_request(request_data, call_type=call_type)
        )

        if isinstance(response_obj, TextCompletionResponse):
            return self._redact_text_completion_choices(
                getattr(response_obj, "choices", None) or [],
                sanitized_text,
                sanitized_messages,
                history_assistant_count,
            )

        choices: Final = as_object_list(getattr(response_obj, "choices", None))
        if choices is not None:
            return self._redact_model_response_choices(
                choices, sanitized_text, sanitized_messages, history_assistant_count
            )

        output_items: Final = as_object_list(getattr(response_obj, "output", None))
        if output_items is not None:
            return self._redact_responses_api_output(
                output_items,
                sanitized_text,
                sanitized_messages,
                history_assistant_count,
                len(self._extract_response_messages(response_obj)),
            )

        return False

    @classmethod
    def _redact_model_response_choices(
        cls,
        choices: Sequence[object],
        sanitized_text: str | None,
        sanitized_messages: Sequence[Mapping[str, object]] | None,
        history_assistant_count: int = 0,
    ) -> bool:
        """Redact assistant text only when the rewrite maps to every scanned field."""
        messages: Final = tuple(choice.message for choice in choices if isinstance(choice, Choices))
        if any(not cls._chat_response_has_redaction_target(message) for message in messages):
            return False
        scannable_messages: Final = tuple(message for message in messages if cls._scannable_chat_response(message))
        mapped_messages: Final = cls._map_sanitized_output_messages(
            sanitized_messages or (), history_assistant_count, len(scannable_messages)
        )
        if mapped_messages:
            return all(
                cls._tool_calls_unchanged(message, replacement)
                and cls._replace_chat_response_content(
                    message, cls._normalize_message_content(replacement.get("content")) or "[REDACTED]"
                )
                for message, replacement in zip(scannable_messages, mapped_messages)
            )
        if len(scannable_messages) != 1 or any(cls._message_has_tool_call(message) for message in messages):
            return False
        message: Final = scannable_messages[0]
        return bool(message.content) and cls._replace_chat_response_content(message, sanitized_text or "[REDACTED]")

    @classmethod
    def _chat_response_has_redaction_target(cls, message: object) -> bool:
        if cls._extract_message_reasoning_parts(message):
            return False
        content: Final = cls._field(message, "content")
        if isinstance(content, str) or not cls._normalize_message_content(content):
            return True
        return cls._replace_single_text_part(content, "[REDACTED]") is not None

    @classmethod
    def _tool_calls_unchanged(cls, original_message: object, sanitized_message: Mapping[str, object]) -> bool:
        """Allow text redaction only when AI Defense did not alter tool calls."""
        original_value: Final = cls._field(original_message, "tool_calls")
        sanitized_value: Final = sanitized_message.get("tool_calls")
        if sanitized_value is None:
            # The inspection payload flattens tool arguments into content and
            # does not include a tool_calls field. Missing sanitized calls do
            # not prove that the original arguments are unchanged.
            return not cls._message_has_tool_call(original_message)
        original_calls: Final[Sequence[object]] = (
            original_value
            if isinstance(original_value, Sequence) and not isinstance(original_value, (str, bytes))
            else ()
        )
        sanitized_calls: Final = as_object_list(sanitized_value)
        if sanitized_calls is None or len(original_calls) != len(sanitized_calls):
            return False
        return all(
            cls._tool_call_matches(original, sanitized) for original, sanitized in zip(original_calls, sanitized_calls)
        )

    @classmethod
    def _tool_call_matches(cls, original: object, sanitized: object) -> bool:
        original_function: Final = cls._field(original, "function")
        sanitized_function: Final = cls._field(sanitized, "function")
        if cls._field(original_function, "name") != cls._field(sanitized_function, "name"):
            return False
        original_arguments: Final = cls._field(original_function, "arguments")
        sanitized_arguments: Final = cls._field(sanitized_function, "arguments")
        if original_arguments == sanitized_arguments:
            return True
        if not isinstance(original_arguments, str) or not isinstance(sanitized_arguments, str):
            return False
        try:
            if json.loads(original_arguments) == json.loads(sanitized_arguments):
                return True
        except (json.JSONDecodeError, TypeError):
            return False
        return False

    @classmethod
    def _replace_chat_response_content(cls, message: object, replacement_text: str) -> bool:
        """Replace one scanned response text field while preserving its shape."""
        updated_content: Final = cls._replace_single_text_part(cls._field(message, "content"), replacement_text)
        if updated_content is None:
            return False
        if is_str_keyed_dict(message):
            message["content"] = updated_content  # rebind-ok: this response is returned in place by the hook
            return True
        try:
            setattr(message, "content", updated_content)
        except (AttributeError, TypeError, ValueError):
            return False
        return True

    @classmethod
    def _message_has_tool_call(cls, message: object) -> bool:
        """Detect tool invocations even when their arguments are empty."""
        tool_calls: Final = cls._field(message, "tool_calls")
        if isinstance(tool_calls, Sequence) and not isinstance(tool_calls, (str, bytes)) and tool_calls:
            return True
        function_call: Final = cls._field(message, "function_call")
        if function_call is not None:
            return True
        return bool(anthropic_server_tool_call_params(message))

    @classmethod
    def _scannable_chat_response(cls, message: object) -> bool:
        return bool(
            cls._normalize_message_content(cls._field(message, "content"))
            or cls._extract_message_tool_argument_parts(message)
        )

    @classmethod
    def _map_sanitized_output_messages(
        cls,
        sanitized_messages: Sequence[Mapping[str, object]],
        history_assistant_count: int,
        response_message_count: int,
    ) -> tuple[Mapping[str, object], ...]:
        """Map output rewrites only when the scanned assistant-turn count is exact."""
        if response_message_count <= 0:
            return ()
        assistant_messages: Final = tuple(
            message for message in sanitized_messages if (str_param(message, "role") or "").lower() == "assistant"
        )
        if len(assistant_messages) != history_assistant_count + response_message_count:
            return ()
        return assistant_messages[-response_message_count:]

    @staticmethod
    def _redact_text_completion_choices(
        choices: Sequence[TextChoices],
        sanitized_text: str | None,
        sanitized_messages: list[dict[str, object]] | None,
        history_assistant_count: int = 0,
    ) -> bool:
        """Rewrite ``/v1/completions`` text choices after Cisco redaction."""
        replacement: Final = CiscoAIDefenseGuardrail._replacement_output_text(
            sanitized_text, sanitized_messages, history_assistant_count, 1
        )
        targets: Final = tuple(choice for choice in choices if choice.text)
        for choice in targets:
            choice.text = replacement
        return bool(targets)

    @classmethod
    def _redact_message_reasoning_fields(cls, message: object, replacement_text: str) -> bool:
        """Remove preserved reasoning fields and expose the sanitized text."""
        if not cls._extract_message_reasoning_parts(message):
            return False
        setattr(message, "content", replacement_text)
        for key in ("reasoning_content", "thinking_blocks", "reasoning_items"):
            if not hasattr(message, key):
                continue
            try:
                delattr(message, key)
            except (AttributeError, TypeError, ValueError):
                try:
                    setattr(message, key, None)
                except (AttributeError, TypeError, ValueError):
                    pass
        return True

    def _redact_responses_api_output(
        self,
        output_items: Sequence[object],
        sanitized_text: str | None,
        sanitized_messages: list[dict[str, object]] | None,
        history_assistant_count: int = 0,
        response_message_count: int = 1,
    ) -> bool:
        if any(self._responses_item_has_reasoning_text(item) for item in output_items):
            # Reasoning and visible text share one AI Defense inspection
            # string. Do not apply a joined rewrite to only one field.
            return False
        text_target: Final = self._single_response_output_text_target(output_items)
        if text_target is None:
            return False
        replacement_text: Final = self._replacement_output_text(
            sanitized_text, sanitized_messages, history_assistant_count, response_message_count
        )
        target, field_name = text_target
        if is_str_keyed_dict(target):
            target[field_name] = replacement_text
            return True
        try:
            setattr(target, field_name, replacement_text)
        except (AttributeError, TypeError, ValueError):
            return False
        return True

    @classmethod
    def _replacement_output_text(
        cls,
        sanitized_text: str | None,
        sanitized_messages: Sequence[Mapping[str, object]] | None,
        history_assistant_count: int,
        response_message_count: int,
    ) -> str:
        if sanitized_text:
            return sanitized_text
        messages: Final = cls._map_sanitized_output_messages(
            sanitized_messages or (), history_assistant_count, response_message_count
        )
        content: Final = cls._normalize_message_content(messages[-1].get("content")) if messages else ""
        return content or "[REDACTED]"

    @classmethod
    def _responses_item_has_reasoning_text(cls, item: object) -> bool:
        """Return whether a Responses API item contains scannable reasoning text."""
        if cls._field(item, "type") == "reasoning":
            return bool(cls._responses_reasoning_text_parts(item))
        return any(
            bool(cls._nonempty_text(part))
            for part in iter_items(cls._field(item, "content") or ())
            if cls._field(part, "type") == "reasoning"
        )

    def _single_response_output_text_target(self, output_items: Sequence[object]) -> tuple[object, str] | None:
        """Return the only user-visible text field that contributed to a scan.

        Refuse to copy a joined sanitized value into multiple visible text
        fields or into structured tool arguments.
        """
        target: tuple[object, str] | None = None  # rebind-ok: track the one eligible response field
        for item in output_items:
            item_type = self._field(item, "type")
            if item_type == "reasoning":
                if self._responses_item_has_reasoning_text(item):
                    return None
                continue
            for part in self._field_list(item, "content"):
                if not self._nonempty_text(part):
                    continue
                if self._field(part, "type") not in {"text", "output_text"} or target is not None:
                    return None
                target = (part, "text")
            arguments = self._field(item, "arguments")
            if isinstance(arguments, str) and arguments:
                return None
            if hosted_web_tool_arguments(item):
                return None
            direct_text = self._field(item, "text")
            if isinstance(direct_text, str) and direct_text:
                if item_type not in {"text", "output_text"}:
                    return None
                if target is not None:
                    return None
                target = (item, "text")
        return target

    @classmethod
    def _rewrite_responses_input_text(
        cls, original_input: object, sanitized_text: str, *, skip_system_messages: bool = False
    ) -> object | None:
        """Apply a text-only mask when the inspected Responses input has one text source."""
        if isinstance(original_input, str):
            return sanitized_text
        input_items: Final = as_object_list(original_input)
        if input_items is None:
            return None

        eligible_items: Final = [
            (index, item)
            for index, item in enumerate(input_items)
            if not (skip_system_messages and is_system_message(item))
        ]
        if len(eligible_items) != 1:
            return None
        index, item = eligible_items[0]
        if not is_str_keyed_dict(item) or cls._contains_input_json_part(item):
            return None
        has_messages: Final = any(is_str_keyed_dict(i) and "role" in i for i in input_items)
        if not has_messages:
            return [{**item, "text": sanitized_text}] if item.get("type") in cls._TEXT_PART_TYPES else None
        if item.get("role") != "user":
            return None
        content: Final = item.get("content")
        content_parts: Final = as_object_list(content)
        if content_parts is not None and len(content_parts) != 1:
            return None
        rewritten_content: Final = cls._replace_single_text_part(content, sanitized_text)
        if rewritten_content is None:
            return None
        rewritten_input: Final = list(input_items)
        rewritten_input[index] = {**item, "content": rewritten_content}
        return rewritten_input

    @staticmethod
    def _contains_input_json_part(value: object) -> bool:
        """Detect structured JSON parts that a text-only rewrite cannot safely replace."""
        if isinstance(value, dict):
            if value.get("type") == "input_json":
                return True
            return any(
                CiscoAIDefenseGuardrail._contains_input_json_part(value.get(key))
                for key in ("content", "input")
                if key in value
            )
        if isinstance(value, list):
            return any(CiscoAIDefenseGuardrail._contains_input_json_part(item) for item in value)
        return False

    @staticmethod
    def _extract_masked_entity_count(
        rules: object,
    ) -> dict[str, int] | None:
        """Count entity-type detections per Cisco rule for the logging payload."""
        if not rules:
            return None
        counts: Final[dict[str, int]] = {}
        for rule in iter_items(rules):
            if not is_str_keyed_dict(rule):
                continue
            for entity_type in iter_items(rule.get("entity_types") or ()):
                if not isinstance(entity_type, str):
                    continue
                counts[entity_type] = counts.get(entity_type, 0) + 1
        return counts or None

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------

    def _handle_api_error(
        self,
        error: Exception,
        *,
        request_data: dict[str, object] | None = None,
        start_time: datetime | None = None,
        surface: str = "chat",
        direction: str = "input",
        end_time: datetime | None = None,
    ) -> dict[str, object]:
        verbose_proxy_logger.error(
            "Cisco AI Defense guardrail (%s): API communication failed: %s",
            surface,
            error,
        )

        if request_data is not None and start_time is not None:
            finished_at: Final = end_time or datetime.now()
            duration: Final = (finished_at - start_time).total_seconds()
            if surface == "mcp":
                evt = GuardrailEventHooks.during_mcp_call if direction == "output" else GuardrailEventHooks.pre_mcp_call
            else:
                evt = GuardrailEventHooks.post_call if direction == "output" else GuardrailEventHooks.pre_call
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_provider=self._PROVIDER_NAME,
                guardrail_json_response={
                    "error": str(error),
                    "error_type": type(error).__name__,
                    "surface": surface,
                },
                request_data=request_data,
                guardrail_status="guardrail_failed_to_respond",
                start_time=start_time.timestamp(),
                end_time=finished_at.timestamp(),
                duration=duration,
                event_type=evt,
            )

        if self.fallback_on_error == "allow":
            verbose_proxy_logger.warning(
                "Cisco AI Defense guardrail: API unavailable, proceeding without scanning (fallback_on_error='allow')"
            )
            return {
                "is_safe": True,
                "classifications": [],
                "_unscanned": True,
            }

        # Do not relay upstream status codes or response bodies to API callers.
        # The detailed exception has already been recorded in LiteLLM logs.
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Cisco AI Defense guardrail unavailable",
                "message": (
                    "Cisco AI Defense scanning service is temporarily unavailable and fallback_on_error='block'"
                ),
                "error_type": type(error).__name__,
            },
        )

    # ------------------------------------------------------------------
    # Message extraction helpers
    # ------------------------------------------------------------------

    # Content-part ``type`` values that should be flattened to text by
    # ``_normalize_message_content``. Covers both Chat Completions
    # (``text``) and the Responses API (``input_text`` for caller-side
    # parts, ``output_text`` for assistant turns, ``summary_text`` /
    # ``reasoning_text`` for reasoning summaries that may appear in
    # conversation history).
    _TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text", "summary_text", "reasoning_text"})

    def _extract_inspect_messages_from_request(
        self,
        data: Mapping[str, object],
        *,
        call_type: str | None = None,
    ) -> list[dict[str, str]]:
        """Build inspection messages, honoring LiteLLM's shared system-skip setting."""
        messages: Final[list[dict[str, str]]] = []
        skip_system_message: Final = effective_skip_system_message_for_guardrail(self)
        is_anthropic_messages: Final = self._is_anthropic_messages_request(call_type)

        if is_anthropic_messages:
            system_text: Final = self._normalize_message_content(data.get("system"))
            if system_text and not skip_system_message:
                messages.append({"role": "system", "content": system_text})

        if not is_anthropic_messages:
            instructions_text: Final = self._normalize_message_content(data.get("instructions"))
            if instructions_text and not skip_system_message:
                messages.append({"role": "system", "content": instructions_text})

        raw_messages: Final = iter_items(data.get("messages") or ())
        for message in raw_messages:
            if not is_str_keyed_dict(message):
                continue
            if not isinstance(role := message.get("role"), str) or not role:
                continue
            if skip_system_message and not is_anthropic_messages and role.lower() == "system":
                continue
            parts: list[str] = []
            text = self._normalize_message_content(message.get("content"))
            if text:
                parts.append(text)
            parts.extend(CiscoAIDefenseGuardrail._extract_message_tool_argument_parts(message))
            if parts:
                messages.append({"role": role, "content": " ".join(parts)})

        if "input" in data:
            # Responses API ``input`` can be: a plain string, a list of
            # message-shaped dicts (with role + nested content array), or
            # a flat list of content-part dicts. Flatten properly so the
            # scan sees every text segment, not just the top-level ones.
            messages.extend(
                map(dict, self._flatten_responses_input(data.get("input"), skip_system_messages=skip_system_message))
            )

        if not messages and data.get("prompt") is not None:
            prompt_text: Final = self._normalize_message_content(data.get("prompt"))
            if prompt_text:
                messages.append({"role": "user", "content": prompt_text})

        return messages

    @staticmethod
    def _is_anthropic_messages_request(call_type: str | None) -> bool:
        return call_type == "anthropic_messages"

    @staticmethod
    def _call_type_from_request_route(request_route: str | None) -> str | None:
        """Resolve the endpoint format from LiteLLM's trusted request route."""
        if not request_route:
            return None
        call_types: Final = get_call_types_for_route(request_route)
        return call_types[0].value if call_types else None

    @staticmethod
    def _flatten_responses_input(
        input_value: object, *, skip_system_messages: bool = False
    ) -> Sequence[Mapping[str, str]]:
        """Flatten the OpenAI Responses API ``input`` into chat-message form.

        Recognized shapes:

        1. Plain string -> one user message.
        2. List of message-shaped dicts
           ``{"role": "...", "content": [<content parts>]}`` -> one
           message per item, with the role preserved.
        3. Flat list of content-part dicts
           ``{"type": "input_text", "text": "..."}`` -> single user
           message containing the concatenated text.

        """
        if input_value is None:
            return []
        if isinstance(input_value, str):
            return [{"role": "user", "content": input_value}]
        input_items: Final = as_object_list(input_value)
        if input_items is None:
            text = str(input_value)
            return [{"role": "user", "content": text}] if text else []

        if any(is_str_keyed_dict(item) and "role" in item for item in input_items):
            result: Final[list[dict[str, str]]] = []
            for item in input_items:
                if not is_str_keyed_dict(item) or (skip_system_messages and is_system_message(item)):
                    continue
                if item_text := CiscoAIDefenseGuardrail._normalize_message_content([item]):
                    result.append({"role": str_param(item, "role") or "user", "content": item_text})
            return result

        text = CiscoAIDefenseGuardrail._normalize_message_content(input_value)
        return [{"role": "user", "content": text}] if text else []

    @staticmethod
    def _normalize_message_content(content: object) -> str:
        """Coerce OpenAI multi-modal content into a plain text string.

        Supports:

        * Plain string.
        * List of content-part dicts where ``type`` is one of
          ``text`` (Chat Completions), ``input_text`` / ``output_text`` /
          ``summary_text`` (Responses API).
        * List of message-shaped dicts with a nested ``content`` list —
          recurses into the nested content so a Responses API ``input``
          item like ``{"role":"user","content":[{"type":"input_text",...}]}``
          gets flattened correctly.
        """
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: Final[list[str]] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                part_type = part.get("type")
                if part_type in CiscoAIDefenseGuardrail._TEXT_PART_TYPES and part.get("text"):
                    parts.append(str(part["text"]))
                    continue
                if part_type == "input_json" and "data" in part:
                    parts.append(json.dumps(part["data"], ensure_ascii=False))
                    continue
                nested = part.get("content")
                if nested is not None:
                    nested_text = CiscoAIDefenseGuardrail._normalize_message_content(nested)
                    if nested_text:
                        parts.append(nested_text)
                for key in ("arguments", "output"):
                    value = part.get(key)
                    if value:
                        parts.append(CiscoAIDefenseGuardrail._normalize_message_content(value))
            return " ".join(parts)
        return str(content)

    @classmethod
    def _extract_response_messages(cls, response: object) -> list[dict[str, str]]:
        """Extract visible text, reasoning, and tool arguments from model responses."""
        if isinstance(response, ModelResponse):
            return [
                {"role": "assistant", "content": text}
                for choice in response.choices
                if isinstance(choice, Choices) and (text := cls._chat_choice_inspection_text(choice))
            ]
        if isinstance(response, TextCompletionResponse):
            joined_text: Final = " ".join(filter(None, map(cls._nonempty_text, response.choices)))
            return [{"role": "assistant", "content": joined_text}] if joined_text else []

        output: Final = as_object_list(getattr(response, "output", None))
        joined: Final = " ".join(chain.from_iterable(map(cls._responses_inspection_parts, output or ())))
        return [{"role": "assistant", "content": joined}] if joined else []

    @classmethod
    def _chat_choice_inspection_text(cls, choice: Choices) -> str:
        content: Final = cls._normalize_message_content(cls._field(choice.message, "content"))
        return " ".join(
            filter(
                None,
                (
                    content,
                    *cls._extract_message_reasoning_parts(choice.message),
                    *cls._extract_message_tool_argument_parts(choice.message),
                ),
            )
        )

    @classmethod
    def _nonempty_text(cls, item: object) -> str:
        text: Final = cls._field(item, "text")
        return text if isinstance(text, str) else ""

    @classmethod
    def _responses_inspection_parts(cls, item: object) -> tuple[str, ...]:
        if cls._field(item, "type") == "reasoning":
            return cls._responses_reasoning_text_parts(item)
        content: Final = iter_items(cls._field(item, "content") or ())
        arguments: Final = cls._field(item, "arguments")
        return tuple(
            filter(
                None,
                (
                    *map(cls._nonempty_text, content),
                    arguments if isinstance(arguments, str) else "",
                    cls._nonempty_text(item),
                    hosted_web_tool_arguments(item),
                ),
            )
        )

    @classmethod
    def _responses_reasoning_text_parts(cls, item: object) -> tuple[str, ...]:
        summary: Final = iter_items(cls._field(item, "summary") or ())
        content: Final = (
            part
            for part in iter_items(cls._field(item, "content") or ())
            if cls._field(part, "type") in {"reasoning_text", "text"}
        )
        return tuple(filter(None, map(cls._nonempty_text, chain(summary, content))))

    @classmethod
    def _extract_message_reasoning_parts(cls, message: object) -> list[str]:
        """Extract inspectable reasoning fields from a message/delta object."""
        parts: Final[list[str]] = []
        reasoning_content: Final = cls._field(message, "reasoning_content")
        if isinstance(reasoning_content, str) and reasoning_content:
            parts.append(reasoning_content)
        for block in cls._field_list(message, "thinking_blocks"):
            # Do not forward redacted_thinking.data; it is opaque provider
            # metadata rather than scannable plaintext.
            for key in ("thinking", "reasoning", "text"):
                value = cls._field(block, key)
                if isinstance(value, str) and value:
                    parts.append(value)
        for item in cls._field_list(message, "reasoning_items"):
            for block in cls._field_list(item, "summary"):
                text = cls._field(block, "text")
                if isinstance(text, str) and text:
                    parts.append(text)
            for key in ("text", "reasoning", "reasoning_content"):
                value = cls._field(item, key)
                if isinstance(value, str) and value:
                    parts.append(value)
        return parts

    @staticmethod
    def _field(obj: object, key: str) -> object:
        if is_str_keyed_dict(obj):
            return obj.get(key)
        return getattr(obj, key, None)

    @staticmethod
    def _set_field(obj: object, key: str, value: object) -> None:
        if isinstance(obj, dict):
            obj[key] = value  # rebind-ok: a redaction must land on the reply it scanned
        else:
            setattr(obj, key, value)

    @classmethod
    def _field_list(cls, obj: object, key: str) -> list[object]:
        value: Final = cls._field(obj, key)
        return value if isinstance(value, list) else []

    @classmethod
    def _extract_message_tool_argument_parts(cls, message: object) -> list[str]:
        parts: Final[list[str]] = []
        for tool_call in tool_calls_with_server_tool_calls(message):
            args = cls._extract_tool_call_arguments(tool_call)
            if args:
                parts.append(args)
        function_call: Final = (
            message.get("function_call") if isinstance(message, dict) else getattr(message, "function_call", None)
        )
        if function_call is not None:
            args = cls._extract_function_call_arguments(function_call)
            if args:
                parts.append(args)
        return parts

    @staticmethod
    def _extract_tool_call_arguments(tool_call: object) -> str | None:
        """Pull ``function.arguments`` off a tool_calls entry (dict or model)."""
        if tool_call is None:
            return None
        function = tool_call.get("function") if isinstance(tool_call, dict) else getattr(tool_call, "function", None)
        return CiscoAIDefenseGuardrail._extract_function_call_arguments(function)

    @staticmethod
    def _extract_function_call_arguments(function_call: object) -> str | None:
        """Pull ``arguments`` off a function_call entry (dict or model)."""
        if function_call is None:
            return None
        args: Final = (
            function_call.get("arguments")
            if isinstance(function_call, dict)
            else getattr(function_call, "arguments", None)
        )
        if args is None:
            return None
        return str(args)

    # ------------------------------------------------------------------
    # Config model surface
    # ------------------------------------------------------------------

    @staticmethod
    def get_config_model() -> "type[CiscoAIDefenseGuardrailConfigModel]":
        from litellm.types.proxy.guardrails.guardrail_hooks.cisco_ai_defense import (
            CiscoAIDefenseGuardrailConfigModel,
        )

        return CiscoAIDefenseGuardrailConfigModel

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.logging_only,
            GuardrailEventHooks.pre_mcp_call,
            GuardrailEventHooks.during_mcp_call,
        ]
