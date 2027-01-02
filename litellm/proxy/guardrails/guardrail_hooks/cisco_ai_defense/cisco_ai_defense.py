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
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from itertools import chain, starmap
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

import httpx
from fastapi import HTTPException
from pydantic import TypeAdapter
from typing_extensions import TypedDict, Unpack

from litellm import DualCache
from litellm._logging import verbose_proxy_logger
from litellm._version import version as litellm_version
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict, object_items
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import iter_items
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field, parts_of
from litellm.llms.anthropic.common_utils import (
    anthropic_server_tool_call_params,
    tool_calls_with_server_tool_calls,
    with_server_tool_call_arguments,
    write_anthropic_server_tool_calls,
)
from litellm.llms.base_llm.guardrail_translation.utils import (
    hosted_web_tool_arguments,
    with_web_search_call_arguments,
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
    Delta,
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
    message_order: tuple[int, ...] = ()
    keep_stricter_verdict: bool = False
    trailing_assistant_as_prompt: bool = False


@dataclass(frozen=True, slots=True)
class _InspectEntry:
    """One message sent to AI Defense, with the request field and list index its text came from."""

    role: str
    content: str
    field: str
    index: int | None = None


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


class CiscoAIDefenseGuardrailMissingSecrets(Exception):
    """Raised when the Cisco AI Defense API key is missing."""


class CiscoAIDefenseGuardrailAPIError(Exception):
    """Raised when there is an error talking to the Cisco AI Defense API."""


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
            messages: Final = self._extract_inspect_messages_from_request(data)
            if not messages:
                verbose_proxy_logger.debug(
                    "Cisco AI Defense guardrail: no scannable messages in pre-call request, skipping"
                )
                return data
            await self._inspect_chat(
                messages=messages,
                request_data=data,
                user_api_key_dict=user_api_key_dict,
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
            messages: Final = self._extract_inspect_messages_from_request(data)
            if not messages:
                return data
            await self._inspect_chat(
                messages=messages,
                request_data=data,
                user_api_key_dict=user_api_key_dict,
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

        if response_messages:
            request_messages: Final = self._extract_inspect_messages_from_request(data)
            await self._inspect_chat(
                messages=request_messages + response_messages,
                request_data=data,
                user_api_key_dict=user_api_key_dict,
                direction="output",
                response_obj=response,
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
                "output",
                ModelResponse(choices=[Choices(message=message)]),
                keep_stricter_verdict=True,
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

        request_messages: Final = self._extract_inspect_messages_from_request(request_data)
        conversation: Final = request_messages + response_messages

        try:
            await self._inspect_chat(
                messages=conversation,
                request_data=request_data,
                user_api_key_dict=user_api_key_dict,
                direction="output",
                response_obj=assembled,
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
                "message": ("Cisco AI Defense streaming scan failed — response withheld."),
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
        for delta in deltas:
            text = getattr(delta, "content", None)
            if isinstance(text, str):
                original_text += text
            reasoning_text = " ".join(cls._extract_message_reasoning_parts(delta))
            if reasoning_text:
                original_text += reasoning_text
            for tc in getattr(delta, "tool_calls", None) or []:
                args = cls._extract_tool_call_arguments(tc)
                if args:
                    argument_text += args
            fc: object | None = getattr(delta, "function_call", None)
            if fc is not None:
                args = cls._extract_function_call_arguments(fc)
                if args:
                    argument_text += args
        return " ".join(part for part in (original_text, argument_text) if part)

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
    ) -> object:
        scan: Final = await self._send_chat_inspection(messages, request_data, user_api_key_dict, direction)
        scan_result: Final = self._apply_chat_scan(scan, request_data, direction, response_obj)
        prompt_turn: Final = self._relabeled_prompt_turn(request_data) if direction == "input" else None
        if prompt_turn is None:
            return scan_result
        prompt_scan: Final = await self._send_chat_inspection(prompt_turn, request_data, user_api_key_dict, direction)
        return self._apply_chat_scan(
            prompt_scan, request_data, direction, response_obj, trailing_assistant_as_prompt=True
        )

    async def _send_chat_inspection(
        self,
        messages: Sequence[Mapping[str, str]],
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
        direction: str,
        response_obj: object,
        keep_stricter_verdict: bool = False,
        trailing_assistant_as_prompt: bool = False,
    ) -> object:
        if isinstance(scan.outcome, HTTPException):
            raise scan.outcome
        if isinstance(scan.outcome, Exception):
            return self._handle_api_error(
                scan.outcome,
                request_data=request_data,
                start_time=scan.start_time,
                surface="chat",
                direction=direction,
                end_time=scan.end_time,
            )
        return self._finalize_inspection(
            inspect_response=scan.outcome,
            request_data=request_data,
            context=_ScanContext(
                surface="chat",
                direction=direction,
                message_order=scan.message_order,
                keep_stricter_verdict=keep_stricter_verdict,
                trailing_assistant_as_prompt=trailing_assistant_as_prompt,
            ),
            start_time=scan.start_time,
            response_obj=response_obj,
            end_time=scan.end_time,
        )

    def _build_chat_payload(
        self,
        messages: Sequence[Mapping[str, str]],
        request_data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
    ) -> dict[str, object]:
        return {
            "messages": messages,
            "metadata": self._build_metadata(request_data, user_api_key_dict),
            "config": self._build_config(),
        }

    @classmethod
    def _relabeled_prompt_turn(cls, request_data: Mapping[str, object]) -> tuple[Mapping[str, str], ...] | None:
        entries: Final = cls._inspect_entries(request_data)
        turn_start: Final = max(
            (index + 1 for index, entry in enumerate(entries) if cls._is_prompt_role(entry.role)),
            default=0,
        )
        scanned: Final = tuple(
            (entry, index >= turn_start and cls._is_assistant_role(entry.role))
            for index, entry in enumerate(entries)
            if entry.content
        )
        if not any(relabeled for _, relabeled in scanned):
            return None
        return tuple(
            {"role": "user" if relabeled else entry.role, "content": entry.content} for entry, relabeled in scanned
        )

    @classmethod
    def _is_prompt_role(cls, role: object) -> bool:
        return not (cls._is_assistant_role(role) or cls._is_instruction_role(role))

    @staticmethod
    def _is_assistant_role(role: object) -> bool:
        return isinstance(role, str) and role.lower() == "assistant"

    @classmethod
    def _redact_trailing_assistant_turn(
        cls, request_data: dict[str, object], sanitized_messages: Sequence[Mapping[str, object]] | None
    ) -> bool:
        sent: Final = tuple(entry for entry in cls._inspect_entries(request_data) if entry.content)
        if sanitized_messages is None or len(sent) != len(sanitized_messages):
            return False
        masked: Final = tuple(
            (entry, sanitized.get("content"))
            for entry, sanitized in zip(sent, sanitized_messages, strict=True)
            if sanitized.get("content") != entry.content
        )
        rewritten: Final = tuple(
            (field, cls._with_masked_field(request_data.get(field), field, masked))
            for field in frozenset(entry.field for entry, _ in masked)
        )
        if any(value is None for _, value in rewritten):
            return False
        request_data.update(rewritten)
        return True

    @classmethod
    def _with_masked_field(cls, value: object, field: str, masked: Sequence[tuple[_InspectEntry, object]]) -> object:
        masked_by_index: Final = MappingProxyType(
            {entry.index: (entry.content, text) for entry, text in masked if entry.field == field}
        )
        if None in masked_by_index:
            whole_text: Final = masked_by_index[None][1]
            return whole_text if isinstance(value, str) and isinstance(whole_text, str) else None
        rewritten: Final = tuple(
            cls._with_masked_text(item, *masked_by_index[index]) if index in masked_by_index else item
            for index, item in enumerate(object_items(value))
        )
        if any(item is None and index in masked_by_index for index, item in enumerate(rewritten)):
            return None
        return list(rewritten)

    @classmethod
    def _with_masked_text(cls, original: object, scanned_text: str, masked_text: object) -> Mapping[str, object] | None:
        if not is_str_keyed_dict(original) or not isinstance(masked_text, str):
            return None
        content: Final = original.get("content")
        if cls._normalize_message_content(content) != scanned_text:
            return None
        if isinstance(content, str):
            return {**original, "content": masked_text}
        parts: Final = object_items(content)
        only_part: Final = parts[0] if len(parts) == 1 else None
        if not is_str_keyed_dict(only_part) or only_part.get("type") not in cls._TEXT_PART_TYPES:
            return None
        return {**original, "content": [{**only_part, "text": masked_text}]}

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
                f"Cisco AI Defense {surface} API returned HTTP {status_code}: {body_snippet}"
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
            sanitized_messages=self._extract_sanitized_messages(verdict_dict),
            sanitized_mcp_arguments=self._extract_sanitized_mcp_arguments(verdict_dict),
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

        redacted: Final = action == _ACTION_REDACT and self._apply_redaction(
            request_data, response_obj, context, verdict
        )
        applied_action: Final = self._applied_action(action, redacted, context, request_data.get("input"))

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
                "Cisco AI Defense guardrail (%s): redact requested but no "
                "rewritable surface found — falling through to "
                "on_flagged_action=%s",
                context.surface,
                self.on_flagged_action,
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

    def _applied_action(
        self, action: str, redacted: bool, context: _ScanContext, request_input: object
    ) -> Literal["passed", "masked", "blocked", "flagged"]:
        if action == _ACTION_ALLOW:
            return "passed"
        if redacted:
            return "masked"
        if self.on_flagged_action == "block" or self._redacts_json_input(action, context, request_input):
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
        scan_suffix: Final = "_trailing_assistant" if context.trailing_assistant_as_prompt else ""
        prefix: Final = f"cisco_ai_defense_{context.surface}_{context.direction}{scan_suffix}"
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
    ) -> list[dict[str, object]] | None:
        """Pull a sanitized OpenAI-format messages array off the verdict.

        Cisco can return the rewrite under several keys; we accept any of
        the common variants and stop at the first non-empty match.
        """
        containers: Final = [inspect_response]
        for container_key in ("result", "data"):
            container = inspect_response.get(container_key)
            if isinstance(container, dict):
                containers.append(container)

        for container in containers:
            for key in (
                "sanitized_messages",
                "sanitizedMessages",
                "modified_messages",
                "modifiedMessages",
            ):
                value = container.get(key)
                if isinstance(value, list) and value:
                    return [m for m in value if isinstance(m, dict)]
            for key in (
                "sanitized_payload",
                "sanitizedPayload",
                "modified_payload",
                "modifiedPayload",
            ):
                payload = container.get(key)
                if isinstance(payload, dict):
                    messages = payload.get("messages")
                    if isinstance(messages, list) and messages:
                        return [m for m in messages if isinstance(m, dict)]
        return None

    def _apply_redaction(
        self,
        request_data: dict[str, object],
        response_obj: object,
        context: _ScanContext,
        verdict: _CiscoVerdict,
    ) -> bool:
        """Apply a Cisco-supplied rewrite to the request/response in place.

        Returns True when a rewrite was applied; False when there was no
        suitable surface to rewrite (caller then falls back to
        ``on_flagged_action``).
        """
        if context.surface == "mcp" and context.direction == "input":
            return self._redact_mcp_input(request_data, verdict.sanitized_text, verdict.sanitized_mcp_arguments)
        if context.surface == "mcp" and context.direction == "output":
            if response_obj is None:
                return False
            if verdict.sanitized_text:
                return self._set_mcp_tool_response_text(response_obj, verdict.sanitized_text)
            return False
        if context.surface == "chat" and context.direction == "input":
            sanitized_messages: Final = verdict.sanitized_messages
            in_request_order: Final = (
                None
                if sanitized_messages is None
                else [
                    sanitized_messages[position]
                    for position in self._reply_positions(context.message_order, len(sanitized_messages))
                ]
            )
            if context.trailing_assistant_as_prompt:
                return self._redact_trailing_assistant_turn(request_data, in_request_order)
            return self._redact_chat_input(request_data, verdict.sanitized_text, in_request_order)
        if context.surface == "chat" and context.direction == "output":
            return self._redact_chat_output(response_obj, verdict.sanitized_text, verdict.sanitized_messages)
        return False

    @staticmethod
    def _redact_mcp_input(
        request_data: dict,
        sanitized_text: str | None,
        sanitized_mcp_arguments: dict[str, object] | None,
    ) -> bool:
        """Rewrite MCP request arguments in all locations the proxy reads."""
        if sanitized_mcp_arguments is not None:
            request_data["mcp_arguments"] = sanitized_mcp_arguments
            request_data["modified_arguments"] = sanitized_mcp_arguments
            params: Final = request_data.get("params")
            if isinstance(params, dict):
                params["arguments"] = sanitized_mcp_arguments
            if isinstance(request_data.get("arguments"), dict):
                request_data["arguments"] = sanitized_mcp_arguments
            return True
        if sanitized_text:
            applied = False
            for args_path in (
                request_data.get("mcp_arguments"),
                request_data.get("arguments"),
                (request_data.get("params") or {}).get("arguments"),
            ):
                if not isinstance(args_path, dict):
                    continue
                string_keys = [key for key, value in args_path.items() if isinstance(value, str)]
                if len(string_keys) != 1:
                    continue
                args_path[string_keys[0]] = sanitized_text
                request_data["modified_arguments"] = args_path
                applied = True
            return applied
        return False

    def _redact_chat_input(
        self,
        request_data: dict[str, object],
        sanitized_text: str | None,
        sanitized_messages: list[dict[str, object]] | None,
    ) -> bool:
        """Rewrite chat request input (``messages`` or ``input``)."""
        uses_input: Final = "input" in request_data and "messages" not in request_data
        request_input: Final[object] = request_data.get("input")
        if self._carries_json_part(request_input):
            return False
        has_instructions: Final = request_data.get("instructions") is not None
        instructions_redacted = False
        if has_instructions:
            instructions_redacted = self._redact_responses_instructions(
                request_data, sanitized_text, sanitized_messages
            )
            sanitized_messages = self._non_instruction_messages(sanitized_messages)
            if not sanitized_messages:
                return instructions_redacted
        if sanitized_messages:
            if uses_input:
                rewritten: Final = self._sanitized_messages_to_responses_input(sanitized_messages)
                if rewritten is not None:
                    request_data["input"] = rewritten
                    return True
                return False
            request_data["messages"] = sanitized_messages
            return True
        if sanitized_text:
            if uses_input:
                rewritten_input: Final = self._rewrite_responses_input_text(request_input, sanitized_text)
                if rewritten_input is not None:
                    request_data["input"] = rewritten_input
                    return True
                return False
            redacted_arguments: Final = self._clear_chat_input_tool_arguments(request_data)
            messages: Final = request_data.get("messages")
            redacted_content = False
            if isinstance(messages, list) and messages:
                for message in reversed(messages):
                    if (
                        isinstance(message, dict)
                        and message.get("role") == "user"
                        and isinstance(message.get("content"), str)
                    ):
                        message["content"] = sanitized_text
                        redacted_content = True
                        break
            return redacted_content or redacted_arguments
        return False

    @classmethod
    def _redact_responses_instructions(
        cls,
        request_data: dict[str, object],
        sanitized_text: str | None,
        sanitized_messages: list[dict[str, object]] | None,
    ) -> bool:
        if sanitized_messages:
            instruction_text: Final = cls._instruction_text_from_messages(sanitized_messages)
            if instruction_text:
                request_data["instructions"] = instruction_text
                return True
        if sanitized_text and not any(key in request_data for key in ("input", "messages", "prompt")):
            request_data["instructions"] = sanitized_text
            return True
        return False

    @classmethod
    def _instruction_text_from_messages(cls, messages: list[dict[str, object]]) -> str | None:
        for message in messages:
            if not isinstance(message, dict):
                continue
            if cls._is_instruction_role(message.get("role")):
                text = cls._normalize_message_content(message.get("content"))
                if text:
                    return text
        return None

    @classmethod
    def _non_instruction_messages(cls, messages: list[dict[str, object]] | None) -> list[dict[str, object]] | None:
        if messages is None:
            return None
        return [
            message
            for message in messages
            if not (isinstance(message, dict) and cls._is_instruction_role(message.get("role")))
        ]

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

    @classmethod
    def _clear_chat_input_tool_arguments(cls, request_data: dict[str, object]) -> bool:
        messages: Final = request_data.get("messages")
        if not isinstance(messages, list):
            return False
        applied = False
        for message in messages:
            if not isinstance(message, dict):
                continue
            if cls._extract_message_tool_argument_parts(message):
                cls._clear_tool_call_arguments(message)
                applied = True
        return applied

    def _redact_chat_output(
        self,
        response_obj: object,
        sanitized_text: str | None,
        sanitized_messages: list[dict[str, object]] | None,
    ) -> bool:
        """Rewrite chat response (``ModelResponse`` or ``ResponsesAPIResponse``)."""
        if response_obj is None:
            return False

        if isinstance(response_obj, TextCompletionResponse):
            return self._redact_text_completion_choices(
                getattr(response_obj, "choices", None) or [],
                sanitized_text,
                sanitized_messages,
            )

        choices: Final = getattr(response_obj, "choices", None)
        if isinstance(choices, list):
            return self._redact_model_response_choices(choices, sanitized_text, sanitized_messages)

        output_items: Final = getattr(response_obj, "output", None)
        if isinstance(output_items, list):
            return self._redact_responses_api_output(output_items, sanitized_text, sanitized_messages)

        return False

    @staticmethod
    def _redact_model_response_choices(
        choices: list[object],
        sanitized_text: str | None,
        sanitized_messages: list[dict[str, object]] | None,
    ) -> bool:
        """Redact every returned choice, including tool-call/reasoning fields."""
        if sanitized_messages:
            applied = False
            msg_iter: Final = iter(sanitized_messages)
            for choice in choices:
                if not isinstance(choice, Choices):
                    continue
                replacement = next(msg_iter, None)
                replacement_text = sanitized_text or "[REDACTED]"
                if replacement is not None:
                    text = CiscoAIDefenseGuardrail._normalize_message_content(replacement.get("content"))
                    if text:
                        replacement_text = text
                        choice.message.content = text
                        applied = True
                else:
                    if getattr(choice.message, "content", None):
                        choice.message.content = replacement_text
                        applied = True
                if CiscoAIDefenseGuardrail._redact_message_reasoning_fields(choice.message, replacement_text):
                    applied = True
                CiscoAIDefenseGuardrail._clear_tool_call_arguments(choice.message)
            return applied
        if sanitized_text:
            applied = False
            for choice in choices:
                if not isinstance(choice, Choices):
                    continue
                msg = choice.message
                if getattr(msg, "content", None):
                    msg.content = sanitized_text
                    applied = True
                if CiscoAIDefenseGuardrail._redact_message_reasoning_fields(msg, sanitized_text):
                    applied = True
                CiscoAIDefenseGuardrail._clear_tool_call_arguments(msg)
            return applied
        return False

    @staticmethod
    def _redact_text_completion_choices(
        choices: Sequence[TextChoices],
        sanitized_text: str | None,
        sanitized_messages: list[dict[str, object]] | None,
    ) -> bool:
        """Rewrite ``/v1/completions`` text choices after Cisco redaction."""
        replacement = sanitized_text
        if not replacement and sanitized_messages:
            for message in sanitized_messages:
                if not isinstance(message, dict):
                    continue
                text = CiscoAIDefenseGuardrail._normalize_message_content(message.get("content"))
                if text:
                    replacement = text
                    break
        if not replacement:
            return False
        applied = False
        for choice in choices:
            if getattr(choice, "text", None):
                choice.text = replacement
                applied = True
        return applied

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

    @staticmethod
    def _clear_arguments_field(obj: object) -> None:
        """Set ``obj.arguments`` (or ``obj["arguments"]``) to ``"{}"``."""
        if obj is None:
            return
        if isinstance(obj, dict):
            obj["arguments"] = "{}"
            return
        try:
            setattr(obj, "arguments", "{}")
        except (AttributeError, TypeError, ValueError):
            pass

    @classmethod
    def _clear_tool_call_arguments(cls, message: object) -> None:
        """Clear tool-call / function-call arguments after Cisco redaction."""
        cls._clear_server_tool_call_arguments(message)
        tool_calls = message.get("tool_calls") if isinstance(message, dict) else getattr(message, "tool_calls", None)
        for tc in tool_calls or []:
            fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
            cls._clear_arguments_field(fn)
        function_call: Final = (
            message.get("function_call") if isinstance(message, dict) else getattr(message, "function_call", None)
        )
        cls._clear_arguments_field(function_call)

    @staticmethod
    def _clear_server_tool_call_arguments(message: object) -> None:
        cleared: Final = tuple(
            with_server_tool_call_arguments(server_tool_call, "{}")
            for server_tool_call in anthropic_server_tool_call_params(message)
        )
        match message:
            case Message() | Delta():
                write_anthropic_server_tool_calls(message, cleared)
            case dict() if cleared:
                message["provider_specific_fields"] = {  # rebind-ok: a redaction must land on the message it scanned
                    **(message.get("provider_specific_fields") or {}),
                    "server_tool_calls": list(cleared),
                }
            case _:
                pass

    def _redact_responses_api_output(
        self,
        output_items: list[object],
        sanitized_text: str | None,
        sanitized_messages: list[dict[str, object]] | None,
    ) -> bool:
        replacement_text: str | None = sanitized_text
        if not replacement_text and sanitized_messages:
            replacement_text = " ".join(
                self._normalize_message_content(m.get("content")) for m in sanitized_messages if isinstance(m, dict)
            ).strip()
        if not replacement_text:
            return False
        applied = False
        for index, item in enumerate(output_items):
            if hosted_web_tool_arguments(item):
                output_items[index] = with_web_search_call_arguments(item, "{}")  # rebind-ok: in-place redaction
                applied = True
            content = getattr(item, "content", None) or (item.get("content") if isinstance(item, dict) else None)
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") in self._TEXT_PART_TYPES:
                            part["text"] = replacement_text
                            applied = True
                    else:
                        ptype = getattr(part, "type", None)
                        if ptype in self._TEXT_PART_TYPES:
                            try:
                                setattr(part, "text", replacement_text)
                                applied = True
                            except (AttributeError, TypeError, ValueError):
                                continue
            args = item.get("arguments") if isinstance(item, dict) else getattr(item, "arguments", None)
            if isinstance(args, str) and args:
                self._clear_arguments_field(item)
                applied = True
        return applied

    @staticmethod
    def _sanitized_messages_to_responses_input(
        sanitized_messages: list[dict[str, object]],
    ) -> list[dict[str, object]] | None:
        """Convert chat-shape sanitized_messages to Responses API ``input``.

        Returns ``None`` if nothing usable could be converted, so the
        caller falls back to ``on_flagged_action``.
        """
        out: Final[list[dict[str, object]]] = []
        for m in sanitized_messages:
            if not isinstance(m, dict):
                continue
            role = m.get("role") or "user"
            content = m.get("content")
            if isinstance(content, str):
                ptype = "output_text" if role == "assistant" else "input_text"
                out.append({"role": role, "content": [{"type": ptype, "text": content}]})
            elif isinstance(content, list):
                out.append({"role": role, "content": content})
        return out or None

    @classmethod
    def _redacts_json_input(cls, action: str, context: _ScanContext, request_input: object) -> bool:
        return action == _ACTION_REDACT and context.direction == "input" and cls._carries_json_part(request_input)

    @staticmethod
    def _carries_json_part(request_input: object) -> bool:
        items: Final = parts_of(request_input)
        nested: Final = chain.from_iterable(parts_of(message_field(item, "content")) for item in items)
        return any(message_field(part, "type") == "input_json" for part in chain(items, nested))

    @staticmethod
    def _rewrite_responses_input_text(original_input: object, sanitized_text: str) -> object | None:
        """Apply ``sanitized_text`` to a Responses API ``input`` value.

        Handles plain string, list of message items (rewrites the last
        user item's first text part), and flat list of content parts.
        Returns ``None`` if no text part could be rewritten.
        """
        if isinstance(original_input, str):
            return sanitized_text
        if not isinstance(original_input, list):
            return None

        text_types: Final = CiscoAIDefenseGuardrail._TEXT_PART_TYPES
        has_messages: Final = any(isinstance(i, dict) and "role" in i for i in original_input)

        if has_messages:
            rewritten: Final = list(original_input)
            for idx in range(len(rewritten) - 1, -1, -1):
                item = rewritten[idx]
                if not (isinstance(item, dict) and item.get("role") == "user"):
                    continue
                content = item.get("content")
                if isinstance(content, str):
                    rewritten[idx] = {**item, "content": sanitized_text}
                    return rewritten
                if isinstance(content, list):
                    new_content = list(content)
                    for j, part in enumerate(new_content):
                        if isinstance(part, dict) and part.get("type") in text_types:
                            new_content[j] = {**part, "text": sanitized_text}
                            rewritten[idx] = {**item, "content": new_content}
                            return rewritten
            return None

        rewritten_parts: Final = list(original_input)
        for j, part in enumerate(rewritten_parts):
            if isinstance(part, dict) and part.get("type") in text_types:
                rewritten_parts[j] = {**part, "text": sanitized_text}
                return rewritten_parts
        return None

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

    @classmethod
    def _extract_inspect_messages_from_request(cls, data: Mapping[str, object]) -> list[dict[str, str]]:
        """Build {role, content} messages for the Cisco AI Defense chat API."""
        messages: Final = [
            {"role": entry.role, "content": entry.content} for entry in cls._inspect_entries(data) if entry.content
        ]
        if messages or data.get("prompt") is None:
            return messages
        prompt_text: Final = cls._normalize_message_content(data.get("prompt"))
        return [{"role": "user", "content": prompt_text}] if prompt_text else []

    @classmethod
    def _inspect_entries(cls, data: Mapping[str, object]) -> tuple[_InspectEntry, ...]:
        instructions_text: Final = cls._normalize_message_content(data.get("instructions"))
        chat_entries: Final = tuple(
            entry
            for entry in starmap(cls._chat_message_entry, enumerate(object_items(data.get("messages"))))
            if entry is not None
        )
        return (
            ((_InspectEntry("system", instructions_text, "instructions"),) if instructions_text else ())
            + chat_entries
            + (cls._responses_input_entries(data.get("input")) if "input" in data else ())
        )

    @classmethod
    def _chat_message_entry(cls, index: int, message: object) -> _InspectEntry | None:
        if not is_str_keyed_dict(message):
            return None
        role: Final = message.get("role")
        if not isinstance(role, str) or not role:
            return None
        text: Final = cls._normalize_message_content(message.get("content"))
        parts: Final = ((text,) if text else ()) + tuple(cls._extract_message_tool_argument_parts(message))
        return _InspectEntry(role, " ".join(parts), "messages", index)

    @classmethod
    def _responses_input_entries(cls, input_value: object) -> tuple[_InspectEntry, ...]:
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
            return ()
        if isinstance(input_value, str):
            return (_InspectEntry("user", input_value, "input"),)
        items: Final = object_items(input_value)
        if not isinstance(input_value, list):
            return (_InspectEntry("user", str(input_value), "input"),)
        if any(is_str_keyed_dict(item) and "role" in item for item in items):
            return tuple(
                cls._responses_item_entry(index, item) for index, item in enumerate(items) if is_str_keyed_dict(item)
            )
        return (_InspectEntry("user", cls._normalize_message_content(list(items)), "input"),)

    @classmethod
    def _responses_item_entry(cls, index: int, item: Mapping[str, object]) -> _InspectEntry:
        role: Final = item.get("role")
        return _InspectEntry(
            role if isinstance(role, str) and role else "user", cls._normalize_message_content([item]), "input", index
        )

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

    @staticmethod
    def _extract_response_messages(response: object) -> list[dict[str, str]]:
        """Extract scannable assistant text from a chat response.

        Handles both ``ModelResponse`` (Chat Completions) and
        ``ResponsesAPIResponse`` (``/v1/responses``). On both shapes
        tool-call / function-call argument strings and reasoning fields
        are included alongside the main text so a model can't bypass the
        scan by placing content there.
        """
        if isinstance(response, ModelResponse):
            result: Final[list[dict[str, str]]] = []
            for choice in getattr(response, "choices", None) or []:
                if not isinstance(choice, Choices):
                    continue
                parts: list[str] = []
                content = CiscoAIDefenseGuardrail._normalize_message_content(getattr(choice.message, "content", None))
                if content:
                    parts.append(content)
                parts.extend(CiscoAIDefenseGuardrail._extract_message_tool_argument_parts(choice.message))
                parts.extend(CiscoAIDefenseGuardrail._extract_message_reasoning_parts(choice.message))
                if parts:
                    result.append({"role": "assistant", "content": " ".join(parts)})
            return result

        if isinstance(response, TextCompletionResponse):
            text_parts: Final[list[str]] = []
            for choice in getattr(response, "choices", None) or []:
                text = getattr(choice, "text", None)
                if isinstance(text, str) and text:
                    text_parts.append(text)
            joined = " ".join(text_parts)
            return [{"role": "assistant", "content": joined}] if joined else []

        output_items: Final = getattr(response, "output", None)
        if not isinstance(output_items, list):
            return []
        typed_output_items: Final[Sequence[object]] = output_items
        output_parts: Final[list[str]] = []
        for item in typed_output_items:
            get = item.get if isinstance(item, dict) else (lambda k: getattr(item, k, None))
            for part in get("content") or []:
                pget = part.get if isinstance(part, dict) else (lambda k: getattr(part, k, None))
                for key in ("text", "reasoning", "thinking"):
                    value = pget(key)
                    if isinstance(value, str) and value:
                        output_parts.append(value)
            args = get("arguments")
            if isinstance(args, str) and args:
                output_parts.append(args)
            direct = get("text")
            if isinstance(direct, str) and direct:
                output_parts.append(direct)
            if hosted_arguments := hosted_web_tool_arguments(item):
                output_parts.append(hosted_arguments)
        joined = " ".join(output_parts)
        return [{"role": "assistant", "content": joined}] if joined else []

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
        if isinstance(obj, dict):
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
