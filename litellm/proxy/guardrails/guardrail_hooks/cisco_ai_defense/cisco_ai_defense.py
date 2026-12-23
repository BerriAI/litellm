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

import json
import os
import re
from bisect import bisect_left, bisect_right
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from functools import reduce
from itertools import accumulate, chain, count, repeat, takewhile
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

import httpx
from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict, Unpack

from litellm import DualCache
from litellm._logging import verbose_proxy_logger
from litellm._version import version as litellm_version
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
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

_MASK_TOKEN: Final = re.compile(r"\[[^\[\]\r\n]+\]")
_MASK_ALIGNMENT_STEPS: Final = 100_000


@dataclass(frozen=True, slots=True)
class _ScanContext:
    """The surface (``chat`` / ``mcp``) and direction (``input`` / ``output``) a scan targets."""

    surface: str
    direction: str
    request_in_flight: bool = False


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
    masked_messages: "tuple[_MaskedMessage, ...] | None" = None
    mask_spans: "tuple[_MaskSpan, ...]" = ()


@dataclass(frozen=True, slots=True)
class _RequestPath:
    field: str
    keys: tuple[str | int, ...] = ()

    def child(self, key: str | int) -> "_RequestPath":
        return _RequestPath(self.field, (*self.keys, key))


@dataclass(frozen=True, slots=True)
class _TextSlot:
    """One piece of request text sent for inspection, and where it lives when it can be rewritten."""

    text: str
    location: _RequestPath | None


@dataclass(frozen=True, slots=True)
class _InspectedMessage:
    role: str
    slots: tuple[_TextSlot, ...]

    @property
    def content(self) -> str:
        return " ".join(slot.text for slot in self.slots)


@dataclass(frozen=True, slots=True)
class _MaskedMessage:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class _MaskSpan:
    message_index: int
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class _MaskRegion:
    start: int
    end: int
    token: str


@dataclass(frozen=True, slots=True)
class _SlotEdit:
    location: _RequestPath
    text: str


@dataclass(frozen=True, slots=True)
class _MaskSearch:
    """One run of the offset search behind ``CiscoAIDefenseGuardrail._align_masks``."""

    sent: str
    masked: str
    starts: frozenset[int]
    ends: frozenset[int]
    tokens: tuple[re.Match[str], ...]
    bracketed: Mapping[int, str]
    places: tuple[int, ...]
    last_start: int
    shared_tail: int
    openings: dict[int, tuple[int, int, int]]
    followed: dict[tuple[int, bool], tuple[int, ...]]
    steps: Iterator[int]

    def ends_followed(self, length: int, by_bracket: bool) -> tuple[int, ...]:
        key: Final = (length, by_bracket)
        if key not in self.followed:
            targets: Final = self.bracketed if by_bracket else self.starts
            self.followed[key] = tuple(sorted(end for end in self.ends if end + length in targets))
        return self.followed[key]

    def room(self, token: int, position: int) -> bool:
        left: Final = len(self.places) - bisect_left(self.places, position)
        return left >= len(self.tokens) - token and next(self.steps) < _MASK_ALIGNMENT_STEPS

    def resume_points(self, index: int, length: int, by_bracket: bool) -> Iterator[int]:
        if index < 0:
            return iter((0,))
        points: Final = self.ends_followed(length, by_bracket)
        return map(points.__getitem__, range(bisect_right(points, self.openings[index][0]), len(points)))

    def record(self, token: int, opening: int, previous: int, resumed: int) -> None:
        if token not in self.openings or opening < self.openings[token][0]:
            self.openings[token] = (opening, previous, resumed)

    def walk(self, index: int, resumed: int, shift: int) -> None:
        for later in range(index + 2, len(self.tokens)):
            position = self.tokens[later].start() + shift
            literal = self.masked[self.tokens[later - 1].start() : self.tokens[later].start()]
            if position > self.last_start or not self.room(later, position):
                return
            if not self.sent.startswith(literal, position - len(literal)):
                return
            if position in self.starts:
                self.record(later, position, index, resumed)

    def advance(self, index: int, after: int) -> None:
        following: Final = self.tokens[index + 1]
        gap: Final = self.masked[after : following.start()]

        def reachable(point: int) -> bool:
            return self.room(index + 1, point + len(gap))

        adjacent: Final = next(
            (
                point
                for point in takewhile(reachable, self.resume_points(index, len(gap), False))
                if self.sent.startswith(gap, point) and point + len(gap) in self.starts
            ),
            None,
        )
        if adjacent is not None:
            self.record(index + 1, adjacent + len(gap), index, adjacent)
        bracket: Final = next(
            (
                point
                for point in takewhile(reachable, self.resume_points(index, len(gap), True))
                if self.bracketed.get(point + len(gap)) == following.group() and self.sent.startswith(gap, point)
            ),
            None,
        )
        if bracket is not None:
            self.walk(index, bracket, bracket + len(gap) - following.start())

    def trace(self, last: int, closing: int) -> tuple[_MaskRegion, ...]:
        links: Final = takewhile(
            lambda link: link[0] >= 0,
            accumulate(repeat(None), lambda link, _: self.openings[link[0]][1:], initial=(last, closing)),
        )
        return tuple(
            _MaskRegion(start=self.openings[index][0], end=end, token=self.tokens[index].group())
            for index, end in reversed(tuple(links))
        )

    def run(self) -> tuple[_MaskRegion, ...] | None:
        for index in range(-1, len(self.tokens)):
            if index >= 0 and index not in self.openings:
                continue
            after = 0 if index < 0 else self.tokens[index].end()
            floor = 0 if index < 0 else self.openings[index][0] + 1
            closing = len(self.sent) - len(self.masked) + after
            closes_here = closing >= floor and closing in self.ends and len(self.masked) - after <= self.shared_tail
            if index >= 0 and closes_here:
                return self.trace(index, closing)
            if index + 1 < len(self.tokens):
                self.advance(index, after)
        return None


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
                request_in_flight=True,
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
        if not response_messages:
            verbose_proxy_logger.debug(
                "Cisco AI Defense guardrail: no response content to scan, skipping post-call analysis"
            )
            return response

        request_messages: Final = self._extract_inspect_messages_from_request(data)
        conversation: Final = request_messages + response_messages

        await self._inspect_chat(
            messages=conversation,
            request_data=data,
            user_api_key_dict=user_api_key_dict,
            direction="output",
            response_obj=response,
        )

        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
        return response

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
        request_in_flight: bool = False,
    ) -> object:
        url: Final = f"{self.api_base}{self.inspect_path}"
        payload: Final = self._build_chat_payload(messages, request_data, user_api_key_dict)
        start_time: Final = datetime.now()
        try:
            inspect_response: Final = await self._post_inspection(url=url, payload=payload, surface="chat")
        except HTTPException:
            # Re-raise; _post_inspection only raises CiscoAIDefenseGuardrailAPIError,
            # but be defensive in case downstream evolves.
            raise
        except Exception as exc:
            return self._handle_api_error(
                exc,
                request_data=request_data,
                start_time=start_time,
                surface="chat",
                direction=direction,
            )

        return self._finalize_inspection(
            inspect_response=inspect_response,
            request_data=request_data,
            context=_ScanContext(surface="chat", direction=direction, request_in_flight=request_in_flight),
            start_time=start_time,
            response_obj=response_obj,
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
        sanitized_messages: Final = self._extract_sanitized_messages(verdict_dict)
        verdict = _CiscoVerdict(
            is_safe=verdict_dict.get("is_safe"),
            classifications=classifications,
            severity=verdict_dict.get("severity"),
            rules=verdict_dict.get("rules") or [],
            explanation=verdict_dict.get("explanation"),
            event_id=verdict_dict.get("event_id"),
            sanitized_text=self._extract_sanitized_text(verdict_dict),
            sanitized_messages=sanitized_messages,
            sanitized_mcp_arguments=self._extract_sanitized_mcp_arguments(verdict_dict),
            masked_messages=self._extract_masked_messages(verdict_dict)
            or (self._masked_messages(sanitized_messages) if sanitized_messages else None),
            mask_spans=self._extract_mask_spans(verdict_dict),
        )

        action_raw: Final = verdict_dict.get("action")
        if isinstance(action_raw, str) and action_raw.strip():
            action = self._normalize_action(action_raw)
        else:
            action = _ACTION_ALLOW
        verdict = replace(verdict, action=action)

        end_time: Final = datetime.now()
        duration: Final = (end_time - start_time).total_seconds()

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
                inspect_response, surface=context.surface, action=action
            ),
            request_data=request_data,
            guardrail_status=("guardrail_intervened" if action in (_ACTION_BLOCK, _ACTION_REDACT) else "success"),
            start_time=start_time.timestamp(),
            end_time=end_time.timestamp(),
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
                "Cisco AI Defense guardrail (%s): redact requested but the "
                "masked result cannot be written back onto the request, "
                "falling through to on_flagged_action=%s",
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
        prefix: Final = f"cisco_ai_defense_{context.surface}_{context.direction}"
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
    ) -> dict[str, object]:
        """Drop bulky / privacy-sensitive fields, recursing into nested dicts.

        MCP verdicts are commonly nested under ``result``, so a
        top-level-only strip would leave ``result.raw_request`` or
        ``result.sanitized_payload`` in the logging metadata.
        """
        if not is_str_keyed_dict(inspect_response):
            return {"surface": surface, **({"action": action} if action else {})}
        sanitized: Final = cls._strip_sensitive_keys(inspect_response)
        sanitized["surface"] = surface
        if action:
            sanitized["action"] = action
        return sanitized

    @classmethod
    def _strip_sensitive_keys(cls, d: Mapping[str, object]) -> dict[str, object]:
        """Recursively strip privacy-sensitive keys from a verdict dict."""
        out: Final[dict[str, object]] = {}
        for key, value in d.items():
            if key.startswith("_") or key in cls._REDACTED_LOG_KEYS:
                continue
            if isinstance(value, dict):
                out[key] = cls._strip_sensitive_keys(value)
            else:
                out[key] = value
        return out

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

    @classmethod
    def _extract_masked_messages(cls, verdict_dict: Mapping[str, object]) -> tuple[_MaskedMessage, ...] | None:
        """Decode ``redacted_content``, the JSON array of every inspected message with its masks applied."""
        redacted_content: Final = verdict_dict.get("redacted_content")
        if not isinstance(redacted_content, str):
            return None
        try:
            decoded: Final = _DECODED_JSON.validate_json(redacted_content)
        except ValidationError:
            return None
        return cls._masked_messages(decoded) if isinstance(decoded, list) else None

    @classmethod
    def _masked_messages(cls, items: Sequence[object]) -> tuple[_MaskedMessage, ...] | None:
        parsed: Final = tuple(filter(None, map(cls._masked_message, items)))
        return parsed if len(parsed) == len(items) else None

    @classmethod
    def _masked_message(cls, item: object) -> _MaskedMessage | None:
        if not is_str_keyed_dict(item):
            return None
        role: Final = item.get("role")
        content: Final = item.get("content")
        if not isinstance(role, str):
            return None
        return _MaskedMessage(
            role=role,
            content=content if isinstance(content, str) else cls._normalize_message_content(content),
        )

    @classmethod
    def _extract_mask_spans(cls, verdict_dict: Mapping[str, object]) -> tuple[_MaskSpan, ...]:
        """Read ``detected_spans`` and ``detected_pii`` as character offsets into each inspected message."""
        reported: Final = chain.from_iterable(
            parts_of(verdict_dict.get(field)) for field in ("detected_spans", "detected_pii")
        )
        return tuple(dict.fromkeys(filter(None, map(cls._mask_span, reported))))

    @classmethod
    def _mask_span(cls, item: object) -> _MaskSpan | None:
        if not is_str_keyed_dict(item) or cls._span_offset(item.get("content_part_index"), default=0) != 0:
            return None
        message_index: Final = cls._span_offset(item.get("message_index"))
        start: Final = cls._span_offset(item.get("start_index"))
        end: Final = cls._span_offset(item.get("end_index"))
        if message_index is None or start is None or end is None:
            return None
        return _MaskSpan(message_index=message_index, start=start, end=end) if end > start else None

    @staticmethod
    def _span_offset(value: object, default: int | None = None) -> int | None:
        if value is None:
            return default
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        if isinstance(value, str) and value.isascii() and value.isdigit():
            return int(value)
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
            return not context.request_in_flight and self._redact_chat_input(request_data, verdict)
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

    def _redact_chat_input(self, request_data: dict[str, object], verdict: _CiscoVerdict) -> bool:
        """Write each masked message back onto the request text it was built from.

        Roles, tool calls, tool call ids and every non-text field stay as sent. A
        reply that does not line up one to one with the inspected messages, that
        changes text outside the masks, or that masks text the request cannot
        carry back (tool call arguments), returns False so the caller falls back
        to ``on_flagged_action``.
        """
        if self._carries_json_part(request_data.get("input")):
            return False
        inspected: Final = self._inspected_messages(request_data)
        steps: Final = count()
        edits: Final = (
            self._mask_edits(inspected, verdict.masked_messages, verdict.mask_spans, steps)
            if verdict.masked_messages
            else self._sanitized_text_edits(inspected, verdict.sanitized_text, verdict.mask_spans, steps)
        )
        if not edits:
            return False
        request_data.update(self._apply_slot_edits(request_data, edits))
        return True

    @classmethod
    def _sanitized_text_edits(
        cls,
        inspected: Sequence[_InspectedMessage],
        sanitized_text: str | None,
        spans: Sequence[_MaskSpan],
        steps: Iterator[int],
    ) -> tuple[_SlotEdit, ...] | None:
        """Apply a lone ``sanitized_text`` to the one inspected message it is a masked form of."""
        if sanitized_text is None:
            return None
        target: Final = cls._sanitized_text_target(inspected, sanitized_text, spans)
        if target is None:
            return None
        sent: Final = inspected[target]
        return cls._message_mask_edits(
            sent, _MaskedMessage(role=sent.role, content=sanitized_text), cls._spans_for(spans, target), steps
        )

    @classmethod
    def _sanitized_text_target(
        cls, inspected: Sequence[_InspectedMessage], sanitized_text: str, spans: Sequence[_MaskSpan]
    ) -> int | None:
        """The message every reported span points at, else the only message the text is a masked form of."""
        if not spans and len(inspected) == 1:
            return 0
        indexes: Final = (
            frozenset(span.message_index for span in spans)
            if spans
            else frozenset(
                index
                for index, sent in enumerate(inspected)
                if cls._is_token_substitution(sent.content, sanitized_text)
            )
        )
        target: Final = min(indexes, default=None)
        return target if len(indexes) == 1 and target is not None and target < len(inspected) else None

    @classmethod
    def _mask_edits(
        cls,
        inspected: Sequence[_InspectedMessage],
        masked: Sequence[_MaskedMessage],
        spans: Sequence[_MaskSpan],
        steps: Iterator[int],
    ) -> tuple[_SlotEdit, ...] | None:
        if len(masked) != len(inspected):
            return None
        per_message: Final = tuple(
            cls._message_mask_edits(sent, masked[index], cls._spans_for(spans, index), steps)
            for index, sent in enumerate(inspected)
        )
        mapped: Final = tuple(edits for edits in per_message if edits is not None)
        if len(mapped) != len(per_message):
            return None
        return tuple(chain.from_iterable(mapped))

    @staticmethod
    def _spans_for(spans: Sequence[_MaskSpan], message_index: int) -> tuple[_MaskSpan, ...] | None:
        """This message's spans, or None when the reply reported no spans at all."""
        return tuple(span for span in spans if span.message_index == message_index) if spans else None

    @classmethod
    def _message_mask_edits(
        cls,
        sent: _InspectedMessage,
        masked: _MaskedMessage,
        spans: Sequence[_MaskSpan] | None,
        steps: Iterator[int],
    ) -> tuple[_SlotEdit, ...] | None:
        """Turn one masked message into slot edits.

        When the reply reports spans, every mask must sit on this message's spans
        and the text around the masks must match exactly, as Cisco's own gateway
        plugin checks it. A reply without any spans can only replace a message
        sent as one piece of text.
        """
        if masked.role != sent.role:
            return None
        if masked.content == sent.content:
            return ()
        if spans is None:
            location: Final = sent.slots[0].location if len(sent.slots) == 1 else None
            return None if location is None else (_SlotEdit(location=location, text=masked.content),)
        regions: Final = cls._align_masks(sent.content, masked.content, spans, steps)
        return None if regions is None else cls._slot_mask_edits(sent.slots, regions)

    @staticmethod
    def _is_token_substitution(sent: str, masked: str) -> bool:
        literals: Final = _MASK_TOKEN.split(masked)
        if len(literals) == 1:
            return False
        first, *middle, last = literals
        limit: Final = len(sent) - len(last)
        if limit < len(first) or not sent.startswith(first) or not sent.endswith(last):
            return False

        def advance(cursor: int | None, literal: str) -> int | None:
            if cursor is None:
                return None
            found = sent.find(literal, cursor, limit)
            return None if found < 0 else found + len(literal)

        return reduce(advance, middle, len(first)) is not None

    @staticmethod
    def _align_masks(
        sent: str, masked: str, spans: Sequence[_MaskSpan], steps: Iterator[int]
    ) -> tuple[_MaskRegion, ...] | None:
        """Find the masks that turn ``sent`` into ``masked``.

        A mask starts at a reported span start, ends at a reported span end and
        becomes one ``[TOKEN]``. Spans that were detected but left unmasked are
        skipped, and bracket text the request already held stays as it was.
        The tokens are walked in order, keeping for each one only the earliest
        span start it can open at, since every span end after that start can
        close it, and only the first bracket text it can match. A path stops
        once too few span starts and bracket texts remain for the tokens it
        still has to place, and ``steps`` is shared by every message of one
        reply, so the searches stop together after a fixed number of steps and
        no reply holds the worker for long, however many messages it masks.
        """
        starts: Final = frozenset(span.start for span in spans)
        ends: Final = frozenset(span.end for span in spans)
        if not ends or max(ends) > len(sent):
            return None
        bracketed: Final = MappingProxyType({found.start(): found.group() for found in _MASK_TOKEN.finditer(sent)})
        return _MaskSearch(
            sent=sent,
            masked=masked,
            starts=starts,
            ends=ends,
            tokens=tuple(_MASK_TOKEN.finditer(masked)),
            bracketed=bracketed,
            places=tuple(sorted(starts.union(bracketed))),
            last_start=max(starts),
            shared_tail=len(os.path.commonprefix((sent[::-1], masked[::-1]))),
            openings=dict[int, tuple[int, int, int]](),
            followed=dict[tuple[int, bool], tuple[int, ...]](),
            steps=steps,
        ).run()

    @staticmethod
    def _slot_mask_edits(slots: Sequence[_TextSlot], regions: Sequence[_MaskRegion]) -> tuple[_SlotEdit, ...] | None:
        """Split masks found in the joined message text back onto the slots they fall in."""
        offsets: Final = tuple(accumulate((len(slot.text) + 1 for slot in slots), initial=0))
        owners: Final = tuple(
            next(
                (
                    index
                    for index, slot in enumerate(slots)
                    if offsets[index] <= region.start and region.end <= offsets[index] + len(slot.text)
                ),
                None,
            )
            for region in regions
        )
        if None in owners:
            return None
        edited: Final = tuple(dict.fromkeys(owner for owner in owners if owner is not None))
        locations: Final = tuple(slots[index].location for index in edited)
        if None in locations:
            return None
        return tuple(
            _SlotEdit(
                location=location,
                text=CiscoAIDefenseGuardrail._splice_masks(
                    slots[index].text,
                    offsets[index],
                    tuple(region for region, owner in zip(regions, owners) if owner == index),
                ),
            )
            for index, location in zip(edited, locations)
            if location is not None
        )

    @staticmethod
    def _splice_masks(text: str, offset: int, regions: Sequence[_MaskRegion]) -> str:
        literal_starts: Final = (0, *(region.end - offset for region in regions))
        literal_ends: Final = (*(region.start - offset for region in regions), len(text))
        literals: Final = (text[start:end] for start, end in zip(literal_starts, literal_ends))
        return "".join(chain.from_iterable(zip(literals, (*(region.token for region in regions), ""))))

    @classmethod
    def _apply_slot_edits(cls, request_data: Mapping[str, object], edits: Sequence[_SlotEdit]) -> dict[str, object]:
        fields: Final = dict.fromkeys(edit.location.field for edit in edits)
        return {
            field: reduce(
                lambda value, edit: cls._replaced_at(value, edit.location.keys, edit.text),
                (edit for edit in edits if edit.location.field == field),
                request_data.get(field),
            )
            for field in fields
        }

    @classmethod
    def _replaced_at(cls, value: object, keys: Sequence[str | int], text: str) -> object:
        if not keys:
            return text
        key: Final = keys[0]
        if isinstance(key, int) and isinstance(value, list):
            return [
                cls._replaced_at(item, keys[1:], text) if index == key else item
                for index, item in enumerate(parts_of(value))
            ]
        if isinstance(key, str) and is_str_keyed_dict(value):
            return {**value, key: cls._replaced_at(value.get(key), keys[1:], text)}
        return value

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

    @classmethod
    def _redacts_json_input(cls, action: str, context: _ScanContext, request_input: object) -> bool:
        return action == _ACTION_REDACT and context.direction == "input" and cls._carries_json_part(request_input)

    @staticmethod
    def _carries_json_part(request_input: object) -> bool:
        items: Final = parts_of(request_input)
        nested: Final = chain.from_iterable(parts_of(message_field(item, "content")) for item in items)
        return any(message_field(part, "type") == "input_json" for part in chain(items, nested))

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
    ) -> dict[str, object]:
        verbose_proxy_logger.error(
            "Cisco AI Defense guardrail (%s): API communication failed: %s",
            surface,
            error,
        )

        if request_data is not None and start_time is not None:
            end_time: Final = datetime.now()
            duration: Final = (end_time - start_time).total_seconds()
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
                end_time=end_time.timestamp(),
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
        return [{"role": message.role, "content": message.content} for message in cls._inspected_messages(data)]

    @classmethod
    def _inspected_messages(cls, data: Mapping[str, object]) -> tuple[_InspectedMessage, ...]:
        """The messages sent for inspection, each with the request fields its text came from."""
        instructions: Final = cls._content_slots(data.get("instructions"), _RequestPath("instructions"))
        raw_messages: Final = data.get("messages")
        messages_path: Final = _RequestPath("messages") if isinstance(raw_messages, list) else None
        chat_messages: Final = tuple(
            cls._chat_message(message, cls._child(messages_path, index))
            for index, message in enumerate(parts_of(raw_messages))
        )
        inspected: Final = (
            *((_InspectedMessage(role="system", slots=instructions),) if cls._joined(instructions) else ()),
            *(message for message in chat_messages if message is not None),
            *(cls._responses_input_messages(data.get("input")) if "input" in data else ()),
        )
        if inspected or data.get("prompt") is None:
            return inspected
        prompt: Final = cls._content_slots(data.get("prompt"), _RequestPath("prompt"))
        return (_InspectedMessage(role="user", slots=prompt),) if cls._joined(prompt) else ()

    @classmethod
    def _chat_message(cls, message: object, location: _RequestPath | None) -> _InspectedMessage | None:
        if not is_str_keyed_dict(message):
            return None
        role: Final = message.get("role")
        if not role:
            return None
        content: Final = cls._content_slots(message.get("content"), cls._child(location, "content"))
        tool_arguments: Final = tuple(
            _TextSlot(text=arguments, location=None) for arguments in cls._extract_message_tool_argument_parts(message)
        )
        slots: Final = (*(content if cls._joined(content) else ()), *tool_arguments)
        return _InspectedMessage(role=str(role), slots=slots) if slots else None

    @classmethod
    def _responses_input_messages(cls, input_value: object) -> tuple[_InspectedMessage, ...]:
        """Split the OpenAI Responses API ``input`` into chat messages.

        A plain string is one user message, a list holding any item with a
        ``role`` is one message per item (role defaulting to user), and a flat
        list of content parts is one user message.
        """
        if input_value is None:
            return ()
        if isinstance(input_value, str):
            return (_InspectedMessage(role="user", slots=(_TextSlot(input_value, _RequestPath("input")),)),)
        if not isinstance(input_value, list):
            text: Final = str(input_value)
            return (_InspectedMessage(role="user", slots=(_TextSlot(text, None),)),) if text else ()
        items: Final = parts_of(input_value)
        if any(is_str_keyed_dict(item) and "role" in item for item in items):
            item_messages: Final = tuple(
                cls._responses_item_message(item, _RequestPath("input", (index,))) for index, item in enumerate(items)
            )
            return tuple(message for message in item_messages if message is not None)
        parts: Final = cls._content_slots(input_value, _RequestPath("input"))
        return (_InspectedMessage(role="user", slots=parts),) if cls._joined(parts) else ()

    @classmethod
    def _responses_item_message(cls, item: object, location: _RequestPath) -> _InspectedMessage | None:
        if not is_str_keyed_dict(item):
            return None
        slots: Final = cls._part_slots(item, location)
        return _InspectedMessage(role=str(item.get("role") or "user"), slots=slots) if cls._joined(slots) else None

    @classmethod
    def _normalize_message_content(cls, content: object) -> str:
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
        return cls._joined(cls._content_slots(content, None))

    @staticmethod
    def _joined(slots: Sequence[_TextSlot]) -> str:
        return " ".join(slot.text for slot in slots)

    @staticmethod
    def _child(location: _RequestPath | None, key: str | int) -> _RequestPath | None:
        return None if location is None else location.child(key)

    @classmethod
    def _content_slots(cls, content: object, location: _RequestPath | None) -> tuple[_TextSlot, ...]:
        if content is None:
            return ()
        if isinstance(content, str):
            return (_TextSlot(content, location),)
        if isinstance(content, list):
            return tuple(
                chain.from_iterable(
                    cls._part_slots(part, cls._child(location, index)) for index, part in enumerate(parts_of(content))
                )
            )
        return (_TextSlot(str(content), None),)

    @classmethod
    def _part_slots(cls, part: object, location: _RequestPath | None) -> tuple[_TextSlot, ...]:
        if not is_str_keyed_dict(part):
            return ()
        text: Final = part.get("text")
        if part.get("type") in cls._TEXT_PART_TYPES and text:
            return (_TextSlot(str(text), cls._child(location, "text") if isinstance(text, str) else None),)
        if part.get("type") == "input_json" and "data" in part:
            return (_TextSlot(json.dumps(part["data"], ensure_ascii=False), None),)
        nested: Final = cls._content_slots(part.get("content"), cls._child(location, "content"))
        return (
            *(nested if cls._joined(nested) else ()),
            *cls._field_slots(part.get("arguments"), None),
            *cls._field_slots(part.get("output"), cls._child(location, "output")),
        )

    @classmethod
    def _field_slots(cls, value: object, location: _RequestPath | None) -> tuple[_TextSlot, ...]:
        if not value:
            return ()
        return cls._content_slots(value, location) or (_TextSlot("", None),)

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
