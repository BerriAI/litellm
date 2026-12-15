#!/usr/bin/env python3
"""
Palo Alto Networks Prisma AI Runtime Security (AIRS) Guardrail Integration for LiteLLM

Provides real-time threat detection, DLP, URL filtering, content masking, and policy enforcement for AI applications.
"""

import functools
import hashlib
import itertools
import json
import os
import re
from collections.abc import AsyncGenerator, AsyncIterable, Iterable, Mapping, Sequence
from datetime import datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, Optional, TypeAlias
from urllib.parse import urlparse

import httpx
from fastapi import HTTPException
from pydantic import ConfigDict, TypeAdapter, ValidationError, field_validator
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.caching import DualCache
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    decoded_json_object,
    is_undecodable_json_object,
    joined,
    json_contains,
)
from litellm.llms.anthropic.common_utils import (
    anthropic_server_tool_call_params,
    tool_calls_with_server_tool_calls,
    with_server_tool_call_arguments,
    write_anthropic_server_tool_calls,
)
from litellm.llms.base_llm.guardrail_translation.utils import (
    choice_refusal,
    effective_scan_only_tool_results_for_guardrail,
    effective_skip_system_message_for_guardrail,
    effective_skip_tool_message_for_guardrail,
    message_slot_texts,
    role_out_of_guardrail_scope,
)
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.llms.openai.responses.guardrail_translation.handler import (
    scannable_instructions,
    tool_output_texts,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.callback_utils import (
    add_guardrail_scan_id,
    add_guardrail_to_applied_guardrails_header,
)
from litellm.responses.litellm_completion_transformation.transformation import TOOL_CALL_OUTPUT_ITEM_TYPES
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import (
    CallTypes,
    CallTypesLiteral,
    ChatCompletionDeltaCustomToolCall,
    ChatCompletionDeltaToolCall,
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageToolCall,
    ChatCompletionToolCallChunk,
    Choices,
    GenericGuardrailAPIInputs,
    ModelResponse,
    ModelResponseStream,
)

ToolCallLike: TypeAlias = (
    ChatCompletionMessageToolCall
    | ChatCompletionDeltaToolCall
    | ChatCompletionMessageCustomToolCall
    | ChatCompletionDeltaCustomToolCall
    | ChatCompletionToolCallChunk
)


class _ToolCallFunctionSlice(LiteLLMBaseModel):
    model_config = ConfigDict(from_attributes=True, extra="ignore")

    name: str | None = None
    arguments: str | None = None

    @field_validator("name", "arguments", mode="before")
    @classmethod
    def _coerce_to_scannable_text(cls, value: object) -> str | None:
        """Accept any shape a client can put here and render it scannable.

        The OpenAI request path forwards client-supplied ``tool_calls`` verbatim, so a
        client can post a dict for ``arguments`` or a non-string for ``name``. Rejecting
        either would fail validation for the whole slice, which reads as an unscannable
        tool call and skips it silently -- the one outcome a scanner must never have.
        A caller could otherwise suppress the scan on a tool call just by sending
        ``"name": 123``.
        """
        if value is None or isinstance(value, str):
            return value
        return json.dumps(value) if isinstance(value, (dict, list)) else str(value)


class _ToolCallSlice(LiteLLMBaseModel):
    model_config = ConfigDict(from_attributes=True, extra="ignore")

    function: _ToolCallFunctionSlice | None = None


class _ResponsesContentPart(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str | None = None


class _ResponsesInputItem(LiteLLMBaseModel):
    """The slice of a raw Responses ``input`` item that decides which ``texts`` it flattens to."""

    model_config = ConfigDict(extra="ignore")

    type: str | None = None
    role: str | None = None
    content: str | tuple[_ResponsesContentPart, ...] | None = None
    output: object = None
    call_id: object = None

    def text_count(self, *, skip_system: bool, skip_tool: bool) -> int:
        is_tool_output: Final = self.type in TOOL_CALL_OUTPUT_ITEM_TYPES
        role: Final = "tool" if is_tool_output else (self.role or "").lower()
        if role_out_of_guardrail_scope(role, skip_system_message=skip_system, skip_tool_message=skip_tool):
            return 0
        if is_tool_output:
            return len(tool_output_texts(self))
        if isinstance(self.content, str):
            return 1
        if self.content is None:
            return 0
        return sum(part.text is not None for part in self.content)


_ResponsesInput: TypeAlias = str | tuple[_ResponsesInputItem, ...] | None
_RESPONSES_INPUT: Final[TypeAdapter[_ResponsesInput]] = TypeAdapter(_ResponsesInput)
_DECODED_ARGUMENTS: Final = TypeAdapter(object)
_DECODED_JSON: Final = TypeAdapter(object)
_NO_METADATA: Final[Mapping[str, object]] = MappingProxyType({})
# AIRS answers HTTP 400 above this many UTF-8 bytes of app_user ("app user name too long") or tr_id
# ("transactionID exceeds maximum length"), though its OpenAPI spec sets no maxLength.
_AIRS_ID_MAX_BYTES: Final = 100
_AIRS_ID_DIGEST_CHARS: Final = 16


def _within_airs_id_limit(value: str) -> str:
    encoded: Final = value.encode("utf-8", "replace")
    if len(encoded) <= _AIRS_ID_MAX_BYTES:
        return value
    digest: Final = hashlib.sha256(encoded).hexdigest()[:_AIRS_ID_DIGEST_CHARS]
    prefix: Final = encoded[: _AIRS_ID_MAX_BYTES - _AIRS_ID_DIGEST_CHARS - 1].decode("utf-8", "ignore")
    return f"{prefix}-{digest}"


class _AirsToolEvent(TypedDict):
    metadata: ReadOnly[Mapping[str, object]]
    input: NotRequired[ReadOnly[str]]


def _mcp_tool_input(mcp_arguments: object) -> str | None:
    if mcp_arguments is not None and mcp_arguments != "":
        serialized_args: Final = (
            json.dumps(mcp_arguments) if isinstance(mcp_arguments, (dict, list)) else str(mcp_arguments)
        )
        if serialized_args.strip():
            return serialized_args
    return None


if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.guardrails.guardrail_hooks.panw_prisma_airs import PanwPrismaAirsGuardrailConfigModel


def _parse_bool_setting(name: str, value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        from litellm.secret_managers.main import str_to_bool

        parsed: Final = str_to_bool(value)
        if parsed is not None:
            return parsed
    raise ValueError(f"PANW Prisma AIRS: {name} must be true or false, got {value!r}")


class PanwPrismaAirsHandler(CustomGuardrail):
    """
    LiteLLM Built-in Guardrail for Palo Alto Networks Prisma AI Runtime Security (AIRS).

    Scans prompts and responses using PANW Prisma AIRS API to detect malicious content,
    injection attempts, and policy violations. Supports content masking and fail-closed error handling.

    Configuration:
        guardrail_name: Name of the guardrail instance
        api_key: PANW Prisma AIRS API key
        api_base: PANW Prisma AIRS API endpoint (default: https://service.api.aisecurity.paloaltonetworks.com)
        profile_name: PANW security profile name (optional if API key has linked profile)
        app_name: Application name for tracking in Prisma AIRS analytics (default: "LiteLLM")
        mask_request_content: Apply masking to prompts (default: False)
        mask_response_content: Apply masking to responses (default: False)
        mask_on_block: Backwards compatible flag that enables both request and response masking
    """

    _PROVIDER_NAME = "panw_prisma_airs"

    #: AIRS fields withheld from the client-visible error detail.
    #: ``response_masked_data`` is the model's own generation. The block branch that builds
    #: this detail is only reached when ``mask_response_content`` is False, so echoing it
    #: back would hand the caller exactly the text the operator declined to deliver.
    #: ``prompt_masked_data`` is deliberately NOT withheld: it is the caller's own input,
    #: and it is one of the fields the ticket asks for.
    #: The ``include_masked_response_on_block`` config opt-in lifts the withholding.
    _CLIENT_HIDDEN_SCAN_FIELDS: Final = frozenset({"response_masked_data"})

    def __init__(
        self,
        guardrail_name: str,
        profile_name: str | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        default_on: bool = True,
        mask_on_block: bool = False,
        mask_request_content: bool = False,
        mask_response_content: bool = False,
        include_masked_response_on_block: object = False,
        app_name: str | None = None,
        fallback_on_error: Literal["block", "allow"] = "block",
        timeout: float = 10.0,
        violation_message_template: str | None = None,
        http_client: AsyncHTTPHandler | None = None,
        **kwargs,
    ):
        """Initialize PANW Prisma AIRS guardrail handler."""

        # Masking configuration - mask_on_block enables both for backwards compatibility
        self.mask_on_block = mask_on_block
        _mask_request_content: Final = mask_request_content or mask_on_block
        _mask_response_content: Final = mask_response_content or mask_on_block

        # Initialize parent CustomGuardrail with masking flags
        super().__init__(
            guardrail_name=guardrail_name,
            default_on=default_on,
            supported_event_hooks=list(self.get_supported_event_hooks()),
            mask_request_content=_mask_request_content,
            mask_response_content=_mask_response_content,
            violation_message_template=violation_message_template,
            **kwargs,
        )

        # Store configuration with env var fallbacks
        self.api_key = api_key or os.getenv("PANW_PRISMA_AIRS_API_KEY")
        self.api_base = (
            api_base or os.getenv("PANW_PRISMA_AIRS_API_BASE") or "https://service.api.aisecurity.paloaltonetworks.com"
        )
        self.profile_name = profile_name

        # Handle app_name: Default to "LiteLLM", or prefix user's app_name with "LiteLLM-"
        if app_name:
            self.app_name = f"LiteLLM-{app_name}"
        else:
            self.app_name = "LiteLLM"

        # Validate required configuration
        if not self.api_key:
            raise ValueError(
                "PANW Prisma AIRS: api_key is required. "
                "Set it via config or PANW_PRISMA_AIRS_API_KEY environment variable."
            )

        # Warn if no profile is configured (user must have API key with linked profile)
        if not self.profile_name:
            verbose_proxy_logger.warning(
                "PANW Prisma AIRS Guardrail '%s': No profile_name configured. Ensure your API key has a linked profile in Strata Cloud Manager, or provide 'profile_name'/'profile_id' via config or per-request metadata. Requests will fail if the API key is not linked to a profile.",
                guardrail_name,
            )

        self.http_client = http_client
        self.fallback_on_error = fallback_on_error
        # The dashboard persists some fields as strings and Pydantic extras pass
        # them through unvalidated, so a bare "false" must not be treated as truthy.
        self.include_masked_response_on_block: Final[bool] = _parse_bool_setting(
            "include_masked_response_on_block", include_masked_response_on_block
        )
        # Coerce defensively. The dashboard UI persists this field as a JSON
        # string, and Pydantic extras (the path that splats model_dump into
        # this handler) preserve whatever type the user supplied. A string
        # value would otherwise reach httpx, which raises TypeError on its
        # internal '<=' comparison and surfaces as a misleading api_error.
        self.timeout = float(timeout) if timeout is not None else 10.0

        self.experimental_use_latest_role_message_only: bool | None = kwargs.get(
            "experimental_use_latest_role_message_only"
        )

        if self.fallback_on_error == "allow":
            verbose_proxy_logger.warning(
                "PANW Prisma AIRS Guardrail '%s': fallback_on_error='allow' - requests will proceed without scanning when API is unavailable.",
                guardrail_name,
            )

        verbose_proxy_logger.info(
            "Initialized PANW Prisma AIRS Guardrail: %s (profile=%s, mask_request=%s, mask_response=%s, fallback_on_error=%s, timeout=%s)",
            guardrail_name,
            self.profile_name or "API-key-linked",
            self.mask_request_content,
            self.mask_response_content,
            self.fallback_on_error,
            self.timeout,
        )

    # MCP event → base-call compatibility map.
    # Allows guardrails configured with mode: pre_call / during_call to
    # automatically run on MCP tool invocations (pre_mcp_call / during_mcp_call).
    _MCP_COMPAT_MAP = {
        GuardrailEventHooks.pre_mcp_call: GuardrailEventHooks.pre_call,
        GuardrailEventHooks.during_mcp_call: GuardrailEventHooks.during_call,
    }

    def should_run_guardrail(self, data: Mapping[str, object], event_type: GuardrailEventHooks) -> bool:
        if super().should_run_guardrail(data, event_type):
            return True
        compat: Final = self._MCP_COMPAT_MAP.get(event_type)
        if compat is None:
            return False
        if self._attached_to_mcp_server(data, event_type):
            return self._runs_on_event(data, compat)
        return super().should_run_guardrail(data, compat)

    def runs_on_mcp_events(self, events: Iterable[GuardrailEventHooks]) -> bool:
        return any(
            self._event_hook_is_event_type(event)
            or (event in self._MCP_COMPAT_MAP and self._event_hook_is_event_type(self._MCP_COMPAT_MAP[event]))
            for event in events
        )

    def _extract_text_from_messages(self, messages: Sequence[Mapping[str, object]]) -> str:
        """Extract text content from messages array."""
        if not isinstance(messages, list) or not messages:
            return ""

        # Find the last user message
        for message in reversed(messages):
            if message.get("role") not in ("user", "developer"):
                continue

            content = message.get("content")
            if not content:
                continue

            if isinstance(content, str):
                return content

            if isinstance(content, list):
                return self._extract_text_from_content_list(content)

        return ""

    def _extract_text_from_content_list(self, content_list: Sequence[object]) -> str:
        """Extract text from content list format."""
        text_parts: Final = [
            part.get("text", "")
            for part in map(as_str_mapping, content_list)
            if isinstance(part, dict) and part.get("type") == "text" and part.get("text")
        ]
        return joined(" ", text_parts) if text_parts else ""

    def _extract_response_text(self, response: ModelResponse) -> str:
        """
        Extract all text content from LLM response.
        Handles multiple choices, tool calls, and function calls.
        Returns concatenated text for scanning.
        """
        try:
            text_parts: Final[list[str]] = []

            if hasattr(response, "choices") and response.choices:
                for choice in response.choices:
                    if isinstance(choice, Choices):
                        # Extract message content
                        if choice.message.content:
                            text_parts.append(str(choice.message.content))

                        if (refusal := choice_refusal(choice)) is not None:
                            text_parts.append(refusal)

                        # Extract tool call arguments
                        for tool_call in tool_calls_with_server_tool_calls(choice.message):
                            if hasattr(tool_call, "function") and hasattr(tool_call.function, "arguments"):
                                text_parts.append(str(tool_call.function.arguments))

                        # Extract function call arguments (legacy)
                        if hasattr(choice.message, "function_call") and choice.message.function_call:
                            if hasattr(choice.message.function_call, "arguments"):
                                text_parts.append(str(choice.message.function_call.arguments))

            return " ".join(text_parts) if text_parts else ""
        except (AttributeError, IndexError) as e:
            verbose_proxy_logger.error("PANW Prisma AIRS: Error extracting response text: %s", e)
        return ""

    async def _call_panw_api(
        self,
        content: str = "",
        is_response: bool = False,
        metadata: Mapping[str, object] | None = None,
        call_id: object = None,
        tool_event: _AirsToolEvent | None = None,
    ) -> Mapping[str, object]:
        """Call PANW Prisma AIRS API to scan content or a tool_event."""

        if tool_event is None and not content.strip():
            return {"action": "allow", "category": "empty"}

        # tr_id is optional in the AIRS API. Allow call_id=None only for
        # MCP tool_events (ecosystem == "mcp"). All other paths (content
        # scans, non-MCP tool_events) remain fail-closed.
        if not call_id:
            _is_mcp_tool_event: Final = (
                tool_event is not None
                and isinstance(tool_event.get("metadata"), dict)
                and tool_event["metadata"].get("ecosystem") == "mcp"
            )
            if not _is_mcp_tool_event:
                return {
                    "action": "block",
                    "category": "missing_call_id",
                    "_always_block": True,
                }

        # Build Prisma AIRS API metadata
        # Handle app_name: LiteLLM by default, or LiteLLM-{user_app_name} if user provides one
        user_app_name: Final = metadata.get("app_name") if metadata else None
        if user_app_name:
            app_name_value = f"LiteLLM-{user_app_name}"
        else:
            app_name_value = self.app_name  # Defaults to "LiteLLM"

        app_user: Final = (
            (metadata.get("app_user") or metadata.get("user") or "litellm_user") if metadata else "litellm_user"
        )
        app_user_text: Final = (
            app_user
            if isinstance(app_user, str)
            else json.dumps(app_user, ensure_ascii=False, separators=(",", ":"), default=str)
        )
        panw_metadata: Final[dict[str, object]] = {
            "app_user": _within_airs_id_limit(app_user_text),
            "ai_model": metadata.get("model", "unknown") if metadata else "unknown",
            "app_name": app_name_value,
            "source": "litellm_builtin_guardrail",
        }

        # Include user_ip if available (from LiteLLM metadata or request)
        if metadata and metadata.get("user_ip"):
            panw_metadata["user_ip"] = metadata["user_ip"]
        elif metadata and metadata.get("requester_ip_address"):
            panw_metadata["user_ip"] = metadata["requester_ip_address"]

        # Forward litellm_trace_id in AIRS metadata for session correlation
        if metadata and metadata.get("litellm_trace_id"):
            panw_metadata["litellm_trace_id"] = metadata["litellm_trace_id"]

        # Build contents: tool_event takes priority, else prompt/response text
        contents: Sequence[Mapping[str, object]]
        if tool_event is not None:
            contents = [{"tool_event": tool_event}]
        else:
            contents = [{"response" if is_response else "prompt": content}]

        payload: Final[dict[str, object]] = {
            "metadata": panw_metadata,
            "contents": contents,
        }
        # Use per-request litellm_call_id as AIRS tr_id; keep litellm_trace_id in metadata.
        if call_id:
            payload["tr_id"] = _within_airs_id_limit(str(call_id))

        # Build ai_profile object per PANW API schema
        # Priority: per-request profile_id > per-request profile_name > config profile_name
        # Note: If both are provided, PANW API uses profile_id (profile_id takes precedence)
        profile_name = None
        profile_id = None

        if metadata:
            profile_id = metadata.get("profile_id")
            profile_name = metadata.get("profile_name", self.profile_name)
        else:
            profile_name = self.profile_name

        # Add ai_profile to payload if profile is specified
        # If neither profile_name nor profile_id is provided, PANW API will use the
        # profile linked to the API key (if configured in Strata Cloud Manager)
        if profile_name or profile_id:
            ai_profile: Final[dict[str, object]] = {}
            if profile_id:
                ai_profile["profile_id"] = profile_id
            if profile_name:
                ai_profile["profile_name"] = profile_name
            payload["ai_profile"] = ai_profile

        if is_response and tool_event is None:
            panw_metadata["is_response"] = True

        headers: Final = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-pan-token": self.api_key or "",  # api_key validated in __init__, never None
        }

        try:
            request_body: Final = json.dumps(
                payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode("utf-8", "replace")
        except (TypeError, ValueError) as e:
            verbose_proxy_logger.error("PANW Prisma AIRS: Scan request cannot be encoded as JSON: %s", e)
            return {"action": "block", "category": "invalid_scan_request", "_always_block": True}

        try:
            # Use LiteLLM's async HTTP client
            async_client: Final = self.http_client or get_async_httpx_client(
                llm_provider=httpxSpecialProvider.GuardrailCallback
            )

            # Bypass wrapper to access follow_redirects parameter
            response: Final = await async_client.client.post(
                f"{self.api_base}/v1/scan/sync/request",
                headers=headers,
                content=request_body,
                timeout=self.timeout,
                follow_redirects=False,  # Prevent redirect attacks
            )
            response.raise_for_status()

            result: Final = _DECODED_JSON.validate_python(response.json())

            # Validate response format
            if not json_contains(result, "action"):
                verbose_proxy_logger.error("PANW Prisma AIRS: Invalid API response format: %s", result)
                return {"action": "block", "category": "api_error"}

            body: Final = decoded_json_object(result)

            # Check for profile-related errors from PANW API
            if body.get("action") == "block" and "error" in body:
                error_msg: Final = str(body.get("error", "")).lower()
                if "profile" in error_msg and (
                    "not found" in error_msg or "required" in error_msg or "invalid" in error_msg
                ):
                    verbose_proxy_logger.error(
                        "PANW Prisma AIRS: Profile configuration error. Ensure your API key has a linked profile in Strata Cloud Manager, or provide 'profile_name' or 'profile_id' in config/metadata. PANW API response: %s",
                        body,
                    )

            verbose_proxy_logger.debug(
                "PANW Prisma AIRS: Scan result - Action: %s, Category: %s",
                body.get("action"),
                body.get("category", "unknown"),
            )
            return body

        except httpx.HTTPStatusError as e:
            status: Final = e.response.status_code
            error_body = ""
            try:
                error_body = e.response.text
            except Exception:
                pass

            # Enhanced 400 diagnostics for tool_event schema debugging
            if status == 400:
                diag_parts: Final = ["PANW Prisma AIRS: HTTP 400 from AIRS API."]
                if tool_event is not None:
                    diag_parts.append(f"tool_event.metadata={tool_event.get('metadata')}")
                    has_input: Final = "input" in tool_event
                    input_len: Final = len(tool_event["input"]) if has_input else 0
                    diag_parts.append(f"input present={has_input}, len={input_len}")
                diag_parts.append(f"response body: {error_body[:500]}")
                verbose_proxy_logger.error(" | ".join(diag_parts))

            is_profile_error: Final = any(
                phrase in error_body.lower()
                for phrase in [
                    "profile not found",
                    "profile required",
                    "invalid profile",
                ]
            )

            if status in (401, 403) or is_profile_error:
                verbose_proxy_logger.error(
                    "PANW Prisma AIRS: Authentication/config error (HTTP %s). Check API key and profile configuration.",
                    status,
                )
                return {
                    "action": "block",
                    "category": "config_error",
                    "_always_block": True,
                }
            elif status == 429 or status >= 500:
                # Transient: rate-limit and server errors — safe to fail-open
                verbose_proxy_logger.error("PANW Prisma AIRS: API error (HTTP %s): %s", status, error_body[:500])
                return {
                    "action": "block",
                    "category": f"http_{status}_error",
                    "_is_transient": True,
                }
            else:
                # Permanent 4xx client errors (400, 404, etc.) — must not bypass scanning
                if status != 400:  # 400 already logged with diagnostics above
                    verbose_proxy_logger.error("PANW Prisma AIRS: API error (HTTP %s): %s", status, error_body[:500])
                return {
                    "action": "block",
                    "category": f"http_{status}_error",
                    "_always_block": True,
                }

        except httpx.TimeoutException as e:
            verbose_proxy_logger.error("PANW Prisma AIRS: Timeout error: %s", e)
            return {
                "action": "block",
                "category": "timeout_error",
                "_is_transient": True,
            }

        except httpx.RequestError as e:
            verbose_proxy_logger.error("PANW Prisma AIRS: Network/request error: %s", e)
            return {
                "action": "block",
                "category": "network_error",
                "_is_transient": True,
            }

        except Exception as e:
            verbose_proxy_logger.error("PANW Prisma AIRS: Unexpected error: %s", e)
            return {"action": "block", "category": "api_error", "_is_transient": True}

    @staticmethod
    def _get_mcp_server_name(request_data: dict, mcp_tool_name: str) -> str:
        """Resolve MCP server name from request data or MCP registry."""
        if request_data.get("mcp_server_name"):
            return request_data["mcp_server_name"]
        if request_data.get("server_name"):
            return request_data["server_name"]
        try:
            from litellm.proxy.mcp_server.mcp_server_manager import (
                global_mcp_server_manager,
            )

            server_id: Final = request_data.get("server_id")
            if server_id:
                server: Final = global_mcp_server_manager.get_mcp_server_by_id(server_id)
                if server:
                    return (
                        getattr(server, "alias", None)
                        or getattr(server, "server_name", None)
                        or getattr(server, "name", None)
                        or getattr(server, "server_id", None)
                        or "unknown"
                    )
            return global_mcp_server_manager.tool_name_to_mcp_server_name_mapping.get(mcp_tool_name, "unknown")
        except ImportError:
            return "unknown"
        except Exception:
            verbose_proxy_logger.debug(
                "PANW Prisma AIRS: unexpected error resolving MCP server name",
                exc_info=True,
            )
            return "unknown"

    def _get_masked_text(self, scan_result: Mapping[str, object], is_response: bool = False) -> str | None:
        """Extract masked text from PANW scan result."""
        masked_key: Final = "response_masked_data" if is_response else "prompt_masked_data"
        masked_data: Final = scan_result.get(masked_key)
        if masked_data and isinstance(masked_data, dict):
            return masked_data.get("data")
        return None

    @staticmethod
    def _mask_content_list(content_list: Sequence[object], masked_text: str) -> list:
        """Replace text parts in a content list, preserving non-text parts (images, etc.)."""
        new_content: Final = []
        for part in content_list:
            if isinstance(part, dict) and part.get("type") == "text":
                new_content.append({"type": "text", "text": masked_text})
            else:
                new_content.append(part)
        return new_content

    @staticmethod
    def _apply_mcp_masking(
        request_data: dict[str, object],
        original_args: object,
        masked_text: str,
        *,
        is_blocked: bool = True,
    ) -> None:
        """Write masked arguments back to MCP request_data fields.

        - ``arguments`` is the authoritative field that ``call_mcp_tool``
          reads, so it must be updated first.
        - ``mcp_arguments`` is mirrored for consistency / test observability.
        - If the original args were structured (dict/list), attempt
          ``json.loads`` to preserve the type; block if the masked text
          is not valid JSON (to avoid corrupting structured args).
        - If neither ``arguments`` nor ``mcp_arguments`` is present in
          request_data, block — do not silently invent a new field.
        """
        has_arguments: Final = "arguments" in request_data
        has_mcp_arguments: Final = "mcp_arguments" in request_data
        if not has_arguments and not has_mcp_arguments:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": "MCP request blocked: no rewritable argument field present",
                        "type": "guardrail_violation",
                        "code": "panw_prisma_airs_blocked",
                    }
                },
            )

        # If the original args were structured, preserve the type.
        if isinstance(original_args, (dict, list)):
            try:
                parsed: Final = _DECODED_ARGUMENTS.validate_python(json.loads(masked_text))
            except (json.JSONDecodeError, TypeError):
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": {
                            "message": "MCP request blocked: masked data is not valid JSON for structured arguments",
                            "type": "guardrail_violation",
                            "code": "panw_prisma_airs_blocked",
                        }
                    },
                )
            masked_value: object = parsed
        else:
            masked_value = masked_text

        if has_arguments:
            request_data["arguments"] = masked_value
        if has_mcp_arguments:
            request_data["mcp_arguments"] = masked_value

        if is_blocked:
            verbose_proxy_logger.warning(
                "PANW Prisma AIRS: MCP request blocked but masked instead (mask_request_content=True)"
            )
        else:
            verbose_proxy_logger.info("PANW Prisma AIRS: MCP request allowed with PII masking applied")

    def _apply_masking_to_messages(
        self, messages: list[dict[str, object]], masked_text: str
    ) -> Sequence[Mapping[str, object]]:
        """Apply masked text to the last user message."""
        if not messages:
            return messages

        for i, message in enumerate(reversed(messages)):
            if message.get("role") == "user":
                new_message = message.copy()
                content = message.get("content")

                if isinstance(content, str):
                    new_message["content"] = masked_text
                elif isinstance(content, list):
                    new_message["content"] = self._mask_content_list(content, masked_text)

                idx = len(messages) - i - 1
                return messages[:idx] + [new_message] + messages[idx + 1 :]

        return messages

    def _apply_masking_to_response(self, response: ModelResponse, masked_text: str) -> None:
        """
        Apply masked text to all content in response in-place.
        Handles message content, tool calls, and function calls across all choices.
        Preserves list-based content structure (e.g., multimodal messages).
        """
        if not hasattr(response, "choices") or not response.choices:
            return

        for choice in response.choices:
            if isinstance(choice, Choices):
                # Mask message content - handle both string and list formats
                content = choice.message.content
                if content:
                    if isinstance(content, str):
                        choice.message.content = masked_text
                    elif isinstance(content, list):
                        choice.message.content = self._mask_content_list(content, masked_text)

                if choice_refusal(choice) is not None:
                    choice.message.refusal = masked_text

                write_anthropic_server_tool_calls(
                    choice.message,
                    tuple(
                        with_server_tool_call_arguments(server_tool_call, masked_text)
                        for server_tool_call in anthropic_server_tool_call_params(choice.message)
                    ),
                )

                # Mask tool call arguments
                if hasattr(choice.message, "tool_calls") and choice.message.tool_calls:
                    for tool_call in choice.message.tool_calls:
                        if hasattr(tool_call, "function") and hasattr(tool_call.function, "arguments"):
                            tool_call.function.arguments = masked_text

                # Mask function call arguments (legacy)
                if hasattr(choice.message, "function_call") and choice.message.function_call:
                    if hasattr(choice.message.function_call, "arguments"):
                        choice.message.function_call.arguments = masked_text

    def _build_error_detail(
        self,
        scan_result: Mapping[str, object],
        is_response: bool = False,
    ) -> Mapping[str, Mapping[str, object]]:
        """Build enhanced error detail with scan information."""
        action_type: Final = "Response" if is_response else "Prompt"
        code_suffix: Final = "_response_blocked" if is_response else "_blocked"

        category: Final = scan_result.get("category", "unknown")
        default_msg: Final = f"{action_type} blocked by PANW Prisma AI Security policy (Category: {category})"

        # Use custom violation message template if configured
        error_msg: Final = self.render_violation_message(
            default=default_msg,
            context={
                "guardrail_name": self.guardrail_name,
                "category": category,
                "action_type": action_type,
                "default_message": default_msg,
            },
        )

        hidden_fields: Final = (
            frozenset[str]() if self.include_masked_response_on_block else self._CLIENT_HIDDEN_SCAN_FIELDS
        )
        return {
            "error": {
                **{
                    key: value
                    for key, value in scan_result.items()
                    if not key.startswith("_") and key not in hidden_fields
                },
                "message": error_msg,
                "type": "guardrail_violation",
                "code": f"panw_prisma_airs{code_suffix}",
                "guardrail": self.guardrail_name,
                "category": category,
            }
        }

    def _record_scan_id(
        self, request_data: dict[str, object], scan_result: Mapping[str, object], stage: GuardrailEventHooks
    ) -> None:
        """Surface the AIRS scan id on the response, so allowed calls are auditable too."""
        scan_id: Final = scan_result.get("scan_id")
        add_guardrail_scan_id(
            request_data=request_data,
            scan_id=str(scan_id) if scan_id else None,
            guardrail_name=self.guardrail_name,
            provider=self._PROVIDER_NAME,
            stage=stage,
        )

    def _handle_api_error_with_logging(
        self,
        scan_result: Mapping[str, object],
        data: dict[str, object],
        start_time: datetime,
        event_type: GuardrailEventHooks,
        is_response: bool = False,
    ) -> None:
        """Handle API errors with fail-open/fail-closed logic."""
        end_time: Final = datetime.now()
        duration: Final = (end_time - start_time).total_seconds()
        category: Final = scan_result.get("category", "api_error")
        request_refused: Final = category == "invalid_scan_request"

        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_provider=self._PROVIDER_NAME,
            guardrail_json_response=scan_result,
            request_data=data,
            guardrail_status="guardrail_intervened" if request_refused else "guardrail_failed_to_respond",
            start_time=start_time.timestamp(),
            end_time=end_time.timestamp(),
            duration=duration,
            event_type=event_type,
        )

        if request_refused:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": "Request metadata has a value the security scan cannot send as JSON",
                        "type": "invalid_request_error",
                        "code": "panw_prisma_airs_invalid_scan_request",
                        "guardrail": self.guardrail_name,
                        "category": category,
                    }
                },
            )

        if scan_result.get("_always_block"):
            is_config: Final = category == "config_error"
            raise HTTPException(
                status_code=500,
                detail={
                    "error": {
                        "message": (
                            "Security scan failed - configuration error"
                            if is_config
                            else "Security scan failed - request blocked for safety"
                        ),
                        "type": ("guardrail_config_error" if is_config else "guardrail_scan_error"),
                        "code": ("panw_prisma_airs_config_error" if is_config else "panw_prisma_airs_scan_failed"),
                        "guardrail": self.guardrail_name,
                        "category": category,
                    }
                },
            )

        if scan_result.get("_is_transient") and self.fallback_on_error == "allow":
            verbose_proxy_logger.warning(
                "PANW Prisma AIRS: Allowing %s without scanning (fallback_on_error='allow', error: %s)",
                "response" if is_response else "request",
                category,
            )
            add_guardrail_to_applied_guardrails_header(
                request_data=data, guardrail_name=f"{self.guardrail_name}:unscanned"
            )
            return

        raise HTTPException(
            status_code=500,
            detail={
                "error": {
                    "message": "Security scan failed - request blocked for safety",
                    "type": "guardrail_scan_error",
                    "code": "panw_prisma_airs_scan_failed",
                    "guardrail": self.guardrail_name,
                    "category": category,
                }
            },
        )

    def _prepare_metadata_from_request(self, data: Mapping[str, object]) -> dict[str, object]:
        """
        Extract and prepare metadata from request data for PANW API call.

        Supported metadata fields (from request.metadata):
        - profile_name: AI security profile name (PANW API field)
        - profile_id: AI security profile ID (PANW API field, takes precedence)
        - user_ip: User IP address for tracking
        - app_name: Application identifier (will be prefixed with "LiteLLM-")

        Note: If neither profile_name nor profile_id is provided, PANW API will use
        the profile linked to the API key (configured in Strata Cloud Manager).
        If both are provided, PANW API uses profile_id (profile_id takes precedence).
        """
        user_metadata: Final = decoded_json_object(data.get("metadata") or _NO_METADATA)
        requester_meta: Final = user_metadata.get("requester_metadata") or _NO_METADATA
        metadata: Final[dict[str, object]] = {
            "user": data.get("user") or "litellm_user",
            "model": data.get("model") or "unknown",
        }

        # Pass through PANW API fields (check requester_metadata fallback for /v1/messages routes)
        for key in ("profile_name", "profile_id", "user_ip", "app_name", "app_user"):
            val = user_metadata.get(key) or decoded_json_object(requester_meta).get(key)
            if val:
                metadata[key] = val

        # Include litellm_trace_id for session tracking.
        # Sources (checked in priority order):
        #   1. data["litellm_trace_id"]             — top-level body field
        #   2. metadata["litellm_trace_id"]         — user passes in request metadata
        #   3. metadata["trace_id"]                 — x-litellm-trace-id header
        #      (litellm_pre_call_utils stores it as "trace_id", not "litellm_trace_id")
        #   4. requester_metadata["litellm_trace_id"] — deep copy for /v1/messages routes
        trace_id: Final = (
            data.get("litellm_trace_id")
            or user_metadata.get("litellm_trace_id")
            or user_metadata.get("trace_id")
            or decoded_json_object(requester_meta).get("litellm_trace_id")
        )
        if trace_id:
            metadata["litellm_trace_id"] = trace_id

        return metadata

    @staticmethod
    def _extract_text_from_sse_bytes(chunks: Sequence[bytes]) -> str:
        """Extract text from Anthropic SSE byte chunks (content_block_delta → text_delta)."""
        texts: Final[list[str]] = []
        raw: Final = b"".join(chunks).decode("utf-8", errors="replace")
        for line in raw.split("\n"):
            line = line.strip()
            if not line.startswith("data: "):
                continue
            if is_undecodable_json_object(line[6:]):
                raise GuardrailRaisedException(
                    message="PANW Prisma AIRS could not read an event in the upstream stream, so it cannot scan the response",
                    should_wrap_with_default_message=False,
                )
            try:
                data = _DECODED_ARGUMENTS.validate_python(json.loads(line[6:]))
            except (ValueError, RecursionError):
                continue
            if not isinstance(data, dict):
                continue
            if data.get("type") == "content_block_delta":
                delta = data.get("delta") or {}
                if delta.get("type") == "text_delta":
                    texts.append(delta.get("text", ""))
        return "".join(texts)

    @staticmethod
    def _extract_text_from_streaming_events(chunks: Sequence[object]) -> str:
        """Extract text from /v1/responses streaming events (object or dict)."""

        def _attr(c: object, key: str) -> object:
            val = getattr(c, key, None)
            if val is None and isinstance(c, dict):
                val = c.get(key)
            return val

        parts: Final[list[str]] = []
        for chunk in chunks:
            if _attr(chunk, "type") == "response.output_text.delta":
                delta = _attr(chunk, "delta")
                if isinstance(delta, str):
                    parts.append(delta)
            # Defense-in-depth: handle dict chat.completion.chunk format
            elif isinstance(chunk, dict) and chunk.get("object") == "chat.completion.chunk":
                for choice in chunk.get("choices") or []:
                    if isinstance(choice, dict):
                        delta = choice.get("delta") or {}
                        content = delta.get("content")
                        if isinstance(content, str):
                            parts.append(content)
        # Fallback: response.output_text.done carries full text if no deltas captured
        if not parts:
            for chunk in chunks:
                if _attr(chunk, "type") == "response.output_text.done":
                    text = _attr(chunk, "text")
                    if isinstance(text, str):
                        parts.append(text)
        return "".join(parts)

    async def _scan_raw_streaming_text(self, text: str, request_data: dict[str, object], start_time: datetime) -> None:
        """Scan text from non-ModelResponse streaming chunks. Raises HTTPException(400) on block.

        Note: response masking is not supported on raw streaming paths
        (/v1/messages, /v1/responses) because the response is raw SSE
        bytes/events that cannot be reliably reconstructed. If
        mask_response_content is configured, a warning is logged and the
        response is blocked instead. Request-side masking
        (mask_request_content) is unaffected — it runs in async_pre_call_hook
        before streaming begins.
        """
        if not text or not text.strip():
            return

        metadata: Final = self._prepare_metadata_from_request(request_data)
        scan_result: Final = await self._call_panw_api(
            content=text,
            is_response=True,
            metadata=metadata,
            call_id=request_data.get("litellm_call_id"),
        )
        if scan_result.get("_is_transient") or scan_result.get("_always_block"):
            self._handle_api_error_with_logging(
                scan_result,
                request_data,
                start_time,
                is_response=True,
                event_type=GuardrailEventHooks.post_call,
            )
            return  # _always_block raises inside; transient errors fail-open here
        action: Final = scan_result.get("action", "block")
        if action != "allow":
            masked_text: Final = self._get_masked_text(scan_result, is_response=True)
            if masked_text and self.mask_response_content:
                verbose_proxy_logger.warning(
                    "PANW Prisma AIRS: mask_response_content is configured but "
                    "cannot be applied to raw streaming responses (/v1/messages "
                    "or /v1/responses). Blocking response instead."
                )
            raise HTTPException(
                status_code=400,
                detail=self._build_error_detail(scan_result, is_response=True),
            )
        # Success logging + observability header
        end_time: Final = datetime.now()
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_provider=self._PROVIDER_NAME,
            guardrail_json_response=scan_result,
            request_data=request_data,
            guardrail_status="success",
            start_time=start_time.timestamp(),
            end_time=end_time.timestamp(),
            duration=(end_time - start_time).total_seconds(),
            event_type=GuardrailEventHooks.post_call,
        )
        add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name=self.guardrail_name)
        self._record_scan_id(request_data, scan_result, GuardrailEventHooks.post_call)

    def _check_and_mark_scanned(self, data: dict, scan_type: str) -> bool:
        """
        Check if request has already been scanned and mark it as scanned.

        Args:
            data: Request data dictionary
            scan_type: Type of scan ('pre', 'post', 'streaming')

        Returns:
            True if already scanned (should skip), False if needs scanning
        """
        call_id = data.get("litellm_call_id")
        if not call_id:
            call_id = str(uuid.uuid4())
            data["litellm_call_id"] = call_id
            verbose_proxy_logger.warning(
                "PANW Prisma AIRS: litellm_call_id missing from request data, synthesized %s for %s scan deduplication",
                call_id,
                scan_type,
            )

        scan_key: Final = f"_panw_{scan_type}_scanned_{call_id}"
        litellm_metadata: Final = data.setdefault("litellm_metadata", {})

        if litellm_metadata.get(scan_key):
            verbose_proxy_logger.debug("PANW Prisma AIRS: Skipping duplicate %s-call scan", scan_type)
            return True  # Already scanned

        litellm_metadata[scan_key] = True
        return False  # Needs scanning

    def _extract_prompt_from_request(self, data: dict) -> str:
        """
        Extract prompt text from request data.

        Handles both chat completion (messages) and text completion (prompt) formats.

        Args:
            data: Request data dictionary

        Returns:
            Extracted prompt text, or empty string if not found
        """
        # Extract from messages (chat completion)
        messages: Final = data.get("messages", [])
        prompt_text = self._extract_text_from_messages(messages)

        # Fallback to prompt field for text completion requests
        if not prompt_text:
            prompt_value: Final = data.get("prompt")
            if isinstance(prompt_value, str):
                prompt_text = prompt_value
            elif isinstance(prompt_value, list):
                # Handle list of prompts (batch text completion)
                prompt_text = " ".join(str(p) for p in prompt_value if p)
            else:
                prompt_text = ""

        return prompt_text

    @log_guardrail_information
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, Any],
        call_type: CallTypesLiteral,
    ) -> dict[str, object] | None:
        """
        Pre-call hook to scan user prompts before sending to LLM.

        Raises HTTPException if content should be blocked.
        """
        verbose_proxy_logger.info("PANW Prisma AIRS: Running pre-call prompt scan")

        # Check if guardrail should run for this request
        event_type: Final[GuardrailEventHooks] = GuardrailEventHooks.pre_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            return data

        # Prevent duplicate scans by checking if already processed
        if self._check_and_mark_scanned(data, "pre"):
            return data

        try:
            start_time: Final = datetime.now()

            # Extract prompt text from request
            prompt_text: Final = self._extract_prompt_from_request(data)
            messages: Final = data.get("messages", [])  # Keep for masking operations

            if not prompt_text:
                verbose_proxy_logger.warning(
                    "PANW Prisma AIRS: No user prompt found in request (checked 'messages' and 'prompt' fields)"
                )
                return None

            # Prepare metadata - include user's metadata for profile override
            metadata: Final = self._prepare_metadata_from_request(data)

            # Scan prompt with PANW Prisma AIRS
            scan_result: Final = await self._call_panw_api(
                content=prompt_text,
                is_response=False,
                metadata=metadata,
                call_id=data.get("litellm_call_id"),
            )

            if scan_result.get("_is_transient") or scan_result.get("_always_block"):
                return self._handle_api_error_with_logging(
                    scan_result,
                    data,
                    start_time,
                    is_response=False,
                    event_type=GuardrailEventHooks.pre_call,
                )

            end_time: Final = datetime.now()
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_provider=self._PROVIDER_NAME,
                guardrail_json_response=scan_result,
                request_data=data,
                guardrail_status=("success" if scan_result.get("action") == "allow" else "guardrail_intervened"),
                start_time=start_time.timestamp(),
                end_time=end_time.timestamp(),
                duration=(end_time - start_time).total_seconds(),
                event_type=GuardrailEventHooks.pre_call,
            )
            self._record_scan_id(data, scan_result, GuardrailEventHooks.pre_call)

            action: Final = scan_result.get("action", "block")
            category: Final = scan_result.get("category", "unknown")
            masked_text: Final = self._get_masked_text(scan_result, is_response=False)

            # If action is "allow", apply masking if available and allow through
            if action == "allow":
                if masked_text:
                    if messages:
                        data["messages"] = self._apply_masking_to_messages(messages, masked_text)
                    elif "prompt" in data:
                        data["prompt"] = masked_text
                    verbose_proxy_logger.info("PANW Prisma AIRS: Prompt allowed with masking (Category: %s)", category)
                else:
                    verbose_proxy_logger.info("PANW Prisma AIRS: Prompt allowed (Category: %s)", category)
                add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
                return None

            # Action is "block" - check if we should mask instead of blocking
            if masked_text and self.mask_request_content:
                if messages:
                    data["messages"] = self._apply_masking_to_messages(messages, masked_text)
                elif "prompt" in data:
                    data["prompt"] = masked_text
                verbose_proxy_logger.warning(
                    "PANW Prisma AIRS: Prompt blocked but masked instead (mask_request_content=True)"
                )
                add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
                return None

            # Block the request
            error_detail: Final = self._build_error_detail(scan_result, is_response=False)
            verbose_proxy_logger.warning("PANW Prisma AIRS: %s", error_detail["error"]["message"])
            raise HTTPException(status_code=400, detail=error_detail)

        except HTTPException:
            raise
        except Exception as e:
            verbose_proxy_logger.error("PANW Prisma AIRS scan failed: %s", e)
            raise HTTPException(
                status_code=500,
                detail={
                    "error": {
                        "message": "Security scan failed - request blocked for safety",
                        "type": "guardrail_scan_error",
                        "code": "panw_prisma_airs_scan_failed",
                        "guardrail": self.guardrail_name,
                    }
                },
            )

    @log_guardrail_information
    async def async_post_call_success_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        response: object,
    ) -> object:
        """
        Post-call hook to scan LLM responses before returning to user.

        Raises HTTPException if response should be blocked.
        """
        # Only process ModelResponse objects
        if not isinstance(response, ModelResponse):
            return response

        verbose_proxy_logger.info("PANW Prisma AIRS: Running post-call response scan")

        # Check if guardrail should run for this request
        event_type: Final[GuardrailEventHooks] = GuardrailEventHooks.post_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            return response

        # Prevent duplicate scans by checking if already processed
        if self._check_and_mark_scanned(data, "post"):
            return response

        try:
            start_time: Final = datetime.now()

            # Extract response text
            response_text: Final = self._extract_response_text(response)

            if not response_text:
                verbose_proxy_logger.warning("PANW Prisma AIRS: No response content found to scan")
                return response

            # Prepare metadata - include user's metadata for profile override
            metadata: Final = self._prepare_metadata_from_request(data)

            # Scan response with PANW Prisma AIRS
            scan_result: Final = await self._call_panw_api(
                content=response_text,
                is_response=True,
                metadata=metadata,
                call_id=data.get("litellm_call_id"),
            )

            if scan_result.get("_is_transient") or scan_result.get("_always_block"):
                self._handle_api_error_with_logging(
                    scan_result,
                    data,
                    start_time,
                    is_response=True,
                    event_type=GuardrailEventHooks.post_call,
                )
                return response

            end_time: Final = datetime.now()
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_provider=self._PROVIDER_NAME,
                guardrail_json_response=scan_result,
                request_data=data,
                guardrail_status=("success" if scan_result.get("action") == "allow" else "guardrail_intervened"),
                start_time=start_time.timestamp(),
                end_time=end_time.timestamp(),
                duration=(end_time - start_time).total_seconds(),
                event_type=GuardrailEventHooks.post_call,
            )
            self._record_scan_id(data, scan_result, GuardrailEventHooks.post_call)

            action: Final = scan_result.get("action", "block")
            category: Final = scan_result.get("category", "unknown")
            masked_text: Final = self._get_masked_text(scan_result, is_response=True)

            # If action is "allow", apply masking if available and allow through
            if action == "allow":
                if masked_text:
                    self._apply_masking_to_response(response, masked_text)
                    verbose_proxy_logger.info(
                        "PANW Prisma AIRS: Response allowed with masking (Category: %s)", category
                    )
                else:
                    verbose_proxy_logger.info("PANW Prisma AIRS: Response allowed (Category: %s)", category)
                add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
                return response

            # Action is "block" - check if we should mask instead of blocking
            if masked_text and self.mask_response_content:
                self._apply_masking_to_response(response, masked_text)
                verbose_proxy_logger.warning(
                    "PANW Prisma AIRS: Response blocked but masked instead (mask_response_content=True)"
                )
                add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
                return response

            # Block the response
            error_detail: Final = self._build_error_detail(scan_result, is_response=True)
            verbose_proxy_logger.warning("PANW Prisma AIRS: %s", error_detail["error"]["message"])
            raise HTTPException(status_code=400, detail=error_detail)

        except HTTPException:
            raise
        except Exception as e:
            verbose_proxy_logger.error("PANW Prisma AIRS scan failed: %s", e)
            raise HTTPException(
                status_code=500,
                detail={
                    "error": {
                        "message": "Security scan failed - response blocked for safety",
                        "type": "guardrail_scan_error",
                        "code": "panw_prisma_airs_scan_failed",
                        "guardrail": self.guardrail_name,
                    }
                },
            )

    async def _scan_and_process_streaming_response(
        self,
        assembled_model_response: ModelResponse,
        request_data: dict[str, object],
        start_time: datetime,
    ) -> tuple[bool, ModelResponse, Mapping[str, object]]:
        """
        Scan assembled streaming response and apply masking if needed.
        Returns (content_was_modified, response, scan_result).
        """
        content_was_modified = False
        response_text: Final = self._extract_response_text(assembled_model_response)

        if not response_text or not response_text.strip():
            verbose_proxy_logger.info("PANW Prisma AIRS: No content to scan in streaming response")
            return (
                content_was_modified,
                assembled_model_response,
                {"action": "allow", "category": "no_content"},
            )

        # Prepare metadata - include user's metadata for profile override
        metadata: Final = self._prepare_metadata_from_request(request_data)

        scan_result: Final = await self._call_panw_api(
            content=response_text,
            is_response=True,
            metadata=metadata,
            call_id=request_data.get("litellm_call_id"),
        )

        # Early return for transient/always-block results — let the
        # streaming iterator hook handle fallback_on_error semantics.
        if scan_result.get("_is_transient") or scan_result.get("_always_block"):
            return (content_was_modified, assembled_model_response, scan_result)

        action: Final = scan_result.get("action", "block")
        category: Final = scan_result.get("category", "unknown")
        masked_text: Final = self._get_masked_text(scan_result, is_response=True)

        # Handle scan results
        if action == "allow":
            if masked_text:
                self._apply_masking_to_response(assembled_model_response, masked_text)
                content_was_modified = True
                verbose_proxy_logger.info(
                    "PANW Prisma AIRS: Streaming response allowed with masking (Category: %s)", category
                )
            else:
                verbose_proxy_logger.info("PANW Prisma AIRS: Streaming response allowed (Category: %s)", category)
        elif masked_text and self.mask_response_content:
            self._apply_masking_to_response(assembled_model_response, masked_text)
            content_was_modified = True
            verbose_proxy_logger.warning(
                "PANW Prisma AIRS: Streaming response blocked but masked instead (mask_response_content=True)"
            )
        else:
            error_detail: Final = self._build_error_detail(scan_result, is_response=True)
            verbose_proxy_logger.warning("PANW Prisma AIRS: %s", error_detail["error"]["message"])
            raise HTTPException(status_code=400, detail=error_detail)

        return content_was_modified, assembled_model_response, scan_result

    @log_guardrail_information
    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterable[object],
        request_data: dict[str, object],
    ) -> AsyncGenerator[object, None]:
        """
        Process streaming response chunks and scan the assembled response.
        """
        from litellm.llms.base_llm.base_model_iterator import MockResponseIterator
        from litellm.main import stream_chunk_builder

        # Check if guardrail should run for this request

        if not self.should_run_guardrail(data=request_data, event_type=GuardrailEventHooks.post_call):
            async for chunk in response:
                yield chunk
            return

        # Prevent duplicate scans by checking if already processed
        if self._check_and_mark_scanned(request_data, "streaming"):
            async for chunk in response:
                yield chunk
            return

        verbose_proxy_logger.info("PANW Prisma AIRS: Running post-call streaming scan")

        all_chunks: Final = []
        content_was_modified = False

        try:
            start_time: Final = datetime.now()

            # Collect all chunks
            async for chunk in response:
                all_chunks.append(chunk)

            # Handle /v1/messages streaming: chunks are raw bytes (Anthropic SSE)
            if all_chunks and isinstance(all_chunks[0], bytes):
                text = self._extract_text_from_sse_bytes(all_chunks)
                await self._scan_raw_streaming_text(text, request_data, start_time)
                for chunk in all_chunks:
                    yield chunk
                return

            # Handle /v1/responses streaming: chunks are Pydantic events (not ModelResponse/ModelResponseStream)
            if all_chunks and not isinstance(all_chunks[0], (ModelResponse, ModelResponseStream)):
                text = self._extract_text_from_streaming_events(all_chunks)
                await self._scan_raw_streaming_text(text, request_data, start_time)
                for chunk in all_chunks:
                    yield chunk
                return

            # Assemble complete response from chunks
            assembled_model_response = stream_chunk_builder(chunks=all_chunks)

            if isinstance(assembled_model_response, ModelResponse):
                # Scan and process the assembled response
                (
                    content_was_modified,
                    assembled_model_response,
                    scan_result,
                ) = await self._scan_and_process_streaming_response(assembled_model_response, request_data, start_time)

                if scan_result.get("_is_transient") or scan_result.get("_always_block"):
                    self._handle_api_error_with_logging(
                        scan_result,
                        request_data,
                        start_time,
                        is_response=True,
                        event_type=GuardrailEventHooks.post_call,
                    )
                    # Control only reaches here for _is_transient errors with
                    # fallback_on_error="allow"; _always_block and fail-closed
                    # paths raise inside _handle_api_error_with_logging above.
                    for chunk in all_chunks:
                        yield chunk
                    return

                end_time: Final = datetime.now()
                self.add_standard_logging_guardrail_information_to_request_data(
                    guardrail_provider=self._PROVIDER_NAME,
                    guardrail_json_response=scan_result,
                    request_data=request_data,
                    guardrail_status=("success" if scan_result.get("action") == "allow" else "guardrail_intervened"),
                    start_time=start_time.timestamp(),
                    end_time=end_time.timestamp(),
                    duration=(end_time - start_time).total_seconds(),
                    event_type=GuardrailEventHooks.post_call,
                )
                self._record_scan_id(request_data, scan_result, GuardrailEventHooks.post_call)

                # Add guardrail to applied guardrails header for observability
                add_guardrail_to_applied_guardrails_header(
                    request_data=request_data, guardrail_name=self.guardrail_name
                )

                # Only use MockResponseIterator if content was modified
                # Otherwise, yield original chunks to preserve streaming behavior
                if content_was_modified:
                    mock_response: Final = MockResponseIterator(model_response=assembled_model_response)
                    async for chunk in mock_response:
                        yield chunk
                else:
                    for chunk in all_chunks:
                        yield chunk
            else:
                # stream_chunk_builder returned None; yield original chunks unmodified
                for chunk in all_chunks:
                    yield chunk

        except HTTPException as e:
            # Yield error as SSE event so create_response() detects it and
            # returns a proper JSON error response with the correct status code.
            # (Raising from a generator hits create_response's generic except → 500.)
            detail: Final = e.detail if isinstance(e.detail, dict) else {"message": str(e.detail)}
            error_obj: Final[dict[str, object]] = dict(detail.get("error", detail))
            error_obj["code"] = e.status_code
            yield f"data: {json.dumps({'error': error_obj})}\n\n"
        except Exception as e:
            verbose_proxy_logger.error("PANW Prisma AIRS streaming error: %s", e)
            yield f"data: {json.dumps({'error': {'message': 'Security scan failed - streaming response blocked for safety', 'type': 'guardrail_scan_error', 'code': 500, 'guardrail': self.guardrail_name}})}\n\n"

    async def _scan_tool_calls_for_guardrail(
        self,
        tool_calls: Sequence[ToolCallLike],
        is_response: bool,
        metadata: Mapping[str, object],
        call_id: object,
        request_data: dict[str, object],
        start_time: datetime,
    ) -> None:
        """Scan tool calls with allow/block/mask treatment (in-place modification).

        Tool name and arguments go out as plain prompt/response text, newline separated:
        the AIRS ``tool_event`` schema only accepts ``ecosystem: "mcp"``, which
        OpenAI-format tool calls are not. A name-only call is still scanned so
        tool-name policies keep firing on empty arguments.
        """
        for tool_call in tool_calls:
            tool_name, args_text = self._get_tool_call_function(tool_call)
            scanned_args = args_text if args_text and args_text.strip() else None
            scan_text = "\n".join(part for part in (tool_name, scanned_args) if part)
            if not scan_text.strip():
                continue

            scan_result = await self._call_panw_api(
                content=scan_text,
                is_response=is_response,
                metadata=metadata,
                call_id=call_id,
            )

            if scan_result.get("_is_transient") or scan_result.get("_always_block"):
                event_type = GuardrailEventHooks.post_call if is_response else GuardrailEventHooks.pre_call
                self._handle_api_error_with_logging(
                    scan_result=scan_result,
                    data=request_data,
                    start_time=start_time,
                    event_type=event_type,
                    is_response=is_response,
                )
                continue

            self._record_scan_id(
                request_data,
                scan_result,
                GuardrailEventHooks.post_call if is_response else GuardrailEventHooks.pre_call,
            )

            action = scan_result.get("action", "block")
            masked_args = self._masked_tool_call_arguments(
                self._get_masked_text(scan_result, is_response=is_response),
                scanned_name=bool(tool_name),
                scanned_args=scanned_args,
            )

            if action == "allow":
                if masked_args:
                    self._set_tool_call_arguments(tool_call, masked_args)
            elif masked_args and (
                (is_response and self.mask_response_content) or (not is_response and self.mask_request_content)
            ):
                self._set_tool_call_arguments(tool_call, masked_args)
            else:
                # Tool calls now go out as ordinary prompt/response text, so a
                # response-side scan reports the model's arguments under
                # response_masked_data, which _CLIENT_HIDDEN_SCAN_FIELDS withholds
                # unless include_masked_response_on_block is on. prompt_masked_data is
                # the caller's own input again and must keep reaching them -- it is one
                # of the fields LIT-5638 asks for.
                error_detail = self._build_error_detail(scan_result, is_response=is_response)
                raise HTTPException(status_code=400, detail=error_detail)

    @staticmethod
    def _masked_tool_call_arguments(
        masked_text: str | None,
        *,
        scanned_name: bool,
        scanned_args: str | None,
    ) -> str | None:
        """Recover the arguments slice of a masked scan, or None when it cannot be applied."""
        if masked_text is None or scanned_args is None:
            return None
        if not scanned_name:
            return masked_text
        _, separator, masked_args = masked_text.partition("\n")
        return masked_args if separator else None

    @staticmethod
    def _get_tool_call_function(tool_call: ToolCallLike) -> tuple[str | None, str | None]:
        """Read a tool call's function name and arguments; (None, None) for non-function shapes."""
        try:
            parsed: Final = _ToolCallSlice.model_validate(tool_call, from_attributes=True)
        except ValidationError:
            return (None, None)
        if parsed.function is None:
            return (None, None)
        return (parsed.function.name, parsed.function.arguments)

    @staticmethod
    def _set_tool_call_arguments(tool_call: ToolCallLike, masked_text: str) -> None:
        """Set masked text on the function arguments of a call that _get_tool_call_function accepted."""
        if isinstance(tool_call, dict):
            tool_call["function"]["arguments"] = masked_text
            return
        if isinstance(tool_call, ChatCompletionMessageCustomToolCall | ChatCompletionDeltaCustomToolCall):
            return
        tool_call.function.arguments = masked_text

    @staticmethod
    def _is_anthropic_request(
        request_data: Mapping[str, object],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> bool:
        """Detect if the current request is an Anthropic /v1/messages call."""
        if logging_obj:
            call_type: Final = getattr(logging_obj, "call_type", None)
            if call_type in (
                CallTypes.anthropic_messages.value,
                CallTypes.anthropic_messages,
            ):
                return True
        psr: Final = request_data.get("proxy_server_request") or {}
        if not isinstance(psr, dict):
            return False
        url: Final = psr.get("url") or ""
        if not isinstance(url, str):
            return False
        # Match exact path segments, not substring (avoid matching e.g. /v1/messages_batch)
        path: Final = urlparse(url).path.rstrip("/")
        if path.endswith("/v1/messages"):
            return True
        return False

    def _use_latest_user_only(
        self,
        request_data: Mapping[str, object],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> bool:
        """Resolve whether to scan only the latest user/developer message.

        - Flag explicitly True/False: respect it for every request shape,
          matching the bedrock guardrail's semantics for the same flag
        - Flag None (not set): True for Anthropic /v1/messages requests, False otherwise
        """
        if self.experimental_use_latest_role_message_only is not None:
            return self.experimental_use_latest_role_message_only
        return self._is_anthropic_request(request_data, logging_obj)

    @staticmethod
    def _message_texts(message: AllMessageValues) -> tuple[str, ...]:
        """Text entries the framework flattens out of one structured message."""
        return message_slot_texts(message)

    @classmethod
    def _text_source_message_indices(
        cls,
        texts: Sequence[str],
        messages: Sequence[AllMessageValues],
    ) -> tuple[int, ...] | None:
        """Map every ``texts`` entry to the index of the structured message it was flattened from.

        A message's texts are consumed only when they sit at the running position of
        ``texts``; messages the translation handler added without a counterpart in
        ``texts`` (Responses ``function_call_output``, ``reasoning``) are skipped. The walk
        runs front-to-back and back-to-front and both must agree, so an added message whose
        text happens to equal a neighbouring real message's text cannot steal that text's
        attribution. Returns None otherwise.
        """
        runs: Final = tuple(cls._message_texts(message) for message in messages)

        def walk(ordered_runs: Sequence[tuple[str, ...]], ordered_texts: Sequence[str]) -> tuple[int, ...]:
            def consume(sources: tuple[int, ...], item: tuple[int, tuple[str, ...]]) -> tuple[int, ...]:
                position, run = item
                start: Final = len(sources)
                if run and tuple(ordered_texts[start : start + len(run)]) == run:
                    return sources + (position,) * len(run)
                return sources

            return functools.reduce(consume, enumerate(ordered_runs), ())

        forward: Final = walk(runs, texts)
        last: Final = len(runs) - 1
        backward: Final = tuple(
            last - position for position in walk(tuple(run[::-1] for run in runs[::-1]), texts[::-1])[::-1]
        )
        return forward if len(forward) == len(texts) and forward == backward else None

    @staticmethod
    def _reasoning_item_text_indices(
        texts: Sequence[str],
        request_data: Mapping[str, object],
        *,
        skip_system: bool,
        skip_tool: bool,
    ) -> frozenset[int] | None:
        """Return the ``texts`` indices flattened from Responses ``reasoning`` input items.

        The Responses translation handler gives those model-authored items the default
        ``user`` role, so the latest-turn selection must not mistake one for a human turn.
        Empty for requests without a Responses ``input`` item list; None when the raw items
        (after the leading ``instructions`` text, both minus whatever ``skip_system`` and ``skip_tool`` drop)
        do not account for every entry of ``texts``.
        """
        try:
            raw_input: Final = _RESPONSES_INPUT.validate_python(request_data.get("input"))
        except ValidationError:
            return None
        if not isinstance(raw_input, tuple):
            return frozenset()
        offset: Final = 0 if scannable_instructions(request_data, skip_system=skip_system) is None else 1
        counts: Final = tuple(item.text_count(skip_system=skip_system, skip_tool=skip_tool) for item in raw_input)
        if offset + sum(counts) != len(texts):
            return None
        starts: Final = itertools.accumulate(counts, initial=offset)
        return frozenset(
            text_idx
            for item, count, start in zip(raw_input, counts, starts)
            if item.type == "reasoning"
            for text_idx in range(start, start + count)
        )

    def _get_latest_user_text_indices(
        self,
        texts: Sequence[str],
        messages: Sequence[AllMessageValues],
        request_data: Mapping[str, object],
    ) -> frozenset[int] | None:
        """Return text indices belonging to only the latest scannable human-authored (user or developer) message.

        The latest user/developer message is chosen from ``messages`` itself, so a latest turn
        without text (image only) yields an empty set rather than promoting an earlier turn.
        Messages flattened from Responses ``reasoning`` items are never that turn.
        Returns None when ``texts`` cannot be aligned with ``messages`` or ``request_data``, no
        user/developer message exists, or the latest one carries text that never reached
        ``texts`` (safety fallback to the role-filter scan).
        """
        sources: Final = self._text_source_message_indices(texts, messages)
        if sources is None:
            return None
        reasoning: Final = self._reasoning_item_text_indices(
            texts,
            request_data,
            skip_system=effective_skip_system_message_for_guardrail(self),
            skip_tool=effective_skip_tool_message_for_guardrail(self),
        )
        if reasoning is None:
            return None
        reasoning_messages: Final = frozenset(sources[text_idx] for text_idx in reasoning)
        latest_human: Final = max(
            (
                idx
                for idx, message in enumerate(messages)
                if idx not in reasoning_messages and message.get("role") in ("user", "developer")
            ),
            default=None,
        )
        if latest_human is None:
            return None
        if latest_human not in sources and self._message_texts(messages[latest_human]):
            return None
        return frozenset(text_idx for text_idx, source in enumerate(sources) if source == latest_human)

    def supports_scan_only_tool_results(self) -> bool:
        return False

    def supports_scan_tool_descriptions_as_text(self) -> bool:
        return True

    def supports_structured_messages(self) -> bool:
        return False

    @classmethod
    def _get_scannable_text_indices(
        cls,
        texts: Sequence[str],
        structured_messages: Sequence[AllMessageValues],
    ) -> frozenset[int] | None:
        """Derive which ``texts`` indices originate from user/system/developer messages.

        Returns None when ``texts`` cannot be aligned with ``structured_messages``
        (safety fallback: scan everything).
        """
        sources: Final = cls._text_source_message_indices(texts, structured_messages)
        if sources is None:
            return None
        return frozenset(
            text_idx
            for text_idx, source in enumerate(sources)
            if structured_messages[source].get("role") in ("user", "system", "developer")
        )

    @staticmethod
    def _mcp_name_fallback(rd: dict) -> str | None:
        """Return rd['name'] only when 'arguments' or 'mcp_arguments' co-occurs (MCP shape).

        A bare 'name' key without 'arguments' is NOT an MCP request — it's a
        stray field from the chat completion body that should be ignored.
        """
        return rd.get("name") if ("arguments" in rd or "mcp_arguments" in rd) else None

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> GenericGuardrailAPIInputs:
        """
        Unified guardrail method for the apply_guardrail framework.

        Called by the UI "Test Guardrail" endpoint, UnifiedLLMGuardrails orchestrator,
        and MCP tool input scanning.
        """
        texts: Final = inputs.get("texts", [])
        is_response: Final = input_type == "response"

        # Resolve litellm_call_id: request_data first, then logging_obj fallback.
        # Post-call path reconstructs request_data as {"response": ...} without
        # litellm_call_id, but logging_obj.litellm_call_id is available.
        call_id = request_data.get("litellm_call_id")
        if not call_id and logging_obj:
            call_id = getattr(logging_obj, "litellm_call_id", None)
        if not call_id:
            # Use MCP name fallback: mcp_tool_name (canonical) or name (/mcp-rest path)
            _mcp_tool = str(request_data.get("mcp_tool_name") or self._mcp_name_fallback(request_data) or "").strip()
            if input_type == "request" and logging_obj is None and _mcp_tool:
                # Synthesize a tool-prefixed call_id for AIRS grouping.
                # Slug: lowercase, non-alphanum → "-", truncate to 40 chars.
                slug = re.sub(r"[^a-z0-9]+", "-", _mcp_tool.lower()).strip("-")[:40]
                if not slug:
                    slug = "mcp-tool"
                call_id = f"{slug}-{uuid.uuid4()}"
                request_data["litellm_call_id"] = call_id
                verbose_proxy_logger.debug(
                    "PANW Prisma AIRS: synthesized MCP tr_id=%s for tool=%s",
                    call_id,
                    _mcp_tool,
                )
            elif not request_data and logging_obj is None and input_type == "request":
                # Direct /apply_guardrail endpoint — empty request_data, no
                # logging_obj. Existing behavior: synthesize UUID.
                call_id = str(uuid.uuid4())
                request_data["litellm_call_id"] = call_id
                verbose_proxy_logger.warning(
                    "PANW Prisma AIRS: litellm_call_id missing from empty "
                    "request_data, synthesized %s (direct /apply_guardrail?)",
                    call_id,
                )
            else:
                call_id = str(uuid.uuid4())
                request_data["litellm_call_id"] = call_id
                verbose_proxy_logger.warning(
                    "PANW Prisma AIRS: litellm_call_id missing, synthesized %s (input_type=%s)",
                    call_id,
                    input_type,
                )

        # Enrich request_data with model if missing (post-call metadata loss)
        if not request_data.get("model"):
            if inputs.get("model"):
                request_data["model"] = inputs["model"]
            elif logging_obj:
                request_data["model"] = getattr(logging_obj, "model", None)

        # Enrich request_data with metadata from logging_obj (post-call metadata loss).
        # Merge: logging_obj provides the base, request_data keys win on conflict.
        if logging_obj:
            _lp: Final = (getattr(logging_obj, "model_call_details", {}) or {}).get("litellm_params", {}) or {}
            _orig_meta: Final = _lp.get("metadata") or {}
            if _orig_meta:
                existing_meta = request_data.get("metadata")
                if not isinstance(existing_meta, dict):
                    existing_meta = {}
                request_data["metadata"] = {**_orig_meta, **existing_meta}

        metadata: Final = self._prepare_metadata_from_request(request_data)
        start_time: Final = datetime.now()
        new_texts: Final[list[str]] = []

        # On request side, determine which text indices correspond to scannable
        # messages so we can skip scanning assistant/tool history text.
        scannable_indices: frozenset[int] | None = None
        if input_type == "request":
            structured_messages: Final = inputs.get("structured_messages")
            if structured_messages:
                if self._use_latest_user_only(request_data, logging_obj):
                    scannable_indices = self._get_latest_user_text_indices(texts, structured_messages, request_data)
                    if scannable_indices is not None and not scannable_indices:
                        verbose_proxy_logger.debug(
                            "PANW Prisma AIRS: latest user message has no text, so "
                            "experimental_use_latest_role_message_only leaves nothing to scan for call_id=%s",
                            call_id,
                        )
                if scannable_indices is None:
                    scannable_indices = self._get_scannable_text_indices(texts, structured_messages)
                if (
                    scannable_indices is not None
                    and not scannable_indices
                    and effective_scan_only_tool_results_for_guardrail(self)
                ):
                    verbose_proxy_logger.warning(
                        "PANW Prisma AIRS scans only user, system, and developer messages, "
                        "so scan_only_tool_results leaves nothing to scan for this request"
                    )

        for i, text in enumerate(texts):
            if not text or not text.strip():
                new_texts.append(text)
                continue

            # Skip non-user/system texts on request side
            if scannable_indices is not None and i not in scannable_indices:
                new_texts.append(text)
                continue

            scan_result = await self._call_panw_api(
                content=text,
                is_response=is_response,
                metadata=metadata,
                call_id=call_id,
            )

            # Handle API errors (transient/config)
            if scan_result.get("_is_transient") or scan_result.get("_always_block"):
                event_type = GuardrailEventHooks.post_call if is_response else GuardrailEventHooks.pre_call
                self._handle_api_error_with_logging(
                    scan_result=scan_result,
                    data=request_data,
                    start_time=start_time,
                    event_type=event_type,
                    is_response=is_response,
                )
                # If we reach here, fallback_on_error="allow"
                new_texts.append(text)
                continue

            self._record_scan_id(
                request_data,
                scan_result,
                GuardrailEventHooks.post_call if is_response else GuardrailEventHooks.pre_call,
            )

            action = scan_result.get("action", "block")
            masked_text = self._get_masked_text(scan_result, is_response=is_response)

            if action == "allow":
                new_texts.append(masked_text if masked_text else text)
            elif masked_text and (
                (is_response and self.mask_response_content) or (not is_response and self.mask_request_content)
            ):
                new_texts.append(masked_text)
            else:
                error_detail = self._build_error_detail(scan_result, is_response=is_response)
                raise HTTPException(status_code=400, detail=error_detail)

        # Scan tool call arguments — same masking policy as texts.
        # In-place modifications propagate for pre-call and OpenAI post-call.
        # Anthropic post-call drops tool_call modifications (framework limitation).
        tool_calls: Final = inputs.get("tool_calls", [])
        if tool_calls:
            await self._scan_tool_calls_for_guardrail(
                tool_calls=tool_calls,
                is_response=is_response,
                metadata=metadata,
                call_id=call_id,
                request_data=request_data,
                start_time=start_time,
            )

        # MCP REST tool invocation scan (request-side only).
        # When an MCP tool is being invoked via /mcp-rest/tools/call, the
        # proxy sets mcp_tool_name (and optional mcp_arguments) on request_data.
        # We send a tool_event so AIRS can apply tool-aware policies.
        # REST MCP path sets "name"/"arguments"; canonical keys are
        # "mcp_tool_name"/"mcp_arguments". Check canonical first, then fallback.
        mcp_tool_name: Final = request_data.get("mcp_tool_name") or self._mcp_name_fallback(request_data)
        if mcp_tool_name and input_type == "request":
            mcp_tool_metadata: Final = {
                "ecosystem": "mcp",
                "method": "tools/call",
                "server_name": self._get_mcp_server_name(request_data, mcp_tool_name),
                "tool_invoked": mcp_tool_name,
            }
            mcp_arguments = request_data.get("mcp_arguments")
            if mcp_arguments is None:
                mcp_arguments = request_data.get("arguments")
            mcp_tool_input: Final = _mcp_tool_input(mcp_arguments)
            mcp_tool_event: Final[_AirsToolEvent] = (
                {"metadata": mcp_tool_metadata}
                if mcp_tool_input is None
                else {"metadata": mcp_tool_metadata, "input": mcp_tool_input}
            )

            mcp_scan_result: Final = await self._call_panw_api(
                tool_event=mcp_tool_event,
                metadata=metadata,
                call_id=call_id,
            )

            if mcp_scan_result.get("_is_transient") or mcp_scan_result.get("_always_block"):
                self._handle_api_error_with_logging(
                    scan_result=mcp_scan_result,
                    data=request_data,
                    start_time=start_time,
                    event_type=GuardrailEventHooks.pre_call,
                    is_response=False,
                )
                # If we reach here, fallback_on_error="allow"
            else:
                self._record_scan_id(request_data, mcp_scan_result, GuardrailEventHooks.pre_call)
                action = mcp_scan_result.get("action", "block")
                masked_text = self._get_masked_text(mcp_scan_result, is_response=False)
                if action == "allow":
                    # PANW says OK — apply PII scrubbing if present (unconditional,
                    # matching _scan_tool_calls_for_guardrail behavior).
                    if masked_text:
                        self._apply_mcp_masking(
                            request_data,
                            mcp_arguments,
                            masked_text,
                            is_blocked=False,
                        )
                elif masked_text and self.mask_request_content:
                    self._apply_mcp_masking(request_data, mcp_arguments, masked_text)
                else:
                    error_detail = self._build_error_detail(mcp_scan_result, is_response=False)
                    raise HTTPException(status_code=400, detail=error_detail)

        inputs["texts"] = new_texts
        add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name=self.guardrail_name)
        return inputs

    @staticmethod
    def get_config_model() -> "type[PanwPrismaAirsGuardrailConfigModel]":
        from litellm.types.proxy.guardrails.guardrail_hooks.panw_prisma_airs import (
            PanwPrismaAirsGuardrailConfigModel,
        )

        return PanwPrismaAirsGuardrailConfigModel

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.logging_only,
            GuardrailEventHooks.pre_mcp_call,
            GuardrailEventHooks.during_mcp_call,
            GuardrailEventHooks.post_mcp_call,
        ]
