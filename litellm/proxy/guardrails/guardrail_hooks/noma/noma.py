# +-------------------------------------------------------------+
#
#           Noma Security Guardrail Integration for LiteLLM
#                       https://noma.security
#
# +-------------------------------------------------------------+

import asyncio
import json
import os
import warnings
from collections.abc import AsyncGenerator, AsyncIterable, Coroutine, Mapping, Sequence
from datetime import datetime
from itertools import chain
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    TypeVar,
    cast,  # noqa: TID251  # a message copy with only its content parts replaced
)
from urllib.parse import urljoin

from fastapi import HTTPException
from pydantic import TypeAdapter

import litellm
from litellm import DualCache, ModelResponse
from litellm._logging import verbose_proxy_logger
from litellm.completion_extras.litellm_responses_transformation.transformation import (
    LiteLLMResponsesTransformationHandler,
)
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.core_helpers import SupportsGet, as_object_list, as_str_mapping, require_get
from litellm.llms.base_llm.base_model_iterator import MockResponseIterator
from litellm.llms.base_llm.guardrail_translation.utils import (
    message_text_fields,
    messages_with_commentary_rows,
    write_message_commentary,
)
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.main import stream_chunk_builder
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import (
    CallTypes,
    CallTypesLiteral,
    GuardrailStatus,
    ModelResponseStream,
    TextCompletionResponse,
)

# Constants
USER_ROLE: Final = "user"
ASSISTANT_ROLE: Final = "assistant"
SENSITIVE_DATA_DETECTOR_KEYS: Final[list[str]] = ["sensitiveData", "dataDetector"]

# Type aliases
MessageRole = Literal["user", "assistant"]
LLMResponse = object
_LLMResponseT = TypeVar("_LLMResponseT")
_LEGACY_NOMA_DEPRECATION_WARNED = False
_DECODED_JSON: Final = TypeAdapter(object)

if TYPE_CHECKING:
    from litellm.types.llms.openai import AllMessageValues
    from litellm.types.proxy.guardrails.guardrail_hooks.noma import NomaGuardrailConfigModel


def _reasoning_summary_texts(summary: object) -> tuple[str, ...]:
    if isinstance(summary, str):
        return (summary,) if summary else ()
    return tuple(
        text
        for part in as_object_list(summary) or ()
        if isinstance(text := (as_str_mapping(part) or {}).get("text"), str) and text
    )


def _scannable_parts(part: object) -> tuple[object, ...]:
    fields: Final = as_str_mapping(part)
    if fields is None or fields.get("type") != "reasoning" or fields.get("text"):
        return (part,)
    return tuple({"type": "text", "text": text} for text in _reasoning_summary_texts(fields.get("summary")))


def _with_reasoning_summary_as_text(message: "AllMessageValues") -> "AllMessageValues":
    fields: Final = as_str_mapping(message)
    content: Final = as_object_list(fields.get("content")) if fields is not None else None
    if fields is None or content is None:
        return message
    scannable_content: Final = tuple(chain.from_iterable(_scannable_parts(part) for part in content))
    return cast(  # cast-ok: the same message with only its reasoning parts replaced by text parts
        "AllMessageValues", {**fields, "content": list(scannable_content)}
    )


def _with_reasoning_summaries_as_text(messages: Sequence["AllMessageValues"]) -> tuple["AllMessageValues", ...]:
    """The Responses conversion drops a replayed reasoning item that has no ``text``, while a chat provider such as
    Databricks is still sent its summary, so the summary is scanned as text."""
    return tuple(_with_reasoning_summary_as_text(message) for message in messages)


class NomaBlockedMessage(HTTPException):
    """Exception raised when Noma guardrail blocks a message"""

    def __init__(self, classification_response: object):
        super().__init__(
            status_code=400,
            detail={
                "error": "Request blocked by Noma guardrail",
                "details": classification_response,
            },
        )

    def _is_result_true(self, result_obj: dict[str, object] | None) -> bool:
        """
        Check if a result object has a "result" field that is True.

        Args:
            result_obj: A dictionary that may contain a "result" field

        Returns:
            True if the "result" field exists and is True, False otherwise
        """
        if not result_obj or not isinstance(result_obj, dict):
            return False

        return result_obj.get("result") is True


class NomaGuardrail(CustomGuardrail):
    """
    Noma Security Guardrail for LiteLLM

    This guardrail integrates with Noma Security's AI-DR API to provide
    content moderation and safety checks for LLM inputs and outputs.
    """

    _DEFAULT_API_BASE = "https://api.noma.security/"
    _AIDR_ENDPOINT = "/ai-dr/v2/prompt/scan"

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.pre_mcp_call,
        ]

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        application_id: str | None = None,
        monitor_mode: bool | None = None,
        block_failures: bool | None = None,
        anonymize_input: bool | None = None,
        **kwargs,
    ):
        global _LEGACY_NOMA_DEPRECATION_WARNED
        if not _LEGACY_NOMA_DEPRECATION_WARNED:
            warnings.warn(
                "Guardrail provider 'noma' is deprecated. "
                "Please migrate to 'noma_v2'. "
                "The legacy 'noma' API will no longer be supported after March 31, 2026.",
                DeprecationWarning,
                stacklevel=2,
            )
            _LEGACY_NOMA_DEPRECATION_WARNED = True

        self.async_handler = get_async_httpx_client(llm_provider=httpxSpecialProvider.GuardrailCallback)
        self._responses_transform_handler = LiteLLMResponsesTransformationHandler()
        self.api_key = api_key or os.environ.get("NOMA_API_KEY")
        self.api_base = api_base or os.environ.get("NOMA_API_BASE", NomaGuardrail._DEFAULT_API_BASE)
        self.application_id = application_id or os.environ.get("NOMA_APPLICATION_ID")
        self.default_application_id = "litellm"

        if monitor_mode is None:
            self.monitor_mode = os.environ.get("NOMA_MONITOR_MODE", "false").lower() == "true"
        else:
            self.monitor_mode = monitor_mode

        if block_failures is None:
            self.block_failures = os.environ.get("NOMA_BLOCK_FAILURES", "true").lower() == "true"
        else:
            self.block_failures = block_failures

        if anonymize_input is None:
            self.anonymize_input = os.environ.get("NOMA_ANONYMIZE_INPUT", "false").lower() == "true"
        else:
            self.anonymize_input = anonymize_input

        kwargs.setdefault("supported_event_hooks", list(self.get_supported_event_hooks()))
        super().__init__(**kwargs)

    def _create_background_noma_check(
        self,
        coro: Coroutine[object, object, None],
    ) -> None:
        """Create a background task for Noma API calls without blocking the main flow"""
        try:
            asyncio.create_task(coro)
        except Exception as e:
            verbose_proxy_logger.error("Failed to create background Noma task: %s", e)

    async def _process_user_message_check(
        self,
        request_data: dict,
        user_auth: UserAPIKeyAuth,
        event_type: GuardrailEventHooks | None = None,
    ) -> str | None:
        """Shared logic for processing user message checks"""
        start_time: Final = datetime.now()
        extra_data: Final[dict[str, object]] = self.get_guardrail_dynamic_request_body_params(request_data)

        messages: Final = request_data.get("messages") or []
        if not messages:
            return None

        input_items, instructions = self._responses_transform_handler.convert_chat_completion_messages_to_responses_api(
            list(_with_reasoning_summaries_as_text(messages_with_commentary_rows(messages)))
        )

        if instructions:
            system_message: Final = {
                "type": "message",
                "role": "system",
                "content": [
                    {"type": "input_text", "text": instructions},
                ],
            }
            input_items.insert(0, system_message)

        if not input_items:
            return None

        payload: Final = {"input": input_items}
        response_json: Final = await self._call_noma_api(
            payload=payload,
            llm_request_id=None,
            request_data=request_data,
            user_auth=user_auth,
            extra_data=extra_data,
        )

        end_time: Final = datetime.now()
        duration: Final = (end_time - start_time).total_seconds()

        # Determine guardrail status based on response
        guardrail_status: Final = self._determine_guardrail_status(response_json)

        # Always log guardrail information for consistency
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_provider="noma",
            guardrail_json_response=response_json,
            request_data=request_data,
            guardrail_status=guardrail_status,
            start_time=start_time.timestamp(),
            end_time=end_time.timestamp(),
            duration=duration,
            event_type=event_type,
        )

        if self.monitor_mode:
            await self._handle_verdict_background(USER_ROLE, json.dumps(input_items), response_json)
            return json.dumps(input_items)

        verdict: Final = require_get(response_json)
        # Check if we should anonymize content
        if self._should_anonymize(verdict, USER_ROLE):
            anonymized_content: Final = self._extract_anonymized_content(
                verdict,  # pyright: ignore[reportArgumentType]  # main passed the raw JSON
                USER_ROLE,
            )
            if anonymized_content:
                # Replace the user message content with anonymized version
                self._replace_user_message_content(request_data, anonymized_content)
                verbose_proxy_logger.debug("Noma guardrail anonymized user message: %s", anonymized_content)
                return anonymized_content

        await self._check_verdict(USER_ROLE, json.dumps(input_items), verdict)
        return json.dumps(input_items)

    async def _process_llm_response_check(
        self,
        request_data: dict[str, object],
        response: LLMResponse,
        user_auth: UserAPIKeyAuth,
        event_type: GuardrailEventHooks | None = None,
    ) -> str | None:
        """Shared logic for processing LLM response checks"""

        if not isinstance(response, litellm.ModelResponse):
            return None

        checked_contents: Final = tuple(
            [
                await self._process_choice_check(
                    request_data, response, position, content, user_auth, event_type, field
                )
                for position, field, content in self._choice_texts(response)
            ]
        )
        return next(iter(checked_contents), None)

    @staticmethod
    def _choice_texts(response: litellm.ModelResponse) -> tuple[tuple[int, str, str], ...]:
        def fields(position: int) -> tuple[tuple[int, str, str], ...]:
            choice: Final = response.choices[position]
            if not isinstance(choice, litellm.Choices):
                return ()
            return tuple((position, field, text) for field, text in message_text_fields(choice.message))

        return tuple(chain.from_iterable(map(fields, range(len(response.choices)))))

    async def _process_choice_check(
        self,
        request_data: dict[str, object],
        response: litellm.ModelResponse,
        position: int,
        content: str,
        user_auth: UserAPIKeyAuth,
        event_type: GuardrailEventHooks | None,
        field: str = "content",
    ) -> str:
        start_time: Final = datetime.now()
        extra_data: Final[dict[str, object]] = self.get_guardrail_dynamic_request_body_params(request_data)

        payload: Final = {
            "input": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "input_text", "text": content}],
                }
            ]
        }

        response_json: Final = await self._call_noma_api(
            payload=payload,
            llm_request_id=response.id,
            request_data=request_data,
            user_auth=user_auth,
            extra_data=extra_data,
        )

        end_time: Final = datetime.now()
        duration: Final = (end_time - start_time).total_seconds()

        # Determine guardrail status based on response
        guardrail_status: Final = self._determine_guardrail_status(response_json)

        # Always log guardrail information for consistency
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_provider="noma",
            guardrail_json_response=response_json,
            request_data=request_data,
            guardrail_status=guardrail_status,
            start_time=start_time.timestamp(),
            end_time=end_time.timestamp(),
            duration=duration,
            event_type=event_type,
        )

        if self.monitor_mode:
            await self._handle_verdict_background(ASSISTANT_ROLE, json.dumps(content), response_json)
            return content

        verdict: Final = require_get(response_json)
        # Check if we should anonymize content
        if self._should_anonymize(verdict, ASSISTANT_ROLE):
            anonymized_content: Final = self._extract_anonymized_content(
                verdict,  # pyright: ignore[reportArgumentType]  # main passed the raw JSON
                ASSISTANT_ROLE,
            )
            if anonymized_content:
                # Replace the LLM response content with anonymized version
                self._replace_llm_response_content(response, anonymized_content, position, field)
                verbose_proxy_logger.debug("Noma guardrail anonymized LLM response: %s", anonymized_content)
                return anonymized_content

        await self._check_verdict(ASSISTANT_ROLE, content, verdict)
        return content

    def _determine_guardrail_status(self, response_json: object) -> GuardrailStatus:
        """
        Determine the guardrail status based on NOMA API response.

        Args:
            response_json: Response from NOMA API

        Returns:
            "success": Content allowed through with no violations
            "guardrail_intervened": Content blocked due to policy violations
            "guardrail_failed_to_respond": Technical error or API failure
        """
        try:
            # Check if we got a valid response structure
            if not isinstance(response_json, dict):
                return "guardrail_failed_to_respond"

            # Get the aggregatedScanResult from the response
            # aggregatedScanResult=True means unsafe (block), False means safe (allow)
            aggregated_scan_result: Final = response_json.get("aggregatedScanResult", False)

            # If aggregatedScanResult is False, content is safe/allowed
            if aggregated_scan_result is False:
                return "success"

            # If aggregatedScanResult is True, content is blocked/flagged
            if aggregated_scan_result is True:
                return "guardrail_intervened"

            # If aggregatedScanResult is missing or invalid, treat as failure
            return "guardrail_failed_to_respond"

        except Exception as e:
            verbose_proxy_logger.error("Error determining NOMA guardrail status: %s", e)
            return "guardrail_failed_to_respond"

    def _should_only_sensitive_data_failed(self, classification_obj: Mapping[object, object]) -> bool:
        """
        Check if only sensitive data detectors (PII, PCI, secrets) have result=true in the classification.

        Args:
            classification_obj: The prompt or response classification object from Noma API

        Returns:
            True if only sensitiveData detectors have result=true, False otherwise
        """
        if not classification_obj:
            return False

        # Track which detectors have result=true (detected violations)
        failed_detectors: Final = []
        sensitive_data_detected = False

        for key, value in classification_obj.items():
            if key in SENSITIVE_DATA_DETECTOR_KEYS and isinstance(value, dict):
                # Check if any sensitive data detector has result=true
                for data_type, data_result in value.items():
                    if self._is_result_true(data_result):
                        sensitive_data_detected = True
                        # Don't add to failed_detectors as we want to allow these

            elif isinstance(value, dict) and "result" in value:
                # Check other detectors - these should NOT have result=true
                if self._is_result_true(value):
                    failed_detectors.append(key)

            elif isinstance(value, dict):
                # Handle nested detectors
                for nested_key, nested_value in value.items():
                    if self._is_result_true(nested_value):
                        failed_detectors.append(f"{key}.{nested_key}")

        # Return True only if sensitive data was detected AND no other detectors have result=true
        return sensitive_data_detected and len(failed_detectors) == 0

    def _extract_anonymized_content(self, response_json: Mapping, message_type: MessageRole) -> str | None:
        """
        Extract anonymized content from Noma API response.

        Args:
            response_json: The full response from Noma API
            message_type: Either 'user' or 'assistant' to determine which content to extract

        Returns:
            The anonymized content string if available, None otherwise
        """
        # Extract from new scanResult structure
        scan_result: Final = response_json.get("scanResult", [])
        if not scan_result:
            return None

        # Find the scan result matching the message type (role)
        for result_item in scan_result:
            if result_item.get("role") == message_type:
                return result_item.get("results", {}).get("anonymizedContent", {}).get("anonymized", "")

        return None

    def _should_anonymize(self, response_json: SupportsGet, message_type: MessageRole) -> bool:
        """
        Determine if content should be anonymized based on Noma API response.

        Logic:
        - If aggregatedScanResult=False: Content is safe, anonymize if anonymized version exists
        - If aggregatedScanResult=True: Check if only sensitiveData detectors have result=True
          - If yes: Anonymize
          - If no: Block (other violations detected)

        Args:
            response_json: The full response from Noma API
            message_type: Either 'user' or 'assistant' to determine which classification to check

        Returns:
            True if content should be anonymized, False if it should be blocked
        """
        # Only anonymize in blocking mode when anonymize_input is enabled
        if self.monitor_mode or not self.anonymize_input:
            return False

        # aggregatedScanResult=False means safe, True means unsafe
        aggregated_scan_result: Final = response_json.get("aggregatedScanResult", False)

        # If aggregatedScanResult is False, content is safe - anonymize if available
        if not aggregated_scan_result:
            return True

        # If aggregatedScanResult is True (unsafe), check if only sensitive data detectors triggered
        scan_result: Final = response_json.get("scanResult", [])
        if not scan_result:
            return False

        if not isinstance(scan_result, list) or len(scan_result) == 0:
            return False

        for result_item in scan_result:
            if result_item.get("role") == message_type:
                return self._should_only_sensitive_data_failed(result_item.get("results", {}))

        return False

    def _is_result_true(self, result_obj: dict[str, object] | None) -> bool:
        """
        Check if a result object has a "result" field that is True.

        Args:
            result_obj: A dictionary that may contain a "result" field

        Returns:
            True if the "result" field exists and is True, False otherwise
        """
        if not result_obj or not isinstance(result_obj, dict):
            return False

        return result_obj.get("result") is True

    def _replace_user_message_content(self, request_data: dict, anonymized_content: str):
        """
        Replace the user message content in request data with anonymized version.

        Args:
            request_data: The original request data
            anonymized_content: The anonymized content to replace with
        """
        messages: Final = request_data.get("messages", [])
        if not messages:
            return

        # Find and replace the last user message
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == USER_ROLE:
                messages[i]["content"] = anonymized_content
                break

    def _replace_llm_response_content(
        self, response: LLMResponse, anonymized_content: str, position: int, field: str = "content"
    ) -> None:
        if not isinstance(response, litellm.ModelResponse):
            return

        choice: Final = response.choices[position]
        if isinstance(choice, litellm.Choices):
            if field == "commentary":
                write_message_commentary(choice.message, anonymized_content)
            else:
                choice.message.content = anonymized_content

    async def _check_user_message_background(
        self,
        request_data: dict[str, object],
        user_auth: UserAPIKeyAuth,
    ) -> None:
        """Check user message in background for monitor mode - non-blocking"""
        try:
            await self._process_user_message_check(request_data, user_auth)
        except Exception as e:
            verbose_proxy_logger.error("Noma background user message check failed: %s", e)

    async def _check_llm_response_background(
        self,
        request_data: dict[str, object],
        response: LLMResponse,
        user_auth: UserAPIKeyAuth,
    ) -> None:
        """Check LLM response in background for monitor mode - non-blocking"""
        try:
            await self._process_llm_response_check(request_data, response, user_auth)
        except Exception as e:
            verbose_proxy_logger.error("Noma background response check failed: %s", e)

    async def _handle_verdict_background(
        self,
        type: MessageRole,
        message: str,
        response_json: object,
    ) -> None:
        """Handle aggregatedScanResult from Noma API in background - logging only, never blocks
        aggregatedScanResult=True means unsafe, False means safe
        """
        try:
            # aggregatedScanResult=True means blocked, False means allowed
            aggregated_scan_result: Final = require_get(response_json).get("aggregatedScanResult", False)

            if aggregated_scan_result:  # True = unsafe
                msg = f"Noma guardrail blocked {type} message: {message}"
                verbose_proxy_logger.warning(msg)
            else:  # False = safe
                msg = f"Noma guardrail allowed {type} message: {message}"
                verbose_proxy_logger.info(msg)
        except Exception as e:
            verbose_proxy_logger.error("Noma background verdict handling failed: %s", e)

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: CallTypesLiteral,
    ) -> Exception | str | dict[str, object] | None:
        verbose_proxy_logger.debug("Running Noma pre-call hook")

        event_type = GuardrailEventHooks.pre_call
        if call_type == CallTypes.call_mcp_tool.value:
            event_type = GuardrailEventHooks.pre_mcp_call

        if self.should_run_guardrail(data=data, event_type=event_type) is False:
            return data

        # In monitor mode, run Noma check in background and return immediately
        if self.monitor_mode:
            try:
                self._create_background_noma_check(self._check_user_message_background(data, user_api_key_dict))
            except Exception as e:
                verbose_proxy_logger.error("Failed to start background Noma pre-call check: %s", e)
            return data

        try:
            return await self._check_user_message(data, user_api_key_dict, GuardrailEventHooks.pre_call)
        except NomaBlockedMessage:
            # Blocked requests were already logged in _process_user_message_check with "blocked" status
            raise
        except Exception as e:
            # Log technical failures
            from datetime import datetime

            start_time: Final = datetime.now()
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_provider="noma",
                guardrail_json_response=str(e),
                request_data=data,
                guardrail_status="guardrail_failed_to_respond",
                start_time=start_time.timestamp(),
                end_time=start_time.timestamp(),
                duration=0.0,
                event_type=GuardrailEventHooks.pre_call,
            )

            verbose_proxy_logger.error("Noma pre-call hook failed: %s", e)

            if self.block_failures:
                raise
            return data

    async def async_moderation_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        call_type: CallTypesLiteral,
    ) -> Exception | str | dict[str, object] | None:
        event_type: GuardrailEventHooks = GuardrailEventHooks.during_call
        if call_type == CallTypes.call_mcp_tool.value:
            event_type = GuardrailEventHooks.pre_mcp_call

        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            return data

        # In monitor mode, run Noma check in background and return immediately
        if self.monitor_mode:
            try:
                self._create_background_noma_check(self._check_user_message_background(data, user_api_key_dict))
            except Exception as e:
                verbose_proxy_logger.error("Failed to start background Noma moderation check: %s", e)
            return data

        try:
            return await self._check_user_message(data, user_api_key_dict, GuardrailEventHooks.during_call)
        except NomaBlockedMessage:
            # Blocked requests were already logged in _process_user_message_check with "blocked" status
            raise
        except Exception as e:
            # Log technical failures
            from datetime import datetime

            start_time: Final = datetime.now()
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_provider="noma",
                guardrail_json_response=str(e),
                request_data=data,
                guardrail_status="guardrail_failed_to_respond",
                start_time=start_time.timestamp(),
                end_time=start_time.timestamp(),
                duration=0.0,
                event_type=GuardrailEventHooks.during_call,
            )

            verbose_proxy_logger.error("Noma moderation hook failed: %s", e)

            if self.block_failures:
                raise
            return data

    async def async_post_call_success_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        response: LLMResponse,
    ):
        event_type: Final[GuardrailEventHooks] = GuardrailEventHooks.post_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            return response

        # In monitor mode, run Noma check in background and return immediately
        if self.monitor_mode:
            try:
                self._create_background_noma_check(
                    self._check_llm_response_background(data, response, user_api_key_dict)
                )
            except Exception as e:
                verbose_proxy_logger.error("Failed to start background Noma post-call check: %s", e)
            return response

        try:
            return await self._check_llm_response(data, response, user_api_key_dict, GuardrailEventHooks.post_call)
        except NomaBlockedMessage:
            # Blocked requests were already logged in _process_llm_response_check with "blocked" status
            raise
        except Exception as e:
            # Log technical failures
            from datetime import datetime

            start_time: Final = datetime.now()
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_provider="noma",
                guardrail_json_response=str(e),
                request_data=data,
                guardrail_status="guardrail_failed_to_respond",
                start_time=start_time.timestamp(),
                end_time=start_time.timestamp(),
                duration=0.0,
                event_type=GuardrailEventHooks.post_call,
            )

            verbose_proxy_logger.error("Noma post-call hook failed: %s", e)
            if self.block_failures:
                raise
            return response

    async def _check_user_message(
        self,
        request_data: dict[str, object],
        user_auth: UserAPIKeyAuth,
        event_type: GuardrailEventHooks | None = None,
    ) -> Exception | str | dict[str, object] | None:
        """Check user message for policy violations"""
        user_message: Final = await self._process_user_message_check(request_data, user_auth, event_type)
        if not user_message:
            return request_data

        return request_data

    async def _check_llm_response(
        self,
        request_data: dict[str, object],
        response: _LLMResponseT,
        user_auth: UserAPIKeyAuth,
        event_type: GuardrailEventHooks | None = None,
    ) -> _LLMResponseT:
        """Check LLM response for policy violations"""
        content: Final = await self._process_llm_response_check(request_data, response, user_auth, event_type)
        if not content:
            return response

        return response

    async def _call_noma_api(
        self,
        payload: Mapping[str, object],
        llm_request_id: str | None,
        request_data: dict,
        user_auth: UserAPIKeyAuth,
        extra_data: Mapping[str, object],
    ) -> object:
        call_id: Final = request_data.get("litellm_call_id")
        headers: Final[Mapping[str, object]] = {
            **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            **({"X-Noma-Request-ID": call_id} if call_id else {}),
        }
        endpoint: Final = urljoin(self.api_base or "https://api.noma.security/", NomaGuardrail._AIDR_ENDPOINT)

        response: Final = await self.async_handler.post(
            endpoint,
            headers=headers,
            json={
                **payload,
                "x-noma-context": {
                    "applicationId": extra_data.get("application_id")
                    or request_data.get("metadata", {}).get("headers", {}).get("x-noma-application-id")
                    or self.application_id
                    or user_auth.key_alias
                    or self.default_application_id,
                    "ipAddress": request_data.get("metadata", {}).get("requester_ip_address", None),
                    "userId": (user_auth.user_email if user_auth.user_email else user_auth.user_id),
                    "sessionId": call_id,
                    "requestId": llm_request_id,
                },
            },
            timeout=self.timeout,
        )
        response.raise_for_status()

        return _DECODED_JSON.validate_python(response.json())

    async def _check_verdict(
        self,
        type: MessageRole,
        message: str,
        response_json: SupportsGet,
    ) -> None:
        """
        Check the aggregatedScanResult from the Noma API and raise an exception if needed.
        aggregatedScanResult=True means unsafe (block), False means safe (allow)
        """
        # aggregatedScanResult=True means blocked, False means allowed
        aggregated_scan_result: Final = response_json.get("aggregatedScanResult", False)

        if aggregated_scan_result:  # True = unsafe, block it
            msg = f"Noma guardrail blocked {type} message: {message}"

            if self.monitor_mode:
                verbose_proxy_logger.warning(msg)
            else:
                verbose_proxy_logger.debug(msg)
                original_response: Final = response_json.get("scanResult", {})
                # Use the full response as the original response for error details
                raise NomaBlockedMessage(original_response)
        else:  # False = safe, allow it
            msg = f"Noma guardrail allowed {type} message: {message}"
            if self.monitor_mode:
                verbose_proxy_logger.info(msg)
            else:
                verbose_proxy_logger.debug(msg)

    @staticmethod
    def get_config_model() -> "type[NomaGuardrailConfigModel]":
        from litellm.types.proxy.guardrails.guardrail_hooks.noma import (
            NomaGuardrailConfigModel,
        )

        return NomaGuardrailConfigModel

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterable[ModelResponseStream],
        request_data: dict[str, object],
    ) -> AsyncGenerator[ModelResponseStream, None]:
        """Process streaming response chunks with Noma guardrail."""

        all_chunks: Final[list[ModelResponseStream]] = []
        async for chunk in response:
            all_chunks.append(chunk)

        if not all_chunks:
            return

        assembled_model_response: Final[ModelResponse | TextCompletionResponse | None] = stream_chunk_builder(
            chunks=all_chunks
        )

        if isinstance(assembled_model_response, ModelResponse):
            texts_before_check: Final = self._choice_texts(assembled_model_response)
            try:
                processed_response: Final = await self._check_llm_response(
                    request_data,
                    assembled_model_response,
                    user_api_key_dict,
                    GuardrailEventHooks.post_call,
                )
            except NomaBlockedMessage:
                raise
            except Exception as e:
                if self.block_failures:
                    raise
                verbose_proxy_logger.error("Noma streaming post-call hook failed: %s", e)
                if self._choice_texts(assembled_model_response) == texts_before_check:
                    for chunk in all_chunks:
                        yield chunk
                    return
                async for chunk in MockResponseIterator(model_response=assembled_model_response):
                    yield chunk
                return

            mock_response: Final = MockResponseIterator(model_response=processed_response)
            async for chunk in mock_response:
                yield chunk
            return

        for chunk in all_chunks:
            yield chunk
