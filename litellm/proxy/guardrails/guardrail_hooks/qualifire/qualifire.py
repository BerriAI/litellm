# +-------------------------------------------------------------+
#
#           Use Qualifire for your LLM calls
#
# +-------------------------------------------------------------+
#  Qualifire - Evaluate LLM outputs for quality, safety, and reliability

import asyncio
import json
import os
from collections.abc import Awaitable, Iterable, Mapping, Sequence
from typing import Final, Literal, TypeAlias

from fastapi import HTTPException
from pydantic import BaseModel, TypeAdapter
from typing_extensions import TypedDict, Unpack

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import decoded_json_object, iter_items
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.anthropic.common_utils import anthropic_server_tool_call_params
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.guardrails import GuardrailEventHooks, LitellmParams
from litellm.types.llms.openai import AllMessageValues
from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel
from litellm.types.utils import GenericGuardrailAPIInputs

GUARDRAIL_NAME: Final = "qualifire"
DEFAULT_QUALIFIRE_API_BASE: Final = "https://proxy.qualifire.ai"
_DECODED_JSON: Final = TypeAdapter(object)

_CheckScope: TypeAlias = Literal["every", "safety", "quality"]


async def _raise_block_first(checks: Iterable[Awaitable[None]]) -> None:
    outcomes: Final = await asyncio.gather(*checks, return_exceptions=True)
    block: Final = next((outcome for outcome in outcomes if isinstance(outcome, HTTPException)), None)
    if block is not None:
        raise block
    failure: Final = next((outcome for outcome in outcomes if isinstance(outcome, BaseException)), None)
    if failure is not None:
        raise failure


class _CustomGuardrailOptions(TypedDict, total=False, extra_items=object):
    """Base-class constructor options this guardrail forwards untouched to CustomGuardrail."""


class QualifireGuardrail(CustomGuardrail):
    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.post_call,
        ]

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        evaluation_id: str | None = None,
        prompt_injections: bool | None = None,
        hallucinations_check: bool | None = None,
        grounding_check: bool | None = None,
        pii_check: bool | None = None,
        content_moderation_check: bool | None = None,
        tool_selection_quality_check: bool | None = None,
        assertions: list[str] | None = None,
        on_flagged: str | None = "block",
        **kwargs: Unpack[_CustomGuardrailOptions],
    ):
        """
        Initialize the QualifireGuardrail class.

        Args:
            api_key: API key for Qualifire (or use QUALIFIRE_API_KEY env var)
            api_base: Optional custom API base URL (defaults to https://api.qualifire.ai)
            evaluation_id: Pre-configured evaluation ID from Qualifire dashboard
            prompt_injections: Enable prompt injection detection (default if no other checks)
            hallucinations_check: Enable hallucination detection
            grounding_check: Enable grounding verification
            pii_check: Enable PII detection
            content_moderation_check: Enable content moderation
            tool_selection_quality_check: Enable tool selection quality check
            assertions: Custom assertions to validate against the output
            on_flagged: Action when content is flagged: "block" or "monitor"
        """
        self.qualifire_api_key = api_key or get_secret_str("QUALIFIRE_API_KEY") or os.environ.get("QUALIFIRE_API_KEY")
        self.qualifire_api_base = (
            api_base
            or get_secret_str("QUALIFIRE_BASE_URL")
            or os.environ.get("QUALIFIRE_BASE_URL")
            or DEFAULT_QUALIFIRE_API_BASE
        )
        self.evaluation_id = evaluation_id
        self.prompt_injections = prompt_injections
        self.hallucinations_check = hallucinations_check
        self.grounding_check = grounding_check
        self.pii_check = pii_check
        self.content_moderation_check = content_moderation_check
        self.tool_selection_quality_check = tool_selection_quality_check
        self.assertions = assertions
        self.on_flagged = on_flagged or "block"
        self._validate_on_flagged(self.on_flagged)

        # If no checks are specified and no evaluation_id, default to prompt_injections
        if not self._has_any_check_enabled() and not self.evaluation_id:
            self.prompt_injections = True

        # Initialize async HTTP client for direct API calls
        self.async_handler = get_async_httpx_client(llm_provider=httpxSpecialProvider.GuardrailCallback)

        default_event_hooks: Final = list(self.get_supported_event_hooks())
        if "supported_event_hooks" in kwargs:
            super().__init__(**kwargs)
        else:
            super().__init__(supported_event_hooks=default_event_hooks, **kwargs)

    def _validate_on_flagged(self, on_flagged: str) -> None:
        if on_flagged not in ("block", "monitor"):
            # on_flagged is defined on LakeraV2GuardrailConfigModel but LitellmParams
            # flattens every guardrail config mixin together, so a value Lakera
            # supports (e.g. "inject_system_message") type-checks for any guardrail,
            # including this one, which never implements it. Reject it explicitly
            # instead of silently falling through to a block-on-anything-else branch.
            raise ValueError(
                f"Qualifire guardrail does not support on_flagged={on_flagged!r}; "
                "only 'block' and 'monitor' are supported."
            )

    def update_in_memory_litellm_params(self, litellm_params: LitellmParams) -> None:
        """
        The base implementation blindly ``setattr``s every field on ``litellm_params``
        (including ``on_flagged``) onto this live instance with no revalidation, so an
        in-place config update (via the DB/UI, without a restart) could otherwise
        reintroduce the exact invalid on_flagged value __init__ rejects. Validate the
        prospective post-update value *before* mutating, so a rejected update leaves
        the live instance untouched instead of raising after it's already been
        corrupted. Mirrors LakeraAIGuardrail's own override of this same method.
        """
        prospective_on_flagged: Final = litellm_params.on_flagged or self.on_flagged
        self._validate_on_flagged(prospective_on_flagged)
        super().update_in_memory_litellm_params(litellm_params=litellm_params)

    def _has_any_check_enabled(self) -> bool:
        """Check if any evaluation check is explicitly enabled."""
        return any(
            [
                self.prompt_injections,
                self.hallucinations_check,
                self.grounding_check,
                self.pii_check,
                self.content_moderation_check,
                self.tool_selection_quality_check,
                self.assertions,
            ]
        )

    def _reply_gradings(
        self, texts: Sequence[str], assertions: object, has_tools: bool
    ) -> tuple[tuple[str, _CheckScope], ...]:
        candidates: Final[tuple[tuple[str, _CheckScope, bool], ...]] = (
            (
                "\n".join(texts),
                "safety",
                bool(self.prompt_injections or self.pii_check or self.content_moderation_check),
            ),
            (
                texts[-1],
                "quality",
                bool(
                    self.hallucinations_check
                    or self.grounding_check
                    or assertions
                    or (self.tool_selection_quality_check and has_tools)
                ),
            ),
        )
        return tuple((output, scope) for output, scope, wanted in candidates if wanted)

    def _convert_messages_to_api_format(self, messages: Sequence[AllMessageValues]) -> list[dict[str, object]]:
        """
        Convert LiteLLM messages to Qualifire API format.
        Supports tool calls for tool_selection_quality_check.

        Returns a list of dicts matching the API's ModelInvocationCanonicalMessage schema:
        {
            "role": "user" | "assistant" | "system" | "tool",
            "content": "...",
            "tool_call_id": "...",  # optional
            "tool_calls": [{"id": "...", "name": "...", "arguments": {...}}]  # optional
        }
        """
        api_messages: Final[list[dict[str, object]]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            # Handle content that might be a list (multimodal)
            if isinstance(content, list):
                text_parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text_parts.append(part.get("text", ""))
                    elif isinstance(part, str):
                        text_parts.append(part)
                content = "\n".join(text_parts)

            api_message: dict[str, object] = {
                "role": role,
                "content": content if isinstance(content, str) else str(content),
            }

            # Handle tool_call_id for tool response messages
            tool_call_id = msg.get("tool_call_id")
            if tool_call_id:
                api_message["tool_call_id"] = tool_call_id

            # Handle tool calls if present
            tool_calls = [*anthropic_server_tool_call_params(msg), *(msg.get("tool_calls") or [])]
            if tool_calls:
                api_tool_calls: list[dict[str, object]] = []
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        function_info = tc.get("function", {})
                        # Arguments can be a string (JSON) or dict
                        args = function_info.get("arguments", {})
                        if isinstance(args, str):
                            try:
                                args = _DECODED_JSON.validate_python(json.loads(args))
                            except json.JSONDecodeError:
                                args = {}
                        api_tool_calls.append(
                            {
                                "id": tc.get("id") or "",
                                "name": function_info.get("name") or "",
                                "arguments": args if isinstance(args, dict) else {},
                            }
                        )
                if api_tool_calls:
                    api_message["tool_calls"] = api_tool_calls

            api_messages.append(api_message)

        return api_messages

    def _convert_tools_to_api_format(self, tools: Sequence[object] | None) -> list[dict[str, object]] | None:
        """
        Convert OpenAI-format tools to Qualifire API format.

        Returns a list of dicts matching the API's ModelInvocationToolDefinition schema:
        {
            "name": "...",
            "description": "...",
            "parameters": {...}
        }
        """
        if not tools:
            return None

        api_tools: Final[list[dict[str, object]]] = []
        for tool in tools:
            if isinstance(tool, dict):
                # Handle OpenAI function tool format
                if tool.get("type") == "function":
                    function_def = tool.get("function", {})
                    api_tools.append(
                        {
                            "name": function_def.get("name", ""),
                            "description": function_def.get("description", ""),
                            "parameters": function_def.get("parameters", {}),
                        }
                    )
                # Handle direct tool format
                elif "name" in tool:
                    api_tools.append(
                        {
                            "name": tool.get("name", ""),
                            "description": tool.get("description", ""),
                            "parameters": tool.get("parameters", {}),
                        }
                    )

        return api_tools if api_tools else None

    def _check_if_flagged(self, result: Mapping[str, object]) -> bool:
        """
        Check if the Qualifire evaluation result indicates flagged content.

        Returns True only if there are explicitly flagged items in the evaluation results.
        A high score (close to 100) indicates GOOD content, low score indicates problems.
        """
        # Check evaluation results for any flagged items
        evaluation_results: Final = result.get("evaluationResults") or ()

        for eval_result in iter_items(evaluation_results):
            results = decoded_json_object(eval_result).get("results") or ()
            for r in iter_items(results):
                if decoded_json_object(r).get("flagged"):
                    return True

        return False

    def _build_evaluate_payload(
        self,
        api_messages: list[dict[str, object]],
        output: str | None,
        assertions: object,
        available_tools: list[dict[str, object]] | None,
        scope: _CheckScope = "every",
    ) -> dict[str, object]:
        """Build payload dictionary for the /api/evaluation/evaluate endpoint."""
        payload: Final[dict[str, object]] = {"messages": api_messages}
        safety: Final = scope != "quality"
        quality: Final = scope != "safety"

        if output is not None:
            payload["output"] = output

        # Add enabled checks
        if safety and self.prompt_injections:
            payload["prompt_injections"] = True
        if quality and self.hallucinations_check:
            payload["hallucinations_check"] = True
        if quality and self.grounding_check:
            payload["grounding_check"] = True
        if safety and self.pii_check:
            payload["pii_check"] = True
        if safety and self.content_moderation_check:
            payload["content_moderation_check"] = True
        if quality and self.tool_selection_quality_check:
            # Only enable tool_selection_quality_check if available_tools is provided
            if available_tools:
                payload["tool_selection_quality_check"] = True
                payload["available_tools"] = available_tools
            else:
                verbose_proxy_logger.debug(
                    "Qualifire Guardrail: tool_selection_quality_check enabled but no available_tools provided, skipping this check"
                )
        if quality and assertions:
            payload["assertions"] = assertions

        return payload

    async def _run_qualifire_check(
        self,
        messages: Sequence[AllMessageValues],
        output: str | None,
        dynamic_params: Mapping[str, object],
        available_tools: Sequence[object] | None = None,
        scope: _CheckScope = "every",
    ) -> None:
        """
        Core Qualifire check logic - shared between hooks.

        Args:
            messages: The conversation messages
            output: The LLM output text (for post_call)
            dynamic_params: Dynamic parameters from request body
            available_tools: Available tools from the request (for tool_selection_quality_check)
            scope: Which checks to run, the safety ones, the quality ones, or every enabled check

        Raises:
            HTTPException: If content is blocked
        """
        # Apply dynamic param overrides
        evaluation_id: Final = dynamic_params.get("evaluation_id") or self.evaluation_id
        assertions: Final = dynamic_params.get("assertions") or self.assertions
        on_flagged: Final = dynamic_params.get("on_flagged") or self.on_flagged

        # Prepare headers
        headers: Final = {
            "X-Qualifire-API-Key": self.qualifire_api_key or "",
            "Content-Type": "application/json",
        }

        try:
            # Convert messages to API format
            api_messages: Final = self._convert_messages_to_api_format(messages)

            # Use invoke endpoint if evaluation_id is provided
            if evaluation_id:
                # For invoke_evaluation, we need to extract input/output
                input_text = ""

                # Get the last user message as input
                for msg in reversed(messages):
                    if msg.get("role") == "user":
                        content = msg.get("content", "")
                        if isinstance(content, str):
                            input_text = content
                        break

                payload = {
                    "evaluation_id": evaluation_id,
                    "input": input_text,
                    "output": output or "",
                    "messages": api_messages,
                }

                # Convert tools if provided
                api_tools = self._convert_tools_to_api_format(available_tools)
                if api_tools:
                    payload["available_tools"] = api_tools

                url = f"{self.qualifire_api_base}/api/evaluation/invoke"
            else:
                # Use evaluate endpoint with individual checks
                api_tools = self._convert_tools_to_api_format(available_tools)
                payload = self._build_evaluate_payload(
                    api_messages=api_messages,
                    output=output,
                    assertions=assertions,
                    available_tools=api_tools,
                    scope=scope,
                )
                url = f"{self.qualifire_api_base}/api/evaluation/evaluate"

            verbose_proxy_logger.debug("Qualifire Guardrail: Making request to %s", url)

            # Make the API request
            response: Final = await self.async_handler.post(
                url=url,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            result: Final = decoded_json_object(_DECODED_JSON.validate_python(response.json()))

            # Extract response info for logging
            qualifire_response: Final[dict[str, object]] = {
                "score": result.get("score"),
                "status": result.get("status"),
            }

            verbose_proxy_logger.debug(
                "Qualifire Guardrail: Got result from API, score=%s, status=%s",
                qualifire_response["score"],
                qualifire_response["status"],
            )

            # Check if any evaluation flagged the content
            is_flagged: Final = self._check_if_flagged(result)

            if is_flagged:
                if on_flagged == "monitor":
                    verbose_proxy_logger.warning(
                        "Qualifire Guardrail: Monitoring mode - violation detected but allowing request. Response: %s",
                        qualifire_response,
                    )
                else:
                    # Block the request
                    raise HTTPException(
                        status_code=400,
                        detail={
                            "error": "Violated guardrail policy",
                            "qualifire_response": qualifire_response,
                        },
                    )

        except HTTPException:
            raise
        except Exception as e:
            verbose_proxy_logger.exception("Qualifire Guardrail error: %s", e)
            raise

    async def _check_reply(
        self,
        messages: Sequence[AllMessageValues],
        output: str | None,
        pieces: Sequence[str],
        dynamic_params: Mapping[str, object],
        available_tools: Sequence[object] | None,
    ) -> None:
        if len(pieces) < 2 or dynamic_params.get("evaluation_id") or self.evaluation_id:
            return await self._run_qualifire_check(
                messages=messages,
                output=output,
                dynamic_params=dynamic_params,
                available_tools=available_tools,
            )
        await _raise_block_first(
            self._run_qualifire_check(
                messages=messages,
                output=graded_output,
                dynamic_params=dynamic_params,
                available_tools=available_tools,
                scope=scope,
            )
            for graded_output, scope in self._reply_gradings(
                pieces,
                dynamic_params.get("assertions") or self.assertions,
                bool(self._convert_tools_to_api_format(available_tools)),
            )
        )

    def supports_structured_messages(self) -> bool:
        return False

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        """
        Apply Qualifire guardrail to the given inputs.

        This method is called by the unified guardrail system for both
        input (request) and output (response) validation.

        Args:
            inputs: Dictionary containing:
                - texts: List of texts to check
                - structured_messages: Structured messages from the request (pre-call only)
                - tool_calls: Tool calls if present
            request_data: The original request data
            input_type: "request" for pre-call, "response" for post-call
            logging_obj: Optional logging object

        Returns:
            GenericGuardrailAPIInputs - unchanged if allowed through

        Raises:
            HTTPException: If content is blocked
        """
        # Get dynamic params from request body (allows runtime overrides)
        dynamic_params: Final = self.get_guardrail_dynamic_request_body_params(request_data=request_data)

        # Extract messages from structured_messages or request_data
        messages: list[AllMessageValues] | None = inputs.get("structured_messages")
        if not messages:
            messages = request_data.get("messages")

        # For response (post_call), messages may not be available in the inputs
        # We need to work with texts instead and construct messages if needed
        output: str | None = None
        texts: Final = inputs.get("texts", [])

        if input_type == "response":
            # For post_call, extract output from texts
            if texts:
                output = "\n".join(texts)

            # If no structured messages available, construct from texts
            if not messages and texts:
                # Create a simple message structure for the output
                messages = [{"role": "assistant", "content": output or ""}]

        if not messages:
            # For pre_call with no messages, try to construct from texts
            if texts:
                messages = [{"role": "user", "content": texts[-1] if texts else ""}]
            else:
                verbose_proxy_logger.debug("Qualifire Guardrail: No messages or texts found, skipping")
                return inputs

        # Get available tools from request_data for tool_selection_quality_check
        available_tools: Final = request_data.get("tools")

        await self._check_reply(
            messages=messages,
            output=output,
            pieces=texts if input_type == "response" else (),
            dynamic_params=dynamic_params,
            available_tools=available_tools,
        )

        return inputs

    @staticmethod
    def get_config_model() -> type["GuardrailConfigModel[BaseModel]"] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.qualifire import (
            QualifireGuardrailConfigModel,
        )

        return QualifireGuardrailConfigModel
