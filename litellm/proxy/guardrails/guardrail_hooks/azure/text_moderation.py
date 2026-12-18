#!/usr/bin/env python3
"""
Azure Text Moderation Native Guardrail Integrationfor LiteLLM
"""

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, ClassVar, Final, Literal, cast

from fastapi import HTTPException

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.asyncify import gather_then_raise_first_failure
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import CallTypesLiteral, GenericGuardrailAPIInputs, LLMResponseTypes

from .base import (  # noqa: F401  # legacy module exports
    _RESPONSES_API_CALL_TYPES,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    RESPONSES_API_CALL_TYPES,
    AzureGuardrailBase,
)

if TYPE_CHECKING:
    from litellm.caching.caching import DualCache
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.guardrails.guardrail_hooks.azure.azure_text_moderation import (
        AzureTextModerationGuardrailResponse,
        AzureTextModerationOptionalParams,
    )
    from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel


class AzureContentSafetyTextModerationGuardrail(AzureGuardrailBase, CustomGuardrail):
    """
    LiteLLM Built-in Guardrail for Azure Content Safety (Text Moderation).

    This guardrail scans prompts and responses using the Azure Text Moderation API to detect
    malicious content and policy violations based on severity thresholds.

    Configuration:
        guardrail_name: Name of the guardrail instance
        api_base: Azure Content Safety endpoint
        api_key: Azure Content Safety API key. Omit it to authenticate with Microsoft Entra ID
        default_on: Whether to enable by default
    """

    use_native_lifecycle_hooks: ClassVar[bool] = True

    default_severity_threshold: int = 2

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
        ]

    def __init__(
        self,
        guardrail_name: str,
        api_key: str | None = None,
        api_base: str | None = None,
        severity_threshold: int | None = None,
        severity_threshold_by_category: dict[str, int] | None = None,
        entra_token_provider: Callable[[], str] | None = None,
        **kwargs,
    ):
        """Initialize Azure Text Moderation guardrail handler."""
        from litellm.types.proxy.guardrails.guardrail_hooks.azure.azure_text_moderation import (
            AzureTextModerationRequestBodyOptionalParams,
        )

        kwargs.setdefault("supported_event_hooks", list(self.get_supported_event_hooks()))
        # AzureGuardrailBase.__init__ stores api_key, api_base, api_version,
        # async_handler and forwards the rest to CustomGuardrail.
        super().__init__(
            api_key=api_key,
            api_base=api_base,
            entra_token_provider=entra_token_provider,
            guardrail_name=guardrail_name,
            **kwargs,
        )

        self.optional_params_request_body: AzureTextModerationRequestBodyOptionalParams = {
            "categories": kwargs.get("categories")
            or [
                "Hate",
                "Sexual",
                "SelfHarm",
                "Violence",
            ],
            "blocklistNames": cast(list[str] | None, kwargs.get("blocklistNames") or None),
            "haltOnBlocklistHit": kwargs.get("haltOnBlocklistHit") or False,
            "outputType": kwargs.get("outputType") or "FourSeverityLevels",
        }

        self.severity_threshold = int(severity_threshold) if severity_threshold else None
        self.severity_threshold_by_category = severity_threshold_by_category

        verbose_proxy_logger.info("Initialized Azure Text Moderation Guardrail: %s", guardrail_name)

    @staticmethod
    def get_config_model() -> type["GuardrailConfigModel[AzureTextModerationOptionalParams]"] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.azure.azure_text_moderation import (
            AzureContentSafetyTextModerationConfigModel,
        )

        return AzureContentSafetyTextModerationConfigModel

    async def async_make_request(self, text: str) -> "AzureTextModerationGuardrailResponse":
        """
        Make a request to the Azure Text Moderation API.

        Long texts are automatically split at word boundaries into chunks
        that respect the Azure Content Safety 10 000-character limit.  Each
        chunk is analysed independently; a severity-threshold violation in
        *any* chunk raises an HTTPException immediately.
        """
        from litellm.types.proxy.guardrails.guardrail_hooks.azure.azure_text_moderation import (
            AzureTextModerationGuardrailRequestBody,
            AzureTextModerationGuardrailResponse,
        )

        from .base import AZURE_CONTENT_SAFETY_MAX_TEXT_LENGTH

        chunks: Final = self.split_text_by_words(text, AZURE_CONTENT_SAFETY_MAX_TEXT_LENGTH)

        last_response: AzureTextModerationGuardrailResponse | None = None

        for chunk in chunks:
            request_body = AzureTextModerationGuardrailRequestBody(
                text=chunk,
                **self.optional_params_request_body,
            )
            response_json = await self._post_to_content_safety("text:analyze", cast(dict, request_body))

            chunk_response = cast(AzureTextModerationGuardrailResponse, response_json)

            # For multi-chunk texts the callers only see the final response,
            # so we must check every intermediate chunk here to avoid silently
            # swallowing a violation that appears in an earlier chunk.
            try:
                self.check_severity_threshold(response=chunk_response)
            except HTTPException:
                verbose_proxy_logger.warning(
                    "Azure Text Moderation: Violation detected in chunk of length %d",
                    len(chunk),
                )
                raise

            last_response = chunk_response

        # chunks is always non-empty (split_text_by_words guarantees ≥1 element)
        assert last_response is not None
        return last_response

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        for text in inputs.get("texts") or ():
            if text:
                await self.async_make_request(text=text)
        return inputs

    def check_severity_threshold(self, response: "AzureTextModerationGuardrailResponse") -> Literal[True]:
        """
        - Check if threshold set by category
        - Check if general severity threshold set
        - If both none, use default_severity_threshold
        """

        if self.severity_threshold_by_category:
            for category in response["categoriesAnalysis"]:
                severity_category_threshold_item = self.severity_threshold_by_category.get(category["category"])
                if (
                    severity_category_threshold_item is not None
                    and category["severity"] >= severity_category_threshold_item
                ):
                    raise HTTPException(
                        status_code=400,
                        detail={
                            "error": "Azure Content Safety Guardrail: {} crossed severity {}, Got severity: {}".format(
                                category["category"],
                                self.severity_threshold_by_category.get(category["category"]),
                                category["severity"],
                            )
                        },
                    )
        if self.severity_threshold:
            for category in response["categoriesAnalysis"]:
                if category["severity"] >= self.severity_threshold:
                    raise HTTPException(
                        status_code=400,
                        detail={
                            "error": "Azure Content Safety Guardrail: {} crossed severity {}, Got severity: {}".format(
                                category["category"],
                                self.severity_threshold,
                                category["severity"],
                            )
                        },
                    )
        if self.severity_threshold is None and self.severity_threshold_by_category is None:
            for category in response["categoriesAnalysis"]:
                if category["severity"] >= self.default_severity_threshold:
                    raise HTTPException(
                        status_code=400,
                        detail={
                            "error": "Azure Content Safety Guardrail: {} crossed severity {}, Got severity: {}".format(
                                category["category"],
                                self.default_severity_threshold,
                                category["severity"],
                            )
                        },
                    )
        return True

    @log_guardrail_information
    async def async_pre_call_hook(
        self,
        user_api_key_dict: "UserAPIKeyAuth",
        cache: "DualCache",
        data: dict[str, object],
        call_type: CallTypesLiteral,
    ) -> dict[str, object] | None:
        """
        Pre-call hook to scan user prompts before sending to LLM.

        Raises HTTPException if content should be blocked.
        """
        verbose_proxy_logger.info(
            "Azure Text Moderation: Running pre-call prompt scan, on call_type: %s",
            call_type,
        )
        if call_type not in RESPONSES_API_CALL_TYPES and data.get("messages") is None:
            verbose_proxy_logger.warning("Azure Text Moderation: not running guardrail. No messages in data")
            return data
        user_prompt: Final = self.get_user_prompt_from_request(data, call_type)
        tool_outputs: Final = self.get_tool_outputs_from_request(data, call_type)
        if not user_prompt and not tool_outputs:
            verbose_proxy_logger.warning("Azure Text Moderation: No text found")
            return None

        if user_prompt:
            verbose_proxy_logger.debug("Azure Text Moderation: User prompt: %s", user_prompt)
        texts: Final = (user_prompt, *tool_outputs) if user_prompt else tool_outputs
        await gather_then_raise_first_failure(self.async_make_request(text=text) for text in texts)
        return None

    async def async_post_call_success_hook(
        self,
        data: Mapping[str, object],
        user_api_key_dict: "UserAPIKeyAuth",
        response: LLMResponseTypes,
    ) -> LLMResponseTypes:
        from litellm.types.utils import Choices, ModelResponse

        if isinstance(response, ModelResponse) and response.choices:
            for choice in response.choices:
                if not isinstance(choice, Choices):
                    continue
                content = _message_content_to_text(choice.message.content)
                if not content:
                    continue
                await self.async_make_request(
                    text=content,
                )
        return response

    async def async_post_call_streaming_hook(self, user_api_key_dict: UserAPIKeyAuth, response: str) -> None:
        if response.strip():
            await self.async_make_request(
                text=response,
            )


def _message_content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: Final = [
            item.get("text") for item in content if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
        return "\n".join(part for part in text_parts if part)
    return ""
