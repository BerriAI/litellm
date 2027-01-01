# +-------------------------------------------------------------+
#
#           Use GuardrailsAI for your LLM calls
#
# +-------------------------------------------------------------+
#  Thank you for using Litellm! - Krrish & Ishaan

import json
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, Literal, TypedDict, cast  # noqa: TID251  # messages isinstance-checked first

from fastapi import HTTPException

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.asyncify import gather_then_raise_first_failure
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    get_content_from_model_response,
)
from litellm.llms.base_llm.guardrail_translation.utils import effective_skip_tool_message_for_guardrail
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.llms.openai import AllMessageValues

if TYPE_CHECKING:
    from litellm.types.proxy.guardrails.guardrail_hooks.guardrails_ai import GuardrailsAIGuardrailConfigModel
    from litellm.types.utils import LLMResponseTypes


class GuardrailsAIResponse(TypedDict):
    callId: str
    rawLlmOutput: str
    validatedOutput: str
    validationPassed: bool


class InferenceData(TypedDict):
    name: str
    shape: Sequence[int]
    data: Sequence[str]
    datatype: str


class GuardrailsAIResponsePreCall(TypedDict):
    modelname: str
    modelversion: str
    outputs: Sequence[InferenceData]


class GuardrailsAI(CustomGuardrail):
    def __init__(
        self,
        guard_name: str,
        api_base: str | None = None,
        guardrails_ai_api_input_format: Literal["inputs", "llmOutput"] = "llmOutput",
        **kwargs,
    ):
        if guard_name is None:
            raise Exception(
                "GuardrailsAIException - Please pass the Guardrails AI guard name via 'litellm_params::guard_name'"
            )
        # store kwargs as optional_params
        self.guardrails_ai_api_base = api_base or os.getenv("GUARDRAILS_AI_API_BASE") or "http://0.0.0.0:8000"
        self.guardrails_ai_guard_name = guard_name
        self.optional_params = kwargs
        self.guardrails_ai_api_input_format = guardrails_ai_api_input_format
        super().__init__(supported_event_hooks=list(self.get_supported_event_hooks()), **kwargs)

    async def make_guardrails_ai_api_request(
        self, llm_output: str, request_data: dict[str, object]
    ) -> GuardrailsAIResponse:
        from httpx import URL

        data: Final = {
            "llmOutput": llm_output,
            **self.get_guardrail_dynamic_request_body_params(request_data=request_data),
        }
        _json_data: Final = json.dumps(data)
        response: Final = await litellm.module_level_aclient.post(
            url=str(URL(self.guardrails_ai_api_base).join(f"guards/{self.guardrails_ai_guard_name}/validate")),
            data=_json_data,
            headers={
                "Content-Type": "application/json",
            },
            timeout=self.timeout,
        )
        verbose_proxy_logger.debug("guardrails_ai response: %s", response)
        decoded_response: Final[GuardrailsAIResponse] = response.json()
        _json_response: Final = GuardrailsAIResponse(**decoded_response)
        if _json_response.get("validationPassed") is False:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Violated guardrail policy",
                    "guardrails_ai_response": _json_response,
                },
            )
        return _json_response

    async def make_guardrails_ai_api_request_pre_call_request(
        self, text_input: str, request_data: dict[str, object]
    ) -> str:
        from httpx import URL

        # This branch of code does not work with current version of GuardrailsAI API (as of July 2025), and it is unclear if it ever worked.
        # Use guardrails_ai_api_input_format: "llmOutput" config line for all guardrails (which is the default anyway)
        # We can still use the "pre_call" mode to validate the inputs even if the API input format is technicallt "llmOutput"

        data: Final = {
            "inputs": [
                {
                    "name": "text",
                    "shape": [1],
                    "data": [text_input],
                    "datatype": "BYTES",  # not sure what this should be, but Guardrail's response sets BYTES for text response - https://github.com/guardrails-ai/detect_pii/blob/e4719a95a26f6caacb78d46ebb4768317032bee5/app.py#L40C31-L40C36
                }
            ]
        }
        _json_data: Final = json.dumps(data)
        response = await litellm.module_level_aclient.post(
            url=str(URL(self.guardrails_ai_api_base).join(f"guards/{self.guardrails_ai_guard_name}/validate")),
            data=_json_data,
            headers={
                "Content-Type": "application/json",
            },
            timeout=self.timeout,
        )
        verbose_proxy_logger.debug("guardrails_ai response: %s", response)
        if response.status_code == 400:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Violated guardrail policy",
                    "guardrails_ai_response": response.json(),
                },
            )

        decoded_response: Final[GuardrailsAIResponsePreCall] = response.json()
        _json_response: Final = GuardrailsAIResponsePreCall(**decoded_response)
        response = _json_response.get("outputs", [])[0].get("data", [])[0]
        return response

    async def _validated_text(self, text: str, request_data: dict[str, object]) -> str:
        if self.guardrails_ai_api_input_format == "inputs":
            return await self.make_guardrails_ai_api_request_pre_call_request(
                text_input=text, request_data=request_data
            )
        result: Final = await self.make_guardrails_ai_api_request(llm_output=text, request_data=request_data)
        return result.get("validatedOutput") or result.get("rawLlmOutput") or text

    async def _validated_text_or_original(self, text: str, request_data: dict[str, object]) -> str:
        try:
            return await self._validated_text(text, request_data)
        except Exception as e:  # noqa: BLE001  # a text the guard cannot clear must not unmask the other texts
            verbose_proxy_logger.warning(
                "Guardrails AI: a message text failed validation (%s), so it is logged unmasked", type(e).__name__
            )
            return text

    async def _screened_messages(
        self,
        messages: Sequence[AllMessageValues],
        request_data: dict[str, object],
        *,
        keep_failed_texts: bool,
    ) -> Sequence[AllMessageValues] | None:
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            current_turn_tool_output_fields,
            get_last_user_message,
            messages_with_tool_output_texts,
            set_last_user_message,
        )

        text: Final = get_last_user_message(list(messages))
        tool_fields: Final = (
            () if effective_skip_tool_message_for_guardrail(self) else current_turn_tool_output_fields(messages)
        )
        validate_tool_text: Final = self._validated_text_or_original if keep_failed_texts else self._validated_text
        validate_prompt: Final = (
            self._validated_text_or_original if keep_failed_texts and tool_fields else self._validated_text
        )
        validated_text: Final = None if text is None else await validate_prompt(text, request_data)
        updated_text: Final = None if validated_text == text else validated_text
        validated_tool_texts: Final = await gather_then_raise_first_failure(
            validate_tool_text(field.text, request_data) for field in tool_fields
        )
        tool_output_rewrites: Final = {
            field: validated_text
            for field, validated_text in zip(tool_fields, validated_tool_texts)
            if validated_text != field.text
        }
        if updated_text is None and not tool_output_rewrites:
            return None
        rewritten: Final = list(messages_with_tool_output_texts(messages, tool_output_rewrites))
        return rewritten if updated_text is None else set_last_user_message(rewritten, updated_text)

    async def process_input(self, data: dict, call_type: str) -> dict[str, object]:
        # Only process completion-related call types
        if call_type not in ["completion", "acompletion"]:
            return data

        if "messages" not in data:  # invalid request
            return data

        messages: Final[Sequence[AllMessageValues]] = data["messages"]
        screened: Final = await self._screened_messages(messages, data, keep_failed_texts=False)
        if screened is not None:
            data["messages"] = screened

        return data

    @log_guardrail_information
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: litellm.DualCache,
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
        ],
    ) -> (
        Exception | str | dict[str, object] | None
    ):  # raise exception if invalid, return a str for the user to receive - if rejected, or return a modified dictionary for passing into litellm
        return await self.process_input(data=data, call_type=call_type)

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        messages: Final = kwargs.get("messages")
        if call_type not in ("acompletion", "completion") or not isinstance(messages, list):
            return kwargs, result
        chat_messages: Final = cast("list[AllMessageValues]", messages)  # cast-ok: isinstance(list) checked above
        screened: Final = await self._screened_messages(chat_messages, kwargs, keep_failed_texts=True)
        if screened is None:
            return kwargs, result
        return {**kwargs, "messages": screened}, result

    @log_guardrail_information
    async def async_post_call_success_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        response: "LLMResponseTypes",
    ):
        """
        Runs on response from LLM API call

        It can be used to reject a response
        """
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        event_type: Final[GuardrailEventHooks] = GuardrailEventHooks.post_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            return

        if not isinstance(response, litellm.ModelResponse):
            return

        response_str: Final[str] = get_content_from_model_response(response)
        if response_str is not None and len(response_str) > 0:
            await self.make_guardrails_ai_api_request(llm_output=response_str, request_data=data)

            add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)

        return

    @staticmethod
    def get_config_model() -> "type[GuardrailsAIGuardrailConfigModel]":
        from litellm.types.proxy.guardrails.guardrail_hooks.guardrails_ai import (
            GuardrailsAIGuardrailConfigModel,
        )

        return GuardrailsAIGuardrailConfigModel

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.logging_only,
        ]
