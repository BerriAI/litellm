# litellm/proxy/guardrails/guardrail_hooks/pangea.py
import os
from collections.abc import Callable, Mapping, Sized
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException
from pydantic import TypeAdapter
from typing_extensions import TypedDict, Unpack

from litellm._logging import verbose_proxy_logger
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_guardrail import (
    APPLY_GUARDRAIL_ONLY_CALL_TYPES,
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import decoded_json_object, iter_items, subscript
from litellm.llms.anthropic.common_utils import (
    message_dict_with_server_tool_calls,
    message_dict_with_server_tool_calls_split_out,
    validated_object_mapping,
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
    LLMResponseTypes,
    ModelResponse,
    TextCompletionResponse,
)

if TYPE_CHECKING:
    from litellm.types.proxy.guardrails.guardrail_hooks.pangea import PangeaGuardrailConfigModel

_DECODED_JSON: Final = TypeAdapter(object)


def _json_len(value: object) -> int:
    if isinstance(value, Sized):
        return len(value)
    raise TypeError(f"object of type '{type(value).__name__}' has no len()")


def _choice_with_message(choice: object, rewrite: Callable[[object], object]) -> object:
    mapping: Final = validated_object_mapping(choice)
    if mapping is None or "message" not in mapping:
        return choice
    return {**mapping, "message": rewrite(mapping["message"])}


class _CustomGuardrailOptions(TypedDict, total=False, extra_items=object):
    """Base-class constructor options this guardrail forwards untouched to CustomGuardrail."""


class PangeaGuardrailMissingSecrets(Exception):
    """Custom exception for missing Pangea secrets."""


class _TextCompletionRequest:
    def __init__(self, body: dict[str, object]) -> None:
        self.body = body

    def get_messages(self) -> list[dict[str, object]]:
        return [{"role": "user", "content": self.body["prompt"]}]

    # This mutates the original dict, but we'll still return it anyways
    def update_original_body(self, prompt_messages: object) -> dict[str, object]:
        if (message_count := _json_len(prompt_messages)) != 1:
            raise ValueError(f"Pangea returned {message_count} prompt messages, expected exactly one")
        self.body["prompt"] = subscript(subscript(prompt_messages, 0), "content")
        return self.body


class PangeaHandler(CustomGuardrail):
    """
    Pangea AI Guardrail handler to interact with the Pangea AI Guard service.

    This class implements the necessary hooks to call the Pangea AI Guard API
    for input and output scanning based on the configured recipe.
    """

    def __init__(
        self,
        guardrail_name: str,
        pangea_input_recipe: str | None = None,
        pangea_output_recipe: str | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: Unpack[_CustomGuardrailOptions],
    ):
        """
        Initializes the PangeaHandler.

        Args:
            guardrail_name (str): The name of the guardrail instance.
            pangea_recipe (str): The Pangea recipe key to use for scanning.
            api_key (Optional[str]): The Pangea API key. Reads from PANGEA_API_KEY env var if None.
            api_base (Optional[str]): The Pangea API base URL. Reads from PANGEA_API_BASE env var or uses default if None.
            **kwargs: Additional arguments passed to the CustomGuardrail base class.
        """
        self.async_handler = get_async_httpx_client(llm_provider=httpxSpecialProvider.GuardrailCallback)
        self.api_key = api_key or os.environ.get("PANGEA_API_KEY")
        if not self.api_key:
            raise PangeaGuardrailMissingSecrets(
                "Pangea API Key not found. Set PANGEA_API_KEY environment variable or pass it in litellm_params."
            )

        # Default Pangea base URL if not provided
        self.api_base = api_base or os.environ.get("PANGEA_API_BASE") or "https://ai-guard.aws.us.pangea.cloud"
        self.pangea_input_recipe = pangea_input_recipe
        self.pangea_output_recipe = pangea_output_recipe

        # Pass relevant kwargs to the parent class
        super().__init__(
            guardrail_name=guardrail_name,
            supported_event_hooks=list(self.get_supported_event_hooks()),
            **kwargs,
        )
        verbose_proxy_logger.debug(
            "Initialized Pangea Guardrail: name=%s, recipe=%s, api_base=%s",
            guardrail_name,
            pangea_input_recipe,
            self.api_base,
        )

    async def _call_pangea_ai_guard(self, api: str, payload: dict[str, object], hook_name: str) -> Mapping[str, object]:
        """
        Makes the API call to the Pangea AI Guard endpoint.
        The function itself will raise an error in the case that a response
        should be blocked, but will return a list of redacted messages that the caller
        should act on.

        Args:
            api (str): Which API to use (text/guard or v1beta/guard)
            payload (dict): The request payload.
            request_data (dict): Original request data (used for logging/headers).
            hook_name (str): Name of the hook calling this function (for logging).

        Raises:
            HTTPException: If the Pangea API returns a 'blocked: true' response.
            Exception: For other API call failures.

        Returns:
            list[dict]: The original response body
        """
        endpoint: Final = f"{self.api_base}/{api}"

        headers: Final = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        verbose_proxy_logger.debug(
            "Pangea Guardrail (%s): Calling endpoint %s with payload: %s", hook_name, endpoint, payload
        )

        response: Final = await self.async_handler.post(
            url=endpoint, json=payload, headers=headers, timeout=self.timeout
        )
        response.raise_for_status()

        decoded_result: Final = decoded_json_object(_DECODED_JSON.validate_python(response.json()))
        verdict: Final = decoded_json_object(decoded_result.get("result", {}))

        if verdict.get("blocked"):
            verbose_proxy_logger.warning(
                "Pangea Guardrail (%s): Request blocked. Response: %s", hook_name, decoded_result
            )
            raise HTTPException(
                status_code=400,  # Bad Request, indicating violation
                detail={
                    "error": "Violated Pangea guardrail policy",
                    "guardrail_name": self.guardrail_name,
                },
            )
        verbose_proxy_logger.debug(
            "Pangea Guardrail (%s): Request passed. Response: %s", hook_name, verdict.get("detectors")
        )

        return decoded_result

    async def _async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: str,
    ) -> dict[str, object] | None:
        transformer = None
        messages: object = None
        if call_type == "text_completion" or call_type == "atext_completion":
            transformer = _TextCompletionRequest(data)
            messages = transformer.get_messages()
        else:
            messages = data.get("messages")
        if not messages and call_type in APPLY_GUARDRAIL_ONLY_CALL_TYPES:
            return

        ai_guard_payload: Final[dict[str, object]] = {
            "debug": False,
            "input": {"messages": messages, "tools": data.get("tools")},
            "event_type": "input",
        }
        if self.pangea_input_recipe:
            ai_guard_payload["recipe"] = self.pangea_input_recipe

        ai_guard_response = await self._call_pangea_ai_guard("v1beta/guard", ai_guard_payload, "async_pre_call_hook")
        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)

        pangea_result: Final = decoded_json_object(ai_guard_response.get("result", {}))
        if not pangea_result.get("transformed"):
            return

        output: Final = pangea_result.get("output", {})
        if call_type == "text_completion" or call_type == "atext_completion":
            data = transformer.update_original_body(subscript(output, "messages"))
        else:
            data["messages"] = subscript(output, "messages")
        return data

    @log_guardrail_information
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: str,
    ):
        event_type: Final = GuardrailEventHooks.pre_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            verbose_proxy_logger.debug(
                "Pangea Guardrail (async_pre_call_hook): Guardrail is disabled %s.", self.guardrail_name
            )
            return data

        try:
            return await self._async_pre_call_hook(user_api_key_dict, cache, data, call_type)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "Error in Pangea Guardrail",
                    "guardrail_name": self.guardrail_name,
                    "exceptions": str(e),
                },
            ) from e

    async def _async_post_call_success_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        # This union isn't actually correct -- it can get other response types depending on the API called
        response: LLMResponseTypes,
    ):
        if isinstance(response, TextCompletionResponse):
            # Assume the earlier call type as well
            input_messages = _TextCompletionRequest(data).get_messages()
        elif isinstance(response, ModelResponse):
            messages: Final = data.get("messages")
            if messages is None:
                return  # No messages to check
            input_messages = messages
        else:
            return

        if choices := response.get("choices"):
            if isinstance(choices, list):
                serialized_choices: Final[list[object]] = []
                for c in choices:
                    if isinstance(c, Choices):
                        try:
                            serialized_choices.append(
                                _choice_with_message(c.model_dump(), message_dict_with_server_tool_calls)
                            )
                        except Exception:
                            serialized_choices.append(
                                _choice_with_message(c.dict(), message_dict_with_server_tool_calls)
                            )
                    else:
                        serialized_choices.append(c)
                choices = serialized_choices

        ai_guard_payload: Final[dict[str, object]] = {
            "debug": False,
            "input": {
                "messages": input_messages,
                "tools": data.get("tools"),
                "choices": choices,
            },
            "event_type": "output",
        }

        if self.pangea_output_recipe:
            ai_guard_payload["recipe"] = self.pangea_output_recipe

        ai_guard_response = await self._call_pangea_ai_guard("v1beta/guard", ai_guard_payload, "async_pre_call_hook")
        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)

        pangea_result: Final = decoded_json_object(ai_guard_response.get("result", {}))
        if not pangea_result.get("transformed"):
            return

        output: Final = pangea_result.get("output", {})
        response.choices = [  # pyright: ignore[reportAttributeAccessIssue]  # Pangea returns untyped choice dicts
            _choice_with_message(choice, message_dict_with_server_tool_calls_split_out)
            for choice in iter_items(subscript(output, "choices"))
        ]
        return response

    @log_guardrail_information
    async def async_post_call_success_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        # This union isn't actually correct -- it can get other response types depending on the API called
        response: LLMResponseTypes,
    ):
        """
        Guardrail hook run after a successful LLM call (scans output).

        Args:
            data (dict): The original request data.
            user_api_key_dict (UserAPIKeyAuth): User API key details.
            response (LLMResponseTypes): The response object from the LLM call.
        """
        event_type: Final = GuardrailEventHooks.post_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            verbose_proxy_logger.debug(
                "Pangea Guardrail (async_pre_call_hook): Guardrail is disabled %s.", self.guardrail_name
            )
            return data
        try:
            return await self._async_post_call_success_hook(data, user_api_key_dict, response)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "Error in Pangea Guardrail",
                    "guardrail_name": self.guardrail_name,
                    "exceptions": str(e),
                },
            ) from e

    @staticmethod
    def get_config_model() -> "type[PangeaGuardrailConfigModel]":
        from litellm.types.proxy.guardrails.guardrail_hooks.pangea import (
            PangeaGuardrailConfigModel,
        )

        return PangeaGuardrailConfigModel

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
        ]
