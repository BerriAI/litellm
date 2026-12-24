# +-------------------------------------------------------------+
#
#           Use AporiaAI for your LLM calls
#
# +-------------------------------------------------------------+
#  Thank you users! We ❤️ you! - Krrish & Ishaan

import os
import sys

sys.path.insert(0, os.path.abspath("../.."))  # Adds the parent directory to the system path
import json
import sys
from collections.abc import Mapping, Sequence
from itertools import chain
from typing import TYPE_CHECKING, Final, Literal

from fastapi import HTTPException
from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import attribute_items, attribute_or_none, decoded_json_object
from litellm.litellm_core_utils.logging_utils import (
    convert_litellm_response_object_to_str,
)
from litellm.llms.base_llm.guardrail_translation.utils import message_commentary
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import LLMResponseTypes

GUARDRAIL_NAME: Final = "aporia"
_DECODED_JSON: Final = TypeAdapter(object)

if TYPE_CHECKING:
    from litellm.types.proxy.guardrails.guardrail_hooks.aporia_ai import AporiaGuardrailConfigModel


_KEY_ENV_NAMES: Final = ("APORIA_API_KEY", "APORIO_API_KEY")
_BASE_ENV_NAMES: Final = ("APORIA_API_BASE", "APORIO_API_BASE")


def _reads_legacy_env_names(env_names: tuple[tuple[str, str], ...]) -> bool:
    legacy_values: Final = tuple(os.environ.get(legacy_name) for _, legacy_name in env_names)
    if any(legacy_values):
        return True
    documented_names_have_values: Final = all(os.environ.get(name) for name, _ in env_names)
    return not documented_names_have_values and any(value is not None for value in legacy_values)


def _env_with_legacy_name(env_name: tuple[str, str], unset_env_names: tuple[tuple[str, str], ...]) -> str:
    name, legacy_name = env_name
    if not _reads_legacy_env_names(unset_env_names):
        value: Final = os.environ.get(name)
        if not value:
            raise KeyError(name)
        return value
    verbose_proxy_logger.warning(
        "Reading %s instead of %s because an APORIO_* variable is set. "
        "The APORIO_* names are deprecated misspellings, so rename them to APORIA_*.",
        legacy_name,
        name,
    )
    return os.environ[legacy_name]


class AporiaGuardrail(CustomGuardrail):
    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.post_call,
        ]

    def __init__(self, api_key: str | None = None, api_base: str | None = None, **kwargs):
        kwargs.setdefault("supported_event_hooks", list(self.get_supported_event_hooks()))
        self.async_handler = get_async_httpx_client(llm_provider=httpxSpecialProvider.GuardrailCallback)
        unset_env_names: Final = tuple(
            env_name for env_name, value in ((_KEY_ENV_NAMES, api_key), (_BASE_ENV_NAMES, api_base)) if not value
        )
        self.aporia_api_key = api_key or _env_with_legacy_name(_KEY_ENV_NAMES, unset_env_names)
        self.aporia_api_base = api_base or _env_with_legacy_name(_BASE_ENV_NAMES, unset_env_names)
        super().__init__(**kwargs)

    #### CALL HOOKS - proxy only ####
    def transform_messages(self, messages: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
        supported_openai_roles: Final = ["system", "user", "assistant"]
        default_role: Final = "other"  # for unsupported roles - e.g. tool
        return [
            m
            if m.get("role", "") in supported_openai_roles
            else {
                "role": default_role,
                **{key: value for key, value in m.items() if key != "role"},
            }
            for m in messages
        ]

    async def prepare_aporia_request(
        self, new_messages: Sequence[Mapping[str, object]] | None, response_string: str | None = None
    ) -> dict[str, object]:
        data: Final[dict[str, object]] = {}
        if new_messages is not None:
            data["messages"] = list(
                chain.from_iterable(
                    ({"role": message.get("role", "assistant"), "content": note}, message)
                    if (note := message_commentary(message))
                    else (message,)
                    for message in new_messages
                )
            )
        if response_string is not None:
            data["response"] = response_string

        # Set validation target
        if new_messages and response_string:
            data["validation_target"] = "both"
        elif new_messages:
            data["validation_target"] = "prompt"
        elif response_string:
            data["validation_target"] = "response"

        verbose_proxy_logger.debug("Aporia AI request: %s", data)
        return data

    async def make_aporia_api_request(
        self,
        request_data: dict[str, object],
        new_messages: Sequence[Mapping[str, object]],
        response_string: str | None = None,
    ):
        data: Final = await self.prepare_aporia_request(new_messages=new_messages, response_string=response_string)

        data.update(self.get_guardrail_dynamic_request_body_params(request_data=request_data))

        _json_data: Final = json.dumps(data)

        """
        export APORIA_API_KEY=<your key>
        curl https://gr-prd-trial.aporia.com/some-id \
            -X POST \
            -H "X-APORIA-API-KEY: $APORIA_API_KEY" \
            -H "Content-Type: application/json" \
            -d '{
                "messages": [
                    {
                    "role": "user",
                    "content": "This is a test prompt"
                    }
                ],
                }
'
        """

        response: Final = await self.async_handler.post(
            url=self.aporia_api_base + "/validate",
            data=_json_data,
            headers={
                "X-APORIA-API-KEY": self.aporia_api_key,
                "Content-Type": "application/json",
            },
            timeout=self.timeout,
        )
        verbose_proxy_logger.debug("Aporia AI response: %s", response.text)
        if response.status_code == 200:
            # check if the response was flagged
            _json_response: Final = decoded_json_object(_DECODED_JSON.validate_python(response.json()))
            action: Final = _json_response.get("action")  # possible values are modify, passthrough, block, rephrase
            if action == "block":
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": "Violated guardrail policy",
                        "aporia_ai_response": _json_response,
                    },
                )

    @log_guardrail_information
    async def async_post_call_success_hook(
        self,
        data: dict,
        user_api_key_dict: UserAPIKeyAuth,
        response: LLMResponseTypes,
    ):
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        """
        Use this for the post call moderation with Guardrails
        """
        event_type: Final[GuardrailEventHooks] = GuardrailEventHooks.post_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            return

        notes: Final = tuple(
            note
            for choice in attribute_items(response, "choices")
            if (note := message_commentary(attribute_or_none(choice, "message")))
        )
        response_text: Final = convert_litellm_response_object_to_str(response)
        response_str: Final = "\n".join((*notes, response_text or "")) if notes else response_text
        if response_str is not None:
            await self.make_aporia_api_request(
                request_data=data,
                response_string=response_str,
                new_messages=data.get("messages", []),
            )

            add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)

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
    ):
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )
        from litellm.proxy.guardrails.guardrail_helpers import (
            should_proceed_based_on_metadata,
        )

        event_type: Final[GuardrailEventHooks] = GuardrailEventHooks.during_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            return

        # old implementation - backwards compatibility

        if (
            await should_proceed_based_on_metadata(
                data=data,
                guardrail_name=GUARDRAIL_NAME,
            )
            is False
        ):
            return

        new_messages: list[Mapping[str, object]] | None = None
        if "messages" in data and isinstance(data["messages"], list):
            new_messages = self.transform_messages(messages=data["messages"])

        if new_messages is not None:
            await self.make_aporia_api_request(
                request_data=data,
                new_messages=new_messages,
            )
            add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
        else:
            verbose_proxy_logger.warning("Aporia AI: not running guardrail. No messages in data")

    @staticmethod
    def get_config_model() -> "type[AporiaGuardrailConfigModel]":
        from litellm.types.proxy.guardrails.guardrail_hooks.aporia_ai import (
            AporiaGuardrailConfigModel,
        )

        return AporiaGuardrailConfigModel
