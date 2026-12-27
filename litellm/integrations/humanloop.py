"""
Humanloop integration

https://humanloop.com/
"""

from collections.abc import Mapping
from typing import Final, cast

import httpx2 as httpx
from pydantic import TypeAdapter
from typing_extensions import TypedDict

import litellm
from litellm.caching import DualCache
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, decoded_json_object, subscript
from litellm.llms.custom_httpx.http_handler import get_httpx_client
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.prompts.init_prompts import PromptSpec
from litellm.types.utils import StandardCallbackDynamicParams

from .custom_logger import CustomLogger

_DECODED_JSON: Final = TypeAdapter(object)


class PromptManagementClient(TypedDict):
    prompt_id: str
    prompt_template: list[AllMessageValues]
    model: str | None
    optional_params: dict[str, object] | None


class HumanLoopPromptManager(DualCache):
    @property
    def integration_name(self):
        return "humanloop"

    def _get_prompt_from_id_cache(self, humanloop_prompt_id: str) -> PromptManagementClient | None:
        return cast(PromptManagementClient | None, self.get_cache(key=humanloop_prompt_id))

    def _compile_prompt_helper(
        self, prompt_template: list[AllMessageValues], prompt_variables: Mapping[str, object]
    ) -> list[AllMessageValues]:
        """
        Helper function to compile the prompt by substituting variables in the template.

        Args:
            prompt_template: List[AllMessageValues]
            prompt_variables (dict): A dictionary of variables to substitute into the prompt template.

        Returns:
            list: A list of dictionaries with variables substituted.
        """
        compiled_prompts: Final[list[AllMessageValues]] = []

        for template in prompt_template:
            tc = template.get("content")
            if tc and isinstance(tc, str):
                formatted_template = tc.replace("{{", "{").replace("}}", "}")
                compiled_content = formatted_template.format(**prompt_variables)
                template["content"] = compiled_content
            compiled_prompts.append(template)

        return compiled_prompts

    def _get_prompt_from_id_api(self, humanloop_prompt_id: str, humanloop_api_key: str) -> PromptManagementClient:
        client: Final = get_httpx_client()

        base_url: Final = f"https://api.humanloop.com/v5/prompts/{humanloop_prompt_id}"

        response: Final = client.get(
            url=base_url,
            headers={
                "X-Api-Key": humanloop_api_key,
                "Content-Type": "application/json",
            },
        )

        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise Exception(f"Error getting prompt from Humanloop: {e.response.text}")

        json_response: Final = response.json()
        decoded_response: Final = _DECODED_JSON.validate_python(json_response)
        template_message: Final = subscript(decoded_response, "template")
        template_mapping: Final = as_str_mapping(template_message)
        template_list: Final = as_object_list(template_message)
        if template_mapping is not None:
            template_messages = [template_mapping]
        elif template_list is not None:
            template_messages = template_list
        else:
            raise ValueError(f"Invalid template message type: {type(template_message)}")
        template_model: Final = json_response["model"]
        optional_params: Final = {
            k: v for k, v in decoded_json_object(decoded_response).items() if k in litellm.OPENAI_CHAT_COMPLETION_PARAMS
        }
        return PromptManagementClient(
            prompt_id=humanloop_prompt_id,
            prompt_template=cast(list[AllMessageValues], template_messages),
            model=template_model,
            optional_params=optional_params,
        )

    def _get_prompt_from_id(self, humanloop_prompt_id: str, humanloop_api_key: str) -> PromptManagementClient:
        prompt = self._get_prompt_from_id_cache(humanloop_prompt_id)
        if prompt is None:
            prompt = self._get_prompt_from_id_api(humanloop_prompt_id, humanloop_api_key)
            self.set_cache(
                key=humanloop_prompt_id,
                value=prompt,
                ttl=litellm.HUMANLOOP_PROMPT_CACHE_TTL_SECONDS,
            )
        return prompt

    def compile_prompt(
        self,
        prompt_template: list[AllMessageValues],
        prompt_variables: Mapping[str, object] | None,
    ) -> list[AllMessageValues]:
        compiled_prompt: str | list[AllMessageValues] | None = None

        if prompt_variables is None:
            prompt_variables = {}

        compiled_prompt = self._compile_prompt_helper(
            prompt_template=prompt_template,
            prompt_variables=prompt_variables,
        )

        return compiled_prompt

    def _get_model_from_prompt(self, prompt_management_client: PromptManagementClient, model: str) -> str:
        if prompt_management_client["model"] is not None:
            return prompt_management_client["model"]
        else:
            return model.replace(f"{self.integration_name}/", "")


prompt_manager: Final = HumanLoopPromptManager()


class HumanloopLogger(CustomLogger):
    def get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: str | None,
        prompt_variables: dict[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_spec: PromptSpec | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[
        str,
        list[AllMessageValues],
        dict[str, object],
    ]:
        humanloop_api_key = dynamic_callback_params.get("humanloop_api_key") or get_secret_str("HUMANLOOP_API_KEY")

        if prompt_id is None:
            raise ValueError("prompt_id is required for Humanloop integration")

        if humanloop_api_key is None:
            return super().get_chat_completion_prompt(
                model=model,
                messages=messages,
                non_default_params=non_default_params,
                prompt_id=prompt_id,
                prompt_variables=prompt_variables,
                dynamic_callback_params=dynamic_callback_params,
                prompt_spec=prompt_spec,
            )

        prompt_template: Final = prompt_manager._get_prompt_from_id(
            humanloop_prompt_id=prompt_id, humanloop_api_key=humanloop_api_key
        )

        updated_messages: Final = prompt_manager.compile_prompt(
            prompt_template=prompt_template["prompt_template"],
            prompt_variables=prompt_variables,
        )

        prompt_template_optional_params: Final = prompt_template["optional_params"] or {}

        updated_non_default_params: Final = {
            **non_default_params,
            **prompt_template_optional_params,
        }

        model = prompt_manager._get_model_from_prompt(prompt_management_client=prompt_template, model=model)

        return model, updated_messages, updated_non_default_params
