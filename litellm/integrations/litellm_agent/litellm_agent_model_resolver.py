"""
Hook for LiteLLM that strips the litellm_agent/ prefix from model names.

When model is litellm_agent/gpt-3.5-turbo, this hook replaces it with gpt-3.5-turbo
before the completion call, similar to langfuse/model resolution.
"""

from collections.abc import Mapping, Sequence
from typing import Final

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.types.llms.openai import AllMessageValues
from litellm.types.prompts.init_prompts import PromptSpec
from litellm.types.utils import LlmProviders, StandardCallbackDynamicParams

LITELLM_AGENT_PREFIX: Final = "litellm_agent/"


def routes_behind_the_agent_prefix(model: object, custom_llm_provider: object) -> bool:
    return isinstance(model, str) and model.startswith(LITELLM_AGENT_PREFIX) and not custom_llm_provider


def provider_the_call_names(custom_llm_provider: object, use_litellm_proxy: object) -> object:
    sends_to_a_litellm_gateway: Final = use_litellm_proxy is True or (
        litellm.LiteLLMProxyChatConfig.should_use_litellm_proxy_by_default(litellm_params=None)
    )
    return (
        LlmProviders.LITELLM_PROXY.value
        if sends_to_a_litellm_gateway and not custom_llm_provider
        else custom_llm_provider
    )


class LiteLLMAgentModelResolver(CustomLogger):
    """
    CustomLogger that strips litellm_agent/ prefix from model names.

    Enables model configs like litellm_agent/gpt-3.5-turbo to resolve to gpt-3.5-turbo.
    """

    def get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: str | None,
        prompt_variables: Mapping[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_spec: PromptSpec | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        """
        Strip litellm_agent/ prefix from model name.

        Returns:
            (resolved_model, messages, non_default_params)
        """
        if ignore_prompt_manager_model:
            return model, messages, non_default_params
        resolved_model: Final = model.replace(LITELLM_AGENT_PREFIX, "", 1)
        return resolved_model, messages, non_default_params

    async def async_get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: str | None,
        prompt_variables: Mapping[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        litellm_logging_obj: object,
        prompt_spec: PromptSpec | None = None,
        tools: Sequence[Mapping[str, object]] | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        """Async delegate to get_chat_completion_prompt."""
        return self.get_chat_completion_prompt(
            model=model,
            messages=messages,
            non_default_params=non_default_params,
            prompt_id=prompt_id,
            prompt_variables=prompt_variables,
            dynamic_callback_params=dynamic_callback_params,
            prompt_spec=prompt_spec,
            prompt_label=prompt_label,
            prompt_version=prompt_version,
            ignore_prompt_manager_model=ignore_prompt_manager_model,
            ignore_prompt_manager_optional_params=ignore_prompt_manager_optional_params,
        )
