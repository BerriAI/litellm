"""
Support for o1 and o3 model families

https://platform.openai.com/docs/guides/reasoning

Translations handled by LiteLLM:
- modalities: image => drop param (if user opts in to dropping param)
- role: system ==> translate to role 'user'
- streaming => faked by LiteLLM
- Tools, response_format =>  drop param (if user opts in to dropping param)
- Logprobs => drop param (if user opts in to dropping param)
- Temperature => drop param (if user opts in to dropping param)
"""

from typing import Final

import litellm
from litellm import verbose_logger
from litellm.litellm_core_utils.prompt_templates.json_schema_utils import strict_response_format_update
from litellm.types.llms.openai import AllMessageValues
from litellm.utils import get_model_info, supports_reasoning

from ...openai.chat.o_series_transformation import OpenAIOSeriesConfig
from .gpt_transformation import sanitized_tools_update


class AzureOpenAIO1Config(OpenAIOSeriesConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Get the supported OpenAI params for the Azure O-Series models
        """
        all_openai_params: Final = litellm.OpenAIGPTConfig().get_supported_openai_params(model=model)
        non_supported_params: Final = [
            "logprobs",
            "top_p",
            "presence_penalty",
            "frequency_penalty",
            "top_logprobs",
        ]

        o_series_only_param: Final = self._get_o_series_only_params(model)

        all_openai_params.extend(o_series_only_param)
        return [param for param in all_openai_params if param not in non_supported_params]

    def _get_o_series_only_params(self, model: str) -> list[str]:
        """
        Helper function to get the o-series only params for the model

        - reasoning_effort
        """
        o_series_only_param: Final[list[str]] = []

        #########################################################
        # Case 1: If the model is recognized and in litellm model cost map
        # then check if it supports reasoning
        #########################################################
        if model in litellm.model_list_set:
            if supports_reasoning(model):
                o_series_only_param.append("reasoning_effort")
        #########################################################
        # Case 2: If the model is not recognized, then we assume it supports reasoning
        # This is critical because several users tend to use custom deployment names
        # for azure o-series models.
        #########################################################
        else:
            o_series_only_param.append("reasoning_effort")

        return o_series_only_param

    def should_fake_stream(
        self,
        model: str | None,
        stream: bool | None,
        custom_llm_provider: str | None = None,
    ) -> bool:
        """
        Currently no Azure O Series models support native streaming.
        """

        if stream is not True:
            return False

        if model and "o3" in model:  # o3 models support streaming - https://github.com/BerriAI/litellm/issues/8274
            return False

        if model is not None:
            try:
                model_info: Final = get_model_info(
                    model=model, custom_llm_provider=custom_llm_provider
                )  # allow user to override default with model_info={"supports_native_streaming": true}

                if (
                    model_info.get("supports_native_streaming") is True
                ):  # allow user to override default with model_info={"supports_native_streaming": true}
                    return False
            except Exception as e:
                verbose_logger.debug("Error getting model info in AzureOpenAIO1Config: %s", e)
        return True

    def is_o_series_model(self, model: str) -> bool:
        return "o1" in model or "o3" in model or "o4" in model or "o_series/" in model

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict[str, object]:
        model = model.replace("o_series/", "")  # handle o_series/my-random-deployment-name
        flattened_params: Final = {
            **optional_params,
            **sanitized_tools_update(optional_params),
            **strict_response_format_update(optional_params),
        }
        return super().transform_request(model, messages, flattened_params, litellm_params, headers)
