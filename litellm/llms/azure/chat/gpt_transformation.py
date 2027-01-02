from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

from httpx._models import Headers, Response

import litellm
from litellm.integrations.anthropic_cache_control_hook import (
    AnthropicCacheControlHook,
    deployment_prompt_cache_breakpoint_support,
)
from litellm.litellm_core_utils.allowed_tools_tool_choice import azure_api_version_takes_tool_choice
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    drop_tool_reference_parts_from_tool_messages,
    fill_empty_content_on_reasoning_only_assistant_messages,
    hoist_images_from_tool_messages,
    strip_answer_annotations,
    system_messages_first,
)
from litellm.litellm_core_utils.prompt_templates.factory import (
    convert_to_azure_openai_messages,
)
from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
    flatten_combinators_and_drop_non_python_regex_patterns,
    strict_response_format_update,
    tool_with_sanitized_parameters,
)
from litellm.litellm_core_utils.prompt_templates.prompt_cache_breakpoint_utils import (
    chat_completion_prompt_cache_breakpoints_for_wire,
    without_prompt_cache_breakpoints,
)
from litellm.litellm_core_utils.token_counter import is_openai_model
from litellm.llms.base_llm.base_utils import map_developer_role_to_system_role
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.openai.chat.gpt_reasoning_transformation import GPT_REASONING_SERIES_MARKERS, is_chat_latest_name
from litellm.types.llms.azure import (
    API_VERSION_MONTH_SUPPORTED_RESPONSE_FORMAT,
    API_VERSION_YEAR_SUPPORTED_RESPONSE_FORMAT,
)
from litellm.types.utils import ModelResponse
from litellm.utils import supports_service_tier

from ....exceptions import UnsupportedParamsError
from ....types.llms.openai import AllMessageValues
from ...base_llm.chat.transformation import BaseConfig
from ..common_utils import AzureOpenAIError

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LoggingClass = LiteLLMLoggingObj
else:
    LoggingClass = Any


_NO_TOOLS_UPDATE: Final[Mapping[str, object]] = MappingProxyType({})
_NO_RESPONSE_FORMAT_UPDATE: Final[Mapping[str, object]] = MappingProxyType({})


def azure_strict_response_format_update(
    model: str, optional_params: Mapping[str, object], litellm_params: Mapping[str, object]
) -> Mapping[str, object]:
    """
    Only a deployment whose base_model, or else its name, is an OpenAI model that LiteLLM does not route as
    Azure o-series gets the rewrite, since the o-series and the other models Azure serves may read the schema
    differently.
    """
    base_model: Final = litellm_params.get("base_model")
    served_model: Final = base_model if isinstance(base_model, str) and base_model else model
    is_rewritten: Final = is_openai_model(served_model) and not litellm.AzureOpenAIO1Config().is_o_series_model(
        served_model
    )
    return strict_response_format_update(optional_params) if is_rewritten else _NO_RESPONSE_FORMAT_UPDATE


def sanitized_tools_update(optional_params: Mapping[str, object]) -> Mapping[str, object]:
    tools: Final = optional_params.get("tools")
    if not isinstance(tools, list):
        return _NO_TOOLS_UPDATE
    sanitized: Final = [
        tool_with_sanitized_parameters(tool, flatten_combinators_and_drop_non_python_regex_patterns)
        if isinstance(tool, dict)
        else tool
        for tool in tools
    ]
    return MappingProxyType({"tools": sanitized})


class AzureOpenAIConfig(BaseConfig):
    """
    Reference: https://learn.microsoft.com/en-us/azure/ai-services/openai/reference#chat-completions

    The class `AzureOpenAIConfig` provides configuration for the OpenAI's Chat API interface, for use with Azure. Below are the parameters::

    - `frequency_penalty` (number or null): Defaults to 0. Allows a value between -2.0 and 2.0. Positive values penalize new tokens based on their existing frequency in the text so far, thereby minimizing repetition.

    - `function_call` (string or object): This optional parameter controls how the model calls functions.

    - `functions` (array): An optional parameter. It is a list of functions for which the model may generate JSON inputs.

    - `logit_bias` (map): This optional parameter modifies the likelihood of specified tokens appearing in the completion.

    - `max_tokens` (integer or null): This optional parameter helps to set the maximum number of tokens to generate in the chat completion.

    - `n` (integer or null): This optional parameter helps to set how many chat completion choices to generate for each input message.

    - `presence_penalty` (number or null): Defaults to 0. It penalizes new tokens based on if they appear in the text so far, hence increasing the model's likelihood to talk about new topics.

    - `stop` (string / array / null): Specifies up to 4 sequences where the API will stop generating further tokens.

    - `temperature` (number or null): Defines the sampling temperature to use, varying between 0 and 2.

    - `top_p` (number or null): An alternative to sampling with temperature, used for nucleus sampling.
    """

    def __init__(
        self,
        frequency_penalty: int | None = None,
        function_call: str | Mapping[str, object] | None = None,
        functions: Sequence[object] | None = None,
        logit_bias: Mapping[str, object] | None = None,
        max_tokens: int | None = None,
        n: int | None = None,
        presence_penalty: int | None = None,
        stop: str | Sequence[object] | None = None,
        temperature: int | None = None,
        top_p: int | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = dict(locals())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    def translate_developer_role_to_system_role(
        self,
        messages: Sequence[AllMessageValues],
        *,
        model: str,
        custom_llm_provider: str | None,
        api_base: str | None,
        model_info: object,
    ) -> Sequence[AllMessageValues]:
        """
        Azure OpenAI accepts `system` messages at any position, so a developer message
        only changes role. Declared here so `AzureOpenAIGPT5Config` resolves to it
        ahead of the OpenAI-compatible hoist it also inherits.
        """
        return map_developer_role_to_system_role(messages=messages)

    @classmethod
    def get_config(cls):
        return super().get_config()

    def get_supported_openai_params(self, model: str) -> list[str]:
        return [
            "temperature",
            "n",
            "stream",
            "stream_options",
            "stop",
            "max_tokens",
            "max_completion_tokens",
            "tools",
            "tool_choice",
            "presence_penalty",
            "frequency_penalty",
            "logit_bias",
            "user",
            "function_call",
            "functions",
            "tools",
            "tool_choice",
            "top_p",
            "logprobs",
            "top_logprobs",
            "response_format",
            "seed",
            "extra_headers",
            "parallel_tool_calls",
            "prediction",
            "modalities",
            "audio",
            "web_search_options",
            "prompt_cache_key",
            "store",
            *(["service_tier"] if supports_service_tier(model=model, custom_llm_provider="azure") else []),
        ]

    @classmethod
    def requires_max_completion_tokens(cls, model: str) -> bool:
        """Whether Azure rejects the legacy ``max_tokens`` key for this deployment.

        Deliberately wider than ``AzureOpenAIGPT5Config.is_model_gpt_5_model``: the whole gpt-5
        name family needs the rename, including the ``gpt-5-chat*`` models that are excluded from
        the reasoning path by https://github.com/BerriAI/litellm/issues/13781.
        """
        deployment: Final = model.split("/")[-1]
        return (
            any(marker in deployment for marker in GPT_REASONING_SERIES_MARKERS)
            or is_chat_latest_name(model)
            or "gpt5_series" in model
        )

    def _is_response_format_supported_model(self, model: str) -> bool:
        """
        Determines if the model supports response_format.
        - Handles Azure deployment names (e.g., azure/gpt-4.1-suffix)
        - Normalizes model names (e.g., gpt-4-1 -> gpt-4.1)
        - Strips deployment-specific suffixes
        - Passes provider to supports_response_schema
        - Backwards compatible with previous model name patterns
        """
        import re

        # Normalize model name: e.g., gpt-3-5-turbo -> gpt-3.5-turbo
        normalized_model: Final = re.sub(r"(\d)-(\d)", r"\1.\2", model)

        if "gpt-3.5" in normalized_model or "gpt-35" in model:
            return False

        return True

    def _is_response_format_supported_api_version(self, api_version_year: str, api_version_month: str) -> bool:
        """
        - check if api_version is supported for response_format
        - returns True if the API version is equal to or newer than the supported version
        """
        api_year: Final = int(api_version_year)
        api_month: Final = int(api_version_month)
        supported_year: Final = int(API_VERSION_YEAR_SUPPORTED_RESPONSE_FORMAT)
        supported_month: Final = int(API_VERSION_MONTH_SUPPORTED_RESPONSE_FORMAT)

        # If the year is greater than supported year, it's definitely supported
        if api_year > supported_year:
            return True
        # If the year is less than supported year, it's not supported
        elif api_year < supported_year:
            return False
        # If same year, check if month is >= supported month
        else:
            return api_month >= supported_month

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
        api_version: str = "",
    ) -> dict:
        supported_openai_params: Final = self.get_supported_openai_params(model)
        renames_max_tokens: Final = self.requires_max_completion_tokens(model)
        api_version_times: Final = api_version.split("-")

        if len(api_version_times) >= 3:
            api_version_year = api_version_times[0]
            api_version_month = api_version_times[1]
            api_version_day = api_version_times[2]
        else:
            api_version_year = None
            api_version_month = None
            api_version_day = None

        for param, value in non_default_params.items():
            if param == "max_tokens" and renames_max_tokens:
                optional_params.setdefault("max_completion_tokens", value)
            elif param == "tool_choice":
                """
                This parameter requires API version 2023-12-01-preview or later

                tool_choice='required' is not supported as of 2024-05-01-preview
                """
                ## check if api version supports this param ##
                if api_version_year is None or api_version_month is None or api_version_day is None:
                    optional_params["tool_choice"] = value
                else:
                    if not azure_api_version_takes_tool_choice(api_version):
                        if not (litellm.drop_params is True or drop_params is True):
                            raise UnsupportedParamsError(
                                status_code=400,
                                message=f"""Azure does not support 'tool_choice', for api_version={api_version}. Bump your API version to '2023-12-01-preview' or later. This parameter requires 'api_version="2023-12-01-preview"' or later. Azure API Reference: https://learn.microsoft.com/en-us/azure/ai-services/openai/reference#chat-completions""",
                            )
                    elif value == "required" and (
                        api_version_year == "2024" and api_version_month <= "05"
                    ):  ## check if tool_choice value is supported ##
                        if litellm.drop_params is True or (drop_params is not None and drop_params is True):
                            pass
                        else:
                            raise UnsupportedParamsError(
                                status_code=400,
                                message=f"Azure does not support '{value}' as a {param} param, for api_version={api_version}. To drop 'tool_choice=required' for calls with this Azure API version, set `litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\nAzure API Reference: https://learn.microsoft.com/en-us/azure/ai-services/openai/reference#chat-completions",
                            )
                    else:
                        optional_params["tool_choice"] = value
            elif param == "response_format" and isinstance(value, dict):
                _is_response_format_supported_model = self._is_response_format_supported_model(model)

                if api_version_year is None or api_version_month is None:
                    is_response_format_supported_api_version = True
                else:
                    is_response_format_supported_api_version = self._is_response_format_supported_api_version(
                        api_version_year, api_version_month
                    )
                is_response_format_supported = (
                    is_response_format_supported_api_version and _is_response_format_supported_model
                )

                optional_params = self._add_response_format_to_tools(
                    optional_params=optional_params,
                    value=value,
                    is_response_format_supported=is_response_format_supported,
                )
            elif param == "tools" and isinstance(value, list):
                optional_params.setdefault("tools", [])
                optional_params["tools"].extend(value)
            elif param in supported_openai_params:
                optional_params[param] = value
        return optional_params

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: Mapping[str, object],
        headers: dict[str, object],
    ) -> dict[str, object]:
        ordered_messages: Final = system_messages_first(messages) if litellm.openai_system_messages_first else messages
        wire_messages: Final = self._with_wire_safe_prompt_cache_breakpoints(model, ordered_messages, litellm_params)
        stripped_messages: Final = drop_tool_reference_parts_from_tool_messages(wire_messages)
        filled_messages: Final = fill_empty_content_on_reasoning_only_assistant_messages(stripped_messages)
        azure_messages: Final = convert_to_azure_openai_messages(
            hoist_images_from_tool_messages([strip_answer_annotations(message) for message in filled_messages])
        )
        request_params: Final = MappingProxyType(
            {
                key: value
                for key, value in optional_params.items()
                if key != "tool_choice" or optional_params.get("tools") or optional_params.get("functions")
            }
        )
        return {
            "model": model,
            "messages": azure_messages,
            **request_params,
            **sanitized_tools_update(optional_params),
            **azure_strict_response_format_update(model, optional_params, litellm_params),
        }

    @staticmethod
    def _with_wire_safe_prompt_cache_breakpoints(
        model: str, messages: list[AllMessageValues], litellm_params: Mapping[str, object]
    ) -> list[AllMessageValues]:
        reads_breakpoints: Final = deployment_prompt_cache_breakpoint_support(model, "azure", litellm_params)
        drop_params: Final = drops_unsupported_params(litellm_params.get("drop_params"))
        if reads_breakpoints is True:
            return [
                AnthropicCacheControlHook.cache_control_as_prompt_cache_breakpoints(
                    chat_completion_prompt_cache_breakpoints_for_wire(message, drop_params)
                )
                for message in messages
            ]
        if not drop_params:
            return messages
        if reads_breakpoints is False:
            return [without_prompt_cache_breakpoints(message) for message in messages]
        return [chat_completion_prompt_cache_breakpoints_for_wire(message, drop_params=True) for message in messages]

    def transform_response(
        self,
        model: str,
        raw_response: Response,
        model_response: ModelResponse,
        logging_obj: LoggingClass,
        request_data: Mapping[str, object],
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        raise NotImplementedError(
            "Azure OpenAI handler.py has custom logic for transforming response, as it uses the OpenAI SDK."
        )

    def get_mapped_special_auth_params(self) -> dict[str, str]:
        return {"token": "azure_ad_token"}

    def map_special_auth_params(self, non_default_params: Mapping[str, object], optional_params: dict[str, object]):
        for param, value in non_default_params.items():
            if param == "token":
                optional_params["azure_ad_token"] = value
        return optional_params

    def get_eu_regions(self) -> list[str]:
        """
        Source: https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/models#gpt-4-and-gpt-4-turbo-model-availability
        """
        return ["europe", "sweden", "switzerland", "france", "uk"]

    def get_us_regions(self) -> list[str]:
        """
        Source: https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/models#gpt-4-and-gpt-4-turbo-model-availability
        """
        return [
            "us",
            "eastus",
            "eastus2",
            "eastus2euap",
            "eastus3",
            "southcentralus",
            "westus",
            "westus2",
            "westus3",
            "westus4",
        ]

    def get_error_class(self, error_message: str, status_code: int, headers: dict | Headers) -> BaseLLMException:
        return AzureOpenAIError(message=error_message, status_code=status_code, headers=headers)

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        raise NotImplementedError(
            "Azure OpenAI has custom logic for validating environment, as it uses the OpenAI SDK."
        )
