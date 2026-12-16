"""
Translate from OpenAI's `/v1/chat/completions` to Sagemaker's `/invoke`

In the Huggingface TGI format.
"""

import time
import types
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

from httpx._models import Headers, Response
from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.litellm_core_utils.core_helpers import as_object_list, json_contains, subscript
from litellm.litellm_core_utils.prompt_templates.factory import (
    prompt_factory,
    render_custom_prompt_template,
)
from litellm.llms.base_llm.chat.transformation import BaseConfig, BaseLLMException
from litellm.llms.base_llm.unparseable_response import unparseable_response_message
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse, Usage
from litellm.utils import token_counter

from ..common_utils import STR_KEYED_MAPPING, SagemakerError

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

_DECODED_JSON: Final = TypeAdapter(object)


def _concatenated(prefix: str, value: object) -> str:
    if isinstance(value, str):
        return prefix + value
    raise TypeError(f'can only concatenate str (not "{type(value).__name__}") to str')


class SagemakerConfig(BaseConfig):
    """
    Reference: https://d-uuwbxj1u4cnu.studio.us-west-2.sagemaker.aws/jupyter/default/lab/workspaces/auto-q/tree/DemoNotebooks/meta-textgeneration-llama-2-7b-SDK_1.ipynb
    """

    max_new_tokens: int | None = None
    max_completion_tokens: int | None = None
    top_p: float | None = None
    temperature: float | None = None
    return_full_text: bool | None = None

    def __init__(
        self,
        max_new_tokens: int | None = None,
        max_completion_tokens: int | None = None,
        top_p: float | None = None,
        temperature: float | None = None,
        return_full_text: bool | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = types.MappingProxyType(locals().copy())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @classmethod
    def get_config(cls):
        return super().get_config()

    def get_error_class(self, error_message: str, status_code: int, headers: dict | Headers) -> BaseLLMException:
        return SagemakerError(message=error_message, status_code=status_code, headers=headers)

    def get_supported_openai_params(self, model: str) -> list[str]:
        return [
            "stream",
            "temperature",
            "max_tokens",
            "max_completion_tokens",
            "top_p",
            "stop",
            "n",
        ]

    def map_openai_params(
        self,
        non_default_params: dict[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        for param, value in non_default_params.items():
            if param == "temperature":
                if value == 0.0 or value == 0:
                    # hugging face exception raised when temp==0
                    # Failed: Error occurred: HuggingfaceException - Input validation error: `temperature` must be strictly positive
                    if not non_default_params.get("aws_sagemaker_allow_zero_temp", False):
                        value = 0.01

                optional_params["temperature"] = value
            if param == "top_p":
                optional_params["top_p"] = value
            if param == "n":
                optional_params["best_of"] = value
                optional_params["do_sample"] = True  # Need to sample if you want best of for hf inference endpoints
            if param == "stream":
                optional_params["stream"] = value
            if param == "stop":
                optional_params["stop"] = value
            if param == "max_tokens":
                # HF TGI raises the following exception when max_new_tokens==0
                # Failed: Error occurred: HuggingfaceException - Input validation error: `max_new_tokens` must be strictly positive
                if value == 0:
                    value = 1
                optional_params["max_new_tokens"] = value
            if param == "max_completion_tokens":
                optional_params["max_new_tokens"] = value
        non_default_params.pop("aws_sagemaker_allow_zero_temp", None)
        return optional_params

    def _transform_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        custom_prompt_dict: dict,
        hf_model_name: str | None,
    ) -> str:
        if model in custom_prompt_dict:
            # check if the model has a registered custom prompt
            model_prompt_details = custom_prompt_dict[model]
            prompt = render_custom_prompt_template(
                template=model_prompt_details, messages=messages, model=model, llm_provider="sagemaker"
            )
        elif hf_model_name in custom_prompt_dict:
            # check if the base huggingface model has a registered custom prompt
            model_prompt_details = custom_prompt_dict[hf_model_name]
            prompt = render_custom_prompt_template(
                template=model_prompt_details, messages=messages, model=model, llm_provider="sagemaker"
            )
        else:
            if hf_model_name is None:
                if "llama-2" in model.lower():  # llama-2 model
                    if "chat" in model.lower():  # apply llama2 chat template
                        hf_model_name = "meta-llama/Llama-2-7b-chat-hf"
                    else:  # apply regular llama2 template
                        hf_model_name = "meta-llama/Llama-2-7b"
            hf_model_name = (
                hf_model_name or model
            )  # pass in hf model name for pulling it's prompt template - (e.g. `hf_model_name="meta-llama/Llama-2-7b-chat-hf` applies the llama2 chat template to the prompt)
            prompt: str = prompt_factory(model=hf_model_name, messages=messages)

        return prompt

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: dict,
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        inference_params: Final = {
            key: value for key, value in STR_KEYED_MAPPING.validate_python(optional_params).items() if key != "model_id"
        }
        stream: Final = inference_params.pop("stream", False)
        data: Final[dict[str, object]] = {"parameters": inference_params}
        if stream is True:
            data["stream"] = True

        custom_prompt_dict: Final = litellm_params.get("custom_prompt_dict", None) or litellm.custom_prompt_dict

        hf_model_name: Final = litellm_params.get("hf_model_name", None)

        prompt: Final = self._transform_prompt(
            model=model,
            messages=messages,
            custom_prompt_dict=custom_prompt_dict,
            hf_model_name=hf_model_name,
        )
        data["inputs"] = prompt

        return data

    async def async_transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: dict[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        return await asyncify(self.transform_request)(model, messages, optional_params, litellm_params, headers)

    def transform_response(
        self,
        model: str,
        raw_response: Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        completion_response: Final = _DECODED_JSON.validate_python(raw_response.json())
        ## LOGGING
        logging_obj.post_call(
            input=messages,
            api_key="",
            original_response=completion_response,
            additional_args={"complete_input_dict": request_data},
        )

        prompt: Final = request_data["inputs"]

        ## RESPONSE OBJECT
        try:
            completion_response_list: Final = as_object_list(completion_response)
            completion_response_choices: Final = (
                completion_response if completion_response_list is None else completion_response_list[0]
            )
            completion_output = ""
            if json_contains(completion_response_choices, "generation"):
                completion_output = _concatenated(
                    completion_output, subscript(completion_response_choices, "generation")
                )
            elif json_contains(completion_response_choices, "generated_text"):
                completion_output = _concatenated(
                    completion_output, subscript(completion_response_choices, "generated_text")
                )

            # check if the prompt template is part of output, if so - filter it out
            if completion_output.startswith(prompt) and "<s>" in prompt:
                completion_output = completion_output.replace(prompt, "", 1)

            model_response.choices[0].message.content = completion_output
        except Exception as e:
            raise SagemakerError(
                message=unparseable_response_message(raw_response, e),
                status_code=500,
            ) from None

        ## CALCULATING USAGE - baseten charges on time, not tokens - have some mapping of cost here.
        prompt_tokens: Final = token_counter(
            text=prompt, count_response_tokens=True
        )  # doesn't apply any default token count from openai's chat template
        response_message: Final = model_response.choices[0].message
        completion_tokens: Final = token_counter(
            text=response_message.content,
            count_response_tokens=True,
        )

        model_response.created = int(time.time())
        model_response.model = model
        usage: Final = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        setattr(model_response, "usage", usage)
        return model_response

    def validate_environment(
        self,
        headers: dict[str, object] | None,
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        headers = {"Content-Type": "application/json"}

        if headers is not None:
            headers = {"Content-Type": "application/json", **headers}

        return headers
