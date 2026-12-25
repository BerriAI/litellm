"""
Handles transforming requests for `bedrock/invoke/{qwen2} models`

Inherits from `AmazonQwen3Config` since Qwen2 and Qwen3 architectures are mostly similar.
The main difference is in the response format: Qwen2 uses "text" field while Qwen3 uses "generation" field.

Qwen2 + Invoke API Tutorial: https://docs.aws.amazon.com/bedrock/latest/userguide/invoke-imported-model.html
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import ConfigDict, TypeAdapter

from litellm.llms.bedrock.chat.invoke_transformations.amazon_qwen3_transformation import (
    AmazonQwen3Config,
)
from litellm.llms.bedrock.chat.invoke_transformations.base_invoke_transformation import (
    LiteLLMLoggingObj,
)
from litellm.llms.bedrock.common_utils import bedrock_error_in_success_body
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse, Usage

if TYPE_CHECKING:
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_TEXT: Final = TypeAdapter(str, config=ConfigDict(strict=True, hide_input_in_errors=True))


class AmazonQwen2Config(AmazonQwen3Config):
    """
    Config for sending `qwen2` requests to `/bedrock/invoke/`

    Inherits from AmazonQwen3Config since Qwen2 and Qwen3 architectures are mostly similar.
    The main difference is in the response format: Qwen2 uses "text" field while Qwen3 uses "generation" field.

    Reference: https://docs.aws.amazon.com/bedrock/latest/userguide/invoke-imported-model.html
    """

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: Mapping[str, object],
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        """
        Transform Qwen2 Bedrock response to OpenAI format

        Qwen2 uses "text" field, but we also support "generation" field for compatibility.
        """
        success_body_error: Final = bedrock_error_in_success_body(raw_response)
        if success_body_error is not None:
            raise success_body_error
        try:
            response_data: Final = _JSON_OBJECT.validate_python(raw_response.json())

            # Extract the generated text - Qwen2 uses "text" field, but also support "generation" for compatibility
            generated_text = _TEXT.validate_python(response_data.get("generation", "") or response_data.get("text", ""))

            # Clean up the response (remove assistant start token if present)
            generated_text = generated_text.removeprefix("<|im_start|>assistant\n")
            generated_text = generated_text.removesuffix("<|im_end|>")

            # Set the content in the existing model_response structure
            if hasattr(model_response, "choices") and len(model_response.choices) > 0:
                choice: Final = model_response.choices[0]
                choice.message.content = generated_text
                choice.finish_reason = "stop"

            # Set usage information if available in response
            if "usage" in response_data:
                usage_data: Final = _JSON_OBJECT.validate_python(response_data["usage"])
                setattr(
                    model_response,
                    "usage",
                    Usage.model_validate(
                        {
                            "prompt_tokens": usage_data.get("prompt_tokens", 0),
                            "completion_tokens": usage_data.get("completion_tokens", 0),
                            "total_tokens": usage_data.get("total_tokens", 0),
                        }
                    ),
                )

            return model_response

        except Exception as e:
            if logging_obj:
                logging_obj.post_call(
                    input=messages,
                    api_key=api_key,
                    original_response=raw_response,
                    additional_args={"error": str(e)},
                )
            raise e
