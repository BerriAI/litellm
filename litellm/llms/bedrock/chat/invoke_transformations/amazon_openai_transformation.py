"""
Transformation for Bedrock imported models that use OpenAI Chat Completions format.

Use this for models imported into Bedrock that accept the OpenAI API format.
Model format: bedrock/openai/<model-id>

Example: bedrock/openai/arn:aws:bedrock:us-east-1:123456789012:imported-model/abc123
"""

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

import httpx

from litellm.litellm_core_utils.get_litellm_params import stored_control_options
from litellm.litellm_core_utils.logging_utils import track_llm_api_timing
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.llms.bedrock.chat.invoke_handler import make_call, make_sync_call
from litellm.llms.bedrock.common_utils import BedrockError
from litellm.llms.bedrock.request_metadata import (
    bedrock_request_metadata_headers,
    merge_bedrock_invoke_headers,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.passthrough.utils import CommonUtils
from litellm.types.llms.openai import AllMessageValues

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


class AmazonBedrockOpenAIConfig(OpenAIGPTConfig, BaseAWSLLM):
    """
    Configuration for Bedrock imported models that use OpenAI Chat Completions format.

    This class handles the transformation of requests and responses for Bedrock
    imported models that accept the OpenAI API format directly.

    Inherits from OpenAIGPTConfig to leverage standard OpenAI parameter handling
    and response transformation, while adding Bedrock-specific URL generation
    and AWS request signing.

    Usage:
        model = "bedrock/openai/arn:aws:bedrock:us-east-1:123456789012:imported-model/abc123"
    """

    def __init__(self, **kwargs):
        OpenAIGPTConfig.__init__(self, **kwargs)
        BaseAWSLLM.__init__(self, **kwargs)

    @property
    def custom_llm_provider(self) -> str | None:
        return "bedrock"

    def _get_openai_model_id(self, model: str) -> str:
        """
        Extract the actual model ID from the LiteLLM model name.

        Input format: bedrock/openai/<model-id>
        Returns: <model-id>
        """
        # Remove bedrock/ prefix if present
        model = model.removeprefix("bedrock/")

        # Remove openai/ prefix
        model = model.removeprefix("openai/")

        return model

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict,
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        """
        Get the complete URL for the Bedrock invoke endpoint.

        Uses the standard Bedrock invoke endpoint format.
        """
        model_id = self._get_openai_model_id(model)

        # Get AWS region
        aws_region_name: Final = self._get_aws_region_name(optional_params=optional_params, model=model)

        # Get runtime endpoint
        aws_bedrock_runtime_endpoint: Final = optional_params.get("aws_bedrock_runtime_endpoint", None)
        endpoint_url, proxy_endpoint_url = self.get_runtime_endpoint(
            api_base=api_base,
            aws_bedrock_runtime_endpoint=aws_bedrock_runtime_endpoint,
            aws_region_name=aws_region_name,
        )

        # Encode model ID for ARNs (e.g., :imported-model/ -> :imported-model%2F)
        model_id = CommonUtils.encode_bedrock_runtime_modelid_arn(model_id)

        invoke_route: Final = "invoke-with-response-stream" if stream else "invoke"
        return join_api_base(endpoint_url, f"model/{model_id}/{invoke_route}")

    def sign_request(
        self,
        headers: dict[str, object],
        optional_params: dict[str, object],
        request_data: dict,
        api_base: str,
        api_key: str | None = None,
        model: str | None = None,
        stream: bool | None = None,
        fake_stream: bool | None = None,
    ) -> tuple[dict, bytes | None]:
        """
        Sign the request using AWS Signature Version 4.
        """
        return self._sign_request(
            service_name="bedrock",
            headers=headers,
            optional_params=optional_params,
            request_data=request_data,
            api_base=api_base,
            api_key=api_key,
            model=model,
            stream=stream,
            fake_stream=fake_stream,
        )

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict[str, object]:
        """
        Transform the request to OpenAI Chat Completions format for Bedrock imported models.

        Removes AWS-specific params and stream param (handled separately in URL),
        then delegates to parent class for standard OpenAI request transformation.
        """
        # Remove stream from optional_params as it's handled separately in URL
        optional_params.pop("stream", None)

        # Remove AWS-specific params that shouldn't be in the request body
        inference_params: Final = {k: v for k, v in optional_params.items() if k not in self.aws_authentication_params}

        # Use parent class transform_request for OpenAI format
        return super().transform_request(
            model=self._get_openai_model_id(model),
            messages=messages,
            optional_params=inference_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    def validate_environment(
        self,
        headers: dict[str, str],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:
        """
        Validate the environment and return headers.

        For Bedrock, we don't need Bearer token auth since we use AWS SigV4. This path signs the
        same ``/model/{id}/invoke`` endpoint as ``AmazonInvokeConfig``, so it owns the request
        metadata header on the same terms rather than letting a caller supply it.
        """
        owned_names, metadata_headers = bedrock_request_metadata_headers(litellm_params)
        return merge_bedrock_invoke_headers(headers, (), metadata_headers, owned_names)

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BedrockError:
        """Return the appropriate error class for Bedrock."""
        return BedrockError(status_code=status_code, message=error_message, headers=headers)

    @property
    def has_custom_stream_wrapper(self) -> bool:
        return True

    @property
    def supports_stream_param_in_request_body(self) -> bool:
        return False

    @track_llm_api_timing()
    async def get_async_custom_stream_wrapper(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj,
        api_base: str,
        headers: Mapping[str, object],
        data: Mapping[str, object],
        messages: Sequence[AllMessageValues],
        client: AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
        *,
        litellm_params: Mapping[str, object],
        optional_params: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> CustomStreamWrapper:
        completion_stream, response_headers = await make_call(
            client=client,
            api_base=api_base,
            headers=dict(headers),
            data=json.dumps(data),
            signed_json_body=signed_json_body,
            model=model,
            messages=list(messages),
            logging_obj=logging_obj,
            bedrock_invoke_provider="openai",
            stream_chunk_size=stored_control_options(litellm_params).stream_chunk_size,
            timeout=timeout,
            optional_params=optional_params,
        )
        return CustomStreamWrapper(
            completion_stream=completion_stream,
            model=model,
            custom_llm_provider="bedrock",
            logging_obj=logging_obj,
            _response_headers=response_headers,
        )

    @track_llm_api_timing()
    def get_sync_custom_stream_wrapper(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj,
        api_base: str,
        headers: Mapping[str, object],
        data: Mapping[str, object],
        messages: Sequence[AllMessageValues],
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
        *,
        litellm_params: Mapping[str, object],
        optional_params: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> CustomStreamWrapper:
        completion_stream, response_headers = make_sync_call(
            client=client if isinstance(client, HTTPHandler) else None,
            api_base=api_base,
            headers=dict(headers),
            data=json.dumps(data),
            signed_json_body=signed_json_body,
            model=model,
            messages=list(messages),
            logging_obj=logging_obj,
            bedrock_invoke_provider="openai",
            stream_chunk_size=stored_control_options(litellm_params).stream_chunk_size,
            timeout=timeout,
            optional_params=optional_params,
        )
        return CustomStreamWrapper(
            completion_stream=completion_stream,
            model=model,
            custom_llm_provider="bedrock",
            logging_obj=logging_obj,
            _response_headers=response_headers,
        )
