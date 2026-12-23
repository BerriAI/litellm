"""
Translate from OpenAI's `/v1/chat/completions` to Sagemaker's `/invocations` API

Called if Sagemaker endpoint supports HF Messages API.

LiteLLM Docs: https://docs.litellm.ai/docs/providers/aws_sagemaker#sagemaker-messages-api
Huggingface Docs: https://huggingface.co/docs/text-generation-inference/en/messages_api
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Final, cast

import httpx
from httpx._models import Headers

from litellm.litellm_core_utils.aws_partition import get_aws_dns_suffix
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.logging_utils import track_llm_api_timing
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.llms.bedrock.web_identity_session_policy import SAGEMAKER_SESSION_POLICY, WebIdentitySessionPolicy
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
    get_httpx_client,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import LlmProviders

from ...openai.chat.gpt_transformation import OpenAIGPTConfig
from ..common_utils import (
    INFERENCE_COMPONENT_HEADER,
    OBJECT_KEYED_MAPPING,
    STR_KEYED_MAPPING,
    AWSEventStreamDecoder,
    SagemakerError,
    client_error,
    http_error_details,
    inference_component_name,
    with_inference_component_hint,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


class SagemakerChatConfig(OpenAIGPTConfig, BaseAWSLLM):
    _web_identity_session_policy: ClassVar[WebIdentitySessionPolicy] = SAGEMAKER_SESSION_POLICY

    def __init__(self, **kwargs):
        OpenAIGPTConfig.__init__(self, **kwargs)
        BaseAWSLLM.__init__(self, **kwargs)

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | Headers
    ) -> BaseLLMException:
        response_headers: Final = Headers(
            {str(name): str(value) for name, value in OBJECT_KEYED_MAPPING.validate_python(headers).items()}
        )
        caller_status, message = http_error_details(status_code, response_headers, error_message)
        return SagemakerError(
            status_code=caller_status, message=with_inference_component_hint(message, "completion"), headers=headers
        )

    def validate_environment(
        self,
        headers: dict[object, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[object, object]:
        component_name: Final = inference_component_name(
            STR_KEYED_MAPPING.validate_python(optional_params),
            drops_unsupported_params(STR_KEYED_MAPPING.validate_python(litellm_params).get("drop_params")),
        )
        if isinstance(component_name, SagemakerError):
            raise component_name
        if component_name is None:
            return headers
        other_headers: Final = {
            name: value
            for name, value in OBJECT_KEYED_MAPPING.validate_python(headers).items()
            if not isinstance(name, str) or name.lower() != INFERENCE_COMPONENT_HEADER.lower()
        }
        return {**other_headers, INFERENCE_COMPONENT_HEADER: component_name}

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: matches the base chat transform signature
        optional_params: dict[str, object],  # mutable-ok: matches the base chat transform signature
        litellm_params: dict[str, object],  # mutable-ok: matches the base chat transform signature
        headers: dict[str, object],  # mutable-ok: matches the base chat transform signature
    ) -> dict[str, object]:  # mutable-ok: the handler sends this body straight to httpx
        request: Final[dict[str, object]] = super().transform_request(  # mutable-ok: base transform returns a dict
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )
        header_only_params: Final = frozenset((*self.aws_authentication_params, "model_id"))
        container_request: Final = {key: value for key, value in request.items() if key not in header_only_params}
        served_model_name: Final = litellm_params.get("hf_model_name")
        if not isinstance(served_model_name, str):
            return container_request
        return {**container_request, "model": served_model_name}

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        aws_region_name: Final = self._get_aws_region_name(
            optional_params=optional_params,
            model=model,
            model_id=None,
        )
        dns_suffix: Final = get_aws_dns_suffix(aws_region_name)
        if stream is True:
            api_base = f"https://runtime.sagemaker.{aws_region_name}.{dns_suffix}/endpoints/{model}/invocations-response-stream"
        else:
            api_base = f"https://runtime.sagemaker.{aws_region_name}.{dns_suffix}/endpoints/{model}/invocations"

        sagemaker_base_url: Final = cast(str | None, optional_params.get("sagemaker_base_url"))
        if sagemaker_base_url is not None:
            api_base = sagemaker_base_url

        return api_base

    def sign_request(
        self,
        headers: dict[str, object],
        optional_params: dict[str, object],
        request_data: dict[str, object],
        api_base: str,
        api_key: str | None = None,
        model: str | None = None,
        stream: bool | None = None,
        fake_stream: bool | None = None,
    ) -> tuple[dict[str, object], bytes | None]:
        return self._sign_request(
            service_name="sagemaker",
            headers=headers,
            optional_params=optional_params,
            request_data=request_data,
            api_base=api_base,
            model=model,
            stream=stream,
            fake_stream=fake_stream,
        )

    @property
    def has_custom_stream_wrapper(self) -> bool:
        return True

    @property
    def supports_stream_param_in_request_body(self) -> bool:
        return False

    @track_llm_api_timing()
    def get_sync_custom_stream_wrapper(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj,
        api_base: str,
        headers: dict[str, object],
        data: dict[str, object],
        messages: Sequence[object],
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
        *,
        litellm_params: Mapping[str, object],
        timeout: float | httpx.Timeout | None = None,
    ) -> CustomStreamWrapper:
        if client is None or isinstance(client, AsyncHTTPHandler):
            client = get_httpx_client(params={})

        try:
            response: Final = client.post(
                api_base,
                headers=headers,
                data=signed_json_body if signed_json_body is not None else data,
                stream=True,
                logging_obj=logging_obj,
            )
        except httpx.HTTPStatusError as e:
            raise client_error(e, "completion")

        if response.status_code != 200:
            raise SagemakerError(status_code=response.status_code, message=response.text)

        custom_stream_decoder: Final = AWSEventStreamDecoder(model="", is_messages_api=True)
        completion_stream: Final = custom_stream_decoder.iter_bytes(
            response.iter_bytes(), response_headers=response.headers
        )

        streaming_response: Final = CustomStreamWrapper(
            completion_stream=completion_stream,
            model=model,
            custom_llm_provider=custom_llm_provider,
            logging_obj=logging_obj,
        )
        return streaming_response

    @track_llm_api_timing()
    async def get_async_custom_stream_wrapper(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj,
        api_base: str,
        headers: dict[str, object],
        data: dict[str, object],
        messages: Sequence[object],
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
        *,
        litellm_params: Mapping[str, object],
        timeout: float | httpx.Timeout | None = None,
    ) -> CustomStreamWrapper:
        if client is None or isinstance(client, HTTPHandler):
            try:
                llm_provider = LlmProviders(custom_llm_provider)
            except ValueError:
                llm_provider = LlmProviders.SAGEMAKER_CHAT
            client = get_async_httpx_client(llm_provider=llm_provider, params={})

        try:
            response: Final = await client.post(
                api_base,
                headers=headers,
                data=signed_json_body if signed_json_body is not None else data,
                stream=True,
                logging_obj=logging_obj,
            )
        except httpx.HTTPStatusError as e:
            raise client_error(e, "completion")

        if response.status_code != 200:
            raise SagemakerError(status_code=response.status_code, message=response.text)

        custom_stream_decoder: Final = AWSEventStreamDecoder(model="", is_messages_api=True)
        completion_stream: Final = custom_stream_decoder.aiter_bytes(
            response.aiter_bytes(), response_headers=response.headers
        )

        streaming_response: Final = CustomStreamWrapper(
            completion_stream=completion_stream,
            model=model,
            custom_llm_provider=custom_llm_provider,
            logging_obj=logging_obj,
        )
        return streaming_response
