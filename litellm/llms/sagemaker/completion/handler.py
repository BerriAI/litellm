import json
import types
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, ClassVar, Final, cast

import httpx
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.litellm_core_utils.aws_partition import get_aws_dns_suffix
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.optional_imports import ensure_optional_import
from litellm.llms.base_llm.embedding.transformation import extra_body_fields
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM, pop_aws_auth_params
from litellm.llms.bedrock.web_identity_session_policy import SAGEMAKER_SESSION_POLICY, WebIdentitySessionPolicy
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
    get_httpx_client,
)
from litellm.llms.custom_httpx.stream_close import SyncStreamThatClosesItsResponse
from litellm.types.llms.openai import AllMessageValues
from litellm.utils import (
    CustomStreamWrapper,
    EmbeddingResponse,
    ModelResponse,
    get_secret,
)

from ..common_utils import (
    STR_KEYED_MAPPING,
    AWSEventStreamDecoder,
    SagemakerError,
    client_error,
    inference_component_name,
)
from ..embedding.cohere_transformation import cohere_extra_body_params
from ..embedding.jumpstart_transformation import (
    dropped_body_fields,
    jumpstart_extra_body_params,
    without_dropped_jumpstart_fields,
)
from ..embedding.transformation import SagemakerEmbeddingConfig
from .transformation import SagemakerConfig

if TYPE_CHECKING:
    from botocore.awsrequest import HTTPHeaders
    from botocore.credentials import Credentials

    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

sagemaker_config: Final = SagemakerConfig()
_DECODED_JSON: Final = TypeAdapter(object)


class _PrepareRequestArgs(TypedDict):
    model: ReadOnly[str]
    data: ReadOnly[Mapping[str, object]]
    optional_params: ReadOnly[Mapping[str, object]]
    litellm_params: ReadOnly[dict[str, object]]
    credentials: ReadOnly["Credentials"]
    aws_region_name: ReadOnly[str]
    messages: ReadOnly[list[AllMessageValues]]


class _InvokeEndpointArgs(TypedDict):
    EndpointName: ReadOnly[str]
    ContentType: ReadOnly[str]
    Body: ReadOnly[bytes]
    CustomAttributes: ReadOnly[str]


"""
SAGEMAKER AUTH Keys/Vars
os.environ['AWS_ACCESS_KEY_ID'] = ""
os.environ['AWS_SECRET_ACCESS_KEY'] = ""
"""


# set os.environ['AWS_REGION_NAME'] = <your-region_name>
class SagemakerLLM(BaseAWSLLM):
    _web_identity_session_policy: ClassVar[WebIdentitySessionPolicy] = SAGEMAKER_SESSION_POLICY

    def _load_credentials(
        self,
        optional_params: dict,
    ):
        ensure_optional_import("botocore")
        from botocore.credentials import Credentials

        auth_params: Final = pop_aws_auth_params(optional_params)
        aws_region_name = optional_params.pop("aws_region_name", None)
        optional_params.pop("aws_bedrock_runtime_endpoint", None)

        ### SET REGION NAME ###
        if aws_region_name is None:
            # check env #
            litellm_aws_region_name: Final = get_secret("AWS_REGION_NAME", None)

            if litellm_aws_region_name is not None and isinstance(litellm_aws_region_name, str):
                aws_region_name = litellm_aws_region_name

            standard_aws_region_name: Final = get_secret("AWS_REGION", None)
            if standard_aws_region_name is not None and isinstance(standard_aws_region_name, str):
                aws_region_name = standard_aws_region_name

            if aws_region_name is None:
                aws_region_name = "us-west-2"

        credentials: Final[Credentials] = self.resolve_credentials(auth_params, aws_region_name)
        return credentials, aws_region_name

    def _prepare_request(
        self,
        credentials: "Credentials",
        model: str,
        data: Mapping[str, object],
        messages: list[AllMessageValues],
        litellm_params: dict[str, object],
        optional_params: Mapping[str, object],
        aws_region_name: str,
        extra_headers: dict | None = None,
    ):
        ensure_optional_import("botocore")
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        sigv4: Final = SigV4Auth(credentials, "sagemaker", aws_region_name)
        dns_suffix: Final = get_aws_dns_suffix(aws_region_name)
        if optional_params.get("stream") is True:
            api_base = f"https://runtime.sagemaker.{aws_region_name}.{dns_suffix}/endpoints/{model}/invocations-response-stream"
        else:
            api_base = f"https://runtime.sagemaker.{aws_region_name}.{dns_suffix}/endpoints/{model}/invocations"

        sagemaker_base_url: Final = optional_params.get("sagemaker_base_url", None)
        if sagemaker_base_url is not None:
            api_base = sagemaker_base_url

        encoded_data: Final = json.dumps(data).encode("utf-8")
        headers: Final = sagemaker_config.validate_environment(
            headers=extra_headers,
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
        )
        request: Final = AWSRequest(method="POST", url=api_base, data=encoded_data, headers=headers)
        sigv4.add_auth(request)
        if (
            extra_headers is not None and "Authorization" in extra_headers
        ):  # prevent sigv4 from overwriting the auth header
            request.headers["Authorization"] = extra_headers["Authorization"]

        prepped_request: Final = request.prepare()

        return prepped_request

    def completion(
        self,
        model: str,
        messages: list[AllMessageValues],
        model_response: ModelResponse,
        print_verbose: object,
        encoding: "Tokenizer | None",
        logging_obj: LiteLLMLoggingObj,
        optional_params: dict,
        litellm_params: dict[str, object],
        timeout: float | httpx.Timeout | None = None,
        custom_prompt_dict: object = {},
        hf_model_name: str | None = None,
        logger_fn: object = None,
        acompletion: bool = False,
        headers: dict[str, object] = {},
    ):
        # pop streaming if it's in the optional params as 'stream' raises an error with sagemaker
        credentials, aws_region_name = self._load_credentials(optional_params)
        inference_params: Final = deepcopy(optional_params)
        stream: Final = inference_params.pop("stream", None)
        model_id: Final = inference_component_name(
            STR_KEYED_MAPPING.validate_python(optional_params),
            drops_unsupported_params(STR_KEYED_MAPPING.validate_python(litellm_params).get("drop_params")),
        )
        if isinstance(model_id, SagemakerError):
            raise model_id

        ## Load Config
        config: Final[Mapping[str, object]] = types.MappingProxyType(litellm.SagemakerConfig.get_config())
        for k, v in config.items():
            if (
                k not in inference_params
            ):  # completion(top_k=3) > sagemaker_config(top_k=3) <- allows for dynamic variables to be passed in
                inference_params[k] = v

        if stream is True:
            if acompletion is True:
                response: Final = self.async_streaming(
                    messages=messages,
                    model=model,
                    custom_prompt_dict=custom_prompt_dict,
                    hf_model_name=hf_model_name,
                    optional_params=optional_params,
                    encoding=encoding,
                    model_response=model_response,
                    logging_obj=logging_obj,
                    model_id=model_id,
                    aws_region_name=aws_region_name,
                    credentials=credentials,
                    headers=headers,
                    litellm_params=litellm_params,
                )
                return response
            else:
                data: Final = sagemaker_config.transform_request(
                    model=model,
                    messages=messages,
                    optional_params=optional_params,
                    litellm_params=litellm_params,
                    headers=headers,
                )
                prepared_request = self._prepare_request(
                    model=model,
                    data=data,
                    messages=messages,
                    optional_params=optional_params,
                    litellm_params=litellm_params,
                    credentials=credentials,
                    aws_region_name=aws_region_name,
                )
                if model_id is not None:
                    # Add model_id as InferenceComponentName header
                    # boto3 doc: https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpoint.html
                    prepared_request.headers.update({"X-Amzn-SageMaker-Inference-Component": model_id})
                completion_stream: Final = self.make_sync_call(
                    api_base=prepared_request.url,
                    headers=prepared_request.headers,
                    data=cast(str, prepared_request.body),  # cast-ok: signed body is a JSON str, mirrors async path
                    logging_obj=logging_obj,
                )
                streaming_response: Final = CustomStreamWrapper(
                    completion_stream=completion_stream,
                    model=model,
                    custom_llm_provider="sagemaker",
                    logging_obj=logging_obj,
                )

            ## LOGGING
            logging_obj.post_call(
                input=messages,
                api_key="",
                original_response="first stream response received",
                additional_args={"complete_input_dict": data},
            )
            return streaming_response

        # Non-Streaming Requests

        # Async completion
        if acompletion is True:
            return self.async_completion(
                messages=messages,
                model=model,
                custom_prompt_dict=custom_prompt_dict,
                hf_model_name=hf_model_name,
                model_response=model_response,
                encoding=encoding,
                logging_obj=logging_obj,
                model_id=model_id,
                optional_params=optional_params,
                credentials=credentials,
                aws_region_name=aws_region_name,
                headers=headers,
                litellm_params=litellm_params,
            )

        ## Non-Streaming completion CALL
        _data: Final = sagemaker_config.transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )
        prepared_request_args: Final[_PrepareRequestArgs] = {
            "model": model,
            "data": _data,
            "optional_params": optional_params,
            "litellm_params": litellm_params,
            "credentials": credentials,
            "aws_region_name": aws_region_name,
            "messages": messages,
        }
        prepared_request = self._prepare_request(**prepared_request_args)
        try:
            if model_id is not None:
                # Add model_id as InferenceComponentName header
                # boto3 doc: https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpoint.html
                prepared_request.headers.update({"X-Amzn-SageMaker-Inference-Component": model_id})

            ## LOGGING
            timeout = 300.0
            sync_handler: Final = get_httpx_client()
            ## LOGGING
            logging_obj.pre_call(
                input=[],
                api_key="",
                additional_args={
                    "complete_input_dict": _data,
                    "api_base": prepared_request.url,
                    "headers": prepared_request.headers,
                },
            )

            # make sync httpx post request here
            try:
                sync_response: Final = sync_handler.post(
                    url=prepared_request.url,
                    headers=prepared_request.headers,
                    data=prepared_request.body,
                    timeout=timeout,
                )

                if sync_response.status_code != 200:
                    raise SagemakerError(
                        status_code=sync_response.status_code,
                        message=sync_response.text,
                    )
            except Exception as e:
                ## LOGGING
                logging_obj.post_call(
                    input=[],
                    api_key="",
                    original_response=str(e),
                    additional_args={"complete_input_dict": _data},
                )
                raise e
        except Exception as e:
            verbose_logger.error("Sagemaker error %s", str(e))
            raise client_error(e, "completion", container_failure_status=httpx.codes.SERVICE_UNAVAILABLE)

        return sagemaker_config.transform_response(
            model=model,
            raw_response=sync_response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=_data,
            messages=messages,
            optional_params=optional_params,
            encoding=encoding,
            litellm_params=litellm_params,
        )

    def make_sync_call(
        self,
        api_base: str,
        headers: "Mapping[str, object] | HTTPHeaders",
        data: str,
        logging_obj: LiteLLMLoggingObj,
        client: HTTPHandler | None = None,
    ):
        if client is None:
            client = get_httpx_client()
        try:
            sync_response: Final = client.post(
                api_base,
                headers=headers,
                data=data,
                stream=True,
            )
        except httpx.HTTPStatusError as e:
            raise client_error(e, "completion")

        if sync_response.status_code != 200:
            raise SagemakerError(status_code=sync_response.status_code, message=str(sync_response.read()))

        decoder: Final = AWSEventStreamDecoder(model="")
        chunks: Final = decoder.iter_bytes(sync_response.iter_bytes(), response_headers=sync_response.headers)
        return SyncStreamThatClosesItsResponse(chunks, sync_response)

    async def make_async_call(
        self,
        api_base: str,
        headers: "Mapping[str, object] | HTTPHeaders",
        data: str,
        logging_obj: LiteLLMLoggingObj,
        client: AsyncHTTPHandler | None = None,
    ):
        try:
            if client is None:
                client = get_async_httpx_client(
                    llm_provider=litellm.LlmProviders.SAGEMAKER
                )  # Create a new client if none provided
            response: Final = await client.post(
                api_base,
                headers=headers,
                data=data,
                stream=True,
            )

            if response.status_code != 200:
                raise SagemakerError(status_code=response.status_code, message=response.text)

            decoder: Final = AWSEventStreamDecoder(model="")
            completion_stream: Final = decoder.aiter_bytes(response.aiter_bytes(), response_headers=response.headers)

        except httpx.HTTPStatusError as err:
            raise client_error(err, "completion")
        except httpx.TimeoutException:
            raise SagemakerError(status_code=408, message="Timeout error occurred.")
        except Exception as e:
            raise SagemakerError(status_code=500, message=str(e))
        else:
            return completion_stream

    async def async_streaming(
        self,
        messages: list[AllMessageValues],
        model: str,
        custom_prompt_dict: object,
        hf_model_name: str | None,
        credentials: "Credentials",
        aws_region_name: str,
        optional_params: Mapping[str, object],
        encoding: object,
        model_response: ModelResponse,
        model_id: str | None,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ):
        data: Final = await sagemaker_config.async_transform_request(
            model=model,
            messages=messages,
            optional_params={**optional_params, "stream": True},
            litellm_params=litellm_params,
            headers=headers,
        )
        asyncified_prepare_request: Final = asyncify(self._prepare_request)
        prepared_request_args: Final[_PrepareRequestArgs] = {
            "model": model,
            "data": data,
            "optional_params": optional_params,
            "litellm_params": litellm_params,
            "credentials": credentials,
            "aws_region_name": aws_region_name,
            "messages": messages,
        }
        prepared_request: Final = await asyncified_prepare_request(**prepared_request_args)
        if model_id is not None:  # Fixes https://github.com/BerriAI/litellm/issues/8889
            prepared_request.headers.update({"X-Amzn-SageMaker-Inference-Component": model_id})

        if not prepared_request.body:
            raise ValueError("Prepared request body is empty")

        stream_logging_obj: Final[LiteLLMLoggingObj] = logging_obj
        completion_stream: Final = await self.make_async_call(
            api_base=prepared_request.url,
            headers=prepared_request.headers,
            data=cast(str, prepared_request.body),
            logging_obj=stream_logging_obj,
        )
        streaming_response: Final = CustomStreamWrapper(
            completion_stream=completion_stream,
            model=model,
            custom_llm_provider="sagemaker",
            logging_obj=stream_logging_obj,
        )

        # LOGGING
        logging_obj.post_call(
            input=[],
            api_key="",
            original_response="first stream response received",
            additional_args={"complete_input_dict": data},
        )

        return streaming_response

    async def async_completion(
        self,
        messages: list[AllMessageValues],
        model: str,
        custom_prompt_dict: object,
        hf_model_name: str | None,
        credentials: "Credentials",
        aws_region_name: str,
        encoding: "Tokenizer | None",
        model_response: ModelResponse,
        optional_params: dict[str, object],
        logging_obj: LiteLLMLoggingObj,
        model_id: str | None,
        headers: dict[str, object],
        litellm_params: dict[str, object],
    ):
        timeout: Final = 300.0
        async_handler: Final = get_async_httpx_client(llm_provider=litellm.LlmProviders.SAGEMAKER)

        data: Final = await sagemaker_config.async_transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

        asyncified_prepare_request: Final = asyncify(self._prepare_request)
        prepared_request_args: Final[_PrepareRequestArgs] = {
            "model": model,
            "data": data,
            "optional_params": optional_params,
            "litellm_params": litellm_params,
            "credentials": credentials,
            "aws_region_name": aws_region_name,
            "messages": messages,
        }

        prepared_request: Final = await asyncified_prepare_request(**prepared_request_args)
        ## LOGGING
        logging_obj.pre_call(
            input=[],
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": prepared_request.url,
                "headers": prepared_request.headers,
            },
        )
        try:
            if model_id is not None:
                # Add model_id as InferenceComponentName header
                # boto3 doc: https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpoint.html
                prepared_request.headers.update({"X-Amzn-SageMaker-Inference-Component": model_id})
            # make async httpx post request here
            try:
                response: Final = await async_handler.post(
                    url=prepared_request.url,
                    headers=prepared_request.headers,
                    data=prepared_request.body,
                    timeout=timeout,
                )

                if response.status_code != 200:
                    raise SagemakerError(status_code=response.status_code, message=response.text)
            except Exception as e:
                ## LOGGING
                logging_obj.post_call(
                    input=data["inputs"],
                    api_key="",
                    original_response=str(e),
                    additional_args={"complete_input_dict": data},
                )
                raise e
        except Exception as e:
            raise client_error(e, "completion", container_failure_status=httpx.codes.SERVICE_UNAVAILABLE)
        return sagemaker_config.transform_response(
            model=model,
            raw_response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=data,
            messages=messages,
            optional_params=optional_params,
            encoding=encoding,
            litellm_params=litellm_params,
        )

    def embedding(
        self,
        model: str,
        input: list[str] | list[int] | list[list[int]],  # mutable-ok: mirrors the provider transform contract
        model_response: EmbeddingResponse,
        print_verbose: Callable[[str], object],
        encoding: object,
        logging_obj: LiteLLMLoggingObj,
        optional_params: dict,
        custom_prompt_dict: object = {},
        litellm_params: Mapping[str, object] | None = None,
        logger_fn: object = None,
        drop_params: bool = False,
        additional_drop_params: object = None,
    ):
        """
        Supports Hugging Face (TGI), Voyage, and Cohere embedding endpoints
        """
        ### BOTO3 INIT
        import boto3

        # Use _load_credentials to support role assumption (aws_role_name, aws_session_name)
        credentials, aws_region_name = self._load_credentials(optional_params)

        # Create boto3 session with the loaded credentials
        session: Final = boto3.Session(
            aws_access_key_id=credentials.access_key,
            aws_secret_access_key=credentials.secret_key,
            aws_session_token=credentials.token,
            region_name=aws_region_name,
        )
        client: Final = session.client(service_name="sagemaker-runtime")

        # pop streaming if it's in the optional params as 'stream' raises an error with sagemaker
        inference_params: Final = deepcopy(optional_params)
        inference_params.pop("stream", None)

        ## Load Config
        config: Final[Mapping[str, object]] = types.MappingProxyType(litellm.SagemakerConfig.get_config())
        for k, v in config.items():
            if (
                k not in inference_params
            ):  # completion(top_k=3) > sagemaker_config(top_k=3) <- allows for dynamic variables to be passed in
                inference_params[k] = v

        #### EMBEDDING LOGIC
        # Transform request based on model type
        provider_config: Final = SagemakerEmbeddingConfig.get_model_config(model)
        endpoint_name: Final = SagemakerEmbeddingConfig.get_endpoint_name(model)
        embedding_params: Final = STR_KEYED_MAPPING.validate_python(optional_params)
        component_name: Final = inference_component_name(embedding_params, drop_params)
        if isinstance(component_name, SagemakerError):
            raise component_name
        extra_body: Final = extra_body_fields(embedding_params)
        dropped: Final = dropped_body_fields(additional_drop_params)
        body_params: Final = without_dropped_jumpstart_fields(
            provider_config,
            {
                **cohere_extra_body_params(
                    provider_config, endpoint_name, input, extra_body, (*embedding_params, *extra_body)
                ),
                **jumpstart_extra_body_params(provider_config, extra_body),
                **{k: v for k, v in embedding_params.items() if k not in ("model_id", "extra_body")},
            },
            dropped,
        )
        request_data: Final = without_dropped_jumpstart_fields(
            provider_config,
            {
                **extra_body,
                **provider_config.transform_embedding_request_for_call(
                    endpoint_name, input, body_params, {}, api_base=None, extra_body=extra_body
                ),
            },
            dropped,
        )
        data: Final = json.dumps(request_data).encode("utf-8")
        invoke_args: Final = _InvokeEndpointArgs(
            EndpointName=endpoint_name,
            ContentType="application/json",
            Body=data,
            CustomAttributes="accept_eula=true",
        )

        ## LOGGING
        request_str: Final = f"""
        response = client.invoke_endpoint(
            EndpointName={endpoint_name},
            ContentType="application/json",
            Body=f"{data!r}",  # Use !r for safe representation
            CustomAttributes="accept_eula=true",
            InferenceComponentName={component_name},
        )"""
        logging_obj.pre_call(
            input=input,
            api_key="",
            additional_args={"complete_input_dict": data, "request_str": request_str},
        )
        ## EMBEDDING CALL
        try:
            response = (
                client.invoke_endpoint(**invoke_args, InferenceComponentName=component_name)
                if component_name
                else client.invoke_endpoint(**invoke_args)
            )
        except Exception as e:
            raise client_error(e, "embedding")

        response = _DECODED_JSON.validate_python(json.loads(response["Body"].read().decode("utf8")))
        ## LOGGING
        logging_obj.post_call(
            input=input,
            api_key="",
            original_response=response,
            additional_args={"complete_input_dict": data},
        )

        print_verbose(f"raw model_response: {response}")

        # Transform response based on model type
        from httpx import Response as HttpxResponse

        # Create a mock httpx Response object for the transformation
        mock_response: Final = HttpxResponse(
            status_code=200,
            content=json.dumps(response).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

        model_response = EmbeddingResponse()

        # Use the request_data that was already transformed above
        return provider_config.transform_embedding_response(
            model=endpoint_name,
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=logging_obj,
            api_key=None,
            request_data=request_data,
            optional_params=optional_params,
            litellm_params=litellm_params or {},
        )
