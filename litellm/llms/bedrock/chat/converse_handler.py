import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Final, TypeVar

import httpx
from pydantic import TypeAdapter

import litellm
from litellm import verbose_logger
from litellm.anthropic_beta_headers_manager import (
    update_headers_with_filtered_beta,
)
from litellm.litellm_core_utils.get_litellm_params import stored_control_options
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObject
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm import base_model_iterator
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
    get_httpx_client,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import GenericStreamingChunk, ModelResponse, ModelResponseStream
from litellm.utils import CustomStreamWrapper

from ..base_aws_llm import BaseAWSLLM, Credentials, bedrock_bearer_token, pop_aws_auth_params, run_aws_signing
from ..common_utils import (
    BEDROCK_RUNTIME_OPENAI_CHAT_ROUTE_SUFFIXES,
    BEDROCK_RUNTIME_OPENAI_RESPONSES_ROUTE_SUFFIXES,
    BedrockError,
    converse_retry_without_thinking,
    error_response_text,
    get_all_bedrock_regions,
    strip_bedrock_runtime_route_suffix,
)
from .invoke_handler import AWSEventStreamDecoder, make_call

if TYPE_CHECKING:
    from botocore.awsrequest import HTTPHeaders

_REQUEST_IDENTITY: Final = TypeAdapter(Mapping[str, object])
_Sent = TypeVar("_Sent")


def _send_with_thinking_retry(
    send: Callable[[str, Mapping[str, object]], _Sent],
    sign: Callable[[str], Mapping[str, object]],
    request_data: Mapping[str, object],
    data: str,
    signed_headers: Mapping[str, object],
) -> tuple[_Sent, str]:
    try:
        return send(data, signed_headers), data
    except BedrockError as error:
        retry_body: Final = converse_retry_without_thinking(error, request_data)
        if retry_body is None:
            raise
        verbose_logger.warning(
            "Bedrock Converse rejected thinking blocks with HTTP 400; retrying once without thinking blocks."
        )
        retry_data: Final = json.dumps(retry_body)
        return send(retry_data, sign(retry_data)), retry_data


async def _async_send_with_thinking_retry(
    send: Callable[[str, Mapping[str, object]], Awaitable[_Sent]],
    sign: Callable[[str], Awaitable[Mapping[str, object]]],
    request_data: Mapping[str, object],
    data: str,
    signed_headers: Mapping[str, object],
) -> tuple[_Sent, str]:
    try:
        return await send(data, signed_headers), data
    except BedrockError as error:
        retry_body: Final = converse_retry_without_thinking(error, request_data)
        if retry_body is None:
            raise
        verbose_logger.warning(
            "Bedrock Converse rejected thinking blocks with HTTP 400; retrying once without thinking blocks."
        )
        retry_data: Final = json.dumps(retry_body)
        return await send(retry_data, await sign(retry_data)), retry_data


def make_sync_call(
    client: HTTPHandler | None,
    api_base: str,
    headers: "HTTPHeaders | Mapping[str, object]",
    data: str,
    model: str,
    messages: list[AllMessageValues],
    logging_obj: LiteLLMLoggingObject,
    json_mode: bool | None = False,
    fake_stream: bool = False,
    stream_chunk_size: int | None = None,
    timeout: float | httpx.Timeout | None = None,
    optional_params: Mapping[str, object] | None = None,
) -> tuple[base_model_iterator.MockResponseIterator | Iterator[object], httpx.Headers]:
    if client is None:
        client = get_httpx_client()  # Create a new client if none provided

    try:
        response: Final = client.post(
            api_base,
            headers=headers,
            data=data,
            stream=not fake_stream,
            logging_obj=logging_obj,
            timeout=timeout,
        )
    except httpx.HTTPStatusError as err:
        raise BedrockError(
            status_code=err.response.status_code,
            message=error_response_text(err.response),
            headers=err.response.headers,
            response=err.response,
        ) from err

    if response.status_code != 200:
        raise BedrockError(
            status_code=response.status_code,
            message=str(response.read()),
            headers=response.headers,
            response=response,
        )

    if fake_stream:
        model_response: Final[ModelResponse] = litellm.AmazonConverseConfig()._transform_response(
            model=model,
            response=response,
            model_response=litellm.ModelResponse(),
            stream=True,
            logging_obj=logging_obj,
            optional_params=dict(optional_params or {}),
            api_key="",
            data=data,
            messages=messages,
            encoding=litellm.encoding,
            json_mode=json_mode,
        )
        completion_stream: base_model_iterator.MockResponseIterator | Iterator[object] = (
            base_model_iterator.MockResponseIterator(model_response=model_response)
        )
    else:
        decoder: Final = AWSEventStreamDecoder(model=model, json_mode=json_mode)
        completion_stream = decoder.iter_bytes(
            response.iter_bytes(chunk_size=stream_chunk_size), response_headers=response.headers
        )

    # LOGGING
    logging_obj.post_call(
        input=messages,
        api_key="",
        original_response="first stream response received",
        additional_args={"complete_input_dict": data},
    )

    return completion_stream, response.headers


class BedrockConverseLLM(BaseAWSLLM):
    def __init__(self) -> None:
        super().__init__()

    async def async_streaming(
        self,
        model: str,
        messages: list[AllMessageValues],
        api_base: str,
        model_response: ModelResponse,
        timeout: float | httpx.Timeout | None,
        encoding: object,
        logging_obj: LiteLLMLoggingObject,
        stream: object,
        optional_params: dict[str, object],
        litellm_params: dict,
        credentials: Credentials | None,
        logger_fn: object = None,
        headers: dict[str, object] = {},
        client: AsyncHTTPHandler | None = None,
        fake_stream: bool = False,
        json_mode: bool | None = False,
        api_key: str | None = None,
        stream_chunk_size: int | None = None,
    ) -> CustomStreamWrapper:
        request_data: Final = await litellm.AmazonConverseConfig()._async_transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )
        data: Final = json.dumps(request_data)

        async def sign(body: str) -> Mapping[str, object]:
            prepped: Final = await run_aws_signing(
                self.get_request_headers,
                credentials=credentials,
                aws_region_name=litellm_params.get("aws_region_name") or "us-west-2",
                extra_headers=dict(headers),
                endpoint_url=api_base,
                data=body,
                headers=dict(headers),
                api_key=api_key,
            )
            return dict(prepped.headers)

        signed_headers: Final = await sign(data)

        ## LOGGING
        logging_obj.pre_call(
            input=messages,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": signed_headers,
            },
        )

        async def send(
            body: str, body_headers: Mapping[str, object]
        ) -> tuple[
            base_model_iterator.MockResponseIterator
            | AsyncIterator[GenericStreamingChunk | ModelResponseStream | Mapping[str, object]],
            httpx.Headers,
        ]:
            return await make_call(
                client=client,
                api_base=api_base,
                headers=dict(body_headers),
                data=body,
                model=model,
                messages=messages,
                logging_obj=logging_obj,
                fake_stream=fake_stream,
                json_mode=json_mode,
                stream_chunk_size=stream_chunk_size,
                timeout=timeout,
                optional_params=optional_params,
            )

        (completion_stream, response_headers), _ = await _async_send_with_thinking_retry(
            send, sign, request_data, data, signed_headers
        )
        streaming_response: Final = CustomStreamWrapper(
            completion_stream=completion_stream,
            model=model,
            custom_llm_provider="bedrock",
            logging_obj=logging_obj,
            _response_headers=response_headers,
        )
        return streaming_response

    async def async_completion(
        self,
        model: str,
        messages: list[AllMessageValues],
        api_base: str,
        model_response: ModelResponse,
        timeout: float | httpx.Timeout | None,
        encoding: object,
        logging_obj: LiteLLMLoggingObject,
        stream: object,
        optional_params: dict[str, object],
        litellm_params: dict,
        credentials: Credentials | None,
        logger_fn: object = None,
        headers: dict[str, object] = {},
        client: AsyncHTTPHandler | None = None,
        api_key: str | None = None,
        skip_pre_call_logging: bool = False,
    ) -> ModelResponse | CustomStreamWrapper:
        request_data: Final = await litellm.AmazonConverseConfig()._async_transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )
        data: Final = json.dumps(request_data)

        async def sign(body: str) -> Mapping[str, object]:
            prepped: Final = await run_aws_signing(
                self.get_request_headers,
                credentials=credentials,
                aws_region_name=litellm_params.get("aws_region_name") or "us-west-2",
                extra_headers=dict(headers),
                endpoint_url=api_base,
                data=body,
                headers=dict(headers),
                api_key=api_key,
            )
            return dict(prepped.headers)

        signed_headers: Final = await sign(data)

        ## LOGGING
        # The Rust path already logged this request's pre_call before handing
        # it here, and it only declines before the provider is called, so this
        # is the same attempt continuing rather than a second one.
        if not skip_pre_call_logging:
            logging_obj.pre_call(
                input=messages,
                api_key="",
                additional_args={
                    "complete_input_dict": data,
                    "api_base": api_base,
                    "headers": signed_headers,
                },
            )

        if client is None or not isinstance(client, AsyncHTTPHandler):
            _params: Final = {}
            if timeout is not None:
                if isinstance(timeout, float) or isinstance(timeout, int):
                    timeout = httpx.Timeout(timeout)
                _params["timeout"] = timeout
            client = get_async_httpx_client(params=_params, llm_provider=litellm.LlmProviders.BEDROCK)
        async_client: Final = client

        async def send(body: str, body_headers: Mapping[str, object]) -> httpx.Response:
            try:
                sent: Final = await async_client.post(
                    url=api_base,
                    headers=body_headers,
                    data=body,
                    logging_obj=logging_obj,
                )
                sent.raise_for_status()
            except httpx.HTTPStatusError as err:
                raise BedrockError(
                    status_code=err.response.status_code,
                    message=error_response_text(err.response),
                    headers=err.response.headers,
                    response=err.response,
                )
            except httpx.TimeoutException:
                raise BedrockError(status_code=408, message="Timeout error occurred.")
            else:
                return sent

        response, sent_data = await _async_send_with_thinking_retry(send, sign, request_data, data, signed_headers)

        transformed_response: Final = litellm.AmazonConverseConfig()._transform_response(
            model=model,
            response=response,
            model_response=model_response,
            stream=stream if isinstance(stream, bool) else False,
            logging_obj=logging_obj,
            api_key="",
            data=sent_data,
            messages=messages,
            optional_params=optional_params,
            encoding=encoding,
        )
        transformed_response.set_provider_response_headers(response.headers)
        return transformed_response

    def completion(
        self,
        model: str,
        messages: list[AllMessageValues],
        api_base: str | None,
        custom_prompt_dict: Mapping[str, object],
        model_response: ModelResponse,
        encoding: object,
        logging_obj: LiteLLMLoggingObject,
        optional_params: dict,
        acompletion: bool,
        timeout: float | httpx.Timeout | None,
        litellm_params: dict[str, object],
        logger_fn: object = None,
        extra_headers: dict[str, object] | None = None,
        client: AsyncHTTPHandler | HTTPHandler | None = None,
        api_key: str | None = None,
    ):
        ## SETUP ##
        stream: Final = optional_params.pop("stream", None) is True
        stream_chunk_size: Final = stored_control_options(litellm_params).stream_chunk_size if stream else None
        unencoded_model_id: Final = optional_params.pop("model_id", None)
        requested_fake_stream: Final = optional_params.pop("fake_stream", False) is True
        json_mode: Final = optional_params.get("json_mode") is True
        if unencoded_model_id is not None:
            modelId = self.encode_model_id(model_id=unencoded_model_id)
        else:
            # Strip nova spec prefixes before encoding model ID for API URL
            _model_for_id = model
            _stripped = _model_for_id
            for rp in ["bedrock/converse/", "bedrock/", "converse/"]:
                if _stripped.startswith(rp):
                    _stripped = _stripped[len(rp) :]
                    break
            # Strip embedded region prefix (e.g. "bedrock/us-east-1/model" -> "model")
            # and capture it so it can be used as aws_region_name below.
            _region_from_model: str | None = None
            _potential_region: Final = _stripped.split("/", 1)[0]
            if _potential_region in get_all_bedrock_regions() and "/" in _stripped:
                _region_from_model = _potential_region
                _stripped = _stripped.split("/", 1)[1]
                _model_for_id = _stripped
            for _nova_prefix in ["nova-2/", "nova/"]:
                if _stripped.startswith(_nova_prefix):
                    _model_for_id = _model_for_id.replace(_nova_prefix, "", 1)
                    break
            modelId = self.encode_model_id(model_id=_model_for_id)
            # Inject region extracted from model path so _get_aws_region_name picks it up
            if _region_from_model is not None and "aws_region_name" not in optional_params:
                optional_params["aws_region_name"] = _region_from_model

        fake_stream: Final = litellm.AmazonConverseConfig().should_fake_stream(
            fake_stream=requested_fake_stream,
            model=model,
            stream=stream,
            custom_llm_provider="bedrock",
        )

        ### SET REGION NAME ###
        aws_region_name: Final = self._get_aws_region_name(
            optional_params=optional_params,
            model=model,
            model_id=unencoded_model_id,
        )

        auth_params: Final = pop_aws_auth_params(optional_params)
        aws_bedrock_runtime_endpoint: Final = optional_params.pop("aws_bedrock_runtime_endpoint", None)
        optional_params.pop("aws_region_name", None)

        litellm_params["aws_region_name"] = aws_region_name  # [DO NOT DELETE] important for async calls

        credentials: Final[Credentials | None] = (
            None
            if bedrock_bearer_token(api_key) is not None
            else self.resolve_credentials(
                auth_params, aws_region_name, _REQUEST_IDENTITY.validate_python(litellm_params)
            )
        )

        ### SET RUNTIME ENDPOINT ###
        _, runtime_url = self.get_runtime_endpoint(
            api_base=api_base,
            aws_bedrock_runtime_endpoint=aws_bedrock_runtime_endpoint,
            aws_region_name=aws_region_name,
        )
        converse_route: Final = "converse-stream" if stream and not fake_stream else "converse"
        proxy_endpoint_url: Final = join_api_base(
            strip_bedrock_runtime_route_suffix(
                runtime_url,
                (
                    *BEDROCK_RUNTIME_OPENAI_CHAT_ROUTE_SUFFIXES,
                    *BEDROCK_RUNTIME_OPENAI_RESPONSES_ROUTE_SUFFIXES,
                    "/openai/v1",
                ),
            ),
            f"model/{modelId}/{converse_route}",
        )

        ## COMPLETION CALL
        headers = {"Content-Type": "application/json"}
        if extra_headers is not None:
            headers = {"Content-Type": "application/json", **extra_headers}

        # Filter beta headers in HTTP headers before making the request
        headers = update_headers_with_filtered_beta(headers=headers, provider="bedrock_converse")

        ### ROUTING (ASYNC, STREAMING, SYNC)
        if acompletion:
            if isinstance(client, HTTPHandler):
                client = None
            if stream is True:
                return self.async_streaming(
                    model=model,
                    messages=messages,
                    api_base=proxy_endpoint_url,
                    model_response=model_response,
                    encoding=encoding,
                    logging_obj=logging_obj,
                    optional_params=optional_params,
                    stream=True,
                    litellm_params=litellm_params,
                    logger_fn=logger_fn,
                    headers=headers,
                    timeout=timeout,
                    client=client,
                    json_mode=json_mode,
                    fake_stream=fake_stream,
                    credentials=credentials,
                    api_key=api_key,
                    stream_chunk_size=stream_chunk_size,
                )
            ### ASYNC COMPLETION
            return self.async_completion(
                model=model,
                messages=messages,
                api_base=proxy_endpoint_url,
                model_response=model_response,
                encoding=encoding,
                logging_obj=logging_obj,
                optional_params=optional_params,
                stream=stream,
                litellm_params=litellm_params,
                logger_fn=logger_fn,
                headers=headers,
                timeout=timeout,
                client=client,
                credentials=credentials,
                api_key=api_key,
            )

        ## TRANSFORMATION ##

        _data: Final = litellm.AmazonConverseConfig()._transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=extra_headers,
        )
        data: Final = json.dumps(_data)

        def sign(body: str) -> Mapping[str, object]:
            return dict(
                self.get_request_headers(
                    credentials=credentials,
                    aws_region_name=aws_region_name,
                    extra_headers=extra_headers,
                    endpoint_url=proxy_endpoint_url,
                    data=body,
                    headers=dict(headers),
                    api_key=api_key,
                ).headers
            )

        signed_headers: Final = sign(data)

        ## LOGGING
        logging_obj.pre_call(
            input=messages,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": proxy_endpoint_url,
                "headers": signed_headers,
            },
        )
        if client is None or isinstance(client, AsyncHTTPHandler):
            _params: Final = {}
            if timeout is not None:
                if isinstance(timeout, float) or isinstance(timeout, int):
                    timeout = httpx.Timeout(timeout)
                _params["timeout"] = timeout
            client = get_httpx_client(_params)
        sync_client: Final = client

        if stream:

            def send_stream(
                body: str, body_headers: Mapping[str, object]
            ) -> tuple[base_model_iterator.MockResponseIterator | Iterator[object], httpx.Headers]:
                return make_sync_call(
                    client=(sync_client if isinstance(sync_client, HTTPHandler) else None),
                    api_base=proxy_endpoint_url,
                    headers=body_headers,
                    data=body,
                    model=model,
                    messages=messages,
                    logging_obj=logging_obj,
                    json_mode=json_mode,
                    fake_stream=fake_stream,
                    stream_chunk_size=stream_chunk_size,
                    timeout=timeout,
                    optional_params=optional_params,
                )

            (completion_stream, response_headers), _ = _send_with_thinking_retry(
                send_stream, sign, _data, data, signed_headers
            )
            streaming_response: Final = CustomStreamWrapper(
                completion_stream=completion_stream,
                model=model,
                custom_llm_provider="bedrock",
                logging_obj=logging_obj,
                _response_headers=response_headers,
            )

            return streaming_response

        ### COMPLETION

        def send_sync(body: str, body_headers: Mapping[str, object]) -> httpx.Response:
            try:
                sent: Final = sync_client.post(
                    url=proxy_endpoint_url,
                    headers=body_headers,
                    data=body,
                    logging_obj=logging_obj,
                )
                sent.raise_for_status()
            except httpx.HTTPStatusError as err:
                raise BedrockError(
                    status_code=err.response.status_code,
                    message=error_response_text(err.response),
                    headers=err.response.headers,
                    response=err.response,
                )
            except httpx.TimeoutException:
                raise BedrockError(status_code=408, message="Timeout error occurred.")
            else:
                return sent

        response, sent_data = _send_with_thinking_retry(send_sync, sign, _data, data, signed_headers)

        sync_transformed_response: Final = litellm.AmazonConverseConfig()._transform_response(
            model=model,
            response=response,
            model_response=model_response,
            stream=stream,
            logging_obj=logging_obj,
            api_key="",
            data=sent_data,
            messages=messages,
            optional_params=optional_params,
            encoding=encoding,
        )
        sync_transformed_response.set_provider_response_headers(response.headers)
        return sync_transformed_response
