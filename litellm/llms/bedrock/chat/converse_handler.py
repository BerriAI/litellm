import json
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import TypeAdapter

import litellm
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
from litellm.types.utils import ModelResponse
from litellm.utils import CustomStreamWrapper

from ..base_aws_llm import BaseAWSLLM, Credentials, bedrock_bearer_token, pop_aws_auth_params, run_aws_signing
from ..common_utils import (
    BEDROCK_RUNTIME_OPENAI_CHAT_ROUTE_SUFFIXES,
    BEDROCK_RUNTIME_OPENAI_RESPONSES_ROUTE_SUFFIXES,
    BedrockError,
    error_response_text,
    get_all_bedrock_regions,
    strip_bedrock_runtime_route_suffix,
    task_budget_betas,
)
from .invoke_handler import AWSEventStreamDecoder, make_call

if TYPE_CHECKING:
    from botocore.awsrequest import HTTPHeaders

_REQUEST_IDENTITY: Final = TypeAdapter(Mapping[str, object])


def _cache_control_from_bedrock_cache_point(cache_point: object) -> dict[str, object]:
    marker: dict[str, object] = {"type": "ephemeral"}
    if isinstance(cache_point, Mapping):
        ttl = cache_point.get("ttl")
        if ttl in ("5m", "1h"):
            marker["ttl"] = ttl
    return marker


def _bedrock_tool_block_name(block: Mapping[str, object]) -> str | None:
    for key in ("toolSpec", "systemTool"):
        inner = block.get(key)
        if isinstance(inner, Mapping):
            name = inner.get("name")
            if isinstance(name, str) and name:
                return name
    return None


def _logged_tool_name(tool: Mapping[str, object]) -> str | None:
    function = tool.get("function")
    if isinstance(function, Mapping):
        name = function.get("name")
        if isinstance(name, str) and name:
            return name
    name = tool.get("name")
    if isinstance(name, str) and name:
        return name
    return _bedrock_tool_block_name(tool)


def _record_applied_tool_cache_points(
    logging_obj: LiteLLMLoggingObject,
    request_data: Mapping[str, object],
) -> None:
    """Mirror Bedrock Converse ``toolConfig.tools`` ``cachePoint`` markers onto logged tools.

    Bedrock Converse appends ``cachePoint`` blocks (including from
    ``cache_control_injection_points`` with ``location: "tool_config"``) only
    during request transformation, after callers have assembled
    ``optional_params["tools"]``. Copying those markers onto the logging
    snapshot makes them visible to observability callbacks without mutating
    the wire request or affecting gateway spend attribution (#34758).
    """
    tool_config = request_data.get("toolConfig")
    if not isinstance(tool_config, Mapping):
        return
    wire_tools = tool_config.get("tools")
    if not isinstance(wire_tools, (list, tuple)):
        return

    model_call_details = getattr(logging_obj, "model_call_details", None)
    if not isinstance(model_call_details, dict):
        return
    raw_optional_params = model_call_details.get("optional_params")
    if not isinstance(raw_optional_params, Mapping):
        raw_optional_params = getattr(logging_obj, "optional_params", None)
    if not isinstance(raw_optional_params, Mapping):
        return
    logged_tools = raw_optional_params.get("tools")
    if not isinstance(logged_tools, (list, tuple)) or not logged_tools:
        return

    non_cache_wire_tools: list[Mapping[str, object]] = []
    markers_by_name: dict[str, dict[str, object]] = {}
    markers_by_index: dict[int, dict[str, object]] = {}
    for block in wire_tools:
        if not isinstance(block, Mapping):
            continue
        if "cachePoint" in block:
            if not non_cache_wire_tools:
                continue
            marker = _cache_control_from_bedrock_cache_point(block.get("cachePoint"))
            preceding_idx = len(non_cache_wire_tools) - 1
            preceding_name = _bedrock_tool_block_name(non_cache_wire_tools[-1])
            markers_by_index[preceding_idx] = marker
            if preceding_name is not None:
                markers_by_name[preceding_name] = marker
        else:
            non_cache_wire_tools.append(block)

    if not markers_by_index:
        return

    same_tool_count = len(non_cache_wire_tools) == len(logged_tools)
    updated_tools: list[object] = list(logged_tools)
    changed = False
    for idx, tool in enumerate(logged_tools):
        if not isinstance(tool, Mapping) or tool.get("cache_control") is not None:
            continue
        tool_name = _logged_tool_name(tool)
        marker = markers_by_name.get(tool_name) if tool_name is not None else None
        if marker is None and same_tool_count:
            marker = markers_by_index.get(idx)
        if marker is not None:
            updated_tools[idx] = {**tool, "cache_control": marker}
            changed = True

    if not changed:
        return

    updated_optional_params = {**raw_optional_params, "tools": updated_tools}
    logging_obj.optional_params = updated_optional_params
    model_call_details["optional_params"] = updated_optional_params
    if "tools" in model_call_details:
        model_call_details["tools"] = updated_tools


def make_sync_call(
    client: HTTPHandler | None,
    api_base: str,
    headers: "HTTPHeaders | Mapping[str, str]",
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

        prepped: Final = await run_aws_signing(
            self.get_request_headers,
            credentials=credentials,
            aws_region_name=litellm_params.get("aws_region_name") or "us-west-2",
            extra_headers=headers,
            endpoint_url=api_base,
            data=data,
            headers=headers,
            api_key=api_key,
        )

        ## LOGGING
        _record_applied_tool_cache_points(logging_obj, request_data)
        logging_obj.pre_call(
            input=messages,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": dict(prepped.headers),
            },
        )

        completion_stream, response_headers = await make_call(
            client=client,
            api_base=api_base,
            headers=dict(prepped.headers),
            data=data,
            model=model,
            messages=messages,
            logging_obj=logging_obj,
            fake_stream=fake_stream,
            json_mode=json_mode,
            stream_chunk_size=stream_chunk_size,
            timeout=timeout,
            optional_params=optional_params,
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

        prepped: Final = await run_aws_signing(
            self.get_request_headers,
            credentials=credentials,
            aws_region_name=litellm_params.get("aws_region_name") or "us-west-2",
            extra_headers=headers,
            endpoint_url=api_base,
            data=data,
            headers=headers,
            api_key=api_key,
        )

        ## LOGGING
        _record_applied_tool_cache_points(logging_obj, request_data)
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
                    "headers": prepped.headers,
                },
            )

        headers = dict(prepped.headers)
        if client is None or not isinstance(client, AsyncHTTPHandler):
            _params: Final = {}
            if timeout is not None:
                if isinstance(timeout, float) or isinstance(timeout, int):
                    timeout = httpx.Timeout(timeout)
                _params["timeout"] = timeout
            client = get_async_httpx_client(params=_params, llm_provider=litellm.LlmProviders.BEDROCK)
        else:
            client = client

        try:
            response: Final = await client.post(
                url=api_base,
                headers=headers,
                data=data,
                logging_obj=logging_obj,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as err:
            error_code: Final = err.response.status_code
            raise BedrockError(
                status_code=error_code,
                message=error_response_text(err.response),
                headers=err.response.headers,
                response=err.response,
            )
        except httpx.TimeoutException:
            raise BedrockError(status_code=408, message="Timeout error occurred.")

        transformed_response: Final = litellm.AmazonConverseConfig()._transform_response(
            model=model,
            response=response,
            model_response=model_response,
            stream=stream if isinstance(stream, bool) else False,
            logging_obj=logging_obj,
            api_key="",
            data=data,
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
        headers = update_headers_with_filtered_beta(
            headers=headers,
            provider="bedrock_converse",
            keep=task_budget_betas(optional_params.get("output_config")),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # optional_params is a bare dict
        )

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

        prepped: Final = self.get_request_headers(
            credentials=credentials,
            aws_region_name=aws_region_name,
            extra_headers=extra_headers,
            endpoint_url=proxy_endpoint_url,
            data=data,
            headers=headers,
            api_key=api_key,
        )

        ## LOGGING
        _record_applied_tool_cache_points(logging_obj, _data)
        logging_obj.pre_call(
            input=messages,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": proxy_endpoint_url,
                "headers": prepped.headers,
            },
        )
        if client is None or isinstance(client, AsyncHTTPHandler):
            _params: Final = {}
            if timeout is not None:
                if isinstance(timeout, float) or isinstance(timeout, int):
                    timeout = httpx.Timeout(timeout)
                _params["timeout"] = timeout
            client = get_httpx_client(_params)
        else:
            client = client

        if stream:
            completion_stream, response_headers = make_sync_call(
                client=(client if client is not None and isinstance(client, HTTPHandler) else None),
                api_base=proxy_endpoint_url,
                headers=prepped.headers,
                data=data,
                model=model,
                messages=messages,
                logging_obj=logging_obj,
                json_mode=json_mode,
                fake_stream=fake_stream,
                stream_chunk_size=stream_chunk_size,
                timeout=timeout,
                optional_params=optional_params,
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

        try:
            response: Final = client.post(
                url=proxy_endpoint_url,
                headers=prepped.headers,
                data=data,
                logging_obj=logging_obj,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as err:
            error_code: Final = err.response.status_code
            raise BedrockError(
                status_code=error_code,
                message=error_response_text(err.response),
                headers=err.response.headers,
                response=err.response,
            )
        except httpx.TimeoutException:
            raise BedrockError(status_code=408, message="Timeout error occurred.")

        sync_transformed_response: Final = litellm.AmazonConverseConfig()._transform_response(
            model=model,
            response=response,
            model_response=model_response,
            stream=stream,
            logging_obj=logging_obj,
            api_key="",
            data=data,
            messages=messages,
            optional_params=optional_params,
            encoding=encoding,
        )
        sync_transformed_response.set_provider_response_headers(response.headers)
        return sync_transformed_response
