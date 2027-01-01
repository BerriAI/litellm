"""
Handles embedding calls to Bedrock's `/invoke` endpoint
"""

import copy
import functools
import json
import urllib.parse
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final, TypeAlias, get_args, overload

import httpx
from pydantic import ConfigDict, TypeAdapter

import litellm
from litellm._logging import redact_aws_sigv4_echoes
from litellm.constants import BEDROCK_EMBEDDING_PROVIDERS_LITERAL
from litellm.litellm_core_utils.aws_partition import get_bedrock_host_region
from litellm.litellm_core_utils.hidden_params import set_hidden_param
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.embedding.transformation import extra_body_fields, with_base64_embeddings
from litellm.llms.cohere.embed.handler import embedding as cohere_embedding
from litellm.llms.cohere.embed.transformation import sends_cohere_inputs, sets_mixed_input_flag
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
    get_httpx_client,
    header_value,
)
from litellm.secret_managers.main import get_secret
from litellm.types.llms.bedrock import (
    AmazonEmbeddingRequest,
    CohereEmbeddingRequest,
    TwelveLabsAsyncInvokeStatusResponse,
)
from litellm.types.utils import EmbeddingResponse, LlmProviders
from litellm.utils import is_base64_encoded

from ..base_aws_llm import (
    AWSPreparedRequest,
    BaseAWSLLM,
    Credentials,
    bedrock_bearer_token,
    pop_aws_auth_params,
    run_aws_signing,
)
from ..common_utils import (
    BEDROCK_ASYNC_INVOKE_ROUTE_PREFIX,
    BedrockError,
    split_bedrock_region_path,
    without_bedrock_async_invoke_route,
)
from ..request_metadata import bedrock_request_metadata_headers
from ..web_identity_session_policy import BEDROCK_EMBEDDING_SESSION_POLICY, WebIdentitySessionPolicy
from .amazon_nova_transformation import AmazonNovaEmbeddingConfig
from .amazon_titan_g1_transformation import AmazonTitanG1Config
from .amazon_titan_multimodal_transformation import (
    AmazonTitanMultimodalEmbeddingG1Config,
)
from .amazon_titan_v2_transformation import AmazonTitanV2Config
from .cohere_transformation import BedrockCohereEmbeddingConfig
from .twelvelabs_marengo_3_transformation import TIMED_MEDIA_OPTION_FIELDS, is_marengo_3_model
from .twelvelabs_marengo_transformation import TwelveLabsMarengoEmbeddingConfig, drop_params_enabled

_JSON_OBJECT: Final = TypeAdapter(dict[str, object], config=ConfigDict(strict=True, hide_input_in_errors=True))

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer


def _sign_get_request(
    credentials: Credentials, url: str, headers: Mapping[str, str], aws_region_name: str
) -> AWSPreparedRequest:
    try:
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest
    except ImportError:
        raise ImportError("Missing boto3 to call bedrock. Run 'pip install boto3'.")

    request: Final = AWSRequest(method="GET", url=url, data=None, headers=headers)
    SigV4Auth(credentials, "bedrock", aws_region_name).add_auth(request)
    return request.prepare()


_OPTIONAL_STR: Final[TypeAdapter[str | None]] = TypeAdapter(str | None)


def _without_region_path(model: str) -> str:
    region, model_id = split_bedrock_region_path(model)
    return model if region is None else model_id


_ASYNC_INVOKE_REQUEST_FIELDS: Final = frozenset({"clientRequestToken", "tags"})


def _split_async_invoke_extra_body(
    extra_body: Mapping[str, object],
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    return (
        {key: value for key, value in extra_body.items() if key in _ASYNC_INVOKE_REQUEST_FIELDS},
        {key: value for key, value in extra_body.items() if key not in _ASYNC_INVOKE_REQUEST_FIELDS},
    )


_NO_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})
_FIELDS: Final = TypeAdapter(dict[str, object])
_NOVA_PARAMS_KEYS: Final = ("segmentedEmbeddingParams", "singleEmbeddingParams")
_NOVA_INPUT_KEYS: Final = frozenset({"text", "image", "video", "audio"})
_NOVA_CONTENT_KEYS: Final = frozenset({"value", "source"})
_NESTED_CONTENT_KEYS: Final = frozenset(
    {
        *_NOVA_INPUT_KEYS,
        *_NOVA_CONTENT_KEYS,
        "inputText",
        "inputImage",
        "mediaSource",
        "mediaSources",
        "text_image",
        "multi_input",
        "base64String",
        "s3Location",
        "uri",
        "bytes",
    }
)
_DEFAULTED_FIELDS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "cohere": ("input_type",),
        "nova": ("embeddingPurpose", "embeddingDimension"),
        "twelvelabs": ("textTruncate", "inputType"),
    }
)
_MARENGO_3_PLACED_FIELDS: Final = ("inputType", *TIMED_MEDIA_OPTION_FIELDS)


_InvokeResult: TypeAlias = tuple[dict[str, object], int | None]


def _invoke_result(response: httpx.Response) -> _InvokeResult:
    count: Final = header_value(response.headers, "x-amzn-bedrock-input-token-count")
    return (
        _JSON_OBJECT.validate_python(response.json()),
        int(count) if isinstance(count, str) and count.isdigit() else None,
    )


def _fields(value: object) -> Mapping[str, object]:
    return _FIELDS.validate_python(value) if isinstance(value, Mapping) else _NO_FIELDS


def _nova_params(model_input: Mapping[str, object]) -> Mapping[str, object]:
    return next((_fields(model_input[key]) for key in _NOVA_PARAMS_KEYS if key in model_input), _NO_FIELDS)


def _nova_options(model_input: Mapping[str, object]) -> Mapping[str, object]:
    """The caller's Nova embedding params without the fields that describe the content to embed."""
    return {k: v for k, v in _nova_params(model_input).items() if k not in _NOVA_INPUT_KEYS}


def _nova_input_options(model_input: Mapping[str, object], input_key: str) -> Mapping[str, object]:
    """The caller's settings for one Nova input field, such as ``text.segmentationConfig``, without its content."""
    return {k: v for k, v in _fields(_nova_params(model_input).get(input_key)).items() if k not in _NOVA_CONTENT_KEYS}


def _nova_params_with_options(caller: Mapping[str, object], params: Mapping[str, object]) -> Mapping[str, object]:
    merged_inputs: Final = {
        k: {**_nova_input_options(caller, k), **_fields(v)} for k, v in params.items() if k in _NOVA_INPUT_KEYS
    }
    return {**_nova_options(caller), **params, **merged_inputs}


def _nova_model_input(extra_body: Mapping[str, object]) -> Mapping[str, object]:
    return _fields(extra_body["modelInput"]) if "modelInput" in extra_body else extra_body


def _caller_values_for_defaults(
    provider: str, model: str, input: Sequence[str], extra_body: Mapping[str, object], caller_fields: Iterable[str]
) -> Mapping[str, object]:
    """The ``extra_body`` values for fields the provider transform only fills with a default, passed as params so the
    default is skipped while an explicit argument for the same field still wins."""
    if provider == "twelvelabs" and is_marengo_3_model(model):
        marengo_3_fields: Final = {**extra_body, **_fields(extra_body.get("modelInput"))}
        return {k: marengo_3_fields[k] for k in _MARENGO_3_PLACED_FIELDS if k in marengo_3_fields}
    if (
        provider == "cohere"
        and not sends_cohere_inputs(model, input, "bedrock", caller_fields)
        and any(map(is_base64_encoded, input))
    ):
        return {}
    source: Final = (
        _nova_options(_nova_model_input(extra_body))
        if provider == "nova"
        else {**extra_body, **_fields(extra_body.get("modelInput"))}
    )
    return {k: source[k] for k in _DEFAULTED_FIELDS.get(provider, ()) if k in source}


def _nova_model_input_with_options(
    caller: Mapping[str, object], model_input: Mapping[str, object]
) -> Mapping[str, object]:
    return {
        k: _nova_params_with_options(caller, _fields(v)) if k in _NOVA_PARAMS_KEYS else v
        for k, v in model_input.items()
    }


def _without_marengo_3_placed_fields(extra_body: Mapping[str, object]) -> Mapping[str, object]:
    """The ``extra_body`` without the fields the Marengo 3.0 transform nests under the input type's own object, at the
    top level and inside ``modelInput``."""
    remaining: Final = {k: v for k, v in extra_body.items() if k not in _MARENGO_3_PLACED_FIELDS}
    if "modelInput" not in remaining:
        return remaining
    model_input: Final = _fields(remaining["modelInput"])
    return {**remaining, "modelInput": {k: v for k, v in model_input.items() if k not in _MARENGO_3_PLACED_FIELDS}}


_FieldCombiner: TypeAlias = Callable[[object, object], object]
_COMBINED_OBJECT_DEPTH: Final = 6


def _combiner_over(combine_nested: _FieldCombiner) -> _FieldCombiner:
    """A generated object with the caller's settings for the same object added. The generated fields win, and the
    caller cannot add a field that carries content to embed."""

    def combined_field(extra_value: object, body_value: object) -> object:
        extra: Final = _fields(extra_value)
        body: Final = _fields(body_value)
        if not extra or not body:
            return body_value
        return {
            **{k: v for k, v in extra.items() if k not in _NESTED_CONTENT_KEYS},
            **{k: combine_nested(extra.get(k), v) for k, v in body.items()},
        }

    return combined_field


def _generated_value(_extra_value: object, body_value: object) -> object:
    return body_value


_COMBINED_FIELD: Final = functools.reduce(
    lambda nested, _: _combiner_over(nested), range(_COMBINED_OBJECT_DEPTH), _generated_value
)


def _with_extra_body(
    provider: str, extra_body: Mapping[str, object], body: Mapping[str, object]
) -> dict[str, object]:  # mutable-ok: serialized as the request body
    """The provider body over the ``extra_body`` fields. An object on both sides is combined field by field, and the
    generated fields win. On Nova the caller's embedding params are combined with the generated ones the same way. On
    async-invoke the fields go inside ``modelInput``, apart from the ones that belong to the request itself."""
    if "modelInput" in body:
        request_fields, model_fields = _split_async_invoke_extra_body(extra_body)
        caller: Final = {
            **{k: v for k, v in model_fields.items() if k != "modelInput"},
            **_fields(model_fields.get("modelInput")),
        }
        generated: Final = _fields(body["modelInput"])
        return {
            **request_fields,
            **body,
            "modelInput": {
                **{k: v for k, v in caller.items() if k not in _NOVA_PARAMS_KEYS},
                **_nova_model_input_with_options(caller, generated),
            }
            if provider == "nova"
            else _COMBINED_FIELD(caller, generated),
        }
    if provider != "nova":
        return {**extra_body, **{k: _COMBINED_FIELD(extra_body.get(k), v) for k, v in body.items()}}
    return {**extra_body, **_nova_model_input_with_options(_nova_model_input(extra_body), body)}


class BedrockEmbedding(BaseAWSLLM):
    _web_identity_session_policy: ClassVar[WebIdentitySessionPolicy] = BEDROCK_EMBEDDING_SESSION_POLICY

    @overload
    def _load_credentials(
        self,
        optional_params: dict,  # mutable-ok: the implementation pops the aws_* keys out of the caller's dict in place
        bearer_token: None = None,
        region_from_model: str | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> tuple[Credentials, str]: ...

    @overload
    def _load_credentials(
        self,
        optional_params: dict,  # mutable-ok: the implementation pops the aws_* keys out of the caller's dict in place
        bearer_token: str,
        region_from_model: str | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> tuple[None, str]: ...

    def _load_credentials(
        self,
        optional_params: dict[str, object],
        bearer_token: str | None = None,
        region_from_model: str | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> tuple[Credentials | None, str]:
        auth_params: Final = pop_aws_auth_params(optional_params)
        explicit_region_name: Final = _OPTIONAL_STR.validate_python(optional_params.pop("aws_region_name", None))
        aws_region_name = region_from_model if explicit_region_name is None else explicit_region_name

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

        credentials: Final[Credentials | None] = (
            None if bearer_token is not None else self.resolve_credentials(auth_params, aws_region_name, litellm_params)
        )
        return credentials, aws_region_name

    def _make_sync_call(
        self,
        client: HTTPHandler | None,
        timeout: float | httpx.Timeout | None,
        api_base: str,
        headers: dict[str, str],
        data: Mapping[str, object],
    ) -> _InvokeResult:
        if client is None or not isinstance(client, HTTPHandler):
            _params: Final = {}
            if timeout is not None:
                if isinstance(timeout, float) or isinstance(timeout, int):
                    timeout = httpx.Timeout(timeout)
                _params["timeout"] = timeout
            client = get_httpx_client(_params)
        else:
            client = client
        try:
            response: Final = client.post(url=api_base, headers=headers, data=json.dumps(data))
            response.raise_for_status()
        except httpx.HTTPStatusError as err:
            error_code: Final = err.response.status_code
            raise BedrockError(
                status_code=error_code,
                message=err.response.text,
                headers=err.response.headers,
                response=err.response,
            )
        except httpx.TimeoutException:
            raise BedrockError(status_code=408, message="Timeout error occurred.")

        return _invoke_result(response)

    async def _make_async_call(
        self,
        client: AsyncHTTPHandler | None,
        timeout: float | httpx.Timeout | None,
        api_base: str,
        headers: dict[str, str],
        data: Mapping[str, object],
    ) -> _InvokeResult:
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
            response: Final = await client.post(url=api_base, headers=headers, data=json.dumps(data))
            response.raise_for_status()
        except httpx.HTTPStatusError as err:
            error_code: Final = err.response.status_code
            raise BedrockError(
                status_code=error_code,
                message=err.response.text,
                headers=err.response.headers,
                response=err.response,
            )
        except httpx.TimeoutException:
            raise BedrockError(status_code=408, message="Timeout error occurred.")

        return _invoke_result(response)

    def _transform_response(
        self,
        response_list: list[dict[str, object]],
        model: str,
        provider: BEDROCK_EMBEDDING_PROVIDERS_LITERAL,
        is_async_invoke: bool | None = False,
        batch_data: list[dict[str, object]] | None = None,
        aws_region_name: str | None = None,
        metered_input_tokens: Sequence[int | None] = (),
        base64_embeddings: bool = False,
    ) -> EmbeddingResponse | None:
        """
        Transforms the response from the Bedrock embedding provider to the OpenAI format.
        """
        returned_response: EmbeddingResponse | None = None
        bedrock_model: Final = _without_region_path(model)
        is_async_job: Final = bool(is_async_invoke) and len(response_list) == 1 and "invocationArn" in response_list[0]

        # Handle async invoke responses (single response with invocationArn)
        if is_async_job:
            if provider == "twelvelabs":
                returned_response = TwelveLabsMarengoEmbeddingConfig().transform_async_invoke_response(
                    response=response_list[0], model=model
                )
            elif provider == "nova":
                returned_response = AmazonNovaEmbeddingConfig().transform_async_invoke_response(
                    response=response_list[0], model=model
                )
            else:
                # For other providers, create a generic async response
                invocation_arn: Final = response_list[0].get("invocationArn", "")

                from litellm.types.utils import Embedding, Usage

                embedding: Final = Embedding(
                    embedding=[],
                    index=0,
                    object="embedding",  # Must be literal "embedding"
                )
                usage: Final = Usage(prompt_tokens=0, total_tokens=0)

                # Create hidden params with job ID
                from litellm.types.llms.base import HiddenParams

                hidden_params: Final = HiddenParams()
                setattr(hidden_params, "_invocation_arn", invocation_arn)

                returned_response = EmbeddingResponse(
                    data=[embedding],
                    model=model,
                    usage=usage,
                    hidden_params=hidden_params,
                )
        else:
            # Handle regular invoke responses
            if bedrock_model == "amazon.titan-embed-image-v1":
                returned_response = AmazonTitanMultimodalEmbeddingG1Config().transform_response(
                    response_list=response_list, model=model, batch_data=batch_data
                )
            elif bedrock_model == "amazon.titan-embed-text-v1":
                returned_response = AmazonTitanG1Config().transform_response(response_list=response_list, model=model)
            elif bedrock_model == "amazon.titan-embed-text-v2:0":
                returned_response = AmazonTitanV2Config().transform_response(response_list=response_list, model=model)
            elif bedrock_model == "amazon.titan-embed-g1-text-02":
                returned_response = AmazonTitanG1Config().transform_response(response_list=response_list, model=model)
            elif provider == "twelvelabs":
                returned_response = TwelveLabsMarengoEmbeddingConfig().transform_response(
                    response_list=response_list, model=model, batch_data=batch_data
                )
            elif provider == "nova":
                returned_response = AmazonNovaEmbeddingConfig().transform_response(
                    response_list=response_list,
                    model=model,
                    batch_data=batch_data,
                    metered_input_tokens=metered_input_tokens,
                )

        ##########################################################
        # Validate returned response
        ##########################################################
        if returned_response is None:
            raise Exception(f"Unable to map model response to known provider format. model={model}")
        if aws_region_name is not None and not is_async_job:
            set_hidden_param(returned_response, "region_name", aws_region_name)
        return with_base64_embeddings(returned_response) if base64_embeddings else returned_response

    def _single_func_embeddings(
        self,
        client: HTTPHandler | None,
        timeout: float | httpx.Timeout | None,
        batch_data: list[dict[str, object]],
        credentials: Credentials | None,
        extra_headers: dict[str, object] | None,
        endpoint_url: str,
        aws_region_name: str,
        model: str,
        logging_obj: "LiteLLMLoggingObj",
        provider: BEDROCK_EMBEDDING_PROVIDERS_LITERAL,
        api_key: str | None = None,
        is_async_invoke: bool | None = False,
        extra_body: Mapping[str, object] = MappingProxyType({}),
        base64_embeddings: bool = False,
    ):
        results: Final[list[_InvokeResult]] = []
        for data in (_with_extra_body(provider, extra_body, item) for item in batch_data):
            headers = {"Content-Type": "application/json"}
            if extra_headers is not None:
                headers = {"Content-Type": "application/json", **extra_headers}

            prepped = self.get_request_headers(
                credentials=credentials,
                aws_region_name=aws_region_name,
                extra_headers=extra_headers,
                endpoint_url=endpoint_url,
                data=json.dumps(data),
                headers=headers,
                api_key=api_key,
            )

            ## LOGGING
            logging_obj.pre_call(
                input=data,
                api_key="",
                additional_args={
                    "complete_input_dict": data,
                    "api_base": prepped.url,
                    "headers": prepped.headers,
                },
            )
            headers_for_request = dict(prepped.headers) if hasattr(prepped, "headers") else {}
            result = self._make_sync_call(
                client=client,
                timeout=timeout,
                api_base=prepped.url,
                headers=headers_for_request,
                data=data,
            )
            response = result[0]

            ## LOGGING
            logging_obj.post_call(
                input=data,
                api_key="",
                original_response=response,
                additional_args={"complete_input_dict": data},
            )

            results.append(result)

        return self._transform_response(
            response_list=[body for body, _ in results],
            model=model,
            provider=provider,
            is_async_invoke=is_async_invoke,
            batch_data=batch_data,
            aws_region_name=aws_region_name,
            metered_input_tokens=tuple(count for _, count in results),
            base64_embeddings=base64_embeddings,
        )

    async def _async_single_func_embeddings(
        self,
        client: AsyncHTTPHandler | None,
        timeout: float | httpx.Timeout | None,
        batch_data: list[dict[str, object]],
        credentials: Credentials | None,
        extra_headers: dict[str, object] | None,
        endpoint_url: str,
        aws_region_name: str,
        model: str,
        logging_obj: "LiteLLMLoggingObj",
        provider: BEDROCK_EMBEDDING_PROVIDERS_LITERAL,
        api_key: str | None = None,
        is_async_invoke: bool | None = False,
        extra_body: Mapping[str, object] = MappingProxyType({}),
        base64_embeddings: bool = False,
    ):
        results: Final[list[_InvokeResult]] = []
        for data in (_with_extra_body(provider, extra_body, item) for item in batch_data):
            headers = {"Content-Type": "application/json"}
            if extra_headers is not None:
                headers = {"Content-Type": "application/json", **extra_headers}

            prepped = await run_aws_signing(
                self.get_request_headers,
                credentials=credentials,
                aws_region_name=aws_region_name,
                extra_headers=extra_headers,
                endpoint_url=endpoint_url,
                data=json.dumps(data),
                headers=headers,
                api_key=api_key,
            )

            ## LOGGING
            logging_obj.pre_call(
                input=data,
                api_key="",
                additional_args={
                    "complete_input_dict": data,
                    "api_base": prepped.url,
                    "headers": prepped.headers,
                },
            )
            # Convert CaseInsensitiveDict to regular dict for httpx compatibility
            # This ensures custom headers are properly forwarded, especially with IAM roles and custom api_base
            headers_for_request = dict(prepped.headers) if hasattr(prepped, "headers") else {}
            result = await self._make_async_call(
                client=client,
                timeout=timeout,
                api_base=prepped.url,
                headers=headers_for_request,
                data=data,
            )
            response = result[0]

            ## LOGGING
            logging_obj.post_call(
                input=data,
                api_key="",
                original_response=response,
                additional_args={"complete_input_dict": data},
            )

            results.append(result)
        ## TRANSFORM RESPONSE ##
        return self._transform_response(
            response_list=[body for body, _ in results],
            model=model,
            provider=provider,
            is_async_invoke=is_async_invoke,
            batch_data=batch_data,
            aws_region_name=aws_region_name,
            metered_input_tokens=tuple(count for _, count in results),
            base64_embeddings=base64_embeddings,
        )

    def embeddings(
        self,
        model: str,
        input: list[str],
        api_base: str | None,
        model_response: EmbeddingResponse,
        print_verbose: Callable[..., object],
        encoding: "Tokenizer | None",
        logging_obj: "LiteLLMLoggingObj",
        client: HTTPHandler | AsyncHTTPHandler | None,
        timeout: float | httpx.Timeout | None,
        aembedding: bool | None,
        extra_headers: dict[str, object] | None,
        optional_params: dict,
        litellm_params: dict,
        api_key: str | None = None,
    ) -> EmbeddingResponse:
        model_id_param: Final = _OPTIONAL_STR.validate_python(optional_params.pop("model_id", None)) or None
        owned_header_names, request_metadata_headers = bedrock_request_metadata_headers(
            _FIELDS.validate_python(litellm_params)
        )
        request_headers: Final = (
            {
                **{k: v for k, v in (extra_headers or {}).items() if k.lower() not in owned_header_names},
                **dict(request_metadata_headers),
            }
            if owned_header_names
            else extra_headers
        )
        has_async_invoke: Final = BEDROCK_ASYNC_INVOKE_ROUTE_PREFIX in model
        model_without_async_route: Final = without_bedrock_async_invoke_route(model)
        path_region: Final = split_bedrock_region_path(model_without_async_route)[0]
        bedrock_model: Final = _without_region_path(model_without_async_route)
        credentials, aws_region_name = self._load_credentials(
            optional_params,
            bearer_token=bedrock_bearer_token(api_key),
            region_from_model=self._get_aws_region_from_model_arn(model_id_param) or path_region,
            litellm_params=_FIELDS.validate_python(litellm_params),
        )

        ### TRANSFORMATION ###
        unencoded_model_id: Final = model_id_param or bedrock_model
        modelId: Final = urllib.parse.quote(unencoded_model_id, safe="")
        aws_region_name = self._get_aws_region_name(
            optional_params={"aws_region_name": aws_region_name},
            model=bedrock_model,
            model_id=unencoded_model_id,
        )
        provider: Final = self.get_bedrock_embedding_provider(bedrock_model)
        if provider is None:
            raise Exception(
                f"Unable to determine bedrock embedding provider for model: {bedrock_model}. "
                f"Supported providers: {list(get_args(BEDROCK_EMBEDDING_PROVIDERS_LITERAL))}"
            )
        extra_body: Final = extra_body_fields(optional_params)
        capability_model: Final = (
            unencoded_model_id
            if provider == "cohere" and not sets_mixed_input_flag(bedrock_model, "bedrock")
            else bedrock_model
        )
        base64_embeddings: Final = _FIELDS.validate_python(optional_params).get("encoding_format") == "base64"
        inference_params = copy.deepcopy(optional_params)
        inference_params = {
            **_caller_values_for_defaults(
                provider, capability_model, input, extra_body, (*_fields(optional_params), *extra_body)
            ),
            **{
                k: v
                for k, v in inference_params.items()
                if k.lower() not in self.aws_authentication_params and k not in ("extra_body", "encoding_format")
            },
        }
        inference_params.pop("user", None)  # make sure user is not passed in for bedrock call
        output_s3_uri: Final = _OPTIONAL_STR.validate_python(inference_params.get("output_s3_uri"))

        data: CohereEmbeddingRequest | None = None
        batch_data: list | None = None
        if provider == "cohere":
            data = BedrockCohereEmbeddingConfig().transform_request(
                model=capability_model,
                input=input,
                inference_params=inference_params,
                custom_llm_provider="bedrock",
                extra_body_fields=tuple(extra_body),
            )
        elif provider == "amazon" and bedrock_model in [
            "amazon.titan-embed-image-v1",
            "amazon.titan-embed-text-v1",
            "amazon.titan-embed-text-v2:0",
            "amazon.titan-embed-g1-text-02",
        ]:
            batch_data = []
            for i in input:
                if bedrock_model == "amazon.titan-embed-image-v1":
                    transformed_request: AmazonEmbeddingRequest = (
                        AmazonTitanMultimodalEmbeddingG1Config().transform_request(
                            input=i, inference_params=inference_params
                        )
                    )
                elif bedrock_model == "amazon.titan-embed-text-v1":
                    transformed_request = AmazonTitanG1Config().transform_request(
                        input=i, inference_params=inference_params
                    )
                elif bedrock_model == "amazon.titan-embed-text-v2:0":
                    transformed_request = AmazonTitanV2Config().transform_request(
                        input=i, inference_params=inference_params
                    )
                elif bedrock_model == "amazon.titan-embed-g1-text-02":
                    transformed_request = AmazonTitanG1Config().transform_request(
                        input=i, inference_params=inference_params
                    )
                else:
                    raise Exception(
                        "Unmapped model. Received={}. Expected={}".format(
                            bedrock_model,
                            [
                                "amazon.titan-embed-image-v1",
                                "amazon.titan-embed-text-v1",
                                "amazon.titan-embed-text-v2:0",
                                "amazon.titan-embed-g1-text-02",
                            ],
                        )
                    )
                batch_data.append(transformed_request)
        elif provider == "twelvelabs":
            batch_data = []
            for i in input:
                twelvelabs_request = TwelveLabsMarengoEmbeddingConfig(model=bedrock_model).transform_request(
                    input=i,
                    inference_params=inference_params,
                    async_invoke_route=has_async_invoke,
                    model_id=modelId,
                    output_s3_uri=output_s3_uri,
                    drop_params=drop_params_enabled(litellm_params),
                )
                batch_data.append(twelvelabs_request)
        elif provider == "nova":
            batch_data = []
            for i in input:
                nova_request = AmazonNovaEmbeddingConfig().transform_request(
                    input=i,
                    inference_params=inference_params,
                    async_invoke_route=has_async_invoke,
                    model_id=modelId,
                    output_s3_uri=output_s3_uri,
                )
                batch_data.append(nova_request)

        request_data: Final = None if data is None else {**extra_body, **data}
        batch_extra_body: Final = (
            _without_marengo_3_placed_fields(extra_body)
            if provider == "twelvelabs" and is_marengo_3_model(bedrock_model)
            else extra_body
        )

        ### SET RUNTIME ENDPOINT ###
        endpoint_url, proxy_endpoint_url = self.get_runtime_endpoint(
            api_base=api_base,
            aws_bedrock_runtime_endpoint=optional_params.pop("aws_bedrock_runtime_endpoint", None),
            aws_region_name=aws_region_name,
        )
        if has_async_invoke:
            endpoint_url = join_api_base(endpoint_url, "async-invoke")
        else:
            endpoint_url = join_api_base(endpoint_url, f"model/{modelId}/invoke")
        priced_region: Final = get_bedrock_host_region(endpoint_url) or aws_region_name

        if batch_data is not None:
            if aembedding:
                return self._async_single_func_embeddings(
                    client=(client if client is not None and isinstance(client, AsyncHTTPHandler) else None),
                    timeout=timeout,
                    batch_data=batch_data,
                    extra_body=batch_extra_body,
                    credentials=credentials,
                    extra_headers=request_headers,
                    endpoint_url=endpoint_url,
                    aws_region_name=priced_region,
                    model=model_without_async_route,
                    logging_obj=logging_obj,
                    api_key=api_key,
                    provider=provider,
                    is_async_invoke=has_async_invoke,
                    base64_embeddings=base64_embeddings,
                )
            returned_response: Final = self._single_func_embeddings(
                client=(client if client is not None and isinstance(client, HTTPHandler) else None),
                timeout=timeout,
                batch_data=batch_data,
                extra_body=batch_extra_body,
                credentials=credentials,
                extra_headers=request_headers,
                endpoint_url=endpoint_url,
                aws_region_name=priced_region,
                model=model_without_async_route,
                logging_obj=logging_obj,
                api_key=api_key,
                provider=provider,
                is_async_invoke=has_async_invoke,
                base64_embeddings=base64_embeddings,
            )
            if returned_response is None:
                raise Exception("Unable to map Bedrock request to provider")
            return returned_response
        elif request_data is None:
            raise Exception("Unable to map Bedrock request to provider")

        headers = {"Content-Type": "application/json"}
        if request_headers is not None:
            headers = {"Content-Type": "application/json", **request_headers}

        prepped: Final = self.get_request_headers(
            credentials=credentials,
            aws_region_name=aws_region_name,
            extra_headers=request_headers,
            endpoint_url=endpoint_url,
            data=json.dumps(request_data),
            headers=headers,
            api_key=api_key,
        )

        ## ROUTING ##
        # Convert CaseInsensitiveDict to regular dict for httpx compatibility
        headers_for_request: Final = dict(prepped.headers) if hasattr(prepped, "headers") else {}
        set_hidden_param(model_response, "region_name", priced_region)
        return cohere_embedding(
            model=model_without_async_route,
            input=input,
            model_response=model_response,
            logging_obj=logging_obj,
            optional_params=optional_params,
            encoding=encoding,
            data=request_data,
            complete_api_base=prepped.url,
            api_key=None,
            aembedding=aembedding,
            timeout=timeout,
            client=client,
            headers=headers_for_request,
        )

    async def _get_async_invoke_status(
        self, invocation_arn: str, aws_region_name: str, logging_obj=None, **kwargs
    ) -> dict:
        """
        Get the status of an async invoke job using the GetAsyncInvoke operation.

        Args:
            invocation_arn: The invocation ARN from the async invoke response
            aws_region_name: AWS region name
            **kwargs: Additional parameters (credentials, etc.)

        Returns:
            dict: Status response from AWS Bedrock
        """

        job_region_name: Final = self._get_aws_region_from_model_arn(invocation_arn) or aws_region_name
        endpoint_url, _ = self.get_runtime_endpoint(
            api_base=_OPTIONAL_STR.validate_python(_FIELDS.validate_python(kwargs).get("api_base")),
            aws_bedrock_runtime_endpoint=kwargs.get("aws_bedrock_runtime_endpoint"),
            aws_region_name=job_region_name,
        )

        from urllib.parse import quote

        # Encode the ARN for use in URL path
        encoded_arn: Final = quote(invocation_arn, safe="")
        status_url: Final = join_api_base(endpoint_url, f"async-invoke/{encoded_arn}")

        # Prepare headers for GET request
        headers: Final = {"Content-Type": "application/json"}

        def sign_status_request() -> AWSPreparedRequest:
            credentials, _ = self._load_credentials(kwargs)
            return _sign_get_request(
                credentials=credentials,
                url=status_url,
                headers=headers,
                aws_region_name=get_bedrock_host_region(endpoint_url) or job_region_name,
            )

        prepped: Final = await run_aws_signing(sign_status_request)

        # LOGGING
        if logging_obj is not None:
            # Create custom curl command for GET request
            masked_headers: Final = logging_obj._get_masked_headers(prepped.headers)
            formatted_headers: Final = " ".join([f"-H '{k}: {v}'" for k, v in masked_headers.items()])
            custom_curl = "\n\nGET Request Sent from LiteLLM:\n"
            custom_curl += "curl -X GET \\\n"
            custom_curl += f"{prepped.url} \\\n"
            custom_curl += f"{formatted_headers}\n"

            logging_obj.pre_call(
                input=invocation_arn,
                api_key="",
                additional_args={
                    "complete_input_dict": {"invocation_arn": invocation_arn},
                    "api_base": prepped.url,
                    "headers": prepped.headers,
                    "request_str": custom_curl,  # Override with custom GET curl command
                },
            )

        # Make the GET request
        client: Final = get_async_httpx_client(llm_provider=LlmProviders.BEDROCK)
        response: Final = await client.get(
            url=prepped.url,
            headers=prepped.headers,
        )

        # LOGGING
        if logging_obj is not None:
            logging_obj.post_call(
                input=invocation_arn,
                api_key="",
                original_response=response,
                additional_args={"complete_input_dict": {"invocation_arn": invocation_arn}},
            )

        # Parse response
        if response.status_code == 200:
            return _JSON_OBJECT.validate_python(response.json())
        else:
            raise Exception(
                f"Failed to get async invoke status: {response.status_code} - {redact_aws_sigv4_echoes(response.text)}"
            )

    async def get_async_invoke_status(
        self,
        invocation_arn: str,
        aws_region_name: str,
        logging_obj: "LiteLLMLoggingObj | None" = None,
        **kwargs: object,  # kwargs-ok: mirrors private method extension kwargs
    ) -> TwelveLabsAsyncInvokeStatusResponse:
        return await self._get_async_invoke_status(invocation_arn, aws_region_name, logging_obj, **kwargs)
