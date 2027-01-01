import json
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, cast

import httpx
from pydantic import ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm.litellm_core_utils.clientside_credential_handler import (
    caller_aws_key_pair,
    caller_sent_clientside_auth_params,
    caller_sent_endpoint,
    sent_aws_session_token,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
    get_httpx_client,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.bedrock import BedrockPreparedRequest
from litellm.types.rerank import RerankRequest
from litellm.types.utils import RerankResponse

from ..base_aws_llm import BaseAWSLLM, Boto3CredentialsInfo
from ..common_utils import BedrockError
from .transformation import BedrockRerankConfig

if TYPE_CHECKING:
    from botocore.credentials import Credentials

_JSON_DICT: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))
_PINS: Final = TypeAdapter(list[str | dict[str, object]], config=ConfigDict(hide_input_in_errors=True))
_CALLER_ENDPOINT_WITHOUT_OWN_KEYS: Final = (
    "Rejected Request: a Bedrock rerank request sent to its own api_base or aws_bedrock_runtime_endpoint must sign "
    "with only its own aws_access_key_id and aws_secret_access_key (plus an optional aws_session_token), so the "
    "model's and the proxy's AWS credentials never sign a request to an endpoint the request chose. A request can "
    "send those keys only when the model lists them in configurable_clientside_auth_params or the proxy sets "
    "allow_client_side_credentials."
)
_CALLER_SIGNING_FIELDS: Final = frozenset(
    {
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "aws_session_name",
        "aws_external_id",
        "aws_session_tags",
    }
)


def _endpoint_source(api_base: str | None, runtime_endpoint: object) -> tuple[str, str] | None:
    if isinstance(runtime_endpoint, str) and runtime_endpoint:
        return "aws_bedrock_runtime_endpoint", runtime_endpoint
    if get_secret_str("AWS_BEDROCK_RUNTIME_ENDPOINT") or not api_base:
        return None
    return "api_base", api_base


def _admin_pinned_api_base(endpoint: str, pins: object) -> bool:
    try:
        entries: Final = _PINS.validate_python(pins or [])
    except ValidationError:
        return False
    patterns: Final = (entry.get("api_base") for entry in entries if isinstance(entry, Mapping))
    return any(isinstance(pattern, str) and _matches_pin(endpoint, pattern) for pattern in patterns)


def _matches_pin(endpoint: str, pattern: str) -> bool:
    try:
        return pattern == endpoint or re.match(pattern, endpoint) is not None
    except re.error:
        return False


def _caller_chose_endpoint(api_base: str | None, optional_params: Mapping[str, object], request: object) -> bool:
    source: Final = _endpoint_source(api_base, optional_params.get("aws_bedrock_runtime_endpoint"))
    if source is None:
        return False
    field, endpoint = source
    proxy_request: Final = as_str_mapping(request)
    if not caller_sent_endpoint(proxy_request, field, endpoint):
        return False
    admin_pinned: Final = (
        field == "api_base"
        and not caller_sent_clientside_auth_params(proxy_request)
        and _admin_pinned_api_base(endpoint, optional_params.get("configurable_clientside_auth_params"))
    )
    return not admin_pinned


def _caller_key_pair(optional_params: Mapping[str, object], request: object) -> "Credentials | None":
    from botocore.credentials import Credentials

    key_id: Final = optional_params.get("aws_access_key_id")
    secret: Final = optional_params.get("aws_secret_access_key")
    token: Final = optional_params.get("aws_session_token")
    if not isinstance(key_id, str) or not isinstance(secret, str):
        return None
    pair: Final = caller_aws_key_pair(as_str_mapping(request), key_id, secret)
    if pair is None or not frozenset(pair["aws_fields"]) <= _CALLER_SIGNING_FIELDS:
        return None
    caller_token: Final = token if isinstance(token, str) and sent_aws_session_token(pair, token) else None
    return Credentials(access_key=key_id, secret_key=secret, token=caller_token)


class BedrockRerankHandler(BaseAWSLLM):
    async def arerank(
        self,
        prepared_request: BedrockPreparedRequest,
        logging_obj: LitellmLogging,
        timeout: float | httpx.Timeout | None = None,
        client: AsyncHTTPHandler | None = None,
    ):
        if client is None:
            client = get_async_httpx_client(llm_provider=litellm.LlmProviders.BEDROCK)
        try:
            response: Final = await client.post(
                url=prepared_request["endpoint_url"],
                headers=dict(prepared_request["prepped"].headers),
                data=prepared_request["body"],
                timeout=timeout,
                logging_obj=logging_obj,
            )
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

        return BedrockRerankConfig().transform_response(_JSON_DICT.validate_python(response.json()))

    def rerank(
        self,
        model: str,
        query: str,
        documents: list[str | dict[str, object]],
        optional_params: dict[str, object],
        logging_obj: LitellmLogging,
        top_n: int | None = None,
        rank_fields: list[str] | None = None,
        return_documents: bool | None = True,
        max_chunks_per_doc: int | None = None,
        _is_async: bool | None = False,
        timeout: float | httpx.Timeout | None = None,
        api_base: str | None = None,
        extra_headers: dict | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> RerankResponse:
        request_data: Final = RerankRequest(
            model=model,
            query=query,
            documents=documents,
            top_n=top_n,
            rank_fields=rank_fields,
            return_documents=return_documents,
        )
        data: Final = BedrockRerankConfig().transform_request(request_data)

        prepared_request: Final = self._prepare_request(
            model=model,
            optional_params=optional_params,
            api_base=api_base,
            extra_headers=extra_headers,
            data=cast(dict, data),
            litellm_params=as_str_mapping(getattr(logging_obj, "litellm_params", None)),
        )

        logging_obj.pre_call(
            input=data,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": prepared_request["endpoint_url"],
                "headers": dict(prepared_request["prepped"].headers),
            },
        )

        if _is_async:
            return self.arerank(
                prepared_request,
                logging_obj=logging_obj,
                timeout=timeout,
                client=client if client is not None and isinstance(client, AsyncHTTPHandler) else None,
            )

        if client is None or not isinstance(client, HTTPHandler):
            client = get_httpx_client()
        try:
            response: Final = client.post(
                url=prepared_request["endpoint_url"],
                headers=dict(prepared_request["prepped"].headers),
                data=prepared_request["body"],
                timeout=timeout,
            )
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

        logging_obj.post_call(
            original_response=response.text,
            api_key="",
        )

        response_json: Final = _JSON_DICT.validate_python(response.json())

        return BedrockRerankConfig().transform_response(response_json)

    def _caller_signing_target(
        self, model: str, optional_params: Mapping[str, object], request: object
    ) -> Boto3CredentialsInfo:
        credentials: Final = _caller_key_pair(optional_params, request)
        if credentials is None:
            raise litellm.BadRequestError(
                message=_CALLER_ENDPOINT_WITHOUT_OWN_KEYS, model=model, llm_provider="bedrock"
            )
        return Boto3CredentialsInfo.model_validate(
            {
                "credentials": credentials,
                "aws_region_name": self.get_aws_region_name(dict(optional_params), model),
                "aws_bedrock_runtime_endpoint": optional_params.get("aws_bedrock_runtime_endpoint"),
            }
        )

    def _prepare_request(
        self,
        model: str,
        api_base: str | None,
        extra_headers: dict[str, object] | None,
        data: dict[str, object],
        optional_params: dict[str, object],
        litellm_params: Mapping[str, object] | None = None,
    ) -> BedrockPreparedRequest:
        request: Final = (litellm_params or {}).get("proxy_server_request")
        boto3_credentials_info: Final = (
            self._caller_signing_target(model, optional_params, request)
            if _caller_chose_endpoint(api_base, optional_params, request)
            else self._get_boto_credentials_from_optional_params(optional_params, model, litellm_params=litellm_params)
        )

        ### SET RUNTIME ENDPOINT ###
        _, proxy_endpoint_url = self.get_runtime_endpoint(
            api_base=api_base,
            aws_bedrock_runtime_endpoint=boto3_credentials_info.aws_bedrock_runtime_endpoint,
            aws_region_name=boto3_credentials_info.aws_region_name,
        )
        proxy_endpoint_url = proxy_endpoint_url.replace("bedrock-runtime", "bedrock-agent-runtime")
        proxy_endpoint_url = join_api_base(proxy_endpoint_url, "rerank")

        body: Final = json.dumps(data).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if extra_headers is not None:
            headers = {"Content-Type": "application/json", **extra_headers}

        prepped: Final = self.get_request_headers(
            credentials=boto3_credentials_info.credentials,
            aws_region_name=boto3_credentials_info.aws_region_name,
            extra_headers=extra_headers,
            endpoint_url=proxy_endpoint_url,
            data=body,
            headers=headers,
            supports_bearer_token=False,
        )

        return BedrockPreparedRequest(
            endpoint_url=proxy_endpoint_url,
            prepped=prepped,
            body=body,
            data=data,
        )
