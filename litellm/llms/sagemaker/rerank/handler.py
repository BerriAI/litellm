import json
from collections.abc import Coroutine, Mapping
from dataclasses import dataclass
from functools import partial
from typing import ClassVar, Final

import httpx
from pydantic import ConfigDict, TypeAdapter

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
from litellm.llms.bedrock.base_aws_llm import SIGV4_COMPUTED_HEADERS, BaseAWSLLM, sign_aws_request
from litellm.llms.bedrock.web_identity_session_policy import SAGEMAKER_SESSION_POLICY, WebIdentitySessionPolicy
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
    get_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # its params argument is a bare dict
)
from litellm.types.llms.bedrock import AwsAuthParams
from litellm.types.rerank import RerankResponse

from ..common_utils import SagemakerError
from .transformation import SagemakerRerankConfig

_HEADER_VALUES: Final = TypeAdapter(dict[str, str], config=ConfigDict(hide_input_in_errors=True))
_CONFIG: Final = SagemakerRerankConfig()


@dataclass(frozen=True, slots=True)
class _SignedRerankRequest:
    url: str
    headers: Mapping[str, str]
    body: bytes
    data: Mapping[str, object]


class SagemakerRerankHandler(BaseAWSLLM):
    _web_identity_session_policy: ClassVar[WebIdentitySessionPolicy] = SAGEMAKER_SESSION_POLICY

    def rerank(
        self,
        model: str,
        optional_rerank_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        logging_obj: LitellmLogging,
        _is_async: bool = False,
        timeout: float | httpx.Timeout | None = None,
        api_base: str | None = None,
        extra_headers: Mapping[str, object] | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> RerankResponse | Coroutine[None, None, RerankResponse]:
        request: Final = self._signed_request(model, optional_rerank_params, optional_params, api_base, extra_headers)
        logging_obj.pre_call(  # pyright: ignore[reportUnknownMemberType]  # Logging.pre_call is untyped
            input=request.data,
            api_key="",
            additional_args={
                "complete_input_dict": request.data,
                "api_base": request.url,
                "headers": dict(request.headers),
            },
        )
        if _is_async:
            return self._arerank(
                model,
                request,
                optional_rerank_params,
                logging_obj,
                timeout,
                client if isinstance(client, AsyncHTTPHandler) else None,
            )
        sync_client: Final = client if isinstance(client, HTTPHandler) else get_httpx_client()
        try:
            response: Final = sync_client.post(  # pyright: ignore[reportUnknownMemberType]  # files takes a bare dict
                url=request.url, headers=dict(request.headers), data=request.body, timeout=timeout
            )
        except httpx.HTTPStatusError as error:
            raise SagemakerError(
                status_code=error.response.status_code, message=error.response.text, headers=error.response.headers
            ) from error
        return self._rerank_response(model, response, optional_rerank_params, logging_obj)

    async def _arerank(
        self,
        model: str,
        request: _SignedRerankRequest,
        optional_rerank_params: Mapping[str, object],
        logging_obj: LitellmLogging,
        timeout: float | httpx.Timeout | None,
        client: AsyncHTTPHandler | None,
    ) -> RerankResponse:
        async_client: Final = (
            client if client is not None else get_async_httpx_client(llm_provider=litellm.LlmProviders.SAGEMAKER)
        )
        try:
            response: Final = await async_client.post(
                url=request.url, headers=dict(request.headers), data=request.body, timeout=timeout
            )
        except httpx.HTTPStatusError as error:
            raise SagemakerError(
                status_code=error.response.status_code, message=error.response.text, headers=error.response.headers
            ) from error
        return self._rerank_response(model, response, optional_rerank_params, logging_obj)

    def _rerank_response(
        self,
        model: str,
        response: httpx.Response,
        optional_rerank_params: Mapping[str, object],
        logging_obj: LitellmLogging,
    ) -> RerankResponse:
        logging_obj.post_call(  # pyright: ignore[reportUnknownMemberType]  # Logging.post_call is untyped
            original_response=response.text, api_key=""
        )
        return _CONFIG.transform_rerank_response(
            model=model,
            raw_response=response,
            model_response=RerankResponse(),
            logging_obj=logging_obj,
            optional_params=optional_rerank_params,
        )

    def _signed_request(
        self,
        model: str,
        optional_rerank_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        api_base: str | None,
        extra_headers: Mapping[str, object] | None,
    ) -> _SignedRerankRequest:
        region: Final = self._get_aws_region_name(  # pyright: ignore[reportUnknownMemberType]  # takes a bare dict
            optional_params=dict(optional_params), model=model, model_id=None
        )
        url: Final = _CONFIG.get_complete_url(
            api_base=api_base, model=model, optional_params={"aws_region_name": region}
        )
        data: Final = _CONFIG.transform_rerank_request(
            model=model, optional_rerank_params=optional_rerank_params, headers=extra_headers or {}
        )
        headers: Final = _HEADER_VALUES.validate_python(
            _CONFIG.validate_environment(headers=extra_headers or {}, model=model, optional_params=optional_params)
        )
        body: Final = json.dumps(data).encode("utf-8")
        signed: Final = sign_aws_request(
            "POST",
            partial(self.resolve_credentials, AwsAuthParams.model_validate(optional_params), region),
            "sagemaker",
            region,
            url,
            body,
            _HEADER_VALUES.validate_python(self._filter_headers_for_aws_signature(headers)),
        )
        unsigned_headers: Final = {
            name: value for name, value in headers.items() if name.lower() not in SIGV4_COMPUTED_HEADERS
        }
        return _SignedRerankRequest(
            url=url,
            headers={**unsigned_headers, **_HEADER_VALUES.validate_python(dict(signed.headers))},
            body=body,
            data=data,
        )
