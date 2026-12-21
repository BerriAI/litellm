import itertools
from collections.abc import Coroutine, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final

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
from .transformation import SagemakerRerankConfig, TeiRerankBatch

if TYPE_CHECKING:
    from botocore.credentials import Credentials

_HEADER_VALUES: Final = TypeAdapter(dict[str, str], config=ConfigDict(hide_input_in_errors=True))
_CONFIG: Final = SagemakerRerankConfig()


@dataclass(frozen=True, slots=True)
class _SignedRerankRequest:
    url: str
    headers: Mapping[str, str]
    body: bytes


@dataclass(frozen=True, slots=True)
class _RerankSigner:
    url: str
    region: str
    credentials: "Credentials"
    headers_to_sign: Mapping[str, str]
    unsigned_headers: Mapping[str, str]

    def signed(self, batch: TeiRerankBatch) -> _SignedRerankRequest:
        body: Final = batch.body()
        prepared: Final = sign_aws_request(
            "POST", lambda: self.credentials, "sagemaker", self.region, self.url, body, self.headers_to_sign
        )
        return _SignedRerankRequest(
            url=self.url,
            headers={**self.unsigned_headers, **_HEADER_VALUES.validate_python(dict(prepared.headers))},
            body=body,
        )


def _status_error(error: httpx.HTTPStatusError) -> SagemakerError:
    return SagemakerError(
        status_code=error.response.status_code, message=error.response.text, headers=error.response.headers
    )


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
        batches: Final = _CONFIG.tei_batches(optional_rerank_params)
        signer: Final = self._signer(model, optional_params, api_base, extra_headers)
        data: Final = _CONFIG.transform_rerank_request(
            model=model, optional_rerank_params=optional_rerank_params, headers=extra_headers or {}
        )
        logging_obj.pre_call(  # pyright: ignore[reportUnknownMemberType]  # Logging.pre_call is untyped
            input=data,
            api_key="",
            additional_args={
                "complete_input_dict": data,
                "api_base": signer.url,
                "headers": dict(signer.unsigned_headers),
            },
        )
        if _is_async:
            return self._arerank(
                batches,
                signer,
                optional_rerank_params,
                logging_obj,
                timeout,
                client if isinstance(client, AsyncHTTPHandler) else None,
            )
        sync_client: Final = client if isinstance(client, HTTPHandler) else get_httpx_client()
        replies: Final = tuple(_post(sync_client, signer.signed(batch), timeout) for batch in batches)
        return self._rerank_response(batches, replies, optional_rerank_params, logging_obj)

    async def _arerank(
        self,
        batches: tuple[TeiRerankBatch, ...],
        signer: _RerankSigner,
        optional_rerank_params: Mapping[str, object],
        logging_obj: LitellmLogging,
        timeout: float | httpx.Timeout | None,
        client: AsyncHTTPHandler | None,
    ) -> RerankResponse:
        async_client: Final = (
            client if client is not None else get_async_httpx_client(llm_provider=litellm.LlmProviders.SAGEMAKER)
        )
        replies: Final = tuple([await _apost(async_client, signer.signed(batch), timeout) for batch in batches])
        return self._rerank_response(batches, replies, optional_rerank_params, logging_obj)

    def _rerank_response(
        self,
        batches: tuple[TeiRerankBatch, ...],
        replies: tuple[httpx.Response, ...],
        optional_rerank_params: Mapping[str, object],
        logging_obj: LitellmLogging,
    ) -> RerankResponse:
        logging_obj.post_call(  # pyright: ignore[reportUnknownMemberType]  # Logging.post_call is untyped
            original_response="\n".join(reply.text for reply in replies), api_key=""
        )
        items: Final = itertools.chain.from_iterable(
            _CONFIG.tei_batch_items(reply.content, batch) for batch, reply in zip(batches, replies)
        )
        return _CONFIG.ranked_response(items, optional_rerank_params)

    def _signer(
        self,
        model: str,
        optional_params: Mapping[str, object],
        api_base: str | None,
        extra_headers: Mapping[str, object] | None,
    ) -> _RerankSigner:
        region: Final = self._get_aws_region_name(  # pyright: ignore[reportUnknownMemberType]  # takes a bare dict
            optional_params=dict(optional_params), model=model, model_id=None
        )
        url: Final = _CONFIG.get_complete_url(
            api_base=api_base,
            model=model,
            optional_params={
                "aws_region_name": region,
                "sagemaker_base_url": optional_params.get("sagemaker_base_url"),
            },
        )
        headers: Final = _HEADER_VALUES.validate_python(
            _CONFIG.validate_environment(headers=extra_headers or {}, model=model, optional_params=optional_params)
        )
        return _RerankSigner(
            url=url,
            region=region,
            credentials=self.resolve_credentials(AwsAuthParams.model_validate(optional_params), region),
            headers_to_sign=_HEADER_VALUES.validate_python(self._filter_headers_for_aws_signature(headers)),
            unsigned_headers={
                name: value for name, value in headers.items() if name.lower() not in SIGV4_COMPUTED_HEADERS
            },
        )


def _post(client: HTTPHandler, request: _SignedRerankRequest, timeout: float | httpx.Timeout | None) -> httpx.Response:
    try:
        return client.post(  # pyright: ignore[reportUnknownMemberType]  # files takes a bare dict
            url=request.url, headers=dict(request.headers), data=request.body, timeout=timeout
        )
    except httpx.HTTPStatusError as error:
        raise _status_error(error) from error


async def _apost(
    client: AsyncHTTPHandler, request: _SignedRerankRequest, timeout: float | httpx.Timeout | None
) -> httpx.Response:
    try:
        return await client.post(url=request.url, headers=dict(request.headers), data=request.body, timeout=timeout)
    except httpx.HTTPStatusError as error:
        raise _status_error(error) from error
