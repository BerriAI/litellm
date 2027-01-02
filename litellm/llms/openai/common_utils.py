"""
Common helpers / utils across al OpenAI endpoints
"""

import asyncio
import copy
import hashlib
import inspect
import json
import os
import ssl
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, Optional, Protocol, TypeAlias, TypeVar
from urllib.parse import urlsplit

import httpx2 as httpx
import openai
from openai import AsyncAzureOpenAI, AsyncOpenAI, AzureOpenAI, DefaultAsyncHttpxClient, DefaultHttpxClient, OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.completion_usage import CompletionUsage
from pydantic import BaseModel, TypeAdapter

if TYPE_CHECKING:
    from aiohttp import ClientSession

import litellm
from litellm._logging import verbose_logger
from litellm.exceptions import Timeout, error_response_without_credentials
from litellm.litellm_core_utils.completion_timeout import CompletionTimeout
from litellm.litellm_core_utils.core_helpers import as_str_mapping, decoded_json_object, iter_items
from litellm.litellm_core_utils.reasoning_effort_utils import REASONING_PARAMS, warn_dropped_reasoning_params
from litellm.litellm_core_utils.token_counter import token_counter, usage_tokenizer_model
from litellm.llms.base_llm.chat.transformation import BaseLLMException, RelayOnlyBodyLLMException
from litellm.llms.custom_httpx.accept_encoding import ACCEPT_ENCODING_HEADER
from litellm.llms.custom_httpx.first_output_deadline import first_output_deadline_hooks
from litellm.llms.custom_httpx.http2_graceful_goaway import drain_http2_connections_on_graceful_goaway
from litellm.llms.custom_httpx.http_handler import (
    _DEFAULT_TTL_FOR_HTTPX_CLIENTS,
    AsyncHTTPHandler,
    build_httpx_limits,
    get_ssl_configuration,
    http2_enabled,
    normalize_keepalive_timeout,
)
from litellm.llms.openai_like.common_utils import accepts_openai_key
from litellm.secret_managers.main import get_secret_str, secret_manager_would_be_consulted
from litellm.types.llms.openai import CreateBatchRequest, CreateFileRequest


def _is_plain_dict(value: object) -> bool:
    return isinstance(value, dict)


def _is_list(value: object) -> bool:
    return isinstance(value, list)


def _contains_cache_control(value: object) -> bool:
    pending: Final[list[object]] = [value]  # mutable-ok: a local worklist, never returned or stored
    while pending:
        node = pending.pop()
        mapping = as_str_mapping(node)
        if mapping is not None:
            if "cache_control" in mapping:
                return True
            pending.extend(mapping.values())
        elif _is_list(node):
            pending.extend(iter_items(node))
    return False


def without_cache_control(item: object) -> object:
    """Return `item` with every `cache_control` key removed, without touching the original.

    `filter_value_from_dict` deletes the key in place and recurses into nested dicts and
    lists, so the caller's own message, tool or input object has to be copied first: it
    may reuse the same list on a provider that does support prompt caching. The copy is
    skipped when there is nothing to strip, which keeps the object identity the
    pass-through paths rely on and avoids a deep copy on every request.
    """
    from litellm.litellm_core_utils.prompt_templates.common_utils import filter_value_from_dict

    if not _is_plain_dict(item) or not _contains_cache_control(item):
        return item
    copied: Final = copy.deepcopy(item)
    if isinstance(copied, dict):
        filter_value_from_dict(copied, "cache_control")
    return copied


def _get_client_init_params(cls: type) -> tuple[str, ...]:
    """Extract __init__ parameter names (excluding 'self') from a class."""
    return tuple(p for p in inspect.signature(cls.__init__).parameters if p != "self")


_OPENAI_INIT_PARAMS: Final[tuple[str, ...]] = _get_client_init_params(OpenAI)
_AZURE_OPENAI_INIT_PARAMS: Final[tuple[str, ...]] = _get_client_init_params(AzureOpenAI)


_OPENAI_API_HOST: Final[str] = "api.openai.com"

_CreatedT = TypeVar("_CreatedT")
_CreateRequestT = TypeVar("_CreateRequestT", CreateFileRequest, CreateBatchRequest)
_RETRY_COUNT_HEADER: Final = "x-stainless-retry-count"
_CAUSES_THAT_CANNOT_HAVE_CREATED_ANYTHING: Final = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.PoolTimeout,
    httpx.ProxyError,
    httpx.WriteTimeout,
    httpx.WriteError,
    httpx.LocalProtocolError,
    httpx.UnsupportedProtocol,
)
_METHODS_THAT_CREATE_NOTHING: Final = frozenset({"GET", "HEAD", "OPTIONS"})
_LOOKUPS_SENT_AS_POST: Final = (":fetchPredictOperation",)
_STATUSES_THE_SDK_RETRIES: Final = frozenset({408, 409, 429})
_REQUEST_TIMEOUT: Final = 408
_GATEWAY_TIMEOUT: Final = 504
_LONGEST_CAUSE_CHAIN: Final = 10


class CreatedButUnreadable(BaseLLMException):
    pass


_WIRE_FAILURES: Final = (httpx.TransportError, httpx.HTTPStatusError, openai.APIStatusError)
_LITELLM_WRAPPERS: Final = (openai.APIError, BaseLLMException)
_ERRORS_LITELLM_WRAPS_IMPLICITLY: Final = (BaseLLMException, Timeout, httpx.TransportError, httpx.HTTPStatusError)


def _cannot_have_created(error: openai.APIError) -> bool:
    return isinstance(error, openai.APIConnectionError) and isinstance(
        error.__cause__, _CAUSES_THAT_CANNOT_HAVE_CREATED_ANYTHING
    )


def _header_value(headers: Mapping[str, str], name: str) -> str | None:
    return headers.get(name)


def _retry_the_provider_asked_for(response: httpx.Response) -> bool | None:
    match _header_value(response.headers, "x-should-retry"):
        case "true":
            return True
        case "false":
            return False
        case _:
            return None


def _provider_asks_for_a_retry(response: httpx.Response) -> bool:
    asked: Final = _retry_the_provider_asked_for(response)
    if asked is not None:
        return asked
    return response.status_code in _STATUSES_THE_SDK_RETRIES or (
        response.status_code >= 500 and response.status_code != _GATEWAY_TIMEOUT
    )


def _provider_rejected_the_request(response: httpx.Response) -> bool:
    return 400 <= response.status_code < 500 and response.status_code != _REQUEST_TIMEOUT


def _answer_says_it_may_exist(response: httpx.Response) -> bool:
    if _provider_rejected_the_request(response):
        return False
    asked: Final = _retry_the_provider_asked_for(response)
    if asked is not None:
        return not asked
    return response.status_code == _GATEWAY_TIMEOUT


def _error_it_wraps(error: BaseException) -> BaseException | None:
    if error.__cause__ is not None:
        return error.__cause__
    if error.__suppress_context__ or not isinstance(error, _LITELLM_WRAPPERS):
        return None
    return error.__context__ if isinstance(error.__context__, _ERRORS_LITELLM_WRAPS_IMPLICITLY) else None


def _cause_chain(error: BaseException | None, links_left: int = _LONGEST_CAUSE_CHAIN) -> tuple[BaseException, ...]:
    if error is None or links_left == 0:
        return ()
    return (error, *_cause_chain(_error_it_wraps(error), links_left - 1))


class CreatedOnSomeDeployments(Exception):
    def __init__(self, failure: BaseException) -> None:
        super().__init__("Another deployment in this model group already created it")
        self.__cause__ = _error_it_wraps(failure)


class CreatedButNotRecorded(Exception):
    def __init__(self) -> None:
        super().__init__("The provider created it, but LiteLLM could not record or cancel it")


def _request_it_sent(
    failure: httpx.TransportError | httpx.HTTPStatusError | openai.APIStatusError,
) -> httpx.Request | None:
    if not isinstance(failure, httpx.TransportError) and failure.response.history:
        return failure.response.history[0].request
    try:
        return failure.request
    except RuntimeError:
        return None


def _failed_on_a_read(failure: BaseException) -> bool:
    if not isinstance(failure, _WIRE_FAILURES):
        return False
    request: Final = _request_it_sent(failure)
    return request is not None and (
        request.method in _METHODS_THAT_CREATE_NOTHING or request.url.path.endswith(_LOOKUPS_SENT_AS_POST)
    )


CreatedResource: TypeAlias = Literal["file", "batch", "video", "character", "container"]

NON_IDEMPOTENT_CREATES: Final[Mapping[str, CreatedResource]] = MappingProxyType(
    {
        "acreate_file": "file",
        "acreate_batch": "batch",
        "avideo_generation": "video",
        "avideo_remix": "video",
        "avideo_edit": "video",
        "avideo_extension": "video",
        "avideo_create_character": "character",
        "acreate_container": "container",
    }
)


def read_create_answer(read: Callable[[], _CreatedT]) -> _CreatedT:
    try:
        return read()
    except (BaseLLMException, openai.APIError):
        raise
    except Exception as failure:
        raise CreatedButUnreadable(
            status_code=502, message=f"The provider accepted the create, but its answer could not be read: {failure}"
        ) from failure


def create_may_already_exist(error: BaseException) -> bool:
    chain: Final = _cause_chain(error)
    if any(isinstance(link, (CreatedOnSomeDeployments, CreatedButUnreadable, CreatedButNotRecorded)) for link in chain):
        return True
    wire_failures: Final = tuple(link for link in chain if isinstance(link, _WIRE_FAILURES))
    if wire_failures and _failed_on_a_read(wire_failures[-1]):
        return False
    match wire_failures[-1] if wire_failures else None:
        case openai.APIStatusError(response=response) | httpx.HTTPStatusError(response=response):
            return _answer_says_it_may_exist(response)
        case httpx.TransportError() as transport_error:
            return not isinstance(transport_error, _CAUSES_THAT_CANNOT_HAVE_CREATED_ANYTHING)
        case _:
            return any(isinstance(link, openai.APITimeoutError) for link in chain)


def _resend_cannot_duplicate(error: openai.APIError) -> bool:
    if isinstance(error, openai.APIStatusError):
        return _provider_asks_for_a_retry(error.response)
    return _cannot_have_created(error)


def _seconds_before_resend(error: openai.APIError, max_retries: int, retries_left: int) -> float:
    return litellm.calculate_retry_after(
        remaining_retries=retries_left,
        max_retries=max_retries,
        response_headers=error.response.headers if isinstance(error, openai.APIStatusError) else None,
    )


def _headers_to_number(request: CreateFileRequest | CreateBatchRequest) -> Mapping[str, str] | None:
    match request.get("extra_headers"):
        case None:
            return {}
        case dict() as sent_headers if not any(name.lower() == _RETRY_COUNT_HEADER for name in sent_headers):
            return sent_headers
        case _:
            return None


def _numbered(request: _CreateRequestT, retries_taken: int) -> _CreateRequestT:
    sent_headers: Final = _headers_to_number(request)
    if sent_headers is None:
        return request
    numbered: Final = request.copy()
    numbered["extra_headers"] = {_RETRY_COUNT_HEADER: str(retries_taken), **sent_headers}
    return numbered


def send_create_without_duplicates(
    client: OpenAI, request: _CreateRequestT, create: Callable[[OpenAI, _CreateRequestT], _CreatedT]
) -> _CreatedT:
    single_try_client: Final = client.with_options(max_retries=0)
    for retries_taken in range(client.max_retries):
        try:
            return create(single_try_client, _numbered(request, retries_taken))
        except openai.APIError as error:
            if not _resend_cannot_duplicate(error):
                raise
            time.sleep(_seconds_before_resend(error, client.max_retries, client.max_retries - retries_taken))
    return create(single_try_client, _numbered(request, client.max_retries))


async def asend_create_without_duplicates(
    client: AsyncOpenAI,
    request: _CreateRequestT,
    create: Callable[[AsyncOpenAI, _CreateRequestT], Awaitable[_CreatedT]],
) -> _CreatedT:
    single_try_client: Final = client.with_options(max_retries=0)
    for retries_taken in range(client.max_retries):
        try:
            return await create(single_try_client, _numbered(request, retries_taken))
        except openai.APIError as error:
            if not _resend_cannot_duplicate(error):
                raise
            await asyncio.sleep(_seconds_before_resend(error, client.max_retries, client.max_retries - retries_taken))
    return await create(single_try_client, _numbered(request, client.max_retries))


class _ModelDumpable(Protocol):
    def model_dump(self) -> dict[str, object]: ...  # mutable-ok: pydantic model_dump returns a dict


def model_dump_provider_response(response: _ModelDumpable) -> dict[str, object]:  # mutable-ok: callers need a dict
    if isinstance(response, BaseModel):
        return response.model_dump(exclude_unset=True)
    return response.model_dump()


_OPENAI_USES_HTTPX2: Final = any(cls.__module__ == "httpx2" for cls in openai.DefaultHttpxClient.__mro__)


def openai_default_sync_http_client(
    client: httpx.Client | DefaultHttpxClient | None = None,
) -> httpx.Client | DefaultHttpxClient | None:
    if _OPENAI_USES_HTTPX2:
        return client or OpenAIHTTPClient()
    return client if client is not None and not isinstance(client, httpx.Client) else None


def openai_default_async_http_client(
    client: httpx.AsyncClient | DefaultAsyncHttpxClient | None = None,
) -> httpx.AsyncClient | DefaultAsyncHttpxClient | None:
    if _OPENAI_USES_HTTPX2:
        return client or OpenAIAsyncHTTPClient()
    return client if client is not None and not isinstance(client, httpx.AsyncClient) else None


_OPENAI_HTTPX_DEFAULT_TIMEOUT: Final = CompletionTimeout.normalize(openai.DEFAULT_TIMEOUT)
_OPENAI_HTTPX_CONNECTION_LIMITS: Final = httpx.Limits(
    max_connections=openai.DEFAULT_CONNECTION_LIMITS.max_connections,
    max_keepalive_connections=openai.DEFAULT_CONNECTION_LIMITS.max_keepalive_connections,
    keepalive_expiry=openai.DEFAULT_CONNECTION_LIMITS.keepalive_expiry,
)


class _ElapsedPreservingSyncStream(httpx.SyncByteStream):
    __slots__ = ("_inner", "_response")

    def __init__(self, inner: httpx.SyncByteStream, response: httpx.Response) -> None:
        self._inner = inner
        self._response = response

    def __iter__(self) -> Iterator[bytes]:
        return iter(self._inner)

    def close(self) -> None:
        self._inner.close()
        elapsed: Final = getattr(self._inner, "elapsed", None)
        if elapsed is not None:
            self._response.elapsed = elapsed


class _ElapsedPreservingAsyncStream(httpx.AsyncByteStream):
    __slots__ = ("_inner", "_response")

    def __init__(self, inner: httpx.AsyncByteStream, response: httpx.Response) -> None:
        self._inner = inner
        self._response = response

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._inner:
            yield chunk

    async def aclose(self) -> None:
        await self._inner.aclose()
        elapsed: Final = getattr(self._inner, "elapsed", None)
        if elapsed is not None:
            self._response.elapsed = elapsed


class _ElapsedPreservingClient(httpx.Client):
    def _send_single_request(self, request: httpx.Request) -> httpx.Response:  # pyright: ignore[reportPrivateUsage]  # preserve elapsed before openai copies the response
        response: Final = super()._send_single_request(request)
        stream: Final = response.stream
        if isinstance(stream, httpx.SyncByteStream):
            response.stream = _ElapsedPreservingSyncStream(stream, response)
        return response


class _ElapsedPreservingAsyncClient(httpx.AsyncClient):
    async def _send_single_request(self, request: httpx.Request) -> httpx.Response:  # pyright: ignore[reportPrivateUsage]  # preserve elapsed before openai copies the response
        response: Final = await super()._send_single_request(request)
        stream: Final = response.stream
        if isinstance(stream, httpx.AsyncByteStream):
            response.stream = _ElapsedPreservingAsyncStream(stream, response)
        return response


class OpenAIHTTPClient(_ElapsedPreservingClient):
    def __init__(self) -> None:
        super().__init__(
            timeout=_OPENAI_HTTPX_DEFAULT_TIMEOUT,
            limits=_OPENAI_HTTPX_CONNECTION_LIMITS,
            follow_redirects=True,
            headers=ACCEPT_ENCODING_HEADER,
            event_hooks=first_output_deadline_hooks(),
        )

    def __del__(self) -> None:
        with suppress(Exception):
            if not self.is_closed:
                self.close()


class OpenAIAsyncHTTPClient(_ElapsedPreservingAsyncClient):
    def __init__(self) -> None:
        super().__init__(
            timeout=_OPENAI_HTTPX_DEFAULT_TIMEOUT,
            limits=_OPENAI_HTTPX_CONNECTION_LIMITS,
            follow_redirects=True,
            headers=ACCEPT_ENCODING_HEADER,
        )

    def __del__(self) -> None:
        with suppress(Exception):
            if not self.is_closed:
                asyncio.get_running_loop().create_task(self.aclose())


def is_openai_backed_api_base(api_base: str) -> bool:
    hostname: Final = urlsplit(api_base).hostname
    return hostname is not None and (hostname == _OPENAI_API_HOST or hostname.endswith(f".{_OPENAI_API_HOST}"))


_OPENAI_AGENTS_API_RESOURCES: Final = frozenset({"agents", "vaults"})


def openai_api_resource(path: str) -> str | None:
    segments: Final = tuple(segment for segment in path.split("/") if segment)
    resource_segments: Final = segments[1:] if segments[:1] == ("v1",) else segments
    return next(iter(resource_segments), None)


def is_openai_agents_api_path(path: str) -> bool:
    return openai_api_resource(path) in _OPENAI_AGENTS_API_RESOURCES


class OpenAIError(BaseLLMException):
    def __init__(
        self,
        status_code: int,
        message: str,
        request: httpx.Request | None = None,
        response: httpx.Response | None = None,
        headers: dict | httpx.Headers | None = None,
        body: object = None,
    ):
        self.status_code = status_code
        self.message = message
        self.headers = headers
        if request:
            self.request = request
        else:
            self.request = httpx.Request(method="POST", url="https://api.openai.com/v1")
        if response:
            self.response = response
        else:
            self.response = httpx.Response(status_code=status_code, request=self.request)
        super().__init__(
            status_code=status_code,
            message=self.message,
            headers=self.headers,
            request=self.request,
            response=self.response,
            body=None if (body_object := as_str_mapping(body)) is None else dict(body_object),
        )


class RelayOnlyBodyOpenAIError(OpenAIError, RelayOnlyBodyLLMException):
    pass


class OpenAIRejectedResendError(OpenAIError):
    """The provider answered 422 again after the drop_params resend, so the request itself is invalid."""


def openai_error_message(error: Exception) -> str:
    message: Final = str(getattr(error, "message", error))
    body: Final = getattr(error, "body", None)
    if isinstance(error, openai.APIStatusError) and body is not None and not isinstance(body, Mapping):
        text: Final = (body if isinstance(body, str) else json.dumps(body)).strip()
        if text and text not in message:
            return f"{message} - {text}"
    return message


def upstream_error_response(error: Exception) -> httpx.Response | None:
    if not isinstance(error, (openai.APIStatusError, httpx.HTTPStatusError)):
        return None
    return error_response_without_credentials(
        error.response.status_code, error.response, "https://docs.litellm.ai/docs"
    )


def upstream_error_body(error: Exception) -> Mapping[str, object] | None:
    return as_str_mapping(error.body) if isinstance(error, openai.APIError) else None


_DECODED_JSON: Final = TypeAdapter(object)


####### Error Handling Utils for OpenAI API #######################
###################################################################
def drop_params_from_unprocessable_entity_error(
    e: openai.UnprocessableEntityError | httpx.HTTPStatusError,
    data: Mapping[str, object],
    *,
    model: str | None,
    drop_params_gated: bool,
) -> dict[str, object]:
    """Return a copy of ``data`` without the params a 422 response names as invalid."""
    invalid_params: Final[list[object]] = []  # mutable-ok: collected from error response details
    if isinstance(e, httpx.HTTPStatusError):
        error_json: Final = decoded_json_object(_DECODED_JSON.validate_python(e.response.json()))
        error_message: Final = error_json.get("error", {})
        error_body = error_message
    else:
        error_body = e.body
    error_mapping: Final = as_str_mapping(error_body)
    if isinstance(error_mapping, dict) and error_mapping.get("message"):
        message = error_mapping.get("message", {})
        if isinstance(message, str):
            try:
                message = _DECODED_JSON.validate_python(json.loads(message))
            except json.JSONDecodeError:
                message = {"detail": message}
        detail: Final = decoded_json_object(message).get("detail")

        if isinstance(detail, list) and len(detail) > 0 and isinstance(detail[0], dict):
            for error_dict in detail:
                if (
                    error_dict.get("loc")
                    and isinstance(error_dict.get("loc"), list)
                    and len(error_dict.get("loc")) == 2
                ):
                    invalid_params.append(error_dict["loc"][1])

    dropped_params: Final = [param for param in invalid_params if isinstance(param, str) and param in data]
    new_data: Final = {k: v for k, v in data.items() if k not in invalid_params}
    warn_dropped_reasoning_params(
        dropped_params,
        data,
        model,
        "the provider answered 422 naming it an invalid param.",
        drop_params_gated=drop_params_gated,
    )
    dropped_non_reasoning: Final = [param for param in dropped_params if param not in REASONING_PARAMS]
    if dropped_non_reasoning:
        verbose_logger.warning(
            "Dropping %s for model=%r%s because the provider answered 422 naming them invalid params.",
            ", ".join(dropped_non_reasoning),
            model,
            " (drop_params=True)" if drop_params_gated else "",
        )

    return new_data


_OUTPUT_TOKEN_LIMIT_ERROR_MARKER: Final[str] = (
    "could not finish the message because max_tokens or model output limit was reached"
)


def is_output_token_limit_error(e: openai.BadRequestError) -> bool:
    """
    True when OpenAI/Azure rejected a chat request because the output budget could not fit a single visible token.

    GPT-5.x turns that case into a 400 while returning a length-truncated 200 for marginally larger budgets, so the
    match has to stay pinned to the full provider sentence to avoid swallowing genuine bad requests.
    """
    return _OUTPUT_TOKEN_LIMIT_ERROR_MARKER in e.message.lower()


def _output_token_limit_completion(model: str, prompt_tokens: int) -> ChatCompletion:
    return ChatCompletion(
        id=f"chatcmpl-{uuid.uuid4()}",
        choices=(
            Choice(
                index=0,
                finish_reason="length",
                message=ChatCompletionMessage(role="assistant", content=""),
            ),
        ),
        created=int(time.time()),
        model=model,
        object="chat.completion",
        usage=CompletionUsage(completion_tokens=0, prompt_tokens=prompt_tokens, total_tokens=prompt_tokens),
    )


def _output_token_limit_chunk(model: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id=f"chatcmpl-{uuid.uuid4()}",
        choices=(
            ChunkChoice(
                index=0,
                finish_reason="length",
                delta=ChoiceDelta(role="assistant", content=""),
            ),
        ),
        created=int(time.time()),
        model=model,
        object="chat.completion.chunk",
    )


def _iter_once(chunk: ChatCompletionChunk) -> Iterator[ChatCompletionChunk]:
    yield chunk


async def _aiter_once(chunk: ChatCompletionChunk) -> AsyncIterator[ChatCompletionChunk]:
    yield chunk


def build_output_token_limit_response(
    e: openai.BadRequestError, data: Mapping[str, object], is_async: bool, base_model: str | None
) -> tuple[httpx.Headers, ChatCompletion | Iterator[ChatCompletionChunk] | AsyncIterator[ChatCompletionChunk]]:
    """Synthesize the length-truncated response the provider itself returns for slightly larger output budgets.

    The provider billed the prompt it processed but sends no usage object with the 400, so the prompt is estimated
    the way every other usage-less path estimates it: reporting zero would spend input tokens against no budget.
    """
    model: Final[str] = str(data.get("model", ""))
    messages: Final = data.get("messages")
    prompt_tokens: Final = (
        token_counter(model=usage_tokenizer_model(model, base_model), messages=messages)
        if isinstance(messages, list)
        else 0
    )
    if not data.get("stream"):
        return e.response.headers, _output_token_limit_completion(model, prompt_tokens)
    chunk: Final = _output_token_limit_chunk(model)
    return e.response.headers, (_aiter_once(chunk) if is_async else _iter_once(chunk))


def _is_loop_bound(client_initialization_params: Mapping[str, object]) -> bool:
    return client_initialization_params.get("is_async") is not False


class BaseOpenAILLM:
    """
    Base class for OpenAI LLMs for getting their httpx clients and SSL verification settings
    """

    @staticmethod
    def get_cached_openai_client(
        client_initialization_params: dict[str, object], client_type: Literal["openai", "azure"]
    ) -> OpenAI | AsyncOpenAI | AzureOpenAI | AsyncAzureOpenAI | None:
        """Retrieves the OpenAI client from the in-memory cache based on the client initialization parameters"""
        _cache_key: Final = BaseOpenAILLM.get_openai_client_cache_key(
            client_initialization_params=client_initialization_params,
            client_type=client_type,
        )
        _cached_client: Final = litellm.in_memory_llm_clients_cache.get_cache(
            _cache_key, loop_bound=_is_loop_bound(client_initialization_params)
        )
        return _cached_client

    @staticmethod
    def owns_wrapped_http_client(
        http_client: httpx.Client | httpx.AsyncClient | DefaultHttpxClient | DefaultAsyncHttpxClient | None,
    ) -> bool:
        """Whether litellm may close an SDK client built around ``http_client``.

        ``_get_async_http_client`` / ``_get_sync_http_client`` hand back
        ``litellm.aclient_session`` / ``litellm.client_session`` when the caller
        configured one. The SDK's ``close()`` closes whatever http client it was
        given, so an SDK client wrapping one of those shared sessions must never be
        closed on eviction; the caller goes on using the session. ``None`` means the
        SDK built its own http client, which litellm does own.
        """
        if http_client is None:
            return True
        return http_client is not litellm.aclient_session and http_client is not litellm.client_session

    @staticmethod
    def set_cached_openai_client(
        openai_client: OpenAI | AsyncOpenAI | AzureOpenAI | AsyncAzureOpenAI,
        client_type: Literal["openai", "azure"],
        client_initialization_params: dict[str, object],
        litellm_owned_client: bool = False,
    ):
        """Stores the OpenAI client in the in-memory cache for _DEFAULT_TTL_FOR_HTTPX_CLIENTS SECONDS

        ``litellm_owned_client`` says litellm built this client, so the cache may close it once it
        is evicted. A client the caller supplied stays open, since litellm does not own it.
        """
        _cache_key: Final = BaseOpenAILLM.get_openai_client_cache_key(
            client_initialization_params=client_initialization_params,
            client_type=client_type,
        )
        litellm.in_memory_llm_clients_cache.set_cache(
            key=_cache_key,
            value=openai_client,
            ttl=_DEFAULT_TTL_FOR_HTTPX_CLIENTS,
            litellm_owned_client=litellm_owned_client,
            loop_bound=_is_loop_bound(client_initialization_params),
        )

    @staticmethod
    def get_openai_client_cache_key(client_initialization_params: dict, client_type: Literal["openai", "azure"]) -> str:
        """Creates a cache key for the OpenAI client based on the client initialization parameters"""
        hashed_api_key = None
        if client_initialization_params.get("api_key") is not None:
            hash_object: Final = hashlib.sha256(client_initialization_params.get("api_key", "").encode())
            # Hexadecimal representation of the hash
            hashed_api_key = hash_object.hexdigest()

        # Create a more readable cache key using a list of key-value pairs
        key_parts: Final = [
            f"hashed_api_key={hashed_api_key}",
            f"is_async={client_initialization_params.get('is_async')}",
        ]

        LITELLM_CLIENT_SPECIFIC_PARAMS: Final = (
            "timeout",
            "max_retries",
            "organization",
            "api_base",
            "keepalive_timeout",
            "workload_identity_config",
        )
        openai_client_fields: Final = (
            BaseOpenAILLM.get_openai_client_initialization_param_fields(client_type=client_type)
            + LITELLM_CLIENT_SPECIFIC_PARAMS
        )

        for param in openai_client_fields:
            key_parts.append(f"{param}={client_initialization_params.get(param)}")

        _cache_key: Final = ",".join(key_parts)
        return _cache_key

    @staticmethod
    def get_openai_client_initialization_param_fields(
        client_type: Literal["openai", "azure"],
    ) -> tuple[str, ...]:
        """Returns a tuple of fields that are used to initialize the OpenAI client"""
        if client_type == "openai":
            return _OPENAI_INIT_PARAMS
        else:
            return _AZURE_OPENAI_INIT_PARAMS

    @staticmethod
    def _get_async_http_client(
        shared_session: Optional["ClientSession"] = None,
        keepalive_timeout: float | None = None,
    ) -> httpx.AsyncClient | DefaultAsyncHttpxClient | None:
        if not _OPENAI_USES_HTTPX2:
            session: Final = litellm.aclient_session
            return session if session is not None and not isinstance(session, httpx.AsyncClient) else None
        if litellm.aclient_session is not None:
            return litellm.aclient_session

        if getattr(litellm, "network_mock", False):
            from litellm.llms.custom_httpx.mock_transport import MockOpenAITransport

            return _ElapsedPreservingAsyncClient(transport=MockOpenAITransport())

        # Get unified SSL configuration
        ssl_config: Final = get_ssl_configuration()
        use_http2: Final = http2_enabled()
        replaces_aiohttp: Final = use_http2 and AsyncHTTPHandler.should_use_aiohttp_transport()
        normalized_keepalive: Final = normalize_keepalive_timeout(keepalive_timeout)
        limits: Final = build_httpx_limits(replaces_aiohttp=replaces_aiohttp, keepalive_timeout=normalized_keepalive)
        transport: Final = AsyncHTTPHandler.create_async_transport(
            ssl_context=(ssl_config if isinstance(ssl_config, ssl.SSLContext) else None),
            ssl_verify=ssl_config if isinstance(ssl_config, bool) else None,
            shared_session=shared_session,
            http2=use_http2,
            limits=limits,
            keepalive_timeout=normalized_keepalive,
        )

        return _ElapsedPreservingAsyncClient(
            verify=ssl_config,
            transport=transport,
            mounts=AsyncHTTPHandler.create_httpx_proxy_mounts(
                transport, verify=ssl_config, cert=None, http2=use_http2, limits=limits
            ),
            limits=limits,
            follow_redirects=True,
            http2=use_http2,
            headers=ACCEPT_ENCODING_HEADER,
        )

    @classmethod
    def get_async_http_client(
        cls,
        shared_session: Optional["ClientSession"] = None,
        keepalive_timeout: float | None = None,
    ) -> httpx.AsyncClient | None:
        return cls._get_async_http_client(shared_session, keepalive_timeout)

    @staticmethod
    def _get_sync_http_client() -> httpx.Client | DefaultHttpxClient | None:
        if not _OPENAI_USES_HTTPX2:
            session: Final = litellm.client_session
            return session if session is not None and not isinstance(session, httpx.Client) else None
        if litellm.client_session is not None:
            return litellm.client_session

        if getattr(litellm, "network_mock", False):
            from litellm.llms.custom_httpx.mock_transport import MockOpenAITransport

            return _ElapsedPreservingClient(transport=MockOpenAITransport())

        # Get unified SSL configuration
        ssl_config: Final = get_ssl_configuration()
        use_http2: Final = http2_enabled()
        if use_http2:
            drain_http2_connections_on_graceful_goaway()

        return _ElapsedPreservingClient(
            verify=ssl_config,
            follow_redirects=True,
            http2=use_http2,
            headers=ACCEPT_ENCODING_HEADER,
            event_hooks=first_output_deadline_hooks(),
        )

    @classmethod
    def get_sync_http_client(cls) -> httpx.Client | None:
        return cls._get_sync_http_client()


class OpenAICredentials(NamedTuple):
    api_base: str
    api_key: str | None
    organization: str | None


OPENAI_API_BASE_SECRET_NAMES: Final = ("OPENAI_BASE_URL", "OPENAI_API_BASE")
_SECRET_MANAGER_REFRESH_SECONDS: Final = 10


@dataclass(frozen=True, slots=True, eq=False)
class _SecretSource:
    manager: object
    env_values: tuple[str | None, ...]

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _SecretSource) and other.manager is self.manager and other.env_values == self.env_values
        )

    def __hash__(self) -> int:
        return hash((id(self.manager), self.env_values))


@dataclass(frozen=True, slots=True)
class _StoredOpenAIApiBase:
    source: _SecretSource
    value: str | None
    read_at: float


def _event_loop_running() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _openai_api_base_from_env() -> str | None:
    return next((value for value in map(os.environ.get, OPENAI_API_BASE_SECRET_NAMES) if value), None)


def _start_daemon_thread(target: Callable[[], None]) -> None:
    threading.Thread(target=target, name="openai-api-base-secret-refresh", daemon=True).start()


class SecretManagerOpenAIApiBase:
    """
    The OPENAI_BASE_URL, else OPENAI_API_BASE, a secret manager answers. Several host checks run per request and a
    manager read can block, so the event loop never waits on one: a value older than ten seconds is still served
    while a background thread reads it again, and before the first answer, or after the manager or either
    environment variable changes, the checks get what the environment says until the background read lands.
    """

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        start_refresh: Callable[[Callable[[], None]], None] = _start_daemon_thread,
        event_loop_running: Callable[[], bool] = _event_loop_running,
    ) -> None:
        self._clock: Final = clock
        self._start_refresh: Final = start_refresh
        self._event_loop_running: Final = event_loop_running
        self._refreshing: Final = threading.Lock()
        self._stored: _StoredOpenAIApiBase | None = None

    def read(self) -> str | None:
        source: Final = _SecretSource(
            litellm.secret_manager_client, tuple(map(os.environ.get, OPENAI_API_BASE_SECRET_NAMES))
        )
        stored: Final = self._stored
        if (stored is None or stored.source != source) and not self._event_loop_running():
            return self._store(source)
        if stored is None or stored.source != source:
            self._refresh_in_background(source)
            return _openai_api_base_from_env()
        if self._clock() - stored.read_at >= _SECRET_MANAGER_REFRESH_SECONDS:
            self._refresh_in_background(source)
        return stored.value

    def refresh_in_background(self) -> None:
        self._refresh_in_background(
            _SecretSource(litellm.secret_manager_client, tuple(map(os.environ.get, OPENAI_API_BASE_SECRET_NAMES)))
        )

    def _store(self, source: _SecretSource) -> str | None:
        value: Final = _first_openai_api_base_secret()
        self._stored = _StoredOpenAIApiBase(source, value, self._clock())
        return value

    def _refresh_in_background(self, source: _SecretSource) -> None:
        if not self._refreshing.acquire(blocking=False):
            return

        def refresh() -> None:
            try:
                self._store(source)
            finally:
                self._refreshing.release()

        self._start_refresh(refresh)


_SECRET_MANAGER_OPENAI_API_BASE: Final = SecretManagerOpenAIApiBase()


def openai_api_base_from_secrets() -> str | None:
    """The OPENAI_BASE_URL, else OPENAI_API_BASE, that requests read, through the secret manager when it is asked."""
    if not any(map(secret_manager_would_be_consulted, OPENAI_API_BASE_SECRET_NAMES)):
        return _first_openai_api_base_secret()
    return _SECRET_MANAGER_OPENAI_API_BASE.read()


def start_reading_openai_api_base_from_secrets(
    deployments: Iterable[object], stored_base: SecretManagerOpenAIApiBase = _SECRET_MANAGER_OPENAI_API_BASE
) -> None:
    """Start the secret-manager read of OPENAI_BASE_URL in the background when a deployment will read it, so its
    first request finds it stored and a proxy with no such deployment asks the manager nothing at startup."""
    if not any(map(secret_manager_would_be_consulted, OPENAI_API_BASE_SECRET_NAMES)):
        return
    if any(map(_reads_openai_api_base_from_secrets, deployments)):
        stored_base.refresh_in_background()


def _reads_openai_api_base_from_secrets(deployment: object) -> bool:
    params: Final = as_str_mapping((as_str_mapping(deployment) or {}).get("litellm_params")) or {}
    model: Final = params.get("model")
    has_own_base: Final = bool(params.get("api_base") or params.get("base_url") or litellm.api_base)
    if has_own_base or not isinstance(model, str):
        return False
    provider_hint: Final = params.get("custom_llm_provider")
    if isinstance(provider_hint, str) and provider_hint:
        return provider_hint == "openai"
    prefix, separator, _ = model.partition("/")
    if separator:
        return prefix == "openai"
    return model in litellm.open_ai_chat_completion_models or model in litellm.open_ai_embedding_models


def _first_openai_api_base_secret() -> str | None:
    return next((value for value in map(get_secret_str, OPENAI_API_BASE_SECRET_NAMES) if value), None)


def resolve_openai_compatible_api_base(api_base: str | None) -> str:
    return (
        api_base
        or litellm.api_base
        or os.getenv("OPENAI_BASE_URL")
        or os.getenv("OPENAI_API_BASE")
        or "https://api.openai.com/v1"
    )


def resolve_openai_compatible_api_key(
    api_key: str | None,
    custom_llm_provider: str | None,
    api_base: str | None = None,
    read_openai_key: Callable[[str], str | None] = os.getenv,
) -> str | None:
    own_api_key: Final = api_key or litellm.api_key
    if custom_llm_provider == "hosted_vllm" and (api_base or litellm.api_base):
        return own_api_key or get_secret_str("HOSTED_VLLM_API_KEY") or "fake-api-key"
    if accepts_openai_key(custom_llm_provider) or custom_llm_provider == "hosted_vllm":
        return own_api_key or litellm.openai_key or read_openai_key("OPENAI_API_KEY")
    return own_api_key


def get_openai_credentials(
    api_base: str | None = None,
    api_key: str | None = None,
    organization: str | None = None,
    custom_llm_provider: str | None = None,
) -> OpenAICredentials:
    """Resolve OpenAI credentials from params, litellm globals, and env vars."""
    resolved_api_base: Final = resolve_openai_compatible_api_base(api_base)
    resolved_organization = organization or litellm.organization or os.getenv("OPENAI_ORGANIZATION", None) or None
    resolved_api_key: Final = resolve_openai_compatible_api_key(api_key, custom_llm_provider, api_base)
    return OpenAICredentials(
        api_base=resolved_api_base,
        api_key=resolved_api_key,
        organization=resolved_organization,
    )


def rejected_resend_error(error: openai.UnprocessableEntityError) -> OpenAIRejectedResendError:
    return OpenAIRejectedResendError(
        status_code=error.status_code,
        message=error.message,
        response=upstream_error_response(error),
        headers=error.response.headers,
        body=error.body,
    )
