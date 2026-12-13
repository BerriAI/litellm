import codecs
import ssl
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, Protocol, cast, runtime_checkable

import aiohttp
import httpx
from aiohttp import ClientSession, FormData

import litellm
import litellm.litellm_core_utils
import litellm.types
import litellm.types.utils
from litellm.litellm_core_utils.core_helpers import attribute_or_none, dict_from_pairs
from litellm.litellm_core_utils.recovered_provider_errors import (
    build_recovered_provider_error_from_exception,
    copy_request_for_retry,
    log_recovered_provider_error_retry,
    record_recovered_provider_errors_safely,
    snapshot_original_request_before_retry,
)
from litellm.llms.base_llm.chat.transformation import BaseConfig
from litellm.llms.base_llm.image_variations.transformation import (
    BaseImageVariationConfig,
)
from litellm.llms.custom_httpx.aiohttp_pool_diagnostics import build_pool_wait_trace_config
from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_httpx_client,
    get_ssl_configuration,
)
from litellm.llms.custom_httpx.sse_lines import aiter_sse_lines, iter_sse_lines
from litellm.llms.custom_httpx.upstream_proxy import current_upstream_proxy
from litellm.types.llms.openai import AllMessageValues, FileTypes
from litellm.types.utils import (
    HttpHandlerRequestFields,
    ImageResponse,
    LlmProviders,
    StandardLoggingRecoveredProviderError,
)
from litellm.utils import CustomStreamWrapper, ModelResponse, ProviderConfigManager

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

DEFAULT_TIMEOUT: Final = 600


async def _aiter_text_then_close(response: aiohttp.ClientResponse) -> AsyncIterator[str]:
    decoder: Final = codecs.getincrementaldecoder("utf-8")(errors="replace")
    try:
        async for chunk in response.content.iter_any():
            yield decoder.decode(chunk)
        yield decoder.decode(b"", final=True)
    finally:
        response.close()


@runtime_checkable
class _AsyncChunks(Protocol):
    def __aiter__(self) -> AsyncIterator[object]: ...


class _ChunksThatCloseTheirResponse:
    def __init__(self, chunks: _AsyncChunks, response: aiohttp.ClientResponse) -> None:
        self._chunks: Final = chunks.__aiter__()
        self._response: Final = response

    def __aiter__(self) -> "_ChunksThatCloseTheirResponse":
        return self

    async def __anext__(self) -> object:
        return await self._chunks.__anext__()

    async def aclose(self) -> None:
        self._response.close()


class BaseLLMAIOHTTPHandler:
    def __init__(
        self,
        client_session: aiohttp.ClientSession | None = None,
        transport: LiteLLMAiohttpTransport | None = None,
        connector: aiohttp.BaseConnector | None = None,
    ):
        self.client_session = client_session
        self._owns_session = client_session is None  # Track if we own the session for cleanup

        self.transport = transport
        self._owns_transport = transport is None  # Track if we own the transport for cleanup

        self.connector = connector
        self._owns_connector = connector is None  # Track if we own the connector for cleanup

    def _get_or_create_transport(self) -> LiteLLMAiohttpTransport | None:
        """Get existing transport or create a new one if needed."""
        if self.transport:
            return self.transport

        # Create a transport using AsyncHTTPHandler's logic
        try:
            ssl_config: Final = get_ssl_configuration()
            self.transport = AsyncHTTPHandler.create_aiohttp_transport(
                ssl_verify=ssl_config if isinstance(ssl_config, bool) else None,
                ssl_context=ssl_config if isinstance(ssl_config, ssl.SSLContext) else None,
            )
            self._owns_transport = True
            return self.transport
        except Exception:
            # If transport creation fails, return None (will use direct session)
            return None

    def _get_connector(self) -> aiohttp.BaseConnector | None:
        """Get or create a connector for the client session."""
        if self.connector:
            return self.connector
        elif self.transport and hasattr(self.transport, "client"):
            # Extract connector from transport if available
            client: Final = self.transport.client
            if callable(client):
                # If client is a factory, we can't extract connector directly
                return None
            elif hasattr(client, "connector"):
                return client.connector
        return None

    def _create_client_session_with_transport(self) -> ClientSession:
        """Create a new client session using transport or connector configuration."""
        if self.transport is None:
            connector: Final = self._get_connector()
            if connector:
                return aiohttp.ClientSession(connector=connector, trace_configs=[build_pool_wait_trace_config()])

        transport: Final = self.transport or self._get_or_create_transport()
        if transport is not None and hasattr(transport, "_get_valid_client_session"):
            try:
                return transport.get_valid_client_session()
            except RuntimeError:
                pass

        return aiohttp.ClientSession(trace_configs=[build_pool_wait_trace_config()])

    def _get_async_client_session(self, dynamic_client_session: ClientSession | None = None) -> ClientSession:
        if dynamic_client_session:
            return dynamic_client_session
        elif self.client_session:
            return self.client_session
        else:
            # Create client session using transport/connector if available
            self.client_session = self._create_client_session_with_transport()
            self._owns_session = True  # We created this session, so we own it
            return self.client_session

    async def close(self):
        """Close the aiohttp client session and transport if we own them."""
        # Close client session if we own it
        if self.client_session and not self.client_session.closed and self._owns_session:
            await self.client_session.close()

        # Close transport if we own it
        if self.transport and self._owns_transport and hasattr(self.transport, "aclose"):
            try:
                await self.transport.aclose()
            except Exception:
                # Ignore errors during transport cleanup
                pass

    def __del__(self):
        """
        Cleanup: close aiohttp session on instance destruction.

        Provides defense-in-depth for issue #12443 - ensures cleanup happens
        even if atexit handler doesn't run (abnormal termination).
        """
        if self.client_session is not None and not self.client_session.closed and self._owns_session:
            try:
                import asyncio

                try:
                    loop = asyncio.get_event_loop()
                    if loop.is_running():
                        # Event loop is running - schedule cleanup task
                        asyncio.create_task(self.close())
                    else:
                        # Event loop exists but not running - run cleanup
                        loop.run_until_complete(self.close())
                except RuntimeError:
                    # No event loop available - create one for cleanup
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    try:
                        loop.run_until_complete(self.close())
                    finally:
                        loop.close()
            except Exception:
                # Silently ignore errors during __del__ to avoid issues
                pass

    async def _make_common_async_call(
        self,
        async_client_session: ClientSession | None,
        provider_config: BaseConfig,
        api_base: str,
        headers: Mapping[str, str],
        data: dict[str, object] | None,
        timeout: float | httpx.Timeout,
        litellm_params: Mapping[str, object],
        form_data: FormData | None = None,
        stream: bool = False,
    ) -> aiohttp.ClientResponse:
        """Common implementation across stream + non-stream calls. Meant to ensure consistent error-handling."""
        max_retry_on_unprocessable_entity_error: Final = provider_config.max_retry_on_unprocessable_entity_error

        response: aiohttp.ClientResponse | None = None
        async_client_session = self._get_async_client_session(dynamic_client_session=async_client_session)

        for i in range(max(max_retry_on_unprocessable_entity_error, 1)):
            try:
                response = await async_client_session.post(
                    url=api_base,
                    headers=headers,
                    json=data,
                    data=form_data,
                    proxy=current_upstream_proxy(),
                )
                if not response.ok:
                    response.raise_for_status()
            except aiohttp.ClientResponseError as e:
                setattr(e, "text", e.message)
                raise self._handle_error(e=e, provider_config=provider_config)
            except Exception as e:
                raise self._handle_error(e=e, provider_config=provider_config)
            break

        if response is None:
            raise provider_config.get_error_class(
                error_message="No response from the API",
                status_code=422,
                headers={},
            )

        return response

    def _make_common_sync_call(
        self,
        sync_httpx_client: HTTPHandler,
        provider_config: BaseConfig,
        api_base: str,
        headers: dict[str, object],  # mutable-ok: dict-typed callees take it
        data: dict[str, object],
        timeout: float | httpx.Timeout | None,
        litellm_params: dict,
        stream: bool = False,
        files: dict | None = None,
        content: str | bytes | Iterable[bytes] | AsyncIterable[bytes] | None = None,
        params: dict[str, object] | None = None,  # mutable-ok: dict-typed callees take it
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> httpx.Response:
        max_retry_on_unprocessable_entity_error: Final = provider_config.max_retry_on_unprocessable_entity_error
        max_attempts: Final = max(max_retry_on_unprocessable_entity_error, 1)

        response: httpx.Response | None = None
        request_data = data  # rebind-ok: retry transforms a copy of the request payload
        recovered_records: tuple[StandardLoggingRecoveredProviderError, ...] = ()  # rebind-ok: per-attempt records

        for i in range(max_attempts):
            try:
                response = sync_httpx_client.post(
                    url=api_base,
                    headers=headers,
                    data=request_data,  # do not json dump the data here. let the individual endpoint handle this.
                    timeout=timeout,
                    stream=stream,
                    files=files,
                    content=content if content is not None else None,
                    params=params,
                )
            except httpx.HTTPStatusError as e:
                hit_max_retry = i + 1 == max_retry_on_unprocessable_entity_error
                should_retry = provider_config.should_retry_llm_api_inside_llm_translation_on_http_error(
                    e=e, litellm_params=litellm_params
                )
                if should_retry and not hit_max_retry:
                    failed_attempt = len(recovered_records) + 1
                    if failed_attempt == 1:
                        if logging_obj is not None:
                            snapshot_original_request_before_retry(logging_obj, request_data)
                        request_data = copy_request_for_retry(request_data)
                    trigger = provider_config.get_http_error_retry_trigger(e=e)
                    record = build_recovered_provider_error_from_exception(
                        error=e,
                        attempt=failed_attempt,
                        trigger=trigger,
                    )
                    recovered_records = (*recovered_records, record)
                    model_val = request_data.get("model")
                    model_name = (
                        model_val
                        if isinstance(model_val, str)
                        else (logging_obj.model if logging_obj is not None else None)
                    )
                    log_recovered_provider_error_retry(
                        handler_name="HTTP chat handler",
                        status_code=record["status_code"],
                        trigger=trigger,
                        model=model_name,
                        next_attempt=failed_attempt + 1,
                        max_attempts=max_attempts,
                    )
                    request_data = provider_config.transform_request_on_unprocessable_entity_error(
                        e=e, request_data=request_data
                    )
                    if logging_obj is not None:
                        record_recovered_provider_errors_safely(
                            logging_obj, recovered_records, retried_request_body=request_data
                        )
                    continue
                else:
                    raise self._handle_error(e=e, provider_config=provider_config)
            except Exception as e:
                raise self._handle_error(e=e, provider_config=provider_config)
            break

        if response is None:
            raise provider_config.get_error_class(
                error_message="No response from the API",
                status_code=422,  # don't retry on this error
                headers={},
            )

        return response

    async def async_completion(
        self,
        custom_llm_provider: str,
        provider_config: BaseConfig,
        api_base: str,
        headers: Mapping[str, str],
        data: dict,
        timeout: float | httpx.Timeout,
        model: str,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        messages: list,
        optional_params: dict,
        litellm_params: dict,
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        client: ClientSession | None = None,
    ):
        _response: Final = await self._make_common_async_call(
            async_client_session=client,
            provider_config=provider_config,
            api_base=api_base,
            headers=headers,
            data=data,
            timeout=timeout,
            litellm_params=litellm_params,
            stream=False,
        )
        _transformed_response: Final = await provider_config.transform_response(
            model=model,
            raw_response=_response,
            model_response=model_response,
            logging_obj=logging_obj,
            api_key=api_key,
            request_data=data,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=encoding,
        )
        return _transformed_response

    async def async_streaming(
        self,
        custom_llm_provider: str,
        provider_config: BaseConfig,
        api_base: str,
        headers: Mapping[str, str],
        data: Mapping[str, object],
        timeout: float | httpx.Timeout,
        model: str,
        logging_obj: LiteLLMLoggingObj,
        messages: Sequence[object],
        litellm_params: Mapping[str, object],
        client: ClientSession | None = None,
    ) -> CustomStreamWrapper:
        response: Final = await self._make_common_async_call(
            async_client_session=client,
            provider_config=provider_config,
            api_base=api_base,
            headers=headers,
            data={**data},
            timeout=timeout,
            litellm_params=litellm_params,
            stream=True,
        )
        chunks: Final = provider_config.get_model_response_iterator(
            streaming_response=aiter_sse_lines(_aiter_text_then_close(response)), sync_stream=False
        )
        if not isinstance(chunks, _AsyncChunks):
            response.close()
            raise TypeError(f"{custom_llm_provider} returned a stream iterator that is not async")
        logging_obj.post_call(
            input=messages,
            api_key="",
            original_response="first stream response received",
            additional_args={"complete_input_dict": data},
        )
        return CustomStreamWrapper(
            completion_stream=_ChunksThatCloseTheirResponse(chunks, response),
            model=model,
            custom_llm_provider=custom_llm_provider,
            logging_obj=logging_obj,
        )

    def completion(
        self,
        model: str,
        messages: list[AllMessageValues],
        api_base: str,
        custom_llm_provider: str,
        model_response: ModelResponse,
        encoding: "Tokenizer | None",
        logging_obj: LiteLLMLoggingObj,
        optional_params: dict,
        timeout: float | httpx.Timeout,
        litellm_params: dict[str, object],
        acompletion: bool,
        stream: bool | None = False,
        fake_stream: bool = False,
        api_key: str | None = None,
        headers: dict | None = {},
        client: HTTPHandler | AsyncHTTPHandler | ClientSession | None = None,
    ):
        provider_config: Final = ProviderConfigManager.get_provider_chat_config(
            model=model, provider=litellm.LlmProviders(custom_llm_provider)
        )
        if provider_config is None:
            raise ValueError(f"Provider config not found for model: {model} and provider: {custom_llm_provider}")
        # get config from model, custom llm provider
        headers = provider_config.validate_environment(
            api_key=api_key,
            headers=headers or {},
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_base=api_base,
        )

        api_base = provider_config.get_complete_url(
            api_base=api_base,
            api_key=api_key,
            model=model,
            optional_params=optional_params,
            litellm_params=litellm_params,
            stream=stream,
        )

        data: Final[dict[str, object]] = provider_config.transform_request(  # mutable-ok: the callee's own dict
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=messages,
            api_key=api_key,
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": headers,
            },
        )

        if acompletion is True and stream is True:
            return self.async_streaming(
                custom_llm_provider=custom_llm_provider,
                provider_config=provider_config,
                api_base=api_base,
                headers=headers,
                data={**data, "stream": True},
                timeout=timeout,
                model=model,
                logging_obj=logging_obj,
                messages=messages,
                litellm_params=litellm_params,
                client=(client if client is not None and isinstance(client, ClientSession) else None),
            )

        if acompletion is True:
            return self.async_completion(
                custom_llm_provider=custom_llm_provider,
                provider_config=provider_config,
                api_base=api_base,
                headers=headers,
                data=data,
                timeout=timeout,
                model=model,
                model_response=model_response,
                logging_obj=logging_obj,
                api_key=api_key,
                messages=messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
                encoding=encoding,
                client=(client if client is not None and isinstance(client, ClientSession) else None),
            )

        if stream is True:
            if fake_stream is not True:
                data["stream"] = stream
            completion_stream, headers = self.make_sync_call(
                provider_config=provider_config,
                api_base=api_base,
                headers=headers,
                data=data,
                model=model,
                messages=messages,
                logging_obj=logging_obj,
                timeout=timeout,
                fake_stream=fake_stream,
                client=(client if client is not None and isinstance(client, HTTPHandler) else None),
                litellm_params=litellm_params,
            )
            return CustomStreamWrapper(
                completion_stream=completion_stream,
                model=model,
                custom_llm_provider=custom_llm_provider,
                logging_obj=logging_obj,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client()
        else:
            sync_httpx_client = client

        response: Final = self._make_common_sync_call(
            sync_httpx_client=sync_httpx_client,
            provider_config=provider_config,
            api_base=api_base,
            headers=headers,
            timeout=timeout,
            litellm_params=litellm_params,
            data=data,
            logging_obj=logging_obj,
        )
        return provider_config.transform_response(
            model=model,
            raw_response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            api_key=api_key,
            request_data=data,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=encoding,
        )

    def make_sync_call(
        self,
        provider_config: BaseConfig,
        api_base: str,
        headers: dict[str, object],
        data: dict[str, object],
        model: str,
        messages: list,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: dict,
        timeout: float | httpx.Timeout,
        fake_stream: bool = False,
        client: HTTPHandler | None = None,
    ) -> tuple[object, dict[str, object]]:
        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client()
        else:
            sync_httpx_client = client
        stream = True
        if fake_stream is True:
            stream = False

        response: Final = self._make_common_sync_call(
            sync_httpx_client=sync_httpx_client,
            provider_config=provider_config,
            api_base=api_base,
            headers=headers,
            data=data,
            timeout=timeout,
            litellm_params=litellm_params,
            stream=stream,
            logging_obj=logging_obj,
        )

        if fake_stream is True:
            completion_stream = provider_config.get_model_response_iterator(
                streaming_response=response.json(), sync_stream=True
            )
        else:
            completion_stream = provider_config.get_model_response_iterator(
                streaming_response=iter_sse_lines(response.iter_text()), sync_stream=True
            )

        # LOGGING
        logging_obj.post_call(
            input=messages,
            api_key="",
            original_response="first stream response received",
            additional_args={"complete_input_dict": data},
        )

        return completion_stream, dict(response.headers)

    async def async_image_variations(
        self,
        client: ClientSession | None,
        provider_config: BaseImageVariationConfig,
        api_base: str,
        headers: Mapping[str, str],
        data: HttpHandlerRequestFields,
        timeout: float,
        litellm_params: dict,
        model_response: ImageResponse,
        logging_obj: LiteLLMLoggingObj,
        api_key: str,
        model: str | None,
        image: FileTypes,
        optional_params: dict,
    ) -> ImageResponse:
        # create aiohttp form data if files in data
        form_data: FormData | None = None
        if "files" in data and "data" in data:
            form_data = FormData()
            for k, v in data["files"].items():
                form_data.add_field(k, v[1], filename=v[0], content_type=v[2])

            for key, value in data["data"].items():
                form_data.add_field(key, value)

        _response: Final = await self._make_common_async_call(
            async_client_session=client,
            provider_config=provider_config,
            api_base=api_base,
            headers=headers,
            data=None if form_data is not None else cast(dict, data),
            form_data=form_data,
            timeout=timeout,
            litellm_params=litellm_params,
            stream=False,
        )

        ## LOGGING
        logging_obj.post_call(
            api_key=api_key,
            original_response=_response.text,
            additional_args={
                "headers": headers,
                "api_base": api_base,
            },
        )

        ## RESPONSE OBJECT
        return await provider_config.async_transform_response_image_variation(
            model=model,
            model_response=model_response,
            raw_response=_response,
            logging_obj=logging_obj,
            request_data=cast(dict, data),
            image=image,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=None,
            api_key=api_key,
        )

    def image_variations(
        self,
        model_response: ImageResponse,
        api_key: str,
        model: str | None,
        image: FileTypes,
        timeout: float,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj,
        optional_params: dict,
        litellm_params: dict,
        print_verbose: Callable[..., object] | None = None,
        api_base: str | None = None,
        aimage_variation: bool = False,
        logger_fn: object = None,
        client=None,
        organization: str | None = None,
        headers: dict[str, object] | None = None,
    ) -> ImageResponse:
        provider_config: Final = ProviderConfigManager.get_provider_image_variation_config(
            model=model or "",
            provider=LlmProviders(custom_llm_provider),
        )

        if provider_config is None:
            raise ValueError(f"image variation provider not found: {custom_llm_provider}.")

        api_base = provider_config.get_complete_url(
            api_base=api_base,
            api_key=api_key,
            model=model,
            optional_params=optional_params,
            litellm_params=litellm_params,
            stream=False,
        )

        headers = provider_config.validate_environment(
            api_key=api_key,
            headers=headers or {},
            model=model,
            messages=[{"role": "user", "content": "test"}],
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_base=api_base,
        )

        data: Final = provider_config.transform_request_image_variation(
            model=model,
            image=image,
            optional_params=optional_params,
            headers=headers,
        )

        ## LOGGING
        logging_obj.pre_call(
            input="",
            api_key=api_key,
            additional_args={
                "headers": headers,
                "api_base": api_base,
                "complete_input_dict": data.copy(),
            },
        )

        if litellm_params.get("async_call", False):
            return self.async_image_variations(
                api_base=api_base,
                data=data,
                headers=headers,
                model_response=model_response,
                logging_obj=logging_obj,
                model=model,
                timeout=timeout,
                client=client,
                optional_params=optional_params,
                litellm_params=litellm_params,
                image=image,
                provider_config=provider_config,
            )

        if client is None or not isinstance(client, HTTPHandler):
            sync_httpx_client = get_httpx_client()
        else:
            sync_httpx_client = client

        response: Final = self._make_common_sync_call(
            sync_httpx_client=sync_httpx_client,
            provider_config=provider_config,
            api_base=api_base,
            headers=headers,
            timeout=timeout,
            litellm_params=litellm_params,
            stream=False,
            data=data.get("data") or {},
            files=data.get("files"),
            content=data.get("content"),
            params=data.get("params"),
            logging_obj=logging_obj,
        )

        ## LOGGING
        logging_obj.post_call(
            api_key=api_key,
            original_response=response.text,
            additional_args={
                "headers": headers,
                "api_base": api_base,
            },
        )

        ## RESPONSE OBJECT
        return provider_config.transform_response_image_variation(
            model=model,
            model_response=model_response,
            raw_response=response,
            logging_obj=logging_obj,
            request_data=cast(dict, data),
            image=image,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=None,
            api_key=api_key,
        )

    def _handle_error(self, e: Exception, provider_config: BaseConfig):
        status_code: Final = getattr(e, "status_code", 500)
        error_headers = attribute_or_none(e, "headers")
        error_text = getattr(e, "text", str(e))
        error_response: Final[object] = getattr(e, "response", None)
        if error_headers is None and error_response:
            error_headers = attribute_or_none(error_response, "headers")
        if error_response and hasattr(error_response, "text"):
            error_text = getattr(error_response, "text", error_text)
        if error_headers:
            error_headers = dict(dict_from_pairs(error_headers))
        else:
            error_headers = {}
        raise provider_config.get_error_class(
            error_message=error_text,
            status_code=status_code,
            headers=error_headers,
        )
