import asyncio
import concurrent.futures
import contextlib
import os
import ssl
import sys
import typing
import urllib.request
import weakref
from collections.abc import Callable, Generator, Mapping
from typing import ClassVar, Final

import aiohttp
import aiohttp.client_exceptions
import aiohttp.http_exceptions
import httpx
from aiohttp.client import ClientResponse, ClientSession
from aiohttp.client_proto import ResponseHandler
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, Self, TypedDict
from yarl import URL

import litellm
from litellm._logging import verbose_logger
from litellm.llms.custom_httpx.aws_signature_rejection import rejected_signature_sticks
from litellm.secret_managers.main import str_to_bool
from litellm.types.llms.base import LiteLLMBaseModel


class HttpxTimeoutExtension(LiteLLMBaseModel):
    connect: float | None = None
    read: float | None = None
    write: float | None = None
    pool: float | None = None


class AiohttpSslRequestOption(TypedDict, total=False):
    ssl: ReadOnly[bool | ssl.SSLContext]


_TIMEOUT_EXTENSION: Final = TypeAdapter(HttpxTimeoutExtension)
_EMPTY_TIMEOUT: Final[HttpxTimeoutExtension] = HttpxTimeoutExtension()
_NO_SSL_OVERRIDE: Final[AiohttpSslRequestOption] = {}

AIOHTTP_EXC_MAP: Final[dict[type[BaseException], type[Exception]]] = {
    # Order matters here, most specific exception first
    # Timeout related exceptions
    asyncio.TimeoutError: httpx.TimeoutException,
    aiohttp.ServerTimeoutError: httpx.TimeoutException,
    aiohttp.ConnectionTimeoutError: httpx.ConnectTimeout,
    aiohttp.SocketTimeoutError: httpx.ReadTimeout,
    # Proxy related exceptions
    aiohttp.ClientProxyConnectionError: httpx.ProxyError,
    # SSL related exceptions
    aiohttp.ClientConnectorCertificateError: httpx.ProtocolError,
    aiohttp.ClientSSLError: httpx.ProtocolError,
    aiohttp.ServerFingerprintMismatch: httpx.ProtocolError,
    # Network related exceptions
    aiohttp.ClientConnectorError: httpx.ConnectError,
    aiohttp.ClientOSError: httpx.ReadError,
    aiohttp.ClientPayloadError: httpx.ReadError,
    # Connection disconnection exceptions
    aiohttp.ServerDisconnectedError: httpx.ReadError,
    # Response related exceptions
    aiohttp.ClientConnectionError: httpx.NetworkError,
    aiohttp.ClientPayloadError: httpx.ReadError,
    aiohttp.ContentTypeError: httpx.ReadError,
    aiohttp.TooManyRedirects: httpx.TooManyRedirects,
    # URL related exceptions
    aiohttp.InvalidURL: httpx.InvalidURL,
    # Base exceptions
    aiohttp.ClientError: httpx.RequestError,
}

# Add client_exceptions module exceptions
try:
    import aiohttp.client_exceptions

    AIOHTTP_EXC_MAP[aiohttp.client_exceptions.ClientPayloadError] = httpx.ReadError
except ImportError:
    pass


_CONNECT_FAILURES: Final = (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError)


def _forget_resolved_address(session: ClientSession, url: URL) -> None:
    """A failed connect may have used a cached address the host no longer has, such as a stopped container's IP, so the
    next request resolves the host again instead of retrying the same address until the cache entry expires."""
    connector: Final[object] = getattr(session, "connector", None)
    host: Final = url.raw_host
    port: Final = url.port
    if isinstance(connector, aiohttp.TCPConnector) and host is not None and port is not None:
        connector.clear_dns_cache(host, port)


def _current_task_is_cancelling() -> bool:
    task: Final = asyncio.current_task()
    if task is None or sys.version_info < (3, 11):
        return True
    return task.cancelling() > 0


@contextlib.contextmanager
def map_aiohttp_exceptions() -> Generator[None, None, None]:
    try:
        yield
    except asyncio.CancelledError as exc:
        # a closing connector cancels its shielded DNS task; that surfaces here without the request task being cancelled
        if _current_task_is_cancelling():
            raise
        raise httpx.ConnectError("aiohttp transport cancelled the request internally") from exc
    except Exception as exc:
        mapped_exc: type[Exception] | None = None

        for from_exc, to_exc in AIOHTTP_EXC_MAP.items():
            if not isinstance(exc, from_exc):
                continue
            if mapped_exc is None or issubclass(to_exc, mapped_exc):
                mapped_exc = to_exc

        if mapped_exc is None:  # pragma: no cover
            raise

        message: Final = str(exc)
        raise mapped_exc(message) from exc


def _unread_payload(content: object) -> bytes:
    """Bytes the upstream sent before the connection dropped that aiohttp buffered but never handed out, since its
    reads raise the stored payload error ahead of the buffer."""
    if not isinstance(content, aiohttp.StreamReader):
        return b""
    buffered: Final = b"".join(content._buffer)  # pyright: ignore[reportPrivateUsage]  # no public read drains it
    return buffered[content._buffer_offset :]  # pyright: ignore[reportPrivateUsage]  # see above


def _release_transport_anchor(_transport: object) -> None:
    """Release a transport anchored to a response stream. See ``_anchor_transport_to``."""


def _anchor_transport_to(stream: "AiohttpResponseStream", transport: object) -> None:
    """Keep the transport alive for as long as the stream can still read.

    The transport finalizer closes the session it owns, and nothing on the path from a
    live response back to that session references the transport, so a client dropped
    mid-stream would close the session under the body. ``weakref.finalize`` holds the
    transport in its own registry rather than on the stream, which keeps the transport
    out of the response's reference cycle (an exception carrying the response, for one).
    """
    weakref.finalize(stream, _release_transport_anchor, transport)


def _abort_unreleased_connection(response: ClientResponse) -> None:
    connection: Final = response.connection
    transport: Final = None if connection is None else connection.transport
    if transport is not None:
        transport.abort()


def _retire_signature_rejected_connection(response: ClientResponse, request_headers: Mapping[str, str]) -> None:
    if not rejected_signature_sticks(response.status, response.headers, request_headers):
        return
    connection: Final = response.connection
    if connection is None:
        pooled: Final[object] = getattr(response, "_protocol", None)  # aiohttp pooled it inside start()
        if isinstance(pooled, ResponseHandler):
            pooled.close()
        return
    protocol: Final = connection.protocol
    if protocol is not None:
        protocol.force_close()


class AiohttpResponseStream(httpx.AsyncByteStream):
    CHUNK_SIZE = 1024 * 16

    def __init__(self, aiohttp_response: ClientResponse) -> None:
        self._aiohttp_response = aiohttp_response

    async def __aiter__(self) -> typing.AsyncIterator[bytes]:
        try:
            async for chunk in self._aiohttp_response.content.iter_chunked(self.CHUNK_SIZE):
                yield chunk
        except RuntimeError as e:
            if "Connection closed" not in str(e):
                raise
            raise httpx.ReadError(str(e)) from e
        except aiohttp.http_exceptions.TransferEncodingError as e:
            raise httpx.ReadError(str(e)) from e
        except aiohttp.ClientPayloadError:
            unread: Final = _unread_payload(self._aiohttp_response.content)
            if unread:
                yield unread
            with map_aiohttp_exceptions():
                raise
        except Exception:
            # For other exceptions, use the normal mapping
            with map_aiohttp_exceptions():
                raise
        finally:
            # Release the aiohttp connection when iteration ends for any
            # reason (read timeout, cancellation from a client disconnect,
            # GeneratorExit). Without this, abnormally terminated streams
            # permanently hold a slot in the TCPConnector pool; once the
            # pool is exhausted every request to that host times out (408)
            # until the proxy is restarted, even after the backend recovers.
            # On a fully-read response the connection was already released
            # at EOF and close() is a no-op.
            _abort_unreleased_connection(self._aiohttp_response)
            self._aiohttp_response.close()

    async def aclose(self) -> None:
        _abort_unreleased_connection(self._aiohttp_response)
        with map_aiohttp_exceptions():
            await self._aiohttp_response.__aexit__(None, None, None)


class AiohttpTransport(httpx.AsyncBaseTransport):
    def __init__(
        self,
        client: ClientSession | Callable[[], ClientSession],
        owns_session: bool = True,
    ) -> None:
        self.client = client
        self._owns_session = owns_session

        #########################################################
        # Class variables for proxy settings
        #########################################################
        self.proxy_cache: dict[str, str | None] = {}

    async def aclose(self) -> None:
        if self._owns_session and isinstance(self.client, ClientSession):
            await self.client.close()


class LiteLLMAiohttpTransport(AiohttpTransport):
    """
    LiteLLM wrapper around AiohttpTransport to handle %-encodings in URLs
    and event loop lifecycle issues in CI/CD environments

    Credit to: https://github.com/karpetrosyan/httpx-aiohttp for this implementation
    """

    # Strong references to scheduled session-close tasks. A bare
    # asyncio.create_task() result may be garbage-collected before it runs,
    # leaving the recycled session unclosed ("Unclosed client session").
    _background_close_tasks: ClassVar[set["asyncio.Task[None]"]] = set()  # mutable-ok: strong refs for pending closes

    def __init__(
        self,
        client: ClientSession | Callable[[], ClientSession],
        ssl_verify: bool | ssl.SSLContext | None = None,
        owns_session: bool = True,
        session_factory: Callable[[], ClientSession] | None = None,
    ):
        self.client = client
        self._ssl_verify = ssl_verify  # Store for per-request SSL override
        super().__init__(client=client, owns_session=owns_session)
        # Store the client factory for recreating sessions when needed
        default_factory: Final[Callable[[], ClientSession]] = client if callable(client) else ClientSession
        self._client_factory: Callable[[], ClientSession] = session_factory or default_factory
        self._session_finalizer: weakref.finalize[[ClientSession], Self] | None = None
        if owns_session and isinstance(client, ClientSession):
            self._close_session_when_collected(client)

    def _close_session_when_collected(self, session: ClientSession) -> None:
        """Dispose ``session`` once this transport is freed, even when a reference cycle frees it.

        The finalizer registry holds the session strongly, keeping it out of the transport's cyclic garbage,
        where aiohttp's own finalizers would report it and its connector as unclosed.
        """
        if self._session_finalizer is not None:
            self._session_finalizer.detach()
        self._session_finalizer = weakref.finalize(self, LiteLLMAiohttpTransport._dispose_owned_session, session)

    @staticmethod
    def _dispose_owned_session(session: ClientSession) -> None:
        with contextlib.suppress(Exception):
            LiteLLMAiohttpTransport._close_recycled_session(session)

    def _rebuild_session(self) -> ClientSession:
        """
        Build a replacement session from the configured factory.

        The replacement is reachable only from this transport, so the transport
        owns it from here on even when it was originally handed a session it did
        not own (the proxy's shared session).
        """
        session: Final = self._client_factory()
        self._owns_session = True
        self._close_session_when_collected(session)
        return session

    @classmethod
    def _on_close_task_done(cls, task: "asyncio.Task[None]") -> None:
        cls._background_close_tasks.discard(task)
        if task.cancelled():
            return
        exc: Final = task.exception()
        if exc is not None:
            verbose_logger.debug("Error closing recycled aiohttp session: %s", exc)

    @staticmethod
    def _on_threadsafe_close_done(future: "concurrent.futures.Future[None]") -> None:
        if future.cancelled():
            return
        exc: Final = future.exception()
        if exc is not None:
            verbose_logger.debug("Error closing recycled aiohttp session on its own loop: %s", exc)

    @staticmethod
    def _mark_connector_closed(session: ClientSession) -> None:
        """Synchronously dispose a session whose event loop is gone.

        An async close can no longer run on a closed loop. BaseConnector._close
        is the same synchronous teardown aiohttp's own finalizer (__del__)
        uses: it is guarded for closed loops, releases pooled connections, and
        flips the flags that ClientSession.closed / BaseConnector.closed read -
        so no "Unclosed client session" / "Unclosed connector" warnings reach
        the event-loop exception handler at garbage collection.
        """
        connector: Final = getattr(session, "_connector", None)
        close_sync: Final = getattr(connector, "_close", None)
        if not callable(close_sync):
            return
        try:
            close_sync()
        except (RuntimeError, AttributeError, OSError) as e:
            verbose_logger.debug("Best-effort connector close failed: %s", e)

    @classmethod
    def _close_recycled_session(cls, session: ClientSession) -> None:
        """Deterministically dispose a ClientSession a transport is replacing, or owned when it was collected.

        Covers the three lifecycles a recycled session can be in:
        - its loop is the current running loop: schedule an async close and keep
          a strong reference to the task until it completes;
        - its loop is still running elsewhere (e.g. another thread): hand the
          close to that loop thread-safely;
        - its loop is stopped or closed, or there is no running loop: fall
          back to the synchronous finalizer-safe teardown.
        """
        if session.closed:
            return

        session_loop: Final[asyncio.AbstractEventLoop | None] = getattr(session, "_loop", None)
        try:
            current_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        if session_loop is not None and session_loop is not current_loop:
            if not session_loop.is_closed() and session_loop.is_running():
                # The session's loop is running somewhere else (e.g. another
                # thread): closing from here would touch that loop's internals
                # unsafely; hand the close to its own loop.
                try:
                    future: Final = asyncio.run_coroutine_threadsafe(session.close(), session_loop)
                except RuntimeError as e:  # loop shut down between the checks
                    verbose_logger.debug("Threadsafe session close failed: %s", e)
                    cls._mark_connector_closed(session)
                else:
                    future.add_done_callback(cls._on_threadsafe_close_done)
                return

            # Foreign loop that is stopped or closed: an async close can no
            # longer run there, and running it on the current loop would touch
            # another loop's internals. Dispose synchronously instead.
            cls._mark_connector_closed(session)
            return

        if current_loop is None:
            cls._mark_connector_closed(session)
            return

        task: Final = current_loop.create_task(session.close())
        cls._background_close_tasks.add(task)
        task.add_done_callback(cls._on_close_task_done)

    def get_valid_client_session(self) -> ClientSession:
        """
        Helper to get a valid ClientSession for the current event loop.

        This handles the case where the session was created in a different
        event loop that may have been closed (common in CI/CD environments).
        """
        # If we don't have a client or it's not a ClientSession, create one
        if not isinstance(self.client, ClientSession):
            self.client = self._rebuild_session()
            # Don't return yet - check if the newly created session is valid

        # Check if the session itself is closed
        if self.client.closed:
            verbose_logger.debug("Session is closed, creating new session")
            # Create a new session
            self.client = self._rebuild_session()
            return self.client

        # Check if the existing session is still valid for the current event loop
        try:
            session_loop: Final[asyncio.AbstractEventLoop | None] = getattr(self.client, "_loop", None)
            current_loop: Final = asyncio.get_running_loop()

            # If session is from a different or closed loop, recreate it
            if session_loop is None or session_loop != current_loop or session_loop.is_closed():
                # Close old session to prevent leaks
                old_session = self.client
                try:
                    if self._owns_session:
                        self._close_recycled_session(old_session)
                except Exception as e:
                    verbose_logger.debug("Error closing old session: %s", e)

                # Create a new session in the current event loop
                self.client = self._rebuild_session()

        except (RuntimeError, AttributeError) as e:
            # If we can't check the loop or session is invalid, recreate it,
            # but still dispose of the session being replaced.
            old_session = self.client
            if self._owns_session:
                try:
                    self._close_recycled_session(old_session)
                except (RuntimeError, AttributeError, OSError) as close_error:
                    verbose_logger.debug("Error closing old session: %s", close_error)
            self.client = self._rebuild_session()
            verbose_logger.debug("Error checking session loop, created new session: %s", e)

        return self.client

    _get_valid_client_session = get_valid_client_session

    async def _make_aiohttp_request(
        self,
        client_session: ClientSession,
        request: httpx.Request,
        timeout: HttpxTimeoutExtension,
        proxy: str | None,
        sni_hostname: str | None,
        ssl_verify: bool | ssl.SSLContext | None = None,
    ) -> ClientResponse:
        """
        Helper function to make an aiohttp request with the given parameters.

        Args:
            client_session: The aiohttp ClientSession to use
            request: The httpx Request to send
            timeout: Timeout settings with 'connect', 'read', 'pool' fields
            proxy: Optional proxy URL
            sni_hostname: Optional SNI hostname for SSL
            ssl_verify: Optional SSL verification setting (False to disable, SSLContext for custom)

        Returns:
            ClientResponse from aiohttp
        """
        from aiohttp import ClientTimeout

        try:
            # Coerce an empty body to None so aiohttp does not attach a
            # `Content-Type: application/octet-stream` header for bodyless
            # requests (e.g. DELETE /responses/{id}), which upstream APIs reject.
            data = request.content or None
        except httpx.RequestNotRead:
            data = request.stream
            request.headers.pop("transfer-encoding", None)  # handled by aiohttp

        # Only pass ssl kwarg when explicitly configured, to avoid
        # overriding the session/connector defaults with None (which is
        # not a valid value for aiohttp's ssl parameter).
        ssl_option: Final[AiohttpSslRequestOption] = _NO_SSL_OVERRIDE if ssl_verify is None else {"ssl": ssl_verify}

        url: Final = URL(str(request.url), encoded=True)
        try:
            response: Final = await client_session.request(
                method=request.method,
                url=url,
                headers=request.headers,
                data=data,
                allow_redirects=False,
                auto_decompress=False,
                timeout=ClientTimeout(
                    sock_connect=timeout.connect,
                    sock_read=timeout.read,
                    connect=timeout.pool,
                ),
                proxy=proxy,
                server_hostname=sni_hostname,
                **ssl_option,
            ).__aenter__()
        except _CONNECT_FAILURES:
            _forget_resolved_address(client_session, url)
            raise

        return response

    async def handle_async_request(
        self,
        request: httpx.Request,
    ) -> httpx.Response:
        timeout: Final = _TIMEOUT_EXTENSION.validate_python(request.extensions.get("timeout", _EMPTY_TIMEOUT))
        if timeout.read is not None and timeout.read < 0:
            raise httpx.ReadTimeout("Read timeout already expired", request=request)
        sni_hostname: Final[str | None] = request.extensions.get("sni_hostname")

        # Use helper to ensure we have a valid session for the current event loop
        client_session = self.get_valid_client_session()

        # Resolve proxy settings from environment variables
        proxy: Final = await self._get_proxy_settings(request)

        # Use stored SSL configuration for per-request override
        ssl_config: Final = self._ssl_verify

        try:
            with map_aiohttp_exceptions():
                response = await self._make_aiohttp_request(
                    client_session=client_session,
                    request=request,
                    timeout=timeout,
                    proxy=proxy,
                    sni_hostname=sni_hostname,
                    ssl_verify=ssl_config,
                )
        except RuntimeError as e:
            # Handle the case where session was closed between our check and actual use
            if "Session is closed" in str(e):
                verbose_logger.debug("Session closed during request, retrying with new session: %s", e)
                # Dispose of the session that actually faulted. Do NOT read
                # self.client here: a concurrent task may already have
                # replaced it with a healthy session that must stay open.
                # Guarded by isinstance: factory-injected sessions may be
                # duck-typed test doubles without a close() coroutine.
                # Read _owns_session before _rebuild_session() claims ownership.
                if self._owns_session and isinstance(client_session, ClientSession):
                    self._close_recycled_session(client_session)
                self.client = self._rebuild_session()
                client_session = self.client

                # Retry the request with the new session
                with map_aiohttp_exceptions():
                    response = await self._make_aiohttp_request(
                        client_session=client_session,
                        request=request,
                        timeout=timeout,
                        proxy=proxy,
                        sni_hostname=sni_hostname,
                        ssl_verify=ssl_config,
                    )
            else:
                # Re-raise if it's a different RuntimeError
                raise

        _retire_signature_rejected_connection(response, request.headers)
        stream: Final = AiohttpResponseStream(response)
        _anchor_transport_to(stream, self)
        return httpx.Response(
            status_code=response.status,
            headers=response.headers,
            stream=stream,
            request=request,
        )

    async def _get_proxy_settings(self, request: httpx.Request):
        proxy = None
        if not (litellm.disable_aiohttp_trust_env or str_to_bool(os.getenv("DISABLE_AIOHTTP_TRUST_ENV", "False"))):
            try:
                proxy = self._proxy_from_env(request.url)
            except Exception as e:  # pragma: no cover - best effort
                verbose_logger.debug("Error reading proxy env: %s", e)

        return proxy

    def _proxy_from_env(self, url: httpx.URL) -> str | None:
        """
        Return proxy URL from env for the given request URL

        Only check the proxy env settings once, this is a costly operation for CPU % usage

        ."""
        #########################################################
        # Check if we've already checked the proxy env settings
        #########################################################
        proxy_cache_key: Final = url.host

        if proxy_cache_key in self.proxy_cache:
            return self.proxy_cache[proxy_cache_key]

        proxies: Final = urllib.request.getproxies()
        if urllib.request.proxy_bypass(url.host):
            proxy_url = None
        else:
            proxy = proxies.get(url.scheme) or proxies.get("all")
            if proxy and "://" not in proxy:
                proxy = f"http://{proxy}"
            proxy_url = proxy

        self.proxy_cache[proxy_cache_key] = proxy_url

        return proxy_url
