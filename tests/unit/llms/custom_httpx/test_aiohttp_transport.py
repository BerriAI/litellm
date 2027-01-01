import aiohttp as aiohttp_aiohttp_handler, asyncio, importlib, litellm
import concurrent.futures
import datetime
import gc
import socket
import ssl
import sys
import struct
import threading
import weakref
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Final
from unittest.mock import Mock

import aiohttp
import aiohttp.abc
import aiohttp.client_exceptions
import aiohttp.http_exceptions
import httpx
import pytest
import uvloop
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID


from litellm.llms.custom_httpx.aiohttp_transport import (
    AiohttpResponseStream,
    AiohttpTransport,
    LiteLLMAiohttpTransport,
)
from aiohttp import ClientSession
from litellm.llms.custom_httpx.stream_close import aclose_if_supported
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


@pytest.mark.asyncio
async def test_aclose_does_not_close_shared_session():
    """Test that aclose() does not close a session it does not own (shared session)."""
    session = aiohttp.ClientSession()
    try:
        transport = LiteLLMAiohttpTransport(client=session, owns_session=False)
        await transport.aclose()
        assert not session.closed, "Shared session should not be closed by transport"
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_aclose_closes_owned_session():
    """Test that aclose() closes a session it owns."""
    session = aiohttp.ClientSession()
    transport = LiteLLMAiohttpTransport(client=session, owns_session=True)
    await transport.aclose()
    assert session.closed, "Owned session should be closed by transport"


@pytest.mark.asyncio
async def test_owns_session_defaults_to_true():
    """Test that owns_session defaults to True for backwards compatibility."""
    session = aiohttp.ClientSession()
    transport = AiohttpTransport(client=session)
    assert transport._owns_session is True
    await transport.aclose()
    assert session.closed


class MockAiohttpResponse:
    """Mock aiohttp ClientResponse for testing"""

    def __init__(
        self,
        status=200,
        headers=None,
        content_chunks=None,
        exception_to_raise=None,
        exception_at_chunk=None,
    ):
        self.status = status
        self.headers = headers or {}
        self.closed = False
        self.connection = None
        self.content = MockContent(
            content_chunks, exception_to_raise, exception_at_chunk
        )

    def close(self):
        self.closed = True

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass


class MockContent:
    """Mock aiohttp response content for testing"""

    def __init__(self, chunks=None, exception_to_raise=None, exception_at_chunk=None):
        self.chunks = chunks or [b"chunk1", b"chunk2", b"chunk3"]
        self.exception_to_raise = exception_to_raise
        self.exception_at_chunk = exception_at_chunk if exception_at_chunk is not None else (len(self.chunks) - 1)
        self.chunk_index = 0

    async def iter_chunked(self, chunk_size):
        for i, chunk in enumerate(self.chunks):
            if self.exception_to_raise and i == self.exception_at_chunk:
                # Raise exception at specified chunk to simulate partial transfer
                raise self.exception_to_raise
            yield chunk


@pytest.mark.asyncio
async def test_aiohttp_response_stream_normal_flow():
    """Test normal flow of AiohttpResponseStream without exceptions"""
    mock_response = MockAiohttpResponse(content_chunks=[b"hello", b"world", b"test"])

    stream = AiohttpResponseStream(mock_response)  # type: ignore
    chunks = []

    async for chunk in stream:
        chunks.append(chunk)

    assert chunks == [b"hello", b"world", b"test"]


@pytest.mark.asyncio
async def test_client_payload_error_mid_stream_raises_read_error():
    """A connection reset mid-body must surface as httpx.ReadError, not truncate silently"""
    transfer_error = aiohttp.http_exceptions.TransferEncodingError(
        message="400, message: Not enough data for satisfy transfer length header."
    )
    client_payload_error = aiohttp.ClientPayloadError(
        "Response payload is not completed"
    )
    client_payload_error.__cause__ = transfer_error

    mock_response = MockAiohttpResponse(
        content_chunks=[b"chunk1", b"chunk2", b"chunk3"],
        exception_to_raise=client_payload_error,
        exception_at_chunk=1,
    )

    stream = AiohttpResponseStream(mock_response)  # type: ignore
    received_chunks = []

    async def _drain():
        async for chunk in stream:
            received_chunks.append(chunk)

    with pytest.raises(httpx.ReadError):
        await _drain()

    assert received_chunks == [b"chunk1"]
    assert mock_response.closed is True


@pytest.mark.asyncio
async def test_bytes_buffered_before_a_dropped_connection_are_yielded_before_the_read_error():
    loop: Final = asyncio.get_running_loop()
    content: Final = aiohttp.StreamReader(aiohttp.base_protocol.BaseProtocol(loop), 2**16, loop=loop)
    content.feed_data(b"event: message_start\n\n")
    content.set_exception(aiohttp.ClientPayloadError("Response payload is not completed"))
    mock_response: Final = MockAiohttpResponse()
    mock_response.content = content
    received: Final[list[bytes]] = []

    async def _drain() -> None:
        async for chunk in AiohttpResponseStream(mock_response):  # pyright: ignore[reportArgumentType]  # mock response
            received.append(chunk)

    with pytest.raises(httpx.ReadError):
        await _drain()

    assert received == [b"event: message_start\n\n"]
    assert mock_response.closed is True


@pytest.mark.asyncio
async def test_bytes_already_read_before_a_dropped_connection_are_not_yielded_again():
    loop: Final = asyncio.get_running_loop()
    content: Final = aiohttp.StreamReader(aiohttp.base_protocol.BaseProtocol(loop), 2**16, loop=loop)
    content.feed_data(b"event: message_start\n\n")
    content.feed_data(b"event: ping\n\n")
    assert await content.read(7) == b"event: "
    content.set_exception(aiohttp.ClientPayloadError("Response payload is not completed"))
    mock_response: Final = MockAiohttpResponse()
    mock_response.content = content
    received: Final[list[bytes]] = []

    async def _drain() -> None:
        async for chunk in AiohttpResponseStream(mock_response):  # pyright: ignore[reportArgumentType]  # mock response
            received.append(chunk)

    with pytest.raises(httpx.ReadError):
        await _drain()

    assert received == [b"message_start\n\nevent: ping\n\n"]


@pytest.mark.asyncio
async def test_client_payload_error_before_first_chunk_raises_read_error():
    """A connection reset before any body byte must surface, not yield an empty 200 body"""
    client_error = aiohttp.client_exceptions.ClientPayloadError(
        "Response payload is not completed"
    )

    mock_response = MockAiohttpResponse(
        content_chunks=[b"data1", b"data2"],
        exception_to_raise=client_error,
        exception_at_chunk=0,
    )

    stream = AiohttpResponseStream(mock_response)  # type: ignore
    received_chunks = []

    async def _drain():
        async for chunk in stream:
            received_chunks.append(chunk)

    with pytest.raises(httpx.ReadError):
        await _drain()

    assert received_chunks == []
    assert mock_response.closed is True


@pytest.mark.asyncio
async def test_connection_closed_runtime_error_raises_read_error():
    """aiohttp's bare RuntimeError('Connection closed.') must surface as httpx.ReadError"""
    mock_response = MockAiohttpResponse(
        content_chunks=[b"data1", b"data2"],
        exception_to_raise=RuntimeError("Connection closed."),
        exception_at_chunk=1,
    )

    stream = AiohttpResponseStream(mock_response)  # type: ignore
    received_chunks = []

    async def _drain():
        async for chunk in stream:
            received_chunks.append(chunk)

    with pytest.raises(httpx.ReadError):
        await _drain()

    assert received_chunks == [b"data1"]
    assert mock_response.closed is True


@pytest.mark.asyncio
async def test_unrelated_runtime_error_propagates_unmapped():
    """RuntimeErrors other than 'Connection closed' must propagate untouched"""
    mock_response = MockAiohttpResponse(
        content_chunks=[b"data1"],
        exception_to_raise=RuntimeError("something else broke"),
        exception_at_chunk=0,
    )

    stream = AiohttpResponseStream(mock_response)  # type: ignore

    with pytest.raises(RuntimeError, match="something else broke"):
        async for _ in stream:
            pass


@pytest.mark.asyncio
async def test_transfer_encoding_error_raises_read_error():
    """A raw TransferEncodingError mid-body must surface as httpx.ReadError"""
    mock_response = MockAiohttpResponse(
        content_chunks=[b"data1", b"data2"],
        exception_to_raise=aiohttp.http_exceptions.TransferEncodingError(
            message="Not enough data to satisfy transfer length header."
        ),
        exception_at_chunk=1,
    )

    stream = AiohttpResponseStream(mock_response)  # type: ignore
    received_chunks = []

    async def _drain():
        async for chunk in stream:
            received_chunks.append(chunk)

    with pytest.raises(httpx.ReadError):
        await _drain()

    assert received_chunks == [b"data1"]
    assert mock_response.closed is True


@pytest.mark.asyncio
async def test_unknown_aiohttp_exception_gets_mapped():
    """Test that unknown aiohttp exceptions still get mapped to httpx exceptions"""
    # Create an aiohttp exception that's not specifically handled
    # Using InvalidURL which should map to httpx.InvalidURL
    invalid_url_error = aiohttp.InvalidURL("Invalid URL format")

    mock_response = MockAiohttpResponse(
        content_chunks=[b"chunk1", b"chunk2"],
        exception_to_raise=invalid_url_error,
        exception_at_chunk=0,  # Error occurs immediately
    )

    stream = AiohttpResponseStream(mock_response)  # type: ignore

    # This should raise httpx.InvalidURL (mapped from aiohttp.InvalidURL)
    with pytest.raises(httpx.InvalidURL):
        async for chunk in stream:
            pass


@pytest.mark.asyncio
async def test_timeout_exception_gets_mapped():
    """Test that aiohttp timeout exceptions get mapped to httpx timeout exceptions"""
    # Create an aiohttp timeout exception
    timeout_error = aiohttp.ServerTimeoutError("Server timeout")

    mock_response = MockAiohttpResponse(
        content_chunks=[b"chunk1", b"chunk2"],
        exception_to_raise=timeout_error,
        exception_at_chunk=1,  # Error occurs at chunk 1
    )

    stream = AiohttpResponseStream(mock_response)  # type: ignore
    received_chunks = []

    # This should raise httpx.TimeoutException (mapped from aiohttp.ServerTimeoutError)
    async def _drain():
        async for chunk in stream:
            received_chunks.append(chunk)

    with pytest.raises(httpx.TimeoutException):
        await _drain()

    # Should have received the first chunk before the error
    assert received_chunks == [b"chunk1"]


class _RequestThatTimesOut:
    def __init__(self, error: aiohttp.ServerTimeoutError) -> None:
        self._error: Final = error

    async def __aenter__(self) -> aiohttp.ClientResponse:
        raise self._error


class _SessionThatTimesOut:
    def __init__(self, error: aiohttp.ServerTimeoutError) -> None:
        self.closed: Final = False
        self._loop: Final = asyncio.get_running_loop()
        self._error: Final = error

    def request(self, **_: object) -> _RequestThatTimesOut:
        return _RequestThatTimesOut(self._error)


@pytest.mark.parametrize(
    "session_error, transport_error",
    [
        (aiohttp.ConnectionTimeoutError("no connection in time"), httpx.ConnectTimeout),
        (aiohttp.SocketTimeoutError("no answer in time"), httpx.ReadTimeout),
    ],
    ids=["connect-timeout", "read-timeout"],
)
async def test_a_session_timeout_surfaces_as_the_httpx_timeout_of_the_same_phase(
    session_error: aiohttp.ServerTimeoutError, transport_error: type[httpx.TimeoutException]
):
    transport: Final = LiteLLMAiohttpTransport(client=lambda: _SessionThatTimesOut(session_error))  # pyright: ignore[reportArgumentType]  # a fake session that only raises

    with pytest.raises(transport_error):
        await transport.handle_async_request(httpx.Request("POST", "https://api.example.test/v1/files"))


@pytest.mark.asyncio
async def test_negative_read_timeout_expires_before_opening_a_session():
    def unexpected_session() -> aiohttp.ClientSession:
        pytest.fail("An expired request must not reach the upstream")

    transport: Final = LiteLLMAiohttpTransport(client=unexpected_session)
    request: Final = httpx.Request("POST", "https://api.example.test/chat", extensions={"timeout": {"read": -1.0}})
    with pytest.raises(httpx.ReadTimeout) as error:
        await transport.handle_async_request(request)
    assert error.value.request is request


@pytest.mark.asyncio
async def test_handle_async_request_uses_env_proxy(monkeypatch):
    """Aiohttp transport should honor HTTP(S)_PROXY env vars"""
    proxy_url = "http://proxy.local:3128"
    monkeypatch.setenv("HTTP_PROXY", proxy_url)
    monkeypatch.setenv("http_proxy", proxy_url)
    monkeypatch.setenv("HTTPS_PROXY", proxy_url)
    monkeypatch.setenv("https_proxy", proxy_url)
    monkeypatch.delenv("DISABLE_AIOHTTP_TRUST_ENV", raising=False)
    monkeypatch.setattr(
        "urllib.request.getproxies", lambda: {"http": proxy_url, "https": proxy_url}
    )
    monkeypatch.setattr("urllib.request.proxy_bypass", lambda host: False)

    captured = {}

    class FakeSession:
        def __init__(self):
            self.closed = False
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                self._loop = None

        def request(self, *args, **kwargs):
            captured["proxy"] = kwargs.get("proxy")

            class Resp:
                status = 200
                headers = {}

                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc, tb):
                    pass

                @property
                def content(self):
                    class C:
                        async def iter_chunked(self, size):
                            yield b""

                    return C()

            return Resp()

    transport = LiteLLMAiohttpTransport(client=lambda: FakeSession())  # type: ignore
    request = httpx.Request("GET", "http://example.com")
    await transport.handle_async_request(request)

    assert captured["proxy"] == proxy_url


@pytest.mark.asyncio
async def test_handle_async_request_empty_body_sends_no_data():
    """
    A bodyless request (e.g. DELETE /responses/{id}) must reach aiohttp with
    data=None. Passing the empty `b""` httpx content makes aiohttp attach a
    `Content-Type: application/octet-stream` header, which providers like
    OpenAI reject with `unsupported_content_type`.
    """
    captured = {}

    class FakeSession:
        def __init__(self):
            self.closed = False
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                self._loop = None

        def request(self, *args, **kwargs):
            captured["data"] = kwargs.get("data")

            class Resp:
                status = 200
                headers = {}

                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc, tb):
                    pass

                @property
                def content(self):
                    class C:
                        async def iter_chunked(self, size):
                            yield b""

                    return C()

            return Resp()

    transport = LiteLLMAiohttpTransport(client=lambda: FakeSession())  # type: ignore

    empty_request = httpx.Request("DELETE", "http://example.com/responses/resp_123")
    await transport.handle_async_request(empty_request)
    assert captured["data"] is None

    body_request = httpx.Request(
        "POST", "http://example.com/responses", json={"input": "ping"}
    )
    await transport.handle_async_request(body_request)
    assert captured["data"] == body_request.content
    assert captured["data"]


@pytest.mark.asyncio
async def test_handle_async_request_uses_env_proxy_per_url(monkeypatch):
    """Aiohttp transport should honor HTTP(S)_PROXY env vars unless NO_PROXY matches"""
    proxy_url = "http://proxy.local:3128"
    monkeypatch.setenv("NO_PROXY", "example.com")
    monkeypatch.setenv("HTTP_PROXY", proxy_url)
    monkeypatch.setenv("http_proxy", proxy_url)
    monkeypatch.setenv("HTTPS_PROXY", proxy_url)
    monkeypatch.setenv("https_proxy", proxy_url)
    monkeypatch.delenv("DISABLE_AIOHTTP_TRUST_ENV", raising=False)

    request_count = 0
    proxied_count = 0

    class FakeSession:
        def __init__(self):
            self.closed = False
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                self._loop = None

        def request(self, *args, **kwargs):
            nonlocal request_count
            nonlocal proxied_count
            request_count += 1

            if kwargs.get("proxy") is not None:
                proxied_count += 1

            class Resp:
                status = 200
                headers = {}

                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc, tb):
                    pass

                @property
                def content(self):
                    class C:
                        async def iter_chunked(self, size):
                            yield b""

                    return C()

            return Resp()

    transport = LiteLLMAiohttpTransport(client=lambda: FakeSession())  # type: ignore
    request = httpx.Request("GET", "http://example.com")
    await transport.handle_async_request(request)

    request = httpx.Request("GET", "http://foo.com")
    await transport.handle_async_request(request)

    assert request_count == 2
    assert proxied_count == 1


@pytest.mark.asyncio
async def test_handle_async_request_proxy_cache_per_host(monkeypatch):
    """Aiohttp transport should only cache a proxy per host rather than full URL"""
    proxy_url = "http://proxy.local:3128"
    monkeypatch.setenv("NO_PROXY", "example.com")
    monkeypatch.setenv("HTTP_PROXY", proxy_url)
    monkeypatch.setenv("http_proxy", proxy_url)
    monkeypatch.setenv("HTTPS_PROXY", proxy_url)
    monkeypatch.setenv("https_proxy", proxy_url)
    monkeypatch.delenv("DISABLE_AIOHTTP_TRUST_ENV", raising=False)

    def factory():
        return _make_mock_session()

    transport = LiteLLMAiohttpTransport(client=factory)  # type: ignore
    request = httpx.Request("GET", "http://foo.com/path1")
    await transport.handle_async_request(request)

    request = httpx.Request("GET", "http://foo.com/path2")
    await transport.handle_async_request(request)

    assert len(transport.proxy_cache) == 1


def _make_mock_response(should_fail=False, fail_count={"count": 0}):
    """Helper to create a mock aiohttp response"""

    class MockResp:
        status = 200
        headers = {}

        async def __aenter__(self):
            if should_fail and fail_count["count"] < 1:
                fail_count["count"] += 1
                raise RuntimeError("Session is closed")
            return self

        async def __aexit__(self, *args):
            pass

        @property
        def content(self):
            class C:
                async def iter_chunked(self, size):
                    yield b"test"

            return C()

    return MockResp()


@pytest.mark.asyncio
async def test_handle_async_request_sock_read_timeout_triggers():
    """
    Ensure that LiteLLMAiohttpTransport raises httpx.TimeoutException
    when the sock_read timeout duration elapses (individual read operation timeout).
    This is the correct behavior for stream_timeout - it should timeout on slow reads,
    not on the total duration of the stream.
    """
    import asyncio
    from aiohttp import web

    async def slow_handler(request):
        # Sleep longer than the sock_read timeout
        await asyncio.sleep(0.3)
        return web.Response(text="ok")

    app = web.Application()
    app.router.add_get("/", slow_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()

    port = site._server.sockets[0].getsockname()[1]

    def factory():
        return aiohttp.ClientSession()

    transport = LiteLLMAiohttpTransport(client=factory)  # type: ignore

    request = httpx.Request("GET", f"http://127.0.0.1:{port}/")

    # Set a short sock_read timeout - this should trigger
    # Note: total timeout is NOT set, allowing long-running streams
    request.extensions["timeout"] = {
        "connect": 5.0,
        "read": 0.1,  # Short timeout for individual reads
        "pool": 5.0,
    }

    try:
        with pytest.raises(httpx.TimeoutException):
            await transport.handle_async_request(request)
    finally:
        await transport.aclose()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_handle_async_request_streaming_does_not_timeout_on_total_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def upstream_response():
        yield MockAiohttpResponse(content_chunks=[b"first\n", b"second\n", b"last\n"])

    async with aiohttp.ClientSession() as session:
        upstream_request: Final = Mock(side_effect=lambda **kwargs: upstream_response())
        monkeypatch.setattr(session, "request", upstream_request)
        transport: Final = LiteLLMAiohttpTransport(client=session, owns_session=False)
        request: Final = httpx.Request(
            "GET", "http://upstream.test/stream", extensions={"timeout": {"connect": 5.0, "read": 0.15, "pool": 4.0}}
        )
        response: Final = await transport.handle_async_request(request)
        try:
            assert response.status_code == 200
            assert await response.aread() == b"first\nsecond\nlast\n"
        finally:
            await response.aclose()

    upstream_request.assert_called_once()
    assert upstream_request.call_args.kwargs["timeout"] == aiohttp.ClientTimeout(
        total=None, sock_read=0.15, sock_connect=5.0, connect=4.0
    )


def _make_mock_session(closed=False):
    """Helper to create a mock aiohttp session"""

    class MockSession:
        def __init__(self):
            self.closed = closed
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                self._loop = None

        def request(self, *args, **kwargs):
            return _make_mock_response()

    return MockSession()


@pytest.mark.asyncio
async def test_handle_closed_session_before_request():
    """Test that closed sessions are detected and recreated"""
    counts = {"sessions": 0}

    def factory():
        counts["sessions"] += 1
        return _make_mock_session(closed=counts["sessions"] == 1)

    transport = LiteLLMAiohttpTransport(client=factory)  # type: ignore
    response = await transport.handle_async_request(
        httpx.Request("GET", "http://example.com")
    )

    assert counts["sessions"] == 2  # Created 2 sessions: closed one, then open one
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_handle_session_closed_during_request():
    """Test that sessions closed during request are handled with retry"""
    counts = {"sessions": 0, "requests": 0}
    fail_count = {"count": 0}

    class MockSession:
        def __init__(self):
            self.closed = False
            try:
                self._loop = __import__("asyncio").get_running_loop()
            except RuntimeError:
                self._loop = None

        def request(self, *args, **kwargs):
            counts["requests"] += 1
            return _make_mock_response(should_fail=True, fail_count=fail_count)

    def factory():
        counts["sessions"] += 1
        return MockSession()

    transport = LiteLLMAiohttpTransport(client=factory)  # type: ignore
    response = await transport.handle_async_request(
        httpx.Request("GET", "http://example.com")
    )

    assert counts["requests"] == 2  # First request failed, second succeeded
    assert counts["sessions"] == 2  # Created 2 sessions for retry
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_response_stream_closes_response_on_error():
    """
    Regression test for #30192: when body iteration ends with an error, the
    underlying aiohttp response must be closed so its connector slot is
    released. Leaked slots exhaust the pool and every later request times
    out (408) until the proxy restarts, even after the backend recovers.
    """
    mock_response = MockAiohttpResponse(
        content_chunks=[b"chunk1", b"chunk2"],
        exception_to_raise=aiohttp.ServerTimeoutError("read timeout"),
        exception_at_chunk=1,
    )

    stream = AiohttpResponseStream(mock_response)  # type: ignore
    with pytest.raises(httpx.TimeoutException):
        async for _ in stream:
            pass

    assert mock_response.closed is True


@pytest.mark.asyncio
async def test_response_stream_closes_response_on_cancellation():
    """
    Regression test for #30192: a task cancelled mid-stream (e.g. the caller
    disconnects during a traffic spike) must not leak its aiohttp connection.
    """
    mock_response = MockAiohttpResponse(
        content_chunks=[b"chunk1", b"chunk2", b"chunk3"],
        exception_to_raise=asyncio.CancelledError(),
        exception_at_chunk=1,
    )

    stream = AiohttpResponseStream(mock_response)  # type: ignore
    with pytest.raises(asyncio.CancelledError):
        async for _ in stream:
            pass

    assert mock_response.closed is True


@pytest.mark.asyncio
async def test_response_stream_closes_response_on_generator_exit():
    """
    Regression test for #30192: when the consumer stops iterating early and the
    stream generator is closed (GeneratorExit), the underlying aiohttp response
    must still be closed so its connector slot is released.
    """
    mock_response = MockAiohttpResponse(
        content_chunks=[b"chunk1", b"chunk2", b"chunk3"],
    )

    stream = AiohttpResponseStream(mock_response)  # type: ignore
    iterator = stream.__aiter__()
    assert await iterator.__anext__() == b"chunk1"
    await iterator.aclose()

    assert mock_response.closed is True


@pytest.mark.asyncio
async def test_closed_shared_session_rebuild_uses_injected_session_factory():
    """
    A transport handed an already-built session (the proxy's shared session)
    must rebuild through the injected factory. Rebuilding with a bare
    ClientSession drops the connector's keep-alive socket options, pool limits
    and DNS cache for every later request on that transport.
    """
    shared_session = aiohttp.ClientSession()
    await shared_session.close()

    rebuilt = []

    def session_factory():
        session = _make_mock_session()
        rebuilt.append(session)
        return session

    transport = LiteLLMAiohttpTransport(
        client=shared_session,
        owns_session=False,
        session_factory=session_factory,  # type: ignore
    )

    assert transport.get_valid_client_session() in rebuilt


def test_rebuild_without_running_loop_uses_injected_session_factory():
    """
    The loop-validity fallback must also go through the injected factory, so a
    transport recovering outside a running event loop does not silently swap in
    an unconfigured session.
    """
    rebuilt = []

    def session_factory():
        session = _make_mock_session()
        rebuilt.append(session)
        return session

    transport = LiteLLMAiohttpTransport(
        client=object(),  # type: ignore
        session_factory=session_factory,  # type: ignore
    )

    assert transport.get_valid_client_session() in rebuilt


@pytest.mark.asyncio
async def test_rebuilt_session_becomes_transport_owned():
    """
    A rebuilt session is reachable only from the transport, so aclose() must
    close it even when the transport was handed a session it did not own.
    """
    shared_session = aiohttp.ClientSession()
    await shared_session.close()

    replacement = aiohttp.ClientSession()
    transport = LiteLLMAiohttpTransport(
        client=shared_session,
        owns_session=False,
        session_factory=lambda: replacement,
    )

    assert transport.get_valid_client_session() is replacement

    await transport.aclose()

    assert replacement.closed


@pytest.mark.asyncio
async def test_stale_loop_rebuild_does_not_close_unowned_session():
    """
    A session the transport does not own (the proxy's shared session) is used by
    other transports too, so a rebuild must leave it open for them.
    """
    shared_session = aiohttp.ClientSession()
    running_loop = asyncio.get_running_loop()
    other_loop = asyncio.new_event_loop()

    replacement = _make_mock_session()
    transport = LiteLLMAiohttpTransport(
        client=shared_session,
        owns_session=False,
        session_factory=lambda: replacement,  # type: ignore
    )

    try:
        shared_session._loop = other_loop
        assert transport.get_valid_client_session() is replacement
        shared_session._loop = running_loop
        await asyncio.sleep(0.05)
        assert not shared_session.closed
    finally:
        shared_session._loop = running_loop
        other_loop.close()
        await shared_session.close()


# ---------------------------------------------------------------------------
# Recycled-session leak tests (#24230)
# ---------------------------------------------------------------------------


async def _new_session() -> aiohttp.ClientSession:
    return aiohttp.ClientSession()


def _make_session_on_dead_loop() -> aiohttp.ClientSession:
    """Create a ClientSession bound to an event loop that is then closed.

    Runs in a worker thread: the caller may already be inside a running
    event loop, where a nested run_until_complete is forbidden.
    """
    import threading

    result: dict = {}

    def build() -> None:
        loop = asyncio.new_event_loop()
        try:
            result["session"] = loop.run_until_complete(_new_session())
        finally:
            loop.close()

    thread = threading.Thread(target=build)
    thread.start()
    thread.join(5)
    return result["session"]


def _flaky_get_running_loop_factory():
    """get_running_loop stand-in that fails once, then delegates.

    Reproduces #24230: a transient loop-inspection failure sends
    get_valid_client_session into its (RuntimeError, AttributeError)
    fallback branch.
    """
    real_get_running_loop = asyncio.get_running_loop
    calls = {"count": 0}

    def flaky():
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("simulated loop inspection failure")
        return real_get_running_loop()

    return flaky


@pytest.mark.asyncio
async def test_fallback_recreate_closes_previous_session():
    """
    Regression test for #24230: when loop inspection fails and the fallback
    branch recreates the session, the replaced session must still be closed -
    not silently abandoned to the garbage collector.
    """
    from unittest.mock import patch

    old_session = aiohttp.ClientSession()
    transport = LiteLLMAiohttpTransport(client=lambda: aiohttp.ClientSession())
    transport.client = old_session

    with patch(
        "litellm.llms.custom_httpx.aiohttp_transport.asyncio.get_running_loop",
        side_effect=_flaky_get_running_loop_factory(),
    ):
        new_session = transport.get_valid_client_session()

    try:
        assert new_session is not old_session
        for _ in range(3):
            await asyncio.sleep(0)
        assert old_session.closed, "replaced session must be closed, not leaked"
    finally:
        await new_session.close()
        if not old_session.closed:
            await old_session.close()


@pytest.mark.asyncio
async def test_replaced_session_emits_no_unclosed_warnings():
    """
    Regression test for #24230: a session replaced by the fallback branch must
    not surface "Unclosed client session" / "Unclosed connector" warnings when
    the garbage collector finalizes it.
    """
    import gc
    import warnings as warnings_mod
    from unittest.mock import patch

    old_session = aiohttp.ClientSession()
    transport = LiteLLMAiohttpTransport(client=lambda: aiohttp.ClientSession())
    transport.client = old_session

    with patch(
        "litellm.llms.custom_httpx.aiohttp_transport.asyncio.get_running_loop",
        side_effect=_flaky_get_running_loop_factory(),
    ):
        new_session = transport.get_valid_client_session()

    try:
        for _ in range(3):
            await asyncio.sleep(0)

        del old_session
        with warnings_mod.catch_warnings(record=True) as caught:
            warnings_mod.simplefilter("always")
            gc.collect()

        unclosed = [
            str(w.message)
            for w in caught
            if "Unclosed client session" in str(w.message) or "Unclosed connector" in str(w.message)
        ]
        assert not unclosed, f"leaked session warnings: {unclosed}"
    finally:
        await new_session.close()


@pytest.mark.asyncio
async def test_dead_loop_session_closed_synchronously_on_recycle():
    """
    Regression test for #24230: a session whose event loop is already closed
    cannot run an async close anywhere. Recycling it must dispose of it
    deterministically, the session reads closed as soon as the recycle
    returns, so no finalizer warning window remains.
    """
    old_session = _make_session_on_dead_loop()
    transport = LiteLLMAiohttpTransport(client=lambda: aiohttp.ClientSession())
    transport.client = old_session

    new_session = transport.get_valid_client_session()

    try:
        assert new_session is not old_session
        assert old_session.closed, "session from a closed loop must be disposed synchronously at recycle"
    finally:
        await new_session.close()


@pytest.mark.asyncio
async def test_close_task_strongly_referenced_until_done():
    """
    Regression test for #24230: scheduled session-close tasks must be strongly
    referenced (and pruned on completion) so they cannot be garbage-collected
    before they run.
    """
    old_session = aiohttp.ClientSession()
    transport = LiteLLMAiohttpTransport(client=lambda: aiohttp.ClientSession())

    transport._close_recycled_session(old_session)

    assert LiteLLMAiohttpTransport._background_close_tasks, "close task must be strongly referenced while pending"
    for _ in range(5):
        await asyncio.sleep(0)
    assert old_session.closed
    assert not LiteLLMAiohttpTransport._background_close_tasks, "completed close tasks must be pruned from the registry"


@pytest.mark.asyncio
async def test_session_from_other_running_loop_closed_threadsafe():
    """
    Regression test for #24230: a session that belongs to a loop still running
    in another thread must be closed on its own loop (thread-safe), not driven
    from the current loop.
    """
    import threading
    import time

    ready = threading.Event()
    holder: dict = {}

    def worker() -> None:
        loop = asyncio.new_event_loop()
        holder["loop"] = loop

        async def make() -> None:
            holder["session"] = aiohttp.ClientSession()

        loop.run_until_complete(make())
        ready.set()
        loop.run_forever()
        loop.close()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    assert ready.wait(5), "worker loop failed to start"

    transport = LiteLLMAiohttpTransport(client=lambda: aiohttp.ClientSession())
    transport.client = holder["session"]

    new_session = transport.get_valid_client_session()

    try:
        deadline = time.monotonic() + 5
        while not holder["session"].closed and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert holder["session"].closed, "foreign-loop session was never closed"
    finally:
        holder["loop"].call_soon_threadsafe(holder["loop"].stop)
        thread.join(5)
        await new_session.close()


def test_threadsafe_close_done_callback_tolerates_cancelled_future():
    """
    Regression test for #24230 (review finding): when the foreign loop stops
    before the handed-off close coroutine runs, asyncio cancels the
    concurrent.futures.Future. The done-callback must return quietly instead
    of letting future.exception() raise CancelledError (a BaseException that
    escapes _invoke_callbacks and crashes the foreign loop's thread).
    """
    future: "concurrent.futures.Future[None]" = concurrent.futures.Future()
    future.cancel()

    assert LiteLLMAiohttpTransport._on_threadsafe_close_done(future) is None


@pytest.mark.asyncio
async def test_session_closed_retry_does_not_close_concurrent_replacement():
    """
    Regression test for #24230 (review finding): when the "Session is closed"
    retry fires, the handler must dispose the session that actually faulted,
    not self.client - a concurrent task may already have replaced self.client
    with a healthy session, which must stay open.
    """
    from unittest.mock import patch

    faulted_session = aiohttp.ClientSession()
    healthy_replacement = aiohttp.ClientSession()
    transport = LiteLLMAiohttpTransport(client=lambda: aiohttp.ClientSession())
    transport.client = faulted_session

    calls = {"n": 0}

    async def fake_make_request(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            # simulate a concurrent task replacing the shared session between
            # the failed await and the exception handler
            transport.client = healthy_replacement
            raise RuntimeError("Session is closed")
        raise StopAsyncIteration("stop after retry dispatch")

    with patch.object(transport, "_make_aiohttp_request", side_effect=fake_make_request):
        with pytest.raises(StopAsyncIteration):
            await transport.handle_async_request(httpx.Request("GET", "http://example.com"))

    try:
        assert not healthy_replacement.closed, "concurrent replacement session must not be closed by the retry handler"
        for _ in range(3):
            await asyncio.sleep(0)
        assert faulted_session.closed, "the faulted session must be disposed"
    finally:
        await faulted_session.close()
        await healthy_replacement.close()
        new_session = transport.client
        if isinstance(new_session, aiohttp.ClientSession):
            await new_session.close()


@pytest.mark.asyncio
async def test_stopped_loop_session_disposed_synchronously_on_recycle():
    """
    Regression test for #24230 (review finding): a session whose loop is
    stopped but not yet closed cannot safely run an async close on another
    loop, and nothing will ever process a close handed to the stopped loop.
    Recycling must dispose it synchronously, like the closed-loop case.
    """
    import threading

    result: dict = {}

    def build() -> None:
        loop = asyncio.new_event_loop()

        async def make() -> None:
            result["session"] = aiohttp.ClientSession()

        loop.run_until_complete(make())
        result["loop"] = loop  # stopped, deliberately NOT closed

    thread = threading.Thread(target=build)
    thread.start()
    thread.join(5)

    old_session = result["session"]
    transport = LiteLLMAiohttpTransport(client=lambda: aiohttp.ClientSession())
    transport.client = old_session

    new_session = transport.get_valid_client_session()

    try:
        assert new_session is not old_session
        assert old_session.closed, "session from a stopped (not yet closed) loop must be disposed synchronously"
    finally:
        await new_session.close()
        result["loop"].close()


class _CancellingResolver(aiohttp.abc.AbstractResolver):
    """Cancels the given task (or, by default, aiohttp's shielded DNS child task) mid-lookup."""

    def __init__(self, task_to_cancel: "asyncio.Task[object] | None" = None):
        self._task_to_cancel: Final = task_to_cancel

    async def resolve(
        self, host: str, port: int = 0, family: socket.AddressFamily = socket.AF_INET
    ) -> list[aiohttp.abc.ResolveResult]:
        target: Final = self._task_to_cancel or asyncio.current_task()
        assert target is not None
        target.cancel()
        await asyncio.sleep(0)
        raise OSError("resolver finished after the task was cancelled")

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="Task.cancelling() is needed to tell the two cancellations apart"
)
async def test_internal_dns_cancellation_maps_to_connect_error():
    """A CancelledError the request task never asked for must surface as a mapped httpx transport error."""
    session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(resolver=_CancellingResolver()))
    transport = LiteLLMAiohttpTransport(client=session)
    try:
        with pytest.raises(httpx.ConnectError):
            await transport.handle_async_request(httpx.Request("GET", "http://example.invalid/"))
        current = asyncio.current_task()
        assert current is not None and current.cancelling() == 0
    finally:
        await transport.aclose()


@pytest.mark.asyncio
async def test_genuine_request_cancellation_still_propagates():
    """Cancelling the request task itself (client disconnect, shutdown) must still propagate unmapped."""
    current = asyncio.current_task()
    assert current is not None
    session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(resolver=_CancellingResolver(current)))
    transport = LiteLLMAiohttpTransport(client=session)
    try:
        with pytest.raises(asyncio.CancelledError):
            await transport.handle_async_request(httpx.Request("GET", "http://example.invalid/"))
    finally:
        if sys.version_info >= (3, 11):
            current.uncancel()
        await transport.aclose()


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)

@pytest.fixture(scope="function")
def setup_and_teardown():
    """
    This fixture reloads litellm before every function. To speed up testing by removing callbacks being chained.
    """
    importlib.reload(litellm)
    loop = asyncio.get_event_loop_policy().new_event_loop()
    asyncio.set_event_loop(loop)
    yield
    loop.close()
    asyncio.set_event_loop(None)

def _closed_local_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]

@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
async def test_client_session_helper() -> None:
    transport: Final = AsyncHTTPHandler.create_aiohttp_transport()
    assert isinstance(transport, LiteLLMAiohttpTransport)
    session1: Final = transport.get_valid_client_session()
    assert isinstance(session1, ClientSession)
    assert session1.closed is False
    assert getattr(session1, "_loop") is asyncio.get_running_loop()
    session2: Final = transport.get_valid_client_session()
    assert session2 is session1
    await session1.close()

@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
async def test_event_loop_robustness() -> None:
    transport: Final = AsyncHTTPHandler.create_aiohttp_transport()
    session: Final = transport.get_valid_client_session()
    assert isinstance(session, ClientSession)
    await session.close()
    session_after_close: Final = transport.get_valid_client_session()
    assert isinstance(session_after_close, ClientSession)
    assert session_after_close is not session
    assert session_after_close.closed is False
    transport.client = lambda: ClientSession()
    session_after_factory: Final = transport.get_valid_client_session()
    assert isinstance(session_after_factory, ClientSession)
    assert session_after_factory is not session_after_close
    assert session_after_factory.closed is False
    assert transport.client is session_after_factory
    await session_after_close.close()
    await session_after_factory.close()

@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize(("ssl_verify", "expected_ssl"), [(False, False), (None, True)])
async def test_refused_connection_maps_to_httpx_connect_error(
    ssl_verify: bool | None, expected_ssl: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    transport: Final = AsyncHTTPHandler.create_aiohttp_transport(ssl_verify=ssl_verify)
    port: Final = _closed_local_port()
    request: Final = httpx.Request("GET", f"https://127.0.0.1:{port}/")
    try:
        with pytest.raises(httpx.ConnectError) as raised:
            await transport.handle_async_request(request)
    finally:
        await transport.get_valid_client_session().close()
    cause: Final = raised.value.__cause__
    assert isinstance(cause, aiohttp_aiohttp_handler.ClientConnectorError)
    assert cause.ssl is expected_ssl
    assert (cause.host, cause.port) == ("127.0.0.1", port)


class _MovingHostResolver(aiohttp.abc.AbstractResolver):
    """Answers each lookup with the next port in ``ports`` on 127.0.0.1, like a host whose address changes."""

    def __init__(self, ports: tuple[int, ...]):
        self._ports: Final = iter(ports)
        self.lookups = 0

    async def resolve(
        self, host: str, port: int = 0, family: socket.AddressFamily = socket.AF_INET
    ) -> list[aiohttp.abc.ResolveResult]:
        self.lookups += 1
        return [
            {
                "hostname": host,
                "host": "127.0.0.1",
                "port": next(self._ports),
                "family": socket.AF_INET,
                "proto": 0,
                "flags": 0,
            }
        ]

    async def close(self) -> None:
        return None


async def _answer_ok(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    await reader.readuntil(b"\r\n\r\n")
    writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
    await writer.drain()
    writer.close()


@asynccontextmanager
async def _transport_resolving_through(resolver: aiohttp.abc.AbstractResolver):
    session: Final = aiohttp.ClientSession(connector=aiohttp.TCPConnector(resolver=resolver, ttl_dns_cache=300))
    transport: Final = LiteLLMAiohttpTransport(client=session)
    try:
        yield transport
    finally:
        await transport.aclose()


@pytest.mark.asyncio
async def test_a_refused_connect_makes_the_next_request_resolve_the_host_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_PROXY", "backend.test")
    monkeypatch.setenv("no_proxy", "backend.test")
    server: Final = await asyncio.start_server(_answer_ok, "127.0.0.1", 0)
    live_port: Final[int] = server.sockets[0].getsockname()[1]
    resolver: Final = _MovingHostResolver((_closed_local_port(), live_port))
    try:
        async with _transport_resolving_through(resolver) as transport:
            with pytest.raises(httpx.ConnectError):
                await transport.handle_async_request(httpx.Request("GET", "http://backend.test/"))
            response: Final = await transport.handle_async_request(httpx.Request("GET", "http://backend.test/"))
            await response.aread()
    finally:
        server.close()
        await server.wait_closed()

    assert response.status_code == 200
    assert resolver.lookups == 2


@pytest.mark.asyncio
async def test_a_host_that_answers_keeps_its_cached_address(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_PROXY", "backend.test")
    monkeypatch.setenv("no_proxy", "backend.test")
    server: Final = await asyncio.start_server(_answer_ok, "127.0.0.1", 0)
    resolver: Final = _MovingHostResolver((server.sockets[0].getsockname()[1],))
    try:
        async with _transport_resolving_through(resolver) as transport:
            statuses: Final = tuple(
                [
                    (await transport.handle_async_request(httpx.Request("GET", "http://backend.test/"))).status_code
                    for _ in range(2)
                ]
            )
    finally:
        server.close()
        await server.wait_closed()

    assert statuses == (200, 200)
    assert resolver.lookups == 1


@pytest.mark.asyncio
async def test_reset_after_request_is_not_replayed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    received_requests: Final[list[bytes]] = []  # mutable-ok: local server captures requests

    async def reset_after_request(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        headers: Final = await reader.readuntil(b"\r\n\r\n")
        content_length: Final = next(
            (
                int(header.split(b":", 1)[1])
                for header in headers.split(b"\r\n")
                if header.lower().startswith(b"content-length:")
            ),
            0,
        )
        await reader.readexactly(content_length)
        received_requests.append(headers)
        transport_socket: Final = writer.get_extra_info("socket")
        assert transport_socket is not None
        transport_socket.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        writer.transport.abort()

    server: Final = await asyncio.start_server(reset_after_request, "127.0.0.1", 0)
    port: Final = server.sockets[0].getsockname()[1]
    handler: Final = AsyncHTTPHandler()
    try:
        async with server:
            with pytest.raises(httpx.ReadError):
                await handler.post(f"http://127.0.0.1:{port}/", content=b'{"a":1}')

            assert len(received_requests) == 1
    finally:
        await handler.close()


async def _new_session() -> aiohttp.ClientSession:
    return aiohttp.ClientSession()


async def _until_closed(session: aiohttp.ClientSession) -> None:
    while not session.closed:
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_a_collected_transport_closes_the_session_it_owns():
    """An SDK client evicted from the cache is collected long before the closer's grace window ends."""
    session = aiohttp.ClientSession()
    transport = LiteLLMAiohttpTransport(client=session)

    del transport
    gc.collect()
    await asyncio.gather(*LiteLLMAiohttpTransport._background_close_tasks)

    assert session.closed, "the owned session outlived the transport that was collected before closing it"


class _SelfReferencingHolder:
    def __init__(self, transport: LiteLLMAiohttpTransport) -> None:
        self.transport = transport
        self.itself = self


def _transport_handed_an_owned_session() -> LiteLLMAiohttpTransport:
    return LiteLLMAiohttpTransport(client=aiohttp.ClientSession())


def _transport_that_built_its_session_from_a_factory() -> LiteLLMAiohttpTransport:
    transport: Final = LiteLLMAiohttpTransport(client=aiohttp.ClientSession)
    transport.get_valid_client_session()
    return transport


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "build_transport",
    [_transport_handed_an_owned_session, _transport_that_built_its_session_from_a_factory],
)
async def test_a_transport_freed_by_the_cycle_collector_closes_its_session_without_an_unclosed_report(
    build_transport: Callable[[], LiteLLMAiohttpTransport],
):
    """OpenAI SDK clients cache resource objects that point back at them, so an evicted client is cyclic garbage."""
    loop: Final = asyncio.get_running_loop()
    previous_handler: Final = loop.get_exception_handler()
    reports: Final[list[object]] = []  # mutable-ok: collects exception handler reports
    loop.set_exception_handler(lambda _loop, context: reports.append(context))
    try:
        holder = _SelfReferencingHolder(build_transport())
        session = holder.transport.client
        assert isinstance(session, aiohttp.ClientSession)
        connector: Final = session.connector
        assert connector is not None
        del holder, session

        gc.collect()
        await asyncio.gather(*LiteLLMAiohttpTransport._background_close_tasks)
        gc.collect()

        assert reports == [], reports
        assert connector.closed, "the session owned by the collected transport was never closed"
    finally:
        loop.set_exception_handler(previous_handler)


@pytest.mark.asyncio
async def test_a_replaced_session_is_freed_while_its_transport_is_still_alive():
    transport: Final = LiteLLMAiohttpTransport(client=aiohttp.ClientSession)
    replaced = transport.get_valid_client_session()
    await replaced.close()
    current: Final = transport.get_valid_client_session()
    replaced_ref: Final = weakref.ref(replaced)
    del replaced
    try:
        gc.collect()

        assert transport.client is current
        assert replaced_ref() is None, "the transport kept a session it already replaced alive"
    finally:
        await current.close()


@pytest.mark.asyncio
async def test_a_collected_transport_leaves_a_shared_session_open():
    session = aiohttp.ClientSession()
    try:
        transport = LiteLLMAiohttpTransport(client=session, owns_session=False)

        del transport
        gc.collect()
        await asyncio.gather(*LiteLLMAiohttpTransport._background_close_tasks)

        assert not session.closed, "a transport closed a session it does not own"
    finally:
        await session.close()


def test_a_transport_collected_after_its_loop_closed_still_closes_its_session(caplog: pytest.LogCaptureFixture):
    """asyncio.run() closes the loop the session lives on before the evicted client is collected."""
    loop = asyncio.new_event_loop()
    session = loop.run_until_complete(_new_session())
    loop.close()
    transport = LiteLLMAiohttpTransport(client=session)

    del transport
    gc.collect()

    assert session.closed, "the owned session stayed open after its transport was collected on a closed loop"
    del session
    gc.collect()
    assert "Unclosed client session" not in caplog.text, caplog.text


def test_a_transport_collected_while_its_loop_runs_elsewhere_closes_its_session_on_that_loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    session = asyncio.run_coroutine_threadsafe(_new_session(), loop).result(timeout=10)
    transport = LiteLLMAiohttpTransport(client=session)
    try:
        del transport
        gc.collect()
        asyncio.run_coroutine_threadsafe(_until_closed(session), loop).result(timeout=10)

        assert session.closed, "the owned session stayed open after its transport was collected from another thread"
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=10)
        loop.close()


@pytest.mark.asyncio
async def test_a_stream_keeps_reading_after_the_client_that_opened_it_is_collected():
    from aiohttp import web

    release: Final = asyncio.Event()
    body: Final = tuple(f"chunk{i}\n".encode() for i in range(4))

    async def handler(request: web.Request) -> web.StreamResponse:
        response: Final = web.StreamResponse()
        await response.prepare(request)
        await response.write(body[0])
        await release.wait()
        for chunk in body[1:]:
            await response.write(chunk)
        await response.write_eof()
        return response

    app: Final = web.Application()
    app.router.add_get("/stream", handler)
    runner: Final = web.AppRunner(app)
    await runner.setup()
    sock: Final = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port: Final[int] = sock.getsockname()[1]
    await web.SockSite(runner, sock).start()

    transport: Final = LiteLLMAiohttpTransport(client=aiohttp.ClientSession)
    client: Final = httpx.AsyncClient(transport=transport)
    transport_ref: Final = weakref.ref(transport)
    try:
        response: Final = await client.send(client.build_request("GET", f"http://127.0.0.1:{port}/stream"), stream=True)
        session: Final = transport.client
        assert isinstance(session, aiohttp.ClientSession)
        chunks: Final = response.aiter_bytes()
        first: Final = await chunks.__anext__()

        del client, transport
        gc.collect()
        await asyncio.gather(*LiteLLMAiohttpTransport._background_close_tasks)
        release.set()

        rest: Final = [chunk async for chunk in chunks]
        assert first + b"".join(rest) == b"".join(body), (first, rest)
        assert not session.closed, "the session was closed under a stream that was still being read"

        del response, chunks
        gc.collect()
        await asyncio.gather(*LiteLLMAiohttpTransport._background_close_tasks)
        assert transport_ref() is None, "the finished stream kept the transport alive"
        assert session.closed, "the owned session stayed open after its last stream finished"
    finally:
        await runner.cleanup()


def _self_signed_server_context(directory: Path) -> ssl.SSLContext:
    key: Final = ec.generate_private_key(ec.SECP256R1())
    name: Final = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    cert: Final = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc))
        .not_valid_after(datetime.datetime(2027, 1, 1, tzinfo=datetime.timezone.utc))
        .sign(key, hashes.SHA256())
    )
    cert_path: Final = directory / "cert.pem"
    key_path: Final = directory / "key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    context: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert_path, key_path)
    return context


def _endless_body_handler(peer_dropped: threading.Event) -> type[BaseHTTPRequestHandler]:
    chunk: Final = b"4000\r\n" + b"x" * 0x4000 + b"\r\n"

    class EndlessBody(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                while True:
                    self.wfile.write(chunk)
            except OSError:
                peer_dropped.set()

    return EndlessBody


async def _close_by_ending_iteration(stream: AiohttpResponseStream) -> None:
    chunks: Final = aiter(stream)
    await anext(chunks)
    await aclose_if_supported(chunks)


async def _close_by_stream_aclose(stream: AiohttpResponseStream) -> None:
    await anext(aiter(stream))
    await stream.aclose()


@pytest.mark.parametrize("close_stream", [_close_by_ending_iteration, _close_by_stream_aclose])
def test_closing_a_tls_stream_mid_body_on_uvloop_drops_the_connection_at_once(
    tmp_path: Path, close_stream: Callable[[AiohttpResponseStream], Awaitable[None]]
) -> None:
    peer_dropped: Final = threading.Event()
    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), _endless_body_handler(peer_dropped))
    server.socket = _self_signed_server_context(tmp_path).wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    async def scenario() -> bool:
        session: Final = aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=False))
        try:
            response: Final = await session.get(f"https://127.0.0.1:{server.server_port}/")
            await close_stream(AiohttpResponseStream(response))
            return await asyncio.to_thread(peer_dropped.wait, 5)
        finally:
            await session.close()

    try:
        assert uvloop.run(scenario()), "the closed stream kept reading the server's body"
    finally:
        server.shutdown()
        server.server_close()
