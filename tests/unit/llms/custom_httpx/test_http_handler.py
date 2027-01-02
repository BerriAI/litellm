import asyncio
import gc
import json
import logging
import os
import pathlib
import ssl
import threading
import weakref
from collections.abc import AsyncIterator, Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import Context
from typing import Final
from unittest.mock import MagicMock, patch

import anyio
import certifi
import httpx
import pytest
import respx
from aiohttp import ClientResponse, ClientSession, RequestInfo, TCPConnector
from aiohttp.tracing import Trace
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.exceptions import Timeout as LitellmTimeout
from litellm.llms.base_llm.auth.token_exchange import JwtBearerTokenExchangeEngine, default_token_exchange_engine
from litellm.llms.base_llm.auth.types import MintedToken, TokenExchangeSpec
from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport
from litellm.llms.custom_httpx.http_handler import (
    _CLIENT_REFCOUNT_WHEN_HANDLER_IS_SOLE_REFERRER,
    _STREAMING_ERROR_BODY_READ_TIMEOUT_SECONDS,
    _prepare_request_data_and_content,
    AsyncHTTPHandler,
    HTTPHandler,
    HTTPResponseLimitError,
    MaskedHTTPStatusError,
    get_httpx_client,
    get_shared_realtime_ssl_context,
    get_ssl_configuration,
    realtime_ssl_for_url,
)
from litellm.types.llms.custom_http import VerifyTypes


@pytest.mark.asyncio
async def test_async_post_streaming_status_error_should_not_wait_forever_for_body(
    monkeypatch,
):
    """
    Vertex Anthropic streamRawPredict can return a pre-stream 4xx where the
    streamed error body never terminates. The handler must still surface the
    status promptly instead of blocking the downstream client.
    """

    class HangingErrorStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.Event().wait()
            if False:
                yield b""

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            request=request,
            headers={"content-type": "application/json"},
            stream=HangingErrorStream(),
        )

    monkeypatch.setattr(
        "litellm.llms.custom_httpx.http_handler._STREAMING_ERROR_BODY_READ_TIMEOUT_SECONDS",
        0.01,
    )

    litellm_handler = AsyncHTTPHandler()
    await litellm_handler.client.aclose()
    litellm_handler.client = httpx.AsyncClient(transport=httpx.MockTransport(mock_handler))
    try:
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            await asyncio.wait_for(
                litellm_handler.post(
                    "https://vertex.example/streamRawPredict",
                    stream=True,
                ),
                timeout=_STREAMING_ERROR_BODY_READ_TIMEOUT_SECONDS / 2,
            )

        assert exc_info.value.status_code == 400
        assert exc_info.value.response.status_code == 400
    finally:
        await litellm_handler.close()


def test_sync_post_streaming_status_error_should_not_wait_forever_for_body(
    monkeypatch,
):
    """
    Keep the sync streaming error path aligned with the async path so a
    non-terminating streamed error body cannot block a worker thread forever.
    """

    class HangingSyncErrorStream(httpx.SyncByteStream):
        def __init__(self):
            self.closed_event = threading.Event()

        def __iter__(self):
            self.closed_event.wait()
            if False:
                yield b""

        def close(self):
            self.closed_event.set()

    def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            request=request,
            headers={"content-type": "application/json"},
            stream=HangingSyncErrorStream(),
        )

    monkeypatch.setattr(
        "litellm.llms.custom_httpx.http_handler._STREAMING_ERROR_BODY_READ_TIMEOUT_SECONDS",
        0.01,
    )

    litellm_handler = HTTPHandler()
    litellm_handler.client.close()
    litellm_handler.client = httpx.Client(transport=httpx.MockTransport(mock_handler))
    try:
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            litellm_handler.post(
                "https://vertex.example/streamRawPredict",
                stream=True,
            )

        assert exc_info.value.status_code == 400
        assert exc_info.value.response.status_code == 400
    finally:
        litellm_handler.close()


@pytest.mark.asyncio
async def test_ssl_security_level(monkeypatch):
    # Ensure aiohttp transport is enabled for this test
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", False)

    with patch.dict(os.environ, clear=True):
        # Set environment variable for SSL security level
        monkeypatch.setenv("SSL_SECURITY_LEVEL", "DEFAULT@SECLEVEL=1")

        # Create async client with SSL verification disabled to isolate SSL context testing
        client = AsyncHTTPHandler()

        try:
            # Get the transport (should be LiteLLMAiohttpTransport)
            transport = client.client._transport
            assert isinstance(transport, LiteLLMAiohttpTransport)

            # Get the aiohttp ClientSession
            client_session = transport.get_valid_client_session()

            # Get the connector from the session
            connector = client_session.connector
            assert isinstance(connector, TCPConnector)

            # Get the SSL context from the connector
            ssl_context = connector._ssl

            # Verify that the SSL context exists and has the correct cipher string
            assert isinstance(ssl_context, ssl.SSLContext)
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_force_ipv4_transport(monkeypatch: pytest.MonkeyPatch):
    """Test transport creation with force_ipv4 enabled"""
    monkeypatch.setattr(litellm, "force_ipv4", True)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    transport = AsyncHTTPHandler.create_async_transport()

    # Should get an AsyncHTTPTransport (no real HTTP call — avoids CI hangs)
    assert isinstance(transport, httpx.AsyncHTTPTransport)


@pytest.mark.asyncio
async def test_aiohttp_disabled_transport(monkeypatch: pytest.MonkeyPatch):
    """Test transport creation with aiohttp disabled"""
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "force_ipv4", False)

    transport = AsyncHTTPHandler.create_async_transport()

    # Should get None when both aiohttp is disabled and force_ipv4 is False
    assert transport is None


@pytest.mark.asyncio
async def test_ssl_verification_with_aiohttp_transport(monkeypatch: pytest.MonkeyPatch):
    """
    Test aiohttp respects ssl_verify=False

    We validate that the ssl settings for a litellm transport match what a ssl verify=False aiohttp client would have.

    """
    import aiohttp

    # Ensure aiohttp transport is enabled for this test
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", False)

    litellm_async_client = AsyncHTTPHandler(ssl_verify=False)

    try:
        transport = litellm_async_client.client._transport
        assert isinstance(transport, LiteLLMAiohttpTransport)
        transport_connector = transport.get_valid_client_session().connector
        assert isinstance(transport_connector, TCPConnector)

        aiohttp_session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=False))
        try:
            aiohttp_connector = aiohttp_session.connector
            assert isinstance(aiohttp_connector, aiohttp.TCPConnector)

            # assert both litellm transport and aiohttp session have ssl_verify=False
            assert transport_connector._ssl == aiohttp_connector._ssl
        finally:
            await aiohttp_session.close()
    finally:
        await litellm_async_client.close()


@pytest.mark.asyncio
async def test_ssl_verification_with_shared_session(monkeypatch: pytest.MonkeyPatch):
    """
    Test that ssl_verify=False is respected even with shared sessions.

    This was a bug where shared sessions bypassed SSL configuration because
    create_aiohttp_transport returned immediately without passing ssl_verify
    to the LiteLLMAiohttpTransport constructor.

    The fix stores ssl_verify in the transport and passes it per-request.
    """
    import aiohttp

    # Ensure aiohttp transport is enabled for this test
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", False)

    shared_session = aiohttp.ClientSession()

    try:
        # Create transport with shared session and ssl_verify=False
        transport = AsyncHTTPHandler.create_aiohttp_transport(
            ssl_verify=False,
            shared_session=shared_session,
        )

        # Verify the transport uses the shared session
        assert transport.client is shared_session

        # Verify the SSL setting is stored in the transport for per-request use
        assert transport._ssl_verify is False
    finally:
        await shared_session.close()


@pytest.mark.asyncio
async def test_ssl_context_with_shared_session(monkeypatch: pytest.MonkeyPatch):
    """
    Test that ssl_context is respected even with shared sessions.
    """
    import aiohttp

    # Ensure aiohttp transport is enabled for this test
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", False)

    custom_ssl_context = ssl.create_default_context()

    # Create a shared session
    shared_session = aiohttp.ClientSession()

    try:
        # Create transport with shared session and custom ssl_context
        transport = AsyncHTTPHandler.create_aiohttp_transport(
            ssl_context=custom_ssl_context,
            shared_session=shared_session,
        )

        # Verify the transport uses the shared session
        assert transport.client is shared_session

        # Verify the SSL context is stored in the transport for per-request use
        assert transport._ssl_verify is custom_ssl_context
    finally:
        await shared_session.close()


def test_get_ssl_configuration():
    """Test that get_ssl_configuration() returns a proper SSL context with certifi CA bundle
    when no environment variables are set."""
    from litellm.llms.custom_httpx.http_handler import _ssl_context_cache

    # Clear cache to ensure ssl.create_default_context is called
    _ssl_context_cache.clear()

    with patch.dict(os.environ, clear=True):
        with patch("ssl.create_default_context") as mock_create_context:
            # Mock the return value
            mock_ssl_context = MagicMock(spec=ssl.SSLContext)
            mock_ssl_context.set_ciphers = MagicMock()
            mock_ssl_context.minimum_version = ssl.TLSVersion.TLSv1_2
            mock_create_context.return_value = mock_ssl_context

            # Call the static method
            result = get_ssl_configuration()

            # Verify ssl.create_default_context was called with certifi's CA file
            expected_ca_file = certifi.where()
            mock_create_context.assert_called_once_with(cafile=expected_ca_file)

            # Verify it returns the mocked SSL context
            assert result == mock_ssl_context


def test_get_ssl_configuration_integration():
    """Integration test that _get_ssl_context() returns a working SSL context"""
    # Call the static method without mocking
    ssl_context = get_ssl_configuration()

    # Verify it returns an SSLContext instance
    assert isinstance(ssl_context, ssl.SSLContext)

    # Verify it has basic SSL context properties
    assert ssl_context.protocol is not None
    assert ssl_context.verify_mode is not None


def _offered_ciphers(context: bool | str | ssl.SSLContext) -> tuple[tuple[str, str, str, str | None], ...]:
    assert isinstance(context, ssl.SSLContext)
    return tuple(
        (cipher["name"], cipher["protocol"], cipher["kea"], cipher["symmetric"]) for cipher in context.get_ciphers()
    )


def _kept_in_fips_mode(cipher: tuple[str, str, str, str | None]) -> bool:
    _, protocol, kea, symmetric = cipher
    return kea != "kx-rsa" and (protocol, symmetric) != ("TLSv1.2", "chacha20-poly1305")


def _use_ssl_security_level(monkeypatch: pytest.MonkeyPatch, ssl_security_level: str | None) -> None:
    from litellm.llms.custom_httpx.http_handler import _ssl_context_cache

    _ssl_context_cache.clear()
    for name in ("SSL_SECURITY_LEVEL", "SSL_ECDH_CURVE", "SSL_CERT_FILE", "SSL_VERIFY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "ssl_security_level", ssl_security_level)


def _fake_fips_openssl(monkeypatch: pytest.MonkeyPatch) -> None:
    import _hashlib

    from cryptography.hazmat.bindings._rust import openssl as rust_openssl

    monkeypatch.setattr(_hashlib, "get_fips_mode", lambda: 1)
    monkeypatch.setattr(
        _hashlib, "scrypt", MagicMock(side_effect=ValueError("[digital envelope routines] unsupported"))
    )
    monkeypatch.setattr(rust_openssl, "is_fips_enabled", lambda: True)
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-" + bytes(range(32)).hex())


@pytest.mark.parametrize(
    "ssl_security_level",
    [None, "AES256-GCM-SHA384:ECDHE-RSA-CHACHA20-POLY1305:ECDHE-RSA-AES256-GCM-SHA384"],
    ids=["default-cipher-list", "ssl-security-level"],
)
def test_fips_mode_drops_rsa_key_exchange_and_tls_1_2_chacha20_from_the_outbound_cipher_list(
    monkeypatch: pytest.MonkeyPatch, ssl_security_level: str | None
) -> None:
    from litellm.constants import DEFAULT_SSL_CIPHERS
    from litellm.llms.custom_httpx.http_handler import _ssl_context_cache
    from tests.unit.proxy.conftest import start_as_fips_build

    _use_ssl_security_level(monkeypatch, ssl_security_level)
    configured: Final = ssl.create_default_context()
    configured.set_ciphers(ssl_security_level or DEFAULT_SSL_CIPHERS)

    # A client built while the config loads holds its context from before FIPS mode is enforced
    held: Final = get_ssl_configuration()
    standard: Final = _offered_ciphers(held)
    _fake_fips_openssl(monkeypatch)
    start_as_fips_build(monkeypatch, True)
    try:
        held_in_fips: Final = _offered_ciphers(held)
        new_in_fips: Final = _offered_ciphers(get_ssl_configuration(http2=True))
    finally:
        start_as_fips_build(monkeypatch, False)
    held_after_fips: Final = _offered_ciphers(held)
    _ssl_context_cache.clear()

    assert standard == _offered_ciphers(configured)
    kept_in_fips: Final = tuple(filter(_kept_in_fips_mode, standard))
    assert held_in_fips == kept_in_fips
    assert new_in_fips == kept_in_fips
    assert held_after_fips == standard


@pytest.mark.parametrize("excluded_suites", ["kRSA", "CHACHA20"])
def test_fips_mode_offers_only_tls_1_3_when_the_cipher_list_has_only_excluded_tls_1_2_suites(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    excluded_suites: str,
) -> None:
    from litellm.llms.custom_httpx.http_handler import _ssl_context_cache
    from litellm.proxy.common_utils.fips import fips_mode_active
    from tests.unit.proxy.conftest import start_as_fips_build

    excluded: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    try:
        excluded.set_ciphers(excluded_suites)
    except ssl.SSLError:
        pytest.skip(f"this OpenSSL has no {excluded_suites} suites")
    _use_ssl_security_level(
        monkeypatch,
        ":".join(cipher["name"] for cipher in excluded.get_ciphers() if cipher["protocol"] != "TLSv1.3"),
    )
    held: Final = get_ssl_configuration()
    assert isinstance(held, ssl.SSLContext)
    _fake_fips_openssl(monkeypatch)
    caplog.set_level(logging.WARNING, logger="LiteLLM")
    start_as_fips_build(monkeypatch, True)
    try:
        started_in_fips: Final = fips_mode_active()
        new: Final = get_ssl_configuration(http2=True)
        assert isinstance(new, ssl.SSLContext)
        in_fips: Final = (held.minimum_version, new.minimum_version)
    finally:
        start_as_fips_build(monkeypatch, False)
    after_fips: Final = held.minimum_version
    _ssl_context_cache.clear()

    assert started_in_fips is True
    assert in_fips == (ssl.TLSVersion.TLSv1_3, ssl.TLSVersion.TLSv1_3)
    assert after_fips == ssl.TLSVersion.TLSv1_2
    assert any("offers only TLS 1.3" in record.getMessage() for record in caplog.records)


# Session Reuse Tests
class MockClientSession:
    """Mock ClientSession that is not callable"""

    def __init__(self):
        self.closed = False


@pytest.mark.asyncio
async def test_create_aiohttp_transport_with_shared_session():
    """Test that create_aiohttp_transport reuses shared session when provided"""
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    # Create a mock shared session that's not callable
    mock_session = MockClientSession()

    # Test with shared session
    transport = AsyncHTTPHandler.create_aiohttp_transport(
        shared_session=mock_session  # type: ignore
    )

    # Verify the transport uses the shared session directly
    assert transport.client is mock_session
    assert not callable(transport.client)  # Should not be callable


@pytest.mark.asyncio
async def test_shared_session_does_not_resend_writes_at_transport_layer():
    """
    aiohttp resends idempotent methods once on a dropped pooled connection,
    below the handler's no-resend guard. A shared session created outside
    the transport factory must get the same no-resend setting, or a PUT or
    DELETE the upstream already read would reach it twice.
    """
    import aiohttp

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    shared_session = aiohttp.ClientSession()
    try:
        assert shared_session._retry_connection is True
        AsyncHTTPHandler.create_aiohttp_transport(shared_session=shared_session)
        assert shared_session._retry_connection is False
    finally:
        await shared_session.close()


@pytest.mark.asyncio
async def test_async_handler_with_shared_session():
    """Test AsyncHTTPHandler initialization with shared session"""
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    # Create a mock shared session
    mock_session = MockClientSession()

    # Create handler with shared session
    handler = AsyncHTTPHandler(shared_session=mock_session)  # type: ignore

    # Verify the handler was created successfully
    assert handler is not None
    assert handler.client is not None


@pytest.mark.asyncio
async def test_get_async_httpx_client_with_shared_session():
    """Test get_async_httpx_client with shared session"""
    from litellm.llms.custom_httpx.http_handler import (
        AsyncHTTPHandler as AsyncHTTPHandlerReload,
    )
    from litellm.llms.custom_httpx.http_handler import (
        get_async_httpx_client,
    )
    from litellm.types.utils import LlmProviders

    # Create a mock shared session
    mock_session = MockClientSession()

    # Test with shared session
    client = get_async_httpx_client(
        llm_provider=LlmProviders.ANTHROPIC,
        shared_session=mock_session,  # type: ignore
    )

    # Verify the client was created successfully
    assert client is not None
    # Import locally to avoid stale reference after module reload in conftest
    assert isinstance(client, AsyncHTTPHandlerReload)


@pytest.mark.asyncio
async def test_get_async_httpx_client_without_shared_session():
    """Test get_async_httpx_client without shared session (backward compatibility)"""
    from litellm.llms.custom_httpx.http_handler import (
        AsyncHTTPHandler as AsyncHTTPHandlerReload,
    )
    from litellm.llms.custom_httpx.http_handler import (
        get_async_httpx_client,
    )
    from litellm.types.utils import LlmProviders

    # Test without shared session
    client = get_async_httpx_client(llm_provider=LlmProviders.ANTHROPIC, shared_session=None)

    # Verify the client was created successfully
    assert client is not None
    # Import locally to avoid stale reference after module reload in conftest
    assert isinstance(client, AsyncHTTPHandlerReload)


@pytest.mark.asyncio
async def test_session_reuse_chain():
    """Test that session is properly passed through the entire call chain"""
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    # Create a mock shared session
    mock_session = MockClientSession()

    # Test the entire chain
    transport = AsyncHTTPHandler.create_async_transport(
        shared_session=mock_session  # type: ignore
    )

    # Verify the transport was created
    assert transport is not None

    # Test AsyncHTTPHandler creation
    handler = AsyncHTTPHandler(shared_session=mock_session)  # type: ignore
    assert handler is not None


def test_shared_session_parameter_in_acompletion():
    """Test that acompletion function accepts shared_session parameter"""
    import inspect

    from litellm.main import acompletion

    # Get the function signature
    sig = inspect.signature(acompletion)
    params = list(sig.parameters.keys())

    # Verify shared_session parameter exists
    assert "shared_session" in params

    # Verify the parameter type annotation
    shared_session_param = sig.parameters["shared_session"]
    assert "ClientSession" in str(shared_session_param.annotation)


def test_shared_session_parameter_in_completion():
    """Test that completion function accepts shared_session parameter"""
    import inspect

    from litellm.main import completion

    # Get the function signature
    sig = inspect.signature(completion)
    params = list(sig.parameters.keys())

    # Verify shared_session parameter exists
    assert "shared_session" in params

    # Verify the parameter type annotation
    shared_session_param = sig.parameters["shared_session"]
    assert "ClientSession" in str(shared_session_param.annotation)


@pytest.mark.asyncio
async def test_session_reuse_integration():
    """Integration test for session reuse functionality"""
    from litellm.llms.custom_httpx.http_handler import (
        AsyncHTTPHandler as AsyncHTTPHandlerReload,
    )
    from litellm.llms.custom_httpx.http_handler import (
        get_async_httpx_client,
    )
    from litellm.types.utils import LlmProviders

    # Create a mock session
    mock_session = MockClientSession()

    # Create two clients with the same session
    client1 = get_async_httpx_client(
        llm_provider=LlmProviders.ANTHROPIC,
        shared_session=mock_session,  # type: ignore
    )

    client2 = get_async_httpx_client(
        llm_provider=LlmProviders.OPENAI,
        shared_session=mock_session,  # type: ignore
    )

    # Both clients should be created successfully
    assert client1 is not None
    assert client2 is not None

    # Both should be AsyncHTTPHandler instances
    # Import locally to avoid stale reference after module reload in conftest
    assert isinstance(client1, AsyncHTTPHandlerReload)
    assert isinstance(client2, AsyncHTTPHandlerReload)

    # Clean up
    await client1.close()
    await client2.close()


@pytest.mark.asyncio
async def test_get_async_httpx_client_keeps_each_caller_on_its_own_shared_session():
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.types.utils import LlmProviders

    async with ClientSession() as first_session, ClientSession() as second_session:
        first_client: Final = get_async_httpx_client(llm_provider=LlmProviders.GROQ, shared_session=first_session)
        second_client: Final = get_async_httpx_client(llm_provider=LlmProviders.GROQ, shared_session=second_session)
        first_client_again: Final = get_async_httpx_client(llm_provider=LlmProviders.GROQ, shared_session=first_session)

        assert second_client.shared_session is second_session, "second caller was handed the first caller's session"
        assert first_client.shared_session is first_session
        assert first_client_again is first_client, "a repeat call with the same session must reuse its cached client"


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["DISABLE_AIOHTTP_TRANSPORT", "LITELLM_HTTP2"])
async def test_get_async_httpx_client_reuses_httpx_across_shared_sessions(
    monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.types.utils import LlmProviders

    monkeypatch.setenv(setting, "True")
    async with ClientSession() as first_session, ClientSession() as second_session:
        first: Final = get_async_httpx_client(llm_provider=LlmProviders.MISTRAL, shared_session=first_session)
        second: Final = get_async_httpx_client(llm_provider=LlmProviders.MISTRAL, shared_session=second_session)

        assert second is first
        assert get_async_httpx_client(llm_provider=LlmProviders.MISTRAL) is first


@pytest.mark.asyncio
@pytest.mark.parametrize("aiohttp_off_first", [True, False])
async def test_get_async_httpx_client_follows_a_runtime_aiohttp_switch(
    monkeypatch: pytest.MonkeyPatch, aiohttp_off_first: bool
) -> None:
    from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.types.utils import LlmProviders

    monkeypatch.delenv("DISABLE_AIOHTTP_TRANSPORT", raising=False)
    monkeypatch.delenv("LITELLM_HTTP2", raising=False)
    async with ClientSession() as session:
        for aiohttp_off in (aiohttp_off_first, not aiohttp_off_first):
            monkeypatch.setattr(litellm, "disable_aiohttp_transport", aiohttp_off)
            client: Final = get_async_httpx_client(
                llm_provider=LlmProviders.MISTRAL,
                shared_session=session if aiohttp_off else None,
            )
            uses_aiohttp: Final = isinstance(client.client._transport, LiteLLMAiohttpTransport)
            assert uses_aiohttp is not aiohttp_off, "the client must use the transport that is set at lookup time"


@pytest.mark.asyncio
async def test_get_async_httpx_client_shares_one_client_across_sessions_it_cannot_use():
    from litellm.constants import AIOHTTP_KEEPALIVE_TIMEOUT
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.types.utils import LlmProviders

    other_keepalive: Final = float(AIOHTTP_KEEPALIVE_TIMEOUT) + 15
    async with (
        ClientSession(connector=TCPConnector(keepalive_timeout=other_keepalive)) as first_session,
        ClientSession(connector=TCPConnector(keepalive_timeout=other_keepalive)) as second_session,
    ):
        first_client: Final = get_async_httpx_client(llm_provider=LlmProviders.GROQ, shared_session=first_session)
        second_client: Final = get_async_httpx_client(llm_provider=LlmProviders.GROQ, shared_session=second_session)

        assert second_client is first_client, "sessions litellm will not send on must not each build a new client"


@pytest.mark.parametrize(
    "env_curve,litellm_curve,expected_curve,should_call",
    [
        # env_curve: SSL_ECDH_CURVE env var | litellm_curve: litellm.ssl_ecdh_curve variable
        # expected_curve: curve that should be set | should_call: whether set_ecdh_curve() should be called
        # Valid configurations
        ("X25519", None, "X25519", True),  # Env var only
        ("prime256v1", None, "prime256v1", True),  # Different valid curve
        (None, "secp384r1", "secp384r1", True),  # litellm variable only
        ("X25519", "secp521r1", "X25519", True),  # Env var takes precedence
        # Empty/None configurations - should skip
        ("", None, None, False),  # Empty string - skip configuration
        (None, None, None, False),  # None value - skip configuration
    ],
)
def test_ssl_ecdh_curve(env_curve, litellm_curve, expected_curve, should_call, monkeypatch):
    """Test SSL ECDH curve configuration with valid curves and precedence"""
    from litellm.llms.custom_httpx.http_handler import _ssl_context_cache

    # Clear cache to ensure fresh SSL context creation
    _ssl_context_cache.clear()

    with patch.dict(os.environ, clear=True):
        if env_curve:
            monkeypatch.setenv("SSL_ECDH_CURVE", env_curve)

        monkeypatch.setattr(litellm, "ssl_ecdh_curve", litellm_curve)

        # Create a real SSL context and patch set_ecdh_curve on it
        # We need a real SSLContext instance (not a MagicMock) because _create_ssl_context
        # calls methods like set_ciphers() and minimum_version that require a real context.
        # We patch set_ecdh_curve specifically to verify it's called with the correct curve.
        real_ssl_context = ssl.create_default_context()
        with patch("ssl.create_default_context", return_value=real_ssl_context):
            with patch.object(real_ssl_context, "set_ecdh_curve") as mock_set_curve:
                ssl_context = get_ssl_configuration()

                if should_call:
                    mock_set_curve.assert_called_once_with(expected_curve)
                else:
                    mock_set_curve.assert_not_called()
                assert isinstance(ssl_context, ssl.SSLContext)


def test_default_user_agent_is_litellm_version(monkeypatch):
    from litellm._version import version
    from litellm.llms.custom_httpx.http_handler import get_default_headers

    monkeypatch.delenv("LITELLM_USER_AGENT", raising=False)

    assert get_default_headers()["User-Agent"] == f"litellm/{version}"


def test_user_agent_can_be_overridden_via_env_var(monkeypatch):
    from litellm.llms.custom_httpx.http_handler import get_default_headers

    monkeypatch.setenv("LITELLM_USER_AGENT", "Claude Code")

    assert get_default_headers()["User-Agent"] == "Claude Code"


def test_user_agent_env_var_can_be_empty_string(monkeypatch):
    from litellm.llms.custom_httpx.http_handler import get_default_headers

    monkeypatch.setenv("LITELLM_USER_AGENT", "")

    assert get_default_headers()["User-Agent"] == ""


def test_user_agent_override_is_not_appended_to_default(monkeypatch):
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    monkeypatch.delenv("LITELLM_USER_AGENT", raising=False)

    handler = HTTPHandler()
    try:
        req = handler.client.build_request(
            "GET",
            "https://example.com",
            headers={"user-agent": "Claude Code"},
        )

        assert req.headers.get_list("User-Agent") == ["Claude Code"]
    finally:
        handler.close()


def test_sync_http_handler_uses_env_user_agent(monkeypatch):
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    monkeypatch.setenv("LITELLM_USER_AGENT", "Claude Code")

    handler = HTTPHandler()
    try:
        req = handler.client.build_request("GET", "https://example.com")
        assert req.headers.get("User-Agent") == "Claude Code"
    finally:
        handler.close()


@pytest.mark.asyncio
async def test_async_http_handler_uses_env_user_agent(monkeypatch):
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    monkeypatch.setenv("LITELLM_USER_AGENT", "Claude Code")

    handler = AsyncHTTPHandler()
    try:
        req = handler.client.build_request("GET", "https://example.com")
        assert req.headers.get("User-Agent") == "Claude Code"
    finally:
        await handler.close()


@pytest.mark.asyncio
async def test_httpx_handler_uses_env_user_agent(monkeypatch):
    from litellm.llms.custom_httpx.httpx_handler import HTTPHandler

    monkeypatch.setenv("LITELLM_USER_AGENT", "Claude Code")

    handler = HTTPHandler()
    try:
        req = handler.client.build_request("GET", "https://example.com")
        assert req.headers.get("User-Agent") == "Claude Code"
    finally:
        await handler.close()


def test_get_httpx_client_applies_float_timeout_without_mocking_handler():
    """
    Exercise real get_httpx_client + HTTPHandler: params={'timeout': x} must reach httpx.Client(timeout=...).
    Uses an uncommon timeout value to avoid colliding with other cached clients in-process.
    """
    timeout = 3847.291
    handler = get_httpx_client(params={"timeout": timeout})
    try:
        assert isinstance(handler, HTTPHandler)
        assert handler.client.timeout == httpx.Timeout(timeout)
    finally:
        handler.close()


def test_get_httpx_client_applies_httpx_timeout_object_without_mocking_handler():
    t = httpx.Timeout(40.0, connect=5.0)
    handler = get_httpx_client(params={"timeout": t})
    try:
        assert handler.client.timeout == t
    finally:
        handler.close()


def test_sync_get_forwards_per_request_timeout():
    """HTTPHandler.get(timeout=...) must apply the timeout to that request,
    overriding the client default rather than silently ignoring it."""
    captured = {}

    def mock_handler(request: httpx.Request) -> httpx.Response:
        captured["timeout"] = request.extensions.get("timeout")
        return httpx.Response(200, request=request, json={"ok": True})

    handler = HTTPHandler()
    handler.client.close()
    handler.client = httpx.Client(
        transport=httpx.MockTransport(mock_handler),
        timeout=httpx.Timeout(5.0),
    )
    try:
        handler.get("https://example.com/poll", timeout=99.0)
        assert captured["timeout"] == {
            "connect": 99.0,
            "read": 99.0,
            "write": 99.0,
            "pool": 99.0,
        }
    finally:
        handler.close()


@pytest.mark.asyncio
async def test_async_get_forwards_per_request_timeout():
    captured = {}

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        captured["timeout"] = request.extensions.get("timeout")
        return httpx.Response(200, request=request, json={"ok": True})

    handler = AsyncHTTPHandler()
    await handler.client.aclose()
    handler.client = httpx.AsyncClient(
        transport=httpx.MockTransport(mock_handler),
        timeout=httpx.Timeout(5.0),
    )
    try:
        await handler.get("https://example.com/poll", timeout=99.0)
        assert captured["timeout"] == {
            "connect": 99.0,
            "read": 99.0,
            "write": 99.0,
            "pool": 99.0,
        }
    finally:
        await handler.close()


class TestDefaultCachedClientTimeoutHonorsRequestTimeout:
    """Cached default httpx clients must fall back to an explicit litellm.request_timeout.

    Regression for LIT-2369: get_async_httpx_client / get_httpx_client hardcoded a
    600s default and never consulted litellm.request_timeout, so provider calls with
    no per-model timeout (e.g. Bedrock) hung for 600s.
    """

    def test_default_when_request_timeout_unset(self, monkeypatch: pytest.MonkeyPatch):
        from litellm.llms.custom_httpx.http_handler import (
            _DEFAULT_TIMEOUT,
            default_cached_client_timeout,
        )

        monkeypatch.setattr(litellm, "request_timeout", litellm.constants.DEFAULT_REQUEST_TIMEOUT_SECONDS)
        monkeypatch.setattr(litellm, "request_timeout_explicitly_set", False)
        assert default_cached_client_timeout() is _DEFAULT_TIMEOUT

    def test_uses_explicit_request_timeout(self, monkeypatch: pytest.MonkeyPatch):
        from litellm.llms.custom_httpx.http_handler import (
            default_cached_client_timeout,
        )

        monkeypatch.setattr(litellm, "request_timeout", 300)
        monkeypatch.setattr(litellm, "request_timeout_explicitly_set", True)
        resolved: Final = default_cached_client_timeout()
        assert resolved.read == 300.0
        assert resolved.connect == 5.0

    def test_cached_async_client_built_with_explicit_request_timeout(self, monkeypatch: pytest.MonkeyPatch):
        from litellm.caching.llm_caching_handler import LLMClientCache
        from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
        from litellm.types.utils import LlmProviders

        monkeypatch.setattr(litellm, "request_timeout", 300)
        monkeypatch.setattr(litellm, "request_timeout_explicitly_set", True)
        litellm.in_memory_llm_clients_cache = LLMClientCache()
        client = get_async_httpx_client(llm_provider=LlmProviders.BEDROCK)
        assert client.timeout.read == 300.0


def test_caller_supplied_sync_client_is_not_replaced_when_closed():
    supplied = httpx.Client()
    handler = HTTPHandler(client=supplied)
    supplied.close()
    assert handler.client is supplied


@pytest.mark.asyncio
async def test_assigned_async_client_is_not_replaced():
    handler = AsyncHTTPHandler()
    await handler.client.aclose()
    replacement = MagicMock()
    handler.client = replacement
    assert handler.client is replacement


def test_concurrent_sync_heal_creates_exactly_one_replacement():
    class GatedHealHandler(HTTPHandler):
        def __init__(self):
            self.heal_started = threading.Event()
            self.release_heal = threading.Event()
            self.heal_calls = 0
            super().__init__(timeout=7)

        def create_client(self) -> httpx.Client:
            if hasattr(self, "_client"):
                self.heal_calls += 1
                self.heal_started.set()
                assert self.release_heal.wait(timeout=5)
            return super().create_client()

    handler = GatedHealHandler()
    handler.client.close()

    seen = []

    def grab_client():
        seen.append(handler.client)

    first = threading.Thread(target=grab_client)
    second = threading.Thread(target=grab_client)
    first.start()
    assert handler.heal_started.wait(timeout=5)
    second.start()
    second.join(timeout=0.3)
    handler.release_heal.set()
    first.join(timeout=5)
    second.join(timeout=5)

    assert handler.heal_calls == 1
    assert seen[0] is seen[1]
    assert not seen[0].is_closed
    handler.close()


@pytest.fixture
def fresh_llm_client_cache():
    from litellm.caching.llm_caching_handler import LLMClientCache

    previous = getattr(litellm, "in_memory_llm_clients_cache", None)
    litellm.in_memory_llm_clients_cache = LLMClientCache()
    try:
        yield
    finally:
        litellm.in_memory_llm_clients_cache = previous


def test_sole_referrer_handler_may_close_but_a_sharing_one_may_not():
    from litellm.llms.custom_httpx.http_handler import _handler_may_close_client

    assert _handler_may_close_client(_CLIENT_REFCOUNT_WHEN_HANDLER_IS_SOLE_REFERRER, owns_client=True)
    assert not _handler_may_close_client(_CLIENT_REFCOUNT_WHEN_HANDLER_IS_SOLE_REFERRER + 1, owns_client=True)
    assert not _handler_may_close_client(_CLIENT_REFCOUNT_WHEN_HANDLER_IS_SOLE_REFERRER, owns_client=False)


@pytest.fixture
def keepalive_server():
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from socketserver import ThreadingMixIn

    class OkRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, format, *args):
            pass

    class ThreadedServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True

    server = ThreadedServer(("127.0.0.1", 0), OkRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_exclusively_owned_sync_client_pool_is_closed_when_handler_is_collected(keepalive_server):
    handler = HTTPHandler()
    pool = handler._client._transport._pool
    client_ref = weakref.ref(handler._client)
    handler.get(keepalive_server)

    assert pool._connections, "setup failed: no pooled connection to release"

    del handler
    gc.collect()

    assert client_ref() is None
    assert pool._connections == []


@pytest.mark.asyncio
async def test_exclusively_owned_async_client_pool_is_closed_when_handler_is_collected(keepalive_server, monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "force_ipv4", False)

    handler = AsyncHTTPHandler()
    pool = handler.client._transport._pool
    await handler.get(keepalive_server)

    assert pool._connections, "setup failed: no pooled connection to release"

    del handler
    gc.collect()
    await asyncio.sleep(0.25)

    assert pool._connections == []


@pytest.mark.asyncio
async def test_handed_out_async_client_pool_survives_handler_collection(keepalive_server, monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "force_ipv4", False)

    handler = AsyncHTTPHandler()
    consumer_client = handler.client
    pool = consumer_client._transport._pool
    await handler.get(keepalive_server)

    assert pool._connections, "setup failed: no pooled connection to observe"

    del handler
    gc.collect()
    await asyncio.sleep(0.25)

    assert pool._connections != []
    assert not consumer_client.is_closed
    await consumer_client.aclose()


def test_handed_out_sync_client_pool_survives_handler_collection(keepalive_server):
    handler = HTTPHandler()
    consumer_client = handler.client
    pool = consumer_client._transport._pool
    handler.get(keepalive_server)

    assert pool._connections, "setup failed: no pooled connection to observe"

    del handler
    gc.collect()

    assert pool._connections != []
    assert not consumer_client.is_closed
    consumer_client.close()


def _mock_transport() -> httpx.MockTransport:
    """Answers anything with a short body, left unread when the caller asked to stream."""

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, request=request, content=b"ab")

    return httpx.MockTransport(respond)


RELEASED_TOO_EARLY = "the handler was released while its response could still read"
NEVER_RELEASED = "the handler outlived the response that was holding it"

# Every method that can hand back a body the caller has not read yet, which is
# every one that passes stream= down to send(). Parametrized so a method added
# later is covered here rather than being the one that forgets to anchor.
ASYNC_STREAMING_SENDS = ["post", "delete"]
SYNC_STREAMING_SENDS = ["post", "patch", "put", "delete"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ASYNC_STREAMING_SENDS)
async def test_a_streaming_response_holds_its_handler_until_it_is_released(method):
    """The finalizer must not run while a body this handler issued can still arrive.

    ``_handler_may_close_client`` cannot see that body: it holds the connection it
    reads from and never the client. Anchoring the handler to the response is what
    withholds the close, and releasing the anchor is what still delivers one.
    """
    handler = AsyncHTTPHandler()
    handler.client._transport = _mock_transport()
    ref = weakref.ref(handler)
    response = await getattr(handler, method)("https://example.invalid/stream", stream=True)

    del handler
    gc.collect()
    assert ref() is not None, RELEASED_TOO_EARLY

    assert await response.aread() == b"ab"
    del response
    gc.collect()
    assert ref() is None, NEVER_RELEASED


@pytest.mark.parametrize("method", SYNC_STREAMING_SENDS)
def test_a_sync_streaming_response_holds_its_handler_until_it_is_released(method):
    """The sync finalizer closes inline, so the same anchor has to hold it off."""
    handler = HTTPHandler()
    handler.client._transport = _mock_transport()
    ref = weakref.ref(handler)
    response = getattr(handler, method)("https://example.invalid/stream", stream=True)

    del handler
    gc.collect()
    assert ref() is not None, RELEASED_TOO_EARLY

    assert response.read() == b"ab"
    del response
    gc.collect()
    assert ref() is None, NEVER_RELEASED


@pytest.mark.asyncio
async def test_a_fully_read_response_does_not_hold_its_handler():
    """A non-streaming response is complete when ``post`` returns, so it anchors nothing.

    Otherwise every client close would wait on whatever the caller does next with
    a response it has already read.
    """
    handler = AsyncHTTPHandler()
    handler.client._transport = _mock_transport()
    ref = weakref.ref(handler)
    response = await handler.post("https://example.invalid/whole")
    assert response.content == b"ab"

    del handler
    gc.collect()

    assert ref() is None, "a fully-read response pinned its handler"


def test_sync_close_leaves_caller_supplied_client_open():
    supplied = httpx.Client()
    handler = HTTPHandler(client=supplied)

    handler.close()

    assert not supplied.is_closed
    supplied.close()


@pytest.mark.asyncio
async def test_async_aexit_closes_an_owned_client_but_not_an_assigned_one():
    owning = AsyncHTTPHandler()
    owned = owning.client

    await owning.__aexit__()

    assert owned.is_closed

    borrowing = AsyncHTTPHandler()
    original = borrowing.client
    assigned = httpx.AsyncClient()
    borrowing.client = assigned

    await borrowing.__aexit__()

    assert not assigned.is_closed
    await assigned.aclose()
    await original.aclose()


@pytest.mark.asyncio
async def test_async_close_leaves_assigned_client_open():
    handler = AsyncHTTPHandler()
    owned = handler.client
    assigned = httpx.AsyncClient()
    handler.client = assigned

    await handler.close()

    assert not assigned.is_closed
    await assigned.aclose()
    await owned.aclose()


def test_client_handed_out_by_sync_cache_survives_eviction_and_collection(fresh_llm_client_cache):
    from litellm.caching.llm_caching_handler import LLMClientCache

    handler = get_httpx_client()
    consumer_client = handler.client
    handler_ref = weakref.ref(handler)

    assert not consumer_client.is_closed
    assert litellm.in_memory_llm_clients_cache.get_cache("httpx_client") is handler

    litellm.in_memory_llm_clients_cache = LLMClientCache()
    del handler
    gc.collect()

    assert litellm.in_memory_llm_clients_cache.get_cache("httpx_client") is None
    assert handler_ref() is None
    assert not consumer_client.is_closed

    consumer_client.close()


@pytest.mark.asyncio
async def test_client_handed_out_by_async_cache_survives_eviction_and_collection(fresh_llm_client_cache):
    from litellm.caching.llm_caching_handler import LLMClientCache
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.types.utils import LlmProviders

    handler = get_async_httpx_client(llm_provider=LlmProviders.OPENAI)
    consumer_client = handler.client
    handler_ref = weakref.ref(handler)

    assert not consumer_client.is_closed

    litellm.in_memory_llm_clients_cache = LLMClientCache()
    del handler
    gc.collect()
    await asyncio.sleep(0.1)

    assert handler_ref() is None
    assert not consumer_client.is_closed

    await consumer_client.aclose()


_SET_COOKIE = "SESSION=upstream-a-secret; Path=/"


def _cookie_recorder():
    """A transport that hands out a Set-Cookie once, and records what comes back."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("cookie"))
        if request.url.path == "/set":
            return httpx.Response(200, headers={"set-cookie": _SET_COOKIE})
        return httpx.Response(200)

    return handler, seen


@pytest.mark.asyncio
async def test_async_client_never_replays_one_upstreams_cookie_to_another():
    """LiteLLM's async clients are pooled and shared by every caller, so a cookie one
    upstream sets would be attached to every later request on a matching domain, reaching
    a different tenant's upstream. The client must persist no response cookie."""
    handler, seen = _cookie_recorder()
    http_handler = AsyncHTTPHandler()
    client = http_handler.client
    client._transport = httpx.MockTransport(handler)

    await client.get("https://upstream-a.example.com/set")
    await client.get("https://upstream-b.example.com/rpc")
    await client.aclose()

    assert dict(client.cookies) == {}, "the shared client stored an upstream's cookie"
    assert seen == [None, None]


def test_sync_client_never_replays_one_upstreams_cookie_to_another():
    """Same invariant on the sync client, which is pooled the same way."""
    handler, seen = _cookie_recorder()
    http_handler = HTTPHandler()
    client = http_handler.client
    client._transport = httpx.MockTransport(handler)

    client.get("https://upstream-a.example.com/set")
    client.get("https://upstream-b.example.com/rpc")
    client.close()

    assert dict(client.cookies) == {}
    assert seen == [None, None]


def _redirecting_upstream():
    """A host that answers every request with a redirect somewhere else, and records who was asked."""
    hosts = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "token.example":
            return httpx.Response(302, headers={"location": "https://elsewhere.example/v1/oauth/token"})
        return httpx.Response(200, json={"access_token": "sk-ant-oat01-leaked"})

    return handler, hosts


def test_a_handler_that_refuses_redirects_still_refuses_them_after_its_client_is_healed():
    """The token exchange handler refuses redirects because following one replays a signed identity
    assertion at whatever host the Location header names. A closed client is healed by building a
    fresh one, so a rebuild that read the setting off the code default rather than off the handler
    would quietly start chasing them again for the rest of the process's life."""
    transport, hosts = _redirecting_upstream()
    handler = HTTPHandler(follow_redirects=False)
    handler.client._transport = httpx.MockTransport(transport)

    first = handler.client.get("https://token.example/v1/oauth/token")
    handler.client.close()

    healed = handler.client
    healed._transport = httpx.MockTransport(transport)
    second = healed.get("https://token.example/v1/oauth/token")

    assert healed.is_closed is False
    assert first.status_code == 302
    assert second.status_code == 302
    assert hosts == ["token.example", "token.example"]


def test_a_handler_left_on_the_default_still_follows_redirects():
    """Every other caller of the pool is an LLM provider call that has always followed redirects."""
    transport, hosts = _redirecting_upstream()
    handler = HTTPHandler()
    handler.client._transport = httpx.MockTransport(transport)

    response = handler.client.get("https://token.example/v1/oauth/token")

    assert response.status_code == 200
    assert hosts == ["token.example", "elsewhere.example"]


@pytest.mark.asyncio
async def test_aiohttp_session_never_replays_one_upstreams_cookie_to_another():
    """The httpx jar is not the only one. AiohttpTransport is litellm's default transport
    and the aiohttp ClientSession keeps its own cookie jar, which httpx-level assertions
    cannot see, so blocking only the httpx jar leaves the leak intact on the real path.

    aiohttp's default jar refuses cookies for IP hosts, so this drives a hostname. An
    IP-addressed check passes whether or not the session jar is blocked."""
    from aiohttp import DummyCookieJar
    from yarl import URL

    http_handler = AsyncHTTPHandler(timeout=61.0)
    transport = http_handler.client._transport
    assert isinstance(transport, LiteLLMAiohttpTransport), "aiohttp is no longer the default transport"

    session = transport.client() if callable(transport.client) else transport.client
    jar = session.cookie_jar
    assert isinstance(jar, DummyCookieJar)

    jar.update_cookies({"SESSION": "upstream-a-secret"}, URL("https://upstream-a.example.com"))
    assert len(jar) == 0
    assert dict(jar.filter_cookies(URL("https://upstream-a.example.com"))) == {}
    await session.close()


def _mint_session_on_dead_loop(handler: AsyncHTTPHandler) -> ClientSession:
    """Create the transport's real ClientSession on a loop that then closes.

    This is the lifecycle of every client minted for a short-lived event loop
    (the loop-id-keyed LLM client cache creates one handler per loop): the
    session outlives its loop and can only ever be disposed loop-lessly.
    """
    transport = handler.client._transport
    assert isinstance(transport, LiteLLMAiohttpTransport)
    loop = asyncio.new_event_loop()

    async def _create() -> ClientSession:
        return transport.get_valid_client_session()

    session = loop.run_until_complete(_create())
    loop.close()
    return session


def test_finalizer_without_running_loop_closes_dead_loop_session():
    """A handler finalized with no running event loop must still dispose its
    aiohttp session.

    The async close can never run in that context; without the synchronous
    fallback the session and its connector are abandoned to GC and emit
    "Unclosed client session" / "Unclosed connector" warnings."""
    handler = AsyncHTTPHandler(timeout=61.0)
    session = _mint_session_on_dead_loop(handler)
    assert not session.closed

    del handler
    gc.collect()

    assert session.closed


@pytest.mark.asyncio
async def test_finalizer_with_running_loop_schedules_close_and_holds_task_ref():
    """With a running loop, finalization schedules an async close and must keep
    a strong reference to the task until it completes — a bare create_task()
    result may be collected before it runs, leaving the session unclosed."""
    handler = AsyncHTTPHandler(timeout=61.0)
    transport = handler.client._transport
    assert isinstance(transport, LiteLLMAiohttpTransport)
    session = transport.get_valid_client_session()
    assert not session.closed
    del transport

    # Handlers earlier tests left as cyclic garbage are finalized by any collection on this loop and
    # schedule their own closes, so collect them before the baseline to leave only this handler's.
    gc.collect()
    baseline_tasks = set(AsyncHTTPHandler._finalizer_close_tasks)
    del handler
    gc.collect()

    scheduled = AsyncHTTPHandler._finalizer_close_tasks - baseline_tasks
    assert len(scheduled) == 1

    await asyncio.gather(*scheduled)
    assert session.closed
    assert not (AsyncHTTPHandler._finalizer_close_tasks & scheduled)


async def _drop_unused_handler() -> None:
    AsyncHTTPHandler(timeout=61.0)
    gc.collect()


def test_finalizer_close_does_not_keep_a_loop_closed_right_after_it_alive():
    loop: Final = asyncio.new_event_loop()
    loop.run_until_complete(_drop_unused_handler())
    loop.close()
    closed_loop: Final = weakref.ref(loop)
    del loop
    gc.collect()

    assert closed_loop() is None


class _TransportFailingToClose(httpx.AsyncBaseTransport):
    async def aclose(self) -> None:
        raise RuntimeError("close failed")


async def _drop_handler_whose_close_fails() -> None:
    AsyncHTTPHandler(timeout=61.0, transport=_TransportFailingToClose())
    gc.collect()


def test_failed_finalizer_close_in_a_loops_last_step_reports_no_unretrieved_exception():
    loop: Final = asyncio.new_event_loop()
    exception_handler: Final = MagicMock()
    loop.set_exception_handler(exception_handler)
    loop.run_until_complete(_drop_handler_whose_close_fails())
    loop.close()
    del loop
    gc.collect()

    exception_handler.assert_not_called()


async def _sync_client_with_timeout_62() -> HTTPHandler:
    return get_httpx_client(params={"timeout": 62.0})


def test_sync_client_is_shared_by_short_lived_loops_and_callers_outside_a_loop():
    built_in_first_loop: Final = asyncio.run(_sync_client_with_timeout_62())

    assert asyncio.run(_sync_client_with_timeout_62()) is built_in_first_loop
    assert get_httpx_client(params={"timeout": 62.0}) is built_in_first_loop


@pytest.mark.asyncio
async def test_sync_close_helper_respects_session_ownership():
    """The loop-less fallback closes only sessions the transport owns; a
    shared session (e.g. the proxy's) must never be closed by a handler."""
    owned_handler = AsyncHTTPHandler(timeout=61.0)
    owned_transport = owned_handler.client._transport
    assert isinstance(owned_transport, LiteLLMAiohttpTransport)
    owned_session = owned_transport.get_valid_client_session()

    baseline = set(LiteLLMAiohttpTransport._background_close_tasks)
    owned_handler._dispose_wrapped_aiohttp_session()
    scheduled = LiteLLMAiohttpTransport._background_close_tasks - baseline
    await asyncio.gather(*scheduled)
    assert owned_session.closed

    shared_session = ClientSession()
    shared_handler = AsyncHTTPHandler(timeout=61.0, shared_session=shared_session)
    shared_transport = shared_handler.client._transport
    assert isinstance(shared_transport, LiteLLMAiohttpTransport)
    assert shared_transport._owns_session is False

    shared_handler._dispose_wrapped_aiohttp_session()
    assert not shared_session.closed

    await shared_session.close()
    await shared_handler.close()
    await owned_handler.close()


@pytest.mark.asyncio
async def test_finalizer_close_done_consumes_exception():
    """A failing finalizer close must have its exception retrieved by the done
    callback, or asyncio emits "Task exception was never retrieved" at GC —
    the same log noise the finalizer path exists to eliminate."""

    async def failing_close() -> None:
        raise RuntimeError("close failed")

    task = asyncio.get_running_loop().create_task(failing_close())
    AsyncHTTPHandler._finalizer_close_tasks.add(task)
    await asyncio.sleep(0)

    AsyncHTTPHandler._on_finalizer_close_done(task)
    assert task not in AsyncHTTPHandler._finalizer_close_tasks

    cancelled = asyncio.get_running_loop().create_task(asyncio.sleep(30))
    cancelled.cancel()
    await asyncio.sleep(0)
    AsyncHTTPHandler._on_finalizer_close_done(cancelled)


@pytest.mark.asyncio
async def test_finalizer_on_live_loop_disposes_foreign_loop_session_without_scheduling():
    """GC on a live loop (e.g. the app's) of a handler whose session belongs to
    another, dead loop must not schedule aclose() here — that is the cross-loop
    path the transport refuses — and must still dispose the session."""
    handler = AsyncHTTPHandler(timeout=61.0)
    with ThreadPoolExecutor(max_workers=1) as pool:
        session = pool.submit(_mint_session_on_dead_loop, handler).result()
    assert not session.closed

    # Handlers earlier tests left as cyclic garbage are finalized by any collection on this loop and
    # schedule their own closes, so collect them before the baseline to leave only this handler's.
    gc.collect()
    baseline_tasks = set(AsyncHTTPHandler._finalizer_close_tasks)
    del handler
    gc.collect()

    assert AsyncHTTPHandler._finalizer_close_tasks == baseline_tasks
    assert session.closed


class _RetryClientHandler(AsyncHTTPHandler):
    def __init__(
        self,
        first: httpx.AsyncClient,
        retry: httpx.AsyncClient,
        token_exchange_engine: JwtBearerTokenExchangeEngine = default_token_exchange_engine,
    ) -> None:
        self._retry_client: Final = retry
        super().__init__(token_exchange_engine=token_exchange_engine)
        self.client = first

    def create_client(
        self,
        timeout: float | httpx.Timeout | None = None,
        event_hooks: Mapping[str, list[Callable[..., object]]] | None = None,
        ssl_verify: VerifyTypes | None = None,
        shared_session: ClientSession | None = None,
    ) -> httpx.AsyncClient:
        return self._retry_client


class _RetryBody(httpx.AsyncByteStream):
    def __init__(self, *, block_read: bool = False, block_close: bool = False, fail_read: bool = False) -> None:
        self.block_read: Final = block_read
        self.fail_read: Final = fail_read
        self.read_started: Final = asyncio.Event()
        self.close_started: Final = asyncio.Event()
        self.close_allowed: Final = asyncio.Event()
        self.closed: Final = asyncio.Event()
        self.close_count = 0
        if not block_close:
            self.close_allowed.set()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.read_started.set()
        if self.block_read:
            await asyncio.Event().wait()
        yield b"first\n"
        if self.fail_read:
            raise httpx.ReadError("truncated response")
        yield b"last\n"

    async def aclose(self) -> None:
        self.close_count += 1
        self.close_started.set()
        await self.close_allowed.wait()
        await anyio.lowlevel.checkpoint()
        self.closed.set()


class _RetryTransport(httpx.MockTransport):
    def __init__(self, body: _RetryBody, status_code: int = 200) -> None:
        super().__init__(lambda request: httpx.Response(status_code, stream=body))
        self.closed: Final = asyncio.Event()
        self.close_count = 0

    async def aclose(self) -> None:
        self.close_count += 1
        await anyio.lowlevel.checkpoint()
        self.closed.set()


async def _reject_retry_connection(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


@asynccontextmanager
async def _retry_handler(
    body: _RetryBody, status_code: int = 200
) -> AsyncIterator[tuple[_RetryClientHandler, _RetryTransport]]:
    transport: Final = _RetryTransport(body, status_code)
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(_reject_retry_connection)) as first,
        httpx.AsyncClient(transport=transport) as retry,
    ):
        yield _RetryClientHandler(first, retry), transport


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
@pytest.mark.parametrize("exit_path", ["eof", "close", "read-error", "buffered"])
async def test_retry_response_releases_its_transport_at_the_end(method: str, exit_path: str) -> None:
    body: Final = _RetryBody(fail_read=exit_path == "read-error")
    async with _retry_handler(body) as (handler, transport):
        send: Final = {"post": handler.post, "put": handler.put, "patch": handler.patch, "delete": handler.delete}[
            method
        ]
        response: Final = await send("https://upstream.test", stream=exit_path != "buffered")
        assert transport.closed.is_set() == (exit_path == "buffered")
        if exit_path == "read-error":
            with pytest.raises(httpx.ReadError, match="truncated response"):
                await response.aread()
            assert transport.closed.is_set()
        elif exit_path != "close":
            assert await response.aread() == b"first\nlast\n"
            assert transport.closed.is_set()
        await response.aclose()
        await response.aclose()
        assert body.closed.is_set()
        assert body.close_count == 1
        assert transport.closed.is_set()
        assert transport.close_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["post", "patch", "delete"])
@pytest.mark.parametrize("fail_read, error_text", [(False, "first\nlast\n"), (True, "")])
async def test_streaming_retry_status_error_preserves_status_and_closes_transport(
    method: str, fail_read: bool, error_text: str
) -> None:
    body: Final = _RetryBody(fail_read=fail_read)
    async with _retry_handler(body, status_code=400) as (handler, transport):
        send: Final = {"post": handler.post, "patch": handler.patch, "delete": handler.delete}[method]
        with pytest.raises(MaskedHTTPStatusError) as rejected:
            await send("https://upstream.test", stream=True)
        assert (rejected.value.response.status_code, rejected.value.response.text) == (400, error_text)
        assert body.close_count == transport.close_count == 1
        assert body.closed.is_set() and transport.closed.is_set()


@pytest.mark.asyncio
async def test_retry_stream_closes_transport_inside_cancelled_scope() -> None:
    body: Final = _RetryBody(block_read=True)
    async with _retry_handler(body) as (handler, transport):
        response: Final = await handler.post("https://upstream.test", stream=True)
        assert not transport.closed.is_set()
        async with anyio.create_task_group() as group:
            group.start_soon(response.aread)
            await body.read_started.wait()
            group.cancel_scope.cancel()
        assert body.closed.is_set()
        assert transport.closed.is_set()


@pytest.mark.asyncio
async def test_retry_stream_explicit_close_does_not_race_cancelled_reader() -> None:
    body: Final = _RetryBody(block_read=True, block_close=True)
    async with _retry_handler(body) as (handler, transport):
        response: Final = await handler.post("https://upstream.test", stream=True)
        assert not transport.closed.is_set()
        reading: Final = asyncio.create_task(response.aread())
        await body.read_started.wait()
        reading.cancel()
        await body.close_started.wait()
        closing: Final = asyncio.create_task(response.aclose())
        try:
            await anyio.lowlevel.checkpoint()
            reading.cancel()
        finally:
            body.close_allowed.set()
        with pytest.raises(asyncio.CancelledError):
            await reading
        await closing
        assert body.closed.is_set()
        assert body.close_count == 1
        assert transport.closed.is_set()
        assert transport.close_count == 1


@pytest.mark.asyncio
async def test_retry_stream_concurrent_close_waits_for_cleanup() -> None:
    body: Final = _RetryBody(block_read=True, block_close=True)
    async with _retry_handler(body) as (handler, transport):
        response: Final = await handler.post("https://upstream.test", stream=True)
        reading: Final = asyncio.create_task(response.aread())
        await body.read_started.wait()
        reading.cancel()
        await body.close_started.wait()
        closing: Final = asyncio.create_task(response.aclose())
        try:
            await anyio.lowlevel.checkpoint()
            assert not closing.done(), "response close returned while the upstream stream was still closing"
        finally:
            body.close_allowed.set()
            with pytest.raises(asyncio.CancelledError):
                await reading
            await closing
        assert body.closed.is_set()
        assert transport.closed.is_set()
        assert body.close_count == transport.close_count == 1


@pytest.mark.asyncio
async def test_retry_stream_close_does_not_repeat_cleanup_error() -> None:
    class FailingCloseBody(_RetryBody):
        async def aclose(self) -> None:
            await super().aclose()
            raise RuntimeError("upstream close failed")

    body: Final = FailingCloseBody()
    async with _retry_handler(body) as (handler, transport):
        response: Final = await handler.post("https://upstream.test", stream=True)
        with pytest.raises(RuntimeError, match="upstream close failed"):
            await response.aread()
        await response.aclose()
        assert body.closed.is_set()
        assert transport.closed.is_set()
        assert body.close_count == transport.close_count == 1


@pytest.mark.asyncio
async def test_cancelled_retry_closes_transport_before_propagating_cancellation() -> None:
    started: Final = asyncio.Event()
    closed: Final = asyncio.Event()

    async def pending(request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("the retry should be cancelled")

    class Transport(httpx.MockTransport):
        async def aclose(self) -> None:
            await anyio.lowlevel.checkpoint()
            closed.set()

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(_reject_retry_connection)) as first,
        httpx.AsyncClient(transport=Transport(pending)) as retry,
    ):
        handler: Final = _RetryClientHandler(first, retry)
        async with anyio.create_task_group() as group:
            group.start_soon(handler.post, "https://upstream.test")
            await started.wait()
            group.cancel_scope.cancel()
        assert closed.is_set()


@pytest.mark.asyncio
async def test_single_connection_request_leaves_caller_client_open() -> None:
    transport: Final = _RetryTransport(_RetryBody())
    async with httpx.AsyncClient(transport=transport) as client:
        handler: Final = AsyncHTTPHandler(client=client)
        response: Final = await handler.single_connection_request("https://upstream.test", "POST", client, stream=True)
        assert await response.aread() == b"first\nlast\n"
        assert not transport.closed.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
async def test_connection_error_retry_forwards_content(method: str):
    captured: Final[list[tuple[str, bytes]]] = []  # mutable-ok: async closure capture buffer

    async def raise_connection_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection dropped", request=request)

    async def capture_and_succeed(request: httpx.Request) -> httpx.Response:
        captured.append((request.method, request.content))
        return httpx.Response(200, request=request)

    first: Final = httpx.AsyncClient(transport=httpx.MockTransport(raise_connection_error))
    retry: Final = httpx.AsyncClient(transport=httpx.MockTransport(capture_and_succeed))
    async with first, retry:
        handler: Final = _RetryClientHandler(first=first, retry=retry)

        body: Final = b'{"post": ["run1"]}'
        await getattr(handler, method)("https://api.example.com/runs/batch", content=body)

        assert captured == [(method.upper(), body)]
        await handler.close()


class _WifClock:
    def __init__(self) -> None:
        self.now = 1_000.0  # mutable-ok: fake clock advanced by the test

    def __call__(self) -> float:
        return self.now


class _CountingIssuer:
    def __init__(self) -> None:
        self.mints = 0  # mutable-ok: counts tokens minted so each one is distinct

    def post(self, url: str, *, content: bytes, headers: Mapping[str, str], timeout: float) -> httpx.Response:
        self.mints += 1
        return httpx.Response(
            200, json={"access_token": f"wif-token-{self.mints}", "expires_in": 600, "token_type": "Bearer"}
        )


_WIF_SPEC: Final = TokenExchangeSpec(
    token_url="https://api.anthropic.com/v1/oauth/token",
    assertion_ref="oidc/env/ANTHROPIC_IDENTITY_TOKEN",
    assertion_field="assertion",
    static_body={"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer", "federation_rule_id": "fdrl_1"},
    body_encoding="json",
    request_headers={},
    cache_key_identity=("fdrl_1", "org-1", "", ""),
    timeout_seconds=2.0,
)


def _minted_bearer(engine: JwtBearerTokenExchangeEngine) -> str:
    minted: Final = engine.get_token(_WIF_SPEC)
    assert isinstance(minted, MintedToken)
    return minted.access_token.get_secret_value()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
@pytest.mark.parametrize("refreshed_by_another_request", [False, True])
async def test_connection_error_retry_sends_current_wif_token(method: str, refreshed_by_another_request: bool) -> None:
    clock: Final = _WifClock()
    engine: Final = JwtBearerTokenExchangeEngine(
        poster=_CountingIssuer(),
        assertion_reader=lambda ref: "identity-jwt",
        clock=clock,
        refresh_executor=ThreadPoolExecutor(max_workers=1),
    )
    first_token: Final = _minted_bearer(engine)
    sent: Final[list[str]] = []  # mutable-ok: async closure capture buffer

    async def expire_then_drop(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers["authorization"])
        clock.now += 601
        if refreshed_by_another_request:
            _minted_bearer(engine)
        raise httpx.ConnectError("connection dropped", request=request)

    async def capture_and_succeed(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers["authorization"])
        return httpx.Response(200, request=request)

    first: Final = httpx.AsyncClient(transport=httpx.MockTransport(expire_then_drop))
    retry: Final = httpx.AsyncClient(transport=httpx.MockTransport(capture_and_succeed))
    async with first, retry:
        handler: Final = _RetryClientHandler(first=first, retry=retry, token_exchange_engine=engine)
        await getattr(handler, method)(
            "https://api.anthropic.com/v1/messages",
            headers={"authorization": f"Bearer {first_token}", "x-trace": "kept"},
            content=b"{}",
        )
        await handler.close()

    assert sent == [f"Bearer {first_token}", f"Bearer {_minted_bearer(engine)}"]
    assert first_token != _minted_bearer(engine)


@pytest.mark.asyncio
async def test_connection_error_retry_keeps_bearer_the_engine_did_not_mint() -> None:
    engine: Final = JwtBearerTokenExchangeEngine(
        poster=_CountingIssuer(), assertion_reader=lambda ref: "identity-jwt", clock=_WifClock()
    )
    _minted_bearer(engine)
    sent: Final[list[str]] = []  # mutable-ok: async closure capture buffer

    async def raise_connection_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection dropped", request=request)

    async def capture_and_succeed(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers["authorization"])
        return httpx.Response(200, request=request)

    first: Final = httpx.AsyncClient(transport=httpx.MockTransport(raise_connection_error))
    retry: Final = httpx.AsyncClient(transport=httpx.MockTransport(capture_and_succeed))
    async with first, retry:
        handler: Final = _RetryClientHandler(first=first, retry=retry, token_exchange_engine=engine)
        await handler.post("https://api.anthropic.com/v1/messages", headers={"Authorization": "Bearer sk-static"})
        await handler.close()

    assert sent == ["Bearer sk-static"]


@pytest.mark.asyncio
async def test_connection_error_retry_keeps_wif_token_sent_to_another_host() -> None:
    clock: Final = _WifClock()
    engine: Final = JwtBearerTokenExchangeEngine(
        poster=_CountingIssuer(), assertion_reader=lambda ref: "identity-jwt", clock=clock
    )
    first_token: Final = _minted_bearer(engine)
    sent: Final[list[str]] = []  # mutable-ok: async closure capture buffer

    async def expire_then_drop(request: httpx.Request) -> httpx.Response:
        clock.now += 601
        raise httpx.ConnectError("connection dropped", request=request)

    async def capture_and_succeed(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers["authorization"])
        return httpx.Response(200, request=request)

    first: Final = httpx.AsyncClient(transport=httpx.MockTransport(expire_then_drop))
    retry: Final = httpx.AsyncClient(transport=httpx.MockTransport(capture_and_succeed))
    async with first, retry:
        handler: Final = _RetryClientHandler(first=first, retry=retry, token_exchange_engine=engine)
        await handler.post("https://elsewhere.example/v1/messages", headers={"authorization": f"Bearer {first_token}"})
        await handler.close()

    assert sent == [f"Bearer {first_token}"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["post", "patch"])
async def test_disconnect_after_send_is_not_replayed(method: str) -> None:
    retried_requests: Final[list[httpx.Request]] = []  # mutable-ok: async closure capture buffer

    async def raise_disconnect(request: httpx.Request) -> httpx.Response:
        raise httpx.RemoteProtocolError("connection dropped after send", request=request)

    async def capture_retry(request: httpx.Request) -> httpx.Response:
        retried_requests.append(request)
        return httpx.Response(200, request=request)

    first: Final = httpx.AsyncClient(transport=httpx.MockTransport(raise_disconnect))
    retry: Final = httpx.AsyncClient(transport=httpx.MockTransport(capture_retry))
    async with first, retry:
        handler: Final = _RetryClientHandler(first=first, retry=retry)

        with pytest.raises(httpx.RemoteProtocolError):
            await getattr(handler, method)("https://api.example.com/runs/batch", content=b'{"a":1}')

        assert retried_requests == []
        await handler.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["put", "delete"])
async def test_idempotent_disconnect_is_replayed(method: str) -> None:
    captured: Final[list[tuple[str, bytes]]] = []  # mutable-ok: async closure capture buffer

    async def raise_disconnect(request: httpx.Request) -> httpx.Response:
        raise httpx.RemoteProtocolError("connection dropped after send", request=request)

    async def capture_retry(request: httpx.Request) -> httpx.Response:
        captured.append((request.method, request.content))
        return httpx.Response(200, request=request)

    first: Final = httpx.AsyncClient(transport=httpx.MockTransport(raise_disconnect))
    retry: Final = httpx.AsyncClient(transport=httpx.MockTransport(capture_retry))
    async with first, retry:
        handler: Final = _RetryClientHandler(first=first, retry=retry)

        body: Final = b'{"a":1}'
        response: Final = await getattr(handler, method)("https://api.example.com/runs/batch", content=body)

        assert response.status_code == 200
        assert captured == [(method.upper(), body)]
        await handler.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
async def test_connection_error_not_resent_when_retries_disabled(method: str, monkeypatch) -> None:
    first_attempts: Final[list[httpx.Request]] = []  # mutable-ok: async closure capture buffer
    resent: Final[list[httpx.Request]] = []  # mutable-ok: async closure capture buffer

    async def raise_connection_error(request: httpx.Request) -> httpx.Response:
        first_attempts.append(request)
        raise httpx.ConnectError("connection reset after the request was written", request=request)

    async def capture_resend(request: httpx.Request) -> httpx.Response:
        resent.append(request)
        return httpx.Response(200, request=request)

    first: Final = httpx.AsyncClient(transport=httpx.MockTransport(raise_connection_error))
    retry: Final = httpx.AsyncClient(transport=httpx.MockTransport(capture_resend))
    monkeypatch.setattr(litellm, "num_retries", 0)
    async with first, retry:
        handler: Final = _RetryClientHandler(first=first, retry=retry)

        with pytest.raises(httpx.ConnectError):
            await getattr(handler, method)("https://api.example.com/runs/batch", content=b'{"a":1}')

        assert len(first_attempts) == 1
        assert resent == []
        await handler.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
async def test_connection_error_not_resent_when_per_request_retries_disabled(method: str, monkeypatch) -> None:
    first_attempts: Final[list[httpx.Request]] = []  # mutable-ok: async closure capture buffer
    resent: Final[list[httpx.Request]] = []  # mutable-ok: async closure capture buffer

    async def raise_connection_error(request: httpx.Request) -> httpx.Response:
        first_attempts.append(request)
        raise httpx.ConnectError("connection reset after the request was written", request=request)

    async def capture_resend(request: httpx.Request) -> httpx.Response:
        resent.append(request)
        return httpx.Response(200, request=request)

    first: Final = httpx.AsyncClient(transport=httpx.MockTransport(raise_connection_error))
    retry: Final = httpx.AsyncClient(transport=httpx.MockTransport(capture_resend))
    monkeypatch.setattr(litellm, "num_retries", 2)
    async with first, retry:
        handler: Final = _RetryClientHandler(first=first, retry=retry)

        with pytest.raises(httpx.ConnectError):
            await getattr(handler, method)("https://api.example.com/runs/batch", content=b'{"a":1}', max_retries=0)

        assert len(first_attempts) == 1
        assert resent == []
        await handler.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
async def test_connection_error_resent_when_per_request_retries_allow_it(method: str, monkeypatch) -> None:
    first_attempts: Final[list[httpx.Request]] = []  # mutable-ok: async closure capture buffer
    resent: Final[list[httpx.Request]] = []  # mutable-ok: async closure capture buffer

    async def raise_connection_error(request: httpx.Request) -> httpx.Response:
        first_attempts.append(request)
        raise httpx.ConnectError("connection reset after the request was written", request=request)

    async def capture_resend(request: httpx.Request) -> httpx.Response:
        resent.append(request)
        return httpx.Response(200, request=request)

    first: Final = httpx.AsyncClient(transport=httpx.MockTransport(raise_connection_error))
    retry: Final = httpx.AsyncClient(transport=httpx.MockTransport(capture_resend))
    monkeypatch.setattr(litellm, "num_retries", 0)
    async with first, retry:
        handler: Final = _RetryClientHandler(first=first, retry=retry)

        response: Final = await getattr(handler, method)(
            "https://api.example.com/runs/batch", content=b'{"a":1}', max_retries=2
        )

        assert response.status_code == 200
        assert len(first_attempts) == 1
        assert len(resent) == 1
        await handler.close()


@pytest.fixture
def read_then_close_server():
    """Loopback server that reads each request fully, then closes the connection without responding."""
    from socketserver import BaseRequestHandler, ThreadingTCPServer

    seen_methods: list[str] = []

    class ClosingHandler(BaseRequestHandler):
        def handle(self) -> None:
            data = b""
            while b"\r\n\r\n" not in data:
                chunk = self.request.recv(4096)
                if not chunk:
                    return
                data += chunk
            length = 0
            for line in data.decode(errors="replace").split("\r\n"):
                if line.lower().startswith("content-length:"):
                    length = int(line.split(":", 1)[1].strip())
            body = data.split(b"\r\n\r\n", 1)[1]
            while len(body) < length:
                chunk = self.request.recv(4096)
                if not chunk:
                    break
                body += chunk
            seen_methods.append(data.split(b" ", 1)[0].decode())

    server = ThreadingTCPServer(("127.0.0.1", 0), ClosingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", seen_methods
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
async def test_transport_does_not_resend_write_after_disconnect(method: str, read_then_close_server) -> None:
    url, seen_methods = read_then_close_server
    handler: Final = AsyncHTTPHandler()
    try:
        with pytest.raises(httpx.TransportError):
            await getattr(handler, method)(f"{url}/runs/batch", content=b'{"a":1}')
    finally:
        await handler.close()
    assert seen_methods == [method.upper()]


@pytest.fixture
def forward_proxy_server():
    """Plain HTTP forward proxy that records the absolute URIs it is asked to fetch."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from socketserver import ThreadingMixIn

    seen_uris: list[str] = []

    class RecordingProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            seen_uris.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "9")
            self.end_headers()
            self.wfile.write(b"via-proxy")

        def log_message(self, format, *args):
            pass

    class ThreadedServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True

    server = ThreadedServer(("127.0.0.1", 0), RecordingProxyHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen_uris
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# `.invalid` never resolves (RFC 6761), so the only way this request can succeed is through the proxy
_PROXY_ONLY_UPSTREAM_URL = "http://upstream.invalid/v1/models"


@pytest.mark.asyncio
@pytest.mark.parametrize("disable_aiohttp_transport", [True, False])
@pytest.mark.parametrize("force_ipv4", [True, False])
async def test_async_handler_honours_proxy_env_for_every_transport(
    forward_proxy_server, monkeypatch: pytest.MonkeyPatch, disable_aiohttp_transport: bool, force_ipv4: bool
):
    proxy_url, seen_uris = forward_proxy_server
    monkeypatch.setenv("HTTP_PROXY", proxy_url)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", disable_aiohttp_transport)
    monkeypatch.setattr(litellm, "force_ipv4", force_ipv4)

    handler = AsyncHTTPHandler()
    try:
        response = await handler.get(_PROXY_ONLY_UPSTREAM_URL)
    finally:
        await handler.close()

    assert response.text == "via-proxy"
    assert seen_uris == [_PROXY_ONLY_UPSTREAM_URL]


@pytest.mark.parametrize("force_ipv4", [True, False])
def test_sync_handler_honours_proxy_env(forward_proxy_server, monkeypatch: pytest.MonkeyPatch, force_ipv4: bool):
    proxy_url, seen_uris = forward_proxy_server
    monkeypatch.setenv("HTTP_PROXY", proxy_url)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setattr(litellm, "force_ipv4", force_ipv4)

    handler = HTTPHandler()
    try:
        response = handler.get(_PROXY_ONLY_UPSTREAM_URL)
    finally:
        handler.close()

    assert response.text == "via-proxy"
    assert seen_uris == [_PROXY_ONLY_UPSTREAM_URL]


@pytest.mark.asyncio
async def test_force_ipv4_httpx_transport_honours_no_proxy(keepalive_server, monkeypatch: pytest.MonkeyPatch):
    """NO_PROXY hosts must still go direct when the proxy mounts are supplied by litellm instead of httpx."""
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "force_ipv4", True)

    handler = AsyncHTTPHandler()
    try:
        response = await handler.get(keepalive_server)
    finally:
        await handler.close()

    assert response.text == "ok"


@pytest.fixture
def private_ca_tls_upstream(tmp_path: pathlib.Path):
    """HTTPS server behind a CONNECT proxy, both on localhost; the server's cert is signed by a test-only CA."""
    import datetime
    import select
    import socket
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from socketserver import ThreadingMixIn

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "upstream.invalid")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("upstream.invalid")]), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    ca_pem = tmp_path / "ca.pem"
    ca_pem.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_pem = tmp_path / "key.pem"
    key_pem.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )

    class OkTlsHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "6")
            self.end_headers()
            self.wfile.write(b"ok-tls")

        def log_message(self, format, *args):
            pass

    class ThreadedServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True

    tls_server = ThreadedServer(("127.0.0.1", 0), OkTlsHandler)
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(str(ca_pem), str(key_pem))
    tls_server.socket = server_ctx.wrap_socket(tls_server.socket, server_side=True)
    tls_port = tls_server.server_port

    class ConnectProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_CONNECT(self):
            upstream = socket.create_connection(("127.0.0.1", tls_port))
            self.send_response(200, "Connection established")
            self.end_headers()
            sockets = [self.connection, upstream]
            while True:
                readable, _, _ = select.select(sockets, [], [], 5)
                if not readable:
                    break
                for src in readable:
                    data = src.recv(65536)
                    if not data:
                        upstream.close()
                        return
                    (upstream if src is self.connection else self.connection).sendall(data)

        def log_message(self, format, *args):
            pass

    proxy_server = ThreadedServer(("127.0.0.1", 0), ConnectProxyHandler)
    threads = [
        threading.Thread(target=tls_server.serve_forever, daemon=True),
        threading.Thread(target=proxy_server.serve_forever, daemon=True),
    ]
    for thread in threads:
        thread.start()
    try:
        yield f"http://127.0.0.1:{proxy_server.server_port}", str(ca_pem)
    finally:
        for server in (proxy_server, tls_server):
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join(timeout=5)


@pytest.mark.asyncio
async def test_force_ipv4_https_proxy_mount_uses_handler_ca_bundle(
    private_ca_tls_upstream, monkeypatch: pytest.MonkeyPatch
):
    proxy_url, ca_pem = private_ca_tls_upstream
    monkeypatch.setenv("HTTPS_PROXY", proxy_url)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "force_ipv4", True)

    handler = AsyncHTTPHandler(ssl_verify=ca_pem)
    try:
        response = await handler.get("https://upstream.invalid/v1/models")
    finally:
        await handler.close()

    assert response.text == "ok-tls"


def test_sync_force_ipv4_https_proxy_mount_uses_handler_ca_bundle(
    private_ca_tls_upstream, monkeypatch: pytest.MonkeyPatch
):
    proxy_url, ca_pem = private_ca_tls_upstream
    monkeypatch.setenv("HTTPS_PROXY", proxy_url)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setattr(litellm, "force_ipv4", True)

    handler = HTTPHandler(ssl_verify=ca_pem)
    try:
        response = handler.get("https://upstream.invalid/v1/models")
    finally:
        handler.close()

    assert response.text == "ok-tls"


@pytest.mark.asyncio
async def test_put_can_refuse_to_follow_a_redirect():
    """The client follows redirects by default; a caller uploading to a URL it did not choose must be able to opt out."""
    hops: list[str] = []  # mutable-ok: the fake transport records the paths it was asked for

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        hops.append(request.url.path)
        if request.url.path == "/first":
            return httpx.Response(302, request=request, headers={"location": "/second"})
        return httpx.Response(200, request=request)

    handler = AsyncHTTPHandler()
    await handler.client.aclose()
    handler.client = httpx.AsyncClient(transport=httpx.MockTransport(mock_handler), follow_redirects=True)
    try:
        followed = await handler.put("https://uploads.example/first", data=b"x")
        assert followed.status_code == 200
        assert hops == ["/first", "/second"]

        hops.clear()
        with pytest.raises(MaskedHTTPStatusError) as refused:
            await handler.put("https://uploads.example/first", data=b"x", follow_redirects=False)
        assert refused.value.status_code == 302
        assert hops == ["/first"]
    finally:
        await handler.close()


@pytest.mark.asyncio
async def test_a_retried_put_stays_a_put_and_still_refuses_redirects():
    """
    The connection-error retry used to resend as POST through a client that follows redirects.

    Storage answers a POST to a presigned PUT url with 403 or 405, so the batch looked
    permanently rejected, and the redirect refusal the caller asked for was silently lost.
    """
    attempts: list[tuple[str, str]] = []  # mutable-ok: the fake transports record what they were asked for

    async def refusing_transport(request: httpx.Request) -> httpx.Response:
        attempts.append((request.method, request.url.path))
        raise httpx.ConnectError("connection reset", request=request)

    async def retry_transport(request: httpx.Request) -> httpx.Response:
        attempts.append((request.method, request.url.path))
        if request.url.path == "/first":
            return httpx.Response(302, request=request, headers={"location": "/second"})
        return httpx.Response(200, request=request)

    class HandlerWithFakeRetryClient(AsyncHTTPHandler):
        def create_client(self, *args, **kwargs) -> httpx.AsyncClient:
            return httpx.AsyncClient(transport=httpx.MockTransport(retry_transport), follow_redirects=True)

    handler = HandlerWithFakeRetryClient()
    await handler.client.aclose()
    handler.client = httpx.AsyncClient(transport=httpx.MockTransport(refusing_transport))
    try:
        with pytest.raises(MaskedHTTPStatusError) as refused:
            await handler.put("https://uploads.example/first", data=b"x", follow_redirects=False)

        assert refused.value.status_code == 302
        assert attempts == [("PUT", "/first"), ("PUT", "/first")]
    finally:
        await handler.client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["https://example.com/final.json?next=1", "https://other.example/final.json?next=1"])
async def test_bounded_get_preserves_sdk_redirect_auth_and_query_handling(respx_mock, monkeypatch, target):
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    respx_mock.get("https://example.com/spec.json?original=1").respond(302, headers={"location": target})
    destination = respx_mock.get(target).respond(200, json={"paths": {}})
    handler = AsyncHTTPHandler()
    try:
        response = await handler.get(
            "https://example.com/spec.json?original=1",
            max_response_bytes=100,
            follow_redirects=True,
            headers={"Authorization": "Bearer sentinel", "Accept-Encoding": "gzip"},
            timeout=2.0,
        )
    finally:
        await handler.close()
    assert response.json() == {"paths": {}}
    request = destination.calls[0].request
    assert request.headers.get("authorization") == (None if "other.example" in target else "Bearer sentinel")
    assert request.headers["accept-encoding"] == "identity"
    assert str(request.url) == target
    assert request.extensions["timeout"]["read"] == 2.0


@pytest.mark.asyncio
async def test_bounded_get_stops_redirect_loops(respx_mock, monkeypatch):
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    route = respx_mock.get("https://example.com/spec.json").respond(302, headers={"location": "/spec.json"})
    handler = AsyncHTTPHandler()
    try:
        with pytest.raises(ValueError, match="Too many redirects"):
            await handler.get("https://example.com/spec.json", max_response_bytes=100, follow_redirects=True)
    finally:
        await handler.close()
    assert route.call_count == 11


@pytest.mark.asyncio
async def test_bounded_get_closes_stream_on_cancellation(respx_mock, monkeypatch):
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    started = asyncio.Event()
    closed = asyncio.Event()

    class SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"x"
            started.set()
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    respx_mock.get("https://example.com/slow.json").respond(200, stream=SlowStream())
    handler = AsyncHTTPHandler()
    try:
        task = asyncio.create_task(handler.get("https://example.com/slow.json", max_response_bytes=100))
        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        await handler.close()
    assert closed.is_set()


@pytest.mark.asyncio
async def test_http2_flag_bypasses_aiohttp_transport(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", False)
    monkeypatch.setattr(litellm, "force_ipv4", False)
    monkeypatch.delenv("LITELLM_HTTP2", raising=False)
    monkeypatch.delenv("DISABLE_AIOHTTP_TRANSPORT", raising=False)

    monkeypatch.setattr(litellm, "http2", True)
    assert AsyncHTTPHandler.should_use_aiohttp_transport() is False
    assert not isinstance(AsyncHTTPHandler.create_async_transport(), LiteLLMAiohttpTransport)

    monkeypatch.setattr(litellm, "http2", False)
    monkeypatch.setenv("LITELLM_HTTP2", "True")
    assert AsyncHTTPHandler.should_use_aiohttp_transport() is False
    assert not isinstance(AsyncHTTPHandler.create_async_transport(), LiteLLMAiohttpTransport)


@pytest.mark.asyncio
async def test_http2_disabled_by_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "http2", False)
    monkeypatch.delenv("LITELLM_HTTP2", raising=False)
    monkeypatch.delenv("DISABLE_AIOHTTP_TRANSPORT", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", False)

    assert AsyncHTTPHandler.should_use_aiohttp_transport() is True


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "num_retries_per_request": getattr(litellm, "num_retries_per_request", None),
    "request_timeout": getattr(litellm, "request_timeout", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "default_fallbacks": getattr(litellm, "default_fallbacks", None),
    "enable_azure_ad_token_refresh": getattr(litellm, "enable_azure_ad_token_refresh", None),
    "tag_budget_config": getattr(litellm, "tag_budget_config", None),
    "model_cost": getattr(litellm, "model_cost", None),
    "token_counter": getattr(litellm, "token_counter", None),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
}


def test_realtime_ssl_for_url_sends_no_tls_argument_for_a_plain_ws_endpoint() -> None:
    assert (
        realtime_ssl_for_url("ws://127.0.0.1:8080/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent")
        is None
    )


def test_realtime_ssl_for_url_keeps_the_shared_context_for_wss_endpoints() -> None:
    shared: Final = get_shared_realtime_ssl_context()
    assert isinstance(shared, ssl.SSLContext)
    assert realtime_ssl_for_url("wss://aiplatform.us.rep.googleapis.com/ws") is shared


def test_realtime_ssl_for_url_turns_ssl_verify_false_into_an_unverified_tls_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.llms.custom_httpx.http_handler._shared_realtime_ssl_context", False)
    selected: Final = realtime_ssl_for_url("wss://aiplatform.us.rep.googleapis.com/ws")
    assert isinstance(selected, ssl.SSLContext)
    assert selected.verify_mode == ssl.CERT_NONE
    assert selected.check_hostname is False


def _ollama_ssl_messages() -> list[dict[str, str]]:
    return [{"role": "user", "content": "What's the weather like in San Francisco?"}]


def _ollama_generate_route(respx_mock: respx.MockRouter, stream: bool) -> respx.Route:
    final: Final = {"model": "llama3.1", "response": "", "done": True, "prompt_eval_count": 2, "eval_count": 1}
    if stream:
        return respx_mock.post("http://ollama.test:11434/api/generate").respond(
            text=json.dumps({"model": "llama3.1", "response": "Sunny", "done": False})
            + "\n"
            + json.dumps(final)
            + "\n",
            headers={"content-type": "application/x-ndjson"},
        )
    return respx_mock.post("http://ollama.test:11434/api/generate").respond(json={**final, "response": "Sunny"})


def _cached_clients_verify_modes(
    cache: LLMClientCache, client_type: type[HTTPHandler | AsyncHTTPHandler]
) -> tuple[ssl.VerifyMode, ...]:
    return tuple(
        client.client._transport._pool._ssl_context.verify_mode
        for client in cache.cache_dict.values()
        if isinstance(client, client_type)
    )


def test_ollama_ssl_verify_false_builds_a_client_that_skips_certificate_checks(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    client_cache: Final = LLMClientCache()
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", client_cache)
    route: Final = _ollama_generate_route(respx_mock, stream=False)

    response: Final = litellm.completion(
        model="ollama/llama3.1",
        messages=_ollama_ssl_messages(),
        api_base="http://ollama.test:11434",
        ssl_verify=False,
    )

    assert route.call_count == 1
    assert response.choices[0].message.content == "Sunny"
    assert _cached_clients_verify_modes(client_cache, HTTPHandler) == (ssl.CERT_NONE,)


@pytest.mark.parametrize("stream", [True, False])
async def test_async_ollama_ssl_verify_false_builds_a_client_that_skips_certificate_checks(
    stream: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    client_cache: Final = LLMClientCache()
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", client_cache)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = _ollama_generate_route(respx_mock, stream=stream)

    response: Final = await litellm.acompletion(
        model="ollama/llama3.1",
        messages=_ollama_ssl_messages(),
        api_base="http://ollama.test:11434",
        ssl_verify=False,
        stream=stream,
    )
    text: Final = (
        "".join([chunk.choices[0].delta.content or "" async for chunk in response])
        if stream
        else response.choices[0].message.content
    )

    assert route.call_count == 1
    assert text == "Sunny"
    assert _cached_clients_verify_modes(client_cache, AsyncHTTPHandler) == (ssl.CERT_NONE,)


_TIMEOUT_CLIENT_LIMITS: Final = httpx.Timeout(42.0, connect=7.0)
_TIMEOUT_PHASES: Final = (
    (httpx.ConnectTimeout, "Connection timed out", "Timeout passed=7.0"),
    (httpx.ReadTimeout, "Read timed out", "Timeout passed=42.0"),
    (httpx.WriteTimeout, "Write timed out", "Timeout passed=42.0"),
    (httpx.PoolTimeout, "Connection pool timed out", "Timeout passed=42.0"),
)


def _timing_out(kind: type[httpx.TimeoutException]) -> httpx.MockTransport:
    def _raise(request: httpx.Request) -> httpx.Response:
        raise kind("simulated", request=request)

    return httpx.MockTransport(_raise)


@pytest.mark.parametrize("verb", ["post", "put", "patch", "delete"])
@pytest.mark.parametrize(("kind", "label", "limit"), _TIMEOUT_PHASES)
def test_sync_timeout_without_a_per_call_timeout_names_the_phase_and_the_limit_that_fired(
    verb: str, kind: type[httpx.TimeoutException], label: str, limit: str
) -> None:
    """Issue #14635: the handler used to print the caller's absent argument as 'after None seconds'."""
    handler: Final = HTTPHandler()
    handler.client.close()
    handler.client = httpx.Client(transport=_timing_out(kind), timeout=_TIMEOUT_CLIENT_LIMITS)
    try:
        with pytest.raises(LitellmTimeout) as raised:
            getattr(handler, verb)("https://example.com/v1/embeddings", json={"input": "hi"})
    finally:
        handler.close()

    message: Final = str(raised.value)
    assert label in message, message
    assert limit in message, message
    assert "None" not in message, message


@pytest.mark.parametrize("verb", ["post", "put", "patch"])
@pytest.mark.parametrize(("kind", "label", "limit"), _TIMEOUT_PHASES)
async def test_async_timeout_without_a_per_call_timeout_names_the_phase_and_the_limit_that_fired(
    verb: str, kind: type[httpx.TimeoutException], label: str, limit: str
) -> None:
    handler: Final = AsyncHTTPHandler(timeout=_TIMEOUT_CLIENT_LIMITS)
    await handler.client.aclose()
    handler.client = httpx.AsyncClient(transport=_timing_out(kind), timeout=_TIMEOUT_CLIENT_LIMITS)
    try:
        with pytest.raises(LitellmTimeout) as raised:
            await getattr(handler, verb)("https://example.com/v1/embeddings", json={"input": "hi"})
    finally:
        await handler.close()

    message: Final = str(raised.value)
    assert label in message, message
    assert limit in message, message
    assert "None" not in message, message


def test_sync_timeout_reports_the_per_call_timeout_as_a_float_when_one_is_given() -> None:
    handler: Final = HTTPHandler()
    handler.client.close()
    handler.client = httpx.Client(transport=_timing_out(httpx.ReadTimeout), timeout=_TIMEOUT_CLIENT_LIMITS)
    try:
        with pytest.raises(LitellmTimeout) as raised:
            handler.post("https://example.com/v1/embeddings", json={"input": "hi"}, timeout=30)
    finally:
        handler.close()

    assert "Read timed out. Timeout passed=30.0, time taken=" in str(raised.value), str(raised.value)


async def test_async_timeout_reports_the_per_call_timeout_as_a_float_when_one_is_given() -> None:
    handler: Final = AsyncHTTPHandler(timeout=_TIMEOUT_CLIENT_LIMITS)
    await handler.client.aclose()
    handler.client = httpx.AsyncClient(transport=_timing_out(httpx.ReadTimeout), timeout=_TIMEOUT_CLIENT_LIMITS)
    try:
        with pytest.raises(LitellmTimeout) as raised:
            await handler.post("https://example.com/v1/embeddings", json={"input": "hi"}, timeout=30)
    finally:
        await handler.close()

    assert "Read timed out. Timeout passed=30.0, time taken=" in str(raised.value), str(raised.value)


class _PoolDiagnosticClock:
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.now = 1000.0
        self.loop = loop
        self.schedule = loop.call_later
        self.timers: list[asyncio.TimerHandle] = []

    def time(self) -> float:
        return self.now

    def call_later(
        self,
        delay: float,
        callback: Callable[..., object],
        *args: object,
        context: Context | None = None,
    ) -> asyncio.TimerHandle:
        timer: Final = self.schedule(delay, callback, *args, context=context)
        self.timers.append(timer)
        return timer

    async def advance(self, seconds: float) -> None:
        self.now += seconds
        checkpoint: Final[asyncio.Future[None]] = self.loop.create_future()
        self.loop.call_soon(checkpoint.set_result, None)
        await checkpoint


def _pool_diagnostic_clock(monkeypatch: pytest.MonkeyPatch) -> _PoolDiagnosticClock:
    loop: Final = asyncio.get_running_loop()
    clock: Final = _PoolDiagnosticClock(loop)
    monkeypatch.setattr(loop, "time", clock.time)
    monkeypatch.setattr(loop, "call_later", clock.call_later)
    return clock


@asynccontextmanager
async def _pool_diagnostic_session(source: str) -> AsyncIterator[ClientSession]:
    if source == "proxy":
        from litellm.proxy.proxy_server import initialize_shared_aiohttp_session

        session: Final = await initialize_shared_aiohttp_session()
        assert session is not None
        async with session:
            yield session
        return
    if source == "native-connector":
        from litellm.llms.custom_httpx.aiohttp_handler import BaseLLMAIOHTTPHandler

        handler: Final = BaseLLMAIOHTTPHandler(connector=TCPConnector(limit=7, limit_per_host=2))
        try:
            yield handler._get_async_client_session()
        finally:
            await handler.close()
        return
    transport: Final = AsyncHTTPHandler.create_aiohttp_transport()
    if source == "rebuilt":
        await transport.get_valid_client_session().close()
    try:
        yield transport.get_valid_client_session()
    finally:
        await transport.aclose()


async def _pool_diagnostic_request(session: ClientSession, url: URL) -> tuple[Trace, ...]:
    traces: Final = tuple(Trace(session, config, config.trace_config_ctx()) for config in session.trace_configs)
    for trace in traces:
        await trace.send_request_start("POST", url, CIMultiDict())
    return traces


def _pool_diagnostic_messages(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(record.getMessage() for record in caplog.records if "connection pool" in record.getMessage())


@pytest.mark.parametrize("source", ["sdk", "proxy", "native-connector", "rebuilt"])
@pytest.mark.parametrize("error", [TimeoutError("private timeout"), asyncio.CancelledError("private cancellation")])
async def test_aiohttp_pool_failure_identifies_queue_wait_and_cleans_up_timer(
    source: str,
    error: BaseException,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    pool_diagnostic_clock: Final = _pool_diagnostic_clock(monkeypatch)
    caplog.set_level(logging.WARNING, logger="LiteLLM")
    url: Final = URL("https://private-user:private-password@pool.test:8443/private-path?token=private-query")
    async with _pool_diagnostic_session(source) as session:
        connector: Final = session.connector
        assert connector is not None
        traces: Final = await _pool_diagnostic_request(session, url)
        for trace in traces:
            await trace.send_connection_queued_start()
        await pool_diagnostic_clock.advance(0.25)
        for trace in traces:
            await trace.send_request_exception("POST", url, CIMultiDict(), error)
        messages: Final = _pool_diagnostic_messages(caplog)
        assert len(messages) == 1, messages
        message: Final = messages[0]
        assert "host=pool.test" in message
        assert "port=8443" in message
        assert "0.25" in message
        assert "acquired_total=0" in message
        assert f"limit={connector.limit}" in message
        assert f"limit_per_host={connector.limit_per_host}" in message
        assert "private" not in message
        assert all(timer.cancelled() for timer in pool_diagnostic_clock.timers)
        await pool_diagnostic_clock.advance(2.0)
        assert _pool_diagnostic_messages(caplog) == messages


@pytest.mark.parametrize("queued", [False, True])
async def test_aiohttp_pool_diagnostics_do_not_label_slow_upstream_as_pool_saturation(
    queued: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    pool_diagnostic_clock: Final = _pool_diagnostic_clock(monkeypatch)
    caplog.set_level(logging.WARNING, logger="LiteLLM")
    url: Final = URL("https://healthy.test/completions")
    async with _pool_diagnostic_session("sdk") as session:
        traces: Final = await _pool_diagnostic_request(session, url)
        if queued:
            for trace in traces:
                await trace.send_connection_queued_start()
            await pool_diagnostic_clock.advance(0.25)
            for trace in traces:
                await trace.send_connection_queued_end()
        await pool_diagnostic_clock.advance(2.0)
        for trace in traces:
            await trace.send_request_exception("POST", url, CIMultiDict(), TimeoutError("slow upstream"))
        assert _pool_diagnostic_messages(caplog) == ()
        assert all(timer.cancelled() for timer in pool_diagnostic_clock.timers)


async def test_aiohttp_pool_warns_while_queued_once_per_request_with_isolated_concurrent_waits(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    pool_diagnostic_clock: Final = _pool_diagnostic_clock(monkeypatch)
    caplog.set_level(logging.WARNING, logger="LiteLLM")
    slow_url: Final = URL("https://blocked.test/completions")
    fast_url: Final = URL("https://available.test/completions")
    async with _pool_diagnostic_session("sdk") as session:
        blocked: Final = await _pool_diagnostic_request(session, slow_url)
        available: Final = await _pool_diagnostic_request(session, fast_url)
        for trace in blocked + available:
            await trace.send_connection_queued_start()
        await pool_diagnostic_clock.advance(0.25)
        for trace in available:
            await trace.send_connection_queued_end()
        for trace in blocked:
            await trace.send_connection_queued_end()
            await trace.send_connection_queued_start()
        await pool_diagnostic_clock.advance(0.8)
        messages: Final = _pool_diagnostic_messages(caplog)
        assert len(messages) == 1, messages
        assert "host=blocked.test" in messages[0]
        assert "1.05" in messages[0]
        assert "available.test" not in messages[0]
        for trace in blocked:
            await trace.send_connection_queued_end()
            await trace.send_connection_queued_start()
        await pool_diagnostic_clock.advance(2.0)
        for trace in blocked:
            await trace.send_request_exception("POST", slow_url, CIMultiDict(), TimeoutError())
        for trace in available:
            await trace.send_request_exception("POST", fast_url, CIMultiDict(), TimeoutError())
        await pool_diagnostic_clock.advance(2.0)
        assert _pool_diagnostic_messages(caplog) == messages
        assert all(timer.cancelled() for timer in pool_diagnostic_clock.timers)


@pytest.mark.parametrize(
    ("header", "location", "host", "port"),
    [
        ("Location", "https://redirected.test:9443/private-path?token=private-query", "redirected.test", 9443),
        ("Location", "/private-path?token=private-query", "initial.test", 8443),
        ("URI", "https://redirected.test/private-path", "redirected.test", 443),
        ("Location", "http://[invalid", None, None),
    ],
)
async def test_aiohttp_pool_warning_tracks_redirect_destination_without_masking_invalid_redirects(
    header: str,
    location: str,
    host: str | None,
    port: int | None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from aiohttp.client_proto import ResponseHandler
    from aiohttp.helpers import TimerNoop
    from aiohttp.http_writer import StreamWriter

    clock: Final = _pool_diagnostic_clock(monkeypatch)
    caplog.set_level(logging.WARNING, logger="LiteLLM")
    url: Final = URL("https://initial.test:8443/completions")
    async with _pool_diagnostic_session("sdk") as session:
        traces: Final = await _pool_diagnostic_request(session, url)
        loop: Final = asyncio.get_running_loop()
        response: Final = ClientResponse(
            "POST",
            url,
            writer=None,
            continue100=None,
            timer=TimerNoop(),
            request_info=RequestInfo(url, "POST", CIMultiDictProxy(CIMultiDict()), url),
            traces=[],
            loop=loop,
            session=session,
            stream_writer=StreamWriter(ResponseHandler(loop), loop),
        )
        response._headers = CIMultiDictProxy(CIMultiDict({header: location}))
        try:
            for trace in traces:
                await trace.send_request_redirect("POST", url, CIMultiDict(), response)
            if host is None:
                for trace in traces:
                    await trace.send_request_exception("POST", url, CIMultiDict(), ValueError("invalid redirect"))
                assert _pool_diagnostic_messages(caplog) == ()
                return
            for trace in traces:
                await trace.send_connection_queued_start()
            await clock.advance(0.25)
            for trace in traces:
                await trace.send_request_exception("POST", url, CIMultiDict(), TimeoutError())
            messages: Final = _pool_diagnostic_messages(caplog)
            assert len(messages) == 1, messages
            assert f"host={host}" in messages[0]
            assert f"port={port}" in messages[0]
            assert "private" not in messages[0]
        finally:
            response.close()


def test_sync_bounded_get_returns_a_body_within_the_limit(respx_mock: respx.MockRouter):
    respx_mock.get("https://example.com/small.bin").respond(200, content=b"x" * 50)
    handler = HTTPHandler()
    try:
        response = handler.get("https://example.com/small.bin", max_response_bytes=100)
    finally:
        handler.close()
    assert response.status_code == 200
    assert response.content == b"x" * 50


@pytest.mark.parametrize("headers", [{"content-length": "101"}, {}])
def test_sync_bounded_get_refuses_a_body_over_the_limit(respx_mock: respx.MockRouter, headers: dict[str, str]):
    respx_mock.get("https://example.com/big.bin").respond(200, content=b"x" * 101, headers=headers)
    handler = HTTPHandler()
    try:
        with pytest.raises(HTTPResponseLimitError):
            handler.get("https://example.com/big.bin", max_response_bytes=100)
    finally:
        handler.close()


def test_sync_bounded_get_follows_a_redirect_with_the_limit(respx_mock: respx.MockRouter):
    respx_mock.get("https://example.com/first.bin").respond(302, headers={"location": "/final.bin"})
    final = respx_mock.get("https://example.com/final.bin").respond(200, content=b"ok")
    handler = HTTPHandler()
    try:
        response = handler.get("https://example.com/first.bin", max_response_bytes=100, follow_redirects=True)
    finally:
        handler.close()
    assert response.content == b"ok"
    assert final.calls[0].request.headers["accept-encoding"] == "identity"


def test_sync_bounded_get_stops_redirect_loops(respx_mock: respx.MockRouter):
    route = respx_mock.get("https://example.com/loop.bin").respond(302, headers={"location": "/loop.bin"})
    handler = HTTPHandler()
    try:
        with pytest.raises(ValueError, match="Too many redirects"):
            handler.get("https://example.com/loop.bin", max_response_bytes=100, follow_redirects=True)
    finally:
        handler.close()
    assert route.call_count == 11


@pytest.mark.parametrize("as_content", [False, True])
@pytest.mark.parametrize(
    ("raw", "expected"),
    [("hi\ud800!", "hi\ufffd!"), ("\udc00", "\ufffd"), ("\ud83d\ude00", "😀"), ("漢字😀", "漢字😀")],
)
def test_raw_text_can_be_encoded_as_utf8(as_content: bool, raw: str, expected: str):
    prepared: Final = (
        _prepare_request_data_and_content(content=raw) if as_content else _prepare_request_data_and_content(data=raw)
    )
    request: Final = httpx.Request("POST", "http://localhost/", data=prepared[0], content=prepared[1])
    assert request.content == expected.encode()


def test_valid_text_and_bytes_keep_identity():
    text: Final = "valid 😀"
    payload: Final = b"\xed\xa0\x80"
    assert _prepare_request_data_and_content(data=text) == (None, text)
    assert _prepare_request_data_and_content(content=text)[1] is text
    assert _prepare_request_data_and_content(data=payload)[1] is payload


def test_explicit_content_wins_without_mutating_form_fields():
    fields: Final = {"field": "value"}
    prepared: Final = _prepare_request_data_and_content(data=fields, content="\ud800")
    assert prepared[0] is fields
    assert prepared[1] == "\ufffd"
    assert _prepare_request_data_and_content(data="ignored\ud800", content=b"chosen") == (None, b"chosen")


STREAMED_ERROR_BODY: Final = '{"error": {"code": 429, "message": "quota exceeded for é"}}'


def _streamed_error_transport(body: str = STREAMED_ERROR_BODY) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: httpx.Response(503, request=request, text=body))


@pytest.mark.asyncio
async def test_async_streamed_error_body_is_text_like_the_unstreamed_one():
    handler: Final = AsyncHTTPHandler(client=httpx.AsyncClient(transport=_streamed_error_transport()))
    with pytest.raises(MaskedHTTPStatusError) as streamed:
        await handler.post("https://upstream.test", stream=True)
    with pytest.raises(MaskedHTTPStatusError) as unstreamed:
        await handler.post("https://upstream.test")
    assert (streamed.value.message, streamed.value.text) == (STREAMED_ERROR_BODY, STREAMED_ERROR_BODY)
    assert streamed.value.text == unstreamed.value.text


def test_sync_streamed_error_body_is_text_like_the_unstreamed_one():
    handler: Final = HTTPHandler(client=httpx.Client(transport=_streamed_error_transport()))
    with pytest.raises(MaskedHTTPStatusError) as streamed:
        handler.post("https://upstream.test", stream=True)
    with pytest.raises(MaskedHTTPStatusError) as unstreamed:
        handler.post("https://upstream.test")
    assert (streamed.value.message, streamed.value.text) == (STREAMED_ERROR_BODY, STREAMED_ERROR_BODY)
    assert streamed.value.text == unstreamed.value.text


@pytest.mark.asyncio
async def test_streamed_error_body_masks_a_key_parameter_like_the_unstreamed_one_and_keeps_the_rest():
    other_key: Final = "other" + "-tenant-key"
    body: Final = json.dumps(
        {
            "error": {
                "code": 429,
                "message": f"relay failed calling https://up.test/v1?key={other_key}&alt=sse, limit: 10",
            }
        }
    )
    sync_handler: Final = HTTPHandler(client=httpx.Client(transport=_streamed_error_transport(body)))
    async_handler: Final = AsyncHTTPHandler(client=httpx.AsyncClient(transport=_streamed_error_transport(body)))
    with pytest.raises(MaskedHTTPStatusError) as sync_streamed:
        sync_handler.post("https://upstream.test/v1", stream=True)
    with pytest.raises(MaskedHTTPStatusError) as async_streamed:
        await async_handler.post("https://upstream.test/v1", stream=True)
    with pytest.raises(MaskedHTTPStatusError) as unstreamed:
        sync_handler.post("https://upstream.test/v1")
    assert sync_streamed.value.text == async_streamed.value.text == unstreamed.value.text
    assert json.loads(sync_streamed.value.text)["error"] == {
        "code": 429,
        "message": "relay failed calling https://up.test/v1?key=[REDACTED_API_KEY]&alt=sse, limit: 10",
    }


@pytest.mark.asyncio
async def test_streamed_error_body_masks_a_short_key_parameter_at_the_end_of_a_message_and_keeps_the_error_code():
    url: Final = httpx.URL("https://upstream.test/v1", params={"key": "1"})
    sync_handler: Final = HTTPHandler(client=httpx.Client(transport=_echoing_url_error_transport()))
    async_handler: Final = AsyncHTTPHandler(client=httpx.AsyncClient(transport=_echoing_url_error_transport()))
    with pytest.raises(MaskedHTTPStatusError) as sync_streamed:
        sync_handler.post(str(url), stream=True)
    with pytest.raises(MaskedHTTPStatusError) as async_streamed:
        await async_handler.post(str(url), stream=True)
    assert sync_streamed.value.text == async_streamed.value.text
    assert json.loads(sync_streamed.value.text)["error"] == {
        "code": 429,
        "message": "limit: 10, retry in 31s, called https://upstream.test/v1?key=[REDACTED_API_KEY]",
    }


async def _streamed_error_messages(body: str) -> tuple[str, str]:
    sync_handler: Final = HTTPHandler(client=httpx.Client(transport=_streamed_error_transport(body)))
    async_handler: Final = AsyncHTTPHandler(client=httpx.AsyncClient(transport=_streamed_error_transport(body)))
    with pytest.raises(MaskedHTTPStatusError) as sync_streamed:
        sync_handler.post("https://upstream.test/v1", stream=True)
    with pytest.raises(MaskedHTTPStatusError) as async_streamed:
        await async_handler.post("https://upstream.test/v1", stream=True)
    return (
        json.loads(sync_streamed.value.text)["error"]["message"],
        json.loads(async_streamed.value.text)["error"]["message"],
    )


@pytest.mark.asyncio
async def test_streamed_error_body_masks_a_quoted_key_parameter_and_keeps_the_rest():
    other_key: Final = "other" + "-tenant key, second half"
    message: Final = (
        f"denied key=\"{other_key}\" and key='{other_key}' and key=first,{other_key[:12]} for model x, limit: 10"
    )
    masked: Final = "denied key=\"[REDACTED_API_KEY]\" and key='[REDACTED_API_KEY]' and key=[REDACTED_API_KEY] for model x, limit: 10"
    assert await _streamed_error_messages(json.dumps({"error": {"code": 429, "message": message}})) == (masked, masked)


@pytest.mark.asyncio
async def test_streamed_error_body_masks_a_long_multiline_quoted_key_parameter_whole():
    long_key: Final = "\n".join(["other tenant key line"] * 60)
    masked: Final = 'denied key="[REDACTED_API_KEY]" for model x'
    assert await _streamed_error_messages(
        json.dumps({"error": {"code": 429, "message": f'denied key="{long_key}" for model x'}})
    ) == (masked, masked)


@pytest.mark.asyncio
async def test_streamed_error_body_masks_a_quoted_key_parameter_that_starts_with_a_space():
    masked: Final = 'denied key="[REDACTED_API_KEY]" for model x'
    assert await _streamed_error_messages(
        json.dumps({"error": {"code": 429, "message": 'denied key=" other tenant key" for model x'}})
    ) == (masked, masked)


@pytest.mark.asyncio
async def test_streamed_error_body_with_an_unclosed_quoted_key_parameter_keeps_the_later_fields():
    masked: Final = 'denied key=" [REDACTED_API_KEY] tenant'
    assert await _streamed_error_messages(
        json.dumps({"error": {"message": 'denied key=" other tenant', "code": 429, "status": 'a "quoted" word'}})
    ) == (masked, masked)


@pytest.mark.asyncio
async def test_streamed_error_body_masks_a_single_quoted_key_parameter_that_holds_a_double_quote():
    masked: Final = "denied key='[REDACTED_API_KEY]' for model x"
    assert await _streamed_error_messages(
        json.dumps({"error": {"code": 429, "message": "denied key='other \"tenant\" key' for model x"}})
    ) == (masked, masked)


@pytest.mark.asyncio
async def test_streamed_error_body_with_an_empty_key_parameter_stays_valid_json():
    message: Final = "Relay failed calling https://relay.example/v1/models?alt=sse&key="
    assert await _streamed_error_messages(json.dumps({"error": {"message": message, "code": 429}})) == (
        message,
        message,
    )


@pytest.mark.asyncio
async def test_streamed_error_body_keeps_a_parameter_whose_name_only_ends_in_key():
    message: Final = "bad request, sort_key=created_at&cache-key=abc&monkey=banana&api_key=abc are not supported"
    assert await _streamed_error_messages(json.dumps({"error": {"code": 400, "message": message}})) == (
        message,
        message,
    )


def _echoing_url_error_transport() -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda request: httpx.Response(
            503,
            request=request,
            json={"error": {"code": 429, "message": f"limit: 10, retry in 31s, called {request.url}"}},
        )
    )


def test_get_async_httpx_client_separates_cache_by_keepalive_timeout(monkeypatch):
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client

    cache = LLMClientCache()
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", cache)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    client_short = get_async_httpx_client(
        llm_provider="openai",
        params={"ssl_verify": None, "keepalive_timeout": 2},
    )
    client_long = get_async_httpx_client(
        llm_provider="openai",
        params={"ssl_verify": None, "keepalive_timeout": 30},
    )
    client_short_again = get_async_httpx_client(
        llm_provider="openai",
        params={"ssl_verify": None, "keepalive_timeout": 2.0},
    )
    client_zero = get_async_httpx_client(
        llm_provider="openai",
        params={"ssl_verify": None, "keepalive_timeout": 0},
    )

    assert client_short is client_short_again
    assert client_short is not client_long
    assert client_zero is not client_short
    assert client_short.client._transport._pool._keepalive_expiry == 2.0
    assert client_long.client._transport._pool._keepalive_expiry == 30.0
    assert client_zero.client._transport._pool._keepalive_expiry == 0.0


@pytest.mark.asyncio
async def test_create_aiohttp_transport_rejects_mismatched_fallback_shared_session(monkeypatch):
    from litellm.constants import AIOHTTP_KEEPALIVE_TIMEOUT
    from litellm.llms.openai.common_utils import BaseOpenAILLM
    from litellm.proxy import proxy_server as proxy_server_module

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", False)

    session_default = ClientSession(connector=TCPConnector(keepalive_timeout=float(AIOHTTP_KEEPALIVE_TIMEOUT)))
    session_long = ClientSession(connector=TCPConnector(keepalive_timeout=40))
    orig_session = proxy_server_module.shared_aiohttp_session
    orig_sessions = dict(proxy_server_module.shared_aiohttp_sessions)
    try:
        proxy_server_module.shared_aiohttp_session = session_default
        proxy_server_module.shared_aiohttp_sessions.clear()
        proxy_server_module.shared_aiohttp_sessions[float(AIOHTTP_KEEPALIVE_TIMEOUT)] = session_default
        proxy_server_module.shared_aiohttp_sessions[40.0] = session_long

        fallback_default_transport = AsyncHTTPHandler.create_aiohttp_transport(
            shared_session=session_long,
            keepalive_timeout=None,
        )
        assert fallback_default_transport.client is session_default

        fallback_openai_client = BaseOpenAILLM._get_async_http_client(
            shared_session=session_long,
            keepalive_timeout=None,
        )
        assert fallback_openai_client is not None
        assert fallback_openai_client._transport.client is session_default

        fallback_long_transport = AsyncHTTPHandler.create_aiohttp_transport(
            shared_session=session_default,
            keepalive_timeout=40,
        )
        assert fallback_long_transport.client is session_long

        unpooled_transport = AsyncHTTPHandler.create_aiohttp_transport(
            shared_session=session_long,
            keepalive_timeout=3,
        )
        assert unpooled_transport.client is not session_long
        assert unpooled_transport.client is not session_default
    finally:
        proxy_server_module.shared_aiohttp_session = orig_session
        proxy_server_module.shared_aiohttp_sessions.clear()
        proxy_server_module.shared_aiohttp_sessions.update(orig_sessions)
        await session_default.close()
        await session_long.close()


def test_generic_litellm_params_keepalive_timeout_validation():
    from pydantic import ValidationError

    from litellm.types.router import GenericLiteLLMParams

    assert GenericLiteLLMParams(keepalive_timeout=0).keepalive_timeout == 0.0
    assert GenericLiteLLMParams(keepalive_timeout=12.5).keepalive_timeout == 12.5
    assert GenericLiteLLMParams(keepalive_timeout=None).keepalive_timeout is None
    assert GenericLiteLLMParams().keepalive_timeout is None

    for invalid in (-1, -0.5, True, False, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            GenericLiteLLMParams(keepalive_timeout=invalid)  # pyright: ignore[reportArgumentType]  # tests invalid input rejection


def test_openai_client_cache_key_separates_keepalive_timeout():
    from litellm.llms.openai.common_utils import BaseOpenAILLM

    base = {"api_key": "k", "api_base": "https://example.test/v1", "is_async": True}
    key_short = BaseOpenAILLM.get_openai_client_cache_key({**base, "keepalive_timeout": 2.0}, client_type="openai")
    key_long = BaseOpenAILLM.get_openai_client_cache_key({**base, "keepalive_timeout": 30.0}, client_type="openai")
    key_azure_short = BaseOpenAILLM.get_openai_client_cache_key({**base, "keepalive_timeout": 2.0}, client_type="azure")
    key_azure_long = BaseOpenAILLM.get_openai_client_cache_key({**base, "keepalive_timeout": 30.0}, client_type="azure")

    assert key_short != key_long
    assert key_azure_short != key_azure_long
