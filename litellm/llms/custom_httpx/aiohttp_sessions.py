import inspect
from collections.abc import Mapping
from typing import Final

from aiohttp import ClientSession, DummyCookieJar, TCPConnector

from litellm.llms.custom_httpx.aiohttp_pool_diagnostics import build_pool_wait_trace_config

# socket_factory arrived in aiohttp 3.10: https://docs.aiohttp.org/en/stable/client_reference.html#aiohttp.TCPConnector
SUPPORTS_SOCKET_FACTORY: Final = "socket_factory" in inspect.signature(TCPConnector.__init__).parameters


def new_client_session(connector_kwargs: Mapping[str, object], trust_env: bool) -> ClientSession:
    return ClientSession(
        connector=TCPConnector(**connector_kwargs),  # pyright: ignore[reportArgumentType]  # callers pass a TypedDict of TCPConnector keyword arguments
        cookie_jar=DummyCookieJar(),
        trust_env=trust_env,
        trace_configs=[build_pool_wait_trace_config()],
    )


def open_client_session(candidate: object) -> ClientSession | None:
    return candidate if isinstance(candidate, ClientSession) and not candidate.closed else None
