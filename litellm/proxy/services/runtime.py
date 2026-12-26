"""Joins services to the running proxy: its secret manager, settings, HTTP client, and spend logs."""

from collections.abc import Mapping, Sequence
from functools import partial
from types import MappingProxyType
from typing import Final

import httpx
from fastapi import Request
from pydantic import TypeAdapter

from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.proxy.agent_sessions.lifecycle import ActingFor
from litellm.proxy.services.approvals import Approvals
from litellm.proxy.services.call_log import log_service_call
from litellm.proxy.services.catalog import service_access, usable_services
from litellm.proxy.services.configured import configured_services, named_managers
from litellm.proxy.services.connections import PersonalKeys, connect_url
from litellm.proxy.services.keys import Login, ServiceKeys, SharedKeys
from litellm.proxy.services.relay import ServiceRelay
from litellm.proxy.services.sources import KeySource
from litellm.proxy.services.tunnel import ServiceTunnels, Tunnel
from litellm.repositories.agent_approval_repository import AgentApprovalRepository
from litellm.repositories.service_connection_repository import ServiceConnectionRepository
from litellm.repositories.service_repository import ServiceRepository
from litellm.secret_managers.main import async_read_secret_without_env_fallback
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.proxy.services import PostgresService, ServiceAccess
from litellm.types.secret_managers.named import DEFAULT_MANAGER

SECRET_PREFIXES_SETTING: Final = "service_secret_prefixes"
_PREFIXES: Final = TypeAdapter(tuple[str, ...])

SERVICES: Final = ServiceRepository()
PERSONAL_KEYS: Final = PersonalKeys(ServiceConnectionRepository())


def secret_prefixes() -> tuple[str, ...]:
    from litellm.proxy.proxy_server import general_settings_view

    return _PREFIXES.validate_python(general_settings_view().get(SECRET_PREFIXES_SETTING) or ())


def key_source(name: str) -> KeySource | None:
    return key_sources().get(name)


def key_sources() -> Mapping[str, KeySource]:
    default: Final = KeySource(async_read_secret_without_env_fallback, secret_prefixes())
    return MappingProxyType({DEFAULT_MANAGER: default, **named_managers()})


def proxy_master_key() -> str | None:
    from litellm.proxy.proxy_server import master_key

    return master_key


def _client() -> httpx.AsyncClient:
    return get_async_httpx_client(httpxSpecialProvider.AgentServices).client


def open_postgres_tunnel(service: PostgresService, login: Login) -> Tunnel:
    from litellm.rust_bridge._rust import RustPostgresTunnel

    host, port = service.address
    return RustPostgresTunnel(
        host=host,
        port=port,
        database=service.database,
        username=login.username,
        password=login.password,
        encrypted=service.tls == "required",
        authority_pem=service.ca_cert,
    )


_SHARED_KEYS: Final = SharedKeys(key_source)

TUNNELS: Final = ServiceTunnels(
    keys=_SHARED_KEYS, configured=configured_services, open_tunnel=open_postgres_tunnel, log=log_service_call
)
RELAY: Final = ServiceRelay(
    keys=ServiceKeys(_SHARED_KEYS, PERSONAL_KEYS.find),
    approvals=Approvals(AgentApprovalRepository(), proxy_master_key),
    configured=configured_services,
    client=_client,
    log=log_service_call,
)


async def describe_session_services(
    request: Request, acting: ActingFor, names: Sequence[str]
) -> tuple[ServiceAccess, ...]:
    """How a new session reaches each service it asked for, or what its person still has to do first."""
    services: Final = usable_services(acting.standing, configured_services(), acting.user_id, names)
    connected: Final = await PERSONAL_KEYS.connected(acting.user_id, tuple(services.values()))
    link: Final = partial(connect_url, request)
    return tuple(service_access(name, services.get(name), connected, link) for name in dict.fromkeys(names))
