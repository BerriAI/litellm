"""Joins services to the running proxy: its secret manager, settings, HTTP client, and spend logs."""

from collections.abc import Sequence
from typing import Final

import httpx
from fastapi import Request
from pydantic import TypeAdapter

from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.proxy.agent_sessions.lifecycle import ActingFor
from litellm.proxy.services.call_log import log_service_call
from litellm.proxy.services.catalog import service_access, usable_services
from litellm.proxy.services.configured import configured_services
from litellm.proxy.services.keys import SharedKeys
from litellm.proxy.services.relay import ServiceRelay
from litellm.repositories.service_repository import ServiceRepository
from litellm.secret_managers.main import async_read_secret_without_env_fallback
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.proxy.services import ServiceAccess

SECRET_PREFIXES_SETTING: Final = "service_secret_prefixes"
_PREFIXES: Final = TypeAdapter(tuple[str, ...])

SERVICES: Final = ServiceRepository()


def secret_prefixes() -> tuple[str, ...]:
    from litellm.proxy.proxy_server import general_settings_view

    return _PREFIXES.validate_python(general_settings_view().get(SECRET_PREFIXES_SETTING) or ())


def _client() -> httpx.AsyncClient:
    return get_async_httpx_client(httpxSpecialProvider.AgentServices).client


RELAY: Final = ServiceRelay(
    keys=SharedKeys(async_read_secret_without_env_fallback, secret_prefixes),
    configured=configured_services,
    client=_client,
    log=log_service_call,
)


async def describe_session_services(_: Request, acting: ActingFor, names: Sequence[str]) -> tuple[ServiceAccess, ...]:
    """How a new session reaches each service it asked for."""
    return service_access(names, usable_services(acting.standing, configured_services(), names))
