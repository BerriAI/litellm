"""Joins services to the running proxy: its settings and stored services."""

from collections.abc import Sequence
from typing import Final

from fastapi import Request
from pydantic import TypeAdapter

from litellm.proxy.agent_sessions.lifecycle import ActingFor
from litellm.proxy.services.catalog import service_access, usable_services
from litellm.proxy.services.configured import configured_services
from litellm.repositories.service_repository import ServiceRepository
from litellm.types.proxy.services import ServiceAccess

SECRET_PREFIXES_SETTING: Final = "service_secret_prefixes"
_PREFIXES: Final = TypeAdapter(tuple[str, ...])

SERVICES: Final = ServiceRepository()


def secret_prefixes() -> tuple[str, ...]:
    from litellm.proxy.proxy_server import general_settings_view

    return _PREFIXES.validate_python(general_settings_view().get(SECRET_PREFIXES_SETTING) or ())


async def describe_session_services(_: Request, acting: ActingFor, names: Sequence[str]) -> tuple[ServiceAccess, ...]:
    """How a new session reaches each service it asked for."""
    return service_access(names, usable_services(acting.standing, configured_services(), names))
