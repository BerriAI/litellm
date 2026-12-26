"""The services written in the config file, read once when it loads."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from litellm.proxy.services.catalog import Service, parse_config_services, read_stored_service
from litellm.repositories.service_repository import ServiceRepository


class _Configured:
    __slots__ = ("services",)

    def __init__(self) -> None:
        self.services: Mapping[str, Service] = MappingProxyType({})


_configured: Final = _Configured()


def load_configured_services(raw: object) -> None:
    _configured.services = parse_config_services(raw)


def configured_services() -> Mapping[str, Service]:
    return _configured.services


async def find_service(name: str, repository: ServiceRepository) -> Service | None:
    configured: Final = configured_services().get(name)
    if configured is not None:
        return configured
    return next(map(read_stored_service, await repository.find((name,))), None)


async def refuse_names_in_config_and_database(repository: ServiceRepository) -> None:
    """Stops a proxy whose config file names a service the database also has, since only one of them could be meant."""
    if not _configured.services:
        return
    stored: Final = await repository.find(tuple(_configured.services))
    if stored:
        names: Final = ", ".join(service.name for service in stored)
        raise ValueError(f"services in the config file are also in the database, remove one of each: {names}")
