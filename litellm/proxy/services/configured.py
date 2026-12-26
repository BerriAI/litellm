"""The services and the named secret managers written in the config file, read once when it loads."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from litellm.proxy.services.catalog import Service, parse_config_services, read_stored_service
from litellm.proxy.services.sources import KeySource, parse_named_managers
from litellm.repositories.service_repository import ServiceRepository
from litellm.types.secret_managers.named import RESERVED_NAMES


@dataclass(frozen=True, slots=True)
class _FromFile:
    services: Mapping[str, Service]
    managers: Mapping[str, KeySource]


class _Configured:
    __slots__ = ("current",)

    def __init__(self) -> None:
        self.current: _FromFile = _FromFile(MappingProxyType({}), MappingProxyType({}))


_configured: Final = _Configured()


def load_configured_services(
    services: object, secret_managers: object = None, config_file_path: str | None = None
) -> None:
    managers: Final = parse_named_managers(secret_managers, config_file_path)
    named: Final = parse_config_services(services)
    for service in named.values():
        if service.definition.source not in RESERVED_NAMES | managers.keys():
            raise ValueError(
                f"services in the config file: {service.definition.name} names a secret manager that is not in "
                f"secret_managers, {service.definition.source}"
            )
    _configured.current = _FromFile(named, managers)


def configured_services() -> Mapping[str, Service]:
    return _configured.current.services


def named_managers() -> Mapping[str, KeySource]:
    return _configured.current.managers


async def find_service(name: str, repository: ServiceRepository) -> Service | None:
    configured: Final = configured_services().get(name)
    if configured is not None:
        return configured
    return next(map(read_stored_service, await repository.find((name,))), None)


async def refuse_names_in_config_and_database(repository: ServiceRepository) -> None:
    """Stops a proxy whose config file names a service the database also has, since only one of them could be meant."""
    configured: Final = configured_services()
    if not configured:
        return
    stored: Final = await repository.find(tuple(configured))
    if stored:
        names: Final = ", ".join(service.name for service in stored)
        raise ValueError(f"services in the config file are also in the database, remove one of each: {names}")
